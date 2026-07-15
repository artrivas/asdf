"""Responsive local Pygame client for the remote GenieRedux-G server.

Pygame and keyboard polling stay on the process' main thread at 60 Hz.  A
dedicated thread owns an asyncio event loop and the WebSocket connection.  The
two threads exchange data through latest-value slots: a slow network cannot
build an action backlog, and a slow display cannot build a frame backlog.

Example::

    python client_pygame.py --url ws://127.0.0.1:8000/ws --token TOKEN

The token is added to the WebSocket query string only at connection time and
is deliberately never included in this client's logs.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar
from urllib.parse import parse_qsl, quote, quote_plus, urlencode, urlsplit, urlunsplit

from protocol import (
    ACTION_NAMES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PROTOCOL_VERSION,
    ProtocolError,
    decode_control_message,
    encode_control_message,
    make_action,
    make_reset,
    unpack_frame,
)


GUI_FPS = 60
DEFAULT_DISPLAY_SCALE = 8
DEFAULT_RECONNECT_INITIAL_SECONDS = 0.5
DEFAULT_RECONNECT_MAX_SECONDS = 8.0
HELLO_TIMEOUT_SECONDS = 10.0

T = TypeVar("T")
_EMPTY = object()


class LatestSlot(Generic[T]):
    """A thread-safe, non-blocking container whose capacity is exactly one.

    ``put`` replaces an unconsumed value and records that replacement.  This
    makes the no-backlog guarantee explicit and exposes useful HUD metrics.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: object = _EMPTY
        self._replacements = 0

    def put(self, value: T) -> bool:
        """Store ``value`` and return whether an older value was replaced."""

        with self._lock:
            replaced_value = self._value is not _EMPTY
            if replaced_value:
                self._replacements += 1
            self._value = value
            return replaced_value

    def pop(self) -> T | None:
        """Atomically remove and return the current value, if present."""

        with self._lock:
            if self._value is _EMPTY:
                return None
            value = self._value
            self._value = _EMPTY
            return value  # type: ignore[return-value]

    def clear(self) -> None:
        with self._lock:
            self._value = _EMPTY

    @property
    def replacements(self) -> int:
        with self._lock:
            return self._replacements


def action_from_flags(*, left: bool, right: bool, jump: bool, down: bool) -> int:
    """Map held-key flags to the exact CoinRun action table.

    Directional movement has priority over DOWN and a jump modifier creates
    the corresponding diagonal action.  If contradictory LEFT and RIGHT keys
    are both held, RIGHT wins deterministically, matching the original demo.
    """

    if right and jump:
        return 4
    if left and jump:
        return 5
    if right:
        return 1
    if left:
        return 2
    if jump:
        return 3
    if down:
        return 6
    return 0


def action_from_pressed(pressed: Any, pygame_module: Any) -> int:
    """Adapt ``pygame.key.get_pressed()`` to :func:`action_from_flags`."""

    return action_from_flags(
        left=bool(pressed[pygame_module.K_LEFT]),
        right=bool(pressed[pygame_module.K_RIGHT]),
        jump=bool(pressed[pygame_module.K_UP] or pressed[pygame_module.K_SPACE]),
        down=bool(pressed[pygame_module.K_DOWN]),
    )


def websocket_url_with_token(url: str, token: str) -> str:
    """Return a validated ws/wss URL with exactly one ``token`` query item."""

    if not isinstance(token, str) or not token:
        raise ValueError("the WebSocket token must not be empty")

    parts = urlsplit(url)
    if parts.scheme.lower() not in {"ws", "wss"}:
        raise ValueError("--url must use the ws:// or wss:// scheme")
    if not parts.netloc:
        raise ValueError("--url must include a WebSocket host")
    if parts.fragment:
        raise ValueError("--url must not contain a fragment")

    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
             if key.lower() != "token"]
    query.append(("token", token))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def redact_sensitive(text: str, token: str) -> str:
    """Remove raw and URL-encoded forms of a token from diagnostic text."""

    safe = str(text)
    candidates = {token, quote(token, safe=""), quote_plus(token, safe="")}
    for candidate in sorted((item for item in candidates if item), key=len, reverse=True):
        safe = safe.replace(candidate, "<redacted>")
    return re.sub(r"(?i)(token=)[^&\s]+", r"\1<redacted>", safe)


def redacted_websocket_url(url: str) -> str:
    """Return a URL suitable for display without exposing a query token."""

    return re.sub(r"(?i)(token=)[^&\s#]*", r"\1<redacted>", url)


def action_to_frame_ms(client_sent_ns: int, client_received_ns: int) -> float | None:
    """Compute round-trip action-to-frame time using one machine's clock."""

    if client_sent_ns <= 0 or client_received_ns < client_sent_ns:
        return None
    return (client_received_ns - client_sent_ns) / 1_000_000.0


def skipped_sequences(previous_seq: int | None, current_seq: int) -> int:
    """Count sent actions superseded between two server-echoed sequences."""

    if current_seq < 0:
        raise ValueError("current_seq must be non-negative")
    if previous_seq is None:
        # Client sequences begin at zero.  A first echo of N means 0..N-1
        # were replaced before inference selected an action.
        return current_seq
    if current_seq <= previous_seq:
        return 0
    return max(0, current_seq - previous_seq - 1)


def cumulative_counter_delta(previous_value: int, reported_value: Any) -> tuple[int, int]:
    """Return ``(new_events, new_baseline)`` for a remote cumulative counter.

    A smaller valid value denotes a new server session.  Invalid optional
    metadata is ignored because the required frame schema was already fully
    validated by :func:`protocol.unpack_frame`.
    """

    if (isinstance(reported_value, bool) or not isinstance(reported_value, int)
            or reported_value < 0):
        return 0, previous_value
    if reported_value >= previous_value:
        return reported_value - previous_value, reported_value
    return reported_value, reported_value


@dataclass(frozen=True)
class ConnectionSnapshot:
    connected: bool = False
    phase: str = "Disconnected"
    gpu_model: str = "waiting for server"
    inference_steps: int | None = None
    context_frames: int | None = None
    reconnections: int = 0
    websocket_errors: int = 0
    sent_actions: int = 0
    server_actions_replaced: int = 0
    server_frames_discarded: int = 0
    reset_acks: int = 0
    last_pong_rtt_ms: float | None = None
    last_error: str = ""


class _ConnectionState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = ConnectionSnapshot()

    def update(self, **changes: Any) -> None:
        with self._lock:
            self._snapshot = replace(self._snapshot, **changes)

    def add(self, **deltas: int) -> None:
        with self._lock:
            changes = {
                field: getattr(self._snapshot, field) + amount
                for field, amount in deltas.items()
            }
            self._snapshot = replace(self._snapshot, **changes)

    def snapshot(self) -> ConnectionSnapshot:
        with self._lock:
            return self._snapshot


class NetworkClient:
    """Own the reconnecting asynchronous WebSocket client in one thread."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        reconnect_initial: float = DEFAULT_RECONNECT_INITIAL_SECONDS,
        reconnect_max: float = DEFAULT_RECONNECT_MAX_SECONDS,
    ) -> None:
        # Validate without storing an authenticated URL.  It is constructed
        # only inside the network coroutine and never logged.
        websocket_url_with_token(url, token)
        self._url = url
        self._token = token
        self._reconnect_initial = reconnect_initial
        self._reconnect_max = reconnect_max

        self.actions: LatestSlot[int] = LatestSlot()
        self.frames: LatestSlot[dict[str, Any]] = LatestSlot()
        self._state = _ConnectionState()
        self._stop = threading.Event()
        self._reset_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._client_seq = 0
        self._connections = 0
        self._last_echoed_client_seq: int | None = None
        self._last_reported_actions_replaced = 0
        self._last_reported_frames_discarded = 0

    @property
    def state(self) -> ConnectionSnapshot:
        return self._state.snapshot()

    @property
    def actions_replaced(self) -> int:
        # Local slot replacements and sent-but-not-selected actions are
        # disjoint sets, so their sum doesn't double-count.
        return self.actions.replacements + self.state.server_actions_replaced

    @property
    def frames_discarded(self) -> int:
        return self.frames.replacements + self.state.server_frames_discarded

    def publish_action(self, action_id: int) -> None:
        if action_id not in ACTION_NAMES:
            raise ValueError(f"invalid action id: {action_id}")
        self.actions.put(action_id)

    def request_reset(self) -> None:
        self._reset_requested.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("network thread is already running")
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="genie-websocket-client",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 4.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                print("[network] shutdown timed out; daemon thread will exit with the process",
                      file=sys.stderr)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run_forever())
        except Exception as exc:  # Protect the GUI from an unexpected loop failure.
            message = self._safe_error(exc)
            self._state.add(websocket_errors=1)
            self._state.update(connected=False, phase="Network thread stopped", last_error=message)
            print(f"[network] fatal {type(exc).__name__}: {message}", file=sys.stderr)

    def _safe_error(self, exc: BaseException) -> str:
        message = str(exc).strip() or type(exc).__name__
        return redact_sensitive(message, self._token)

    async def _run_forever(self) -> None:
        next_backoff = self._reconnect_initial
        try:
            while not self._stop.is_set():
                self._state.update(connected=False, phase="Connecting")
                connections_before = self._connections
                attempt_started = time.monotonic()
                error: BaseException | None = None

                try:
                    await self._connect_once()
                    if not self._stop.is_set():
                        error = ConnectionError("the remote peer closed the WebSocket")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    error = exc
                finally:
                    self._state.update(connected=False)

                if self._stop.is_set():
                    break

                if error is not None:
                    message = self._safe_error(error)
                    self._state.add(websocket_errors=1)
                    self._state.update(last_error=message)
                    print(f"[network] {type(error).__name__}: {message}", file=sys.stderr)

                connection_lifetime = time.monotonic() - attempt_started
                was_established = self._connections > connections_before
                if was_established and connection_lifetime >= 5.0:
                    retry_in = self._reconnect_initial
                    next_backoff = min(self._reconnect_max, self._reconnect_initial * 2.0)
                else:
                    retry_in = next_backoff
                    next_backoff = min(self._reconnect_max, next_backoff * 2.0)

                self._state.update(phase=f"Disconnected; retry in {retry_in:.1f}s")
                await self._interruptible_sleep(retry_in)
        finally:
            self._state.update(connected=False, phase="Stopped" if self._stop.is_set()
                               else "Disconnected")

    async def _interruptible_sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.1, remaining))

    async def _connect_once(self) -> None:
        # Keep the optional networking dependency out of module import time so
        # pure mapping/slot helpers remain usable in lightweight unit tests.
        import websockets

        authenticated_url = websocket_url_with_token(self._url, self._token)
        async with websockets.connect(
            authenticated_url,
            open_timeout=HELLO_TIMEOUT_SECONDS,
            close_timeout=2.0,
            ping_interval=20.0,
            ping_timeout=20.0,
            max_size=1 << 20,
            max_queue=1,
            compression=None,
        ) as websocket:
            raw_hello = await asyncio.wait_for(
                websocket.recv(), timeout=HELLO_TIMEOUT_SECONDS
            )
            if not isinstance(raw_hello, str):
                raise ProtocolError("server must send the hello message as JSON text")
            hello = decode_control_message(
                raw_hello,
                allowed_types={"hello"},
                allow_extra_fields=True,
            )
            if hello["protocol_version"] != PROTOCOL_VERSION:
                raise ProtocolError(
                    f"server protocol {hello['protocol_version']} is incompatible with "
                    f"client protocol {PROTOCOL_VERSION}"
                )

            # A reset is mandatory on every newly established transport.  It
            # is harmless on the first connection and prevents a reconnect
            # from silently continuing any server-side context.
            self.actions.clear()
            self._reset_requested.clear()
            await websocket.send(encode_control_message(make_reset()))

            reconnection = self._connections > 0
            self._connections += 1
            self._last_reported_actions_replaced = 0
            self._last_reported_frames_discarded = 0
            self._state.update(
                connected=True,
                phase="Connected",
                gpu_model=hello["gpu_model"],
                inference_steps=hello["inference_steps"],
                context_frames=hello["context_frames"],
                reconnections=self._connections - 1,
                last_error="",
            )
            if reconnection:
                print("[network] WebSocket reconnected; session reset requested", file=sys.stderr)

            sender = asyncio.create_task(self._send_loop(websocket), name="action-sender")
            receiver = asyncio.create_task(self._receive_loop(websocket), name="frame-receiver")
            done, pending = await asyncio.wait(
                {sender, receiver}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    exception = task.exception()
                    if exception is not None:
                        raise exception

    async def _send_loop(self, websocket: Any) -> None:
        while not self._stop.is_set():
            if self._reset_requested.is_set():
                self._reset_requested.clear()
                self.actions.clear()
                await websocket.send(encode_control_message(make_reset()))

            action_id = self.actions.pop()
            if action_id is None:
                await asyncio.sleep(1.0 / 240.0)
                continue

            client_seq = self._client_seq
            self._client_seq += 1
            client_sent_ns = time.monotonic_ns()
            message = make_action(action_id, client_seq, client_sent_ns)
            await websocket.send(encode_control_message(message))
            self._state.add(sent_actions=1)

    async def _receive_loop(self, websocket: Any) -> None:
        async for payload in websocket:
            received_ns = time.monotonic_ns()
            if isinstance(payload, bytes):
                frame = unpack_frame(payload)
                latency_ms = action_to_frame_ms(frame["client_sent_ns"], received_ns)
                frame["client_received_ns"] = received_ns
                frame["action_to_frame_ms"] = latency_ms

                current_seq = frame["client_seq"]
                skipped = skipped_sequences(self._last_echoed_client_seq, current_seq)
                if (self._last_echoed_client_seq is None
                        or current_seq > self._last_echoed_client_seq):
                    self._last_echoed_client_seq = current_seq
                if "actions_replaced" in frame:
                    delta, self._last_reported_actions_replaced = cumulative_counter_delta(
                        self._last_reported_actions_replaced,
                        frame["actions_replaced"],
                    )
                    if delta:
                        self._state.add(server_actions_replaced=delta)
                elif skipped:
                    # The required v1 frame schema doesn't include counters;
                    # sequence gaps provide a useful exact fallback for sent
                    # actions that weren't selected by inference.
                    self._state.add(server_actions_replaced=skipped)

                if "frames_discarded" in frame:
                    delta, self._last_reported_frames_discarded = cumulative_counter_delta(
                        self._last_reported_frames_discarded,
                        frame["frames_discarded"],
                    )
                    if delta:
                        self._state.add(server_frames_discarded=delta)

                self.frames.put(frame)
                continue

            message = decode_control_message(
                payload,
                allowed_types={"hello", "pong", "error", "reset_ack"},
                allow_extra_fields=True,
            )
            message_type = message["type"]
            if message_type == "pong":
                rtt_ms = action_to_frame_ms(message["client_sent_ns"], received_ns)
                self._state.update(last_pong_rtt_ms=rtt_ms)
            elif message_type == "reset_ack":
                self._state.add(reset_acks=1)
            elif message_type == "error":
                server_error = redact_sensitive(
                    f"server {message['code']}: {message['message']}", self._token
                )
                self._state.update(last_error=server_error)
                if message.get("fatal", False):
                    raise RuntimeError(server_error)
            elif message_type == "hello":
                # A second hello is valid only as informational metadata; the
                # transport itself remains the same.
                self._state.update(gpu_model=message["gpu_model"])


def _format_number(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "--"
    return f"{value:.1f}{suffix}"


def _truncate(text: str, length: int) -> str:
    if len(text) <= length:
        return text
    return text[: max(0, length - 1)] + "…"


def _inference_fps(frame: dict[str, Any] | None) -> float | None:
    if not frame:
        return None
    inference_ms = float(frame.get("server_inference_ms", 0.0))
    if inference_ms <= 0:
        inference_ms = float(frame.get("server_frame_interval_ms", 0.0))
    return 1000.0 / inference_ms if inference_ms > 0 else None


def run_gui(args: argparse.Namespace, pygame: Any) -> int:
    pygame.init()
    display_size = FRAME_WIDTH * args.display_scale
    try:
        screen = pygame.display.set_mode((display_size, display_size))
    except pygame.error as exc:
        pygame.quit()
        print(f"ERROR: Pygame could not open a local window: {exc}", file=sys.stderr)
        return 2

    pygame.display.set_caption("GenieRedux-G CoinRun — remote WebSocket client")
    font_size = max(15, min(20, display_size // 28))
    font = pygame.font.SysFont("consolas", font_size)
    clock = pygame.time.Clock()

    network = NetworkClient(
        args.url,
        args.token,
        reconnect_initial=args.reconnect_initial,
        reconnect_max=args.reconnect_max,
    )
    network.start()

    rendered_frame = pygame.Surface((display_size, display_size))
    rendered_frame.fill((20, 22, 28))
    last_frame: dict[str, Any] | None = None
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        network.request_reset()

            pressed = pygame.key.get_pressed()
            action_id = action_from_pressed(pressed, pygame)
            network.publish_action(action_id)

            incoming = network.frames.pop()
            if incoming is not None:
                last_frame = incoming
                raw_surface = pygame.image.frombytes(
                    incoming["rgb"],
                    (incoming["width"], incoming["height"]),
                    "RGB",
                )
                # pygame.transform.scale is nearest-neighbor for this integer
                # enlargement and only changes the local display surface.
                rendered_frame = pygame.transform.scale(
                    raw_surface, (display_size, display_size)
                )

            screen.blit(rendered_frame, (0, 0))
            snapshot = network.state
            inference_ms = (float(last_frame["server_inference_ms"])
                            if last_frame is not None else None)
            latency_ms = (last_frame.get("action_to_frame_ms")
                          if last_frame is not None else None)
            frame_seq = last_frame["frame_seq"] if last_frame is not None else "--"

            websocket_label = snapshot.phase
            if snapshot.connected:
                websocket_label += f" (reconnections: {snapshot.reconnections})"
            lines = [
                f"GPU remota: {_truncate(snapshot.gpu_model, 48)}",
                f"Acción actual: {action_id} — {ACTION_NAMES[action_id]}",
                f"Frame sequence: {frame_seq}",
                f"Inferencia del servidor: {_format_number(inference_ms, ' ms')}",
                f"FPS de inferencia: {_format_number(_inference_fps(last_frame))}",
                f"Latencia action-to-frame: {_format_number(latency_ms, ' ms')}",
                f"WebSocket: {_truncate(websocket_label, 52)}",
                (f"Acciones sustituidas: {network.actions_replaced} "
                 f"(local/remoto {network.actions.replacements}/"
                 f"{snapshot.server_actions_replaced})"),
                (f"Frames descartados: {network.frames_discarded} "
                 f"(local/remoto {network.frames.replacements}/"
                 f"{snapshot.server_frames_discarded})"),
            ]
            if snapshot.last_error:
                lines.append(f"Último error: {_truncate(snapshot.last_error, 52)}")

            line_height = font.get_linesize()
            panel_height = min(display_size, 10 + line_height * len(lines))
            panel = pygame.Surface((display_size, panel_height), pygame.SRCALPHA)
            panel.fill((0, 0, 0, 178))
            screen.blit(panel, (0, 0))
            for index, line in enumerate(lines):
                color = (235, 240, 245)
                if line.startswith("WebSocket:"):
                    color = (105, 235, 140) if snapshot.connected else (255, 170, 100)
                elif line.startswith("Último error:"):
                    color = (255, 135, 125)
                screen.blit(font.render(line, True, color), (7, 5 + index * line_height))

            hint = font.render("R: reset   ESC: cerrar", True, (245, 245, 245))
            hint_bg = pygame.Surface(
                (hint.get_width() + 10, hint.get_height() + 6), pygame.SRCALPHA
            )
            hint_bg.fill((0, 0, 0, 145))
            hint_y = max(0, display_size - hint_bg.get_height())
            screen.blit(hint_bg, (0, hint_y))
            screen.blit(hint, (5, hint_y + 3))

            pygame.display.flip()
            clock.tick(GUI_FPS)
    finally:
        network.stop()
        pygame.quit()
    return 0


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local 60 Hz Pygame UI for a remote GenieRedux-G WebSocket server"
    )
    parser.add_argument("--url", required=True, help="ws:// or wss:// server URL ending in /ws")
    parser.add_argument(
        "--token",
        default=os.environ.get("GENIE_WS_TOKEN"),
        help="WebSocket token (defaults to GENIE_WS_TOKEN; never logged)",
    )
    parser.add_argument("--display-scale", type=_positive_int, default=DEFAULT_DISPLAY_SCALE)
    parser.add_argument(
        "--reconnect-initial",
        type=_positive_float,
        default=DEFAULT_RECONNECT_INITIAL_SECONDS,
        metavar="SECONDS",
    )
    parser.add_argument(
        "--reconnect-max",
        type=_positive_float,
        default=DEFAULT_RECONNECT_MAX_SECONDS,
        metavar="SECONDS",
    )
    args = parser.parse_args(argv)
    if not args.token:
        parser.error("--token is required (or set GENIE_WS_TOKEN)")
    if args.reconnect_max < args.reconnect_initial:
        parser.error("--reconnect-max must be >= --reconnect-initial")
    try:
        websocket_url_with_token(args.url, args.token)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import pygame
        import websockets  # noqa: F401 - dependency preflight before opening the GUI
    except ImportError as exc:
        print(
            f"ERROR: missing client dependency {exc.name!r}. "
            "Run: pip install -r requirements_client.txt",
            file=sys.stderr,
        )
        return 2

    print(
        f"Starting local Pygame client for {redacted_websocket_url(args.url)} "
        "(authentication token is not logged)."
    )
    return run_gui(args, pygame)


if __name__ == "__main__":
    raise SystemExit(main())
