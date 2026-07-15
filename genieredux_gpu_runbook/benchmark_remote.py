#!/usr/bin/env python3
"""Benchmark GenieRedux-G through its remote WebSocket protocol.

The benchmark sends the fixed action sequence required by the runbook and
uses only the client's monotonic clock for action-to-frame latency.  Server
durations are reported separately; no timestamp from the server is ever
subtracted from a timestamp from this client.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import websockets
except ImportError:  # Keep --help and pure report helpers usable for diagnostics.
    websockets = None  # type: ignore[assignment]

from protocol import (
    FRAME_CHANNELS,
    FRAME_HEIGHT,
    FRAME_NBYTES,
    FRAME_WIDTH,
    PROTOCOL_VERSION,
    ProtocolError,
    decode_control_message,
    encode_control_message,
    make_action,
    make_ping,
    make_reset,
    unpack_frame,
)


ACTION_SEQUENCE = (1, 1, 1, 4, 1, 0, 2, 3, 0, 1)
BASE_INFERENCE_STEPS = 25
BASE_CONTEXT_FRAMES = 8
BASE_PRECISION = "fp32"
BASE_MASK_SCHEDULE = "cosine"
BASE_SAMPLE_TEMPERATURE = 1.0
REPORT_SCHEMA_VERSION = 1


class BenchmarkError(RuntimeError):
    """A benchmark run cannot continue without producing misleading data."""


class ServerReportedError(BenchmarkError):
    """The server returned a protocol-level error message."""


class RecoverableTransportTimeout(TimeoutError):
    """A transport wait expired and may succeed after reconnecting/resetting."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def percentile(values: Sequence[float], probability: float) -> float | None:
    """Linearly interpolated percentile (NumPy's default definition)."""

    if not values:
        return None
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0,1]")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def metric_stats(values: Sequence[float]) -> dict[str, int | float | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }
    return {
        "count": len(finite),
        "min": min(finite),
        "max": max(finite),
        "mean": sum(finite) / len(finite),
        "p50": percentile(finite, 0.50),
        "p95": percentile(finite, 0.95),
        "p99": percentile(finite, 0.99),
    }


def _json_safe(value: Any) -> Any:
    """Recursively remove non-finite/non-JSON values before strict encoding."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def write_json_report(report: Mapping[str, Any], output: str | Path) -> Path:
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _json_safe(report)
    encoded = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        # A parse round-trip catches accidental truncation or invalid JSON before replace.
        json.loads(temporary.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        temporary.replace(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return output_path


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON number {value}")


def _parse_ws_url(url: str) -> urllib.parse.SplitResult:
    try:
        parsed = urllib.parse.urlsplit(url)
        # Accessing .port also validates malformed/non-numeric ports.
        _ = parsed.port
    except ValueError as exc:
        raise BenchmarkError(f"Invalid WebSocket URL: {exc}") from exc
    if parsed.scheme.casefold() not in {"ws", "wss"}:
        raise BenchmarkError("WebSocket URL must start with ws:// or wss://.")
    if not parsed.hostname:
        raise BenchmarkError("WebSocket URL has no hostname.")
    return parsed


def _url_token(url: str) -> str | None:
    parsed = _parse_ws_url(url)
    for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        if key.casefold() == "token" and value:
            return value
    return None


def authenticated_ws_url(url: str, token: str) -> str:
    parsed = _parse_ws_url(url)
    query = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if key.casefold() != "token"
    ]
    query.append(("token", token))
    return urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(query)))


def redacted_url(url: str) -> str:
    """Return a printable URL with tokens, passwords, and all query values hidden."""

    try:
        parsed = _parse_ws_url(url)
    except BenchmarkError:
        return "<invalid WebSocket URL>"
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        port = f":{parsed.port}" if parsed.port is not None else ""
    except ValueError:
        port = ""
    user_marker = "<redacted>@" if parsed.username is not None else ""
    netloc = f"{user_marker}{hostname}{port}"
    query = "<redacted>" if parsed.query else ""
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, query, ""))


def redact_text(text: Any, *, token: str | None = None, authenticated_url: str | None = None) -> str:
    result = str(text)
    if authenticated_url:
        result = result.replace(authenticated_url, redacted_url(authenticated_url))
    if token:
        for secret in {token, urllib.parse.quote(token, safe=""), urllib.parse.quote_plus(token)}:
            if secret:
                result = result.replace(secret, "<redacted>")
    result = re.sub(r"(?i)(token=)[^&\s'\"]+", r"\1<redacted>", result)
    return result


def endpoint_url(websocket_url: str, endpoint: str) -> str:
    """Map ``.../ws`` to sibling ``.../health`` or ``.../config``."""

    parsed = _parse_ws_url(websocket_url)
    scheme = "https" if parsed.scheme.casefold() == "wss" else "http"
    path = parsed.path.rstrip("/")
    if path.casefold().endswith("/ws"):
        path = path[:-3]
    elif path.casefold() == "ws":
        path = ""
    endpoint_path = f"{path}/{endpoint.lstrip('/')}"
    return urllib.parse.urlunsplit((scheme, parsed.netloc, endpoint_path, "", ""))


def fetch_json_endpoint(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        method="GET",
        headers={"Accept": "application/json", "User-Agent": "genieredux-remote-benchmark/1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get_content_type()
            payload = response.read(1024 * 1024 + 1)
            status = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        raise BenchmarkError(f"HTTP {exc.code} from {url}") from exc
    except urllib.error.URLError as exc:
        raise BenchmarkError(f"Could not reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise BenchmarkError(f"Timed out fetching {url}") from exc
    if status != 200:
        raise BenchmarkError(f"HTTP {status} from {url}")
    if len(payload) > 1024 * 1024:
        raise BenchmarkError(f"JSON response from {url} exceeds 1 MiB")
    if content_type not in {"application/json", "text/json", "text/plain"}:
        raise BenchmarkError(f"Unexpected content type {content_type!r} from {url}")
    try:
        decoded = json.loads(payload.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise BenchmarkError(f"Invalid JSON from {url}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise BenchmarkError(f"Expected a JSON object from {url}, got {type(decoded).__name__}")
    return decoded


async def collect_http_metadata(
    websocket_url: str, timeout: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    health: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    warnings: list[str] = []
    for name in ("health", "config"):
        url = endpoint_url(websocket_url, name)
        try:
            value = await asyncio.to_thread(fetch_json_endpoint, url, timeout)
        except Exception as exc:
            warnings.append(redact_text(f"Could not collect /{name}: {exc}"))
            continue
        if name == "health":
            health = value
        else:
            config = value
    return health, config, warnings


def baseline_violations(
    health: Mapping[str, Any] | None, config: Mapping[str, Any] | None
) -> list[str]:
    """Return known deviations from the quality-preserving baseline."""

    violations: list[str] = []
    sources = [source for source in (config, health) if source]
    checks: tuple[tuple[str, Any], ...] = (
        ("inference_steps", BASE_INFERENCE_STEPS),
        ("context_frames", BASE_CONTEXT_FRAMES),
        ("precision", BASE_PRECISION),
        ("tf32_enabled", False),
        ("mask_schedule", BASE_MASK_SCHEDULE),
        ("sample_temperature", BASE_SAMPLE_TEMPERATURE),
        ("torch_compile", False),
        ("mixed_precision", False),
    )
    for key, expected in checks:
        observed = next((source[key] for source in sources if key in source), None)
        if observed is not None and observed != expected:
            violations.append(f"{key}={observed!r}; baseline requires {expected!r}")

    if health:
        if health.get("status") not in (None, "ok"):
            violations.append(f"health status is {health.get('status')!r}, not 'ok'")
        if health.get("model_loaded") is False:
            violations.append("health reports model_loaded=false")
    return violations


def audit_completeness_issues(
    health: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None,
    hello: Mapping[str, Any] | None,
) -> list[str]:
    """List missing evidence that prevents declaring a real benchmark valid."""

    issues: list[str] = []
    if health is None:
        issues.append("health metadata is unavailable")
    else:
        if health.get("benchmark_valid") is not True:
            issues.append("/health does not explicitly report benchmark_valid=true")
        if health.get("status") != "ok":
            issues.append("/health does not explicitly report status='ok'")
        if health.get("model_loaded") is not True:
            issues.append("/health does not explicitly report model_loaded=true")

    if config is None:
        issues.append("config metadata is unavailable")
    else:
        if config.get("benchmark_valid") is not True:
            issues.append("/config does not explicitly report benchmark_valid=true")
        hashes = config.get("checkpoint_hashes")
        if not isinstance(hashes, Mapping):
            issues.append("checkpoint_hashes is unavailable")
        else:
            for key in ("tokenizer_sha256", "guided_sha256"):
                digest = hashes.get(key)
                if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
                    issues.append(f"{key} is not a complete SHA-256 digest")
        commit = config.get("git_commit")
        if not isinstance(commit, str) or re.fullmatch(r"[0-9a-fA-F]{7,64}", commit) is None:
            issues.append("git_commit is unavailable or not a hexadecimal Git object ID")

    prime_context_sha256 = _first_present(
        (config, "prime_context_sha256"), (health, "prime_context_sha256")
    )
    if (
        not isinstance(prime_context_sha256, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", prime_context_sha256) is None
    ):
        issues.append("prime_context_sha256 is not a complete SHA-256 digest")

    gpu_model = _first_present(
        (health, "gpu_model"), (config, "gpu_model"), (hello, "gpu_model")
    )
    if not isinstance(gpu_model, str) or not gpu_model.strip():
        issues.append("exact GPU model is unavailable")
    mig_detected = _first_present((health, "mig_detected"), (config, "mig_detected"))
    if not isinstance(mig_detected, bool):
        issues.append("MIG detection result is unavailable or not boolean")
    if hello is None:
        issues.append("WebSocket hello metadata is unavailable")
    return issues


def _require_baseline_hello(hello: Mapping[str, Any]) -> None:
    expected = {
        "protocol_version": PROTOCOL_VERSION,
        "inference_steps": BASE_INFERENCE_STEPS,
        "context_frames": BASE_CONTEXT_FRAMES,
        "width": FRAME_WIDTH,
        "height": FRAME_HEIGHT,
        "channels": FRAME_CHANNELS,
    }
    mismatches = [
        f"{key}={hello.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if hello.get(key) != value
    ]
    if mismatches:
        raise BenchmarkError("Server hello is not the required baseline: " + "; ".join(mismatches))


def _extra_counter(frame: Mapping[str, Any], name: str) -> int:
    value = frame.get(name, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BenchmarkError(f"Frame extra field {name!r} must be a non-negative integer, got {value!r}")
    return value


def _extra_peak_vram(frame: Mapping[str, Any]) -> float | None:
    value = frame.get("peak_vram_used_gb")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(f"peak_vram_used_gb must be numeric, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise BenchmarkError(f"peak_vram_used_gb must be finite and non-negative, got {value!r}")
    return result


@dataclass
class RunState:
    frames_requested: int
    started_at_utc: str = field(default_factory=utc_now)
    completed_at_utc: str | None = None
    status: str = "running"
    failure: str | None = None
    frames_received: int = 0
    actions_sent: int = 0
    next_client_seq: int = 0
    connection_attempts: int = 0
    reconnections: int = 0
    websocket_error_details: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    hello: dict[str, Any] | None = None
    hello_history: list[dict[str, Any]] = field(default_factory=list)
    server_inference_ms: list[float] = field(default_factory=list)
    action_to_frame_ms: list[float] = field(default_factory=list)
    approximate_overhead_ms: list[float] = field(default_factory=list)
    server_frame_interval_ms: list[float] = field(default_factory=list)
    client_interarrival_ms: list[float] = field(default_factory=list)
    ping_rtt_ms: list[float] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    client_frames_discarded: int = 0
    server_actions_replaced: int = 0
    server_frames_discarded: int = 0
    peak_vram_used_gb: float | None = None
    benchmark_started_ns: int | None = None
    benchmark_finished_ns: int | None = None
    last_frame_received_ns: int | None = None

    def record_ws_error(self, message: str) -> None:
        self.websocket_error_details.append(message)


async def _recv_with_timeout(websocket: Any, timeout: float, phase: str) -> str | bytes:
    try:
        return await asyncio.wait_for(websocket.recv(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise RecoverableTransportTimeout(
            f"Timed out after {timeout:g}s while waiting for {phase}"
        ) from exc


async def _expect_hello(websocket: Any, timeout: float) -> dict[str, Any]:
    payload = await _recv_with_timeout(websocket, timeout, "server hello")
    if not isinstance(payload, str):
        raise BenchmarkError("Server sent binary data before its JSON hello message")
    try:
        message = decode_control_message(payload)
    except ProtocolError as exc:
        raise BenchmarkError(f"Invalid server hello: {exc}") from exc
    if message["type"] == "error":
        raise ServerReportedError(
            f"Server rejected the connection ({message.get('code', 'error')}): {message.get('message', '')}"
        )
    if message["type"] != "hello":
        raise BenchmarkError(f"Expected server hello, received {message['type']!r}")
    _require_baseline_hello(message)
    return message


async def _measure_ping(websocket: Any, timeout: float) -> float:
    sent_ns = time.perf_counter_ns()
    await websocket.send(encode_control_message(make_ping(sent_ns)))
    payload = await _recv_with_timeout(websocket, timeout, "pong")
    received_ns = time.perf_counter_ns()
    if not isinstance(payload, str):
        raise BenchmarkError("Server sent a binary frame while a pong was expected")
    try:
        message = decode_control_message(payload)
    except ProtocolError as exc:
        raise BenchmarkError(f"Invalid pong response: {exc}") from exc
    if message["type"] == "error":
        raise ServerReportedError(
            f"Server ping error ({message.get('code', 'error')}): {message.get('message', '')}"
        )
    if message["type"] != "pong" or message.get("client_sent_ns") != sent_ns:
        raise BenchmarkError("Server pong did not echo this client's monotonic ping identifier")
    return (received_ns - sent_ns) / 1_000_000.0


async def _reset_session(websocket: Any, timeout: float) -> None:
    await websocket.send(encode_control_message(make_reset()))
    payload = await _recv_with_timeout(websocket, timeout, "reset acknowledgement")
    if not isinstance(payload, str):
        raise BenchmarkError("Server sent a frame before acknowledging reset")
    try:
        message = decode_control_message(payload)
    except ProtocolError as exc:
        raise BenchmarkError(f"Invalid reset response: {exc}") from exc
    if message["type"] == "error":
        raise ServerReportedError(
            f"Server reset error ({message.get('code', 'error')}): {message.get('message', '')}"
        )
    if message["type"] != "reset_ack":
        raise BenchmarkError(f"Expected reset_ack, received {message['type']!r}")


async def _receive_action_frame(
    websocket: Any,
    *,
    expected_client_seq: int,
    expected_action: int,
    sent_ns: int,
    timeout: float,
    state: RunState,
) -> tuple[dict[str, Any], int]:
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RecoverableTransportTimeout(
                f"Timed out after {timeout:g}s waiting for client_seq={expected_client_seq}"
            )
        payload = await _recv_with_timeout(
            websocket, remaining, f"frame for client_seq={expected_client_seq}"
        )
        received_ns = time.perf_counter_ns()

        if isinstance(payload, str):
            try:
                control = decode_control_message(payload)
            except ProtocolError as exc:
                raise BenchmarkError(f"Invalid JSON control response while awaiting frame: {exc}") from exc
            if control["type"] == "error":
                raise ServerReportedError(
                    f"Server frame error ({control.get('code', 'error')}): {control.get('message', '')}"
                )
            # A late pong/reset acknowledgement is harmless but is still diagnostic.
            state.warnings.append(
                f"Ignored unexpected {control['type']!r} control message while awaiting a frame"
            )
            continue

        try:
            frame = unpack_frame(payload)
        except ProtocolError as exc:
            raise BenchmarkError(f"Invalid binary frame payload: {exc}") from exc

        client_seq = frame["client_seq"]
        if client_seq < expected_client_seq:
            state.client_frames_discarded += 1
            continue
        if client_seq > expected_client_seq:
            raise BenchmarkError(
                f"Received future client_seq={client_seq} while awaiting {expected_client_seq}"
            )
        if frame["action_id"] != expected_action:
            raise BenchmarkError(
                f"Frame action_id={frame['action_id']} does not match sent action {expected_action}"
            )
        if frame["client_sent_ns"] != sent_ns:
            raise BenchmarkError(
                "Frame did not echo the client_sent_ns associated with its client_seq; "
                "action-to-frame latency cannot be paired safely"
            )
        if len(frame["rgb"]) != FRAME_NBYTES:
            # unpack_frame already enforces this; keep the invariant visible here.
            raise BenchmarkError(
                f"Frame contains {len(frame['rgb'])} RGB bytes, expected {FRAME_NBYTES}"
            )
        return frame, received_ns


async def run_websocket_benchmark(
    *,
    websocket_url: str,
    token: str,
    state: RunState,
    frame_timeout: float,
    reset_timeout: float,
    max_reconnects: int,
    reconnect_backoff: float,
    progress_every: int,
) -> None:
    if websockets is None:
        raise BenchmarkError("The 'websockets' package is not installed. Run: pip install websockets")

    private_url = authenticated_ws_url(websocket_url, token)
    consecutive_failures = 0

    while state.frames_received < state.frames_requested:
        state.connection_attempts += 1
        connected = False
        current_actions_replaced = 0
        current_frames_discarded = 0
        try:
            async with websockets.connect(
                private_url,
                open_timeout=frame_timeout,
                close_timeout=10,
                ping_interval=20,
                ping_timeout=20,
                max_size=1024 * 1024,
                compression=None,
            ) as websocket:
                connected = True
                consecutive_failures = 0
                if state.connection_attempts > 1:
                    state.reconnections += 1

                hello = await _expect_hello(websocket, reset_timeout)
                if state.hello is None:
                    state.hello = hello
                else:
                    identity_fields = (
                        "gpu_model",
                        "inference_steps",
                        "context_frames",
                        "width",
                        "height",
                        "channels",
                    )
                    changed = [key for key in identity_fields if hello.get(key) != state.hello.get(key)]
                    if changed:
                        raise BenchmarkError(
                            "Server identity/configuration changed after reconnect: " + ", ".join(changed)
                        )
                state.hello_history.append(hello)
                state.ping_rtt_ms.append(await _measure_ping(websocket, reset_timeout))
                # A reset is mandatory on every connection/reconnection.  It prevents
                # silently continuing an autoregressive context after a broken tunnel.
                await _reset_session(websocket, reset_timeout)

                while state.frames_received < state.frames_requested:
                    action_id = ACTION_SEQUENCE[state.frames_received % len(ACTION_SEQUENCE)]
                    client_seq = state.next_client_seq
                    state.next_client_seq += 1
                    sent_ns = time.perf_counter_ns()
                    action_message = make_action(action_id, client_seq, sent_ns)
                    if state.benchmark_started_ns is None:
                        state.benchmark_started_ns = sent_ns
                    await websocket.send(encode_control_message(action_message))
                    state.actions_sent += 1

                    frame, received_ns = await _receive_action_frame(
                        websocket,
                        expected_client_seq=client_seq,
                        expected_action=action_id,
                        sent_ns=sent_ns,
                        timeout=frame_timeout,
                        state=state,
                    )
                    inference_ms = float(frame["server_inference_ms"])
                    action_to_frame_ms = (received_ns - sent_ns) / 1_000_000.0
                    overhead_ms = action_to_frame_ms - inference_ms
                    frame_interval_ms = float(frame["server_frame_interval_ms"])
                    current_actions_replaced = max(
                        current_actions_replaced, _extra_counter(frame, "actions_replaced")
                    )
                    current_frames_discarded = max(
                        current_frames_discarded, _extra_counter(frame, "frames_discarded")
                    )
                    peak_vram = _extra_peak_vram(frame)
                    if peak_vram is not None:
                        state.peak_vram_used_gb = max(state.peak_vram_used_gb or 0.0, peak_vram)

                    if state.last_frame_received_ns is not None:
                        state.client_interarrival_ms.append(
                            (received_ns - state.last_frame_received_ns) / 1_000_000.0
                        )
                    state.last_frame_received_ns = received_ns
                    state.benchmark_finished_ns = received_ns
                    state.server_inference_ms.append(inference_ms)
                    state.action_to_frame_ms.append(action_to_frame_ms)
                    state.approximate_overhead_ms.append(overhead_ms)
                    if frame_interval_ms > 0.0:  # zero is the server's first-frame sentinel
                        state.server_frame_interval_ms.append(frame_interval_ms)
                    state.frames_received += 1
                    state.samples.append(
                        {
                            "sample_index": state.frames_received - 1,
                            "frame_seq": frame["frame_seq"],
                            "client_seq": client_seq,
                            "action_id": action_id,
                            "server_inference_ms": inference_ms,
                            "action_to_frame_ms": action_to_frame_ms,
                            "approximate_overhead_ms": overhead_ms,
                            "server_frame_interval_ms": frame_interval_ms,
                            "rgb_nbytes": len(frame["rgb"]),
                            "rgb_sha256": hashlib.sha256(frame["rgb"]).hexdigest(),
                            "server_actions_replaced": current_actions_replaced,
                            "server_frames_discarded": current_frames_discarded,
                            "peak_vram_used_gb": peak_vram,
                            "mock_model": bool(frame.get("mock_model", False)),
                        }
                    )

                    if progress_every > 0 and (
                        state.frames_received % progress_every == 0
                        or state.frames_received == state.frames_requested
                    ):
                        print(
                            f"frame {state.frames_received:4d}/{state.frames_requested} "
                            f"action={action_id} server={inference_ms:8.2f} ms "
                            f"action-to-frame={action_to_frame_ms:8.2f} ms",
                            flush=True,
                        )

        except (BenchmarkError, ProtocolError) as exc:
            # Protocol/configuration errors are deterministic; reconnecting would
            # only repeat them and could conceal an invalid benchmark.
            message = redact_text(exc, token=token, authenticated_url=private_url)
            state.record_ws_error(message)
            state.failure = message
            break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            message = redact_text(
                f"{type(exc).__name__}: {exc}", token=token, authenticated_url=private_url
            )
            state.record_ws_error(message)
            consecutive_failures += 1
            if state.frames_received >= state.frames_requested:
                break
            # connection_attempts includes the initial connection; every later
            # attempt consumes one item from the explicit reconnect budget.
            if state.connection_attempts - 1 >= max_reconnects:
                state.failure = (
                    f"WebSocket connection failed after {max_reconnects} allowed reconnect(s): {message}"
                )
                break
            delay = min(30.0, reconnect_backoff * (2 ** max(0, consecutive_failures - 1)))
            print(
                f"WebSocket interrupted ({message}); reconnecting in {delay:.1f}s "
                f"with a mandatory context reset...",
                file=sys.stderr,
                flush=True,
            )
            if delay > 0:
                await asyncio.sleep(delay)
        finally:
            if connected:
                state.server_actions_replaced += current_actions_replaced
                state.server_frames_discarded += current_frames_discarded

    state.completed_at_utc = utc_now()
    if state.failure is None and state.frames_received == state.frames_requested:
        state.status = "ok"
    else:
        state.status = "failed"
        if state.failure is None:
            state.failure = (
                f"Received {state.frames_received}/{state.frames_requested} requested frames"
            )


def _first_present(*items: tuple[Mapping[str, Any] | None, str]) -> Any:
    for mapping, key in items:
        if mapping is not None and key in mapping:
            return mapping[key]
    return None


def build_report(
    *,
    state: RunState,
    websocket_url: str,
    health_before: Mapping[str, Any] | None,
    health_after: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if state.benchmark_started_ns is not None and state.benchmark_finished_ns is not None:
        observed_seconds = max(
            0.0, (state.benchmark_finished_ns - state.benchmark_started_ns) / 1_000_000_000.0
        )
    else:
        observed_seconds = 0.0

    inference_stats = metric_stats(state.server_inference_ms)
    inference_mean = inference_stats["mean"]
    fps_inference = (
        1000.0 / float(inference_mean)
        if isinstance(inference_mean, (int, float)) and inference_mean > 0
        else None
    )
    fps_observed = state.frames_received / observed_seconds if observed_seconds > 0 else None

    peak_candidates = [
        value
        for value in (
            state.peak_vram_used_gb,
            _first_present((health_after, "peak_vram_used_gb"), (health_before, "peak_vram_used_gb")),
        )
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    ]
    peak_vram = max(map(float, peak_candidates)) if peak_candidates else None
    server_frames_discarded = state.server_frames_discarded
    total_frames_discarded = server_frames_discarded + state.client_frames_discarded

    audit_health = health_after or health_before
    audit_issues = audit_completeness_issues(audit_health, config, state.hello)
    mock_model = any(bool(sample.get("mock_model")) for sample in state.samples)
    benchmark_valid = bool(
        state.status == "ok"
        and state.frames_received == state.frames_requested
        and not mock_model
        and not baseline_violations(audit_health, config)
        and not audit_issues
    )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "benchmark_type": "GenieRedux-G remote WebSocket baseline",
        "status": state.status,
        "benchmark_valid": benchmark_valid,
        "failure": state.failure,
        "started_at_utc": state.started_at_utc,
        "completed_at_utc": state.completed_at_utc,
        "websocket_url": redacted_url(websocket_url),
        "timing_semantics": {
            "clock": "client time.perf_counter_ns (monotonic)",
            "action_to_frame_ms": "client receive time minus paired client send time",
            "server_inference_ms": "duration reported by the server; no server timestamp is combined with a client timestamp",
            "approximate_overhead_ms": "action_to_frame_ms minus server_inference_ms; includes network, queue wait, scheduling, and serialization",
            "one_way_latency_calculated": False,
        },
        "action_sequence": list(ACTION_SEQUENCE),
        "frames_requested": state.frames_requested,
        "frames_received": state.frames_received,
        "actions_sent": state.actions_sent,
        "actions_replaced": state.server_actions_replaced,
        "frames_discarded": {
            "server": server_frames_discarded,
            "client": state.client_frames_discarded,
            "total": total_frames_discarded,
        },
        "reconnections": state.reconnections,
        "connection_attempts": state.connection_attempts,
        "websocket_errors": {
            "count": len(state.websocket_error_details),
            "details": state.websocket_error_details,
        },
        "gpu_model": _first_present(
            (health_after, "gpu_model"),
            (health_before, "gpu_model"),
            (config, "gpu_model"),
            (state.hello, "gpu_model"),
        ),
        "mig_detected": _first_present(
            (health_after, "mig_detected"),
            (health_before, "mig_detected"),
            (config, "mig_detected"),
        ),
        "peak_vram_used_gb": peak_vram,
        "checkpoint_hashes": config.get("checkpoint_hashes") if config else None,
        "prime_context_sha256": _first_present(
            (config, "prime_context_sha256"),
            (health_after, "prime_context_sha256"),
            (health_before, "prime_context_sha256"),
        ),
        "git_commit": config.get("git_commit") if config else None,
        "model_config": dict(config) if config else None,
        "health_before": dict(health_before) if health_before else None,
        "health_after": dict(health_after) if health_after else None,
        "hello": state.hello,
        "hello_history": state.hello_history,
        "metrics": {
            "server_inference_ms": inference_stats,
            "action_to_frame_ms": metric_stats(state.action_to_frame_ms),
            "approximate_overhead_ms": metric_stats(state.approximate_overhead_ms),
            "server_frame_interval_ms": metric_stats(state.server_frame_interval_ms),
            "client_interarrival_ms": metric_stats(state.client_interarrival_ms),
            "ping_rtt_ms": metric_stats(state.ping_rtt_ms),
            "fps_inference": fps_inference,
            "fps_observed_client": fps_observed,
            "observed_duration_s": observed_seconds,
        },
        "samples": state.samples,
        "warnings": state.warnings,
        "audit_completeness_issues": audit_issues,
    }


async def async_main(args: argparse.Namespace, token: str) -> tuple[dict[str, Any], int]:
    state = RunState(frames_requested=args.frames)
    health_before, config, metadata_warnings = await collect_http_metadata(
        args.url, args.http_timeout
    )
    state.warnings.extend(metadata_warnings)

    violations = baseline_violations(health_before, config)
    if violations:
        state.failure = "Remote server violates the fixed benchmark baseline: " + "; ".join(violations)
        state.status = "failed"
        state.completed_at_utc = utc_now()
    else:
        await run_websocket_benchmark(
            websocket_url=args.url,
            token=token,
            state=state,
            frame_timeout=args.frame_timeout,
            reset_timeout=args.reset_timeout,
            max_reconnects=args.max_reconnects,
            reconnect_backoff=args.reconnect_backoff,
            progress_every=args.progress_every,
        )

    health_after: dict[str, Any] | None = None
    try:
        health_after = await asyncio.to_thread(
            fetch_json_endpoint, endpoint_url(args.url, "health"), args.http_timeout
        )
    except Exception as exc:
        state.warnings.append(redact_text(f"Could not collect final /health: {exc}"))

    # Missing audit fields never become fabricated client-side values and
    # always make the result an explicitly invalid performance benchmark.
    for issue in audit_completeness_issues(health_after or health_before, config, state.hello):
        state.warnings.append(f"Benchmark audit incomplete: {issue}")
    if (health_after or health_before or {}).get("benchmark_valid") is False:
        state.warnings.append("Server uses MockModel; this report is a protocol smoke test, not a real GPU benchmark")

    report = build_report(
        state=state,
        websocket_url=args.url,
        health_before=health_before,
        health_after=health_after,
        config=config,
    )
    return report, 0 if state.status == "ok" else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the GenieRedux remote WebSocket server with the fixed action sequence "
            "[1,1,1,4,1,0,2,3,0,1]."
        )
    )
    parser.add_argument("--url", required=True, help="WebSocket endpoint, e.g. wss://HOST/ws")
    parser.add_argument(
        "--token",
        default=None,
        help="GENIE_WS_TOKEN value (prefer setting the environment variable to avoid shell history)",
    )
    parser.add_argument("--frames", type=int, default=100, help="Frames to receive (default: 100)")
    parser.add_argument(
        "--out",
        default="reports/benchmark_remote.json",
        help="Strict JSON report path (default: reports/benchmark_remote.json)",
    )
    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for one generated frame/connection (default: 120)",
    )
    parser.add_argument(
        "--reset-timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for hello, ping, and reset acknowledgement (default: 15)",
    )
    parser.add_argument(
        "--http-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for /health and /config (default: 10)",
    )
    parser.add_argument(
        "--max-reconnects",
        type=int,
        default=3,
        help="Maximum reconnect attempts after interruption (default: 3)",
    )
    parser.add_argument(
        "--reconnect-backoff",
        type=float,
        default=1.0,
        help="Initial exponential reconnect delay in seconds (default: 1)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print every Nth received frame; 0 disables progress (default: 1)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        _parse_ws_url(args.url)
    except BenchmarkError as exc:
        parser.error(str(exc))
    if args.frames < 1:
        parser.error("--frames must be >= 1")
    if args.frame_timeout <= 0 or args.reset_timeout <= 0 or args.http_timeout <= 0:
        parser.error("timeout values must be > 0")
    if args.max_reconnects < 0:
        parser.error("--max-reconnects must be >= 0")
    if args.reconnect_backoff < 0:
        parser.error("--reconnect-backoff must be >= 0")
    if args.progress_every < 0:
        parser.error("--progress-every must be >= 0")

    token = args.token or os.getenv("GENIE_WS_TOKEN") or _url_token(args.url)
    if not token:
        parser.error("provide --token or set GENIE_WS_TOKEN")

    print(f"Benchmark endpoint: {redacted_url(args.url)}", flush=True)
    print(
        f"Fixed baseline: inference_steps={BASE_INFERENCE_STEPS}, "
        f"context_frames={BASE_CONTEXT_FRAMES}, precision={BASE_PRECISION}, TF32=false",
        flush=True,
    )

    try:
        report, exit_code = asyncio.run(async_main(args, token))
    except KeyboardInterrupt:
        print("ERROR: benchmark interrupted by user", file=sys.stderr)
        return 130
    except Exception as exc:
        # This path is for failures before a RunState report can be finalized.
        message = redact_text(exc, token=token)
        report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "benchmark_type": "GenieRedux-G remote WebSocket baseline",
            "status": "failed",
            "benchmark_valid": False,
            "failure": message,
            "started_at_utc": utc_now(),
            "completed_at_utc": utc_now(),
            "websocket_url": redacted_url(args.url),
            "frames_requested": args.frames,
            "frames_received": 0,
            "websocket_errors": {"count": 1, "details": [message]},
        }
        exit_code = 1

    try:
        output = write_json_report(report, args.out)
    except Exception as exc:
        print(f"ERROR: could not write JSON report: {redact_text(exc, token=token)}", file=sys.stderr)
        return 2

    metrics = report.get("metrics") or {}
    inference = metrics.get("server_inference_ms") or {}
    action_to_frame = metrics.get("action_to_frame_ms") or {}
    print(
        f"Result: status={report.get('status')} frames={report.get('frames_received')}/"
        f"{report.get('frames_requested')} server_p50={inference.get('p50')} ms "
        f"action_to_frame_p50={action_to_frame.get('p50')} ms",
        flush=True,
    )
    print(f"Saved strict JSON report to {output}", flush=True)
    if report.get("failure"):
        print(f"ERROR: {report['failure']}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
