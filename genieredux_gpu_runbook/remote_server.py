"""Headless FastAPI/WebSocket server for GenieRedux-G CoinRun.

The real model is loaded exactly once during application startup.  Every
controller connection gets its own bounded autoregressive state, while a single
thread executor guarantees that at most one GPU inference can run at a time.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import psutil
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from genie_runtime import (
    CHANNELS,
    CONTEXT_FRAMES,
    IMAGE_SIZE,
    INFERENCE_STEPS,
    MASK_SCHEDULE,
    PRECISION,
    SAMPLE_TEMPERATURE,
    GenieRuntime,
    configure_quality_preserving_cuda,
    exact_model_config,
    git_commit,
    tf32_enabled,
    validate_base_configuration,
)
from protocol import (
    ControlMessageError,
    ProtocolError,
    decode_client_message,
    encode_control_message,
    make_error,
    make_hello,
    make_pong,
    make_reset_ack,
    pack_frame,
)


LOGGER = logging.getLogger("genie_remote_server")

DEFAULT_TOKENIZER_CKPT = (
    "checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt"
)
DEFAULT_GUIDED_CKPT = (
    "checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt"
)


class _RedactQueryTokenFilter(logging.Filter):
    """Protect query authentication even with a raw ``uvicorn module:app`` run."""

    _pattern = re.compile(r"(?i)(token=)[^&\s\"']+")

    @classmethod
    def _clean(cls, value: Any) -> Any:
        if isinstance(value, str):
            return cls._pattern.sub(r"\1<redacted>", value)
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._clean(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._clean(item) for item in record.args)
        elif isinstance(record.args, dict):
            record.args = {
                key: self._clean(value) for key, value in record.args.items()
            }
        return True


def _install_token_log_filters() -> None:
    for logger_name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(logger_name)
        if not any(isinstance(item, _RedactQueryTokenFilter) for item in logger.filters):
            logger.addFilter(_RedactQueryTokenFilter())


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerSettings:
    token: str
    tokenizer_ckpt: str = DEFAULT_TOKENIZER_CKPT
    guided_ckpt: str = DEFAULT_GUIDED_CKPT
    inference_steps: int = INFERENCE_STEPS
    context_frames: int = CONTEXT_FRAMES
    prime_context: str | None = "prime_context.pt"
    allow_synthetic_prime: bool = False
    seed: int = 0
    mock_model: bool = False
    mock_inference_ms: float = 5.0

    @classmethod
    def from_environment(cls) -> "ServerSettings":
        prime = os.getenv("GENIE_PRIME_CONTEXT", "prime_context.pt")
        if prime.strip().lower() in {"", "none", "null"}:
            prime = None
        return cls(
            token=os.getenv("GENIE_WS_TOKEN", ""),
            tokenizer_ckpt=os.getenv("GENIE_TOKENIZER_CKPT", DEFAULT_TOKENIZER_CKPT),
            guided_ckpt=os.getenv("GENIE_GUIDED_CKPT", DEFAULT_GUIDED_CKPT),
            inference_steps=int(os.getenv("GENIE_INFERENCE_STEPS", INFERENCE_STEPS)),
            context_frames=int(os.getenv("GENIE_CONTEXT_FRAMES", CONTEXT_FRAMES)),
            prime_context=prime,
            allow_synthetic_prime=_env_flag("GENIE_ALLOW_SYNTHETIC_PRIME"),
            seed=int(os.getenv("GENIE_SEED", "0")),
            mock_model=_env_flag("GENIE_MOCK_MODEL"),
            mock_inference_ms=float(os.getenv("GENIE_MOCK_INFERENCE_MS", "5")),
        )


class MockRuntime:
    """Explicit CPU test double.  Its output is never a performance result."""

    is_mock = True

    def __init__(self, settings: ServerSettings) -> None:
        self.inference_steps = settings.inference_steps
        self.context_frames = settings.context_frames
        self.seed = settings.seed
        self.delay_seconds = max(0.0, settings.mock_inference_ms / 1000.0)
        self.model_load_count = 1
        self.prime_metadata = {
            "source": "MockModel",
            "synthetic": True,
            "warning": "Mock transport test; not GenieRedux inference.",
        }
        self.prime_context_sha256 = "mock"
        self.metadata = SimpleNamespace(
            gpu_model="MockModel CPU (NOT A BENCHMARK)",
            gpu_vram_gb=0.0,
            cuda_version=str(torch.version.cuda or "unavailable"),
            torch_version=str(torch.__version__),
            mig_detected=False,
            mig_listing="",
            tokenizer_checkpoint_sha256="mock",
            guided_checkpoint_sha256="mock",
            git_commit=git_commit(),
        )
        self._initial_frames = self._make_initial_frames()
        self._initial_actions = [0] * settings.context_frames

    def _make_initial_frames(self) -> list[torch.Tensor]:
        frames: list[torch.Tensor] = []
        for index in range(self.context_frames):
            rgb = np.zeros((IMAGE_SIZE, IMAGE_SIZE, CHANNELS), dtype=np.uint8)
            rgb[..., 0] = np.arange(IMAGE_SIZE, dtype=np.uint8)[None, :]
            rgb[..., 1] = np.arange(IMAGE_SIZE, dtype=np.uint8)[:, None]
            rgb[..., 2] = index * 17
            frame = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
            frames.append(frame)
        return frames

    def reset_seed(self, seed: int) -> None:
        self.seed = seed

    def fresh_context(self) -> tuple[list[torch.Tensor], list[int]]:
        return [item.clone() for item in self._initial_frames], list(self._initial_actions)

    def infer_one_frame(
        self, frames: tuple[torch.Tensor, ...], actions: tuple[int, ...]
    ) -> tuple[torch.Tensor, np.ndarray, float]:
        started = time.perf_counter()
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        action = int(actions[-1])
        previous = frames[-1]
        horizontal = {1: 1, 2: -1, 4: 1, 5: -1}.get(action, 0)
        vertical = -1 if action in {3, 4, 5} else (1 if action == 6 else 0)
        frame = torch.roll(previous, shifts=(vertical, horizontal), dims=(1, 2)).clone()
        frame[2].fill_(action / 6.0)
        rgb = (
            frame.clamp(0, 1).permute(1, 2, 0).mul(255).to(torch.uint8).numpy()
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return frame, np.ascontiguousarray(rgb), elapsed_ms

    @property
    def peak_vram_gb(self) -> float:
        return 0.0


@dataclass(frozen=True)
class PendingAction:
    action_id: int
    client_seq: int
    client_sent_ns: int


@dataclass
class SessionState:
    runtime: Any
    context_frames: int
    seed: int
    frames: deque[Any] = field(init=False)
    actions: deque[int] = field(init=False)
    latest_action: int = 0
    pending_action: PendingAction | None = None
    frame_seq: int = 0
    frame_count: int = 0
    actions_replaced: int = 0
    frames_discarded: int = 0
    reset_count: int = 0
    generation: int = 0
    inference_count: int = 0
    inference_total_ms: float = 0.0
    last_frame_monotonic: float | None = None
    reset_requested: bool = False
    closed: bool = False

    def __post_init__(self) -> None:
        self.lock = asyncio.Lock()
        self.work_available = asyncio.Event()
        frames, actions = self.runtime.fresh_context()
        self.frames = deque(frames, maxlen=self.context_frames)
        self.actions = deque(actions, maxlen=self.context_frames)

    async def put_action(self, action: PendingAction) -> None:
        async with self.lock:
            if self.pending_action is not None:
                self.actions_replaced += 1
            self.pending_action = action
            self.latest_action = action.action_id
            self.work_available.set()

    async def request_reset(self) -> None:
        async with self.lock:
            # An action older than reset must never leak into the new context.
            if self.pending_action is not None:
                self.actions_replaced += 1
            self.pending_action = None
            self.reset_requested = True
            self.generation += 1
            self.work_available.set()

    def apply_reset(self) -> None:
        frames, actions = self.runtime.fresh_context()
        self.frames.clear()
        self.frames.extend(frames)
        self.actions.clear()
        self.actions.extend(actions)
        self.runtime.reset_seed(self.seed)
        self.latest_action = 0
        self.frame_seq = 0
        self.frame_count = 0
        self.last_frame_monotonic = None
        self.reset_count += 1


class ControllerGate:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._active = False

    async def claim(self) -> bool:
        async with self._lock:
            if self._active:
                return False
            self._active = True
            return True

    async def release(self) -> None:
        async with self._lock:
            self._active = False


def _health_payload(app: FastAPI) -> dict[str, Any]:
    runtime = app.state.runtime
    metadata = runtime.metadata
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    return {
        "status": "ok",
        "model_loaded": True,
        "model_load_count": runtime.model_load_count,
        "runtime": "mock" if runtime.is_mock else "genie_redux",
        "benchmark_valid": not runtime.is_mock,
        "coinrun_demo_valid": (
            not runtime.is_mock and not bool(runtime.prime_metadata.get("synthetic"))
        ),
        "gpu_model": metadata.gpu_model,
        "gpu_vram_gb": metadata.gpu_vram_gb,
        "peak_vram_used_gb": runtime.peak_vram_gb,
        "process_rss_gb": round(rss_gb, 6),
        "cuda_version": metadata.cuda_version,
        "torch_version": metadata.torch_version,
        "inference_steps": runtime.inference_steps,
        "context_frames": runtime.context_frames,
        "precision": PRECISION,
        "tf32_enabled": tf32_enabled(),
        "mig_detected": metadata.mig_detected,
        "prime_context_synthetic": bool(runtime.prime_metadata.get("synthetic")),
        "prime_context_sha256": runtime.prime_context_sha256,
    }


def _config_payload(app: FastAPI) -> dict[str, Any]:
    runtime = app.state.runtime
    metadata = runtime.metadata
    payload = exact_model_config(
        inference_steps=runtime.inference_steps,
        context_frames=runtime.context_frames,
    )
    payload.update(
        {
            "runtime": "mock" if runtime.is_mock else "genie_redux",
            "benchmark_valid": not runtime.is_mock,
            "coinrun_demo_valid": (
                not runtime.is_mock and not bool(runtime.prime_metadata.get("synthetic"))
            ),
            "gpu_model": metadata.gpu_model,
            "gpu_vram_gb": metadata.gpu_vram_gb,
            "mig_detected": metadata.mig_detected,
            "mig_listing": metadata.mig_listing,
            "checkpoint_hashes": {
                "tokenizer_sha256": metadata.tokenizer_checkpoint_sha256,
                "guided_sha256": metadata.guided_checkpoint_sha256,
            },
            "git_commit": metadata.git_commit,
            "prime_context": runtime.prime_metadata,
            "prime_context_sha256": runtime.prime_context_sha256,
            "model_load_count": runtime.model_load_count,
        }
    )
    return payload


async def _send_control(
    websocket: WebSocket, send_lock: asyncio.Lock, message: dict[str, Any]
) -> None:
    async with send_lock:
        await websocket.send_text(encode_control_message(message))


async def _receiver_loop(
    websocket: WebSocket,
    session: SessionState,
    send_lock: asyncio.Lock,
) -> None:
    while True:
        message = await websocket.receive()
        message_type = message.get("type")
        if message_type == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))
        if message_type != "websocket.receive":
            continue
        payload = message.get("text")
        if payload is None:
            await _send_control(
                websocket,
                send_lock,
                make_error("control_must_be_json", "Control messages must be JSON text."),
            )
            continue
        try:
            control = decode_client_message(payload)
        except ProtocolError as exc:
            await _send_control(
                websocket,
                send_lock,
                make_error("invalid_message", str(exc), fatal=False),
            )
            continue

        control_type = control["type"]
        if control_type == "action":
            await session.put_action(
                PendingAction(
                    action_id=control["action_id"],
                    client_seq=control["client_seq"],
                    client_sent_ns=control["client_sent_ns"],
                )
            )
        elif control_type == "reset":
            await session.request_reset()
        elif control_type == "ping":
            await _send_control(
                websocket,
                send_lock,
                make_pong(control["client_sent_ns"]),
            )


async def _inference_loop(
    app: FastAPI,
    websocket: WebSocket,
    session: SessionState,
    send_lock: asyncio.Lock,
) -> None:
    loop = asyncio.get_running_loop()
    while not session.closed:
        await session.work_available.wait()
        reset_now = False
        action: PendingAction | None = None
        async with session.lock:
            session.work_available.clear()
            if session.reset_requested:
                session.reset_requested = False
                session.apply_reset()
                reset_now = True
            if session.pending_action is not None:
                action = session.pending_action
                session.pending_action = None

        if reset_now:
            await _send_control(
                websocket,
                send_lock,
                make_reset_ack(frame_seq=0),
            )
        if action is None:
            continue

        session.actions.append(action.action_id)
        frame_inputs = tuple(session.frames)
        action_inputs = tuple(session.actions)
        inference_generation = session.generation
        try:
            frame, rgb, inference_ms = await loop.run_in_executor(
                app.state.inference_executor,
                app.state.runtime.infer_one_frame,
                frame_inputs,
                action_inputs,
            )
        except asyncio.CancelledError:
            raise
        except torch.cuda.OutOfMemoryError:
            LOGGER.exception("CUDA out of memory during frame inference")
            await _send_control(
                websocket,
                send_lock,
                make_error(
                    "cuda_out_of_memory",
                    "The GPU ran out of memory; inspect the server traceback.",
                    fatal=True,
                ),
            )
            await websocket.close(code=1011, reason="GPU out of memory")
            return
        except Exception:
            LOGGER.exception("Frame inference failed")
            await _send_control(
                websocket,
                send_lock,
                make_error(
                    "inference_failed",
                    "Frame inference failed; inspect the server traceback.",
                    fatal=True,
                ),
            )
            await websocket.close(code=1011, reason="Inference failed")
            return

        async with session.lock:
            if inference_generation != session.generation:
                # A reset arrived while CUDA was busy.  The work cannot be canceled,
                # but its stale result must not enter or be shown from the new context.
                session.frames_discarded += 1
                continue
            session.frames.append(frame)
        now = time.monotonic()
        interval_ms = (
            0.0
            if session.last_frame_monotonic is None
            else (now - session.last_frame_monotonic) * 1000.0
        )
        session.last_frame_monotonic = now
        session.frame_seq += 1
        session.frame_count += 1
        session.inference_count += 1
        session.inference_total_ms += inference_ms
        frame_payload = pack_frame(
            rgb,
            frame_seq=session.frame_seq,
            action_id=action.action_id,
            client_seq=action.client_seq,
            client_sent_ns=action.client_sent_ns,
            server_inference_ms=inference_ms,
            server_frame_interval_ms=interval_ms,
            extra={
                "actions_replaced": session.actions_replaced,
                "frames_discarded": session.frames_discarded,
                "peak_vram_used_gb": app.state.runtime.peak_vram_gb,
                "mock_model": bool(app.state.runtime.is_mock),
            },
        )
        try:
            async with send_lock:
                await websocket.send_bytes(frame_payload)
        except (RuntimeError, WebSocketDisconnect):
            return


def create_app(
    settings: ServerSettings | None = None,
    *,
    runtime: Any | None = None,
) -> FastAPI:
    settings = settings or ServerSettings.from_environment()
    validate_base_configuration(
        inference_steps=settings.inference_steps,
        context_frames=settings.context_frames,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _install_token_log_filters()
        if not settings.token:
            raise RuntimeError(
                "GENIE_WS_TOKEN is empty. Set a strong token before starting the server."
            )
        configure_quality_preserving_cuda()
        selected_runtime = runtime
        if selected_runtime is None:
            if settings.mock_model:
                LOGGER.warning(
                    "Starting explicit MockModel mode: transport tests only; benchmark invalid."
                )
                selected_runtime = MockRuntime(settings)
            else:
                selected_runtime = GenieRuntime(
                    tokenizer_ckpt=settings.tokenizer_ckpt,
                    guided_ckpt=settings.guided_ckpt,
                    inference_steps=settings.inference_steps,
                    context_frames=settings.context_frames,
                    prime_context=settings.prime_context,
                    allow_synthetic_prime=settings.allow_synthetic_prime,
                    seed=settings.seed,
                )
        application.state.runtime = selected_runtime
        application.state.controller_gate = ControllerGate()
        application.state.inference_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="genie-gpu-inference"
        )
        LOGGER.info(
            "Server ready: runtime=%s gpu=%s inference_steps=%d context_frames=%d "
            "precision=%s tf32=%s mig=%s",
            "mock" if selected_runtime.is_mock else "genie_redux",
            selected_runtime.metadata.gpu_model,
            selected_runtime.inference_steps,
            selected_runtime.context_frames,
            PRECISION,
            tf32_enabled(),
            selected_runtime.metadata.mig_detected,
        )
        try:
            yield
        finally:
            application.state.inference_executor.shutdown(wait=True, cancel_futures=True)

    application = FastAPI(
        title="GenieRedux-G Remote WebSocket Server",
        version="1.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(_health_payload(application))

    @application.get("/config")
    async def config() -> JSONResponse:
        return JSONResponse(_config_payload(application))

    @application.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        supplied_token = websocket.query_params.get("token", "")
        if not supplied_token or not hmac.compare_digest(supplied_token, settings.token):
            LOGGER.warning("Rejected WebSocket authentication (token omitted from logs)")
            await websocket.close(code=4401, reason="Unauthorized")
            return
        if not await application.state.controller_gate.claim():
            LOGGER.warning("Rejected a second controller connection")
            await websocket.close(code=4409, reason="A controller is already connected")
            return

        await websocket.accept()
        send_lock = asyncio.Lock()
        session = SessionState(
            runtime=application.state.runtime,
            context_frames=settings.context_frames,
            seed=settings.seed,
        )
        worker: asyncio.Task[None] | None = None
        try:
            hello = make_hello(
                application.state.runtime.metadata.gpu_model,
                inference_steps=settings.inference_steps,
                context_frames=settings.context_frames,
                width=IMAGE_SIZE,
                height=IMAGE_SIZE,
                channels=CHANNELS,
            )
            await _send_control(websocket, send_lock, hello)
            worker = asyncio.create_task(
                _inference_loop(application, websocket, session, send_lock),
                name="genie-inference-worker",
            )
            await _receiver_loop(websocket, session, send_lock)
        except WebSocketDisconnect:
            LOGGER.info("Controller disconnected")
        except Exception:
            LOGGER.exception("Unexpected WebSocket session failure")
            try:
                await websocket.close(code=1011, reason="Server session failure")
            except RuntimeError as close_error:
                LOGGER.debug("WebSocket was already closed: %s", close_error)
        finally:
            session.closed = True
            session.work_available.set()
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            await application.state.controller_gate.release()

    return application


# Enables the documented ``uvicorn remote_server:app --workers 1`` form.  Runtime
# configuration comes from environment variables in that form; the richer CLI below
# is preferred when explicit checkpoint paths are needed.
app = create_app(ServerSettings.from_environment())


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the headless GenieRedux-G WebSocket inference server."
    )
    parser.add_argument("--tokenizer-ckpt", default=DEFAULT_TOKENIZER_CKPT)
    parser.add_argument("--guided-ckpt", default=DEFAULT_GUIDED_CKPT)
    parser.add_argument("--inference-steps", type=int, default=INFERENCE_STEPS)
    parser.add_argument("--context-frames", type=int, default=CONTEXT_FRAMES)
    parser.add_argument("--prime-context", default=None)
    parser.add_argument("--allow-synthetic-prime", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--mock-model",
        action="store_true",
        help="CPU transport smoke test only; never a real benchmark.",
    )
    parser.add_argument("--mock-inference-ms", type=float, default=5.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    token = os.getenv("GENIE_WS_TOKEN", "")
    if not token:
        print("ERROR: GENIE_WS_TOKEN is not set.", file=sys.stderr)
        return 2
    if args.prime_context and args.allow_synthetic_prime:
        # Permitted only so a context explicitly marked synthetic can be loaded.  Make
        # this visible rather than silently treating a real context as synthetic.
        LOGGER.warning("--allow-synthetic-prime is enabled with an explicit context")
    if not args.prime_context and not args.allow_synthetic_prime and not args.mock_model:
        print(
            "ERROR: provide --prime-context with 8 real CoinRun frames, or use "
            "--allow-synthetic-prime only for a technical connection test.",
            file=sys.stderr,
        )
        return 2
    settings = ServerSettings(
        token=token,
        tokenizer_ckpt=args.tokenizer_ckpt,
        guided_ckpt=args.guided_ckpt,
        inference_steps=args.inference_steps,
        context_frames=args.context_frames,
        prime_context=args.prime_context,
        allow_synthetic_prime=args.allow_synthetic_prime,
        seed=args.seed,
        mock_model=args.mock_model,
        mock_inference_ms=args.mock_inference_ms,
    )
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        workers=1,
        log_level=args.log_level,
        # The required authentication token is a query parameter.  Uvicorn's
        # WebSocket access log can include the full query string, so disable that
        # log and rely on the application logs, which never contain the token.
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
