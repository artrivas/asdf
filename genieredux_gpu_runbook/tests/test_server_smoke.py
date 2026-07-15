"""CPU-only integration tests for the FastAPI/WebSocket control plane.

These tests deliberately use ``MockRuntime``.  They verify transport and
concurrency semantics only and must never be reported as GenieRedux performance.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from protocol import FRAME_NBYTES, decode_control_message, unpack_frame
from remote_server import (
    MockRuntime,
    PendingAction,
    ServerSettings,
    SessionState,
    _RedactQueryTokenFilter,
    create_app,
)


TOKEN = "unit-test-token-that-is-never-used-outside-tests"


def settings(*, delay_ms: float = 1.0) -> ServerSettings:
    return ServerSettings(
        token=TOKEN,
        inference_steps=25,
        context_frames=8,
        prime_context=None,
        allow_synthetic_prime=True,
        mock_model=True,
        mock_inference_ms=delay_ms,
    )


@pytest.fixture
def client():
    with TestClient(create_app(settings())) as test_client:
        yield test_client


def _connect(client: TestClient):
    return client.websocket_connect(f"/ws?token={TOKEN}")


def _action(action_id: int, seq: int) -> dict[str, int | str]:
    return {
        "type": "action",
        "action_id": action_id,
        "client_seq": seq,
        "client_sent_ns": time.perf_counter_ns(),
    }


def test_health_reports_fixed_quality_configuration(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_load_count"] == 1
    assert payload["runtime"] == "mock"
    assert payload["benchmark_valid"] is False
    assert payload["inference_steps"] == 25
    assert payload["context_frames"] == 8
    assert payload["precision"] == "fp32"
    assert payload["tf32_enabled"] is False
    assert payload["mig_detected"] is False


def test_config_contains_exact_model_invariants(client: TestClient) -> None:
    payload = client.get("/config").json()
    assert payload["model"] == "GenieRedux-G guided, Dynamics only"
    assert payload["inference_steps"] == 25
    assert payload["context_frames"] == 8
    assert payload["width"] == payload["height"] == 64
    assert payload["mask_schedule"] == "cosine"
    assert payload["sample_temperature"] == 1.0
    assert payload["precision"] == "fp32"
    assert payload["mixed_precision"] is False
    assert payload["torch_compile"] is False
    assert payload["model_load_count"] == 1


@pytest.mark.parametrize("supplied", ["", "wrong-token", "unit-test-token"])
def test_invalid_token_is_rejected(client: TestClient, supplied: str) -> None:
    suffix = f"?token={supplied}" if supplied else ""
    with pytest.raises(WebSocketDisconnect) as caught:
        with client.websocket_connect(f"/ws{suffix}") as websocket:
            websocket.receive()
    assert caught.value.code == 4401


def test_connect_receives_hello_and_ping_pong(client: TestClient) -> None:
    with _connect(client) as websocket:
        hello = decode_control_message(websocket.receive_text())
        assert hello == {
            "type": "hello",
            "protocol_version": 1,
            "gpu_model": "MockModel CPU (NOT A BENCHMARK)",
            "inference_steps": 25,
            "context_frames": 8,
            "width": 64,
            "height": 64,
            "channels": 3,
        }
        sent_ns = time.perf_counter_ns()
        websocket.send_json({"type": "ping", "client_sent_ns": sent_ns})
        pong = decode_control_message(websocket.receive_text())
        assert pong["type"] == "pong"
        assert pong["client_sent_ns"] == sent_ns


def test_reset_ack_and_frame_is_exact_rgb_size(client: TestClient) -> None:
    with _connect(client) as websocket:
        websocket.receive_text()  # hello
        websocket.send_json({"type": "reset"})
        reset_ack = decode_control_message(websocket.receive_text())
        assert reset_ack == {"type": "reset_ack", "frame_seq": 0}

        websocket.send_json(_action(4, 1))
        frame = unpack_frame(websocket.receive_bytes())
        assert frame["type"] == "frame"
        assert frame["frame_seq"] == 1
        assert frame["action_id"] == 4
        assert frame["client_seq"] == 1
        assert len(frame["rgb"]) == FRAME_NBYTES == 12_288
        assert frame["mock_model"] is True


def test_invalid_action_returns_clear_nonfatal_error(client: TestClient) -> None:
    with _connect(client) as websocket:
        websocket.receive_text()
        websocket.send_json(_action(7, 1))
        error = decode_control_message(websocket.receive_text())
        assert error["type"] == "error"
        assert error["code"] == "invalid_message"
        assert error["fatal"] is False
        assert "between 0 and 6" in error["message"]


def test_latest_action_wins_during_slow_inference() -> None:
    slow_settings = settings(delay_ms=80.0)
    with TestClient(create_app(slow_settings)) as client:
        with _connect(client) as websocket:
            websocket.receive_text()
            for seq, action_id in enumerate([1, 2, 3, 4, 5, 6], start=1):
                websocket.send_json(_action(action_id, seq))

            frames = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                frame = unpack_frame(websocket.receive_bytes())
                frames.append(frame)
                if frame["client_seq"] == 6:
                    break

            assert frames[-1]["client_seq"] == 6
            assert frames[-1]["action_id"] == 6
            assert frames[-1]["actions_replaced"] >= 1
            assert len(frames) < 6  # stale actions were coalesced, not queued


def test_pending_action_storage_is_constant_size() -> None:
    async def exercise() -> SessionState:
        mock = MockRuntime(settings())
        session = SessionState(runtime=mock, context_frames=8, seed=0)
        for seq in range(1_000):
            await session.put_action(
                PendingAction(
                    action_id=seq % 7,
                    client_seq=seq,
                    client_sent_ns=seq,
                )
            )
        return session

    session = asyncio.run(exercise())
    assert session.pending_action is not None
    assert session.pending_action.client_seq == 999
    assert session.actions_replaced == 999
    assert len(session.frames) == 8
    assert len(session.actions) == 8
    assert not hasattr(session, "action_queue")


def test_second_controller_is_rejected(client: TestClient) -> None:
    with _connect(client) as first:
        first.receive_text()
        with pytest.raises(WebSocketDisconnect) as caught:
            with _connect(client) as second:
                second.receive()
        assert caught.value.code == 4409


def test_runtime_is_loaded_only_once_across_connections() -> None:
    selected_settings = settings()
    runtime = MockRuntime(selected_settings)
    app = create_app(selected_settings, runtime=runtime)
    with TestClient(app) as client:
        for _ in range(2):
            with _connect(client) as websocket:
                websocket.receive_text()
        assert client.get("/health").json()["model_load_count"] == 1
        assert runtime.model_load_count == 1


def test_uvicorn_log_filter_redacts_query_token() -> None:
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "WebSocket %s" [accepted]',
        ("127.0.0.1", "/ws?token=super-secret&prefix=yes"),
        None,
    )
    assert _RedactQueryTokenFilter().filter(record) is True
    rendered = record.getMessage()
    assert "super-secret" not in rendered
    assert "token=<redacted>" in rendered
