from __future__ import annotations

import argparse
import asyncio
import socket
import threading
import time

import uvicorn
import pytest

from benchmark_remote import (
    async_main,
    authenticated_ws_url,
    endpoint_url,
    metric_stats,
    redacted_url,
)
from remote_server import ServerSettings, create_app


TOKEN = "benchmark-network-smoke-token"


def test_metric_statistics_include_required_percentiles() -> None:
    stats = metric_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert stats["count"] == 5
    assert stats["mean"] == 22.0
    assert stats["p50"] == 3.0
    assert stats["p95"] == pytest.approx(80.8)
    assert stats["p99"] == pytest.approx(96.16)


def test_benchmark_url_helpers_preserve_prefix_without_leaking_token() -> None:
    base = "wss://studio.example/prefix/ws?route=one"
    authenticated = authenticated_ws_url(base, "secret value/+")
    assert "route=one" in authenticated
    assert endpoint_url(base, "health") == "https://studio.example/prefix/health"
    printable = redacted_url(authenticated)
    assert "secret" not in printable
    assert printable == "wss://studio.example/prefix/ws?<redacted>"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_real_websocket_stack_against_explicit_mock_runtime() -> None:
    port = _free_port()
    settings = ServerSettings(
        token=TOKEN,
        inference_steps=25,
        context_frames=8,
        prime_context=None,
        allow_synthetic_prime=True,
        mock_model=True,
        mock_inference_ms=1.0,
    )
    config = uvicorn.Config(
        create_app(settings),
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started

    args = argparse.Namespace(
        url=f"ws://127.0.0.1:{port}/ws",
        frames=3,
        out="unused.json",
        frame_timeout=5.0,
        reset_timeout=5.0,
        http_timeout=5.0,
        max_reconnects=0,
        reconnect_backoff=0.0,
        progress_every=0,
    )
    try:
        report, exit_code = asyncio.run(async_main(args, TOKEN))
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)

    assert not thread.is_alive()
    assert exit_code == 0
    assert report["status"] == "ok"
    assert report["frames_received"] == 3
    assert report["actions_sent"] == 3
    assert report["benchmark_valid"] is False
    assert report["health_before"]["runtime"] == "mock"
    assert report["metrics"]["server_inference_ms"]["count"] == 3
    assert all(sample["rgb_nbytes"] == 12_288 for sample in report["samples"])
    assert all(len(sample["rgb_sha256"]) == 64 for sample in report["samples"])
