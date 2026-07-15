"""Offline quality check: direct runtime versus the in-process WebSocket path.

Run this on each target GPU with the same checkpoints, real prime context,
actions, and seed.  It reuses one loaded model, resets the RNG, and compares a
direct rollout with frames that traversed ``remote_server`` and MessagePack.
This is deliberately separate from the T4/A100 performance benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from fastapi.testclient import TestClient

from genie_runtime import CONTEXT_FRAMES, INFERENCE_STEPS, GenieRuntime, exact_model_config
from protocol import decode_control_message, encode_control_message, make_action, unpack_frame
from remote_server import ServerSettings, create_app


DEFAULT_ACTIONS = [1, 1, 1, 4, 1, 0, 2, 3, 0, 1]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_actions(raw: str) -> list[int]:
    try:
        actions = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("actions must be comma-separated integers") from exc
    if not actions or any(action < 0 or action > 6 for action in actions):
        raise argparse.ArgumentTypeError("actions must contain IDs in the range 0..6")
    return actions


def _expanded_actions(pattern: Sequence[int], frame_count: int) -> list[int]:
    return [int(pattern[index % len(pattern)]) for index in range(frame_count)]


def _direct_rollout(runtime: GenieRuntime, actions_to_run: Sequence[int], seed: int) -> np.ndarray:
    runtime.reset_seed(seed)
    initial_frames, initial_actions = runtime.fresh_context()
    frames = deque(initial_frames, maxlen=runtime.context_frames)
    actions = deque(initial_actions, maxlen=runtime.context_frames)
    output: list[np.ndarray] = []
    for action_id in actions_to_run:
        actions.append(int(action_id))
        frame, rgb, _ = runtime.infer_one_frame(tuple(frames), tuple(actions))
        frames.append(frame)
        output.append(rgb.copy())
    return np.stack(output, axis=0)


class _CapturingRuntime:
    """Delegate to the real runtime while retaining exactly the pre-send bytes."""

    def __init__(self, runtime: GenieRuntime) -> None:
        self._runtime = runtime
        self.pre_send_rgb: list[bytes] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runtime, name)

    def infer_one_frame(self, frames, actions):
        frame, rgb, inference_ms = self._runtime.infer_one_frame(frames, actions)
        self.pre_send_rgb.append(rgb.tobytes(order="C"))
        return frame, rgb, inference_ms


def _websocket_rollout(
    runtime: GenieRuntime, actions_to_run: Sequence[int], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    token = "offline-quality-check-token"
    runtime.reset_seed(seed)
    capturing = _CapturingRuntime(runtime)
    settings = ServerSettings(
        token=token,
        tokenizer_ckpt=runtime.tokenizer_ckpt,
        guided_ckpt=runtime.guided_ckpt,
        inference_steps=runtime.inference_steps,
        context_frames=runtime.context_frames,
        prime_context=None,
        allow_synthetic_prime=False,
        seed=seed,
    )
    received: list[np.ndarray] = []
    with TestClient(create_app(settings, runtime=capturing)) as client:
        with client.websocket_connect(f"/ws?token={token}") as websocket:
            hello = decode_control_message(websocket.receive_text())
            if hello["inference_steps"] != runtime.inference_steps:
                raise RuntimeError("Server hello reported different inference_steps")
            if hello["context_frames"] != runtime.context_frames:
                raise RuntimeError("Server hello reported different context_frames")
            for sequence, action_id in enumerate(actions_to_run, start=1):
                message = make_action(action_id, sequence, time.perf_counter_ns())
                websocket.send_text(encode_control_message(message))
                response = websocket.receive()
                if response.get("bytes") is None:
                    raise RuntimeError(f"Expected binary frame, received: {response!r}")
                frame = unpack_frame(response["bytes"])
                if frame["client_seq"] != sequence:
                    raise RuntimeError(
                        f"Expected client_seq={sequence}, got {frame['client_seq']}"
                    )
                received.append(
                    np.frombuffer(frame["rgb"], dtype=np.uint8)
                    .reshape(64, 64, 3)
                    .copy()
                )
    pre_send = np.stack(
        [np.frombuffer(item, dtype=np.uint8).reshape(64, 64, 3) for item in capturing.pre_send_rgb],
        axis=0,
    )
    return pre_send, np.stack(received, axis=0)


def _comparison(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    if left.shape != right.shape:
        return {
            "shape_match": False,
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
        }
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    different_components = int(np.count_nonzero(difference))
    different_pixels = int(np.count_nonzero(np.any(difference != 0, axis=-1)))
    frame_reports = []
    for index, (left_frame, right_frame) in enumerate(zip(left, right)):
        frame_difference = np.abs(
            left_frame.astype(np.int16) - right_frame.astype(np.int16)
        )
        frame_reports.append(
            {
                "frame": index + 1,
                "left_sha256": _sha256(left_frame.tobytes(order="C")),
                "right_sha256": _sha256(right_frame.tobytes(order="C")),
                "max_absolute_error": int(frame_difference.max()),
                "mean_absolute_error": float(frame_difference.mean()),
                "different_color_components": int(np.count_nonzero(frame_difference)),
                "different_pixels": int(
                    np.count_nonzero(np.any(frame_difference != 0, axis=-1))
                ),
            }
        )
    return {
        "shape_match": True,
        "shape": list(left.shape),
        "max_absolute_error": int(difference.max()) if difference.size else 0,
        "mean_absolute_error": float(difference.mean()) if difference.size else 0.0,
        "different_color_components": different_components,
        "different_pixels": different_pixels,
        "exact_bytes": different_components == 0,
        "frames": frame_reports,
    }


def _load_rgb_npz(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        if "rgb" not in payload:
            raise ValueError(f"{path} does not contain an 'rgb' array")
        rgb = payload["rgb"]
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or tuple(rgb.shape[1:]) != (64, 64, 3):
        raise ValueError(
            f"{path} rgb must have uint8 shape (frames,64,64,3), got {rgb.dtype} {rgb.shape}"
        )
    return rgb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-ckpt", required=True)
    parser.add_argument("--guided-ckpt", required=True)
    parser.add_argument("--prime-context", required=True)
    parser.add_argument("--inference-steps", type=int, default=INFERENCE_STEPS)
    parser.add_argument("--context-frames", type=int, default=CONTEXT_FRAMES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--actions", type=_parse_actions, default=DEFAULT_ACTIONS)
    parser.add_argument("--out", default="reports/quality_direct_vs_websocket.json")
    parser.add_argument("--save-rgb", default=None)
    parser.add_argument(
        "--compare-rgb",
        default=None,
        help="Optional lossless RGB .npz from another GPU (for example T4 versus A100).",
    )
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if not torch.cuda.is_available():
        print("ERROR: this real quality comparison requires CUDA.", file=sys.stderr)
        return 2

    actions_to_run = _expanded_actions(args.actions, args.frames)
    runtime = GenieRuntime(
        tokenizer_ckpt=args.tokenizer_ckpt,
        guided_ckpt=args.guided_ckpt,
        inference_steps=args.inference_steps,
        context_frames=args.context_frames,
        prime_context=args.prime_context,
        allow_synthetic_prime=False,
        seed=args.seed,
    )
    direct = _direct_rollout(runtime, actions_to_run, args.seed)
    pre_send, received = _websocket_rollout(runtime, actions_to_run, args.seed)

    transport = _comparison(pre_send, received)
    direct_vs_server = _comparison(direct, pre_send)
    report: dict[str, Any] = {
        "status": "pass"
        if transport.get("exact_bytes") and direct_vs_server.get("exact_bytes")
        else "differences_detected",
        "gpu_model": runtime.metadata.gpu_model,
        "mig_detected": runtime.metadata.mig_detected,
        "git_commit": runtime.metadata.git_commit,
        "checkpoint_hashes": {
            "tokenizer_sha256": runtime.metadata.tokenizer_checkpoint_sha256,
            "guided_sha256": runtime.metadata.guided_checkpoint_sha256,
        },
        "prime_context_sha256": runtime.prime_context_sha256,
        "seed": args.seed,
        "actions": actions_to_run,
        "model_config": exact_model_config(
            inference_steps=args.inference_steps,
            context_frames=args.context_frames,
        ),
        "direct_vs_server_before_transport": direct_vs_server,
        "server_before_send_vs_websocket_received": transport,
        "cross_gpu_comparison_requires_no_bit_identity": True,
    }
    if args.compare_rgb:
        baseline = _load_rgb_npz(args.compare_rgb)
        report["cross_gpu_received_vs_baseline"] = _comparison(received, baseline)
        report["cross_gpu_baseline"] = str(Path(args.compare_rgb).resolve())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_rgb:
        rgb_path = Path(args.save_rgb)
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rgb_path, rgb=received)
    print(json.dumps(report, indent=2))
    print(f"Saved quality report to {out_path}")
    return 0 if transport.get("exact_bytes") else 1


if __name__ == "__main__":
    raise SystemExit(main())
