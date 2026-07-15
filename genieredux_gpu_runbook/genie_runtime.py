"""Shared, quality-preserving GenieRedux-G runtime helpers.

This module is intentionally importable before the upstream ``models`` package is
available.  The model imports happen inside :func:`build_model`, which lets the
WebSocket protocol and its mock smoke tests run on a CPU-only laptop.  In a real
deployment these files must live in the root of the GenieRedux ``neurips`` checkout.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


IMAGE_SIZE = 64
CHANNELS = 3
CONTEXT_FRAMES = 8
INFERENCE_STEPS = 25
SAMPLE_TEMPERATURE = 1.0
MASK_SCHEDULE = "cosine"
PRECISION = "fp32"

# Values read from the neurips branch at commit
# 4699560d099af48c6be749d121f6584cafd50afd.
TOKENIZER_CFG: dict[str, Any] = {
    "dim": 512,
    "codebook_size": 1024,
    "image_size": IMAGE_SIZE,
    "patch_size": 4,
    "temporal_patch_size": 1,
    "num_blocks": 8,
    "dim_head": 64,
    "heads": 8,
    "ff_mult": 4,
}

DYNAMICS_CFG: dict[str, Any] = {
    "dim": 512,
    "action_dim": 7,
    "image_size": IMAGE_SIZE,
    "patch_size": 4,
    "num_blocks": 12,
    "dim_head": 64,
    "heads": 8,
    "max_seq_len": 4000,
}


def configure_quality_preserving_cuda() -> None:
    """Disable TF32 and select the strict FP32 matmul path.

    This is called both before model construction and before inference so a host
    application's prior global settings cannot silently contaminate a benchmark.
    """

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def tf32_enabled() -> bool:
    return bool(
        torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    )


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo_root: str | os.PathLike[str] | None = None) -> str:
    root = Path(repo_root or Path(__file__).resolve().parent)
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return completed.stdout.strip()


def _nvidia_smi(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi", *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout


def detect_mig() -> tuple[bool, str]:
    listing = _nvidia_smi("-L")
    return ("MIG" in listing.upper(), listing.strip())


def validate_base_configuration(
    *, inference_steps: int, context_frames: int
) -> None:
    if inference_steps <= 0:
        raise ValueError("inference_steps must be positive")
    if context_frames <= 0:
        raise ValueError("context_frames must be positive")
    tokens = (context_frames + 1) * (
        IMAGE_SIZE // int(DYNAMICS_CFG["patch_size"])
    ) ** 2
    if tokens > int(DYNAMICS_CFG["max_seq_len"]):
        raise ValueError(
            f"context_frames={context_frames} needs {tokens} tokens, exceeding "
            f"MaskGit max_seq_len={DYNAMICS_CFG['max_seq_len']}"
        )


def build_model(
    tokenizer_ckpt: str,
    guided_ckpt: str,
    inference_steps: int,
    device: torch.device,
):
    """Build the exact guided Dynamics-only model used by ``benchmark_gpu.py``.

    ``inference_steps`` is deliberately supplied to ``Dynamics``.  Passing it to
    ``GenieReduxGuided.sample`` would be ignored by the upstream implementation.
    """

    validate_base_configuration(
        inference_steps=inference_steps, context_frames=CONTEXT_FRAMES
    )
    configure_quality_preserving_cuda()

    tokenizer_path = Path(tokenizer_ckpt)
    guided_path = Path(guided_ckpt)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {tokenizer_path}")
    if not guided_path.is_file():
        raise FileNotFoundError(f"Guided checkpoint not found: {guided_path}")

    try:
        from models import Dynamics, GenieReduxGuided, MaskGit, Tokenizer
    except ImportError as exc:  # pragma: no cover - exercised in the real repo
        raise RuntimeError(
            "The upstream GenieRedux models package is unavailable. Copy this "
            "runbook into the root of the neurips checkout before loading the model."
        ) from exc

    tokenizer = Tokenizer(**TOKENIZER_CFG)
    tokenizer_state = torch.load(str(tokenizer_path), map_location="cpu")
    if not isinstance(tokenizer_state, Mapping) or "model" not in tokenizer_state:
        raise ValueError("Tokenizer checkpoint does not contain a 'model' state dict")
    tokenizer.load_state_dict(tokenizer_state["model"])
    del tokenizer_state

    maskgit = MaskGit(
        num_tokens=TOKENIZER_CFG["codebook_size"],
        is_guided=True,
        max_seq_len=DYNAMICS_CFG["max_seq_len"],
        **{key: value for key, value in DYNAMICS_CFG.items() if key != "max_seq_len"},
    )
    dynamics = Dynamics(
        maskgit=maskgit,
        inference_steps=inference_steps,
        sample_temperature=SAMPLE_TEMPERATURE,
        mask_schedule=MASK_SCHEDULE,
    )
    model = GenieReduxGuided(tokenizer, dynamics)

    guided_state = torch.load(str(guided_path), map_location="cpu")
    if not isinstance(guided_state, Mapping) or "model" not in guided_state:
        raise ValueError("Guided checkpoint does not contain a 'model' state dict")
    model.load_state_dict(guided_state["model"])
    del guided_state

    # Explicitly keep every floating parameter/buffer in FP32.
    model.float()
    model.eval()
    model.to(device)
    if model.dynamics.inference_steps != inference_steps:
        raise RuntimeError("Dynamics inference_steps was not applied")
    non_fp32 = {
        str(parameter.dtype)
        for parameter in model.parameters()
        if parameter.is_floating_point() and parameter.dtype != torch.float32
    }
    if non_fp32:
        raise RuntimeError(f"Unexpected non-FP32 model parameters: {sorted(non_fp32)}")
    if tf32_enabled():
        raise RuntimeError("TF32 remained enabled after runtime configuration")
    return model


def _extract_prime_payload(payload: Any) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if isinstance(payload, torch.Tensor):
        frames = payload
        actions = torch.zeros((1, frames.shape[2]), dtype=torch.long)
        metadata: dict[str, Any] = {}
    elif isinstance(payload, Mapping):
        frames = payload.get("frames", payload.get("prime_frames"))
        actions = payload.get("actions")
        metadata = dict(payload.get("metadata", {}))
        if frames is None or actions is None:
            raise ValueError("Prime context must contain 'frames' and 'actions'")
    else:
        raise ValueError("Prime context must be a tensor or a mapping")
    return torch.as_tensor(frames), torch.as_tensor(actions), metadata


def validate_prime_context(
    frames: torch.Tensor,
    actions: torch.Tensor,
    *,
    context_frames: int = CONTEXT_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_frames = (1, CHANNELS, context_frames, IMAGE_SIZE, IMAGE_SIZE)
    expected_actions = (1, context_frames)
    if tuple(frames.shape) != expected_frames:
        raise ValueError(
            f"Prime frames have shape {tuple(frames.shape)}; expected {expected_frames}"
        )
    if tuple(actions.shape) != expected_actions:
        raise ValueError(
            f"Prime actions have shape {tuple(actions.shape)}; expected {expected_actions}"
        )
    frames = frames.detach().to(device="cpu", dtype=torch.float32).contiguous()
    actions = actions.detach().to(device="cpu", dtype=torch.long).contiguous()
    if not torch.isfinite(frames).all():
        raise ValueError("Prime frames contain NaN or infinity")
    minimum = float(frames.min().item())
    maximum = float(frames.max().item())
    if minimum < 0.0 or maximum > 1.0:
        raise ValueError(
            f"Prime frames must be in [0,1], observed range [{minimum},{maximum}]"
        )
    if bool(((actions < 0) | (actions > 6)).any()):
        raise ValueError("Prime actions must all be integer IDs in [0,6]")
    return frames, actions


def load_prime_context(
    path: str | os.PathLike[str] | None,
    *,
    context_frames: int = CONTEXT_FRAMES,
    allow_synthetic: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load a real prepared context, or synthesize one only with explicit consent."""

    if path:
        prime_path = Path(path)
        if not prime_path.is_file():
            raise FileNotFoundError(f"Prime context not found: {prime_path}")
        payload = torch.load(str(prime_path), map_location="cpu")
        frames, actions, metadata = _extract_prime_payload(payload)
        frames, actions = validate_prime_context(
            frames, actions, context_frames=context_frames
        )
        metadata.setdefault("source", str(prime_path))
        metadata.setdefault("synthetic", False)
        if bool(metadata.get("synthetic")) and not allow_synthetic:
            raise ValueError(
                "The supplied prime context is marked synthetic; pass "
                "--allow-synthetic-prime only for a technical connection test"
            )
        return frames, actions, metadata

    if not allow_synthetic:
        raise ValueError(
            "A real --prime-context is required. Use --allow-synthetic-prime only "
            "for a technical transport smoke test."
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    frames = torch.rand(
        (1, CHANNELS, context_frames, IMAGE_SIZE, IMAGE_SIZE),
        generator=generator,
        dtype=torch.float32,
    )
    actions = torch.zeros((1, context_frames), dtype=torch.long)
    return frames, actions, {
        "source": "deterministic_random_noise",
        "synthetic": True,
        "seed": seed,
        "warning": "Technical connection test only; not a valid CoinRun demo context.",
    }


def frame_tensor_to_rgb(frame_chw: torch.Tensor) -> np.ndarray:
    expected = (CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(frame_chw.shape) != expected:
        raise ValueError(f"Generated frame shape {tuple(frame_chw.shape)} != {expected}")
    rgb = (
        frame_chw.detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .mul(255.0)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return np.ascontiguousarray(rgb)


@dataclass(frozen=True)
class RuntimeMetadata:
    gpu_model: str
    gpu_vram_gb: float
    cuda_version: str
    torch_version: str
    mig_detected: bool
    mig_listing: str
    tokenizer_checkpoint_sha256: str
    guided_checkpoint_sha256: str
    git_commit: str


class GenieRuntime:
    """One loaded model plus immutable priming data.

    Per-client deques live in ``remote_server.SessionState``.  This object is loaded
    once in FastAPI's lifespan and is never reconstructed for individual frames.
    """

    is_mock = False

    def __init__(
        self,
        *,
        tokenizer_ckpt: str,
        guided_ckpt: str,
        inference_steps: int = INFERENCE_STEPS,
        context_frames: int = CONTEXT_FRAMES,
        prime_context: str | None,
        allow_synthetic_prime: bool = False,
        seed: int = 0,
    ) -> None:
        validate_base_configuration(
            inference_steps=inference_steps, context_frames=context_frames
        )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. The real server requires an NVIDIA GPU visible to PyTorch."
            )
        configure_quality_preserving_cuda()
        self.device = torch.device("cuda")
        self.inference_steps = inference_steps
        self.context_frames = context_frames
        self.seed = seed
        self.tokenizer_ckpt = str(Path(tokenizer_ckpt).resolve())
        self.guided_ckpt = str(Path(guided_ckpt).resolve())
        self.prime_context_sha256 = (
            sha256_file(prime_context) if prime_context is not None else None
        )
        frames, actions, prime_metadata = load_prime_context(
            prime_context,
            context_frames=context_frames,
            allow_synthetic=allow_synthetic_prime,
            seed=seed,
        )
        self.initial_frames = frames.to(self.device)
        self.initial_actions = actions.to(self.device)
        self.prime_metadata = prime_metadata

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.model = build_model(
            self.tokenizer_ckpt,
            self.guided_ckpt,
            inference_steps,
            self.device,
        )
        mig_detected, mig_listing = detect_mig()
        properties = torch.cuda.get_device_properties(self.device)
        self.metadata = RuntimeMetadata(
            gpu_model=torch.cuda.get_device_name(self.device),
            gpu_vram_gb=round(properties.total_memory / (1024**3), 3),
            cuda_version=str(torch.version.cuda or "unavailable"),
            torch_version=str(torch.__version__),
            mig_detected=mig_detected,
            mig_listing=mig_listing,
            tokenizer_checkpoint_sha256=sha256_file(self.tokenizer_ckpt),
            guided_checkpoint_sha256=sha256_file(self.guided_ckpt),
            git_commit=git_commit(),
        )
        self.model_load_count = 1

    def reset_seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def fresh_context(self) -> tuple[list[torch.Tensor], list[int]]:
        frames = [self.initial_frames[0, :, index].clone() for index in range(self.context_frames)]
        actions = [int(value) for value in self.initial_actions[0].tolist()]
        return frames, actions

    def infer_one_frame(
        self,
        frames: Sequence[torch.Tensor],
        actions: Sequence[int],
    ) -> tuple[torch.Tensor, np.ndarray, float]:
        configure_quality_preserving_cuda()
        if tf32_enabled():
            raise RuntimeError("TF32 was enabled before inference")
        prime_frames = torch.stack(list(frames), dim=1).unsqueeze(0)
        actions_tensor = torch.tensor(
            [list(actions)], dtype=torch.long, device=self.device
        )
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.sample(
                prime_frames=prime_frames,
                actions=actions_tensor,
                num_frames=1,
                mask_schedule=MASK_SCHEDULE,
                sample_temperature=SAMPLE_TEMPERATURE,
            )
        torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - started) * 1000.0
        frame = output[0, :, 0].detach().clamp(0.0, 1.0)
        return frame, frame_tensor_to_rgb(frame), inference_ms

    @property
    def peak_vram_gb(self) -> float:
        return round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 6)


def exact_model_config(
    *, inference_steps: int = INFERENCE_STEPS, context_frames: int = CONTEXT_FRAMES
) -> dict[str, Any]:
    return {
        "model": "GenieRedux-G guided, Dynamics only",
        "inference_steps": inference_steps,
        "context_frames": context_frames,
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "channels": CHANNELS,
        "mask_schedule": MASK_SCHEDULE,
        "sample_temperature": SAMPLE_TEMPERATURE,
        "precision": PRECISION,
        "tf32_enabled": tf32_enabled(),
        "torch_compile": False,
        "mixed_precision": False,
        "tokenizer": dict(TOKENIZER_CFG),
        "dynamics": dict(DYNAMICS_CFG),
    }
