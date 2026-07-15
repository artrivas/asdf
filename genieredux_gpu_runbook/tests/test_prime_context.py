from __future__ import annotations

import numpy as np
import pytest
import torch

from genie_runtime import load_prime_context
from prepare_prime_context import (
    PrimeContextError,
    build_prime_context,
    normalize_actions,
    normalize_frames,
    save_prime_context,
    validate_prime_context,
)


def test_normalize_uint8_thwc_and_actions() -> None:
    frames = np.zeros((10, 64, 64, 3), dtype=np.uint8)
    for index in range(10):
        frames[index, ..., 0] = index
    actions = np.arange(10) % 7
    normalized_frames = normalize_frames(frames, start_frame=1, stride=1)
    normalized_actions = normalize_actions(actions, start_frame=1, stride=1)
    validate_prime_context(normalized_frames, normalized_actions)
    assert normalized_frames.shape == (1, 3, 8, 64, 64)
    assert normalized_frames.dtype == torch.float32
    assert torch.allclose(
        normalized_frames[0, 0, :, 0, 0],
        torch.arange(1, 9, dtype=torch.float32) / 255.0,
    )
    assert normalized_actions.tolist() == [[1, 2, 3, 4, 5, 6, 0, 1]]


def test_npz_build_save_and_runtime_reload(tmp_path) -> None:
    source = tmp_path / "coinrun.npz"
    frames = np.random.default_rng(1).integers(
        0, 256, size=(8, 64, 64, 3), dtype=np.uint8
    )
    actions = np.array([0, 1, 1, 4, 1, 0, 2, 3], dtype=np.int64)
    np.savez(source, frames=frames, actions=actions)

    context = build_prime_context(source)
    assert context["metadata"]["synthetic"] is False
    destination = save_prime_context(context, tmp_path / "prime_context.pt")
    loaded_frames, loaded_actions, metadata = load_prime_context(destination)
    assert torch.equal(loaded_frames, context["frames"])
    assert torch.equal(loaded_actions, context["actions"])
    assert metadata["synthetic"] is False


def test_real_source_without_actions_is_rejected(tmp_path) -> None:
    source = tmp_path / "frames.npz"
    np.savez(source, frames=np.zeros((8, 64, 64, 3), dtype=np.uint8))
    with pytest.raises(PrimeContextError, match="No initial actions"):
        build_prime_context(source)


def test_fewer_than_eight_frames_is_rejected() -> None:
    with pytest.raises(PrimeContextError, match="Cannot infer frame layout|Exactly 8 frames"):
        normalize_frames(np.zeros((7, 64, 64, 3), dtype=np.uint8))


def test_out_of_range_action_is_rejected() -> None:
    with pytest.raises(PrimeContextError, match="invalid values"):
        normalize_actions([0, 1, 2, 3, 4, 5, 6, 7])


def test_runtime_synthetic_context_requires_explicit_flag() -> None:
    with pytest.raises(ValueError, match="real --prime-context is required"):
        load_prime_context(None, allow_synthetic=False)
    frames, actions, metadata = load_prime_context(
        None, allow_synthetic=True, seed=123
    )
    assert frames.shape == (1, 3, 8, 64, 64)
    assert actions.shape == (1, 8)
    assert metadata["synthetic"] is True
