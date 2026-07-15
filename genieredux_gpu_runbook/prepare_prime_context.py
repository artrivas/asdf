#!/usr/bin/env python3
"""Build a validated, real eight-frame prime context for GenieRedux-G.

Accepted frame sources are a trusted ``.pt`` file, an ``.npz`` archive, a
short video, or a directory of PNG images.  Actions may be embedded in the
``.pt``/``.npz`` source, supplied in a sidecar file, or passed explicitly.

The saved file always has this schema::

    {
        "frames":  torch.float32  # (1, 3, 8, 64, 64), range [0, 1]
        "actions": torch.int64    # (1, 8), values 0..6
        "metadata": {...}
    }

No synthetic frames or implicit actions are created by this utility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


CONTEXT_FRAMES = 8
FRAME_CHANNELS = 3
FRAME_HEIGHT = 64
FRAME_WIDTH = 64
VALID_ACTION_MIN = 0
VALID_ACTION_MAX = 6

FRAME_KEYS = (
    "frames",
    "prime_frames",
    "video",
    "observations",
    "observation",
    "images",
    "rgb",
)
ACTION_KEYS = ("actions", "action_ids", "action", "controls")
VIDEO_SUFFIXES = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
}


class PrimeContextError(ValueError):
    """Raised when an input cannot form a valid real prime context."""


def _natural_key(path: Path) -> list[Any]:
    """Sort ``frame2.png`` before ``frame10.png`` deterministically."""

    return [int(piece) if piece.isdigit() else piece.casefold() for piece in re.split(r"(\d+)", path.name)]


def _mapping_value(mapping: Mapping[str, Any], keys: Iterable[str]) -> Any | None:
    by_lower_name = {str(key).casefold(): value for key, value in mapping.items()}
    for key in keys:
        if key.casefold() in by_lower_name:
            return by_lower_name[key.casefold()]
    return None


def _safe_torch_load(path: Path) -> Any:
    """Load tensor-only input safely when the installed torch supports it."""

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch versions predating weights_only
        return torch.load(path, map_location="cpu")
    except Exception as exc:
        raise PrimeContextError(
            f"Could not load tensor data from {path}: {exc}. "
            "Only use .pt files from a trusted source and containing tensors/basic containers."
        ) from exc


def _extract_frames_and_actions(container: Any, source: Path) -> tuple[Any, Any | None]:
    if isinstance(container, Mapping):
        frames = _mapping_value(container, FRAME_KEYS)
        actions = _mapping_value(container, ACTION_KEYS)
        if frames is None:
            available = ", ".join(map(str, container.keys())) or "<none>"
            raise PrimeContextError(
                f"{source} has no frame array. Expected one of {FRAME_KEYS}; found keys: {available}."
            )
        return frames, actions

    if isinstance(container, (tuple, list)) and len(container) == 2:
        return container[0], container[1]

    if torch.is_tensor(container) or isinstance(container, np.ndarray):
        return container, None

    raise PrimeContextError(
        f"Unsupported object in {source}: {type(container).__name__}. "
        "Expected a tensor/array, a (frames, actions) pair, or a mapping."
    )


def _load_pt(path: Path) -> tuple[Any, Any | None]:
    return _extract_frames_and_actions(_safe_torch_load(path), path)


def _load_npz(path: Path) -> tuple[Any, Any | None]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            values = {key: archive[key] for key in archive.files}
    except Exception as exc:
        raise PrimeContextError(f"Could not read NPZ archive {path}: {exc}") from exc

    frames = _mapping_value(values, FRAME_KEYS)
    actions = _mapping_value(values, ACTION_KEYS)
    if frames is None:
        non_action_items = [value for key, value in values.items() if key.casefold() not in ACTION_KEYS]
        if len(non_action_items) == 1:
            frames = non_action_items[0]
        else:
            available = ", ".join(values) or "<none>"
            raise PrimeContextError(
                f"{path} has no unambiguous frame array. Expected one of {FRAME_KEYS}; "
                f"found keys: {available}."
            )
    return frames, actions


def _require_pillow() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise PrimeContextError(
            "Reading PNG input requires Pillow. Install it with: pip install Pillow"
        ) from exc
    return Image


def _load_png_directory(path: Path) -> tuple[np.ndarray, None]:
    png_paths = sorted(
        (item for item in path.iterdir() if item.is_file() and item.suffix.casefold() == ".png"),
        key=_natural_key,
    )
    if not png_paths:
        raise PrimeContextError(f"No PNG files were found in directory {path}.")

    Image = _require_pillow()
    decoded: list[np.ndarray] = []
    for png_path in png_paths:
        try:
            with Image.open(png_path) as image:
                decoded.append(np.asarray(image.convert("RGB")).copy())
        except Exception as exc:
            raise PrimeContextError(f"Could not decode PNG {png_path}: {exc}") from exc

    try:
        return np.stack(decoded, axis=0), None
    except ValueError as exc:
        shapes = sorted({tuple(frame.shape) for frame in decoded})
        raise PrimeContextError(
            f"PNG images in {path} do not all have the same dimensions: {shapes}."
        ) from exc


def _load_video(path: Path) -> tuple[np.ndarray, None]:
    """Decode a short video, with actionable diagnostics for optional codecs."""

    diagnostics: list[str] = []

    try:
        import imageio.v3 as iio
    except ImportError as exc:
        diagnostics.append(f"imageio unavailable ({exc})")
    else:
        try:
            frames = [np.asarray(frame) for frame in iio.imiter(path)]
            if frames:
                return np.stack(frames, axis=0), None
            diagnostics.append("imageio decoded zero frames")
        except Exception as exc:
            diagnostics.append(f"imageio failed: {type(exc).__name__}: {exc}")

    try:
        import cv2
    except ImportError as exc:
        diagnostics.append(f"OpenCV unavailable ({exc})")
    else:
        capture = cv2.VideoCapture(str(path))
        decoded_cv: list[np.ndarray] = []
        try:
            if not capture.isOpened():
                diagnostics.append("OpenCV could not open the video")
            else:
                while True:
                    ok, frame_bgr = capture.read()
                    if not ok:
                        break
                    decoded_cv.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        except Exception as exc:
            diagnostics.append(f"OpenCV failed: {type(exc).__name__}: {exc}")
        finally:
            capture.release()
        if decoded_cv:
            return np.stack(decoded_cv, axis=0), None
        diagnostics.append("OpenCV decoded zero frames")

    detail = "; ".join(diagnostics)
    raise PrimeContextError(
        f"Could not decode video {path}. Install a video backend with "
        f"`pip install 'imageio[ffmpeg]'` or `pip install opencv-python-headless`. "
        f"Decoder diagnostics: {detail}"
    )


def load_source(path: str | Path) -> tuple[Any, Any | None, str]:
    """Load frame data and optional embedded actions from a supported source."""

    source = Path(path).expanduser()
    if not source.exists():
        raise PrimeContextError(f"Input source does not exist: {source}")
    source = source.resolve()

    if source.is_dir():
        frames, actions = _load_png_directory(source)
        return frames, actions, "png_directory"

    suffix = source.suffix.casefold()
    if suffix in {".pt", ".pth"}:
        frames, actions = _load_pt(source)
        return frames, actions, "torch"
    if suffix == ".npz":
        frames, actions = _load_npz(source)
        return frames, actions, "npz"
    if suffix in VIDEO_SUFFIXES:
        frames, actions = _load_video(source)
        return frames, actions, "video"
    raise PrimeContextError(
        f"Unsupported input {source}. Use a .pt/.pth tensor, .npz archive, supported video, "
        "or a directory containing PNG files."
    )


def _as_tensor(data: Any, label: str) -> torch.Tensor:
    if torch.is_tensor(data):
        return data.detach().cpu()
    try:
        array = np.asarray(data)
    except Exception as exc:
        raise PrimeContextError(f"Could not convert {label} to an array: {exc}") from exc
    if array.dtype == object:
        raise PrimeContextError(f"{label} has object dtype; a numeric tensor/array is required.")
    if array.dtype.kind == "u" and array.dtype.itemsize > 1:
        # PyTorch 2.1 can't ingest NumPy uint16/uint32 directly.  Preserve the
        # exact positive values in int64 so 16-bit PNG/NPZ input remains usable.
        maximum = int(array.max()) if array.size else 0
        if maximum > np.iinfo(np.int64).max:
            raise PrimeContextError(f"{label} contains an unsigned value too large for int64.")
        array = array.astype(np.int64, copy=False)
    try:
        return torch.as_tensor(array)
    except Exception as exc:
        raise PrimeContextError(f"Could not convert {label} to a tensor: {exc}") from exc


def _frames_to_tchw(data: Any) -> torch.Tensor:
    """Canonicalize common video layouts to (T, C, H, W), without scaling."""

    tensor = _as_tensor(data, "frames")
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise PrimeContextError(
                f"Frame batch dimension must be 1, but received shape {tuple(tensor.shape)}."
            )
        tensor = tensor[0]

    if tensor.ndim != 4:
        raise PrimeContextError(
            f"Frames must be 4-D (or batch-1 5-D); received shape {tuple(tensor.shape)}."
        )

    shape = tuple(tensor.shape)
    # C,T,H,W (the native GenieRedux layout) takes precedence.
    if shape[0] in (1, 3, 4) and shape[1] >= CONTEXT_FRAMES and shape[2] > 4 and shape[3] > 4:
        tensor = tensor.permute(1, 0, 2, 3)
    # T,C,H,W
    elif shape[1] in (1, 3, 4) and shape[0] >= CONTEXT_FRAMES and shape[2] > 4 and shape[3] > 4:
        pass
    # T,H,W,C (typical PNG/video/numpy layout)
    elif shape[3] in (1, 3, 4) and shape[0] >= CONTEXT_FRAMES and shape[1] > 4 and shape[2] > 4:
        tensor = tensor.permute(0, 3, 1, 2)
    else:
        raise PrimeContextError(
            f"Cannot infer frame layout from shape {shape}. Supported layouts are "
            "(1,3,T,H,W), (1,T,3,H,W), (3,T,H,W), (T,3,H,W), and (T,H,W,3), "
            "with grayscale/alpha variants."
        )

    channels = tensor.shape[1]
    if channels == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    elif channels == 4:
        tensor = tensor[:, :3]
    elif channels != FRAME_CHANNELS:
        raise PrimeContextError(f"Expected 1, 3, or 4 channels; received {channels}.")
    return tensor.contiguous()


def _selection_indices(total: int, *, start_frame: int, stride: int) -> list[int]:
    if start_frame < 0:
        raise PrimeContextError(f"start_frame must be >= 0, received {start_frame}.")
    if stride < 1:
        raise PrimeContextError(f"stride must be >= 1, received {stride}.")
    indices = [start_frame + offset * stride for offset in range(CONTEXT_FRAMES)]
    if not indices or indices[-1] >= total:
        required = indices[-1] + 1 if indices else CONTEXT_FRAMES
        raise PrimeContextError(
            f"The source has {total} frame(s), but selection start={start_frame}, stride={stride} "
            f"requires at least {required}. Exactly {CONTEXT_FRAMES} frames must be selected."
        )
    return indices


def _scale_frames(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.bool:
        return tensor.to(torch.float32)

    if tensor.dtype.is_floating_point:
        result = tensor.to(torch.float32)
        if not torch.isfinite(result).all().item():
            raise PrimeContextError("Frames contain NaN or infinite values.")
        minimum = float(result.min().item())
        maximum = float(result.max().item())
        if minimum < -1e-6:
            raise PrimeContextError(f"Frame values must be non-negative; minimum is {minimum}.")
        if maximum <= 1.0 + 1e-6:
            return result.clamp(0.0, 1.0)
        if maximum <= 255.0 + 1e-6:
            return (result / 255.0).clamp(0.0, 1.0)
        raise PrimeContextError(
            f"Floating-point frames must use range [0,1] or [0,255]; observed maximum {maximum}."
        )

    if not tensor.dtype.is_complex:
        # Cast first because reductions over unsigned 16-bit tensors aren't
        # implemented by every supported PyTorch build.
        integer_values = tensor.to(torch.int64)
        minimum = int(integer_values.min().item())
        maximum = int(integer_values.max().item())
        if minimum < 0:
            raise PrimeContextError(f"Integer frame values must be non-negative; minimum is {minimum}.")
        if maximum <= 255:
            return integer_values.to(torch.float32) / 255.0
        # uint16 is not available in every torch build; positive 16-bit image
        # data commonly arrives as int32 after decoding.
        if maximum <= 65535:
            return integer_values.to(torch.float32) / 65535.0
        raise PrimeContextError(f"Integer frame values exceed supported 16-bit range: {maximum}.")

    raise PrimeContextError(f"Unsupported frame dtype: {tensor.dtype}.")


def normalize_frames(
    data: Any,
    *,
    start_frame: int = 0,
    stride: int = 1,
    resize_mode: str = "bilinear",
) -> torch.Tensor:
    """Return frames as contiguous float32 ``(1,3,8,64,64)`` in ``[0,1]``."""

    frames_tchw = _frames_to_tchw(data)
    indices = _selection_indices(frames_tchw.shape[0], start_frame=start_frame, stride=stride)
    selected = frames_tchw[indices]
    selected = _scale_frames(selected)

    if tuple(selected.shape[-2:]) != (FRAME_HEIGHT, FRAME_WIDTH):
        if resize_mode == "nearest":
            selected = F.interpolate(selected, size=(FRAME_HEIGHT, FRAME_WIDTH), mode="nearest")
        elif resize_mode == "bilinear":
            try:
                selected = F.interpolate(
                    selected,
                    size=(FRAME_HEIGHT, FRAME_WIDTH),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            except TypeError:  # antialias is unavailable in older torch releases
                selected = F.interpolate(
                    selected,
                    size=(FRAME_HEIGHT, FRAME_WIDTH),
                    mode="bilinear",
                    align_corners=False,
                )
        else:
            raise PrimeContextError(f"Unsupported resize mode: {resize_mode}")

    return selected.permute(1, 0, 2, 3).unsqueeze(0).to(torch.float32).contiguous()


def _load_actions_file(path: Path) -> Any:
    suffix = path.suffix.casefold()
    if suffix in {".pt", ".pth"}:
        value = _safe_torch_load(path)
        if isinstance(value, Mapping):
            actions = _mapping_value(value, ACTION_KEYS)
            if actions is None:
                raise PrimeContextError(f"Action file {path} has no key matching {ACTION_KEYS}.")
            return actions
        return value
    if suffix == ".npy":
        try:
            return np.load(path, allow_pickle=False)
        except Exception as exc:
            raise PrimeContextError(f"Could not read action array {path}: {exc}") from exc
    if suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as archive:
                values = {key: archive[key] for key in archive.files}
        except Exception as exc:
            raise PrimeContextError(f"Could not read action archive {path}: {exc}") from exc
        actions = _mapping_value(values, ACTION_KEYS)
        if actions is None and len(values) == 1:
            actions = next(iter(values.values()))
        if actions is None:
            raise PrimeContextError(f"Action archive {path} has no key matching {ACTION_KEYS}.")
        return actions
    if suffix == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PrimeContextError(f"Could not parse JSON actions from {path}: {exc}") from exc
        if isinstance(value, Mapping):
            actions = _mapping_value(value, ACTION_KEYS)
            if actions is None:
                raise PrimeContextError(f"Action JSON {path} has no key matching {ACTION_KEYS}.")
            return actions
        return value
    if suffix in {".txt", ".csv"}:
        try:
            return _parse_action_text(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise PrimeContextError(f"Could not read actions from {path}: {exc}") from exc
    raise PrimeContextError(
        f"Unsupported action file {path}. Use .pt/.pth, .npy, .npz, .json, .txt, or .csv."
    )


def _parse_action_text(text: str) -> list[int]:
    stripped = text.strip()
    if not stripped:
        raise PrimeContextError("The action list is empty.")
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise PrimeContextError(f"Invalid JSON action list: {exc}") from exc
        if not isinstance(parsed, list):
            raise PrimeContextError("JSON actions must be a list.")
        return parsed
    pieces = [piece for piece in re.split(r"[\s,;]+", stripped) if piece]
    try:
        return [int(piece) for piece in pieces]
    except ValueError as exc:
        raise PrimeContextError(f"Actions must be integers separated by spaces or commas: {exc}") from exc


def load_actions_argument(values: Sequence[str]) -> Any:
    if len(values) == 1:
        candidate = Path(values[0]).expanduser()
        if candidate.exists():
            return _load_actions_file(candidate.resolve())
    return _parse_action_text(" ".join(values))


def _find_action_sidecar(source: Path) -> Path | None:
    directory = source if source.is_dir() else source.parent
    for name in (
        "actions.pt",
        "actions.pth",
        "actions.npy",
        "actions.npz",
        "actions.json",
        "actions.csv",
        "actions.txt",
    ):
        candidate = directory / name
        if candidate.is_file() and candidate.resolve() != source.resolve():
            return candidate
    return None


def normalize_actions(data: Any, *, start_frame: int = 0, stride: int = 1) -> torch.Tensor:
    """Return actions as contiguous int64 ``(1,8)`` with values in ``0..6``."""

    tensor = _as_tensor(data, "actions")
    if tensor.ndim == 2 and 1 in tensor.shape:
        tensor = tensor.reshape(-1)
    elif tensor.ndim != 1:
        raise PrimeContextError(
            f"Actions must have shape (T,), (1,T), or (T,1); received {tuple(tensor.shape)}."
        )

    indices = _selection_indices(tensor.numel(), start_frame=start_frame, stride=stride)
    selected = tensor[indices]
    if selected.dtype.is_floating_point:
        if not torch.isfinite(selected).all().item():
            raise PrimeContextError("Actions contain NaN or infinite values.")
        if not torch.equal(selected, selected.round()):
            raise PrimeContextError("Actions must be integer-valued.")
    selected = selected.to(torch.long)
    invalid = selected[(selected < VALID_ACTION_MIN) | (selected > VALID_ACTION_MAX)]
    if invalid.numel():
        bad_values = sorted(set(int(value) for value in invalid.tolist()))
        raise PrimeContextError(
            f"Action IDs must be in [{VALID_ACTION_MIN},{VALID_ACTION_MAX}]; invalid values: {bad_values}."
        )
    return selected.unsqueeze(0).contiguous()


def validate_prime_context(frames: torch.Tensor, actions: torch.Tensor) -> None:
    """Strictly validate the serialized prime-context contract."""

    expected_frame_shape = (1, FRAME_CHANNELS, CONTEXT_FRAMES, FRAME_HEIGHT, FRAME_WIDTH)
    if not torch.is_tensor(frames):
        raise PrimeContextError(f"frames must be a torch.Tensor, received {type(frames).__name__}.")
    if tuple(frames.shape) != expected_frame_shape:
        raise PrimeContextError(
            f"frames must have shape {expected_frame_shape}, received {tuple(frames.shape)}."
        )
    if frames.dtype != torch.float32:
        raise PrimeContextError(f"frames must have dtype torch.float32, received {frames.dtype}.")
    if not torch.isfinite(frames).all().item():
        raise PrimeContextError("frames contain NaN or infinite values.")
    minimum = float(frames.min().item())
    maximum = float(frames.max().item())
    if minimum < 0.0 or maximum > 1.0:
        raise PrimeContextError(f"frames must be in [0,1], observed [{minimum},{maximum}].")

    expected_action_shape = (1, CONTEXT_FRAMES)
    if not torch.is_tensor(actions):
        raise PrimeContextError(f"actions must be a torch.Tensor, received {type(actions).__name__}.")
    if tuple(actions.shape) != expected_action_shape:
        raise PrimeContextError(
            f"actions must have shape {expected_action_shape}, received {tuple(actions.shape)}."
        )
    if actions.dtype != torch.long:
        raise PrimeContextError(f"actions must have dtype torch.long, received {actions.dtype}.")
    if ((actions < VALID_ACTION_MIN) | (actions > VALID_ACTION_MAX)).any().item():
        raise PrimeContextError(f"actions must contain only IDs {VALID_ACTION_MIN}..{VALID_ACTION_MAX}.")


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def build_prime_context(
    source: str | Path,
    *,
    actions_data: Any | None = None,
    start_frame: int = 0,
    stride: int = 1,
    resize_mode: str = "bilinear",
) -> dict[str, Any]:
    """Load, normalize, and validate a real prime context in memory."""

    source_path = Path(source).expanduser().resolve()
    raw_frames, embedded_actions, source_kind = load_source(source_path)

    action_origin = "argument"
    if actions_data is None:
        actions_data = embedded_actions
        action_origin = "embedded"
    if actions_data is None:
        sidecar = _find_action_sidecar(source_path)
        if sidecar is not None:
            actions_data = _load_actions_file(sidecar)
            action_origin = str(sidecar.resolve())
    if actions_data is None:
        raise PrimeContextError(
            "No initial actions were supplied or embedded. Provide exactly eight real action IDs "
            "with `--actions 0 1 ...`, an action file, or an actions.* sidecar. "
            "To intentionally use one repeated action, pass `--default-action ID`."
        )

    frames = normalize_frames(
        raw_frames,
        start_frame=start_frame,
        stride=stride,
        resize_mode=resize_mode,
    )
    actions = normalize_actions(actions_data, start_frame=start_frame, stride=stride)
    validate_prime_context(frames, actions)

    metadata = {
        "format_version": 1,
        "source": str(source_path),
        "source_kind": source_kind,
        "source_sha256": _sha256(source_path),
        "synthetic": False,
        "action_origin": action_origin,
        "start_frame": start_frame,
        "stride": stride,
        "resize_mode": resize_mode,
        "context_frames": CONTEXT_FRAMES,
        "frame_shape": list(frames.shape),
        "frame_dtype": "float32",
        "frame_range": [float(frames.min().item()), float(frames.max().item())],
        "action_shape": list(actions.shape),
        "action_dtype": "int64",
    }
    return {"frames": frames, "actions": actions, "metadata": metadata}


def save_prime_context(context: Mapping[str, Any], output: str | Path) -> Path:
    frames = context.get("frames")
    actions = context.get("actions")
    validate_prime_context(frames, actions)

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    payload = {
        "frames": frames.detach().cpu().contiguous(),
        "actions": actions.detach().cpu().contiguous(),
        "metadata": dict(context.get("metadata", {})),
    }
    try:
        torch.save(payload, temporary)
        loaded = _safe_torch_load(temporary)
        if not isinstance(loaded, Mapping):
            raise PrimeContextError("Saved prime context did not reload as a mapping.")
        validate_prime_context(loaded.get("frames"), loaded.get("actions"))
        temporary.replace(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a real CoinRun tensor/NPZ/video/PNG sequence into a validated "
            "GenieRedux prime_context.pt (1,3,8,64,64 plus eight actions)."
        )
    )
    parser.add_argument("source", nargs="?", help="Input .pt/.npz/video or directory of PNG images")
    parser.add_argument("--input", dest="input_path", help="Alias for the positional input source")
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--actions",
        nargs="+",
        help=(
            "Action IDs separated by spaces/commas, or one path to .pt/.npy/.npz/.json/.txt/.csv. "
            "Not needed when actions are embedded or an actions.* sidecar exists."
        ),
    )
    action_group.add_argument(
        "--default-action",
        type=int,
        help="Explicitly repeat this real action ID for all source frames (0..6)",
    )
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based first frame/action (default: 0)")
    parser.add_argument("--stride", type=int, default=1, help="Frame/action selection stride (default: 1)")
    parser.add_argument(
        "--resize-mode",
        choices=("bilinear", "nearest"),
        default="bilinear",
        help="Resize filter when input is not 64x64 (default: bilinear)",
    )
    parser.add_argument("--out", default="prime_context.pt", help="Output path (default: prime_context.pt)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    source = args.input_path or args.source
    if not source:
        parser.error("provide an input source positionally or with --input")
    if args.input_path and args.source:
        parser.error("provide the source only once (positional or --input)")

    try:
        if args.actions:
            actions_data = load_actions_argument(args.actions)
        elif args.default_action is not None:
            if not VALID_ACTION_MIN <= args.default_action <= VALID_ACTION_MAX:
                raise PrimeContextError(
                    f"--default-action must be in [{VALID_ACTION_MIN},{VALID_ACTION_MAX}]."
                )
            # It must cover arbitrary start/stride selections, not merely eight entries.
            count = args.start_frame + (CONTEXT_FRAMES - 1) * args.stride + 1
            actions_data = [args.default_action] * count
        else:
            actions_data = None

        context = build_prime_context(
            source,
            actions_data=actions_data,
            start_frame=args.start_frame,
            stride=args.stride,
            resize_mode=args.resize_mode,
        )
        output = save_prime_context(context, args.out)
    except (PrimeContextError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = {
        "status": "ok",
        "output": str(output),
        "frames_shape": list(context["frames"].shape),
        "frames_dtype": str(context["frames"].dtype),
        "frames_range": context["metadata"]["frame_range"],
        "actions_shape": list(context["actions"].shape),
        "actions_dtype": str(context["actions"].dtype),
        "actions": context["actions"][0].tolist(),
        "synthetic": False,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
