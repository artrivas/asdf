"""Wire protocol shared by the remote GenieRedux server and local clients.

Control messages are UTF-8 JSON WebSocket *text* messages.  Generated frames
are MessagePack WebSocket *binary* messages whose ``rgb`` value is the exact,
uncompressed 64 x 64 x 3 RGB byte buffer.

This module deliberately contains no FastAPI, WebSocket, Pygame, or Torch
code.  Keeping serialization and validation here makes it possible to test
pixel preservation without a GPU or a network connection.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any

import msgpack
import numpy as np


PROTOCOL_VERSION = 1

FRAME_WIDTH = 64
FRAME_HEIGHT = 64
FRAME_CHANNELS = 3
FRAME_SHAPE = (FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS)
FRAME_DTYPE = "uint8"
FRAME_NBYTES = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS

# Short aliases are convenient at call sites and preserve one source of truth.
WIDTH = FRAME_WIDTH
HEIGHT = FRAME_HEIGHT
CHANNELS = FRAME_CHANNELS
RGB_NBYTES = FRAME_NBYTES

ACTION_NOOP = 0
ACTION_RIGHT = 1
ACTION_LEFT = 2
ACTION_JUMP = 3
ACTION_RIGHT_JUMP = 4
ACTION_LEFT_JUMP = 5
ACTION_DOWN = 6

ACTION_NAMES = {
    ACTION_NOOP: "NO-OP",
    ACTION_RIGHT: "RIGHT",
    ACTION_LEFT: "LEFT",
    ACTION_JUMP: "JUMP",
    ACTION_RIGHT_JUMP: "RIGHT + JUMP",
    ACTION_LEFT_JUMP: "LEFT + JUMP",
    ACTION_DOWN: "DOWN",
}
VALID_ACTION_IDS = frozenset(ACTION_NAMES)
MIN_ACTION_ID = min(VALID_ACTION_IDS)
MAX_ACTION_ID = max(VALID_ACTION_IDS)

CLIENT_MESSAGE_TYPES = frozenset({"action", "reset", "ping"})
SERVER_MESSAGE_TYPES = frozenset({"hello", "pong", "error", "reset_ack"})
CONTROL_MESSAGE_TYPES = CLIENT_MESSAGE_TYPES | SERVER_MESSAGE_TYPES

FRAME_REQUIRED_FIELDS = frozenset(
    {
        "type",
        "frame_seq",
        "action_id",
        "client_seq",
        "client_sent_ns",
        "server_inference_ms",
        "server_frame_interval_ms",
        "width",
        "height",
        "channels",
        "dtype",
        "rgb",
    }
)


class ProtocolError(ValueError):
    """Base class for an invalid or unserializable protocol message."""


class SerializationError(ProtocolError):
    """A valid-looking message could not be encoded or decoded."""


class MessageValidationError(ProtocolError):
    """A decoded message does not conform to the protocol schema."""


class ControlMessageError(MessageValidationError):
    """A JSON control message is malformed or invalid."""


class FrameMessageError(MessageValidationError):
    """A MessagePack frame message is malformed or invalid."""


class InvalidActionError(MessageValidationError):
    """An action id is not an integer in the inclusive range 0..6."""


class UnsupportedMessageTypeError(ControlMessageError):
    """A JSON control message uses an unknown or disallowed type."""


class UnsupportedProtocolVersionError(ControlMessageError):
    """A peer advertises a protocol version this implementation cannot use."""


def _mapping_copy(value: Any, *, error_type: type[MessageValidationError], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise error_type(f"{label} must be an object/map, got {type(value).__name__}")

    result = dict(value)
    bad_keys = [key for key in result if not isinstance(key, str)]
    if bad_keys:
        rendered = ", ".join(repr(key) for key in bad_keys[:3])
        raise error_type(f"{label} keys must be strings; invalid key(s): {rendered}")
    return result


def _require_fields(
    message: Mapping[str, Any],
    required: set[str] | frozenset[str],
    *,
    error_type: type[MessageValidationError],
    label: str,
) -> None:
    missing = sorted(required - message.keys())
    if missing:
        raise error_type(f"{label} is missing required field(s): {', '.join(missing)}")


def _reject_extra_fields(
    message: Mapping[str, Any],
    allowed: set[str] | frozenset[str],
    *,
    error_type: type[MessageValidationError],
    label: str,
) -> None:
    extra = sorted(message.keys() - allowed)
    if extra:
        raise error_type(f"{label} has unexpected field(s): {', '.join(extra)}")


def _require_int(
    value: Any,
    field: str,
    *,
    error_type: type[MessageValidationError],
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    # bool is a subclass of int, but accepting true as sequence 1 is a protocol
    # ambiguity and usually signals malformed JSON.
    if isinstance(value, bool) or not isinstance(value, int):
        raise error_type(f"field '{field}' must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise error_type(f"field '{field}' must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise error_type(f"field '{field}' must be <= {maximum}, got {value}")
    return value


def _require_nonnegative_number(
    value: Any,
    field: str,
    *,
    error_type: type[MessageValidationError],
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise error_type(f"field '{field}' must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise error_type(f"field '{field}' must be finite, got {value!r}")
    if result < 0:
        raise error_type(f"field '{field}' must be >= 0, got {value!r}")
    return result


def _require_nonempty_string(
    value: Any,
    field: str,
    *,
    error_type: type[MessageValidationError],
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_type(f"field '{field}' must be a non-empty string")
    return value


def validate_action_id(action_id: Any) -> int:
    """Return a valid action id or raise :class:`InvalidActionError`.

    The check intentionally rejects booleans and numeric strings, even though
    Python could coerce them to integers.
    """

    if isinstance(action_id, bool) or not isinstance(action_id, int):
        raise InvalidActionError(
            f"action_id must be an integer from {MIN_ACTION_ID} to {MAX_ACTION_ID}; "
            f"got {type(action_id).__name__}"
        )
    if action_id not in VALID_ACTION_IDS:
        raise InvalidActionError(
            f"action_id must be between {MIN_ACTION_ID} and {MAX_ACTION_ID}; got {action_id}"
        )
    return action_id


def validate_protocol_version(version: Any) -> int:
    version = _require_int(version, "protocol_version", error_type=ControlMessageError, minimum=1)
    if version != PROTOCOL_VERSION:
        raise UnsupportedProtocolVersionError(
            f"unsupported protocol_version {version}; expected {PROTOCOL_VERSION}"
        )
    return version


_CONTROL_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    "action": frozenset({"type", "action_id", "client_seq", "client_sent_ns"}),
    "reset": frozenset({"type"}),
    "ping": frozenset({"type", "client_sent_ns"}),
    "hello": frozenset(
        {
            "type",
            "protocol_version",
            "gpu_model",
            "inference_steps",
            "context_frames",
            "width",
            "height",
            "channels",
        }
    ),
    "pong": frozenset({"type", "client_sent_ns"}),
    "error": frozenset({"type", "code", "message"}),
    "reset_ack": frozenset({"type"}),
}

_CONTROL_OPTIONAL_FIELDS: dict[str, frozenset[str]] = {
    "action": frozenset(),
    "reset": frozenset(),
    "ping": frozenset(),
    "hello": frozenset(),
    "pong": frozenset({"server_sent_ns"}),
    "error": frozenset({"fatal"}),
    "reset_ack": frozenset({"frame_seq"}),
}


def validate_control_message(
    message: Mapping[str, Any],
    *,
    allowed_types: Iterable[str] | None = None,
    allow_extra_fields: bool = False,
) -> dict[str, Any]:
    """Validate and return a shallow copy of a decoded JSON control message."""

    result = _mapping_copy(message, error_type=ControlMessageError, label="control message")
    if "type" not in result:
        raise ControlMessageError("control message is missing required field: type")
    message_type = _require_nonempty_string(
        result["type"], "type", error_type=ControlMessageError
    )

    if message_type not in CONTROL_MESSAGE_TYPES:
        raise UnsupportedMessageTypeError(
            f"unsupported control message type {message_type!r}; "
            f"expected one of {sorted(CONTROL_MESSAGE_TYPES)}"
        )

    if allowed_types is not None:
        allowed = frozenset(allowed_types)
        unknown_allowed = allowed - CONTROL_MESSAGE_TYPES
        if unknown_allowed:
            raise ValueError(f"allowed_types contains unknown type(s): {sorted(unknown_allowed)}")
        if message_type not in allowed:
            raise UnsupportedMessageTypeError(
                f"control message type {message_type!r} is not allowed here; "
                f"expected one of {sorted(allowed)}"
            )

    required = _CONTROL_REQUIRED_FIELDS[message_type]
    allowed_fields = required | _CONTROL_OPTIONAL_FIELDS[message_type]
    _require_fields(
        result, required, error_type=ControlMessageError, label=f"{message_type} message"
    )
    if not allow_extra_fields:
        _reject_extra_fields(
            result,
            allowed_fields,
            error_type=ControlMessageError,
            label=f"{message_type} message",
        )

    if message_type == "action":
        result["action_id"] = validate_action_id(result["action_id"])
        _require_int(result["client_seq"], "client_seq", error_type=ControlMessageError, minimum=0)
        _require_int(
            result["client_sent_ns"],
            "client_sent_ns",
            error_type=ControlMessageError,
            minimum=0,
        )
    elif message_type == "ping":
        _require_int(
            result["client_sent_ns"],
            "client_sent_ns",
            error_type=ControlMessageError,
            minimum=0,
        )
    elif message_type == "hello":
        validate_protocol_version(result["protocol_version"])
        _require_nonempty_string(result["gpu_model"], "gpu_model", error_type=ControlMessageError)
        _require_int(
            result["inference_steps"],
            "inference_steps",
            error_type=ControlMessageError,
            minimum=1,
        )
        _require_int(
            result["context_frames"],
            "context_frames",
            error_type=ControlMessageError,
            minimum=1,
        )
        for field, expected in (
            ("width", FRAME_WIDTH),
            ("height", FRAME_HEIGHT),
            ("channels", FRAME_CHANNELS),
        ):
            value = _require_int(result[field], field, error_type=ControlMessageError, minimum=1)
            if value != expected:
                raise ControlMessageError(f"field '{field}' must be {expected}, got {value}")
    elif message_type == "pong":
        _require_int(
            result["client_sent_ns"],
            "client_sent_ns",
            error_type=ControlMessageError,
            minimum=0,
        )
        if "server_sent_ns" in result:
            _require_int(
                result["server_sent_ns"],
                "server_sent_ns",
                error_type=ControlMessageError,
                minimum=0,
            )
    elif message_type == "error":
        _require_nonempty_string(result["code"], "code", error_type=ControlMessageError)
        _require_nonempty_string(result["message"], "message", error_type=ControlMessageError)
        if "fatal" in result and not isinstance(result["fatal"], bool):
            raise ControlMessageError("field 'fatal' must be a boolean")
    elif message_type == "reset_ack" and "frame_seq" in result:
        _require_int(result["frame_seq"], "frame_seq", error_type=ControlMessageError, minimum=0)

    return result


def _reject_json_constant(value: str) -> None:
    raise ControlMessageError(f"JSON control message contains non-standard number {value}")


def _json_object_no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ControlMessageError(f"JSON control message has duplicate field {key!r}")
        result[key] = value
    return result


def decode_control_message(
    payload: str | bytes | bytearray | memoryview,
    *,
    allowed_types: Iterable[str] | None = None,
    allow_extra_fields: bool = False,
) -> dict[str, Any]:
    """Decode and validate one UTF-8 JSON control message.

    WebSocket users should pass text frames (``str``).  Bytes are accepted for
    tests and non-WebSocket transports, but must contain valid UTF-8 JSON.
    """

    if isinstance(payload, str):
        text = payload
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        try:
            text = bytes(payload).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ControlMessageError(f"control message is not valid UTF-8: {exc}") from exc
    else:
        raise ControlMessageError(
            f"control payload must be str or UTF-8 bytes, got {type(payload).__name__}"
        )

    if not text.strip():
        raise ControlMessageError("control message is empty")

    try:
        decoded = json.loads(
            text,
            object_pairs_hook=_json_object_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except ControlMessageError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ControlMessageError(f"invalid JSON control message: {exc}") from exc

    return validate_control_message(
        decoded,
        allowed_types=allowed_types,
        allow_extra_fields=allow_extra_fields,
    )


def decode_client_message(payload: str | bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode a client-to-server action, reset, or ping message."""

    return decode_control_message(payload, allowed_types=CLIENT_MESSAGE_TYPES)


def encode_control_message(
    message: Mapping[str, Any], *, allow_extra_fields: bool = False
) -> str:
    """Validate a control message and encode it as compact JSON text."""

    validated = validate_control_message(message, allow_extra_fields=allow_extra_fields)
    try:
        return json.dumps(
            validated,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"could not encode JSON control message: {exc}") from exc


def make_action(action_id: int, client_seq: int, client_sent_ns: int) -> dict[str, Any]:
    return validate_control_message(
        {
            "type": "action",
            "action_id": action_id,
            "client_seq": client_seq,
            "client_sent_ns": client_sent_ns,
        }
    )


def make_reset() -> dict[str, str]:
    return {"type": "reset"}


def make_ping(client_sent_ns: int) -> dict[str, Any]:
    return validate_control_message({"type": "ping", "client_sent_ns": client_sent_ns})


def make_hello(
    gpu_model: str,
    *,
    inference_steps: int = 25,
    context_frames: int = 8,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    channels: int = FRAME_CHANNELS,
) -> dict[str, Any]:
    return validate_control_message(
        {
            "type": "hello",
            "protocol_version": PROTOCOL_VERSION,
            "gpu_model": gpu_model,
            "inference_steps": inference_steps,
            "context_frames": context_frames,
            "width": width,
            "height": height,
            "channels": channels,
        }
    )


def make_pong(client_sent_ns: int, *, server_sent_ns: int | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"type": "pong", "client_sent_ns": client_sent_ns}
    if server_sent_ns is not None:
        message["server_sent_ns"] = server_sent_ns
    return validate_control_message(message)


def make_error(code: str, message: str, *, fatal: bool | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "error", "code": code, "message": message}
    if fatal is not None:
        result["fatal"] = fatal
    return validate_control_message(result)


def make_reset_ack(*, frame_seq: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "reset_ack"}
    if frame_seq is not None:
        result["frame_seq"] = frame_seq
    return validate_control_message(result)


def _rgb_bytes(rgb: Any) -> bytes:
    if isinstance(rgb, np.ndarray):
        if rgb.shape != FRAME_SHAPE:
            raise FrameMessageError(
                f"rgb ndarray shape must be {FRAME_SHAPE}, got {tuple(rgb.shape)}"
            )
        if rgb.dtype != np.uint8:
            raise FrameMessageError(f"rgb ndarray dtype must be uint8, got {rgb.dtype}")
        result = rgb.tobytes(order="C")
    elif isinstance(rgb, (bytes, bytearray, memoryview)):
        result = bytes(rgb)
    else:
        raise FrameMessageError(
            "rgb must be bytes-like or a numpy.ndarray with shape "
            f"{FRAME_SHAPE} and dtype uint8; got {type(rgb).__name__}"
        )

    if len(result) != FRAME_NBYTES:
        raise FrameMessageError(
            f"rgb must contain exactly {FRAME_NBYTES} bytes "
            f"({FRAME_WIDTH}x{FRAME_HEIGHT}x{FRAME_CHANNELS}), got {len(result)}"
        )
    return result


def validate_frame_message(
    message: Mapping[str, Any], *, allow_extra_fields: bool = True
) -> dict[str, Any]:
    """Validate a decoded frame map and normalize ``rgb`` to immutable bytes."""

    result = _mapping_copy(message, error_type=FrameMessageError, label="frame message")
    _require_fields(
        result,
        FRAME_REQUIRED_FIELDS,
        error_type=FrameMessageError,
        label="frame message",
    )
    if not allow_extra_fields:
        _reject_extra_fields(
            result,
            FRAME_REQUIRED_FIELDS,
            error_type=FrameMessageError,
            label="frame message",
        )

    if result["type"] != "frame":
        raise FrameMessageError(f"field 'type' must be 'frame', got {result['type']!r}")

    _require_int(result["frame_seq"], "frame_seq", error_type=FrameMessageError, minimum=0)
    result["action_id"] = validate_action_id(result["action_id"])
    _require_int(result["client_seq"], "client_seq", error_type=FrameMessageError, minimum=0)
    _require_int(
        result["client_sent_ns"],
        "client_sent_ns",
        error_type=FrameMessageError,
        minimum=0,
    )

    result["server_inference_ms"] = _require_nonnegative_number(
        result["server_inference_ms"],
        "server_inference_ms",
        error_type=FrameMessageError,
    )
    result["server_frame_interval_ms"] = _require_nonnegative_number(
        result["server_frame_interval_ms"],
        "server_frame_interval_ms",
        error_type=FrameMessageError,
    )

    for field, expected in (
        ("width", FRAME_WIDTH),
        ("height", FRAME_HEIGHT),
        ("channels", FRAME_CHANNELS),
    ):
        value = _require_int(result[field], field, error_type=FrameMessageError, minimum=1)
        if value != expected:
            raise FrameMessageError(f"field '{field}' must be {expected}, got {value}")

    if result["dtype"] != FRAME_DTYPE:
        raise FrameMessageError(
            f"field 'dtype' must be {FRAME_DTYPE!r}, got {result['dtype']!r}"
        )
    result["rgb"] = _rgb_bytes(result["rgb"])
    return result


def make_frame_message(
    rgb: bytes | bytearray | memoryview | np.ndarray,
    *,
    frame_seq: int,
    action_id: int,
    client_seq: int,
    client_sent_ns: int,
    server_inference_ms: float,
    server_frame_interval_ms: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated frame map without serializing it."""

    message: dict[str, Any] = {
        "type": "frame",
        "frame_seq": frame_seq,
        "action_id": action_id,
        "client_seq": client_seq,
        "client_sent_ns": client_sent_ns,
        "server_inference_ms": server_inference_ms,
        "server_frame_interval_ms": server_frame_interval_ms,
        "width": FRAME_WIDTH,
        "height": FRAME_HEIGHT,
        "channels": FRAME_CHANNELS,
        "dtype": FRAME_DTYPE,
        "rgb": rgb,
    }
    if extra is not None:
        extras = _mapping_copy(extra, error_type=FrameMessageError, label="frame extra fields")
        collisions = sorted(extras.keys() & FRAME_REQUIRED_FIELDS)
        if collisions:
            raise FrameMessageError(
                "frame extra fields cannot override protocol field(s): " + ", ".join(collisions)
            )
        message.update(extras)
    return validate_frame_message(message)


def encode_frame_message(
    message: Mapping[str, Any], *, allow_extra_fields: bool = True
) -> bytes:
    """Validate and MessagePack-encode a frame map as a binary payload."""

    validated = validate_frame_message(message, allow_extra_fields=allow_extra_fields)
    try:
        return msgpack.packb(validated, use_bin_type=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SerializationError(f"could not encode MessagePack frame: {exc}") from exc


def pack_frame(
    rgb: bytes | bytearray | memoryview | np.ndarray,
    *,
    frame_seq: int,
    action_id: int,
    client_seq: int,
    client_sent_ns: int,
    server_inference_ms: float,
    server_frame_interval_ms: float,
    extra: Mapping[str, Any] | None = None,
) -> bytes:
    """Build and encode one exact RGB frame MessagePack payload."""

    return encode_frame_message(
        make_frame_message(
            rgb,
            frame_seq=frame_seq,
            action_id=action_id,
            client_seq=client_seq,
            client_sent_ns=client_sent_ns,
            server_inference_ms=server_inference_ms,
            server_frame_interval_ms=server_frame_interval_ms,
            extra=extra,
        )
    )


def decode_frame_message(
    payload: bytes | bytearray | memoryview, *, allow_extra_fields: bool = True
) -> dict[str, Any]:
    """Decode and validate one binary MessagePack frame payload."""

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise FrameMessageError(
            f"frame payload must be bytes-like, got {type(payload).__name__}"
        )
    raw_payload = bytes(payload)
    if not raw_payload:
        raise FrameMessageError("frame payload is empty")

    try:
        decoded = msgpack.unpackb(raw_payload, raw=False, strict_map_key=True)
    except Exception as exc:
        # msgpack exception classes differ slightly between supported releases;
        # preserving the original exception as __cause__ keeps diagnostics exact.
        raise FrameMessageError(f"invalid MessagePack frame payload: {exc}") from exc

    return validate_frame_message(decoded, allow_extra_fields=allow_extra_fields)


def unpack_frame(
    payload: bytes | bytearray | memoryview, *, allow_extra_fields: bool = True
) -> dict[str, Any]:
    """Public short name for :func:`decode_frame_message`."""

    return decode_frame_message(payload, allow_extra_fields=allow_extra_fields)


# Explicit compatibility aliases for callers that prefer serialization naming.
serialize_control = encode_control_message
deserialize_control = decode_control_message
serialize_frame = encode_frame_message
deserialize_frame = decode_frame_message
encode_frame = encode_frame_message
decode_frame = decode_frame_message

make_action_message = make_action
make_reset_message = make_reset
make_ping_message = make_ping
make_hello_message = make_hello
make_pong_message = make_pong
make_error_message = make_error


__all__ = [
    "PROTOCOL_VERSION",
    "FRAME_WIDTH",
    "FRAME_HEIGHT",
    "FRAME_CHANNELS",
    "FRAME_SHAPE",
    "FRAME_DTYPE",
    "FRAME_NBYTES",
    "WIDTH",
    "HEIGHT",
    "CHANNELS",
    "RGB_NBYTES",
    "ACTION_NOOP",
    "ACTION_RIGHT",
    "ACTION_LEFT",
    "ACTION_JUMP",
    "ACTION_RIGHT_JUMP",
    "ACTION_LEFT_JUMP",
    "ACTION_DOWN",
    "ACTION_NAMES",
    "VALID_ACTION_IDS",
    "MIN_ACTION_ID",
    "MAX_ACTION_ID",
    "CLIENT_MESSAGE_TYPES",
    "SERVER_MESSAGE_TYPES",
    "CONTROL_MESSAGE_TYPES",
    "FRAME_REQUIRED_FIELDS",
    "ProtocolError",
    "SerializationError",
    "MessageValidationError",
    "ControlMessageError",
    "FrameMessageError",
    "InvalidActionError",
    "UnsupportedMessageTypeError",
    "UnsupportedProtocolVersionError",
    "validate_action_id",
    "validate_protocol_version",
    "validate_control_message",
    "decode_control_message",
    "decode_client_message",
    "encode_control_message",
    "serialize_control",
    "deserialize_control",
    "make_action",
    "make_reset",
    "make_ping",
    "make_hello",
    "make_pong",
    "make_error",
    "make_reset_ack",
    "make_action_message",
    "make_reset_message",
    "make_ping_message",
    "make_hello_message",
    "make_pong_message",
    "make_error_message",
    "validate_frame_message",
    "make_frame_message",
    "encode_frame_message",
    "decode_frame_message",
    "pack_frame",
    "unpack_frame",
    "serialize_frame",
    "deserialize_frame",
    "encode_frame",
    "decode_frame",
]
