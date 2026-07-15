from __future__ import annotations

import json
import math

import msgpack
import numpy as np
import pytest

import protocol


@pytest.fixture
def rgb_bytes() -> bytes:
    # A non-uniform deterministic buffer catches channel/order corruption.
    return bytes(index % 251 for index in range(protocol.FRAME_NBYTES))


@pytest.fixture
def frame_message(rgb_bytes: bytes) -> dict[str, object]:
    return protocol.make_frame_message(
        rgb_bytes,
        frame_seq=17,
        action_id=4,
        client_seq=25,
        client_sent_ns=123_456_789,
        server_inference_ms=987.25,
        server_frame_interval_ms=1_005.5,
    )


def test_protocol_constants_match_wire_specification() -> None:
    assert protocol.PROTOCOL_VERSION == 1
    assert protocol.FRAME_SHAPE == (64, 64, 3)
    assert protocol.FRAME_DTYPE == "uint8"
    assert protocol.FRAME_NBYTES == 64 * 64 * 3 == 12_288
    assert protocol.VALID_ACTION_IDS == frozenset(range(7))
    assert protocol.ACTION_NAMES == {
        0: "NO-OP",
        1: "RIGHT",
        2: "LEFT",
        3: "JUMP",
        4: "RIGHT + JUMP",
        5: "LEFT + JUMP",
        6: "DOWN",
    }


@pytest.mark.parametrize("action_id", range(7))
def test_validate_action_accepts_every_defined_action(action_id: int) -> None:
    assert protocol.validate_action_id(action_id) == action_id


@pytest.mark.parametrize("action_id", [-100, -1, 7, 100, True, False, 1.0, "1", None])
def test_validate_action_rejects_out_of_range_or_non_integer_values(action_id: object) -> None:
    with pytest.raises(protocol.InvalidActionError, match="action_id"):
        protocol.validate_action_id(action_id)


def test_action_control_message_round_trip_is_compact_json() -> None:
    message = protocol.make_action(action_id=4, client_seq=25, client_sent_ns=123_456_789)
    payload = protocol.encode_control_message(message)

    assert isinstance(payload, str)
    assert " " not in payload
    assert protocol.decode_client_message(payload) == message


@pytest.mark.parametrize("wrapper", [bytes, bytearray, memoryview])
def test_control_decoder_accepts_utf8_bytes_like_payloads(wrapper: type) -> None:
    raw = b'{"type":"ping","client_sent_ns":42}'
    assert protocol.decode_client_message(wrapper(raw)) == {
        "type": "ping",
        "client_sent_ns": 42,
    }


def test_reset_and_ping_builders_produce_spec_messages() -> None:
    assert protocol.make_reset() == {"type": "reset"}
    assert protocol.make_ping(99) == {"type": "ping", "client_sent_ns": 99}
    assert protocol.decode_client_message('{"type":"reset"}') == {"type": "reset"}


def test_hello_builder_produces_exact_base_configuration() -> None:
    hello = protocol.make_hello("NVIDIA T4")

    assert hello == {
        "type": "hello",
        "protocol_version": 1,
        "gpu_model": "NVIDIA T4",
        "inference_steps": 25,
        "context_frames": 8,
        "width": 64,
        "height": 64,
        "channels": 3,
    }
    assert protocol.decode_control_message(protocol.encode_control_message(hello)) == hello


def test_pong_error_and_reset_ack_builders_are_valid_control_messages() -> None:
    pong = protocol.make_pong(10, server_sent_ns=20)
    error = protocol.make_error("invalid_action", "action_id must be 0..6", fatal=False)
    reset_ack = protocol.make_reset_ack(frame_seq=0)

    assert pong == {"type": "pong", "client_sent_ns": 10, "server_sent_ns": 20}
    assert error == {
        "type": "error",
        "code": "invalid_action",
        "message": "action_id must be 0..6",
        "fatal": False,
    }
    assert reset_ack == {"type": "reset_ack", "frame_seq": 0}
    for message in (pong, error, reset_ack):
        assert protocol.decode_control_message(protocol.encode_control_message(message)) == message


def test_client_decoder_rejects_server_control_messages() -> None:
    payload = protocol.encode_control_message(protocol.make_hello("Mock GPU"))
    with pytest.raises(protocol.UnsupportedMessageTypeError, match="not allowed"):
        protocol.decode_client_message(payload)


@pytest.mark.parametrize(
    ("payload", "error_fragment"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("not json", "invalid JSON"),
        ("[]", "object/map"),
        ("null", "object/map"),
        ('{"action_id":1}', "missing required field: type"),
        ('{"type":"unknown"}', "unsupported control message type"),
        ('{"type":"action","action_id":1}', "missing required field"),
        ('{"type":"reset","unexpected":1}', "unexpected field"),
        ('{"type":"ping","client_sent_ns":-1}', "must be >= 0"),
        ('{"type":"ping","client_sent_ns":true}', "must be an integer"),
        ('{"type":"ping","client_sent_ns":NaN}', "non-standard number"),
        ('{"type":"ping","type":"reset","client_sent_ns":1}', "duplicate field"),
    ],
)
def test_control_decoder_reports_malformed_messages_explicitly(
    payload: str, error_fragment: str
) -> None:
    with pytest.raises(protocol.ControlMessageError, match=error_fragment):
        protocol.decode_control_message(payload)


def test_control_decoder_rejects_invalid_utf8_and_non_text_types() -> None:
    with pytest.raises(protocol.ControlMessageError, match="not valid UTF-8"):
        protocol.decode_control_message(b"\xff")
    with pytest.raises(protocol.ControlMessageError, match="must be str or UTF-8 bytes"):
        protocol.decode_control_message(123)  # type: ignore[arg-type]


def test_control_extra_fields_can_be_allowed_explicitly() -> None:
    payload = '{"type":"ping","client_sent_ns":1,"trace_id":"abc"}'
    message = protocol.decode_control_message(payload, allow_extra_fields=True)
    assert message["trace_id"] == "abc"


@pytest.mark.parametrize("action_id", [-1, 7, True, 2.5, "2"])
def test_action_message_rejects_invalid_action_ids(action_id: object) -> None:
    payload = json.dumps(
        {"type": "action", "action_id": action_id, "client_seq": 1, "client_sent_ns": 2}
    )
    with pytest.raises(protocol.InvalidActionError):
        protocol.decode_client_message(payload)


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("protocol_version", 2, protocol.UnsupportedProtocolVersionError),
        ("protocol_version", True, protocol.ControlMessageError),
        ("gpu_model", "", protocol.ControlMessageError),
        ("inference_steps", 0, protocol.ControlMessageError),
        ("context_frames", -1, protocol.ControlMessageError),
        ("width", 65, protocol.ControlMessageError),
        ("height", 32, protocol.ControlMessageError),
        ("channels", 4, protocol.ControlMessageError),
    ],
)
def test_hello_validation_rejects_incompatible_peer_configuration(
    field: str, value: object, error_type: type[Exception]
) -> None:
    hello = protocol.make_hello("Mock GPU")
    hello[field] = value
    with pytest.raises(error_type):
        protocol.validate_control_message(hello)


def test_error_message_requires_boolean_fatal_flag() -> None:
    with pytest.raises(protocol.ControlMessageError, match="must be a boolean"):
        protocol.validate_control_message(
            {"type": "error", "code": "bad", "message": "bad request", "fatal": 1}
        )


def test_frame_round_trip_preserves_every_rgb_byte(
    frame_message: dict[str, object], rgb_bytes: bytes
) -> None:
    payload = protocol.encode_frame_message(frame_message)
    decoded = protocol.unpack_frame(payload)

    assert isinstance(payload, bytes)
    assert decoded == frame_message
    assert decoded["rgb"] == rgb_bytes
    assert len(decoded["rgb"]) == protocol.FRAME_NBYTES


def test_frame_payload_uses_messagepack_bin_not_json_or_base64(
    frame_message: dict[str, object], rgb_bytes: bytes
) -> None:
    payload = protocol.encode_frame_message(frame_message)
    raw_message = msgpack.unpackb(payload, raw=False)

    assert isinstance(raw_message["rgb"], bytes)
    assert raw_message["rgb"] == rgb_bytes
    assert len(raw_message["rgb"]) == 12_288
    assert not payload.startswith(b"{")


def test_pack_frame_convenience_helper_populates_exact_schema(rgb_bytes: bytes) -> None:
    payload = protocol.pack_frame(
        rgb_bytes,
        frame_seq=1,
        action_id=6,
        client_seq=2,
        client_sent_ns=3,
        server_inference_ms=4.5,
        server_frame_interval_ms=6,
    )
    frame = protocol.deserialize_frame(payload)

    assert set(frame) == protocol.FRAME_REQUIRED_FIELDS
    assert frame["type"] == "frame"
    assert frame["server_frame_interval_ms"] == 6.0
    assert frame["width"] == frame["height"] == 64
    assert frame["channels"] == 3
    assert frame["dtype"] == "uint8"


def test_numpy_rgb_array_is_serialized_in_rgb_c_order() -> None:
    rgb = np.arange(protocol.FRAME_NBYTES, dtype=np.int64).astype(np.uint8).reshape(
        protocol.FRAME_SHAPE
    )
    # Fortran order exercises normalization rather than relying on contiguity.
    rgb = np.asfortranarray(rgb)
    frame = protocol.make_frame_message(
        rgb,
        frame_seq=0,
        action_id=0,
        client_seq=0,
        client_sent_ns=0,
        server_inference_ms=0,
        server_frame_interval_ms=0,
    )

    assert frame["rgb"] == rgb.tobytes(order="C")
    reconstructed = np.frombuffer(frame["rgb"], dtype=np.uint8).reshape(protocol.FRAME_SHAPE)
    np.testing.assert_array_equal(reconstructed, rgb)


@pytest.mark.parametrize("wrapper", [bytearray, memoryview])
def test_frame_accepts_other_bytes_like_rgb_values(wrapper: type, rgb_bytes: bytes) -> None:
    frame = protocol.make_frame_message(
        wrapper(rgb_bytes),
        frame_seq=0,
        action_id=0,
        client_seq=0,
        client_sent_ns=0,
        server_inference_ms=0,
        server_frame_interval_ms=0,
    )
    assert isinstance(frame["rgb"], bytes)
    assert frame["rgb"] == rgb_bytes


@pytest.mark.parametrize("bad_length", [0, 1, 12_287, 12_289, 24_576])
def test_frame_rejects_rgb_buffers_that_are_not_exactly_12288_bytes(bad_length: int) -> None:
    with pytest.raises(protocol.FrameMessageError, match="exactly 12288 bytes"):
        protocol.make_frame_message(
            bytes(bad_length),
            frame_seq=0,
            action_id=0,
            client_seq=0,
            client_sent_ns=0,
            server_inference_ms=0,
            server_frame_interval_ms=0,
        )


def test_frame_rejects_wrong_numpy_shape_and_dtype() -> None:
    with pytest.raises(protocol.FrameMessageError, match="shape must be"):
        protocol.make_frame_message(
            np.zeros((3, 64, 64), dtype=np.uint8),
            frame_seq=0,
            action_id=0,
            client_seq=0,
            client_sent_ns=0,
            server_inference_ms=0,
            server_frame_interval_ms=0,
        )
    with pytest.raises(protocol.FrameMessageError, match="dtype must be uint8"):
        protocol.make_frame_message(
            np.zeros(protocol.FRAME_SHAPE, dtype=np.float32),
            frame_seq=0,
            action_id=0,
            client_seq=0,
            client_sent_ns=0,
            server_inference_ms=0,
            server_frame_interval_ms=0,
        )


@pytest.mark.parametrize(
    ("field", "value", "error_fragment"),
    [
        ("type", "jpeg", "must be 'frame'"),
        ("frame_seq", -1, "must be >= 0"),
        ("frame_seq", True, "must be an integer"),
        ("action_id", 7, "between 0 and 6"),
        ("client_seq", 1.0, "must be an integer"),
        ("client_sent_ns", -1, "must be >= 0"),
        ("server_inference_ms", -0.1, "must be >= 0"),
        ("server_inference_ms", math.nan, "must be finite"),
        ("server_frame_interval_ms", math.inf, "must be finite"),
        ("server_frame_interval_ms", True, "must be a finite number"),
        ("width", 32, "must be 64"),
        ("height", 65, "must be 64"),
        ("channels", 4, "must be 3"),
        ("dtype", "float32", "must be 'uint8'"),
    ],
)
def test_frame_validation_rejects_bad_metadata(
    frame_message: dict[str, object], field: str, value: object, error_fragment: str
) -> None:
    frame_message[field] = value
    with pytest.raises(protocol.ProtocolError, match=error_fragment):
        protocol.validate_frame_message(frame_message)


def test_frame_validation_reports_missing_fields(frame_message: dict[str, object]) -> None:
    del frame_message["rgb"]
    with pytest.raises(protocol.FrameMessageError, match="missing required field.*rgb"):
        protocol.validate_frame_message(frame_message)


def test_frame_extras_round_trip_by_default_and_can_be_rejected(
    rgb_bytes: bytes,
) -> None:
    payload = protocol.pack_frame(
        rgb_bytes,
        frame_seq=1,
        action_id=1,
        client_seq=1,
        client_sent_ns=1,
        server_inference_ms=1,
        server_frame_interval_ms=1,
        extra={"actions_replaced": 9},
    )
    assert protocol.unpack_frame(payload)["actions_replaced"] == 9
    with pytest.raises(protocol.FrameMessageError, match="unexpected field.*actions_replaced"):
        protocol.unpack_frame(payload, allow_extra_fields=False)


def test_frame_extra_fields_cannot_override_wire_schema(rgb_bytes: bytes) -> None:
    with pytest.raises(protocol.FrameMessageError, match="cannot override.*rgb"):
        protocol.make_frame_message(
            rgb_bytes,
            frame_seq=0,
            action_id=0,
            client_seq=0,
            client_sent_ns=0,
            server_inference_ms=0,
            server_frame_interval_ms=0,
            extra={"rgb": b"not allowed"},
        )


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not-msgpack",
        msgpack.packb(["not", "a", "map"], use_bin_type=True),
        msgpack.packb({"type": "frame"}, use_bin_type=True),
    ],
)
def test_frame_decoder_reports_empty_malformed_or_wrong_schema_payloads(payload: bytes) -> None:
    with pytest.raises(protocol.FrameMessageError):
        protocol.unpack_frame(payload)


def test_frame_decoder_rejects_trailing_messagepack_data(
    frame_message: dict[str, object]
) -> None:
    payload = protocol.encode_frame_message(frame_message) + msgpack.packb(1)
    with pytest.raises(protocol.FrameMessageError, match="invalid MessagePack"):
        protocol.unpack_frame(payload)


def test_frame_decoder_rejects_text_and_non_bytes_payloads() -> None:
    with pytest.raises(protocol.FrameMessageError, match="bytes-like"):
        protocol.unpack_frame("not binary")  # type: ignore[arg-type]
    with pytest.raises(protocol.FrameMessageError, match="bytes-like"):
        protocol.unpack_frame(123)  # type: ignore[arg-type]


def test_frame_decoder_rejects_non_string_map_keys(frame_message: dict[str, object]) -> None:
    frame_message[1] = "invalid key"  # type: ignore[index]
    payload = msgpack.packb(frame_message, use_bin_type=True)
    with pytest.raises(protocol.FrameMessageError, match="map key|keys must be strings"):
        protocol.unpack_frame(payload)


def test_frame_encoder_wraps_unserializable_extra_field_error(
    frame_message: dict[str, object]
) -> None:
    frame_message["unserializable"] = object()
    with pytest.raises(protocol.SerializationError, match="could not encode MessagePack"):
        protocol.encode_frame_message(frame_message)


def test_validation_returns_copies_instead_of_mutating_callers(
    frame_message: dict[str, object], rgb_bytes: bytes
) -> None:
    mutable_rgb = bytearray(rgb_bytes)
    frame_message["rgb"] = mutable_rgb
    validated_frame = protocol.validate_frame_message(frame_message)
    control = {"type": "ping", "client_sent_ns": 1}
    validated_control = protocol.validate_control_message(control)

    assert validated_frame is not frame_message
    assert validated_frame["rgb"] is not mutable_rgb
    assert frame_message["rgb"] is mutable_rgb
    assert validated_control is not control
