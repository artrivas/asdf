from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import pytest

from client_pygame import (
    LatestSlot,
    action_from_flags,
    action_to_frame_ms,
    redact_sensitive,
    skipped_sequences,
    websocket_url_with_token,
)


@pytest.mark.parametrize(
    ("left", "right", "jump", "down", "expected"),
    [
        (False, False, False, False, 0),
        (False, True, False, False, 1),
        (True, False, False, False, 2),
        (False, False, True, False, 3),
        (False, True, True, False, 4),
        (True, False, True, False, 5),
        (False, False, False, True, 6),
        (True, True, False, False, 1),
        (True, True, True, True, 4),
    ],
)
def test_action_mapping(left, right, jump, down, expected) -> None:
    assert action_from_flags(left=left, right=right, jump=jump, down=down) == expected


def test_latest_slot_has_capacity_one() -> None:
    slot: LatestSlot[int] = LatestSlot()
    assert slot.pop() is None
    assert slot.put(1) is False
    assert slot.put(2) is True
    assert slot.put(3) is True
    assert slot.replacements == 2
    assert slot.pop() == 3
    assert slot.pop() is None


def test_url_builder_preserves_other_query_and_replaces_token() -> None:
    built = websocket_url_with_token(
        "wss://studio.example/ws?prefix=yes&token=old", "a token/+"
    )
    parts = urlsplit(built)
    assert parts.scheme == "wss"
    assert parts.path == "/ws"
    assert parse_qs(parts.query) == {"prefix": ["yes"], "token": ["a token/+"]}
    assert "old" not in built


@pytest.mark.parametrize("url", ["http://example/ws", "ws:///ws", "not-a-url"])
def test_url_builder_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(ValueError):
        websocket_url_with_token(url, "secret")


def test_diagnostics_redact_raw_and_encoded_tokens() -> None:
    token = "space and/+"
    text = (
        "wss://example/ws?token=space+and%2F%2B failed; "
        "raw=space and/+"
    )
    redacted = redact_sensitive(text, token)
    assert token not in redacted
    assert "space+and%2F%2B" not in redacted
    assert "token=<redacted>" in redacted


def test_action_to_frame_uses_one_local_clock() -> None:
    assert action_to_frame_ms(1_000_000_000, 1_025_000_000) == 25.0
    assert action_to_frame_ms(0, 1) is None
    assert action_to_frame_ms(10, 9) is None


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [(None, 0, 0), (None, 4, 4), (2, 3, 0), (2, 8, 5), (8, 8, 0), (8, 7, 0)],
)
def test_skipped_sequences(previous, current, expected) -> None:
    assert skipped_sequences(previous, current) == expected
