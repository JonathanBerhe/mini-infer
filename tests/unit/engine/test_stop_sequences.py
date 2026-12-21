"""Unit tests for `StopSequenceMatcher`."""

from __future__ import annotations

import pytest

from mini_infer.engine.stop_sequences import StopSequenceMatcher


def test_single_token_and_mid_token_match() -> None:
    matcher = StopSequenceMatcher(("END",))
    out, stopped = matcher.push("hello END world")
    assert out == "hello "
    assert stopped is True
    assert matcher.stopped is True
    assert matcher.flush() == ""


def test_split_stop_sequence_never_leaks_prefix() -> None:
    matcher = StopSequenceMatcher(("END",))
    chunks = ["Hi ", "E", "N", "D!"]
    emitted: list[str] = []
    stopped = False
    for chunk in chunks:
        out, stopped = matcher.push(chunk)
        emitted.append(out)
        if stopped:
            break
    assert stopped is True
    assert "".join(emitted) == "Hi "
    assert emitted == ["Hi ", "", "", ""]


def test_false_alarm_prefix_flushes_on_mismatch() -> None:
    matcher = StopSequenceMatcher(("END",))
    assert matcher.push("Hi E") == ("Hi ", False)
    assert matcher.push("x") == ("Ex", False)
    assert matcher.flush() == ""


def test_repeated_leading_char_emits_safe_prefix_and_stops() -> None:
    matcher = StopSequenceMatcher(("END",))
    assert matcher.push("EE") == ("E", False)
    assert matcher.push("ND") == ("", True)
    assert matcher.flush() == ""


def test_earliest_match_wins_across_multiple_stop_sequences() -> None:
    matcher = StopSequenceMatcher(("bc", "ab"))
    assert matcher.push("xabc") == ("x", True)


def test_flush_releases_held_suffix_without_stop_match() -> None:
    matcher = StopSequenceMatcher(("END",))
    assert matcher.push("Hi EN") == ("Hi ", False)
    assert matcher.flush() == "EN"
    assert matcher.flush() == ""


def test_invalid_stop_sequences_raise() -> None:
    with pytest.raises(ValueError, match="not be empty"):
        StopSequenceMatcher(())
    with pytest.raises(ValueError, match="non-empty"):
        StopSequenceMatcher(("ok", ""))
