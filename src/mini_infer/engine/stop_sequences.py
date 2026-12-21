"""Streaming stop-sequence matcher with a bounded holdback buffer.

A stop sequence can span several tokens or land inside one token. This matcher
holds back only the shortest suffix that can still complete a stop sequence, so
streaming output never leaks a partial stop sequence.
"""

from __future__ import annotations

from collections.abc import Sequence


class StopSequenceMatcher:
    """Detect stop strings across streaming text deltas without leaking prefixes.

    `push(delta)` returns `(safe_text, stopped)`. When a stop string matches,
    `safe_text` contains the text before the earliest match and `stopped` is
    True. When generation ends without a stop match, call `flush()` to emit any
    held suffix.
    """

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        cleaned = tuple(stop_sequences)
        if not cleaned:
            raise ValueError("stop_sequences must not be empty")
        if any(not seq for seq in cleaned):
            raise ValueError("stop sequences must be non-empty strings")
        self._stop = cleaned
        self._prefixes = frozenset(seq[:i] for seq in cleaned for i in range(1, len(seq)))
        self._max_prefix_len = max(len(seq) - 1 for seq in cleaned)
        self._pending = ""
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    def push(self, delta: str) -> tuple[str, bool]:
        """Consume `delta` and return `(text_to_emit, matched_stop)`."""
        if self._stopped:
            return "", True
        if delta:
            self._pending += delta

        earliest: int | None = None
        for seq in self._stop:
            idx = self._pending.find(seq)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            out = self._pending[:earliest]
            self._pending = ""
            self._stopped = True
            return out, True

        hold = 0
        limit = min(len(self._pending), self._max_prefix_len)
        for k in range(limit, 0, -1):
            if self._pending[-k:] in self._prefixes:
                hold = k
                break
        if hold == 0:
            out = self._pending
            self._pending = ""
            return out, False
        cut = len(self._pending) - hold
        out = self._pending[:cut]
        self._pending = self._pending[cut:]
        return out, False

    def flush(self) -> str:
        """Return any held suffix when the request ends without a stop match."""
        if self._stopped or not self._pending:
            self._pending = ""
            return ""
        out = self._pending
        self._pending = ""
        return out
