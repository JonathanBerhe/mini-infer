"""Shared interfaces for grammar-guided structured outputs.

`GrammarBackend` compiles a `ConstraintSpec` into a `CompiledGrammar`. Each
request creates one stateful `GrammarMatcher`, wrapped in
`GrammarLogitsProcessor` so it plugs directly into `SamplingParams.logits_processors`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

import torch


@dataclasses.dataclass(frozen=True)
class ConstraintSpec:
    """Backend-neutral description of one structured-output constraint."""

    kind: Literal["regex", "json_object", "json_schema"]
    regex: str | None = None
    json_schema: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind == "regex":
            if not self.regex:
                raise ValueError("regex constraint requires a non-empty pattern")
            if self.json_schema is not None:
                raise ValueError("regex constraint does not accept json_schema")
        elif self.kind == "json_schema":
            if self.json_schema is None:
                raise ValueError("json_schema constraint requires a schema mapping")
            if self.regex is not None:
                raise ValueError("json_schema constraint does not accept regex")
        else:
            if self.regex is not None or self.json_schema is not None:
                raise ValueError("json_object constraint accepts neither regex nor json_schema")

    @classmethod
    def from_regex(cls, pattern: str) -> ConstraintSpec:
        return cls(kind="regex", regex=pattern)

    @classmethod
    def from_json_object(cls) -> ConstraintSpec:
        return cls(kind="json_object")

    @classmethod
    def from_json_schema(cls, schema: Mapping[str, Any]) -> ConstraintSpec:
        return cls(kind="json_schema", json_schema=schema)

    def cache_key(self) -> tuple[str, str]:
        """Return a stable hashable key for compiled-grammar caching."""
        if self.kind == "regex":
            assert self.regex is not None
            return (self.kind, self.regex)
        if self.kind == "json_schema":
            assert self.json_schema is not None
            return (self.kind, json.dumps(self.json_schema, sort_keys=True, separators=(",", ":")))
        return (self.kind, "")


class GrammarMatcher(Protocol):
    """Per-request stateful matcher that masks disallowed token logits."""

    def accept_token(self, token_id: int) -> bool:
        """Advance the matcher by one committed token id.

        Returns True when the token is legal from the current state.
        """
        ...

    def is_terminated(self) -> bool:
        """Return True when only the end-of-sequence token stays legal."""
        ...

    def apply_bitmask(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask illegal token ids in a 1D `(vocab,)` tensor to `-inf`."""
        ...


class CompiledGrammar(Protocol):
    """Compiled grammar artifact that creates per-request `GrammarMatcher` objects."""

    def new_matcher(self) -> GrammarMatcher: ...


class GrammarBackend(Protocol):
    """Compiler that turns a `ConstraintSpec` into a `CompiledGrammar`."""

    @property
    def name(self) -> str: ...

    def compile(self, spec: ConstraintSpec) -> CompiledGrammar: ...


class GrammarLogitsProcessor:
    """`LogitsProcessor` adapter that drives one `GrammarMatcher` from `generated_ids`.

    Each call advances the matcher by any tokens added to `generated_ids` since
    the last step, then masks disallowed logits to `-inf`. Because advancement
    reads `generated_ids`, schedulers need no extra callback hooks.
    """

    def __init__(self, matcher: GrammarMatcher) -> None:
        self._matcher = matcher
        self._consumed = 0

    @property
    def matcher(self) -> GrammarMatcher:
        return self._matcher

    def __call__(self, generated_ids: Sequence[int], logits: torch.Tensor) -> torch.Tensor:
        if len(generated_ids) < self._consumed:
            raise ValueError(f"generated_ids shrank from {self._consumed} to {len(generated_ids)}")
        while self._consumed < len(generated_ids):
            token_id = int(generated_ids[self._consumed])
            if not self._matcher.accept_token(token_id):
                raise ValueError(f"grammar rejected previously emitted token id {token_id}")
            self._consumed += 1
        return self._matcher.apply_bitmask(logits)


def extract_vocab(tokenizer: Any) -> tuple[list[str], int | None, frozenset[int]]:
    """Return `(token_strings, eos_token_id, special_ids)` for a tokenizer.

    Works with both Hugging Face tokenizers wrapped by `Tokenizer` and minimal
    test doubles that expose `vocab_size`, `decode`, and `eos_token_id`.
    """
    vocab_size = int(tokenizer.vocab_size)
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = None if eos_raw is None else int(eos_raw)
    hf = getattr(tokenizer, "_tokenizer", None)
    special_ids: frozenset[int] = frozenset()
    if hf is not None:
        raw_special = getattr(hf, "all_special_ids", ())
        special_ids = frozenset(int(i) for i in raw_special)
        pieces = [
            "" if i in special_ids else str(hf.decode([i], skip_special_tokens=False))
            for i in range(vocab_size)
        ]
        return pieces, eos_id, special_ids

    if eos_id is not None:
        special_ids = frozenset({eos_id})
    pieces = ["" if i == eos_id else str(tokenizer.decode([i])) for i in range(vocab_size)]
    return pieces, eos_id, special_ids
