"""Zero-weight n-gram suffix proposer for speculative decoding.

This proposer matches the trailing suffix of a request against earlier spans in
its prompt and generated tokens, then proposes the tokens that followed the
most recent match. It uses no extra model weights, works on every paged model
family, and stays compatible with prefix caching.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

import torch

from mini_infer.engine.proposer import DraftState, DraftStats, Proposal
from mini_infer.engine.sampler import SamplingParams

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class NgramDraftState(DraftState):
    """Per-request rolling n-gram index for `NgramProposer`.

    `table` maps each seen n-gram tuple to the latest end index in the full
    token sequence (`prompt_token_ids + generated_ids`). Indexing stops at
    `len(tokens) - 1`, so a suffix lookup never matches itself.
    """

    table: dict[tuple[int, ...], int] = dataclasses.field(default_factory=dict)
    indexed_end: int = 0


@dataclasses.dataclass(frozen=True)
class NgramProposer:
    """Draft tokens by matching the longest n-gram suffix in prior context.

    `num_speculative_tokens` caps the draft length per round. `min_ngram_size`
    and `max_ngram_size` bound the suffix lengths searched from longest to
    shortest.
    """

    num_speculative_tokens: int = 4
    min_ngram_size: int = 2
    max_ngram_size: int = 4

    def __post_init__(self) -> None:
        if self.num_speculative_tokens < 1:
            raise ValueError(
                f"num_speculative_tokens must be >= 1, got {self.num_speculative_tokens}"
            )
        if self.min_ngram_size < 1:
            raise ValueError(f"min_ngram_size must be >= 1, got {self.min_ngram_size}")
        if self.max_ngram_size < self.min_ngram_size:
            raise ValueError(
                f"max_ngram_size ({self.max_ngram_size}) must be >= "
                f"min_ngram_size ({self.min_ngram_size})"
            )

    @property
    def max_draft_tokens(self) -> int:
        return self.num_speculative_tokens

    @property
    def tap_layers(self) -> frozenset[int]:
        return frozenset()

    @property
    def requires_hidden_state_taps(self) -> bool:
        return False

    def init_state(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: SamplingParams,
    ) -> DraftState | None:
        del prompt_token_ids
        if (
            sampling_params.top_k > 0
            or sampling_params.top_p < 1.0
            or sampling_params.logits_processors
        ):
            logger.info(
                "request not speculating: top_k=%d top_p=%.3f logits_processors=%d "
                "need the plain sampling path",
                sampling_params.top_k,
                sampling_params.top_p,
                len(sampling_params.logits_processors),
            )
            return None
        return NgramDraftState(stats=DraftStats())

    def on_prefill_chunk(
        self,
        state: DraftState,
        sink: dict[int, torch.Tensor] | None,
        lo: int,
        hi: int,
    ) -> None:
        del state, sink, lo, hi

    def on_prefill_done(self, state: DraftState) -> None:
        del state

    def draft(
        self,
        state: DraftState,
        *,
        prompt_token_ids: Sequence[int],
        generated_ids: Sequence[int],
        anchor: int,
        start: int,
        max_draft: int,
        temperature: float,
    ) -> Proposal:
        """Match the longest trailing n-gram and return the following tokens."""
        del anchor, start, max_draft, temperature
        assert isinstance(state, NgramDraftState)
        tokens = [*prompt_token_ids, *generated_ids]
        length = len(tokens)
        if length <= self.min_ngram_size:
            return Proposal(tokens=[])

        # Index all n-grams ending strictly before `length` so the current tail
        # cannot match itself. This update is idempotent on retries.
        start_end = max(self.min_ngram_size, state.indexed_end + 1)
        for end in range(start_end, length):
            upper = min(self.max_ngram_size, end)
            for width in range(self.min_ngram_size, upper + 1):
                state.table[tuple(tokens[end - width : end])] = end
        state.indexed_end = max(state.indexed_end, length - 1)

        max_width = min(self.max_ngram_size, length - 1)
        for width in range(max_width, self.min_ngram_size - 1, -1):
            suffix = tuple(tokens[length - width :])
            match_end = state.table.get(suffix)
            if match_end is not None and match_end < length:
                stop = min(length, match_end + self.num_speculative_tokens)
                return Proposal(tokens=tokens[match_end:stop])
        return Proposal(tokens=[])

    def on_verify(
        self,
        state: DraftState,
        *,
        accepted: int,
        bonus: int,
        new_start: int,
        sink: dict[int, torch.Tensor] | None,
        lo: int,
    ) -> None:
        del state, accepted, bonus, new_start, sink, lo
