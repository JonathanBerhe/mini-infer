"""Shared protocol, state, stats, and verify math for speculative draft proposers.

Any speculative decoder that plugs into `ContinuousScheduler` implements
`DraftProposer`. `DSparkSpec` and `NgramProposer` both use this interface, so
admission, packed verification, KV-cache truncation, stop sequences, and OOM
rollback stay in one scheduler path.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Protocol

import torch

from mini_infer.engine.sampler import SamplingParams


@dataclasses.dataclass
class DraftStats:
    """Per-request speculative counters shared by all draft proposers.

    `acceptance_lengths[i]` is `accepted + 1` for round i, including the bonus
    token. `proposal_lengths[i]` is the number of draft tokens offered in round
    i. `confidence_observations` pairs each predicted survival probability with
    whether that token survived.
    """

    acceptance_lengths: list[int] = dataclasses.field(default_factory=list)
    proposal_lengths: list[int] = dataclasses.field(default_factory=list)
    accepted_draft_lengths: list[int] = dataclasses.field(default_factory=list)
    n_target_forwards: int = 0
    n_drafter_forwards: int = 0
    confidence_observations: list[tuple[float, bool]] = dataclasses.field(default_factory=list)
    room_clamped_rounds: int = 0
    room_clamped_committed: int = 0
    scheduler_cut_tokens: int = 0

    @property
    def mean_acceptance_length(self) -> float:
        """Mean committed tokens per round, including the bonus token."""
        if not self.acceptance_lengths:
            return 0.0
        return sum(self.acceptance_lengths) / len(self.acceptance_lengths)

    @property
    def mean_proposal_length(self) -> float:
        if not self.proposal_lengths:
            return 0.0
        return sum(self.proposal_lengths) / len(self.proposal_lengths)

    def accept_rates_by_position(self, block_size: int) -> list[float | None]:
        """Return the cumulative survival rate for each draft position."""
        offered, survived = self._position_counts(block_size)
        return [(survived[p] / offered[p]) if offered[p] else None for p in range(block_size)]

    def _position_counts(self, block_size: int) -> tuple[list[int], list[int]]:
        """Count rounds that offered and accepted each draft position."""
        offered = [0] * block_size
        survived = [0] * block_size
        for proposal_len, accepted in zip(
            self.proposal_lengths, self.accepted_draft_lengths, strict=True
        ):
            for pos in range(block_size):
                if proposal_len > pos:
                    offered[pos] += 1
                if accepted > pos:
                    survived[pos] += 1
        return offered, survived

    def summary(self, block_size: int) -> SpecSummary:
        """Reduce these counters to a fixed-size summary that outlives the request."""
        offered, survived = self._position_counts(block_size)
        return SpecSummary(
            rounds=len(self.acceptance_lengths),
            committed=sum(self.acceptance_lengths),
            offered=sum(self.proposal_lengths),
            accepted=sum(self.accepted_draft_lengths),
            drafter_forwards=self.n_drafter_forwards,
            offered_by_position=tuple(offered),
            survived_by_position=tuple(survived),
            room_clamped_rounds=self.room_clamped_rounds,
            room_clamped_committed=self.room_clamped_committed,
            scheduler_cut=self.scheduler_cut_tokens,
        )


@dataclasses.dataclass(frozen=True)
class SpecSummary:
    """Fixed-size speculative statistics for one finished request.

    `committed` sums `accepted + 1` per round. `tau_unclamped` excludes rounds
    whose proposal was shortened to stay within `max_tokens`.
    """

    rounds: int
    committed: int
    offered: int
    accepted: int
    drafter_forwards: int
    offered_by_position: tuple[int, ...]
    survived_by_position: tuple[int, ...]
    room_clamped_rounds: int = 0
    room_clamped_committed: int = 0
    scheduler_cut: int = 0

    @property
    def tau(self) -> float:
        """Committed tokens per round, including the bonus token."""
        return self.committed / self.rounds if self.rounds else 0.0

    @property
    def tau_unclamped(self) -> float:
        """`tau` over rounds whose proposal was not shortened for room."""
        rounds = self.rounds - self.room_clamped_rounds
        committed = self.committed - self.room_clamped_committed
        return committed / rounds if rounds else 0.0

    @classmethod
    def pool(cls, summaries: list[SpecSummary]) -> SpecSummary:
        """Sum several request summaries before computing pooled ratios."""
        if not summaries:
            raise ValueError("cannot pool an empty list of summaries")
        width = len(summaries[0].offered_by_position)
        if any(len(s.offered_by_position) != width for s in summaries):
            raise ValueError("summaries come from drafters with different block sizes")
        return cls(
            rounds=sum(s.rounds for s in summaries),
            committed=sum(s.committed for s in summaries),
            offered=sum(s.offered for s in summaries),
            accepted=sum(s.accepted for s in summaries),
            drafter_forwards=sum(s.drafter_forwards for s in summaries),
            offered_by_position=tuple(
                sum(s.offered_by_position[p] for s in summaries) for p in range(width)
            ),
            survived_by_position=tuple(
                sum(s.survived_by_position[p] for s in summaries) for p in range(width)
            ),
            room_clamped_rounds=sum(s.room_clamped_rounds for s in summaries),
            room_clamped_committed=sum(s.room_clamped_committed for s in summaries),
            scheduler_cut=sum(s.scheduler_cut for s in summaries),
        )


@dataclasses.dataclass(frozen=True)
class Proposal:
    """One drafted block returned by a `DraftProposer`.

    `draft_probs` is `(1, k, vocab)` for distribution drafters such as DSpark,
    or None for deterministic one-hot drafters such as `NgramProposer`.
    """

    tokens: list[int]
    draft_probs: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    ran_drafter_forward: bool = False


@dataclasses.dataclass
class DraftState:
    """Per-request speculative state stored on `RunningRequest.spec`."""

    stats: DraftStats = dataclasses.field(default_factory=DraftStats)
    anchor: int | None = None
    offered: list[int] | None = None
    draft_probs: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    start: int | None = None
    drafted_for_start: int | None = None
    room_clamped: bool = False


class DraftProposer(Protocol):
    """Interface for speculative drafters plugged into `ContinuousScheduler`."""

    @property
    def max_draft_tokens(self) -> int:
        """Maximum number of draft tokens proposed in one round."""
        ...

    @property
    def tap_layers(self) -> frozenset[int]:
        """Target layer indices to tap during forwards, or empty if none."""
        ...

    @property
    def requires_hidden_state_taps(self) -> bool:
        """Whether this proposer needs hidden-state taps from the target model."""
        ...

    def init_state(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: SamplingParams,
    ) -> DraftState | None:
        """Return per-request state when the request can speculate, else None."""
        ...

    def on_prefill_chunk(
        self,
        state: DraftState,
        sink: dict[int, torch.Tensor] | None,
        lo: int,
        hi: int,
    ) -> None:
        """Record any target hidden-state rows from one prefill chunk."""
        ...

    def on_prefill_done(self, state: DraftState) -> None:
        """Finalize prefill state right before sampling the first anchor."""
        ...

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
        """Propose draft tokens for the current verify round."""
        ...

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
        """Update proposer state after verifying one round."""
        ...


def verify_proposal(
    verify_logits: torch.Tensor,
    *,
    offered: list[int],
    draft_probs: torch.Tensor | None,
    temperature: float,
) -> tuple[int, int]:
    """Accept a prefix of `offered` and return `(accepted, bonus)`.

    `verify_logits` has shape `(1, 1 + len(offered), vocab)` over
    `[anchor, *offered]`. When `temperature < 1e-5`, verification uses exact
    greedy argmax matching. At higher temperatures, `draft_probs=None` runs
    one-hot rejection sampling, which preserves the exact target distribution.
    """
    if temperature < 1e-5:
        target_argmax = verify_logits[0].argmax(dim=-1).tolist()
        accepted = 0
        for i, tok in enumerate(offered):
            if target_argmax[i] == tok:
                accepted += 1
            else:
                break
        return accepted, int(target_argmax[accepted])

    from mini_infer.engine.dspark.sampling import (
        accepted_prefix_length,
        logits_to_probs,
        sample_from_probs,
        sample_residual,
    )

    target_probs = logits_to_probs(verify_logits, temperature)
    if not offered:
        return 0, int(sample_from_probs(target_probs[:, -1:, :])[0, 0].item())

    if draft_probs is not None:
        proposed = torch.tensor([offered], device=verify_logits.device, dtype=torch.long)
        accepted = accepted_prefix_length(
            target_probs[:, :-1, :], draft_probs[:, : len(offered), :], proposed
        )
        if accepted < len(offered):
            bonus_t = sample_residual(target_probs[:, accepted, :], draft_probs[:, accepted, :])
            return accepted, int(bonus_t[0].item())
        return accepted, int(sample_from_probs(target_probs[:, -1:, :])[0, 0].item())

    # One-hot draft distribution q(tok) = 1: accept with probability p_t(tok),
    # and on rejection draw from p_t with tok zeroed and renormalized.
    probs = target_probs[0]
    accepted = 0
    for i, tok in enumerate(offered):
        p_tok = float(probs[i, tok].item())
        if float(torch.rand((), device=probs.device).item()) < p_tok:
            accepted += 1
        else:
            break
    if accepted < len(offered):
        residual = probs[accepted].clone()
        residual[offered[accepted]] = 0.0
        total = float(residual.sum().item())
        if total > 0.0:
            residual = residual / total
            bonus = int(sample_from_probs(residual.unsqueeze(0).unsqueeze(0))[0, 0].item())
        else:
            bonus = int(probs[accepted].argmax().item())
        return accepted, bonus
    return accepted, int(sample_from_probs(target_probs[:, -1:, :])[0, 0].item())
