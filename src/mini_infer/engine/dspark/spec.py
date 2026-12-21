"""The DSpark round math that the batch-1 runner and the scheduler share.

DSpark is a speculative decoder: a small drafter proposes a block of tokens, and
one target forward verifies them and keeps an accepted prefix. Both
`DSparkSpeculativeRunner` and `ContinuousScheduler` call `propose_block` and
`verify_block`, so the fp32-exact batch-1 tests also cover the scheduler's math.
`DSparkSpec` and `SpecDecodeState` serve only the scheduler (ADR-031).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

import torch

from mini_infer.engine.dspark.draft_cache import DSparkDraftCache
from mini_infer.engine.dspark.drafter import Qwen3DSparkDrafter
from mini_infer.engine.dspark.proposal import confident_prefix_length
from mini_infer.engine.dspark.sampling import (
    logits_to_probs,
)
from mini_infer.engine.dspark.verify_scheduler import CapacityCurve
from mini_infer.engine.proposer import (
    DraftState,
    DraftStats,
    Proposal,
    verify_proposal,
)
from mini_infer.engine.proposer import (
    SpecSummary as SpecSummary,
)
from mini_infer.engine.sampler import SamplingParams

logger = logging.getLogger(__name__)

# Alias kept for existing DSpark callers and tests.
DSparkStats = DraftStats


def propose_block(
    drafter: Qwen3DSparkDrafter,
    *,
    anchor: int,
    context: torch.Tensor,
    start: int,
    draft_cache: DSparkDraftCache,
    temperature: float,
) -> tuple[list[int], torch.Tensor | None, torch.Tensor]:
    """One drafter round: draft tokens, confidence logits, and draft probs.

    The drafter samples the tokens from the Markov-corrected logits, and the probs
    come from the same logits. Rejection sampling against the raw base logits
    breaks the output distribution with no error.

    On return, `draft_cache` holds exactly `start` positions: this function always
    drops the block K/V (ADR-027: no catch-up step).
    """
    cfg = drafter.cfg
    block_size = cfg.block_size
    device = context.device
    draft_ids_list = [anchor] + [cfg.mask_token_id] * (block_size - 1)
    draft_input_ids = torch.tensor([draft_ids_list], dtype=torch.long, device=device)

    # One span of positions, ctx_len + block_size long: the injected context, then the
    # block. RoPE rotates keys over all of it and queries over the tail (ADR-027 point 4).
    cache_len = draft_cache.get_seq_length()
    position_ids = torch.arange(
        cache_len, start + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)
    greedy = temperature < 1e-5

    with torch.inference_mode():
        block_hidden = drafter.forward_backbone(
            noise_embedding=drafter.embed_tokens(draft_input_ids),
            target_hidden_states=context,
            position_ids=position_ids,
            past_key_values=draft_cache,
        )
        draft_cache.truncate_to(start)

        hidden = block_hidden[:, :block_size, :]
        base_logits = drafter.compute_logits(hidden)
        sampled, corrected_logits = drafter.sample_draft_tokens(
            base_logits,
            first_prev_token_ids=draft_input_ids[:, 0],
            temperature=temperature,
            need_logits=not greedy,
        )
        # Greedy verification compares argmax values directly and never reads `draft_probs`.
        draft_probs = (
            torch.empty((1, 0, 0), dtype=torch.float32, device=device)
            if greedy
            else logits_to_probs(corrected_logits, temperature)
        )
        confidence = drafter.predict_confidence_step(
            hidden,
            prev_token_ids=torch.cat([draft_input_ids[:, :1], sampled[:, :-1]], dim=1),
        )
    return sampled[0].tolist(), confidence, draft_probs


def verify_block(
    verify_logits: torch.Tensor,
    *,
    offered: list[int],
    draft_probs: torch.Tensor,
    temperature: float,
) -> tuple[int, int]:
    """Accept a prefix of `offered` and pick the bonus token that follows it."""
    return verify_proposal(
        verify_logits,
        offered=offered,
        draft_probs=draft_probs,
        temperature=temperature,
    )


def context_window(
    sink: dict[int, torch.Tensor],
    ordered_taps: list[int],
    lo: int,
    hi: int,
) -> torch.Tensor:
    """One request's rows of a packed tap sink, concatenated in config order.

    `sink[layer]` is `(1, total_q, hidden)` over all requests, and `[lo, hi)` is this
    request's `cu_seqlens_q` window. The order must follow `ordered_taps`: the drafter's
    `fc` learned that order, and another order feeds it permuted features with no error.
    The clone stops a view from pinning the whole packed activation.
    """
    rows = torch.cat([sink[i][:, lo:hi, :] for i in ordered_taps], dim=-1).clone()
    assert rows.shape[1] == hi - lo
    return rows


@dataclasses.dataclass
class DSparkSpec:
    """The drafter and the speculative-decoding settings that the scheduler takes.

    `confidence_threshold` truncates the proposal at the first draft token whose
    predicted survival probability is below it. 0 turns truncation off.

    `max_spec_prompt_tokens` is the longest prompt that speculates. Longer prompts
    use the plain path. The injected context holds one tap row per prompt token,
    outside the block pool, so `_preempt_on_oom` cannot recover from its OOM. A row
    costs `len(target_layer_ids) * hidden_size * dtype_bytes`, so a 1024-token prompt
    costs ~26 MB per request at Qwen3-4B shapes (5 taps, hidden 2560, bf16). After the
    first verify, the buffer holds at most `block_size + 1` rows.

    `capacity` turns on the batch-global verify-length scheduler (ADR-061). Each
    step, after admission, it cuts every proposal to the length that maximizes
    the expected tokens per second of the step, against this profiled forward
    time. None keeps every proposal at the length that the threshold gives.
    """

    drafter: Qwen3DSparkDrafter
    confidence_threshold: float = 0.0
    max_spec_prompt_tokens: int = 1024
    capacity: CapacityCurve | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got {self.confidence_threshold}"
            )
        if self.confidence_threshold > 0.0 and self.drafter.confidence_head is None:
            raise ValueError(
                "confidence_threshold > 0 requires a drafter with a confidence head; "
                "this checkpoint has enable_confidence_head=False"
            )
        if self.capacity is not None and self.drafter.confidence_head is None:
            raise ValueError(
                "the verify-length scheduler (capacity) requires a drafter with a "
                "confidence head; this checkpoint has enable_confidence_head=False"
            )
        if self.max_spec_prompt_tokens < 1:
            raise ValueError(
                f"max_spec_prompt_tokens must be positive, got {self.max_spec_prompt_tokens}"
            )

    @property
    def block_size(self) -> int:
        return int(self.drafter.cfg.block_size)

    @property
    def max_draft_tokens(self) -> int:
        return self.block_size

    @property
    def tap_layers(self) -> frozenset[int]:
        return frozenset(self.drafter.cfg.target_layer_ids)

    @property
    def requires_hidden_state_taps(self) -> bool:
        return True

    @property
    def ordered_taps(self) -> list[int]:
        return list(self.drafter.cfg.target_layer_ids)

    def new_draft_cache(self) -> DSparkDraftCache:
        return DSparkDraftCache(self.drafter.cfg.num_hidden_layers)

    def init_state(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: SamplingParams,
    ) -> DraftState | None:
        """Return `SpecDecodeState` when the request can run DSpark, else None."""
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
        if len(prompt_token_ids) > self.max_spec_prompt_tokens:
            logger.info(
                "request not speculating: prompt length %d exceeds max_spec_prompt_tokens=%d",
                len(prompt_token_ids),
                self.max_spec_prompt_tokens,
            )
            return None
        return SpecDecodeState(draft_cache=self.new_draft_cache(), stats=DSparkStats())

    def on_prefill_chunk(
        self,
        state: DraftState,
        sink: dict[int, torch.Tensor] | None,
        lo: int,
        hi: int,
    ) -> None:
        assert isinstance(state, SpecDecodeState) and sink is not None
        state.context_parts.append(context_window(sink, self.ordered_taps, lo, hi))

    def on_prefill_done(self, state: DraftState) -> None:
        assert isinstance(state, SpecDecodeState)
        assert state.context_parts, "spec request reached DECODING with no tapped context"
        state.context = (
            torch.cat(state.context_parts, dim=1)
            if len(state.context_parts) > 1
            else state.context_parts[0]
        )
        state.context_parts.clear()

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
        del prompt_token_ids, generated_ids, max_draft
        assert isinstance(state, SpecDecodeState)
        assert state.context is not None
        # The drafter RoPE uses an unsliced cos/sin table, so (INV) is a
        # precondition of drafting.
        assert start == state.draft_cache.get_seq_length() + state.context.shape[1], (
            f"(INV) target_slot_seq_len={start} != "
            f"draft_cache_len={state.draft_cache.get_seq_length()} + "
            f"context_rows={state.context.shape[1]}"
        )
        offered, confidence, draft_probs = self.propose(
            anchor=anchor,
            context=state.context,
            start=start,
            draft_cache=state.draft_cache,
            temperature=temperature,
        )
        return Proposal(
            tokens=offered,
            draft_probs=draft_probs,
            confidence=confidence,
            ran_drafter_forward=True,
        )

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
        del bonus, new_start
        assert isinstance(state, SpecDecodeState) and sink is not None
        state.context = context_window(sink, self.ordered_taps, lo, lo + accepted + 1)

    def propose(
        self,
        *,
        anchor: int,
        context: torch.Tensor,
        start: int,
        draft_cache: DSparkDraftCache,
        temperature: float,
    ) -> tuple[list[int], torch.Tensor | None, torch.Tensor]:
        """Draft one block and truncate it to the confident prefix.

        The caller must still clamp `offered` to the request's `max_tokens` room.
        """
        tokens, confidence, draft_probs = propose_block(
            self.drafter,
            anchor=anchor,
            context=context,
            start=start,
            draft_cache=draft_cache,
            temperature=temperature,
        )
        proposal_len = self.block_size
        if confidence is not None:
            proposal_len = confident_prefix_length(
                confidence, block_size=self.block_size, threshold=self.confidence_threshold
            )
        return tokens[:proposal_len], confidence, draft_probs


@dataclasses.dataclass
class SpecDecodeState(DraftState):
    """DSpark per-request speculative state extending `DraftState`.

    `start` is the target slot length at which the scheduler drafted this round.
    The drafter's RoPE uses an unsliced cos/sin table, so the scheduler asserts
    this invariant before every draft:

        target_slot_seq_len == draft_cache_len + context_rows        (INV)

    See ADR-031.
    """

    draft_cache: DSparkDraftCache = dataclasses.field(default_factory=lambda: DSparkDraftCache(0))
    context: torch.Tensor | None = None
    context_parts: list[torch.Tensor] = dataclasses.field(default_factory=list)
