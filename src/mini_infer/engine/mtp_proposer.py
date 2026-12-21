"""Native Multi-Token Prediction (MTP) speculative proposer.

Models such as DeepSeek-V3/V4, Qwen3.5, and GLM-4.5 ship lightweight MTP heads
that take the target model's last hidden state plus the latest committed token
embedding and predict future tokens sequentially. `MtpProposer` wraps any
`MtpHead` and implements `DraftProposer` so it plugs directly into
`ContinuousScheduler` with greedy or lossless rejection sampling.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional

from mini_infer.engine.proposer import DraftState, DraftStats, Proposal
from mini_infer.engine.sampler import SamplingParams

logger = logging.getLogger(__name__)


class MtpHead(Protocol):
    """Single-step Multi-Token Prediction head interface."""

    def step(self, hidden: Tensor, token_id: int, *, step_idx: int) -> tuple[Tensor, Tensor]:
        """Predict the next hidden state and vocab logits from `(hidden, token_id)`.

        `hidden` has shape `(1, hidden_size)`. Returns `(next_hidden, logits)`
        with shapes `(1, hidden_size)` and `(1, vocab_size)`.
        """
        ...


class _SimpleRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class LinearMtpHead(nn.Module):
    """DeepSeek-style MTP head: RMSNorm(embed) + RMSNorm(hidden) -> eh_proj -> lm_head.

    Shares the target model's `embed_tokens` and `lm_head` modules so no extra
    embedding or vocabulary projection memory is allocated.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.enorm = _SimpleRMSNorm(hidden_size, eps=rms_norm_eps)
        self.hnorm = _SimpleRMSNorm(hidden_size, eps=rms_norm_eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.out_norm = _SimpleRMSNorm(hidden_size, eps=rms_norm_eps)

    def step(self, hidden: Tensor, token_id: int, *, step_idx: int) -> tuple[Tensor, Tensor]:
        del step_idx
        tok = torch.tensor([token_id], dtype=torch.long, device=hidden.device)
        emb: Tensor = self.embed_tokens(tok)
        if emb.dim() == 3:
            emb = emb.squeeze(0)
        fused = torch.cat([self.enorm(emb), self.hnorm(hidden)], dim=-1)
        next_hidden: Tensor = self.eh_proj(fused)
        logits: Tensor = self.lm_head(self.out_norm(next_hidden))
        if logits.dim() == 3:
            logits = logits.squeeze(0)
        return next_hidden, logits


@dataclasses.dataclass
class MtpDraftState(DraftState):
    """Per-request MTP state storing the latest tapped target hidden row."""

    last_hidden: Tensor | None = None


class MtpProposer:
    """Draft speculative tokens sequentially using a native `MtpHead`."""

    def __init__(
        self,
        head: MtpHead,
        *,
        tap_layer: int,
        num_speculative_tokens: int = 3,
    ) -> None:
        if num_speculative_tokens < 1:
            raise ValueError(f"num_speculative_tokens must be >= 1, got {num_speculative_tokens}")
        if tap_layer < 0:
            raise ValueError(f"tap_layer must be >= 0, got {tap_layer}")
        self._head = head
        self._tap_layer = tap_layer
        self._num_speculative_tokens = num_speculative_tokens

    @property
    def max_draft_tokens(self) -> int:
        return self._num_speculative_tokens

    @property
    def tap_layers(self) -> frozenset[int]:
        return frozenset({self._tap_layer})

    @property
    def requires_hidden_state_taps(self) -> bool:
        return True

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
                "request not speculating with MTP: top_k=%d top_p=%.3f logits_processors=%d "
                "need the plain sampling path",
                sampling_params.top_k,
                sampling_params.top_p,
                len(sampling_params.logits_processors),
            )
            return None
        return MtpDraftState(stats=DraftStats())

    def on_prefill_chunk(
        self,
        state: DraftState,
        sink: dict[int, Tensor] | None,
        lo: int,
        hi: int,
    ) -> None:
        del lo
        assert isinstance(state, MtpDraftState) and sink is not None
        tapped = sink[self._tap_layer]
        # Keep the last row of the chunk; once prefill finishes this holds the
        # final prompt token's hidden state.
        state.last_hidden = tapped[0, hi - 1 : hi, :].detach().clone()

    def on_prefill_done(self, state: DraftState) -> None:
        assert isinstance(state, MtpDraftState)
        assert state.last_hidden is not None, "MTP request reached DECODING with no hidden state"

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
        del prompt_token_ids, generated_ids, start
        assert isinstance(state, MtpDraftState)
        assert state.last_hidden is not None
        steps = min(self._num_speculative_tokens, max_draft)
        if steps <= 0:
            return Proposal(tokens=[], draft_probs=None, ran_drafter_forward=False)

        hidden = state.last_hidden
        cur_tok = anchor
        drafted: list[int] = []
        prob_rows: list[Tensor] = []

        with torch.inference_mode():
            for step_idx in range(steps):
                hidden, logits = self._head.step(hidden, cur_tok, step_idx=step_idx)
                if temperature < 1e-5:
                    cur_tok = int(logits[0].argmax(dim=-1).item())
                else:
                    probs = functional.softmax(logits[0].float() / temperature, dim=-1)
                    cur_tok = int(torch.multinomial(probs, num_samples=1).item())
                    prob_rows.append(probs)
                drafted.append(cur_tok)

        draft_probs = torch.stack(prob_rows, dim=0).unsqueeze(0) if prob_rows else None
        return Proposal(tokens=drafted, draft_probs=draft_probs, ran_drafter_forward=True)

    def on_verify(
        self,
        state: DraftState,
        *,
        accepted: int,
        bonus: int,
        new_start: int,
        sink: dict[int, Tensor] | None,
        lo: int,
    ) -> None:
        del bonus, new_start
        assert isinstance(state, MtpDraftState) and sink is not None
        tapped = sink[self._tap_layer]
        # Row `lo + accepted` produced the bonus token and serves as the next
        # round's conditioning hidden state alongside `anchor = bonus`.
        idx = lo + accepted
        state.last_hidden = tapped[0, idx : idx + 1, :].detach().clone()
