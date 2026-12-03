"""CUDA-graph replay for the DSpark drafter proposal round.

After the prompt round injects the initial context, every speculative round
feeds `ctx_len` rows of target hidden states (`1 <= ctx_len <= block_size + 1`)
plus `block_size` draft tokens (`[anchor, mask, ..., mask]`). Capturing the
entire drafter forward (backbone, `lm_head`, Markov head, and confidence head)
per `ctx_len` bucket turns ~350 small host kernel launches per round into one
CUDA graph replay.

The graphs share one CUDA graph memory pool and one pre-allocated
`DSparkDraftCache`. When a round exceeds the pre-allocated capacity or injects
more than `block_size + 1` rows (the initial prompt round), the caller runs
eager `propose_block`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from mini_infer.device import is_cuda_device
from mini_infer.engine.dspark.draft_cache import DSparkDraftCache
from mini_infer.engine.dspark.drafter import Qwen3DSparkDrafter
from mini_infer.engine.dspark.sampling import logits_to_probs

_WARMUP_STEPS = 2


@dataclass
class _DrafterBucket:
    ctx_len: int
    context_buf: torch.Tensor
    scalars_dev: torch.Tensor  # [anchor, cache_len, total_len]
    scalars_host: torch.Tensor  # pinned host twin
    base_pos: torch.Tensor  # kept alive for CUDA graph replay
    mask_tail: torch.Tensor  # kept alive for CUDA graph replay
    sampled_out: torch.Tensor
    confidence_out: torch.Tensor | None
    draft_probs_out: torch.Tensor
    graph: Any
    copy_done: Any = None


class DSparkDrafterGraph:
    """Lazily captured CUDA graphs for `Qwen3DSparkDrafter` proposal rounds."""

    def __init__(
        self,
        drafter: Qwen3DSparkDrafter,
        draft_cache: DSparkDraftCache,
        device: torch.device | str,
        *,
        dtype: torch.dtype,
        capacity: int,
        temperature: float = 0.0,
    ) -> None:
        if not is_cuda_device(device):
            raise ValueError("DSparkDrafterGraph needs a CUDA device")
        self._drafter = drafter
        self._cache = draft_cache
        self._device = torch.device(device)
        self._dtype = dtype
        self._capacity = capacity
        self._temperature = temperature
        self._greedy = temperature < 1e-5
        self._block_size = drafter.cfg.block_size
        self._context_width = len(drafter.cfg.target_layer_ids) * drafter.cfg.hidden_size
        self._mask_token_id = drafter.cfg.mask_token_id
        self._cap_arange = torch.arange(capacity, dtype=torch.long, device=self._device).view(
            1, 1, 1, capacity
        )
        self._buckets: dict[int, _DrafterBucket] = {}
        self._memory_pool: Any = None
        draft_cache.preallocate(
            capacity=capacity,
            num_kv_heads=drafter.cfg.num_key_value_heads,
            head_dim=drafter.cfg.head_dim,
            dtype=dtype,
            device=self._device,
        )
        # Pre-capture all possible post-verify ctx_len buckets (1..block_size+1)
        # while the cache is empty so no live prefix is ever touched during capture.
        for ctx_len in range(1, self._block_size + 2):
            self._capture(ctx_len)
        draft_cache.truncate_to(0)

    @property
    def capacity(self) -> int:
        return self._capacity

    def can_replay(self, ctx_len: int, start: int) -> bool:
        """Return True when this round fits a captured drafter bucket."""
        return (
            1 <= ctx_len <= self._block_size + 1
            and start + self._block_size <= self._capacity
            and self._cache.capacity == self._capacity
        )

    def _run_graph_body(
        self,
        ctx_len: int,
        context_buf: torch.Tensor,
        scalars_dev: torch.Tensor,
        base_pos: torch.Tensor,
        mask_tail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        anchor_t = scalars_dev[0:1].view(1, 1)
        cache_len_t = scalars_dev[1]
        total_len_t = scalars_dev[2]

        draft_input_ids = (
            torch.cat([anchor_t, mask_tail], dim=1) if self._block_size > 1 else anchor_t
        )
        pos_1d = base_pos + cache_len_t
        position_ids = pos_1d.unsqueeze(0)
        attn_mask = self._cap_arange < total_len_t

        self._cache.begin_static_step(pos_1d, attn_mask)
        try:
            block_hidden = self._drafter.forward_backbone(
                noise_embedding=self._drafter.embed_tokens(draft_input_ids),
                target_hidden_states=context_buf,
                position_ids=position_ids,
                past_key_values=self._cache,
            )
        finally:
            self._cache.end_static_step(0)

        hidden = block_hidden[:, : self._block_size, :]
        base_logits = self._drafter.compute_logits(hidden)
        sampled, corrected_logits = self._drafter.sample_draft_tokens(
            base_logits,
            first_prev_token_ids=draft_input_ids[:, 0],
            temperature=self._temperature,
            need_logits=not self._greedy,
        )
        draft_probs = (
            torch.empty((1, 0, 0), dtype=torch.float32, device=self._device)
            if self._greedy
            else logits_to_probs(corrected_logits, self._temperature)
        )
        confidence = self._drafter.predict_confidence_step(
            hidden,
            prev_token_ids=torch.cat([draft_input_ids[:, :1], sampled[:, :-1]], dim=1),
        )
        return sampled, confidence, draft_probs

    def _capture(self, ctx_len: int) -> _DrafterBucket:
        context_buf = torch.zeros(
            (1, ctx_len, self._context_width), dtype=self._dtype, device=self._device
        )
        scalars_dev = torch.tensor(
            [0, 0, ctx_len + self._block_size], dtype=torch.long, device=self._device
        )
        scalars_host = torch.zeros(3, dtype=torch.long, pin_memory=True)
        base_pos = torch.arange(ctx_len + self._block_size, dtype=torch.long, device=self._device)
        mask_tail = torch.full(
            (1, max(self._block_size - 1, 0)),
            self._mask_token_id,
            dtype=torch.long,
            device=self._device,
        )

        # Save existing cache logical length and restore after warmup/capture.
        saved_len = self._cache.get_seq_length()
        # Write at the tail of the buffer so any live prefix slots stay intact.
        safe_offset = max(0, self._capacity - (ctx_len + self._block_size))
        scalars_dev[1] = safe_offset
        scalars_dev[2] = self._capacity

        main_stream = torch.cuda.current_stream(self._device)
        side_stream = torch.cuda.Stream(device=self._device)  # type: ignore[no-untyped-call]
        side_stream.wait_stream(main_stream)
        with torch.inference_mode(), torch.cuda.stream(side_stream):
            for _ in range(_WARMUP_STEPS):
                self._run_graph_body(ctx_len, context_buf, scalars_dev, base_pos, mask_tail)
        main_stream.wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._memory_pool):
            sampled_out, conf_out, probs_out = self._run_graph_body(
                ctx_len, context_buf, scalars_dev, base_pos, mask_tail
            )
        if self._memory_pool is None:
            self._memory_pool = graph.pool()

        self._cache.end_static_step(saved_len)
        bucket = _DrafterBucket(
            ctx_len=ctx_len,
            context_buf=context_buf,
            scalars_dev=scalars_dev,
            scalars_host=scalars_host,
            base_pos=base_pos,
            mask_tail=mask_tail,
            sampled_out=sampled_out,
            confidence_out=conf_out,
            draft_probs_out=probs_out,
            graph=graph,
        )
        self._buckets[ctx_len] = bucket
        return bucket

    def replay(
        self,
        *,
        anchor: int,
        context: torch.Tensor,
        start: int,
    ) -> tuple[list[int], torch.Tensor | None, torch.Tensor]:
        """Run one captured drafter round and leave `draft_cache` at length `start`."""
        ctx_len = int(context.shape[1])
        cache_len = self._cache.get_seq_length()
        bucket = self._buckets.get(ctx_len)
        if bucket is None:
            bucket = self._capture(ctx_len)
        if bucket.copy_done is not None:
            bucket.copy_done.synchronize()
        bucket.scalars_host[0] = anchor
        bucket.scalars_host[1] = cache_len
        bucket.scalars_host[2] = start + self._block_size
        bucket.scalars_dev.copy_(bucket.scalars_host, non_blocking=True)
        bucket.context_buf.copy_(context)
        event = torch.cuda.Event()  # type: ignore[no-untyped-call]
        event.record()
        bucket.copy_done = event

        with torch.inference_mode():
            bucket.graph.replay()
        # Drop the block's own K/V positions, keeping the injected context up to `start`.
        self._cache.end_static_step(start)
        tokens = bucket.sampled_out[0].tolist()
        confidence = bucket.confidence_out.clone() if bucket.confidence_out is not None else None
        draft_probs = bucket.draft_probs_out if self._greedy else bucket.draft_probs_out.clone()
        return tokens, confidence, draft_probs
