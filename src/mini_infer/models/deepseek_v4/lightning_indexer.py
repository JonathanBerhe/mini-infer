"""Lightning Indexer (V4 paper §2.3.2, formulas 13-17) — top-k selector for CSA.

CSA's compressor produces one entry per `m=4` tokens, but a 1M-context
prefill still has ~250k compressed entries. Attending to all of them
defeats the cost win. The indexer scores `(query, compressed_entry)`
pairs cheaply and keeps the top-k per query.

Math (one query at token `t`, scoring against all compressed entries
`c_j` from this layer):
    q_t        = W^{IQ} · h_t                # (n_h_idx, c_idx)  per-head queries
    K^I        = LightningCompressor(h)       # (n_compressed, c_idx)  shared across heads
    score_h_j  = ReLU(q_t,h · K^I_j)          # per-head, per-(query, key) raw score
    w_t,h      = (W^W · h_t)_h                # per-head, per-token weighting scalar
    score_t,j  = sum_h(score_h_j · w_t,h)     # collapse heads
    topk(t)    = argmax_k(score_t, k=top_k)   # indices into compressed entries

The ReLU before the head-sum is the key trick: it suppresses negative
contributions so the indexer behaves as a "vote" across heads — a
compressed entry survives only if at least one head likes it. Without
ReLU, a strongly-negative score on one head could cancel a positive on
another.

The reference (`Indexer` in `model.py`) rotates Q and the compressed
keys with a Hadamard transform and round-trips both through FP4, the
precision the model was trained with. By default we skip both and keep
the scores at full precision: the rotation alone cancels in `q · k^T`
because Hadamard is orthogonal. Passing `act_quant` turns the rotation
and the FP4 round trip back on for Q and the keys (see `act_quant.py`).

Compressor for the indexer is its OWN module (separate weights), uses
`overlap_mode=True` because CSA's compression ratio is `m=4`. Its
output dim `c_idx` is independent of and typically smaller than the
main attention's `c` (paper: 128 vs 512).

Tensor parallelism
------------------
Per-head matrices are column-parallel along the head axis (`wq_b` and
`weights_proj` — the latter is `hidden -> num_heads`, sharded along
output). The indexer's compressor is replicated (single shared head,
small). The head-summed `index_score` is computed locally on each
rank's heads, then all-reduced before top-k so every rank picks the
same indices. At `world_size=1` everything reduces to the un-sharded
form bit-identically.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mini_infer.distributed.comm import all_reduce_sum
from mini_infer.distributed.linear import ColumnParallelLinear
from mini_infer.models.blocks.rope import apply_partial_rope_last_n_dims
from mini_infer.models.deepseek_v4.act_quant import SimulatedActQuant
from mini_infer.models.deepseek_v4.compressor import TokenLevelCompressor, write_flushed_blocks

if TYPE_CHECKING:
    from mini_infer.cache.state_cache import _IndexerState


# Max elements in one `(B, T_c, n_h, n_k)` indexer score tile (~64 MB in fp32).
_INDEXER_SCORE_ELEM_LIMIT = 16 * 1024 * 1024
_INDEXER_Q_CHUNK = 128


def _score_indexer_queries(
    q: torch.Tensor,
    compressed_k: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute head-weighted ReLU dot scores `(B, T, n_k)`, chunking long prefills."""
    bsz, seqlen, n_h, head_dim = q.shape
    n_k = compressed_k.shape[1]
    if n_k == 0:
        return torch.empty((bsz, seqlen, 0), dtype=torch.float32, device=q.device)
    use_half = (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and compressed_k.dtype == q.dtype
    )
    k_t = (
        compressed_k.transpose(-1, -2)
        if use_half
        else compressed_k.float().transpose(-1, -2)
    )
    weights_f32 = weights.float()

    def _chunk(q_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        t_c = q_c.shape[1]
        q_2d = (q_c if use_half else q_c.float()).reshape(bsz, t_c * n_h, head_dim)
        per_head = torch.bmm(q_2d, k_t).view(bsz, t_c, n_h, n_k).float()
        per_head.relu_()
        return (per_head * w_c.unsqueeze(-1)).sum(dim=2)

    if seqlen <= _INDEXER_Q_CHUNK or bsz * seqlen * n_h * n_k <= _INDEXER_SCORE_ELEM_LIMIT:
        local_score = _chunk(q, weights_f32)
    else:
        local_score = torch.empty((bsz, seqlen, n_k), dtype=torch.float32, device=q.device)
        for start in range(0, seqlen, _INDEXER_Q_CHUNK):
            end = min(start + _INDEXER_Q_CHUNK, seqlen)
            local_score[:, start:end] = _chunk(q[:, start:end], weights_f32[:, start:end])
    return all_reduce_sum(local_score)


def _topk_lower_index_on_ties(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`scores.topk(k)` along the last dim, where equal scores go to the lower index.

    Packs each fp32 score into an order-preserving signed int32 in the high
    32 bits and `width - 1 - index` in the low 32 bits of an int64 key. One
    `torch.topk` over the packed keys breaks ties deterministically in favor of
    the lower index with zero host syncs, so it stays CUDA-graph-safe and avoids
    sorting the full buffer.
    """
    width = scores.shape[-1]
    if k == 0 or width == 0:
        empty_v = scores[..., :0]
        empty_i = torch.empty((*scores.shape[:-1], 0), dtype=torch.int64, device=scores.device)
        return empty_v, empty_i
    # Normalize -0.0 to +0.0 before bit reinterpretation so both share one key.
    bits = (scores.float() + 0.0).contiguous().view(torch.int32)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    tie_break = (width - 1 - torch.arange(width, device=scores.device, dtype=torch.int64)).view(
        *([1] * (scores.ndim - 1)), width
    )
    keys = (ordered.to(torch.int64) << 32) | tie_break
    _, indices = torch.topk(keys, k, dim=-1, largest=True, sorted=True)
    values = scores.gather(-1, indices)
    return values, indices


class LightningIndexer(nn.Module):
    """Top-k compressed-entry selector for CSA.

    Args:
        hidden_size: Input feature dim of the hidden states.
        q_lora_rank: Rank of the shared low-rank Q latent (the indexer's `wq_b`
            up-projects from this latent, not from raw `hidden_states`).
        num_heads: Number of indexer heads. Independent of the main attention's
            head count; paper uses `n_h_idx = 64` regardless of `n_h`.
        head_dim: Per-head feature dim for the indexer Q and its compressed K.
            Independent of the main attention's `kv_head_dim`.
        rope_head_dim: Trailing dims of `head_dim` to rotate via partial RoPE.
        compression_ratio: Indexer's compression ratio (`m=4` in V4).
        top_k: How many compressed entries to keep per query.
        rms_norm_eps: Forwarded to the indexer's compressor norm.
        act_quant: When set, Q (after RoPE) and the compressed keys get the
            reference's Hadamard + FP4 round trip. `None` (default) skips it.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        q_lora_rank: int,
        num_heads: int,
        head_dim: int,
        rope_head_dim: int,
        compression_ratio: int,
        top_k: int,
        rms_norm_eps: float = 1e-6,
        act_quant: SimulatedActQuant | None = None,
    ) -> None:
        super().__init__()
        from mini_infer.distributed.group import get_world_size

        world_size = get_world_size()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if num_heads % world_size != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by world_size={world_size}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if rope_head_dim < 0 or rope_head_dim > head_dim:
            raise ValueError(f"rope_head_dim={rope_head_dim} must be in [0, head_dim={head_dim}]")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_heads_local = num_heads // world_size
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.compression_ratio = compression_ratio
        self.top_k = top_k
        if act_quant is not None:
            act_quant.check_indexer_dim(head_dim)
        self.act_quant = act_quant

        # Q up-projection from the SHARED q_lora latent (the main attention's
        # `q_a_layernorm` output). Column-parallel by head: each rank emits
        # its own slice of `num_heads_local` per-head Q vectors.
        self.wq_b = ColumnParallelLinear(q_lora_rank, num_heads * head_dim, bias=False)
        # Per-token, per-head weighting scalar: `(B, T, hidden_size) -> (B, T, n_h_idx)`.
        # Column-parallel by head (output is per-head): same head sharding as `wq_b`.
        self.weights_proj = ColumnParallelLinear(hidden_size, num_heads, bias=False)
        # Indexer's own compressor — separate weights from the main attention's compressor.
        # Always overlap-mode (m=4 in V4). Uses `head_dim` as the compressed-entry width.
        # Single-head and replicated under TP.
        self.compressor = TokenLevelCompressor(
            hidden_size=hidden_size,
            kv_head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            compression_ratio=compression_ratio,
            rms_norm_eps=rms_norm_eps,
            overlap_mode=True,
            act_quant=act_quant,
            indexer_keys=True,
        )
        # `wq_b` is an FP8-weight linear in the reference (`weights_proj` is BF16
        # there): its input gets the FP8 GEMM-input round trip when enabled.
        if act_quant is not None:
            act_quant.quantize_gemm_inputs(self.wq_b)
        # Score scaling: 1/sqrt(d) AND a 1/sqrt(n_h_idx) factor pre-applied to the weights.
        # Reference: `weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)`.
        self._weight_scale = (head_dim**-0.5) * (num_heads**-0.5)

    def _project_query(
        self,
        q_lora_latent: torch.Tensor,
        token_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """`(B, T, q_lora_rank)` -> per-head Q `(B, T, n_h_local, head_dim)`.

        Column-parallel `wq_b` (this rank's head slice), partial RoPE on the
        last `rope_head_dim` dims, then the optional Hadamard + FP4 round trip.
        """
        bsz, seqlen, _ = q_lora_latent.shape
        q: torch.Tensor = self.wq_b(q_lora_latent).view(
            bsz, seqlen, self.num_heads_local, self.head_dim
        )
        cos_t, sin_t = token_position_embeddings
        if self.rope_head_dim > 0:
            q = apply_partial_rope_last_n_dims(q, cos_t, sin_t, self.rope_head_dim)
        if self.act_quant is not None:
            q = self.act_quant.indexer(q)
        return q

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora_latent: torch.Tensor,
        token_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compressed_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compressed_offset: int,
    ) -> torch.Tensor:
        """Pick top-k compressed indices per query.

        Args:
            hidden_states: `(B, T, hidden_size)`.
            q_lora_latent: `(B, T, q_lora_rank)`. The output of the main
                attention's `q_a_layernorm(q_a_proj(hidden_states))` — passed
                in by the parent block to avoid recomputing the latent.
            token_position_embeddings: `(cos, sin)` for raw token positions
                `[0, T)`; each `(B, T, rope_head_dim)`. Used to rotate Q.
            compressed_position_embeddings: `(cos, sin)` for compressed
                positions `[0, m, 2m, ...]`; each `(B, T // m, rope_head_dim)`.
                Forwarded to the indexer's compressor.
            compressed_offset: Offset into the parent attention's concatenated
                KV tensor where its compressed branch begins. Returned indices
                are absolute (`local_idx + offset`) so the parent can pass
                them straight into `hca_mqa_with_sink`.

        Returns:
            `(B, T, top_k)` int64 indices. Entries that map to a causally
            invalid compressed block are returned as `-1` (the dispatcher
            masks them to `-inf` in the softmax).
        """
        seqlen = hidden_states.shape[1]
        m = self.compression_ratio

        # ---- Q: shared latent -> per-head (this rank's slice) + partial RoPE ----
        q = self._project_query(q_lora_latent, token_position_embeddings)

        # ---- K: indexer's own compressed KV (shared across heads, replicated) ----
        compressed_k = self.compressor(hidden_states, compressed_position_embeddings)
        # compressed_k: (B, n_compressed, head_dim)
        n_compressed = compressed_k.shape[1]

        # ---- Per-head per-token weighting scalars (per-rank slice of heads) ----
        weights = self.weights_proj(hidden_states) * self._weight_scale  # (B, T, n_h_local)

        # ---- Score: per-head dot-product, ReLU'd, weighted-summed across heads ----
        index_score = _score_indexer_queries(q, compressed_k, weights)
        # index_score: (B, T, n_compressed) — replicated after the reduce.

        # ---- Causal mask: query at position t can only see compressed blocks j < (t+1)/m ----
        cutoff = (torch.arange(1, seqlen + 1, device=hidden_states.device) // m).unsqueeze(
            1
        )  # (T, 1)
        block_idxs = torch.arange(n_compressed, device=hidden_states.device).unsqueeze(
            0
        )  # (1, n_compressed)
        invalid_block = block_idxs >= cutoff  # (T, n_compressed) — True for future blocks
        index_score = index_score.masked_fill(invalid_block.unsqueeze(0), float("-inf"))

        # ---- Top-k selection ----
        actual_k = min(self.top_k, n_compressed)
        topk_idxs = index_score.topk(actual_k, dim=-1)[1]  # (B, T, actual_k)

        # ---- Re-mask: when fewer than `actual_k` valid compressed entries exist
        # for a given query, top-k still returns indices into the masked region.
        # Replace those with -1 (the dispatcher reads -1 as padding).
        topk_invalid = topk_idxs >= cutoff  # (B, T, actual_k) via broadcasting
        topk_idxs = torch.where(topk_invalid, -1, topk_idxs + compressed_offset)
        return topk_idxs.to(torch.int64)

    def forward_prefill_with_cache(
        self,
        hidden_states: torch.Tensor,
        q_lora_latent: torch.Tensor,
        *,
        token_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compressed_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        indexer_state: _IndexerState,
        compressed_offset: int,
    ) -> torch.Tensor:
        """Cache-aware prefill: same top-k output as `forward`, plus state writes.

        Drives the indexer's own compressor with `forward_prefill_with_cache`
        (so its in-flight accumulator picks up the trailing remainder + the
        last aligned block's overlap data), then appends the emitted entries
        into `indexer_state.compressed_kv`.

        Args:
            hidden_states: `(B, T, hidden_size)`.
            q_lora_latent: `(B, T, q_lora_rank)` from the parent's
                `q_a_layernorm(q_a_proj(...))`.
            token_position_embeddings: `(cos, sin)` for raw token positions
                `[0, T)`; each `(B, T, rope_head_dim)`.
            compressed_position_embeddings: `(cos, sin)` for compressed
                positions; each `(B, T // compression_ratio, rope_head_dim)`.
            indexer_state: per-layer indexer sub-cache (mutated in place).
            compressed_offset: parent attention's offset in the concatenated
                full KV layout (typically `T` for prefill, where SWA occupies
                slots `[0, T)` and the indexer's history maps to slots
                `[T, T + n_emitted)`).

        Returns:
            `(B, T, top_k)` int64 indices — same shape contract as `forward`.

        Side effects on `indexer_state`:
            - `compressed_kv[:, :n_emitted]` populated.
            - `n_compressed_blocks` advanced to `n_emitted`.
            - `cmp_kv_state` / `cmp_score_state` populated with the trailing
              remainder + previous-overlap (always overlap mode).
        """
        batch_size, seqlen, _ = hidden_states.shape
        compression_ratio = self.compression_ratio

        # ---- Q: shared latent -> per-head + partial RoPE (per-rank head slice) ----
        q = self._project_query(q_lora_latent, token_position_embeddings)

        # ---- K: indexer's own cache-aware compressor ----
        compressed_keys = self.compressor.forward_prefill_with_cache(
            hidden_states,
            compressed_position_embeddings=compressed_position_embeddings,
            cmp_kv_state=indexer_state.cmp_kv_state,
            cmp_score_state=indexer_state.cmp_score_state,
        )
        n_emitted = compressed_keys.shape[1]
        if n_emitted > indexer_state.compressed_kv.shape[1]:
            raise RuntimeError(
                f"indexer compressed history capacity ({indexer_state.compressed_kv.shape[1]}) "
                f"is too small for {n_emitted} entries; raise max_n_compressed"
            )
        indexer_state.compressed_kv[:, :n_emitted] = compressed_keys.to(
            indexer_state.compressed_kv.dtype
        )
        indexer_state.n_compressed_blocks = n_emitted

        # ---- Per-token per-head weighting + score + causal-masked top-k ----
        per_token_head_weights = self.weights_proj(hidden_states) * self._weight_scale
        index_score = _score_indexer_queries(q, compressed_keys, per_token_head_weights)

        cutoff_per_query = (
            torch.arange(1, seqlen + 1, device=hidden_states.device) // compression_ratio
        ).unsqueeze(1)
        block_indices = torch.arange(n_emitted, device=hidden_states.device).unsqueeze(0)
        invalid_block = block_indices >= cutoff_per_query
        index_score = index_score.masked_fill(invalid_block.unsqueeze(0), float("-inf"))

        actual_top_k = min(self.top_k, n_emitted)
        if actual_top_k == 0:
            # Whole prefill is shorter than one compressed block — return empty top-k slot.
            return torch.empty(
                (batch_size, seqlen, 0), dtype=torch.int64, device=hidden_states.device
            )
        topk_local_indices = index_score.topk(actual_top_k, dim=-1)[1]
        topk_invalid = topk_local_indices >= cutoff_per_query
        topk_absolute: torch.Tensor = torch.where(
            topk_invalid, -1, topk_local_indices + compressed_offset
        ).to(torch.int64)
        return topk_absolute

    def forward_decode_step(
        self,
        hidden_state: torch.Tensor,
        q_lora_latent: torch.Tensor,
        *,
        start_pos: int,
        indexer_state: _IndexerState,
        token_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        block_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        compressed_offset: int,
    ) -> torch.Tensor:
        """One decode step: pick top-k indices into the parent attention's KV.

        Drives the indexer's own compressor (separate weights from the
        main attention's compressor) for one step, possibly appending a
        new compressed entry to the indexer history. Then scores the
        per-head Q against the indexer's compressed history and returns
        the top-k absolute indices into the parent attention's
        concatenated `[swa ; main_compressed_history]` tensor.

        Args:
            hidden_state: `(B, 1, hidden_size)`.
            q_lora_latent: `(B, 1, q_lora_rank)` — the parent attention's
                `q_a_layernorm(q_a_proj(x))` for this token. Reused so we
                don't repeat the down-projection.
            start_pos: Global token position.
            indexer_state: Per-layer indexer state to read/mutate.
            token_position_embeddings: `(cos, sin)` for the new token's
                position; each `(B, 1, rope_head_dim)`. Used to rotate Q.
            block_position_embeddings: `(cos, sin)` for the just-flushed
                indexer block (position `(start_pos // compression_ratio)
                * compression_ratio`); each `(B, 1, rope_head_dim)`.
                Required iff `rope_head_dim > 0` AND this step closes a block.
            compressed_offset: Offset into the parent's full KV layout
                where the indexer's history would line up. The parent
                concatenates `[swa ; main_compressed]`, so this is
                typically `n_win` (selected indices live among the
                main-compressed slots).

        Returns:
            `(B, 1, actual_top_k)` int64 indices, where
            `actual_top_k = min(self.top_k, indexer_state.n_compressed_blocks)`.
            Returns shape `(B, 1, 0)` when no compressed entries exist yet
            (early decode steps before the first block flushes).
        """
        batch_size, seqlen, _ = hidden_state.shape
        if seqlen != 1:
            raise ValueError(f"forward_decode_step expects seqlen=1, got {seqlen}")

        # ---- Q: shared latent -> per-head + partial RoPE (per-rank head slice) ----
        q = self._project_query(q_lora_latent, token_position_embeddings)

        # ---- Indexer's own compressor decode step ----
        flushed_compressed = self.compressor.forward_decode_step(
            hidden_state,
            start_pos=start_pos,
            cmp_kv_state=indexer_state.cmp_kv_state,
            cmp_score_state=indexer_state.cmp_score_state,
            block_position_embeddings=block_position_embeddings,
        )
        if flushed_compressed is not None:
            n_completed = indexer_state.n_compressed_blocks
            if n_completed >= indexer_state.compressed_kv.shape[1]:
                raise RuntimeError(
                    f"indexer compressed history is full ({n_completed} entries); "
                    "raise max_n_compressed"
                )
            indexer_state.compressed_kv[:, n_completed] = flushed_compressed.squeeze(1).to(
                indexer_state.compressed_kv.dtype
            )
            indexer_state.n_compressed_blocks += 1

        # ---- Score: per-head dot product, ReLU, weighted sum, top-k ----
        n_valid_compressed = indexer_state.n_compressed_blocks
        if n_valid_compressed == 0:
            # No compressed entries yet — caller cats this with the window section
            # and a zero-width compressed section is fine.
            return torch.empty((batch_size, 1, 0), dtype=torch.int64, device=hidden_state.device)

        compressed_keys = indexer_state.compressed_kv[:, :n_valid_compressed]
        per_token_head_weights = (
            self.weights_proj(hidden_state) * self._weight_scale
        )  # (B, 1, n_h_local)
        index_score = _score_indexer_queries(q, compressed_keys, per_token_head_weights)

        actual_top_k = min(self.top_k, n_valid_compressed)
        # (B, 1, actual_top_k); the lower block wins a tie, as in the ragged step.
        topk_local_idxs = _topk_lower_index_on_ties(index_score, actual_top_k)[1]
        topk_absolute: torch.Tensor = (topk_local_idxs + compressed_offset).to(torch.int64)
        return topk_absolute

    def forward_decode_step_ragged(
        self,
        hidden_state: torch.Tensor,
        q_lora_latent: torch.Tensor,
        *,
        positions: torch.Tensor,
        indexer_state: _IndexerState,
        token_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        block_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        compressed_offset: int,
    ) -> torch.Tensor:
        """Ragged top-k pick: `(B, 1, actual_top_k)`, each row at its own position.

        Per-request counterpart of `forward_decode_step`. Drives the indexer's
        own compressor per row (flushing only the rows that close a block),
        scores every row's Q against the whole compressed history buffer, masks
        each row's not-yet-valid blocks to `-inf`, and takes
        `min(top_k, max_n_compressed)` per row. A selected slot whose score is
        `-inf` (a row with fewer valid blocks than that width) is mapped to
        `-1` so the attention kernel ignores it.

        `actual_top_k` is uniform across rows and fixed by the buffer size; a
        row with fewer real blocks simply gets `-1` padding in its tail, which is
        equivalent (for the downstream softmax) to the scalar path's narrower
        per-request width. The step has no host sync and no data-dependent
        shape, so a CUDA graph can capture it.
        """
        seqlen = hidden_state.shape[1]
        if seqlen != 1:
            raise ValueError(f"forward_decode_step_ragged expects seqlen=1, got {seqlen}")
        compression_ratio = self.compressor.compression_ratio
        device = hidden_state.device

        q = self._project_query(q_lora_latent, token_position_embeddings)

        compressed, flush_mask = self.compressor.forward_decode_step_ragged(
            hidden_state,
            positions=positions,
            cmp_kv_state=indexer_state.cmp_kv_state,
            cmp_score_state=indexer_state.cmp_score_state,
            block_position_embeddings=block_position_embeddings,
        )
        write_flushed_blocks(
            indexer_state.compressed_kv, compressed, flush_mask, positions, compression_ratio
        )

        compressed_keys = indexer_state.compressed_kv
        n_compressed_max = compressed_keys.shape[1]
        per_token_head_weights = self.weights_proj(hidden_state) * self._weight_scale
        index_score = _score_indexer_queries(q, compressed_keys, per_token_head_weights)

        # Mask each row's not-yet-valid blocks: block k is valid iff k < (pos+1)//m.
        n_valid = (positions.to(torch.int64) + 1) // compression_ratio  # (B,)
        block_k = torch.arange(n_compressed_max, device=device).unsqueeze(
            0
        )  # (1, n_compressed_max)
        valid = block_k < n_valid.unsqueeze(1)  # (B, n_compressed_max)
        index_score = index_score.masked_fill(~valid.unsqueeze(1), float("-inf"))

        actual_top_k = min(self.top_k, n_compressed_max)
        topk_values, topk_local_idxs = _topk_lower_index_on_ties(index_score, actual_top_k)
        topk_absolute = (topk_local_idxs + compressed_offset).to(torch.int64)
        # A selected slot with -inf score is padding (row had fewer valid blocks).
        return torch.where(torch.isneginf(topk_values), -1, topk_absolute)
