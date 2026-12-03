"""Multi-head Latent Attention (MLA) — DeepSeek-V2 / V3, Kimi-K2.

The defining trick of MLA: cache TWO compressed streams per layer instead
of per-head K and V tensors. Standard MHA stores
`(num_heads, head_dim) * 2` per token; MLA stores
`(1, kv_lora_rank=512) + (1, qk_rope_head_dim=64)` per token —
**~7x smaller cache** at DeepSeek-V2-Lite scale, way more at V3 / Kimi-K2.

What we cache:
  - `kv_latent` — `kv_a_proj_with_mqa`'s `kv_lora_rank` slice (un-normed).
    Decompressed on read via `kv_a_layernorm + kv_b_proj` to recover
    per-head K (no positional) and per-head V.
  - `k_rope` — `kv_a_proj_with_mqa`'s `qk_rope_head_dim` slice with RoPE
    pre-applied. Broadcast to all heads on read and concatenated with
    the decompressed K.

Asymmetric head dims:
  - Q / K head_dim = `qk_nope_head_dim + qk_rope_head_dim` (=192 V2-Lite)
  - V head_dim     = `v_head_dim` (=128 V2-Lite)
This rules out flash-attn 2 / FlashInfer prefill, which both assume
symmetric Q/K/V head_dim. We dispatch through
`mla_packed_attention_forward` (PyTorch SDPA reference); per the Gemma 4
lesson, models force the `"torch"` attention backend via
`required_attention_backend()`.

Forward shape walk (single-token, batch=1):
  hidden_states (1, 1, H)
  → q (1, num_heads, 1, qk_head_dim)        # via q_proj OR low-rank
  → split q_nope (qk_nope_head_dim) + q_pe (qk_rope_head_dim); RoPE on q_pe
  → kv_a_proj_with_mqa → (1, 1, kv_lora_rank + qk_rope_head_dim)
    → split kv_latent (kv_lora_rank) + k_rope (qk_rope_head_dim); RoPE on k_rope
  → write kv_latent + k_rope to cache as 1-head streams
  → read FULL kv_latent + k_rope from cache (concatenated past + present)
  → kv_a_layernorm + kv_b_proj on kv_latent → split to k_nope (per-head) + v (per-head)
  → broadcast k_rope to all heads, cat with k_nope → K
  → SDPA(Q, K, V) where V has different head_dim than Q/K
  → o_proj

Tensor parallelism
------------------
Per-head matrices are column-parallel along the head axis (`q_proj` /
`q_b_proj`, `kv_b_proj` — the latter holds K-nope + V interleaved per
head). The shared low-rank inputs are replicated: `q_a_proj` /
`q_a_layernorm` (latent fed into `q_b_proj`) and `kv_a_proj_with_mqa` /
`kv_a_layernorm` (single shared MQA head, very small). The output
projection `o_proj` is row-parallel and triggers the single all-reduce
per attention block. At `world_size=1` all column/row-parallel layers
reduce to plain `nn.Linear`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from mini_infer.cache.mla_attention import mla_packed_attention_forward
from mini_infer.distributed.linear import ColumnParallelLinear, RowParallelLinear
from mini_infer.models.blocks.rmsnorm import RMSNorm
from mini_infer.models.blocks.rope import (
    apply_interleaved_rotary_pos_emb,
    apply_rotary_pos_emb,
)

if TYPE_CHECKING:
    from mini_infer.cache.paged_kv_cache import PagedKVCache


class MLAAttention(nn.Module):
    """Multi-head Latent Attention block (text-only, varlen-packed)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        rms_norm_eps: float,
        attention_bias: bool,
        layer_idx: int,
        use_interleaved_rope: bool = True,
        softmax_scale: float | None = None,
        indexer: nn.Module | None = None,
    ) -> None:
        super().__init__()
        from mini_infer.distributed.group import get_world_size

        world_size = get_world_size()
        if num_heads % world_size != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by world_size={world_size}")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        # `num_heads_local` is what reshape sites in `forward` use: each
        # rank only owns `num_heads // world_size` heads after the
        # column-parallel projections.
        self.num_heads_local = num_heads // world_size
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.layer_idx = layer_idx
        # RoPE convention: interleaved (DeepSeek-V2/V3/Kimi and GLM-MoE-DSA,
        # the default) vs non-interleaved NeoX/Llama split-half. See forward().
        self.use_interleaved_rope = use_interleaved_rope
        # Optional DSA top-k selector (GLM-MoE-DSA). When set, each query is
        # masked to the indexer's selected keys (plus causal) in the SDPA. The
        # indexer scores from the shared q_lora latent, so it requires the
        # low-rank Q path. None for V2/V3/Kimi (dense MLA).
        if indexer is not None and q_lora_rank is None:
            raise ValueError("DSA indexer requires the low-rank Q path (q_lora_rank set)")
        self.indexer = indexer
        # Q path: direct projection (V2-Lite, q_lora_rank=None) or
        # low-rank decomposition (V2 / V3, q_lora_rank=1536).
        # When sharded under TP: `q_a_proj` (input -> q_lora_rank latent) is
        # *replicated* — the latent is small and downstream `q_b_proj` is
        # column-parallel by head, which is what shards the heavy compute.
        if q_lora_rank is None:
            self.q_proj = ColumnParallelLinear(
                hidden_size, num_heads * self.qk_head_dim, bias=False
            )
            self.q_a_proj: nn.Linear | None = None
            self.q_a_layernorm: RMSNorm | None = None
            self.q_b_proj: ColumnParallelLinear | None = None
        else:
            self.q_proj = None  # type: ignore[assignment]
            self.q_a_proj = nn.Linear(hidden_size, q_lora_rank, bias=attention_bias)
            self.q_a_layernorm = RMSNorm(q_lora_rank, eps=rms_norm_eps, fused=True)
            self.q_b_proj = ColumnParallelLinear(
                q_lora_rank, num_heads * self.qk_head_dim, bias=False
            )
        # KV-down: one combined projection emitting [kv_latent | k_rope].
        # Both branches are *single-head* (MQA pattern) — sharding makes no
        # sense, so `kv_a_proj_with_mqa` is replicated. Storage cost is
        # negligible (rank ~512 + ~64 dims).
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden_size, kv_lora_rank + qk_rope_head_dim, bias=attention_bias
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=rms_norm_eps, fused=True)
        # `kv_b_proj` decompresses the shared latent into `num_heads`-many
        # `(K-nope, V)` pairs. Column-parallel by head: each rank produces
        # its head slice of the decompressed K and V.
        self.kv_b_proj = ColumnParallelLinear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False
        )
        # Row-parallel output: input is the per-head-sharded attention output
        # (already split along the head axis). One all-reduce per block.
        self.o_proj = RowParallelLinear(num_heads * v_head_dim, hidden_size, bias=attention_bias)
        # Softmax scale: 1/sqrt(qk_head_dim) unless the model overrides it.
        # GLM-MoE-DSA with yarn rope scaling folds yarn_get_mscale(factor,
        # mscale_all_dim)**2 into the scale (HF `GlmMoeDsaAttention.scaling`);
        # see `GlmMoeDsaConfig.attention_softmax_scale`.
        self._softmax_scale = (
            softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(self.qk_head_dim)
        )

    def compute_dsa_topk(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: PagedKVCache,
        cu_seqlens_q: torch.Tensor,
        *,
        q_latent: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Run the DSA indexer to pick per-request top-k keys (cache-aware).

        Exposed so a GLM-MoE-DSA decoder layer can compute the selection at a
        "full" indexer layer and thread it into the following "shared" layers
        (IndexShare). The indexer caches its per-token keys in `past_key_values`
        (an `index_k` stream), so a decode step scores against the full history.
        Requires the low-rank Q path and an attached indexer.
        """
        if self.indexer is None:
            raise RuntimeError("compute_dsa_topk requires an attached DSA indexer")
        assert self.q_a_proj is not None and self.q_a_layernorm is not None
        if q_latent is None:
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        # The indexer is duck-typed (GlmDsaIndexer); MLAAttention stays generic.
        indexer: Any = self.indexer
        result: list[torch.Tensor] = indexer.forward_cached(
            hidden_states,
            q_latent,
            position_embeddings,
            past_key_values,
            cu_seqlens_q,
            self.layer_idx,
        )
        return result

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: PagedKVCache,
        cu_seqlens_q: torch.Tensor,
        dsa_topk: list[torch.Tensor] | None = None,
        *,
        q_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # hidden_states: (1, total_q, hidden_size). Engine packs the batch
        # along dim 1; per-request boundaries live in cu_seqlens_q.
        bsz, total_q, _ = hidden_states.shape
        assert bsz == 1, "MLAAttention expects packed-batch convention (B=1)"

        # --- Q path ---
        if self.q_lora_rank is None:
            assert self.q_proj is not None
            q = self.q_proj(hidden_states)
        else:
            assert self.q_a_proj is not None
            assert self.q_a_layernorm is not None
            assert self.q_b_proj is not None
            # Reuse precomputed q_latent when the caller ran the DSA indexer on
            # this layer so q_a_proj and q_a_layernorm run once.
            if q_latent is None:
                q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q = self.q_b_proj(q_latent)
        # q: (1, total_q, num_heads_local * qk_head_dim)
        # → (1, num_heads_local, total_q, qk_head_dim). Under TP each rank
        # only computed its slice of heads; the reshape uses the *local*
        # head count so the leading "num_heads" axis isn't off by 1/ws.
        q = q.view(1, total_q, self.num_heads_local, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # --- KV-down: project + split ---
        kv_combined = self.kv_a_proj_with_mqa(hidden_states)
        # kv_combined: (1, total_q, kv_lora_rank + qk_rope_head_dim)
        kv_latent, k_rope = torch.split(
            kv_combined, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        # kv_latent: (1, total_q, kv_lora_rank) — shared across heads
        # k_rope:    (1, total_q, qk_rope_head_dim) — shared across heads

        # Apply RoPE to q_pe (1, num_heads, total_q, qk_rope_head_dim) and the
        # shared k_rope (reshaped to (1, 1, total_q, qk_rope_head_dim)) in one
        # call. Convention depends on the model: DeepSeek-V2/V3/Kimi and
        # GLM-MoE-DSA use INTERLEAVED RoPE (pairs (x[2i], x[2i+1]) rotate
        # together, matching HF's `apply_rotary_pos_emb_interleave`). The
        # non-interleaved NeoX/Llama split-half remains available for models
        # that need it. Each is bit-parity against its own reference.
        cos, sin = position_embeddings  # both (1, total_q, qk_rope_head_dim)
        k_rope_for_rope = k_rope.view(1, total_q, 1, self.qk_rope_head_dim).transpose(1, 2)
        if self.use_interleaved_rope:
            q_pe, k_rope_rotated = apply_interleaved_rotary_pos_emb(q_pe, k_rope_for_rope, cos, sin)
        else:
            q_pe, k_rope_rotated = apply_rotary_pos_emb(q_pe, k_rope_for_rope, cos, sin)
        # k_rope_rotated: (1, 1, total_q, qk_rope_head_dim) — still shared across heads

        # --- Append kv_latent and rotated k_rope to cache ---
        # On non-TPU devices, store post-norm kv_latent so kv_a_layernorm runs
        # once per token at write time. On TPU, Pallas absorbed MLA fuses
        # kv_a_layernorm inside its decode kernel, so store raw kv_latent.
        from mini_infer.backends.tpu.torchtpu_ops import (
            supports_torchtpu_pallas_ops,
            tpu_pallas_mla_decode_forward,
        )
        from mini_infer.device import is_tpu_device

        cache_post_norm = not is_tpu_device(hidden_states.device)
        kv_latent_to_store = self.kv_a_layernorm(kv_latent) if cache_post_norm else kv_latent
        kv_latent_packed = kv_latent_to_store.view(total_q, 1, self.kv_lora_rank).contiguous()
        k_rope_packed = (
            k_rope_rotated.transpose(1, 2).reshape(total_q, 1, self.qk_rope_head_dim).contiguous()
        )
        past_key_values.append_stream_packed(
            kv_latent_packed, cu_seqlens_q, self.layer_idx, "kv_latent"
        )
        past_key_values.append_stream_packed(k_rope_packed, cu_seqlens_q, self.layer_idx, "k_rope")

        # --- TorchTPU absorbed Pallas MLA decode fast path ---
        # Avoids materializing and decompressing the full KV history on decode.
        if (
            dsa_topk is None
            and self.indexer is None
            and not cache_post_norm
            and past_key_values._pool.kv_layout == "heads_first"
            and supports_torchtpu_pallas_ops(hidden_states.device)
        ):
            static_step = past_key_values.static_step
            is_static_decode = (
                static_step is not None
                and static_step.block_tables is not None
                and static_step.seq_lens is not None
                and static_step.rows == static_step.slots
            )
            is_eager_decode = False
            if not is_static_decode:
                cu_q_list = past_key_values.cu_seqlens_q_list(cu_seqlens_q)
                is_eager_decode = len(cu_q_list) > 1 and all(
                    cu_q_list[i + 1] - cu_q_list[i] == 1 for i in range(len(cu_q_list) - 1)
                )
            if is_static_decode or is_eager_decode:
                q_nope_packed = q_nope.transpose(1, 2).reshape(
                    total_q, self.num_heads_local, self.qk_nope_head_dim
                )
                q_pe_packed = q_pe.transpose(1, 2).reshape(
                    total_q, self.num_heads_local, self.qk_rope_head_dim
                )
                attn_out = tpu_pallas_mla_decode_forward(
                    q_nope_packed,
                    q_pe_packed,
                    self.kv_b_proj.weight,
                    self.kv_a_layernorm.weight,
                    past_key_values,
                    self.layer_idx,
                    num_heads_local=self.num_heads_local,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    v_head_dim=self.v_head_dim,
                    softmax_scale=self._softmax_scale,
                    rms_norm_eps=self.kv_a_layernorm.variance_epsilon,
                )
                attn_out = attn_out.reshape(
                    1, total_q, self.num_heads_local * self.v_head_dim
                ).contiguous()
                out_mla: torch.Tensor = self.o_proj(attn_out)
                return out_mla

        # --- Read full history per stream ---
        kv_latent_full, cu_seqlens_k, _ = past_key_values.materialize_packed_stream(
            self.layer_idx, "kv_latent"
        )
        if not cache_post_norm:
            kv_latent_full = self.kv_a_layernorm(kv_latent_full)
        k_rope_full, _, _ = past_key_values.materialize_packed_stream(self.layer_idx, "k_rope")
        cu_q = past_key_values.cu_seqlens_q_list(cu_seqlens_q)
        cu_k = past_key_values.cu_seqlens_k_list()

        # --- DSA top-k selection (GLM-MoE-DSA) ---
        if dsa_topk is None and self.indexer is not None:
            assert q_latent is not None  # guaranteed by the q_lora_rank check in __init__
            dsa_topk = self.indexer(hidden_states, q_latent, position_embeddings, cu_seqlens_q)

        # --- Absorbed MLA decode path (1 query token per request) ---
        is_decode = len(cu_q) > 1 and all(cu_q[i + 1] - cu_q[i] == 1 for i in range(len(cu_q) - 1))
        if is_decode and self.kv_b_proj.weight.is_floating_point():
            attn_out = self._attend_absorbed_decode(
                q_nope,
                q_pe,
                kv_latent_full.squeeze(1),
                k_rope_full.squeeze(1),
                cu_k,
                dsa_topk,
            )
            attn_out = attn_out.reshape(
                1, total_q, self.num_heads_local * self.v_head_dim
            ).contiguous()
            out_dec: torch.Tensor = self.o_proj(attn_out)
            return out_dec

        # --- Decompressed prefill / chunked path ---
        kv_latent_2d = kv_latent_full.squeeze(1)  # (total_k, kv_lora_rank)
        decompressed = self.kv_b_proj(kv_latent_2d)
        # decompressed: (total_k, num_heads_local * (qk_nope_head_dim + v_head_dim))
        decompressed = decompressed.view(
            -1, self.num_heads_local, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope_full, v_full = torch.split(
            decompressed, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_rope_broadcast = k_rope_full.expand(-1, self.num_heads_local, -1)
        k_full = torch.cat([k_nope_full, k_rope_broadcast], dim=-1)

        q_packed = (
            torch.cat([q_nope, q_pe], dim=-1)
            .transpose(1, 2)
            .reshape(total_q, self.num_heads_local, self.qk_head_dim)
            .contiguous()
        )

        # --- Asymmetric SDPA (with optional DSA sparse mask) ---
        attn_out = mla_packed_attention_forward(
            q_packed,
            k_full,
            v_full,
            cu_seqlens_q,
            cu_seqlens_k,
            self._softmax_scale,
            dsa_topk=dsa_topk,
            cu_seqlens_q_list=cu_q,
            cu_seqlens_k_list=cu_k,
        )
        # attn_out: (total_q, num_heads_local, v_head_dim)

        attn_out = attn_out.reshape(1, total_q, self.num_heads_local * self.v_head_dim).contiguous()
        # `o_proj` is row-parallel: takes the (col-sharded) attention
        # output and all-reduces to recover the full hidden state.
        out: torch.Tensor = self.o_proj(attn_out)
        return out

    def _attend_absorbed_decode(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent_2d: torch.Tensor,
        k_rope_2d: torch.Tensor,
        cu_k: list[int],
        dsa_topk: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """Run 1-token MLA decode in latent space without decompressing KV history.

        Folds `kv_b_proj` weights `(W_UK, W_UV)` into queries and latent outputs.
        """
        batch = len(cu_k) - 1
        dtype = q_nope.dtype
        # q_nope: (1, H, B, qk_nope) -> (B, H, qk_nope)
        q_nope_bh = q_nope[0].transpose(0, 1)
        q_pe_bh = q_pe[0].transpose(0, 1)
        w_kv = self.kv_b_proj.weight.to(dtype=dtype).view(
            self.num_heads_local, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_uk, w_uv = torch.split(w_kv, [self.qk_nope_head_dim, self.v_head_dim], dim=1)
        # Project q_nope into latent space: (B, H, kv_lora_rank).
        q_absorbed = torch.einsum("bhd,hdc->bhc", q_nope_bh, w_uk)
        q_full = torch.cat([q_absorbed, q_pe_bh], dim=-1)

        k_lens = [cu_k[b + 1] - cu_k[b] for b in range(batch)]
        # Fast batched path when every request shares one k_len and no sparse mask is set.
        if dsa_topk is None and batch > 0 and all(kl == k_lens[0] for kl in k_lens):
            k_len = k_lens[0]
            kv_c = kv_latent_2d.to(dtype=dtype).view(batch, k_len, self.kv_lora_rank)
            kv_r = k_rope_2d.to(dtype=dtype).view(batch, k_len, self.qk_rope_head_dim)
            kv_full = torch.cat([kv_c, kv_r], dim=-1)
            scores = torch.bmm(q_full, kv_full.transpose(1, 2)).float() * self._softmax_scale
            weights = torch.softmax(scores, dim=-1).to(dtype=dtype)
            latent_out = torch.bmm(weights, kv_c)
            return torch.einsum("bhc,hdc->bhd", latent_out, w_uv)

        latent_out = torch.empty(
            (batch, self.num_heads_local, self.kv_lora_rank), dtype=dtype, device=q_nope.device
        )
        for b in range(batch):
            k_start, k_end = cu_k[b], cu_k[b + 1]
            c_b = kv_latent_2d[k_start:k_end].to(dtype=dtype)
            r_b = k_rope_2d[k_start:k_end].to(dtype=dtype)
            if dsa_topk is not None:
                sel = dsa_topk[b][0]
                if sel.numel() < (k_end - k_start):
                    c_b = c_b.index_select(0, sel)
                    r_b = r_b.index_select(0, sel)
            kv_b = torch.cat([c_b, r_b], dim=-1)
            scores_b = torch.matmul(q_full[b], kv_b.transpose(0, 1)).float() * self._softmax_scale
            weights_b = torch.softmax(scores_b, dim=-1).to(dtype=dtype)
            latent_out[b] = torch.matmul(weights_b, c_b)
        return torch.einsum("bhc,hdc->bhd", latent_out, w_uv)
