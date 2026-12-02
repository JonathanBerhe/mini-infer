"""Paged absorbed-MLA decode attention as a Pallas TPU kernel.

Multi-head Latent Attention (MLA, used by DeepSeek-V2/V3, GLM-MoE-DSA,
MiniMax-M3, and Inkling) caches two single-head streams per token: a
compressed latent vector (`kv_latent`, width `kv_lora_rank`) and a rotary key
slice (`k_rope`, width `qk_rope_head_dim`).

In absorbed form, `W_UK` folds into `q_nope` before attention and `W_UV` folds
into the attention output after attention. Every query head then attends over
the single shared `kv_latent` and `k_rope` streams, cutting KV HBM reads by
`num_heads` without decompressing the cached history.

This kernel runs RMSNorm (`kv_a_layernorm`) on each `kv_latent` page in VMEM
so the cached `"kv_latent"` stream keeps the exact raw storage format shared
with CPU and CUDA reference paths.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False
    jax = None
    jnp = None  # type: ignore[assignment]
    pl = None
    pltpu = None

if TYPE_CHECKING:
    from jax import Array

_MASK_NEG = -1e30


def supports_pallas_mla_attention() -> bool:
    """Whether the Pallas absorbed-MLA kernel can run in this process."""
    return _JAX_AVAILABLE


if _JAX_AVAILABLE:

    def _paged_mla_decode_launch(
        q_nope_abs: Array,
        q_pe: Array,
        kv_latent_pages: Array,
        k_rope_pages: Array,
        kv_norm_weight: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float,
        rms_norm_eps: float,
        interpret: bool,
    ) -> Array:
        """Launch absorbed paged MLA decode attention.

        Shapes:
            q_nope_abs       (num_seqs, num_heads, kv_lora_rank)
            q_pe             (num_seqs, num_heads, qk_rope_head_dim)
            kv_latent_pages  (1, num_pages, page_size, kv_lora_rank)
            k_rope_pages     (1, num_pages, page_size, qk_rope_head_dim)
            kv_norm_weight   (1, kv_lora_rank)
            block_tables     (num_seqs, max_pages) int32
            lengths          (num_seqs,) int32
        """
        num_seqs, num_heads, kv_lora_rank = q_nope_abs.shape
        qk_rope_head_dim = q_pe.shape[2]
        page_size = kv_latent_pages.shape[2]
        max_pages = block_tables.shape[1]

        # Tile heads into blocks of at most 32 so VMEM scratch stays under 1 MB
        # even for 128-head models (DeepSeek-V3) with kv_lora_rank=512.
        bh = min(num_heads, 32)
        num_head_blocks = (num_heads + bh - 1) // bh
        padded_heads = num_head_blocks * bh

        grid = (num_seqs, num_head_blocks, max_pages)

        def kernel(
            block_tables_ref: Any,
            lengths_ref: Any,
            q_nope_ref: Any,
            q_pe_ref: Any,
            lat_ref: Any,
            rope_ref: Any,
            norm_w_ref: Any,
            out_ref: Any,
            m_scratch: Any,
            l_scratch: Any,
            acc_scratch: Any,
        ) -> None:
            del block_tables_ref
            seq_index = pl.program_id(0)
            page_index = pl.program_id(2)
            num_page_steps = pl.num_programs(2)

            @pl.when(page_index == 0)  # type: ignore[untyped-decorator]
            def _init() -> None:
                m_scratch[...] = jnp.full_like(m_scratch, _MASK_NEG)
                l_scratch[...] = jnp.zeros_like(l_scratch)
                acc_scratch[...] = jnp.zeros_like(acc_scratch)

            length = lengths_ref[seq_index]
            page_start = page_index * page_size

            @pl.when(page_start < length)  # type: ignore[untyped-decorator]
            def _compute() -> None:
                qn = q_nope_ref[...].reshape(bh, kv_lora_rank)
                qp = q_pe_ref[...].reshape(bh, qk_rope_head_dim)
                lat_raw = lat_ref[...].reshape(page_size, kv_lora_rank)
                k_rope = rope_ref[...].reshape(page_size, qk_rope_head_dim)
                norm_w = norm_w_ref[...].reshape(1, kv_lora_rank).astype(jnp.float32)

                # Apply kv_a_layernorm in float32 inside VMEM.
                lat_f32 = lat_raw.astype(jnp.float32)
                inv_rms = jax.lax.rsqrt(
                    jnp.mean(lat_f32 * lat_f32, axis=-1, keepdims=True) + rms_norm_eps
                )
                c = (lat_f32 * inv_rms * norm_w).astype(lat_raw.dtype)

                scores_nope = jax.lax.dot_general(
                    qn,
                    c,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                scores_pe = jax.lax.dot_general(
                    qp,
                    k_rope,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                scores = (scores_nope + scores_pe) * scale  # (bh, page_size)

                positions = page_start + jax.lax.broadcasted_iota(jnp.int32, (bh, page_size), 1)
                scores = jnp.where(positions < length, scores, _MASK_NEG)

                m_prev = m_scratch[...]
                l_prev = l_scratch[...]
                acc_prev = acc_scratch[...]

                m_cur = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_cur)
                p = jnp.exp(scores - m_new)
                correction = jnp.exp(m_prev - m_new)
                l_new = correction * l_prev + jnp.sum(p, axis=-1, keepdims=True)
                acc_new = correction * acc_prev + jax.lax.dot_general(
                    p.astype(c.dtype),
                    c,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                m_scratch[...] = m_new
                l_scratch[...] = l_new
                acc_scratch[...] = acc_new

            @pl.when(page_index == num_page_steps - 1)  # type: ignore[untyped-decorator]
            def _finalize() -> None:
                l_final = l_scratch[...]
                safe_l = jnp.where(l_final > 0.0, l_final, 1.0)
                out_ref[...] = (
                    (acc_scratch[...] / safe_l).reshape(out_ref.shape).astype(out_ref.dtype)
                )

        def _kv_index_map(s: Any, hb: Any, p: Any, bt: Any, ln: Any) -> tuple[int, Any, int, int]:
            del hb
            last_page = jnp.maximum(ln[s] - 1, 0) // page_size
            safe_p = jnp.minimum(p, last_page)
            return (0, bt[s, safe_p], 0, 0)

        qn_spec = pl.BlockSpec((1, 1, bh, kv_lora_rank), lambda s, hb, p, bt, ln: (s, hb, 0, 0))
        qp_spec = pl.BlockSpec((1, 1, bh, qk_rope_head_dim), lambda s, hb, p, bt, ln: (s, hb, 0, 0))
        lat_spec = pl.BlockSpec((1, 1, page_size, kv_lora_rank), _kv_index_map)
        rope_spec = pl.BlockSpec((1, 1, page_size, qk_rope_head_dim), _kv_index_map)
        norm_spec = pl.BlockSpec((1, kv_lora_rank), lambda s, hb, p, bt, ln: (0, 0))
        out_spec = pl.BlockSpec((1, 1, bh, kv_lora_rank), lambda s, hb, p, bt, ln: (s, hb, 0, 0))

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid,
            in_specs=[qn_spec, qp_spec, lat_spec, rope_spec, norm_spec],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((bh, 1), jnp.float32),
                pltpu.VMEM((bh, 1), jnp.float32),
                pltpu.VMEM((bh, kv_lora_rank), jnp.float32),
            ],
        )

        if padded_heads > num_heads:
            pad_n = padded_heads - num_heads
            qn_pad = jnp.pad(q_nope_abs, ((0, 0), (0, pad_n), (0, 0)))
            qp_pad = jnp.pad(q_pe, ((0, 0), (0, pad_n), (0, 0)))
        else:
            qn_pad = q_nope_abs
            qp_pad = q_pe

        qn4 = qn_pad.reshape(num_seqs, num_head_blocks, bh, kv_lora_rank)
        qp4 = qp_pad.reshape(num_seqs, num_head_blocks, bh, qk_rope_head_dim)
        result: Array = pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct(qn4.shape, q_nope_abs.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
            ),
            interpret=interpret,
        )(block_tables, lengths, qn4, qp4, kv_latent_pages, k_rope_pages, kv_norm_weight)
        out = result.reshape(num_seqs, padded_heads, kv_lora_rank)
        return out[:, :num_heads, :] if padded_heads > num_heads else out

    def pallas_paged_mla_attention(
        q_nope_abs: Array,
        q_pe: Array,
        kv_latent_pages: Array,
        k_rope_pages: Array,
        kv_norm_weight: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float,
        rms_norm_eps: float = 1e-6,
        interpret: bool = False,
    ) -> Array:
        """Paged absorbed-MLA decode attention via a Pallas TPU kernel.

        Args:
            q_nope_abs: Absorbed queries `(num_seqs, num_heads, kv_lora_rank)`.
            q_pe: Rotary query slice `(num_seqs, num_heads, qk_rope_head_dim)`.
            kv_latent_pages: Heads-first latent pool `(1, num_pages, page_size, kv_lora_rank)`.
            k_rope_pages: Heads-first rotary key pool `(1, num_pages, page_size, qk_rope_head_dim)`.
            kv_norm_weight: RMSNorm weight `(kv_lora_rank,)` or `(1, kv_lora_rank)`.
            block_tables: `(num_seqs, max_pages)` int page table.
            lengths: `(num_seqs,)` int context lengths.
            scale: Softmax scale factor.
            rms_norm_eps: Epsilon for `kv_a_layernorm`.
            interpret: Run in Pallas interpret mode on CPU.

        Returns:
            Latent attention output `(num_seqs, num_heads, kv_lora_rank)` before `W_UV`.
        """
        if q_nope_abs.ndim != 3 or q_pe.ndim != 3:
            raise ValueError(
                f"q_nope_abs and q_pe must be rank-3; got {q_nope_abs.ndim} and {q_pe.ndim}"
            )
        if q_nope_abs.shape[:2] != q_pe.shape[:2]:
            raise ValueError(
                f"q_nope_abs {q_nope_abs.shape} and q_pe {q_pe.shape} must match on (seqs, heads)"
            )
        if kv_latent_pages.ndim != 4 or kv_latent_pages.shape[0] != 1:
            raise ValueError(
                f"kv_latent_pages must be (1, num_pages, page_size, kv_lora_rank); "
                f"got {kv_latent_pages.shape}"
            )
        if k_rope_pages.ndim != 4 or k_rope_pages.shape[:3] != kv_latent_pages.shape[:3]:
            raise ValueError(
                f"k_rope_pages {k_rope_pages.shape} must match kv_latent_pages "
                f"{kv_latent_pages.shape} on (1, num_pages, page_size)"
            )
        if kv_latent_pages.shape[3] != q_nope_abs.shape[2]:
            raise ValueError(
                f"kv_lora_rank mismatch: q_nope_abs={q_nope_abs.shape[2]}, "
                f"kv_latent_pages={kv_latent_pages.shape[3]}"
            )
        if k_rope_pages.shape[3] != q_pe.shape[2]:
            raise ValueError(
                f"qk_rope_head_dim mismatch: q_pe={q_pe.shape[2]}, "
                f"k_rope_pages={k_rope_pages.shape[3]}"
            )
        norm_w = kv_norm_weight.reshape(1, -1)
        if norm_w.shape[1] != q_nope_abs.shape[2]:
            raise ValueError(
                f"kv_norm_weight length {norm_w.shape[1]} != kv_lora_rank {q_nope_abs.shape[2]}"
            )

        return _paged_mla_decode_launch(
            q_nope_abs,
            q_pe,
            kv_latent_pages,
            k_rope_pages,
            norm_w,
            block_tables.astype(jnp.int32),
            lengths.astype(jnp.int32),
            scale=scale,
            rms_norm_eps=rms_norm_eps,
            interpret=interpret,
        )

else:

    def pallas_paged_mla_attention(
        q_nope_abs: Any,
        q_pe: Any,
        kv_latent_pages: Any,
        k_rope_pages: Any,
        kv_norm_weight: Any,
        block_tables: Any,
        lengths: Any,
        *,
        scale: float,
        rms_norm_eps: float = 1e-6,
        interpret: bool = False,
    ) -> Any:
        """Fallback when JAX is absent; gate on `supports_pallas_mla_attention()`."""
        raise RuntimeError(
            "JAX is not available; install the 'tpu' extra "
            "(uv sync --extra tpu) to use the Pallas MLA attention kernel"
        )
