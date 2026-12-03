"""Paged, ragged decode attention as a Pallas TPU kernel (M2 for the TPU backend).

This is the M2 kernel for the TPU backend (ADR-023), the step from the dense M1
attention (pallas_attention.py) toward the Ragged Paged Attention design
(arXiv 2604.15464). It computes one decode step of attention: a single query per
sequence attends over that sequence's key/value cache, where the cache does not
live in one contiguous buffer but in fixed-size PAGES scattered through a shared
pool, addressed per sequence by a BLOCK TABLE, and each sequence has its own
context LENGTH (the batch is ragged).

Why this is the load-bearing RPA piece
--------------------------------------
On a GPU, a data-dependent KV gather (read page block_table[s, p] from the pool)
is cheap: threads issue independent indexed loads. On a TPU the compiler wants
statically shaped, contiguous access, so a per-step page index that is only known
at runtime is the exact thing that does not lower well through plain XLA. Pallas
handles it with SCALAR PREFETCH: the block table and the lengths are prefetched
into SMEM and made available to each BlockSpec's `index_map`, so the physical
page fetched for grid step `(s, h, p)` is `block_tables[s, p]`, computed at run
time. That is the "fine-grained dynamic slicing over ragged memory" from the RPA
paper, expressed in the one place the TPU toolchain accepts it.

Online softmax and the sequential grid
--------------------------------------
The recurrence is the same FlashAttention online softmax as M1 (running max `m`,
denominator `l`, accumulator `acc` in VMEM scratch), and it relies on the same
TPU property: the grid runs sequentially in lexicographic order, so the page axis
is the INNER axis and successive grid steps are successive recurrence iterations
over one (sequence, head). See pallas_attention.py for the full derivation of the
recurrence; here the query is a single row and the KV block is one page.

Ragged masking
--------------
Grid step `(s, h, p)` covers absolute key positions `[p*page_size, (p+1)*page_size)`.
A position is valid only if it is `< lengths[s]`; the rest are set to a large
negative sentinel before exp, so a partial final page and any page slot past the
sequence's real pages contribute nothing. Slots past a sequence's pages still
gather some in-bounds dummy page (the caller sets them to a valid index); masking
makes their contribution zero, so the result is independent of the dummy.

Scope: this module holds the paged kernel family: single-token decode, uniform
prefill / multi-query, and mixed prefill/decode batches. All support
grouped-query attention (num_kv_heads divides num_heads; query head h reads kv
head h // (num_heads // num_kv_heads)) and run in interpret mode on CPU.
On-TPU validation goes through scripts/tpu/run_tpu_pallas_kernels.py (results in
docs/benchmarks/, design in ADR-024).

JAX is optional and import-guarded exactly as in pallas_softmax.py /
pallas_attention.py. With plain `jax` (no `jax[tpu]`), pass `interpret=True` to
run on CPU; that is how the parity test validates it with no TPU hardware.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _JAX_AVAILABLE = True
except ImportError:  # plain CPU / M1 / CI installs typically lack jax
    _JAX_AVAILABLE = False
    jax = None
    # See pallas_attention.py: the jnp submodule alias needs a scoped ignore.
    jnp = None  # type: ignore[assignment]
    pl = None
    pltpu = None

if TYPE_CHECKING:  # for type checkers only; never executed at runtime
    from jax import Array

# Masked-out scores get a large finite negative sentinel (not -inf) so every
# intermediate stays finite in interpret mode, matching pallas_attention.py.
_MASK_NEG = -1e30


def supports_pallas_paged_attention() -> bool:
    """Whether the paged attention kernel can run in this process.

    Only checks that JAX imported; it does not require a physical TPU (plain
    `jax` runs the kernel in interpret mode on CPU). Mirrors
    `supports_pallas_attention` / `supports_pallas_softmax`.
    """
    return _JAX_AVAILABLE


if _JAX_AVAILABLE:

    def _paged_decode_launch(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float,
        window: int | None = None,
        interpret: bool,
    ) -> Array:
        """Launch the paged decode attention over canonical shapes.

        Shapes:
            q            (num_seqs, num_heads, head_dim)   one query per sequence
            k_pages      (num_kv_heads, num_pages, page_size, head_dim)
            v_pages      same as k_pages
            block_tables (num_seqs, max_pages) int32       physical page per slot
            lengths      (num_seqs,) int32                 context length per seq

        The pools are HEADS-FIRST. Real-TPU lowering requires each block's last
        two dims to be divisible by (8, 128) or equal the array dims (a rule
        interpret mode does not check; we hit it on hardware). Heads-first makes
        every KV block exactly (page_size, head_dim) == the array's last two
        dims, legal for any page size; JAX's production paged kernel makes the
        same choice. q gains a singleton axis for the same reason.

        When `window` is a positive int, each query at position `length - 1`
        attends only to keys in `[max(0, length - window), length)`.
        """
        num_seqs, num_heads, head_dim = q.shape
        num_kv_heads, _num_pages, page_size, _ = k_pages.shape
        max_pages = block_tables.shape[1]
        # Grouped-query attention: each block of q_per_kv query heads shares one
        # kv head. q_per_kv == 1 is plain multi-head attention.
        q_per_kv = num_heads // num_kv_heads

        # Grid outer -> inner: (sequence, kv_head, page). Grouping the q_per_kv
        # query heads that share one KV head cuts grid steps and HBM KV reads by
        # q_per_kv. The page axis stays INNER so successive sequential steps fold
        # online softmax in VMEM scratch for one (sequence, kv_head) group.
        grid = (num_seqs, num_kv_heads, max_pages)

        def kernel(
            block_tables_ref: Any,
            lengths_ref: Any,
            q_ref: Any,
            k_ref: Any,
            v_ref: Any,
            out_ref: Any,
            m_scratch: Any,
            l_scratch: Any,
            acc_scratch: Any,
        ) -> None:
            del block_tables_ref  # used only by the index_maps, not the body
            seq_index = pl.program_id(0)
            page_index = pl.program_id(2)
            num_page_steps = pl.num_programs(2)

            @pl.when(page_index == 0)  # type: ignore[untyped-decorator]
            def _init() -> None:
                m_scratch[...] = jnp.full_like(m_scratch, _MASK_NEG)
                l_scratch[...] = jnp.zeros_like(l_scratch)
                acc_scratch[...] = jnp.zeros_like(acc_scratch)

            length = lengths_ref[seq_index]  # scalar context length for this seq
            page_start = page_index * page_size
            min_k = jnp.maximum(length - window, 0) if window is not None else 0
            page_active = (
                (page_start + page_size > min_k) & (page_start < length)
                if window is not None
                else (page_start < length)
            )

            # Skip pages outside the active window or beyond context length.
            @pl.when(page_active)  # type: ignore[untyped-decorator]
            def _compute() -> None:
                q_mat = q_ref[...].reshape(q_per_kv, head_dim)  # (q_per_kv, head_dim)
                k = k_ref[...].reshape(page_size, head_dim)  # (page_size, head_dim)
                v = v_ref[...].reshape(page_size, head_dim)  # (page_size, head_dim)

                scores = jax.lax.dot_general(
                    q_mat,
                    k,
                    (((1,), (1,)), ((), ())),  # contract head_dim
                    preferred_element_type=jnp.float32,
                )
                scores = scores * scale  # (q_per_kv, page_size)

                # Ragged + optional sliding-window mask for this page.
                positions = page_start + jax.lax.broadcasted_iota(
                    jnp.int32, (q_per_kv, page_size), 1
                )
                valid = (
                    (positions >= min_k) & (positions < length)
                    if window is not None
                    else (positions < length)
                )
                scores = jnp.where(valid, scores, _MASK_NEG)

                # Online-softmax fold for all q_per_kv heads in this KV group.
                m_prev = m_scratch[...]  # (q_per_kv, 1)
                l_prev = l_scratch[...]  # (q_per_kv, 1)
                acc_prev = acc_scratch[...]  # (q_per_kv, head_dim)

                m_cur = jnp.max(scores, axis=-1, keepdims=True)  # (q_per_kv, 1)
                m_new = jnp.maximum(m_prev, m_cur)
                p = jnp.exp(scores - m_new)  # (q_per_kv, page_size)
                if window is not None:
                    p = jnp.where(valid, p, 0.0)
                correction = jnp.exp(m_prev - m_new)  # (q_per_kv, 1)
                l_new = correction * l_prev + jnp.sum(p, axis=-1, keepdims=True)
                acc_new = correction * acc_prev + jax.lax.dot_general(
                    p.astype(v.dtype),
                    v,
                    (((1,), (0,)), ((), ())),  # contract page_size
                    preferred_element_type=jnp.float32,
                )

                m_scratch[...] = m_new
                l_scratch[...] = l_new
                acc_scratch[...] = acc_new

            @pl.when(page_index == num_page_steps - 1)  # type: ignore[untyped-decorator]
            def _finalize() -> None:
                l_final = l_scratch[...]
                # Sequences with length == 0 accumulate nothing; divide by 1 so
                # inactive batch slots finalize to zeros instead of NaN.
                safe_l = jnp.where(l_final > 0.0, l_final, 1.0)
                out_ref[...] = (
                    (acc_scratch[...] / safe_l).reshape(out_ref.shape).astype(out_ref.dtype)
                )

        # Clamp out-of-window and trailing page indices to active page bounds so
        # Mosaic sees identical coordinates and skips redundant HBM DMA loads.
        def _kv_index_map(s: Any, kv_h: Any, p: Any, bt: Any, ln: Any) -> tuple[Any, Any, int, int]:
            last_page = jnp.maximum(ln[s] - 1, 0) // page_size
            if window is not None:
                first_page = jnp.maximum(ln[s] - window, 0) // page_size
                safe_p = jnp.clip(p, first_page, last_page)
            else:
                safe_p = jnp.minimum(p, last_page)
            return (kv_h, bt[s, safe_p], 0, 0)

        q_spec = pl.BlockSpec(
            (1, 1, q_per_kv, head_dim), lambda s, kv_h, p, bt, ln: (s, kv_h, 0, 0)
        )
        out_spec = pl.BlockSpec(
            (1, 1, q_per_kv, head_dim), lambda s, kv_h, p, bt, ln: (s, kv_h, 0, 0)
        )
        kv_block = (1, 1, page_size, head_dim)
        k_spec = pl.BlockSpec(kv_block, _kv_index_map)
        v_spec = pl.BlockSpec(kv_block, _kv_index_map)

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,  # block_tables, lengths
            grid=grid,
            in_specs=[q_spec, k_spec, v_spec],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((q_per_kv, 1), jnp.float32),
                pltpu.VMEM((q_per_kv, 1), jnp.float32),
                pltpu.VMEM((q_per_kv, head_dim), jnp.float32),
            ],
        )

        q4 = q.reshape(num_seqs, num_kv_heads, q_per_kv, head_dim)
        result: Array = pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct(q4.shape, q.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
            ),
            interpret=interpret,
        )(block_tables, lengths, q4, k_pages, v_pages)
        return result.reshape(num_seqs, num_heads, head_dim)

    def pallas_paged_attention(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Array:
        """Paged, ragged decode attention via a Pallas TPU kernel.

        One decode step: each sequence contributes a single query that attends
        over its own paged KV cache, up to its own context length.

        Args:
            q: queries, `(num_seqs, num_heads, head_dim)` (one token per seq).
            k_pages: key cache pool, heads-first
                `(num_kv_heads, num_pages, page_size, head_dim)` (num_kv_heads may
                be < num_heads for grouped-query attention; heads-first keeps the
                TPU blocks tile-legal, see `_paged_decode_launch`).
            v_pages: value cache pool, same shape as `k_pages`.
            block_tables: `(num_seqs, max_pages)` int array; `block_tables[s, p]`
                is the physical page index in the pool for sequence `s`'s logical
                page `p`. Entries for slots past a sequence's real pages must
                still be valid in-bounds indices (they are fully masked out).
            lengths: `(num_seqs,)` int array of per-sequence context lengths.
            scale: softmax scale on `q @ k^T`. Defaults to `1/sqrt(head_dim)`.
            interpret: run in Pallas interpret mode on CPU (no TPU needed). Set
                True to parity-test with plain `jax`; leave False on a TPU host.

        Returns:
            Attention output, `(num_seqs, num_heads, head_dim)`, dtype of `q`.

        Raises:
            RuntimeError: if JAX is not installed.
            ValueError: on rank/shape mismatch, or if num_heads is not a multiple
                of num_kv_heads (grouped-query requires a clean head grouping).
        """
        if not _JAX_AVAILABLE:
            raise RuntimeError(
                "JAX is not available; install the 'tpu' extra "
                "(uv sync --extra tpu) to use the Pallas paged attention kernel"
            )
        if q.ndim != 3:
            raise ValueError(
                f"q must be (num_seqs, num_heads, head_dim) for decode; got rank {q.ndim}"
            )
        if k_pages.ndim != 4 or v_pages.shape != k_pages.shape:
            raise ValueError(
                "k_pages and v_pages must be heads-first (num_kv_heads, num_pages, "
                f"page_size, head_dim) and identical; got {k_pages.shape} and {v_pages.shape}"
            )
        if block_tables.ndim != 2 or block_tables.shape[0] != q.shape[0]:
            raise ValueError(
                "block_tables must be (num_seqs, max_pages) matching q's num_seqs; "
                f"got {block_tables.shape} for num_seqs={q.shape[0]}"
            )
        if lengths.ndim != 1 or lengths.shape[0] != q.shape[0]:
            raise ValueError(
                f"lengths must be (num_seqs,); got {lengths.shape} for num_seqs={q.shape[0]}"
            )

        num_heads, head_dim = q.shape[1], q.shape[2]
        num_kv_heads = k_pages.shape[0]
        if num_kv_heads == 0 or num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be a positive multiple of num_kv_heads for "
                f"grouped-query attention; got {num_heads} query heads and "
                f"{num_kv_heads} kv heads"
            )
        if k_pages.shape[3] != head_dim:
            raise ValueError(f"head_dim mismatch: q has {head_dim}, k_pages has {k_pages.shape[3]}")

        if window is not None and window <= 0:
            raise ValueError(f"window must be a positive int when set; got {window}")

        effective_scale = scale if scale is not None else 1.0 / (head_dim**0.5)
        # Scalar-prefetch inputs must be integer and live in SMEM; normalise dtype.
        block_tables = block_tables.astype(jnp.int32)
        lengths = lengths.astype(jnp.int32)

        return _paged_decode_launch(
            q,
            k_pages,
            v_pages,
            block_tables,
            lengths,
            scale=effective_scale,
            window=window,
            interpret=interpret,
        )

    def _choose_prefill_q_block(q_len: int, q_per_kv: int) -> int:
        """Choose a power-of-two query tile size that fits VMEM and preserves causal skipping."""
        max_bq = 1
        while max_bq * 2 <= 128 and max_bq * 2 * q_per_kv <= 512:
            max_bq *= 2
        if q_len >= max_bq:
            return max_bq
        bq = 1
        while bq < q_len:
            bq *= 2
        return bq

    def _paged_prefill_launch(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float,
        window: int | None = None,
        interpret: bool,
    ) -> Array:
        """Launch paged prefill / multi-query attention.

        Each sequence has `q_len` query tokens of shape
        `(num_seqs, q_len, num_heads, head_dim)`. They sit at the last `q_len`
        positions of the context and attend causally. Query heads that share a
        KV head run in one tile, and long prompts split across power-of-two
        query blocks so VMEM stays bounded and upper-triangle pages skip work.
        """
        num_seqs, q_len, num_heads, head_dim = q.shape
        num_kv_heads, _num_pages, page_size, _ = k_pages.shape
        max_pages = block_tables.shape[1]
        q_per_kv = num_heads // num_kv_heads

        bq = _choose_prefill_q_block(q_len, q_per_kv)
        num_q_blocks = (q_len + bq - 1) // bq
        padded_q_len = num_q_blocks * bq
        q_rows = q_per_kv * bq
        bq_mask = bq - 1

        grid = (num_seqs, num_kv_heads, num_q_blocks, max_pages)

        def kernel(
            block_tables_ref: Any,
            lengths_ref: Any,
            q_ref: Any,
            k_ref: Any,
            v_ref: Any,
            out_ref: Any,
            m_scratch: Any,
            l_scratch: Any,
            acc_scratch: Any,
        ) -> None:
            del block_tables_ref  # used only by the index_maps
            seq_index = pl.program_id(0)
            q_block_index = pl.program_id(2)
            page_index = pl.program_id(3)
            num_page_steps = pl.num_programs(3)

            @pl.when(page_index == 0)  # type: ignore[untyped-decorator]
            def _init() -> None:
                m_scratch[...] = jnp.full_like(m_scratch, _MASK_NEG)
                l_scratch[...] = jnp.zeros_like(l_scratch)
                acc_scratch[...] = jnp.zeros_like(acc_scratch)

            length = lengths_ref[seq_index]
            page_start = page_index * page_size
            q_block_start = q_block_index * bq
            last_q_idx = jnp.minimum(q_block_start + bq, q_len) - 1
            max_q_pos = (length - q_len) + last_q_idx
            min_q_pos = (length - q_len) + q_block_start
            min_k = jnp.maximum(min_q_pos - window + 1, 0) if window is not None else 0
            page_active = (
                (page_start + page_size > min_k) & (page_start <= max_q_pos) & (page_start < length)
                if window is not None
                else ((page_start <= max_q_pos) & (page_start < length))
            )

            # Skip pages outside the sliding window, after every query in this
            # block, or after the active context length.
            @pl.when(page_active)  # type: ignore[untyped-decorator]
            def _compute() -> None:
                q_mat = q_ref[...].reshape(q_rows, head_dim)
                k = k_ref[...].reshape(page_size, head_dim)
                v = v_ref[...].reshape(page_size, head_dim)

                scores = jax.lax.dot_general(
                    q_mat,
                    k,
                    (((1,), (1,)), ((), ())),  # contract head_dim
                    preferred_element_type=jnp.float32,
                )
                scores = scores * scale  # (q_rows, page_size)

                # Rows are laid out as (q_per_kv, bq) with power-of-two bq, so
                # bitwise AND recovers the intra-block query offset with no div.
                row_ids = jax.lax.broadcasted_iota(jnp.int32, (q_rows, page_size), 0)
                q_idx = q_block_start + (row_ids & bq_mask)
                q_pos = (length - q_len) + q_idx
                k_pos = page_start + jax.lax.broadcasted_iota(jnp.int32, (q_rows, page_size), 1)
                valid = (k_pos <= q_pos) & (q_idx < q_len)
                if window is not None:
                    valid = valid & (k_pos > q_pos - window)
                scores = jnp.where(valid, scores, _MASK_NEG)

                m_prev = m_scratch[...]  # (q_rows, 1)
                l_prev = l_scratch[...]  # (q_rows, 1)
                acc_prev = acc_scratch[...]  # (q_rows, head_dim)

                m_cur = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_cur)
                p = jnp.exp(scores - m_new)
                p = jnp.where(valid, p, 0.0)
                correction = jnp.exp(m_prev - m_new)
                l_new = correction * l_prev + jnp.sum(p, axis=-1, keepdims=True)
                acc_new = correction * acc_prev + jax.lax.dot_general(
                    p.astype(v.dtype),
                    v,
                    (((1,), (0,)), ((), ())),  # contract page_size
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

        # Clamp KV page coordinates to the last page visible to this query block
        # so Mosaic skips HBM DMA on upper-triangle and trailing padded pages.
        def _kv_index_map(
            s: Any, kv_h: Any, qb: Any, p: Any, bt: Any, ln: Any
        ) -> tuple[Any, Any, int, int]:
            last_q_idx = jnp.minimum((qb + 1) * bq, q_len) - 1
            max_q_pos = (ln[s] - q_len) + last_q_idx
            last_page = jnp.maximum(jnp.minimum(max_q_pos, ln[s] - 1), 0) // page_size
            if window is not None:
                min_q_pos = (ln[s] - q_len) + qb * bq
                first_page = jnp.maximum(min_q_pos - window + 1, 0) // page_size
                safe_p = jnp.clip(p, first_page, last_page)
            else:
                safe_p = jnp.minimum(p, last_page)
            return (kv_h, bt[s, safe_p], 0, 0)

        q_spec = pl.BlockSpec(
            (1, 1, 1, q_rows, head_dim), lambda s, kv_h, qb, p, bt, ln: (s, kv_h, qb, 0, 0)
        )
        out_spec = pl.BlockSpec(
            (1, 1, 1, q_rows, head_dim), lambda s, kv_h, qb, p, bt, ln: (s, kv_h, qb, 0, 0)
        )
        kv_block = (1, 1, page_size, head_dim)
        k_spec = pl.BlockSpec(kv_block, _kv_index_map)
        v_spec = pl.BlockSpec(kv_block, _kv_index_map)

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid,
            in_specs=[q_spec, k_spec, v_spec],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((q_rows, 1), jnp.float32),
                pltpu.VMEM((q_rows, 1), jnp.float32),
                pltpu.VMEM((q_rows, head_dim), jnp.float32),
            ],
        )

        q_pad = (
            jnp.pad(q, ((0, 0), (0, padded_q_len - q_len), (0, 0), (0, 0)))
            if padded_q_len > q_len
            else q
        )
        q5 = (
            q_pad.reshape(num_seqs, num_q_blocks, bq, num_kv_heads, q_per_kv, head_dim)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(num_seqs, num_kv_heads, num_q_blocks, q_rows, head_dim)
        )
        result: Array = pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct(q5.shape, q.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            ),
            interpret=interpret,
        )(block_tables, lengths, q5, k_pages, v_pages)
        out = (
            result.reshape(num_seqs, num_kv_heads, num_q_blocks, q_per_kv, bq, head_dim)
            .transpose(0, 2, 4, 1, 3, 5)
            .reshape(num_seqs, padded_q_len, num_heads, head_dim)
        )
        return out[:, :q_len, :, :] if padded_q_len > q_len else out

    def pallas_paged_prefill_attention(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Array:
        """Paged prefill / multi-query attention via a Pallas TPU kernel.

        Generalises the decode kernel to q_len >= 1 query tokens per sequence:
        the case for prefill (a chunk of new tokens) and speculative decode (a
        small candidate window). Each sequence's q_len queries occupy the last
        q_len absolute positions of its context and attend causally: query token
        t attends to keys at positions j <= (length - q_len + t). Separate from
        decode, matching RPA's specialized-per-workload compilation.

        Args:
            q: queries, `(num_seqs, q_len, num_heads, head_dim)`.
            k_pages: key cache pool, heads-first
                `(num_kv_heads, num_pages, page_size, head_dim)`.
            v_pages: value cache pool, same shape as `k_pages`.
            block_tables: `(num_seqs, max_pages)` int page table (see the decode kernel).
            lengths: `(num_seqs,)` int total context length per sequence,
                including the q_len query tokens themselves.
            scale: softmax scale. Defaults to `1/sqrt(head_dim)`.
            interpret: run in Pallas interpret mode on CPU (no TPU needed).

        Returns:
            Attention output, `(num_seqs, q_len, num_heads, head_dim)`, dtype of q.

        Raises:
            RuntimeError: if JAX is not installed.
            ValueError: on rank/shape mismatch or an unclean head grouping.
        """
        if not _JAX_AVAILABLE:
            raise RuntimeError(
                "JAX is not available; install the 'tpu' extra "
                "(uv sync --extra tpu) to use the Pallas paged attention kernel"
            )
        if q.ndim != 4:
            raise ValueError(
                f"q must be (num_seqs, q_len, num_heads, head_dim) for prefill; got rank {q.ndim}"
            )
        if k_pages.ndim != 4 or v_pages.shape != k_pages.shape:
            raise ValueError(
                "k_pages and v_pages must be heads-first (num_kv_heads, num_pages, "
                f"page_size, head_dim) and identical; got {k_pages.shape} and {v_pages.shape}"
            )
        num_seqs = q.shape[0]
        if block_tables.ndim != 2 or block_tables.shape[0] != num_seqs:
            raise ValueError(
                "block_tables must be (num_seqs, max_pages) matching q's num_seqs; "
                f"got {block_tables.shape} for num_seqs={num_seqs}"
            )
        if lengths.ndim != 1 or lengths.shape[0] != num_seqs:
            raise ValueError(
                f"lengths must be (num_seqs,); got {lengths.shape} for num_seqs={num_seqs}"
            )

        num_heads, head_dim = q.shape[2], q.shape[3]
        num_kv_heads = k_pages.shape[0]
        if num_kv_heads == 0 or num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be a positive multiple of num_kv_heads for "
                f"grouped-query attention; got {num_heads} query heads and "
                f"{num_kv_heads} kv heads"
            )
        if k_pages.shape[3] != head_dim:
            raise ValueError(f"head_dim mismatch: q has {head_dim}, k_pages has {k_pages.shape[3]}")

        if window is not None and window <= 0:
            raise ValueError(f"window must be a positive int when set; got {window}")

        effective_scale = scale if scale is not None else 1.0 / (head_dim**0.5)
        block_tables = block_tables.astype(jnp.int32)
        lengths = lengths.astype(jnp.int32)

        return _paged_prefill_launch(
            q,
            k_pages,
            v_pages,
            block_tables,
            lengths,
            scale=effective_scale,
            window=window,
            interpret=interpret,
        )

    def _paged_mixed_launch(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        q_lens: Array,
        *,
        scale: float,
        window: int | None = None,
        interpret: bool,
    ) -> Array:
        """Launch paged attention over a mixed prefill/decode batch.

        Each sequence has a runtime count of real query rows in `q_lens`. Row `t`
        of sequence `s` is real when `t < q_lens[s]`, occupies position
        `lengths[s] - q_lens[s] + t`, and attends causally. Padding rows finalize
        to exact zeros. Query heads share KV loads by KV head, and long query
        axes split into power-of-two tiles that skip inactive blocks and pages.
        """
        num_seqs, max_q_len, num_heads, head_dim = q.shape
        num_kv_heads, _num_pages, page_size, _ = k_pages.shape
        max_pages = block_tables.shape[1]
        q_per_kv = num_heads // num_kv_heads

        bq = _choose_prefill_q_block(max_q_len, q_per_kv)
        num_q_blocks = (max_q_len + bq - 1) // bq
        padded_q_len = num_q_blocks * bq
        q_rows = q_per_kv * bq
        bq_mask = bq - 1

        grid = (num_seqs, num_kv_heads, num_q_blocks, max_pages)

        def kernel(
            block_tables_ref: Any,
            lengths_ref: Any,
            q_lens_ref: Any,
            q_ref: Any,
            k_ref: Any,
            v_ref: Any,
            out_ref: Any,
            m_scratch: Any,
            l_scratch: Any,
            acc_scratch: Any,
        ) -> None:
            del block_tables_ref  # used only by the index_maps
            seq_index = pl.program_id(0)
            q_block_index = pl.program_id(2)
            page_index = pl.program_id(3)
            num_page_steps = pl.num_programs(3)

            @pl.when(page_index == 0)  # type: ignore[untyped-decorator]
            def _init() -> None:
                m_scratch[...] = jnp.full_like(m_scratch, _MASK_NEG)
                l_scratch[...] = jnp.zeros_like(l_scratch)
                acc_scratch[...] = jnp.zeros_like(acc_scratch)

            length = lengths_ref[seq_index]
            q_len_s = q_lens_ref[seq_index]
            page_start = page_index * page_size
            q_block_start = q_block_index * bq
            last_q_idx = jnp.minimum(q_block_start + bq, q_len_s) - 1
            max_q_pos = (length - q_len_s) + last_q_idx
            min_q_pos = (length - q_len_s) + q_block_start
            min_k = jnp.maximum(min_q_pos - window + 1, 0) if window is not None else 0
            page_active = (
                (q_block_start < q_len_s)
                & (page_start + page_size > min_k)
                & (page_start <= max_q_pos)
                & (page_start < length)
                if window is not None
                else ((q_block_start < q_len_s) & (page_start <= max_q_pos) & (page_start < length))
            )

            @pl.when(page_active)  # type: ignore[untyped-decorator]
            def _compute() -> None:
                q_mat = q_ref[...].reshape(q_rows, head_dim)
                k = k_ref[...].reshape(page_size, head_dim)
                v = v_ref[...].reshape(page_size, head_dim)

                scores = jax.lax.dot_general(
                    q_mat,
                    k,
                    (((1,), (1,)), ((), ())),  # contract head_dim
                    preferred_element_type=jnp.float32,
                )
                scores = scores * scale  # (q_rows, page_size)

                row_ids = jax.lax.broadcasted_iota(jnp.int32, (q_rows, page_size), 0)
                q_idx = q_block_start + (row_ids & bq_mask)
                q_pos = (length - q_len_s) + q_idx
                k_pos = page_start + jax.lax.broadcasted_iota(jnp.int32, (q_rows, page_size), 1)
                valid = (k_pos <= q_pos) & (q_idx < q_len_s)
                if window is not None:
                    valid = valid & (k_pos > q_pos - window)
                scores = jnp.where(valid, scores, _MASK_NEG)

                m_prev = m_scratch[...]  # (q_rows, 1)
                l_prev = l_scratch[...]  # (q_rows, 1)
                acc_prev = acc_scratch[...]  # (q_rows, head_dim)

                m_cur = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_cur)
                p = jnp.exp(scores - m_new)
                p = jnp.where(valid, p, 0.0)
                correction = jnp.exp(m_prev - m_new)
                l_new = correction * l_prev + jnp.sum(p, axis=-1, keepdims=True)
                acc_new = correction * acc_prev + jax.lax.dot_general(
                    p.astype(v.dtype),
                    v,
                    (((1,), (0,)), ((), ())),  # contract page_size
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

        def _kv_index_map(
            s: Any, kv_h: Any, qb: Any, p: Any, bt: Any, ln: Any, ql: Any
        ) -> tuple[Any, Any, int, int]:
            q_len_s = ql[s]
            active_block = qb * bq < q_len_s
            last_q_idx = jnp.minimum((qb + 1) * bq, q_len_s) - 1
            max_q_pos = (ln[s] - q_len_s) + last_q_idx
            last_page = jnp.where(
                active_block,
                jnp.maximum(jnp.minimum(max_q_pos, ln[s] - 1), 0) // page_size,
                0,
            )
            if window is not None:
                min_q_pos = (ln[s] - q_len_s) + qb * bq
                first_page = jnp.where(
                    active_block,
                    jnp.maximum(min_q_pos - window + 1, 0) // page_size,
                    0,
                )
                safe_p = jnp.clip(p, first_page, last_page)
            else:
                safe_p = jnp.minimum(p, last_page)
            return (kv_h, bt[s, safe_p], 0, 0)

        q_spec = pl.BlockSpec(
            (1, 1, 1, q_rows, head_dim), lambda s, kv_h, qb, p, bt, ln, ql: (s, kv_h, qb, 0, 0)
        )
        out_spec = pl.BlockSpec(
            (1, 1, 1, q_rows, head_dim), lambda s, kv_h, qb, p, bt, ln, ql: (s, kv_h, qb, 0, 0)
        )
        kv_block = (1, 1, page_size, head_dim)
        k_spec = pl.BlockSpec(kv_block, _kv_index_map)
        v_spec = pl.BlockSpec(kv_block, _kv_index_map)

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,  # block_tables, lengths, q_lens
            grid=grid,
            in_specs=[q_spec, k_spec, v_spec],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((q_rows, 1), jnp.float32),
                pltpu.VMEM((q_rows, 1), jnp.float32),
                pltpu.VMEM((q_rows, head_dim), jnp.float32),
            ],
        )

        q_pad = (
            jnp.pad(q, ((0, 0), (0, padded_q_len - max_q_len), (0, 0), (0, 0)))
            if padded_q_len > max_q_len
            else q
        )
        q5 = (
            q_pad.reshape(num_seqs, num_q_blocks, bq, num_kv_heads, q_per_kv, head_dim)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(num_seqs, num_kv_heads, num_q_blocks, q_rows, head_dim)
        )
        result: Array = pl.pallas_call(
            kernel,
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct(q5.shape, q.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            ),
            interpret=interpret,
        )(block_tables, lengths, q_lens, q5, k_pages, v_pages)
        out = (
            result.reshape(num_seqs, num_kv_heads, num_q_blocks, q_per_kv, bq, head_dim)
            .transpose(0, 2, 4, 1, 3, 5)
            .reshape(num_seqs, padded_q_len, num_heads, head_dim)
        )
        return out[:, :max_q_len, :, :] if padded_q_len > max_q_len else out

    def pallas_paged_mixed_attention(
        q: Array,
        k_pages: Array,
        v_pages: Array,
        block_tables: Array,
        lengths: Array,
        q_lens: Array,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Array:
        """Paged attention over a mixed prefill/decode batch, in one launch.

        Continuous batching schedules prefill chunks and single-token decode
        steps in the same iteration. The decode and prefill kernels above each
        serve one of those shapes, which would force the engine to split every
        step's batch into two launches. This kernel serves both at once, the
        distribution-aware case the Ragged Paged Attention design targets: the
        batch is ragged in the QUERY axis too, so per-sequence query counts ride
        next to the block table as scalar prefetch.

        Every sequence's queries are padded to the batch-wide max_q_len. Row t
        of sequence s is real only if t < q_lens[s]: a decode sequence has
        q_lens[s] == 1, a prefill chunk q_lens[s] > 1, and q_lens[s] == 0 marks
        an inactive batch slot. Real rows occupy the last q_lens[s] absolute
        positions of the context (row t sits at position
        lengths[s] - q_lens[s] + t) and attend causally, exactly as in the
        prefill kernel. Padding rows come back as exact zeros.

        Args:
            q: queries padded on the row axis,
                `(num_seqs, max_q_len, num_heads, head_dim)`; rows at or past
                `q_lens[s]` are ignored.
            k_pages: key cache pool, heads-first
                `(num_kv_heads, num_pages, page_size, head_dim)`.
            v_pages: value cache pool, same shape as `k_pages`.
            block_tables: `(num_seqs, max_pages)` int page table (see the decode
                kernel).
            lengths: `(num_seqs,)` int total context length per sequence,
                including that sequence's `q_lens[s]` query tokens.
            q_lens: `(num_seqs,)` int count of real query rows per sequence.
                Values must satisfy `0 <= q_lens[s] <= min(max_q_len, lengths[s])`.
                That is a caller contract: the values are runtime data (they may
                be traced), so it cannot be validated here.
            scale: softmax scale. Defaults to `1/sqrt(head_dim)`.
            interpret: run in Pallas interpret mode on CPU (no TPU needed).

        Returns:
            `(num_seqs, max_q_len, num_heads, head_dim)`, dtype of `q`; rows at
            or past `q_lens[s]` are exact zeros.

        Raises:
            RuntimeError: if JAX is not installed.
            ValueError: on rank/shape mismatch or an unclean head grouping.
        """
        if not _JAX_AVAILABLE:
            raise RuntimeError(
                "JAX is not available; install the 'tpu' extra "
                "(uv sync --extra tpu) to use the Pallas paged attention kernel"
            )
        if q.ndim != 4:
            raise ValueError(
                "q must be (num_seqs, max_q_len, num_heads, head_dim) for a mixed "
                f"batch; got rank {q.ndim}"
            )
        if k_pages.ndim != 4 or v_pages.shape != k_pages.shape:
            raise ValueError(
                "k_pages and v_pages must be heads-first (num_kv_heads, num_pages, "
                f"page_size, head_dim) and identical; got {k_pages.shape} and {v_pages.shape}"
            )
        num_seqs = q.shape[0]
        if block_tables.ndim != 2 or block_tables.shape[0] != num_seqs:
            raise ValueError(
                "block_tables must be (num_seqs, max_pages) matching q's num_seqs; "
                f"got {block_tables.shape} for num_seqs={num_seqs}"
            )
        if lengths.ndim != 1 or lengths.shape[0] != num_seqs:
            raise ValueError(
                f"lengths must be (num_seqs,); got {lengths.shape} for num_seqs={num_seqs}"
            )
        if q_lens.ndim != 1 or q_lens.shape[0] != num_seqs:
            raise ValueError(
                f"q_lens must be (num_seqs,); got {q_lens.shape} for num_seqs={num_seqs}"
            )

        num_heads, head_dim = q.shape[2], q.shape[3]
        num_kv_heads = k_pages.shape[0]
        if num_kv_heads == 0 or num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be a positive multiple of num_kv_heads for "
                f"grouped-query attention; got {num_heads} query heads and "
                f"{num_kv_heads} kv heads"
            )
        if k_pages.shape[3] != head_dim:
            raise ValueError(f"head_dim mismatch: q has {head_dim}, k_pages has {k_pages.shape[3]}")

        if window is not None and window <= 0:
            raise ValueError(f"window must be a positive int when set; got {window}")

        effective_scale = scale if scale is not None else 1.0 / (head_dim**0.5)
        block_tables = block_tables.astype(jnp.int32)
        lengths = lengths.astype(jnp.int32)
        q_lens = q_lens.astype(jnp.int32)

        return _paged_mixed_launch(
            q,
            k_pages,
            v_pages,
            block_tables,
            lengths,
            q_lens,
            scale=effective_scale,
            window=window,
            interpret=interpret,
        )

else:

    def pallas_paged_attention(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Any:
        """Fallback when JAX is absent: raise a clear error rather than crash on import.

        Keeps the import working without JAX; callers should gate on
        `supports_pallas_paged_attention()` first.
        """
        raise RuntimeError(
            "JAX is not available; install the 'tpu' extra "
            "(uv sync --extra tpu) to use the Pallas paged attention kernel"
        )

    def pallas_paged_prefill_attention(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Any:
        """Fallback when JAX is absent; gate on `supports_pallas_paged_attention()`."""
        raise RuntimeError(
            "JAX is not available; install the 'tpu' extra "
            "(uv sync --extra tpu) to use the Pallas paged attention kernel"
        )

    def pallas_paged_mixed_attention(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
        q_lens: Any,
        *,
        scale: float | None = None,
        window: int | None = None,
        interpret: bool = False,
    ) -> Any:
        """Fallback when JAX is absent; gate on `supports_pallas_paged_attention()`."""
        raise RuntimeError(
            "JAX is not available; install the 'tpu' extra "
            "(uv sync --extra tpu) to use the Pallas paged attention kernel"
        )
