"""Fused Triton CSR-paged FlashAttention for wide head dimensions (`head_dim > 256`).

FlashInfer and FlashAttention 2 support head dimensions up to 256, so models
with wider heads (such as Gemma 4 global layers with `head_dim = 512`) used to
materialize the entire KV cache and run PyTorch SDPA. This module reads K and V
directly from `BlockPool` through the same CSR page index `(indptr, indices,
last_page_len)` that FlashInfer uses, with zero host syncs:

- `wide_head_paged_decode_triton`: 2-stage Split-KV decode kernel (`NUM_SPLITS`
  splits per `(request, kv_head)`), computing QK and PV via Tensor Core
  `tl.dot` over split `HEAD_DIM // 2` halves so registers do not spill.
- `wide_head_paged_prefill_triton`: paged FlashAttention-2 prefill kernel over
  `qo_indptr` and CSR pages, supporting causal masking, chunked prefill
  (`q_len < k_len`), and optional sliding windows.

Both kernels are CUDA-graph capturable when called with `StaticStep` buffers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mini_infer.device import is_cuda_device

if TYPE_CHECKING:
    from mini_infer.cache.paged_kv_cache import PagedKVCache

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / CPU installs without triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


_WIDE_HEAD_DISABLED_FOR_BENCH = False
_NUM_DECODE_SPLITS = 16
_PREFILL_BLOCK_M = 16


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def supports_wide_head_attention(
    device: torch.device | str, head_dim: int, block_size: int
) -> bool:
    """Return True when the Triton wide-head paged attention kernel can run."""
    if _WIDE_HEAD_DISABLED_FOR_BENCH or not _TRITON_AVAILABLE:
        return False
    if not is_cuda_device(device):
        return False
    return (
        head_dim > 256
        and _is_power_of_two(head_dim)
        and block_size >= 16
        and _is_power_of_two(block_size)
    )


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _wide_head_paged_decode_splitk_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        indptr_ptr,
        indices_ptr,
        last_page_len_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        stride_q_b,
        stride_q_h,
        stride_q_d,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_kv_d,
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_mo_d,
        stride_ml_b,
        stride_ml_h,
        stride_ml_s,
        SCALE,
        WINDOW,
        GROUP: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        D_HALF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ) -> None:
        """Stage 1 Split-KV decode: one program per `(req, kv_head, split)`."""
        req = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2)

        page_start = tl.load(indptr_ptr + req)
        page_end = tl.load(indptr_ptr + req + 1)
        num_pages = page_end - page_start
        last_len = tl.load(last_page_len_ptr + req)
        seq_len = (num_pages - 1) * PAGE_SIZE + last_len

        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(p_start + pages_per_split, num_pages)

        offs_g = tl.arange(0, GROUP_PAD)
        g_mask = offs_g < GROUP
        offs_d = tl.arange(0, D_HALF)
        q_heads = kv_h * GROUP + offs_g

        if p_start >= num_pages or num_pages <= 0:
            tl.store(
                mid_lse_ptr + req * stride_ml_b + q_heads * stride_ml_h + split_id * stride_ml_s,
                tl.full((GROUP_PAD,), -float("inf"), dtype=tl.float32),
                mask=g_mask,
            )
            return

        q_base = req * stride_q_b + q_heads[:, None] * stride_q_h
        q0 = tl.load(Q_ptr + q_base + offs_d[None, :] * stride_q_d, mask=g_mask[:, None], other=0.0)
        q1 = tl.load(
            Q_ptr + q_base + (D_HALF + offs_d[None, :]) * stride_q_d,
            mask=g_mask[:, None],
            other=0.0,
        )

        m_i = tl.full((GROUP_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((GROUP_PAD,), dtype=tl.float32)
        acc0 = tl.zeros((GROUP_PAD, D_HALF), dtype=tl.float32)
        acc1 = tl.zeros((GROUP_PAD, D_HALF), dtype=tl.float32)
        offs_p = tl.arange(0, PAGE_SIZE)

        for p in range(p_start, p_end):
            blk_id = tl.load(indices_ptr + page_start + p).to(tl.int64)
            valid_tokens = tl.where(p == num_pages - 1, last_len, PAGE_SIZE)
            tok_mask = offs_p < valid_tokens
            if WINDOW > 0:
                k_pos = p * PAGE_SIZE + offs_p
                tok_mask = tok_mask & (k_pos >= seq_len - WINDOW)

            kv_base = blk_id * stride_kv_blk + offs_p[:, None] * stride_kv_pos + kv_h * stride_kv_h
            k0 = tl.load(
                K_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                mask=tok_mask[:, None],
                other=0.0,
            )
            k1 = tl.load(
                K_pool_ptr + kv_base + (D_HALF + offs_d[None, :]) * stride_kv_d,
                mask=tok_mask[:, None],
                other=0.0,
            )
            s = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * SCALE
            s = tl.where(tok_mask[None, :], s, -float("inf"))

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            valid_row = m_new > -1e30
            alpha = tl.where(valid_row, tl.exp(m_i - m_new), 0.0)
            p_mat = tl.where(valid_row[:, None], tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_mat, axis=1)

            v0 = tl.load(
                V_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                mask=tok_mask[:, None],
                other=0.0,
            )
            v1 = tl.load(
                V_pool_ptr + kv_base + (D_HALF + offs_d[None, :]) * stride_kv_d,
                mask=tok_mask[:, None],
                other=0.0,
            )
            p_cast = p_mat.to(q0.dtype)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, v0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, v1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        mo_base = req * stride_mo_b + q_heads[:, None] * stride_mo_h + split_id * stride_mo_s
        tl.store(
            mid_out_ptr + mo_base + offs_d[None, :] * stride_mo_d,
            acc0 * inv_l[:, None],
            mask=g_mask[:, None],
        )
        tl.store(
            mid_out_ptr + mo_base + (D_HALF + offs_d[None, :]) * stride_mo_d,
            acc1 * inv_l[:, None],
            mask=g_mask[:, None],
        )
        tl.store(
            mid_lse_ptr + req * stride_ml_b + q_heads * stride_ml_h + split_id * stride_ml_s,
            lse,
            mask=g_mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _wide_head_reduce_kernel(  # type: ignore[no-untyped-def]
        mid_out_ptr,
        mid_lse_ptr,
        Out_ptr,
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_mo_d,
        stride_ml_b,
        stride_ml_h,
        stride_ml_s,
        stride_o_b,
        stride_o_h,
        stride_o_d,
        D_HALF: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ) -> None:
        """Stage 2 Split-KV reduction across splits for one `(req, q_head)`."""
        req = tl.program_id(0).to(tl.int64)
        q_h = tl.program_id(1).to(tl.int64)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, D_HALF)

        lse = tl.load(mid_lse_ptr + req * stride_ml_b + q_h * stride_ml_h + offs_s * stride_ml_s)
        max_lse = tl.max(lse, axis=0)
        valid_any = max_lse > -1e30
        weights = tl.where(valid_any, tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(weights, axis=0)
        norm_w = tl.where(denom > 0.0, weights / denom, 0.0)

        mo_base = req * stride_mo_b + q_h * stride_mo_h + offs_s[:, None] * stride_mo_s
        o0 = tl.sum(
            norm_w[:, None] * tl.load(mid_out_ptr + mo_base + offs_d[None, :] * stride_mo_d),
            axis=0,
        )
        o1 = tl.sum(
            norm_w[:, None]
            * tl.load(mid_out_ptr + mo_base + (D_HALF + offs_d[None, :]) * stride_mo_d),
            axis=0,
        )
        out_base = req * stride_o_b + q_h * stride_o_h
        tl.store(Out_ptr + out_base + offs_d * stride_o_d, o0.to(Out_ptr.dtype.element_ty))
        tl.store(
            Out_ptr + out_base + (D_HALF + offs_d) * stride_o_d,
            o1.to(Out_ptr.dtype.element_ty),
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _wide_head_paged_prefill_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        qo_indptr_ptr,
        indptr_ptr,
        indices_ptr,
        last_page_len_ptr,
        Out_ptr,
        stride_q_t,
        stride_q_h,
        stride_q_d,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_kv_d,
        stride_o_t,
        stride_o_h,
        stride_o_d,
        SCALE,
        WINDOW,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        D_HALF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
    ) -> None:
        """Paged FlashAttention-2 prefill kernel for wide heads (`head_dim = 2 * D_HALF`)."""
        req = tl.program_id(0).to(tl.int64)
        q_tile = tl.program_id(1)
        q_h = tl.program_id(2).to(tl.int64)
        kv_h = q_h // GROUP

        q_start = tl.load(qo_indptr_ptr + req)
        q_end = tl.load(qo_indptr_ptr + req + 1)
        q_len = q_end - q_start
        m_start = q_tile * BLOCK_M
        if m_start >= q_len:
            return

        page_start = tl.load(indptr_ptr + req)
        page_end = tl.load(indptr_ptr + req + 1)
        num_pages = page_end - page_start
        last_len = tl.load(last_page_len_ptr + req)
        k_len = (num_pages - 1) * PAGE_SIZE + last_len
        q_offset = k_len - q_len

        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < q_len
        q_abs = q_offset + offs_m
        offs_d = tl.arange(0, D_HALF)
        offs_p = tl.arange(0, PAGE_SIZE)

        q_base = (q_start + offs_m[:, None]) * stride_q_t + q_h * stride_q_h
        q0 = tl.load(Q_ptr + q_base + offs_d[None, :] * stride_q_d, mask=m_mask[:, None], other=0.0)
        q1 = tl.load(
            Q_ptr + q_base + (D_HALF + offs_d[None, :]) * stride_q_d,
            mask=m_mask[:, None],
            other=0.0,
        )

        max_q_abs = q_offset + tl.minimum(m_start + BLOCK_M, q_len) - 1
        end_page = tl.minimum(num_pages, (max_q_abs // PAGE_SIZE) + 1)
        if WINDOW > 0:
            min_k = q_offset + m_start - WINDOW + 1
            start_page = tl.maximum(0, min_k // PAGE_SIZE)
        else:
            start_page = 0

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)

        for p in range(start_page, end_page):
            blk_id = tl.load(indices_ptr + page_start + p).to(tl.int64)
            k_pos = p * PAGE_SIZE + offs_p
            valid_k = k_pos < k_len
            mask_qk = m_mask[:, None] & valid_k[None, :] & (k_pos[None, :] <= q_abs[:, None])
            if WINDOW > 0:
                mask_qk = mask_qk & (k_pos[None, :] >= q_abs[:, None] - WINDOW + 1)

            kv_base = blk_id * stride_kv_blk + offs_p[:, None] * stride_kv_pos + kv_h * stride_kv_h
            k0 = tl.load(
                K_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                mask=valid_k[:, None],
                other=0.0,
            )
            k1 = tl.load(
                K_pool_ptr + kv_base + (D_HALF + offs_d[None, :]) * stride_kv_d,
                mask=valid_k[:, None],
                other=0.0,
            )
            s = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * SCALE
            s = tl.where(mask_qk, s, -float("inf"))

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            valid_row = m_new > -1e30
            alpha = tl.where(valid_row, tl.exp(m_i - m_new), 0.0)
            p_mat = tl.where(valid_row[:, None], tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_mat, axis=1)

            v0 = tl.load(
                V_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                mask=valid_k[:, None],
                other=0.0,
            )
            v1 = tl.load(
                V_pool_ptr + kv_base + (D_HALF + offs_d[None, :]) * stride_kv_d,
                mask=valid_k[:, None],
                other=0.0,
            )
            p_cast = p_mat.to(q0.dtype)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, v0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, v1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_base = (q_start + offs_m[:, None]) * stride_o_t + q_h * stride_o_h
        tl.store(
            Out_ptr + out_base + offs_d[None, :] * stride_o_d,
            (acc0 * inv_l[:, None]).to(Out_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )
        tl.store(
            Out_ptr + out_base + (D_HALF + offs_d[None, :]) * stride_o_d,
            (acc1 * inv_l[:, None]).to(Out_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )


def wide_head_paged_attention_forward(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    window: int | None = None,
) -> torch.Tensor:
    """Fused Triton paged attention for wide head dimensions (`head_dim > 256`).

    Reads directly from `cache._pool.storage_for_layer(layer_idx)` through the
    cache's CSR page index with zero host syncs.
    """
    device = q.device
    total_q, num_q_heads, head_dim = q.shape
    k_pool, v_pool = cache._pool.storage_for_layer(layer_idx)
    page_size = k_pool.shape[1]
    num_kv_heads = k_pool.shape[2]
    group = num_q_heads // num_kv_heads
    d_half = head_dim // 2
    win_val = int(window) if window is not None else 0

    indptr, indices, last_page_len = cache.page_index(device)
    step = cache.static_step
    num_reqs = step.slots if step is not None else (cu_seqlens_q.shape[0] - 1)
    q_c = q.contiguous()
    out = torch.empty_like(q_c)

    if total_q == num_reqs:
        # Pure decode step (1 token per slot): 2-stage Split-KV kernel.
        num_splits = _NUM_DECODE_SPLITS
        group_pad = max(16, _next_power_of_two(group))
        mid_out = torch.empty(
            (num_reqs, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=device
        )
        mid_lse = torch.empty(
            (num_reqs, num_q_heads, num_splits), dtype=torch.float32, device=device
        )
        _wide_head_paged_decode_splitk_kernel[(num_reqs, num_kv_heads, num_splits)](
            q_c,
            k_pool,
            v_pool,
            indptr,
            indices,
            last_page_len,
            mid_out,
            mid_lse,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            k_pool.stride(3),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_out.stride(3),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            softmax_scale,
            win_val,
            GROUP=group,
            GROUP_PAD=group_pad,
            D_HALF=d_half,
            PAGE_SIZE=page_size,
            NUM_SPLITS=num_splits,
            num_warps=8,
        )
        _wide_head_reduce_kernel[(num_reqs, num_q_heads)](
            mid_out,
            mid_lse,
            out,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_out.stride(3),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            D_HALF=d_half,
            NUM_SPLITS=num_splits,
        )
        return out

    # Prefill or mixed step: paged FlashAttention-2 directly over CSR pages.
    if step is not None:
        qo_indptr = step.qo_indptr
        max_q_len = step.rows
    else:
        cu_list = cache.cu_seqlens_q_list(cu_seqlens_q)
        max_q_len = max((cu_list[i + 1] - cu_list[i] for i in range(num_reqs)), default=0)
        qo_indptr = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
    if max_q_len == 0:
        return out

    num_q_tiles = triton.cdiv(max_q_len, _PREFILL_BLOCK_M)
    _wide_head_paged_prefill_kernel[(num_reqs, num_q_tiles, num_q_heads)](
        q_c,
        k_pool,
        v_pool,
        qo_indptr,
        indptr,
        indices,
        last_page_len,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        softmax_scale,
        win_val,
        GROUP=group,
        BLOCK_M=_PREFILL_BLOCK_M,
        D_HALF=d_half,
        PAGE_SIZE=page_size,
        num_warps=8,
    )
    return out
