"""Fused Triton sparse attention prefill kernel for DeepSeek Sparse Attention (DSA).

Used by GLM-5.2/5.3 (`cache/mla_attention.py`) and Kimi K3.1 Pro
(`models/kimi_linear/kimi_linear.py`). Instead of computing a dense
`(q_len, num_heads, k_len)` score matrix and masking out unselected keys,
each Triton program handles one `(q_pos, head)` and gathers only the
`topk` keys selected by the Lightning Indexer with online fp32 softmax.

Handles symmetric (`qk_dim == v_dim`, GLM) and asymmetric (`qk_dim != v_dim`,
Kimi K3.1 Pro) head dimensions with zero score-matrix memory allocation.
"""

from __future__ import annotations

import torch

from mini_infer.device import is_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / CPU installs without triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


_DSA_SPARSE_DISABLED_FOR_BENCH = False
_BLOCK_K = 64


def _next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def supports_dsa_sparse_kernel(device: torch.device | str) -> bool:
    """Return True when the Triton DSA sparse prefill kernel can run."""
    if _DSA_SPARSE_DISABLED_FOR_BENCH or not _TRITON_AVAILABLE:
        return False
    return is_cuda_device(device)


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _dsa_sparse_prefill_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        TopIdx_ptr,
        TopValid_ptr,
        Out_ptr,
        q_offset,
        topk,
        k_len,
        qk_dim,
        v_dim,
        stride_q_t,
        stride_q_h,
        stride_q_d,
        stride_k_t,
        stride_k_h,
        stride_k_d,
        stride_v_t,
        stride_v_h,
        stride_v_d,
        stride_ti_q,
        stride_ti_k,
        stride_tv_q,
        stride_tv_k,
        stride_o_t,
        stride_o_h,
        stride_o_d,
        SCALE,
        HAS_VALID: tl.constexpr,
        QK_PAD: tl.constexpr,
        V_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """One program per `(q_pos, head)`: gather and attend over `topk` keys."""
        q_pos = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)

        offs_qk = tl.arange(0, QK_PAD)
        qk_mask = offs_qk < qk_dim
        offs_v = tl.arange(0, V_PAD)
        v_mask = offs_v < v_dim
        offs_k = tl.arange(0, BLOCK_K)

        q_vec = tl.load(
            Q_ptr + q_pos * stride_q_t + head * stride_q_h + offs_qk * stride_q_d,
            mask=qk_mask,
            other=0.0,
        ).to(tl.float32)

        q_abs = q_offset + q_pos
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((V_PAD,), dtype=tl.float32)

        for ks in range(0, topk, BLOCK_K):
            k_slots = ks + offs_k
            in_bounds = k_slots < topk
            k_ids = tl.load(
                TopIdx_ptr + q_pos * stride_ti_q + k_slots * stride_ti_k,
                mask=in_bounds,
                other=0,
            ).to(tl.int64)
            if HAS_VALID:
                v_flag = tl.load(
                    TopValid_ptr + q_pos * stride_tv_q + k_slots * stride_tv_k,
                    mask=in_bounds,
                    other=0,
                )
                valid = in_bounds & (v_flag != 0) & (k_ids >= 0) & (k_ids < k_len)
            else:
                valid = in_bounds & (k_ids >= 0) & (k_ids <= q_abs) & (k_ids < k_len)

            k_ids_safe = tl.where(valid, k_ids, 0)
            k_blk = tl.load(
                K_ptr
                + k_ids_safe[:, None] * stride_k_t
                + head * stride_k_h
                + offs_qk[None, :] * stride_k_d,
                mask=valid[:, None] & qk_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * SCALE
            scores = tl.where(valid, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            has_valid = m_new > -1e30
            alpha = tl.where(has_valid, tl.exp(m_i - m_new), 0.0)
            p = tl.where(has_valid, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_blk = tl.load(
                V_ptr
                + k_ids_safe[:, None] * stride_v_t
                + head * stride_v_h
                + offs_v[None, :] * stride_v_d,
                mask=valid[:, None] & v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_vec = (acc * inv_l).to(Out_ptr.dtype.element_ty)
        tl.store(
            Out_ptr + q_pos * stride_o_t + head * stride_o_h + offs_v * stride_o_d,
            out_vec,
            mask=v_mask,
        )


def dsa_sparse_prefill_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    top_idx: torch.Tensor,
    top_valid: torch.Tensor | None,
    softmax_scale: float,
) -> torch.Tensor:
    """Run fused Triton sparse DSA attention for one request.

    Args:
        q: `(q_len, num_heads, qk_dim)`
        k: `(k_len, num_heads, qk_dim)`
        v: `(k_len, num_heads, v_dim)`
        top_idx: `(q_len, topk)` int64 or int32 key indices into `[0, k_len)`.
        top_valid: optional `(q_len, topk)` bool mask. When None, applies
            causal masking `k_idx <= (k_len - q_len) + q_pos`.
        softmax_scale: attention logit scale.

    Returns:
        `(q_len, num_heads, v_dim)` in `q.dtype`.
    """
    q_len, num_heads, qk_dim = q.shape
    k_len = k.shape[0]
    v_dim = v.shape[2]
    topk = top_idx.shape[1]
    out = torch.empty((q_len, num_heads, v_dim), dtype=q.dtype, device=q.device)
    if q_len == 0:
        return out

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    ti_c = top_idx.contiguous()
    has_valid = top_valid is not None
    tv_c = top_valid.to(torch.int8).contiguous() if top_valid is not None else ti_c
    q_offset = k_len - q_len

    _dsa_sparse_prefill_kernel[(q_len, num_heads)](
        q_c,
        k_c,
        v_c,
        ti_c,
        tv_c,
        out,
        q_offset,
        topk,
        k_len,
        qk_dim,
        v_dim,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        ti_c.stride(0),
        ti_c.stride(1),
        tv_c.stride(0),
        tv_c.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        softmax_scale,
        HAS_VALID=has_valid,
        QK_PAD=_next_power_of_two(qk_dim),
        V_PAD=_next_power_of_two(v_dim),
        BLOCK_K=_BLOCK_K,
    )
    return out
