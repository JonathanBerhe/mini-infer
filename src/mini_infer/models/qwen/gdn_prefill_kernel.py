"""Fused Triton chunk-recurrence kernel for Gated DeltaNet prefill (`gdn_chunkwise`).

The sequential state hand-off across chunks in `gdn_chunkwise` ran a Python loop
with 11 small kernel launches per chunk and wrote the `(K, V)` state matrix back
to HBM on every chunk. This kernel runs all chunks for one `(batch, head, v_tile)`
in a single launch, keeps the `(K, BLOCK_V)` state tile in registers across the
entire sequence, and uses tensor-core `tl.dot` on half-precision inputs.
"""

from __future__ import annotations

import torch

from mini_infer.device import is_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # non-CUDA environments
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


def supports_gdn_prefill_kernel(
    device: torch.device | str,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
) -> bool:
    """Return True when the Triton chunk-recurrence kernel can serve these shapes."""
    if not (_TRITON_AVAILABLE and is_cuda_device(device)):
        return False
    return (
        chunk_size >= 16
        and (chunk_size & (chunk_size - 1)) == 0
        and dim_k >= 16
        and (dim_k & (dim_k - 1)) == 0
        and dim_v >= 16
    )


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _gdn_chunk_recurrence_kernel(  # type: ignore[no-untyped-def]
        W_ptr,
        U_ptr,
        Q_dec_ptr,
        Attn_ptr,
        K_end_ptr,
        End_decay_ptr,
        State_ptr,
        Out_ptr,
        num_chunks,
        DIM_V,
        CHUNK: tl.constexpr,
        DIM_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_HALF: tl.constexpr,
    ) -> None:
        """One program per `(batch * head, v_tile)` running all chunks in registers."""
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        offs_c = tl.arange(0, CHUNK)
        offs_k = tl.arange(0, DIM_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = offs_v < DIM_V

        state_base = pid_bh * DIM_K * DIM_V
        state_ptrs = State_ptr + state_base + offs_k[:, None] * DIM_V + offs_v[None, :]
        state = tl.load(state_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)

        ck_stride = CHUNK * DIM_K
        cv_stride = CHUNK * DIM_V
        cc_stride = CHUNK * CHUNK
        bh_ck_base = pid_bh * num_chunks * ck_stride
        bh_cv_base = pid_bh * num_chunks * cv_stride
        bh_cc_base = pid_bh * num_chunks * cc_stride
        bh_d_base = pid_bh * num_chunks

        for n in range(0, num_chunks):
            w_ptrs = W_ptr + bh_ck_base + n * ck_stride + offs_c[:, None] * DIM_K + offs_k[None, :]
            u_ptrs = U_ptr + bh_cv_base + n * cv_stride + offs_c[:, None] * DIM_V + offs_v[None, :]
            w_n = tl.load(w_ptrs)
            u_n = tl.load(u_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)

            if USE_HALF:
                state_half = state.to(w_n.dtype)
                v_adj = u_n - tl.dot(w_n, state_half, out_dtype=tl.float32)
            else:
                v_adj = u_n - tl.dot(w_n, state, input_precision="ieee", out_dtype=tl.float32)

            q_ptrs = (
                Q_dec_ptr + bh_ck_base + n * ck_stride + offs_c[:, None] * DIM_K + offs_k[None, :]
            )
            a_ptrs = (
                Attn_ptr + bh_cc_base + n * cc_stride + offs_c[:, None] * CHUNK + offs_c[None, :]
            )
            q_n = tl.load(q_ptrs)
            a_n = tl.load(a_ptrs)

            if USE_HALF:
                v_adj_half = v_adj.to(w_n.dtype)
                o_n = tl.dot(q_n, state_half, out_dtype=tl.float32) + tl.dot(
                    a_n, v_adj_half, out_dtype=tl.float32
                )
            else:
                o_n = tl.dot(q_n, state, input_precision="ieee", out_dtype=tl.float32) + tl.dot(
                    a_n, v_adj, input_precision="ieee", out_dtype=tl.float32
                )

            o_ptrs = (
                Out_ptr + bh_cv_base + n * cv_stride + offs_c[:, None] * DIM_V + offs_v[None, :]
            )
            tl.store(o_ptrs, o_n.to(Out_ptr.dtype.element_ty), mask=v_mask[None, :])

            k_ptrs = (
                K_end_ptr + bh_ck_base + n * ck_stride + offs_c[:, None] * DIM_K + offs_k[None, :]
            )
            k_n = tl.load(k_ptrs)
            decay_n = tl.load(End_decay_ptr + bh_d_base + n)

            if USE_HALF:
                state = state * decay_n + tl.dot(tl.trans(k_n), v_adj_half, out_dtype=tl.float32)
            else:
                state = state * decay_n + tl.dot(
                    tl.trans(k_n), v_adj, input_precision="ieee", out_dtype=tl.float32
                )

        tl.store(state_ptrs, state, mask=v_mask[None, :])


def gdn_chunk_recurrence_triton(
    w: torch.Tensor,
    u: torch.Tensor,
    q_decayed: torch.Tensor,
    attn: torch.Tensor,
    k_to_end: torch.Tensor,
    end_decay: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the cross-chunk GDN recurrence in one Triton kernel launch.

    Args:
        w, q_decayed, k_to_end: `(batch, heads, chunks, chunk, dim_k)` contiguous.
        u: `(batch, heads, chunks, chunk, dim_v)` contiguous.
        attn: `(batch, heads, chunks, chunk, chunk)` contiguous.
        end_decay: `(batch, heads, chunks)` fp32 contiguous.
        state: `(batch, heads, dim_k, dim_v)` fp32 contiguous, updated in place.

    Returns:
        `(out, state)` where `out` has the same shape and dtype as `u`.
    """
    assert _TRITON_AVAILABLE
    batch, num_heads, num_chunks, chunk_size, dim_k = w.shape
    dim_v = u.shape[-1]
    bh = batch * num_heads
    use_half = w.dtype in (torch.bfloat16, torch.float16)

    w_c = w.contiguous().view(bh, num_chunks, chunk_size, dim_k)
    u_c = u.contiguous().view(bh, num_chunks, chunk_size, dim_v)
    q_c = q_decayed.contiguous().view(bh, num_chunks, chunk_size, dim_k)
    a_c = attn.contiguous().view(bh, num_chunks, chunk_size, chunk_size)
    k_c = k_to_end.contiguous().view(bh, num_chunks, chunk_size, dim_k)
    d_c = end_decay.contiguous().view(bh, num_chunks)
    state_c = state.contiguous().view(bh, dim_k, dim_v)
    out = torch.empty_like(u_c)

    block_v = 32 if dim_v >= 32 else 16
    grid = (bh, triton.cdiv(dim_v, block_v))
    _gdn_chunk_recurrence_kernel[grid](
        w_c,
        u_c,
        q_c,
        a_c,
        k_c,
        d_c,
        state_c,
        out,
        num_chunks,
        dim_v,
        CHUNK=chunk_size,
        DIM_K=dim_k,
        BLOCK_V=block_v,
        USE_HALF=use_half,
        num_warps=4,
    )
    return out.view(batch, num_heads, num_chunks, chunk_size, dim_v), state_c.view(
        batch, num_heads, dim_k, dim_v
    )
