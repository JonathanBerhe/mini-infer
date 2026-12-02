"""Fused Triton helpers for Mamba-2 SSD chunked prefill (`ssd_chunked`).

Two kernels remove the dominant memory and launch bottlenecks of `ssd_chunked`:
1. `_ssd_decay_matrix_kernel` builds the lower-triangular intra-chunk decay
   matrix directly from `log_decay` in one allocation using float64 cumulative
   sums, replacing `_segment_sum`'s five 5D float32 temporaries.
2. `_ssd_chunk_state_scan_kernel` runs the cross-chunk state recurrence in one
   launch, replacing the Python `for chunk in range(n_chunks)` loop and stack.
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


def supports_mamba2_prefill_kernel(device: torch.device | str, chunk_size: int) -> bool:
    """Return True when the Triton SSD prefill helpers can run on `device`."""
    if not (_TRITON_AVAILABLE and is_cuda_device(device)):
        return False
    return chunk_size >= 16 and (chunk_size & (chunk_size - 1)) == 0


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _ssd_decay_matrix_kernel(  # type: ignore[no-untyped-def]
        Log_decay_ptr,
        Out_ptr,
        CHUNK: tl.constexpr,
    ) -> None:
        """Build `exp(sum(log_decay[s+1 : l+1]))` for `l >= s` else `0.0`."""
        pid = tl.program_id(0)
        offs = tl.arange(0, CHUNK)
        ld = tl.load(Log_decay_ptr + pid * CHUNK + offs).to(tl.float64)
        g_cum = tl.cumsum(ld, axis=0)
        diff = (g_cum[:, None] - g_cum[None, :]).to(tl.float32)
        mask = offs[:, None] >= offs[None, :]
        val = tl.where(mask, tl.exp(tl.where(mask, diff, -1.0e9)), 0.0)
        out_ptrs = Out_ptr + pid * CHUNK * CHUNK + offs[:, None] * CHUNK + offs[None, :]
        tl.store(out_ptrs, val)

    @triton.jit  # type: ignore[untyped-decorator]
    def _ssd_chunk_state_scan_kernel(  # type: ignore[no-untyped-def]
        Chunk_states_ptr,
        Chunk_decay_ptr,
        Init_state_ptr,
        Start_states_ptr,
        Final_state_ptr,
        num_chunks,
        state_elems,
        HAS_INIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Scan chunk states `(BH, C, P*N)` into `start_states` and `final_state`."""
        pid_bh = tl.program_id(0)
        pid_e = tl.program_id(1)
        offs = pid_e * BLOCK + tl.arange(0, BLOCK)
        mask = offs < state_elems

        if HAS_INIT:
            state = tl.load(Init_state_ptr + pid_bh * state_elems + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        else:
            state = tl.zeros([BLOCK], dtype=tl.float32)

        bh_c_base = pid_bh * num_chunks
        bh_s_base = pid_bh * num_chunks * state_elems

        for c in range(0, num_chunks):
            tl.store(
                Start_states_ptr + bh_s_base + c * state_elems + offs,
                state,
                mask=mask,
            )
            decay = tl.load(Chunk_decay_ptr + bh_c_base + c)
            cs = tl.load(
                Chunk_states_ptr + bh_s_base + c * state_elems + offs, mask=mask, other=0.0
            )
            state = state * decay + cs

        tl.store(Final_state_ptr + pid_bh * state_elems + offs, state, mask=mask)


def ssd_decay_matrix_triton(log_decay: torch.Tensor) -> torch.Tensor:
    """Compute `(B, H, C, L, L)` lower-triangular decay matrix in one Triton launch."""
    assert _TRITON_AVAILABLE
    *prefix, chunk_size = log_decay.shape
    total_chunks = 1
    for dim in prefix:
        total_chunks *= dim
    ld_c = log_decay.contiguous().view(total_chunks, chunk_size)
    out = torch.empty(
        (total_chunks, chunk_size, chunk_size), dtype=torch.float32, device=ld_c.device
    )
    _ssd_decay_matrix_kernel[(total_chunks,)](ld_c, out, CHUNK=chunk_size, num_warps=4)
    return out.view(*prefix, chunk_size, chunk_size)


def ssd_chunk_state_scan_triton(
    chunk_states: torch.Tensor,
    chunk_decay: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan `(B, H, C, P, N)` chunk states into `(start_states, final_state)`."""
    assert _TRITON_AVAILABLE
    batch, heads, n_chunks, head_dim, state_size = chunk_states.shape
    bh = batch * heads
    state_elems = head_dim * state_size
    cs_c = chunk_states.contiguous().view(bh, n_chunks, state_elems)
    cd_c = chunk_decay.contiguous().view(bh, n_chunks)
    start_states = torch.empty_like(cs_c)
    final_state = torch.empty((bh, state_elems), dtype=torch.float32, device=cs_c.device)
    has_init = initial_state is not None
    init_c = (
        initial_state.float().contiguous().view(bh, state_elems)
        if initial_state is not None
        else final_state
    )
    block = 256
    grid = (bh, triton.cdiv(state_elems, block))
    _ssd_chunk_state_scan_kernel[grid](
        cs_c,
        cd_c,
        init_c,
        start_states,
        final_state,
        n_chunks,
        state_elems,
        HAS_INIT=has_init,
        BLOCK=block,
        num_warps=4,
    )
    return (
        start_states.view(batch, heads, n_chunks, head_dim, state_size),
        final_state.view(batch, heads, head_dim, state_size),
    )
