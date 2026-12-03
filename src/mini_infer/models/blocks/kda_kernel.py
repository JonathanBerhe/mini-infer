"""Fused Triton kernels for Kimi Delta Attention (KDA) decode and prefill.

Two paths live here, both CUDA-only and validated against the pure PyTorch
reference in `blocks/kda.py`:

1. `kda_decode_step_triton`: one decode step in three Triton launches
   (fused 3-stream short causal conv + tiled per-channel gated delta rule +
   fp32 sigmoid-gated RMSNorm). Updates all conv and recurrent states in
   place with zero host syncs so `DecodeCudaGraph` can capture it.
2. `kda_chunkwise_triton`: replaces the Python loops in `kda_chunkwise` with
   one fused Triton intra-chunk Gram/attention kernel, one batched
   `solve_triangular`, and one fused Triton inter-chunk state scan.
"""

from __future__ import annotations

import torch
from torch.nn import functional

from mini_infer.device import is_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / CPU installs without triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


_KERNEL_DISABLED_FOR_BENCH = False
_CONV_BLOCK = 256
_INTRA_BC = 16


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_kda_kernel(device: torch.device | str) -> bool:
    """Return True when Triton KDA kernels can run on `device`."""
    if _KERNEL_DISABLED_FOR_BENCH or not _TRITON_AVAILABLE:
        return False
    return is_cuda_device(device)


if _TRITON_AVAILABLE:

    @triton.jit
    def _log1p(x):  # type: ignore[no-untyped-def]
        u = 1.0 + x
        denom = tl.where(u == 1.0, 1.0, u - 1.0)
        return tl.where(u == 1.0, x, tl.log(u) * x / denom)

    @triton.jit  # type: ignore[untyped-decorator]
    def _kda_conv3_step_kernel(  # type: ignore[no-untyped-def]
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        conv_q_ptr,
        conv_k_ptr,
        conv_v_ptr,
        wq_ptr,
        wk_ptr,
        wv_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        channels,
        KERNEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Update q, k, and v depthwise causal conv states and apply SiLU in one launch."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        in_range = offs < channels
        taps = tl.arange(0, KERNEL)
        mask_2d = in_range[:, None]
        shift_mask = mask_2d & (taps[None, :] + 1 < KERNEL)
        is_last = taps[None, :] == KERNEL - 1
        row_chan = row * channels + offs
        state_off = (row * channels + offs[:, None]) * KERNEL
        w_off = offs[:, None] * KERNEL + taps[None, :]

        # Stream Q
        xq = tl.load(q_in_ptr + row_chan, mask=in_range, other=0.0)
        sq = tl.load(conv_q_ptr + state_off + taps[None, :] + 1, mask=shift_mask, other=0.0)
        nsq = tl.where(is_last, xq[:, None].to(conv_q_ptr.dtype.element_ty), sq)
        wq = tl.load(wq_ptr + w_off, mask=mask_2d, other=0.0)
        yq = tl.sum(nsq.to(tl.float32) * wq.to(tl.float32), axis=1)
        yq = yq * tl.sigmoid(yq)
        tl.store(q_out_ptr + row_chan, yq.to(q_out_ptr.dtype.element_ty), mask=in_range)
        tl.store(conv_q_ptr + state_off + taps[None, :], nsq, mask=mask_2d)

        # Stream K
        xk = tl.load(k_in_ptr + row_chan, mask=in_range, other=0.0)
        sk = tl.load(conv_k_ptr + state_off + taps[None, :] + 1, mask=shift_mask, other=0.0)
        nsk = tl.where(is_last, xk[:, None].to(conv_k_ptr.dtype.element_ty), sk)
        wk = tl.load(wk_ptr + w_off, mask=mask_2d, other=0.0)
        yk = tl.sum(nsk.to(tl.float32) * wk.to(tl.float32), axis=1)
        yk = yk * tl.sigmoid(yk)
        tl.store(k_out_ptr + row_chan, yk.to(k_out_ptr.dtype.element_ty), mask=in_range)
        tl.store(conv_k_ptr + state_off + taps[None, :], nsk, mask=mask_2d)

        # Stream V
        xv = tl.load(v_in_ptr + row_chan, mask=in_range, other=0.0)
        sv = tl.load(conv_v_ptr + state_off + taps[None, :] + 1, mask=shift_mask, other=0.0)
        nsv = tl.where(is_last, xv[:, None].to(conv_v_ptr.dtype.element_ty), sv)
        wv = tl.load(wv_ptr + w_off, mask=mask_2d, other=0.0)
        yv = tl.sum(nsv.to(tl.float32) * wv.to(tl.float32), axis=1)
        yv = yv * tl.sigmoid(yv)
        tl.store(v_out_ptr + row_chan, yv.to(v_out_ptr.dtype.element_ty), mask=in_range)
        tl.store(conv_v_ptr + state_off + taps[None, :], nsv, mask=mask_2d)

    @triton.jit  # type: ignore[untyped-decorator]
    def _kda_recurrent_tiled_kernel(  # type: ignore[no-untyped-def]
        q_conved_ptr,
        k_conved_ptr,
        v_conved_ptr,
        gate_feat_ptr,
        b_raw_ptr,
        a_log_ptr,
        dt_bias_ptr,
        state_ptr,
        raw_out_ptr,
        num_heads,
        q_scale,
        lower_bound,
        HAS_LOWER_BOUND: tl.constexpr,
        HEAD_K: tl.constexpr,
        HEAD_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ) -> None:
        """Tile the per-channel KDA state update along HEAD_V for high occupancy."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2)
        offs_k = tl.arange(0, HEAD_K)
        offs_v = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)

        base_k = (row * num_heads + head) * HEAD_K
        base_v = (row * num_heads + head) * HEAD_V
        q = tl.load(q_conved_ptr + base_k + offs_k).to(tl.float32)
        k = tl.load(k_conved_ptr + base_k + offs_k).to(tl.float32)
        v = tl.load(v_conved_ptr + base_v + offs_v).to(tl.float32)

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * q_scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)

        gf = tl.load(gate_feat_ptr + base_k + offs_k).to(tl.float32)
        gf = gf + tl.load(dt_bias_ptr + head * HEAD_K + offs_k).to(tl.float32)
        a_val = tl.exp(tl.load(a_log_ptr + head).to(tl.float32))
        if HAS_LOWER_BOUND:
            g = lower_bound * tl.sigmoid(a_val * gf)
        else:
            sp = tl.where(gf > 20.0, gf, _log1p(tl.exp(gf)))
            g = -a_val * sp
        decay = tl.exp(g)

        beta = tl.sigmoid(tl.load(b_raw_ptr + row * num_heads + head).to(tl.float32))

        state_tile = (
            state_ptr + ((row * num_heads + head) * HEAD_K + offs_k[:, None]) * HEAD_V
        ) + offs_v[None, :]
        state = tl.load(state_tile) * decay[:, None]
        predicted = tl.sum(k[:, None] * state, axis=0)
        state = state + (beta * k)[:, None] * (v - predicted)[None, :]
        tl.store(state_tile, state)
        o = tl.sum(q[:, None] * state, axis=0)
        tl.store(raw_out_ptr + base_v + offs_v, o)

    @triton.jit  # type: ignore[untyped-decorator]
    def _kda_gated_rmsnorm_kernel(  # type: ignore[no-untyped-def]
        raw_out_ptr,
        z_ptr,
        norm_weight_ptr,
        out_ptr,
        num_heads,
        rms_eps,
        HEAD_V: tl.constexpr,
    ) -> None:
        """Apply fp32 RMSNorm + shared weight + sigmoid gate to the KDA readout."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        offs_v = tl.arange(0, HEAD_V)
        model_dtype = out_ptr.dtype.element_ty
        idx = (row * num_heads + head) * HEAD_V + offs_v

        o = tl.load(raw_out_ptr + idx).to(model_dtype).to(tl.float32)
        normed = o * tl.rsqrt(tl.sum(o * o, axis=0) / HEAD_V + rms_eps)
        weight = tl.load(norm_weight_ptr + offs_v).to(tl.float32)
        z = tl.load(z_ptr + idx).to(tl.float32)
        gated = normed * weight * tl.sigmoid(z)
        tl.store(out_ptr + idx, gated.to(model_dtype))

    @triton.jit  # type: ignore[untyped-decorator]
    def _kda_intra_chunk_gram_attn_kernel(  # type: ignore[no-untyped-def]
        qc_ptr,
        kc_ptr,
        gcum_ptr,
        betac_ptr,
        gram_ptr,
        attn_ptr,
        num_chunks,
        CHUNK: tl.constexpr,
        HEAD_K: tl.constexpr,
        BC: tl.constexpr,
    ) -> None:
        """Compute intra-chunk Gram and causal attention matrices in one pass."""
        bh = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        c_tile = tl.program_id(2)
        c_start = c_tile * BC
        offs_c = c_start + tl.arange(0, BC)
        offs_k = tl.arange(0, HEAD_K)

        chunk_base = (bh * num_chunks + chunk) * CHUNK
        ck_base = (chunk_base + offs_c[:, None]) * HEAD_K + offs_k[None, :]
        q_c = tl.load(qc_ptr + ck_base)
        k_c = tl.load(kc_ptr + ck_base)
        g_c = tl.load(gcum_ptr + ck_base)
        beta_c = tl.load(betac_ptr + chunk_base + offs_c)

        mat_base = (bh * num_chunks + chunk) * CHUNK * CHUNK
        c_end = c_start + BC
        for i in range(0, c_end):
            ik_off = (chunk_base + i) * HEAD_K + offs_k
            k_i = tl.load(kc_ptr + ik_off)
            g_i = tl.load(gcum_ptr + ik_off)
            # g_c <= g_i for c >= i because log-decays are <= 0. Guard c < i so exp never overflows.
            ge_mask = offs_c >= i
            dg = tl.where(ge_mask[:, None], g_c - g_i[None, :], -1e9)
            dk = k_i[None, :] * tl.where(ge_mask[:, None], tl.exp(dg), 0.0)
            a_col = tl.sum(q_c * dk, axis=1)
            a_col = tl.where(ge_mask, a_col, 0.0)
            g_col = beta_c * tl.sum(k_c * dk, axis=1)
            g_col = tl.where(offs_c > i, g_col, 0.0)
            tl.store(attn_ptr + mat_base + offs_c * CHUNK + i, a_col)
            tl.store(gram_ptr + mat_base + offs_c * CHUNK + i, g_col)

    @triton.jit  # type: ignore[untyped-decorator]
    def _kda_chunk_recurrence_kernel(  # type: ignore[no-untyped-def]
        qc_ptr,
        kc_ptr,
        gcum_ptr,
        w_ptr,
        u_ptr,
        attn_ptr,
        init_state_ptr,
        out_ptr,
        final_state_ptr,
        num_chunks,
        HAS_INIT: tl.constexpr,
        CHUNK: tl.constexpr,
        HEAD_K: tl.constexpr,
        HEAD_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ) -> None:
        """Scan all chunks for one (batch, head, v_tile) while keeping state in registers."""
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1)
        offs_c = tl.arange(0, CHUNK)
        offs_k = tl.arange(0, HEAD_K)
        offs_v = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)

        state_off = (bh * HEAD_K + offs_k[:, None]) * HEAD_V + offs_v[None, :]
        if HAS_INIT:
            state = tl.load(init_state_ptr + state_off).to(tl.float32)
        else:
            state = tl.zeros((HEAD_K, BLOCK_V), dtype=tl.float32)

        for n in range(0, num_chunks):
            chunk_base = (bh * num_chunks + n) * CHUNK
            ck_off = (chunk_base + offs_c[:, None]) * HEAD_K + offs_k[None, :]
            cv_off = (chunk_base + offs_c[:, None]) * HEAD_V + offs_v[None, :]
            cc_off = (
                (bh * num_chunks + n) * CHUNK * CHUNK + offs_c[:, None] * CHUNK + offs_c[None, :]
            )

            q_n = tl.load(qc_ptr + ck_off)
            k_n = tl.load(kc_ptr + ck_off)
            g_n = tl.load(gcum_ptr + ck_off)
            w_n = tl.load(w_ptr + ck_off)
            u_n = tl.load(u_ptr + cv_off)
            attn_n = tl.load(attn_ptr + cc_off)

            v_adj = u_n - tl.dot(w_n, state, input_precision="ieee")
            q_dec = q_n * tl.exp(g_n)
            o_n = tl.dot(q_dec, state, input_precision="ieee") + tl.dot(
                attn_n, v_adj, input_precision="ieee"
            )
            tl.store(out_ptr + cv_off, o_n)

            g_end = tl.load(gcum_ptr + (chunk_base + (CHUNK - 1)) * HEAD_K + offs_k)
            k_dec = k_n * tl.exp(g_end[None, :] - g_n)
            state = state * tl.exp(g_end)[:, None] + tl.dot(
                tl.trans(k_dec), v_adj, input_precision="ieee"
            )

        tl.store(final_state_ptr + state_off, state)


def kda_decode_step_triton(
    *,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    gate_features: torch.Tensor,
    b_raw: torch.Tensor,
    z_in: torch.Tensor,
    q_conv_weight: torch.Tensor,
    k_conv_weight: torch.Tensor,
    v_conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_q: torch.Tensor,
    conv_k: torch.Tensor,
    conv_v: torch.Tensor,
    recurrent_state: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rms_eps: float,
    gate_lower_bound: float | None = None,
) -> torch.Tensor:
    """Fused 3-kernel Triton decode step for one KDA layer.

    Updates `conv_q`, `conv_k`, `conv_v`, and `recurrent_state` in place and
    returns `(batch, 1, num_heads * head_dim)` in `q_in.dtype`.
    """
    batch, channels = q_in.shape
    kernel_size = q_conv_weight.shape[-1]
    if not (_is_power_of_two(head_dim) and _is_power_of_two(kernel_size)):
        raise ValueError(
            f"kda_decode_step_triton needs power-of-two head_dim and kernel_size; "
            f"got head_dim={head_dim}, kernel_size={kernel_size}"
        )

    q_in_c = q_in.contiguous()
    k_in_c = k_in.contiguous()
    v_in_c = v_in.contiguous()
    gf_c = gate_features.contiguous()
    b_c = b_raw.contiguous()
    z_c = z_in.contiguous()

    q_conved = torch.empty_like(q_in_c)
    k_conved = torch.empty_like(k_in_c)
    v_conved = torch.empty_like(v_in_c)

    _kda_conv3_step_kernel[(batch, triton.cdiv(channels, _CONV_BLOCK))](
        q_in_c,
        k_in_c,
        v_in_c,
        conv_q,
        conv_k,
        conv_v,
        q_conv_weight.contiguous(),
        k_conv_weight.contiguous(),
        v_conv_weight.contiguous(),
        q_conved,
        k_conved,
        v_conved,
        channels,
        KERNEL=kernel_size,
        BLOCK=_CONV_BLOCK,
    )

    block_v = 32 if (head_dim >= 64 and head_dim % 32 == 0) else head_dim
    raw_out = torch.empty((batch, num_heads, head_dim), dtype=torch.float32, device=q_in.device)
    has_lb = gate_lower_bound is not None
    lb_val = float(gate_lower_bound) if gate_lower_bound is not None else 0.0

    _kda_recurrent_tiled_kernel[(batch, num_heads, head_dim // block_v)](
        q_conved,
        k_conved,
        v_conved,
        gf_c,
        b_c,
        a_log.contiguous(),
        dt_bias.contiguous(),
        recurrent_state,
        raw_out,
        num_heads,
        head_dim**-0.5,
        lb_val,
        HAS_LOWER_BOUND=has_lb,
        HEAD_K=head_dim,
        HEAD_V=head_dim,
        BLOCK_V=block_v,
    )

    out = torch.empty((batch, 1, channels), dtype=q_in.dtype, device=q_in.device)
    _kda_gated_rmsnorm_kernel[(batch, num_heads)](
        raw_out,
        z_c,
        norm_weight.contiguous(),
        out,
        num_heads,
        rms_eps,
        HEAD_V=head_dim,
    )
    return out


def kda_chunkwise_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton-accelerated chunkwise KDA prefill matching `blocks/kda.kda_chunkwise`."""
    batch, seq_len, num_heads, dim_k = q.shape
    dim_v = v.shape[-1]
    out_dtype = v.dtype

    pad = (-seq_len) % chunk_size
    if pad:
        q = functional.pad(q.float(), (0, 0, 0, 0, 0, pad))
        k = functional.pad(k.float(), (0, 0, 0, 0, 0, pad))
        v = functional.pad(v.float(), (0, 0, 0, 0, 0, pad))
        g = functional.pad(g.float(), (0, 0, 0, 0, 0, pad))
        beta = functional.pad(beta.float(), (0, 0, 0, pad))

    total = seq_len + pad
    num_chunks = total // chunk_size
    bh = batch * num_heads

    def to_chunks(t: torch.Tensor) -> torch.Tensor:
        return (
            t.float()
            .view(batch, num_chunks, chunk_size, num_heads, -1)
            .permute(0, 3, 1, 2, 4)
            .reshape(bh, num_chunks, chunk_size, -1)
            .contiguous()
        )

    qc, kc, vc, gc = to_chunks(q), to_chunks(k), to_chunks(v), to_chunks(g)
    betac = (
        beta.float()
        .view(batch, num_chunks, chunk_size, num_heads)
        .permute(0, 3, 1, 2)
        .reshape(bh, num_chunks, chunk_size)
        .contiguous()
    )
    g_cum = gc.cumsum(dim=-2).contiguous()

    gram = torch.zeros(
        (bh, num_chunks, chunk_size, chunk_size), dtype=torch.float32, device=q.device
    )
    attn = torch.zeros(
        (bh, num_chunks, chunk_size, chunk_size), dtype=torch.float32, device=q.device
    )
    bc = _INTRA_BC if chunk_size % _INTRA_BC == 0 else chunk_size
    _kda_intra_chunk_gram_attn_kernel[(bh, num_chunks, chunk_size // bc)](
        qc,
        kc,
        g_cum,
        betac,
        gram,
        attn,
        num_chunks,
        CHUNK=chunk_size,
        HEAD_K=dim_k,
        BC=bc,
    )

    identity = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    transform = torch.linalg.solve_triangular(
        gram + identity, torch.diag_embed(betac), upper=False, unitriangular=True
    )
    w = (transform @ (g_cum.exp() * kc)).contiguous()
    u = (transform @ vc).contiguous()

    block_v = 16 if (dim_v >= 32 and dim_v % 16 == 0) else dim_v
    out_chunks = torch.empty(
        (bh, num_chunks, chunk_size, dim_v), dtype=torch.float32, device=q.device
    )
    final_state = torch.empty((bh, dim_k, dim_v), dtype=torch.float32, device=q.device)
    has_init = initial_state is not None
    init_buf = (
        initial_state.float().reshape(bh, dim_k, dim_v).contiguous()
        if initial_state is not None
        else final_state
    )

    _kda_chunk_recurrence_kernel[(bh, dim_v // block_v)](
        qc,
        kc,
        g_cum,
        w,
        u,
        attn,
        init_buf,
        out_chunks,
        final_state,
        num_chunks,
        HAS_INIT=has_init,
        CHUNK=chunk_size,
        HEAD_K=dim_k,
        HEAD_V=dim_v,
        BLOCK_V=block_v,
        num_stages=1,
        num_warps=4,
    )

    out = (
        out_chunks.view(batch, num_heads, total, dim_v)
        .permute(0, 2, 1, 3)[:, :seq_len]
        .contiguous()
        .to(out_dtype)
    )
    return out, final_state.view(batch, num_heads, dim_k, dim_v)
