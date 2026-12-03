"""Fused Mamba-2 one-token decode step in three Triton kernels.

The eager Mamba-2 decode step runs about 50 small PyTorch ops per layer and
allocates full `(batch, heads, head_dim, state_size)` update tensors every step.
Here three kernels run the same math in place, ready for CUDA graph capture:

1. `_mamba_conv_step_kernel`: shifts `conv_state` in place, applies depthwise
   taps, optional bias, and SiLU.
2. `_mamba_ssm_step_kernel`: computes softplus step size and decay, updates
   `ssm_state` in place over `(BLOCK_P, STATE_SIZE)` tiles, and writes `y + D * x`.
3. `_mamba_gated_group_rmsnorm_kernel`: applies `y * silu(gate)`, group RMSNorm,
   and affine weight in one launch.

CUDA only. Other devices keep the PyTorch path in `mamba2.py`.
"""

from __future__ import annotations

import torch

from mini_infer.device import is_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / no-CUDA installs typically lack triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


_KERNEL_DISABLED_FOR_BENCH = False
_CONV_BLOCK = 256


def supports_mamba2_decode_kernel(device: torch.device | str) -> bool:
    """Return True when the fused Mamba-2 decode kernels can run on `device`."""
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
    def _mamba_conv_step_kernel(  # type: ignore[no-untyped-def]
        xbc_ptr,
        conv_state_ptr,
        conv_weight_ptr,
        conv_bias_ptr,
        conved_ptr,
        channels,
        stride_xbc_b,
        KERNEL: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ) -> None:
        """Roll `conv_state` left by 1, insert new token, apply conv + bias + SiLU."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < channels
        taps = tl.arange(0, KERNEL)

        x = tl.load(xbc_ptr + row * stride_xbc_b + offs, mask=ok, other=0.0)
        state_rows = conv_state_ptr + (row * channels + offs[:, None]) * KERNEL
        shifted = tl.load(
            state_rows + taps[None, :] + 1,
            mask=ok[:, None] & (taps[None, :] + 1 < KERNEL),
            other=0.0,
        )
        new_state = tl.where(
            taps[None, :] == KERNEL - 1,
            x[:, None].to(conv_state_ptr.dtype.element_ty),
            shifted,
        )
        weight = tl.load(
            conv_weight_ptr + offs[:, None] * KERNEL + taps[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        y = tl.sum(new_state.to(tl.float32) * weight.to(tl.float32), axis=1)
        if HAS_BIAS:
            y = y + tl.load(conv_bias_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        y = y * tl.sigmoid(y)
        tl.store(conved_ptr + row * channels + offs, y.to(conved_ptr.dtype.element_ty), mask=ok)
        tl.store(state_rows + taps[None, :], new_state, mask=ok[:, None])

    @triton.jit  # type: ignore[untyped-decorator]
    def _mamba_ssm_step_kernel(  # type: ignore[no-untyped-def]
        conved_ptr,
        dt_raw_ptr,
        dt_bias_ptr,
        a_log_ptr,
        d_ptr,
        ssm_state_ptr,
        y_ptr,
        conv_channels,
        inner_size,
        group_width,
        heads,
        heads_per_group,
        stride_dt_b,
        dt_low,
        dt_high,
        HAS_CLAMP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_P: tl.constexpr,
        STATE_SIZE: tl.constexpr,
    ) -> None:
        """Update one `(BLOCK_P, STATE_SIZE)` tile of `ssm_state` in place and emit `y + D * x`."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        p_tile = tl.program_id(2)
        group = head // heads_per_group

        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        offs_n = tl.arange(0, STATE_SIZE)
        conv_base = conved_ptr + row * conv_channels

        x = tl.load(conv_base + head * HEAD_DIM + offs_p).to(tl.float32)
        b = tl.load(conv_base + inner_size + group * STATE_SIZE + offs_n).to(tl.float32)
        c = tl.load(conv_base + inner_size + group_width + group * STATE_SIZE + offs_n).to(
            tl.float32
        )

        dt_in = tl.load(dt_raw_ptr + row * stride_dt_b + head).to(tl.float32)
        dt_in = dt_in + tl.load(dt_bias_ptr + head).to(tl.float32)
        dt = tl.where(dt_in > 20.0, dt_in, _log1p(tl.exp(dt_in)))
        if HAS_CLAMP:
            dt = tl.minimum(tl.maximum(dt, dt_low), dt_high)
        a = -tl.exp(tl.load(a_log_ptr + head).to(tl.float32))
        decay = tl.exp(dt * a)

        state_base = (
            ssm_state_ptr + ((row * heads + head) * HEAD_DIM + offs_p[:, None]) * STATE_SIZE
        )
        state = tl.load(state_base + offs_n[None, :])
        state = state * decay + (dt * x)[:, None] * b[None, :]
        tl.store(state_base + offs_n[None, :], state)

        d_val = tl.load(d_ptr + head).to(tl.float32)
        y = tl.sum(state * c[None, :], axis=1) + d_val * x
        tl.store(y_ptr + (row * heads + head) * HEAD_DIM + offs_p, y)

    @triton.jit  # type: ignore[untyped-decorator]
    def _mamba_gated_group_rmsnorm_kernel(  # type: ignore[no-untyped-def]
        y_ptr,
        gate_ptr,
        weight_ptr,
        out_ptr,
        inner_size,
        stride_gate_b,
        eps,
        inv_group_size,
        GROUP_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Apply `y * silu(gate)`, group RMSNorm, weight scale, and cast to output dtype."""
        row = tl.program_id(0).to(tl.int64)
        grp = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        ok = offs < GROUP_SIZE
        ch = grp * GROUP_SIZE + offs

        y = tl.load(y_ptr + row * inner_size + ch, mask=ok, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + row * stride_gate_b + ch, mask=ok, other=0.0).to(tl.float32)
        gated = y * (g * tl.sigmoid(g))
        r = tl.math.rsqrt(tl.sum(gated * gated, axis=0) * inv_group_size + eps)
        w = tl.load(weight_ptr + ch, mask=ok, other=0.0).to(tl.float32)
        out = w * (gated * r)
        tl.store(out_ptr + row * inner_size + ch, out.to(out_ptr.dtype.element_ty), mask=ok)


def mamba2_decode_step(
    gate: torch.Tensor,
    xbc: torch.Tensor,
    dt_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    d_param: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    norm_eps: float,
    time_step_limit: tuple[float, float],
) -> torch.Tensor:
    """Run one Mamba-2 decode token from `in_proj` splits to `out_proj` input.

    Updates `conv_state` and `ssm_state` in place and returns `(batch, inner)`
    in `gate.dtype`.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("mamba2_decode_step needs Triton")
    batch, inner_size = gate.shape
    conv_channels = xbc.shape[-1]
    kernel = conv_state.shape[-1]
    group_width = n_groups * state_size
    group_size = inner_size // n_groups

    conved = torch.empty((batch, conv_channels), dtype=xbc.dtype, device=xbc.device)
    has_bias = conv_bias is not None
    bias_ptr = conv_bias if conv_bias is not None else conv_weight
    _mamba_conv_step_kernel[(batch, triton.cdiv(conv_channels, _CONV_BLOCK))](
        xbc,
        conv_state,
        conv_weight,
        bias_ptr,
        conved,
        conv_channels,
        xbc.stride(0),
        KERNEL=kernel,
        BLOCK=_CONV_BLOCK,
        HAS_BIAS=has_bias,
    )

    y = torch.empty((batch, inner_size), dtype=torch.float32, device=xbc.device)
    block_p = 32 if head_dim >= 64 else head_dim
    low, high = time_step_limit
    has_clamp = low > 0.0 or high != float("inf")
    _mamba_ssm_step_kernel[(batch, heads, head_dim // block_p)](
        conved,
        dt_raw,
        dt_bias,
        a_log,
        d_param,
        ssm_state,
        y,
        conv_channels,
        inner_size,
        group_width,
        heads,
        heads // n_groups,
        dt_raw.stride(0),
        float(low),
        float(high) if high != float("inf") else 1e38,
        HAS_CLAMP=has_clamp,
        HEAD_DIM=head_dim,
        BLOCK_P=block_p,
        STATE_SIZE=state_size,
        num_warps=4,
    )

    out = torch.empty((batch, inner_size), dtype=gate.dtype, device=gate.device)
    norm_block = triton.next_power_of_2(group_size)
    norm_warps = min(max(norm_block // 512, 1), 8)
    _mamba_gated_group_rmsnorm_kernel[(batch, n_groups)](
        y,
        gate,
        norm_weight,
        out,
        inner_size,
        gate.stride(0),
        norm_eps,
        1.0 / group_size,
        GROUP_SIZE=group_size,
        BLOCK=norm_block,
        num_warps=norm_warps,
    )
    return out
