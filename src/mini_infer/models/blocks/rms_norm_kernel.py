"""Fused Triton kernel for the RMS norms of DeepSeek-V4.

`RMSNorm` and the per-head q-norm run as separate PyTorch ops: a cast to fp32,
a square, a mean, an add, an rsqrt, one or two multiplies and a cast back. A
V4-Flash decode step runs about 280 of these norms on each of two GPUs,
about 2,200 small kernels and 4 to 6 ms of GPU time on a B200. This kernel
does one norm in one launch: one program per row, the whole row in
registers.

It keeps the PyTorch path's casts and their order, but its sum of squares
runs in another order than PyTorch's reduction. So a few outputs differ
from the PyTorch path in the last bit (ADR-045).

`fused_add_rms_norm` also adds a residual before the norm, the pattern of a
decoder block after its attention. It stores the sum rounded to its dtype,
as PyTorch's add does, and normalizes that rounded sum with the arithmetic
of `_rms_norm_kernel`. So its two outputs equal a PyTorch add followed by
`fused_rms_norm` bit for bit, in one launch instead of two.

CUDA-only. `rmsnorm.RMSNorm(fused=True)` and `rmsnorm.head_rms_norm(fused=True)`
dispatch here when `rms_norm_rows` accepts the input, and keep the PyTorch
path otherwise.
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

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# A row stays in registers; wider rows keep the PyTorch path.
_MAX_FEATURES = 16384


def rms_norm_rows(x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor | None:
    """`x` as a `(rows, features)` view the kernel takes, or None.

    None means the PyTorch path: not CUDA, no Triton, another dtype, rows
    wider than `_MAX_FEATURES`, a last dim that is not contiguous, rows that
    no 2D view describes, or a tensor that needs a gradient.
    """
    if not _TRITON_AVAILABLE or not is_cuda_device(x.device) or x.ndim == 0:
        return None
    if x.dtype not in _DTYPES or (weight is not None and weight.dtype not in _DTYPES):
        return None
    features = x.shape[-1]
    if not 0 < features <= _MAX_FEATURES or x.stride(-1) != 1:
        return None
    if weight is not None and (weight.shape != (features,) or not weight.is_contiguous()):
        return None
    tensors = (x,) if weight is None else (x, weight)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return None
    try:
        return x.view(-1, features)
    except RuntimeError:
        return None


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _rms_norm_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_ptr,
        out_ptr,
        n_cols,
        stride_x,
        eps,
        inv_n,
        BLOCK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        SCALE_FIRST: tl.constexpr,
        GEMMA: tl.constexpr,
    ) -> None:
        """One program per row, with the row `BLOCK` wide and masked to `n_cols`.

        `GEMMA=True` runs GemmaRMSNorm: `(1 + w) * (x * r)` in fp32, then casts
        to the output dtype. `SCALE_FIRST=False` runs `RMSNorm`: `(x * r)` casts
        to the input dtype, then multiplies by the weight. `SCALE_FIRST=True`
        runs the V4 q-norm order: `r` casts to the input dtype first, then `x * r`.
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        ok = cols < n_cols
        in_ty = x_ptr.dtype.element_ty
        out_ty = out_ptr.dtype.element_ty
        x = tl.load(x_ptr + row * stride_x + cols, mask=ok, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) * inv_n
        r = tl.math.rsqrt(variance + eps)
        if GEMMA:
            w = tl.load(w_ptr + cols, mask=ok, other=0.0).to(tl.float32)
            y = (1.0 + w) * (x * r)
        elif SCALE_FIRST:
            y = x * r.to(in_ty).to(tl.float32)
        else:
            y = (x * r).to(in_ty).to(tl.float32)
            if HAS_WEIGHT:
                y = tl.load(w_ptr + cols, mask=ok, other=0.0).to(tl.float32) * y
        tl.store(out_ptr + row * n_cols + cols, y.to(out_ty), mask=ok)

    @triton.jit  # type: ignore[untyped-decorator]
    def _add_rms_norm_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        r_ptr,
        w_ptr,
        out_ptr,
        sum_ptr,
        n_cols,
        stride_x,
        stride_r,
        eps,
        inv_n,
        BLOCK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
    ) -> None:
        """`_rms_norm_kernel` of `r + x`, one program per row.

        The sum is rounded to the dtype of `sum_ptr` and stored, then the norm
        reads the rounded values, as `RMSNorm` reads the output of a PyTorch
        add. The norm is `_rms_norm_kernel`'s `SCALE_FIRST=False` order.
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        ok = cols < n_cols
        sum_ty = sum_ptr.dtype.element_ty
        x = tl.load(x_ptr + row * stride_x + cols, mask=ok, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + row * stride_r + cols, mask=ok, other=0.0).to(tl.float32)
        summed = (r + x).to(sum_ty)
        tl.store(sum_ptr + row * n_cols + cols, summed, mask=ok)
        h = summed.to(tl.float32)
        variance = tl.sum(h * h, axis=0) * inv_n
        scale = tl.math.rsqrt(variance + eps)
        y = (h * scale).to(sum_ty).to(tl.float32)
        if HAS_WEIGHT:
            y = tl.load(w_ptr + cols, mask=ok, other=0.0).to(tl.float32) * y
        tl.store(out_ptr + row * n_cols + cols, y.to(out_ptr.dtype.element_ty), mask=ok)


def _num_warps(block: int) -> int:
    return min(max(block // 512, 1), 8)


def fused_rms_norm(
    rows: torch.Tensor,
    shape: torch.Size,
    weight: torch.Tensor | None,
    eps: float,
    *,
    scale_first: bool = False,
    gemma: bool = False,
) -> torch.Tensor:
    """Run one RMSNorm in one launch from `rows` and return `shape`.

    For `gemma=True`, output keeps `rows.dtype`. Otherwise output dtype is
    `promote_types(weight, rows)` when `weight` is set, or `rows.dtype`.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("fused_rms_norm needs Triton")
    n_rows, n_cols = rows.shape
    dtype = (
        rows.dtype
        if (weight is None or gemma)
        else torch.promote_types(weight.dtype, rows.dtype)
    )
    out = torch.empty(shape, dtype=dtype, device=rows.device)
    if n_rows == 0:
        return out
    block = triton.next_power_of_2(n_cols)
    _rms_norm_kernel[(n_rows,)](
        rows,
        rows if weight is None else weight,
        out,
        n_cols,
        rows.stride(0),
        eps,
        1.0 / n_cols,
        BLOCK=block,
        HAS_WEIGHT=weight is not None,
        SCALE_FIRST=scale_first,
        GEMMA=gemma,
        num_warps=_num_warps(block),
    )
    return out


def fused_add_rms_norm(
    rows: torch.Tensor,
    residual_rows: torch.Tensor,
    shape: torch.Size,
    weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(norm(residual + x), residual + x)` in one launch, both in `shape`.

    `rows` and `residual_rows` come from `rms_norm_rows` and have one dtype.
    The sum has that dtype; the norm has the dtype of `fused_rms_norm`. The
    launch uses `fused_rms_norm`'s block and warps, so the norm sums its
    squares in the same order. Runs on CPU tensors only under `TRITON_INTERPRET=1`.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("fused_add_rms_norm needs Triton")
    if rows.shape != residual_rows.shape or rows.dtype != residual_rows.dtype:
        raise ValueError(
            f"x rows {tuple(rows.shape)} {rows.dtype} and residual rows "
            f"{tuple(residual_rows.shape)} {residual_rows.dtype} must match"
        )
    n_rows, n_cols = rows.shape
    dtype = rows.dtype if weight is None else torch.promote_types(weight.dtype, rows.dtype)
    out = torch.empty(shape, dtype=dtype, device=rows.device)
    summed = torch.empty(shape, dtype=rows.dtype, device=rows.device)
    if n_rows == 0:
        return out, summed
    block = triton.next_power_of_2(n_cols)
    _add_rms_norm_kernel[(n_rows,)](
        rows,
        residual_rows,
        rows if weight is None else weight,
        out,
        summed,
        n_cols,
        rows.stride(0),
        residual_rows.stride(0),
        eps,
        1.0 / n_cols,
        BLOCK=block,
        HAS_WEIGHT=weight is not None,
        num_warps=_num_warps(block),
    )
    return out, summed
