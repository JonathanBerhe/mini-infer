"""W8A8 FP8 dense linear quantization with per-channel weight and per-token activation scales.

Weights are stored in `torch.float8_e4m3fn` with one float32 scale per output
channel (`max(|row|) / 448`). At forward time, activations are dynamically
quantized per token row to `float8_e4m3fn`. On CUDA SM89+ (Ada, Hopper,
Blackwell) with aligned shapes, forward runs `torch._scaled_mm`. Off CUDA or on
unaligned shapes, forward runs the exact dequantized W8A8 reference matmul.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional

from mini_infer.device import is_cuda_device

FP8_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12


def quantize_per_channel_fp8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric per-output-channel FP8 e4m3fn weight quantization.

    Returns `(q_weight, scales)` where `q_weight` has dtype `float8_e4m3fn` and
    `scales` has shape `(out_features,)` in float32.
    """
    if weight.dim() != 2:
        raise ValueError(
            f"quantize_per_channel_fp8 expects a 2D weight, got shape {tuple(weight.shape)}"
        )
    w_f32 = weight.detach().float()
    abs_max = w_f32.abs().amax(dim=1).clamp_min(_SCALE_EPS)
    scales = abs_max / FP8_E4M3_MAX
    q_weight = (
        (w_f32 / scales.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    )
    return q_weight, scales


def dequantize_per_channel_fp8(q_weight: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
    """Inverse of `quantize_per_channel_fp8`."""
    if q_weight.dim() != 2:
        raise ValueError(
            f"dequantize_per_channel_fp8 expects a 2D q_weight, got shape {tuple(q_weight.shape)}"
        )
    if scales.dim() != 1 or scales.shape[0] != q_weight.shape[0]:
        raise ValueError(
            f"scales shape {tuple(scales.shape)} mismatches q_weight rows {q_weight.shape[0]}"
        )
    return (q_weight.float() * scales.float().unsqueeze(1)).to(dtype)


def quantize_activations_fp8(x: Tensor) -> tuple[Tensor, Tensor]:
    """Dynamic per-row FP8 e4m3fn activation quantization for a 2D `(M, K)` tensor.

    Returns `(q_x, scales)` where `scales` has shape `(M, 1)` in float32.
    """
    if x.dim() != 2:
        raise ValueError(f"quantize_activations_fp8 expects a 2D tensor, got {tuple(x.shape)}")
    x_f32 = x.float()
    abs_max = x_f32.abs().amax(dim=1, keepdim=True).clamp_min(_SCALE_EPS)
    scales = abs_max / FP8_E4M3_MAX
    q_x = (x_f32 / scales).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q_x, scales


def _supports_scaled_mm(device: torch.device, in_features: int, out_features: int) -> bool:
    """Return True when `torch._scaled_mm` can execute row/col FP8 on `device`."""
    if not is_cuda_device(device) or not hasattr(torch, "_scaled_mm"):
        return False
    if in_features % 16 != 0 or out_features % 16 != 0:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


class Fp8Linear(nn.Module):
    """Drop-in replacement for `nn.Linear` using W8A8 FP8 e4m3fn storage."""

    in_features: int
    out_features: int
    weight: Tensor
    scales: Tensor
    bias: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        bias_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight",
            torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device),
        )
        self.register_buffer(
            "scales", torch.empty(out_features, dtype=torch.float32, device=device)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, fp_linear: nn.Linear) -> Fp8Linear:
        """Build an `Fp8Linear` by quantizing the weight of `fp_linear`."""
        device = fp_linear.weight.device
        out_features, in_features = fp_linear.weight.shape
        q = cls(
            in_features=in_features,
            out_features=out_features,
            bias=fp_linear.bias is not None,
            bias_dtype=fp_linear.weight.dtype,
            device=device,
        )
        q_weight, scales = quantize_per_channel_fp8(fp_linear.weight.detach())
        q.weight.copy_(q_weight)
        q.scales.copy_(scales)
        if fp_linear.bias is not None:
            assert q.bias is not None
            q.bias.detach().copy_(fp_linear.bias.detach())
        return q

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        q_x, scale_a = quantize_activations_fp8(x_2d)

        if _supports_scaled_mm(x.device, self.in_features, self.out_features) and x.dtype in (
            torch.bfloat16,
            torch.float16,
        ):
            out_2d = torch._scaled_mm(
                q_x.contiguous(),
                self.weight.t(),
                scale_a=scale_a,
                scale_b=self.scales.unsqueeze(0),
                bias=self.bias.to(x.dtype) if self.bias is not None else None,
                out_dtype=x.dtype,
            )
            return out_2d.reshape(*orig_shape[:-1], self.out_features)

        x_dq = q_x.float() * scale_a
        w_dq = self.weight.float() * self.scales.unsqueeze(1)
        bias_f32 = self.bias.float() if self.bias is not None else None
        out_2d = functional.linear(x_dq, w_dq, bias_f32).to(x.dtype)
        return out_2d.reshape(*orig_shape[:-1], self.out_features)


def quantize_model_to_fp8(
    model: nn.Module,
    *,
    skip_modules: Iterable[str] = frozenset({"lm_head"}),
) -> int:
    """Walk `model` and replace `nn.Linear` leaves with `Fp8Linear` in place.

    Returns the number of replaced modules. Modules whose dotted name equals or
    ends with an entry in `skip_modules` are left untouched.
    """
    skip = frozenset(skip_modules)
    replaced = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(full_name == s or full_name.endswith(f".{s}") for s in skip):
                continue
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, Fp8Linear.from_float(child))
                replaced += 1
            else:
                _walk(child, full_name)

    _walk(model, "")
    return replaced
