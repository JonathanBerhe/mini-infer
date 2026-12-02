"""Gemma's RMSNorm variant: `(1 + weight) * x / rms(x)`.

Differs from the standard `RMSNorm` only by the `+1` offset on the
weight. Matches HF Gemma 2 / 3 / 4 numerically and shares the same
parameter name (`weight`) so weight loading is identity rename.
"""

import torch
from torch import nn

from mini_infer.models.blocks.rms_norm_kernel import fused_rms_norm, rms_norm_rows


class GemmaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        # Gemma checkpoints store the weight shifted by -1 so zero means scale 1.
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        rows = rms_norm_rows(hidden_states, self.weight)
        if rows is not None:
            return fused_rms_norm(
                rows,
                hidden_states.shape,
                self.weight,
                self.variance_epsilon,
                gemma=True,
            )
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return ((1.0 + self.weight.float()) * x).to(input_dtype)
