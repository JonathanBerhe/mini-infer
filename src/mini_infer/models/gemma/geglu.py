"""GeGLU FFN used by the Gemma family.

Same shape as `SwiGLU` (gate, up, down projections) but with the
`gelu_pytorch_tanh` activation on the gate branch instead of silu.
Parameter names align with HF Gemma's `Gemma{2,3,4}MLP` so weight
loading is identity rename.

Tensor parallelism: identical layout to SwiGLU.
"""

import torch
from torch import nn
from torch.nn import functional

from mini_infer.distributed.linear import ColumnParallelLinear, RowParallelLinear
from mini_infer.models.blocks.silu_mul_kernel import fused_gelu_mul, silu_mul_rows


class GeGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = ColumnParallelLinear(hidden_size, intermediate_size, bias=False)
        self.up_proj = ColumnParallelLinear(hidden_size, intermediate_size, bias=False)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_proj = self.gate_proj(x)
        up_proj = self.up_proj(x)
        rows = silu_mul_rows(gate_proj, up_proj)
        if rows is not None:
            gated = fused_gelu_mul(*rows, gate_proj.shape)
        else:
            gated = functional.gelu(gate_proj, approximate="tanh") * up_proj
        out: torch.Tensor = self.down_proj(gated)
        return out
