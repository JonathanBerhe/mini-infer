"""CPU unit tests for `PiecewiseGraphRunner` bucket padding, eager handoff, and parity."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from mini_infer.engine.piecewise_graph import (
    EagerSegment,
    GraphSegment,
    PiecewiseGraphRunner,
)


class _ToyLayer(nn.Module):
    """Minimal pre-norm linear + eager attention + MLP block for piecewise parity tests."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden)
        )

    def eager_forward(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        h = self.qkv(self.norm1(x))
        attn_out = h * scale  # stands in for eager sliding-window / MLA attention
        return attn_out + self.mlp(self.norm2(attn_out))


@pytest.mark.parametrize("active_rows", [1, 3, 4, 7, 10])
def test_piecewise_graph_runner_matches_eager_across_buckets_and_fallback(
    active_rows: int,
) -> None:
    torch.manual_seed(0)
    hidden = 16
    layer0 = _ToyLayer(hidden).eval()
    layer1 = _ToyLayer(hidden).eval()

    def _eager_attn(scale_key: str):
        def _fn(x: torch.Tensor, active: int, ctx: dict[str, float]) -> torch.Tensor:
            assert x.shape == (active, hidden)
            return x * ctx[scale_key]

        return _fn

    segments = [
        GraphSegment(lambda x: layer0.qkv(layer0.norm1(x))),
        EagerSegment(_eager_attn("s0")),
        GraphSegment(lambda x: x + layer0.mlp(layer0.norm2(x))),
        GraphSegment(lambda x: layer1.qkv(layer1.norm1(x))),
        EagerSegment(_eager_attn("s1")),
        GraphSegment(lambda x: x + layer1.mlp(layer1.norm2(x))),
    ]
    runner = PiecewiseGraphRunner(
        segments,
        hidden_size=hidden,
        dtype=torch.float32,
        device="cpu",
        buckets=(1, 4, 8),
        capture_cuda_graphs=False,
    )

    x = torch.randn(active_rows, hidden)
    ctx = {"s0": 0.75, "s1": 1.25}
    with torch.inference_mode():
        expected = layer1.eager_forward(layer0.eager_forward(x, ctx["s0"]), ctx["s1"])
    got = runner.run(x, eager_ctx=ctx)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)
    assert runner.eager_fallbacks == (1 if active_rows > 8 else 0)


def test_piecewise_graph_runner_validation() -> None:
    with pytest.raises(ValueError, match="not be empty"):
        PiecewiseGraphRunner([], hidden_size=8, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError, match="hidden_size"):
        PiecewiseGraphRunner(
            [GraphSegment(lambda x: x)], hidden_size=0, dtype=torch.float32, device="cpu"
        )
    runner = PiecewiseGraphRunner(
        [GraphSegment(lambda x: x)], hidden_size=8, dtype=torch.float32, device="cpu"
    )
    with pytest.raises(ValueError, match="expected hidden shape"):
        runner.run(torch.zeros(2, 4))
