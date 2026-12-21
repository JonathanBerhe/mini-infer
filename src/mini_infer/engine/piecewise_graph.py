"""Piecewise CUDA graph runner for models whose attention stays eager.

Whole-step CUDA graphs (`PagedDecodeGraph`) require every layer to run uniform
full attention under FlashInfer. Models with sliding-window layers (Gemma 3),
heterogeneous head sizes (Gemma 4), or MLA (DeepSeek-V2) break that constraint.

`PiecewiseGraphRunner` splits a forward into `GraphSegment` blocks (norms,
projections, MLPs, residuals) separated by `EagerSegment` blocks (attention).
On CUDA it captures each `GraphSegment` per token bucket into one shared memory
pool and runs `EagerSegment` blocks in between. Off CUDA (or with
`capture_cuda_graphs=False`) it runs the exact same bucket-padded pipeline
eagerly so tests can check numerical parity on CPU.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch

from mini_infer.device import is_cuda_device

DEFAULT_PIECEWISE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
_WARMUP_RUNS = 2


@dataclasses.dataclass(frozen=True)
class GraphSegment:
    """One pure tensor-to-tensor piece captured into a CUDA graph per bucket."""

    fn: Callable[[torch.Tensor], torch.Tensor]


@dataclasses.dataclass(frozen=True)
class EagerSegment:
    """One eager piece (such as attention) run on active rows between graph replays.

    `fn(active_hidden, active_rows, eager_ctx)` receives a `(active_rows, hidden)`
    view and returns a tensor of the same shape.
    """

    fn: Callable[[torch.Tensor, int, Any], torch.Tensor]


PiecewiseSegment = GraphSegment | EagerSegment


@dataclasses.dataclass
class _BucketPlan:
    bucket: int
    # Static input and output buffers per GraphSegment index.
    in_bufs: dict[int, torch.Tensor]
    out_bufs: dict[int, torch.Tensor]
    graphs: dict[int, Any]


class PiecewiseGraphRunner:
    """Run a sequence of `GraphSegment` and `EagerSegment` pieces per bucket."""

    def __init__(
        self,
        segments: Sequence[PiecewiseSegment],
        *,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        buckets: tuple[int, ...] = DEFAULT_PIECEWISE_BUCKETS,
        capture_cuda_graphs: bool = True,
    ) -> None:
        if not segments:
            raise ValueError("segments must not be empty")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if not buckets or min(buckets) < 1:
            raise ValueError(f"buckets must contain positive ints, got {buckets}")

        self._segments: tuple[PiecewiseSegment, ...] = tuple(segments)
        self._hidden_size = hidden_size
        self._dtype = dtype
        self._device = torch.device(device)
        self._buckets = tuple(sorted(set(buckets)))
        self._use_cuda_graphs = capture_cuda_graphs and is_cuda_device(self._device)
        self._pool = torch.cuda.graph_pool_handle() if self._use_cuda_graphs else None
        self._plans: dict[int, _BucketPlan] = {}
        self.graph_replays = 0
        self.eager_fallbacks = 0

        for bucket in self._buckets:
            self._plans[bucket] = self._build_bucket(bucket)

    @property
    def buckets(self) -> tuple[int, ...]:
        return self._buckets

    @property
    def max_bucket(self) -> int:
        return self._buckets[-1]

    @property
    def uses_cuda_graphs(self) -> bool:
        return self._use_cuda_graphs

    def _build_bucket(self, bucket: int) -> _BucketPlan:
        in_bufs: dict[int, torch.Tensor] = {}
        out_bufs: dict[int, torch.Tensor] = {}
        graphs: dict[int, Any] = {}

        for idx, segment in enumerate(self._segments):
            if not isinstance(segment, GraphSegment):
                continue
            buf = torch.zeros((bucket, self._hidden_size), dtype=self._dtype, device=self._device)
            in_bufs[idx] = buf
            if not self._use_cuda_graphs:
                continue
            with torch.inference_mode():
                for _ in range(_WARMUP_RUNS):
                    _ = segment.fn(buf)
                torch.cuda.synchronize(self._device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._pool):
                    out = segment.fn(buf)
                out_bufs[idx] = out
                graphs[idx] = graph
        return _BucketPlan(bucket=bucket, in_bufs=in_bufs, out_bufs=out_bufs, graphs=graphs)

    def _select_bucket(self, active_rows: int) -> int | None:
        for bucket in self._buckets:
            if active_rows <= bucket:
                return bucket
        return None

    def run(self, hidden: torch.Tensor, eager_ctx: Any = None) -> torch.Tensor:
        """Run all segments on `(active_rows, hidden_size)` and return the active output."""
        if hidden.dim() != 2 or hidden.shape[1] != self._hidden_size:
            raise ValueError(
                f"expected hidden shape (rows, {self._hidden_size}); got {tuple(hidden.shape)}"
            )
        active = hidden.shape[0]
        if active == 0:
            return hidden.clone()

        bucket = self._select_bucket(active)
        if bucket is None:
            self.eager_fallbacks += 1
            cur = hidden
            with torch.inference_mode():
                for segment in self._segments:
                    if isinstance(segment, GraphSegment):
                        cur = segment.fn(cur)
                    else:
                        cur = segment.fn(cur, active, eager_ctx)
            return cur

        plan = self._plans[bucket]
        cur = hidden
        with torch.inference_mode():
            for idx, segment in enumerate(self._segments):
                if isinstance(segment, GraphSegment):
                    in_buf = plan.in_bufs[idx]
                    in_buf[:active].copy_(cur)
                    if active < bucket:
                        in_buf[active:].zero_()
                    if self._use_cuda_graphs:
                        plan.graphs[idx].replay()
                        self.graph_replays += 1
                        cur = plan.out_bufs[idx][:active]
                    else:
                        out = segment.fn(in_buf)
                        cur = out[:active]
                else:
                    cur = segment.fn(cur, active, eager_ctx)
        return cur.clone()
