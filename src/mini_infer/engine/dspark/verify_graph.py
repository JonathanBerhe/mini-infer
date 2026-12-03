"""Replay a DSpark target verify step from a CUDA graph with hidden-state taps.

DSpark verifies `1 + len(offered)` tokens for one request on every round and
collects tapped hidden states from fixed target layers. Because the target
model runs with `tap_layers`, ordinary `PagedDecodeGraph` and `PagedPrefillGraph`
skip these steps and run eagerly. This module captures one static-step CUDA
graph per verify width (`rows`), fuses the tap concatenation inside the graph,
and replays the whole target forward with one launch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.profiler import record_function

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.flashinfer_backend import plan_static_step
from mini_infer.cache.paged_kv_cache import PagedKVCache, StaticStep
from mini_infer.device import is_cuda_device
from mini_infer.engine.paged_decode_graph import paged_decode_graph_blocker

_WARMUP_STEPS = 2


class DSparkTargetVerifyGraph:
    """Captured batch-1 target verify steps for DSpark, one graph per token count.

    All buckets share one CUDA graph memory pool and one scratch block. The
    captured graph writes K/V into the caller's `PagedKVCache`, runs FlashInfer
    paged attention on a fixed-buffer wrapper, computes all `rows` logits, and
    concatenates the tapped hidden states in config order.
    """

    def __init__(
        self,
        model: Any,
        block_pool: BlockPool,
        device: torch.device | str,
        tap_layers: frozenset[int],
        ordered_taps: list[int],
        *,
        pre_capture_rows: Sequence[int] = (),
    ) -> None:
        blocker = paged_decode_graph_blocker(block_pool, device, "dspark verify graph")
        if blocker is not None:
            raise ValueError(blocker)
        self._model = model
        self._pool = block_pool
        self._device = torch.device(device)
        self._tap_layers = tap_layers
        self._ordered_taps = list(ordered_taps)
        self._scratch_block = block_pool.allocate()
        self._steps: dict[int, StaticStep] = {}
        # (input_ids (1, rows), position_ids (1, rows), pinned host staging (2, rows))
        self._inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._inputs_copied: dict[int, Any] = {}
        self._graphs: dict[int, Any] = {}
        self._logits: dict[int, torch.Tensor] = {}
        self._contexts: dict[int, torch.Tensor] = {}
        self._memory_pool: Any = None
        for rows in sorted(set(pre_capture_rows), reverse=True):
            self._capture(rows)

    def replay(
        self,
        cache: PagedKVCache,
        token_ids: Sequence[int],
        position_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one batch-1 verify step and return static `(logits, context)` views.

        The returned tensors live in static graph output buffers and stay valid
        until the next replay of the same `rows` bucket.
        """
        rows = len(token_ids)
        if rows < 1:
            raise ValueError("verify step requires at least one token")
        if rows not in self._graphs:
            self._capture(rows)
        step = self._steps[rows]
        input_ids, position_ids, staging = self._inputs[rows]
        on_cuda = is_cuda_device(self._device)
        with record_function("dspark_verify_graph.inputs"):
            copied = self._inputs_copied.get(rows)
            if copied is not None:
                copied.synchronize()
            staging[0] = torch.tensor(list(token_ids), dtype=torch.long)
            staging[1] = torch.arange(position_offset, position_offset + rows, dtype=torch.long)
            input_ids.copy_(staging[0].unsqueeze(0), non_blocking=on_cuda)
            position_ids.copy_(staging[1].unsqueeze(0), non_blocking=on_cuda)
            if on_cuda:
                event = torch.cuda.Event()  # type: ignore[no-untyped-call]
                event.record()
                self._inputs_copied[rows] = event
        with torch.inference_mode():
            with record_function("dspark_verify_graph.begin"):
                cache.begin_static_step(step, [0, rows])
            try:
                with record_function("dspark_verify_graph.plan"):
                    plan_static_step(cache, self._device)
                with record_function("dspark_verify_graph.replay"):
                    self._graphs[rows].replay()
            except BaseException:
                cache.end_static_step(publish=False)
                raise
            cache.end_static_step()
        return self._logits[rows], self._contexts[rows]

    def _forward(self, rows: int, cache: PagedKVCache) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids, position_ids, _ = self._inputs[rows]
        sink: dict[int, torch.Tensor] = {}
        logits: torch.Tensor = self._model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=cache,
            cu_seqlens_q=self._steps[rows].qo_indptr,
            tap_layers=self._tap_layers,
            hidden_state_sink=sink,
        )
        context = torch.cat([sink[i] for i in self._ordered_taps], dim=-1)
        return logits, context

    def _capture(self, rows: int) -> None:
        """Warm up and capture one batch-1 verify bucket of `rows` tokens."""
        step = StaticStep.allocate(
            rows, 1, self._scratch_block, self._pool.num_blocks, self._device
        )
        self._steps[rows] = step
        self._inputs[rows] = (
            torch.zeros(1, rows, dtype=torch.long, device=self._device),
            torch.zeros(1, rows, dtype=torch.long, device=self._device),
            torch.zeros(2, rows, dtype=torch.long, pin_memory=True),
        )
        cache = PagedKVCache(self._pool)
        main_stream = torch.cuda.current_stream(self._device)
        side_stream = torch.cuda.Stream(device=self._device)  # type: ignore[no-untyped-call]
        side_stream.wait_stream(main_stream)
        with torch.inference_mode(), torch.cuda.stream(side_stream):
            for _ in range(_WARMUP_STEPS):
                cache.begin_static_step(step, [0])
                try:
                    plan_static_step(cache, self._device)
                    self._forward(rows, cache)
                finally:
                    cache.end_static_step(publish=False)
        main_stream.wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            cache.begin_static_step(step, [0])
            try:
                plan_static_step(cache, self._device)
                with torch.cuda.graph(graph, pool=self._memory_pool):
                    logits, context = self._forward(rows, cache)
                    self._logits[rows] = logits
                    self._contexts[rows] = context
            finally:
                cache.end_static_step(publish=False)
        if self._memory_pool is None:
            self._memory_pool = graph.pool()
        self._graphs[rows] = graph
