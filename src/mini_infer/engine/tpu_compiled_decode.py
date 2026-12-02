"""Bucketed `torch.compile(backend="tpu")` decode runner for TorchTPU (ADR-060 Phase 3).

A naive `torch.compile(model, backend="tpu")` call over `PagedKVCache` hits
graph breaks and thousands of XLA recompilations because each decode step runs
Python cache bookkeeping (`append_kv_packed`) and changes the width of
`block_tables` as context grows.

`TpuCompiledDecode` mirrors `PagedDecodeGraph` for TPUs:

1. Host bookkeeping (`PagedKVCache.begin_static_decode`) runs before the
   compiled model forward and fills fixed-shape device buffers (`write_block_ids`,
   `write_slots`, `block_tables`, `seq_lens`) for a `(batch_bucket, page_bucket)`
   pair.
2. Each `(batch_bucket, page_bucket)` pair compiles once through
   `torch.compile(backend="tpu")` against one persistent execution cache handle
   so TorchDynamo sees constant object identity and static tensor shapes across
   every layer and every decode step.
3. Rows above the active batch are padding: they write into one scratch block,
   attend to one token in it, and their logits are discarded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.profiler import record_function

from mini_infer.backends.tpu.torchtpu_ops import (
    ensure_torchtpu_mla_op_registered,
    ensure_torchtpu_pallas_ops_registered,
)
from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.packed_attention import effective_attention_backend
from mini_infer.cache.paged_kv_cache import PagedKVCache, StaticStep
from mini_infer.device import is_tpu_device
from mini_infer.distributed.group import get_world_size
from mini_infer.distributed.linear import RowParallelLinear
from mini_infer.engine.device_tokens import DeviceTokens

DEFAULT_TPU_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
DEFAULT_TPU_PAGE_BUCKETS: tuple[int, ...] = (4, 16, 64, 256)


def _model_is_spmd_safe(model: Any) -> bool:
    """Whether every TP rank runs the exact same ops in `model` for SPMD collective fusion.

    `RowParallelLinear` adds its bias on rank 0 only, which creates rank-0-only
    ops. Models without row-parallel biases (such as Qwen2, Qwen3, Llama, and
    Gemma) are strictly SPMD across all ranks.
    """
    modules_fn = getattr(model, "modules", None)
    if not callable(modules_fn):
        return False
    return not any(
        isinstance(mod, RowParallelLinear) and mod.bias is not None for mod in modules_fn()
    )


def tpu_compiled_decode_blocker(
    block_pool: BlockPool, device: torch.device | str, name: str = "TPU compiled decode"
) -> str | None:
    """Return why `TpuCompiledDecode` cannot serve this pool on this device, or `None`."""
    if not is_tpu_device(device):
        return f"{name} needs a TPU device"
    if (
        effective_attention_backend(block_pool.attention_backend, device, block_pool.kv_quant)
        != "tpu_pallas"
    ):
        return f"{name} needs the `tpu_pallas` attention backend"
    if block_pool.kv_layout != "heads_first":
        return f"{name} needs `kv_layout='heads_first'`"
    if block_pool.kv_quant is not None:
        return f"{name} writes the uncompressed KV pool only"
    return None


@dataclass
class _CompiledBucket:
    """Persistent static buffers and compiled forward for one `(batch, max_pages)` bucket."""

    step: StaticStep
    input_ids: torch.Tensor
    host_input_ids: torch.Tensor
    exec_cache: PagedKVCache
    compiled_fn: Callable[..., torch.Tensor]


class TpuCompiledDecode:
    """Static-shape compiled decode runner for TorchTPU, bucketed by `(batch, max_pages)`.

    Buckets compile lazily on first use so startup does not pay to compile
    unused batch or context-length buckets. Each bucket compiles once and
    replays with zero steady-state XLA recompilations.
    """

    def __init__(
        self,
        model: Any,
        block_pool: BlockPool,
        device: torch.device | str,
        *,
        batch_buckets: tuple[int, ...] = DEFAULT_TPU_BATCH_BUCKETS,
        page_buckets: tuple[int, ...] = DEFAULT_TPU_PAGE_BUCKETS,
        compile_backend: str | None = "tpu",
        fullgraph: bool = False,
        validate_device: bool = True,
    ) -> None:
        if validate_device:
            blocker = tpu_compiled_decode_blocker(block_pool, device)
            if blocker is not None:
                raise ValueError(blocker)
        if not batch_buckets or min(batch_buckets) < 1:
            raise ValueError(f"batch_buckets must be positive integers, got {batch_buckets}")
        if not page_buckets or min(page_buckets) < 1:
            raise ValueError(f"page_buckets must be positive integers, got {page_buckets}")

        # Keep page buckets within the pool's block capacity.
        clamped_pages = sorted({min(p, block_pool.num_blocks) for p in page_buckets})
        self._model = model
        self._pool = block_pool
        self._device = torch.device(device)
        self._batch_buckets = tuple(sorted(set(batch_buckets)))
        self._page_buckets = tuple(clamped_pages)
        self._compile_backend = compile_backend
        self._fullgraph = fullgraph
        self._scratch_block = block_pool.allocate()
        self._entries: dict[tuple[int, int], _CompiledBucket] = {}

        if compile_backend == "tpu":
            from mini_infer.models.blocks.mla import MLAAttention
            from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs

            prepare_tpu_moe_packs(model)
            windows: set[int | None] = {
                spec[1] if isinstance(spec, tuple) else None for spec in block_pool.layer_attention
            }
            for window in windows:
                ensure_torchtpu_pallas_ops_registered(window=window)
            modules_fn = getattr(model, "modules", None)
            if callable(modules_fn):
                mla_eps = {
                    mod.kv_a_layernorm.variance_epsilon
                    for mod in modules_fn()
                    if isinstance(mod, MLAAttention)
                }
                for eps in mla_eps:
                    ensure_torchtpu_mla_op_registered(rms_norm_eps=eps)

    @property
    def buckets(self) -> tuple[int, ...]:
        return self._batch_buckets

    @property
    def page_buckets(self) -> tuple[int, ...]:
        return self._page_buckets

    @property
    def max_batch(self) -> int:
        return self._batch_buckets[-1]

    @property
    def max_pages(self) -> int:
        return self._page_buckets[-1]

    @property
    def compiled_buckets(self) -> tuple[tuple[int, int], ...]:
        """The `(batch, max_pages)` bucket keys compiled so far."""
        return tuple(sorted(self._entries))

    def accepts(self, cu_seqlens_q: list[int], cache: PagedKVCache) -> bool:
        """Whether this decode step fits inside the configured batch and page buckets."""
        batch = len(cu_seqlens_q) - 1
        if not 0 < batch <= self.max_batch:
            return False
        if not all(cu_seqlens_q[i + 1] - cu_seqlens_q[i] == 1 for i in range(batch)):
            return False
        block_size = self._pool.block_size
        seq_lens = cache.seq_lens_list()
        if len(seq_lens) != batch:
            return False
        max_next_pages = max(((seq_len + 1) + block_size - 1) // block_size for seq_len in seq_lens)
        return max_next_pages <= self.max_pages

    def batch_bucket(self, active: int) -> int:
        """Return the smallest batch bucket that holds `active` slots."""
        for batch in self._batch_buckets:
            if batch >= active:
                return batch
        raise ValueError(f"{active} rows exceed the largest batch bucket {self.max_batch}")

    def page_bucket(self, required_pages: int) -> int:
        """Return the smallest page bucket that holds `required_pages` pages."""
        for pages in self._page_buckets:
            if pages >= required_pages:
                return pages
        raise ValueError(f"{required_pages} pages exceed the largest page bucket {self.max_pages}")

    def _get_or_create_bucket(self, batch: int, pages: int) -> _CompiledBucket:
        key = (batch, pages)
        existing = self._entries.get(key)
        if existing is not None:
            return existing

        step = StaticStep.allocate(
            batch,
            batch,
            self._scratch_block,
            self._pool.num_blocks,
            self._device,
            max_pages=pages,
        )
        input_ids = torch.zeros(1, batch, dtype=torch.long, device=self._device)
        host_input_ids = torch.zeros(1, batch, dtype=torch.long)

        # Persistent execution cache handle bound to `step` so TorchDynamo sees
        # one constant `PagedKVCache` and `StaticStep` object across replays.
        exec_cache = PagedKVCache(self._pool)
        exec_cache._static_step = step
        exec_cache._step_cu_seqlens_q_list = step.cu_seqlens_q

        model = self._model
        kv_tensors: tuple[torch.Tensor, ...] = tuple(
            self._pool.storage_for_stream(layer_idx, stream_name)
            for layer_idx in range(self._pool.num_layers)
            for stream_name in self._pool.stream_names(layer_idx)
        )

        def _forward_fn(
            in_ids: torch.Tensor,
            pos_ids: torch.Tensor,
            qo_indptr: torch.Tensor,
            _write_block_ids: torch.Tensor,
            _write_slots: torch.Tensor,
            _block_tables: torch.Tensor,
            _seq_lens: torch.Tensor,
            *_kv_pool_tensors: torch.Tensor,
        ) -> torch.Tensor:
            logits: torch.Tensor = model(
                input_ids=in_ids,
                position_ids=pos_ids,
                past_key_values=exec_cache,
                cu_seqlens_q=qo_indptr,
            )
            return logits

        if self._compile_backend is not None:
            fn_to_compile: Callable[..., torch.Tensor] = _forward_fn
            if (
                self._compile_backend == "tpu"
                and get_world_size() > 1
                and _model_is_spmd_safe(model)
            ):
                tpu_dist_mod = getattr(getattr(torch, "tpu", None), "distributed", None)
                spmd_safe = getattr(tpu_dist_mod, "spmd_safe", None)
                if callable(spmd_safe):
                    fn_to_compile = spmd_safe(fn_to_compile)
            compiled: Callable[..., torch.Tensor] = torch.compile(
                fn_to_compile,
                backend=self._compile_backend,
                fullgraph=self._fullgraph,
            )
        else:
            compiled = _forward_fn

        entry = _CompiledBucket(
            step=step,
            input_ids=input_ids,
            host_input_ids=host_input_ids,
            exec_cache=exec_cache,
            compiled_fn=lambda *args: compiled(*args, *kv_tensors),
        )
        self._entries[key] = entry
        return entry

    def replay(
        self,
        cache: PagedKVCache,
        token_ids: Sequence[int] | DeviceTokens,
        positions: list[int],
    ) -> torch.Tensor:
        """Run one static-shape compiled decode step and return `(1, active, vocab)` logits."""
        active = len(token_ids)
        if len(positions) != active:
            raise ValueError(f"{active} tokens but {len(positions)} positions")

        block_size = self._pool.block_size
        required_pages = max(
            ((seq_len + 1) + block_size - 1) // block_size for seq_len in cache.seq_lens_list()
        )
        batch = self.batch_bucket(active)
        pages = self.page_bucket(required_pages)
        entry = self._get_or_create_bucket(batch, pages)
        step = entry.step

        assert (
            step.block_tables is not None
            and step.seq_lens is not None
            and step.position_ids is not None
            and step.host_position_ids is not None
        )
        with record_function("tpu_decode.inputs"):
            # Rotate to a fresh host staging buffer so a non-blocking H2D copy
            # from the previous step never races with CPU writes.
            step.rotate_staging()
            assert step.host_position_ids is not None
            if active < batch:
                step.host_position_ids.zero_()
            step.host_position_ids[0, :active] = torch.tensor(positions, dtype=torch.int32)
            if isinstance(token_ids, DeviceTokens):
                gathered = token_ids.gather()
                if gathered.dtype != torch.long:
                    gathered = gathered.to(torch.long)
                if active == batch and gathered.is_contiguous():
                    in_ids = gathered.unsqueeze(0)
                else:
                    entry.input_ids[0, :active].copy_(gathered)
                    in_ids = entry.input_ids
            else:
                if active < batch:
                    entry.host_input_ids.zero_()
                entry.host_input_ids[0, :active] = torch.tensor(token_ids, dtype=torch.long)
                entry.input_ids.copy_(
                    entry.host_input_ids, non_blocking=is_tpu_device(self._device)
                )
                in_ids = entry.input_ids

        with torch.inference_mode():
            with record_function("tpu_decode.begin"):
                cache.begin_static_decode(step, active)
            try:
                entry.exec_cache._static_step = step
                entry.exec_cache._step_cu_seqlens_q_list = step.cu_seqlens_q
                with record_function("tpu_decode.forward"):
                    logits = entry.compiled_fn(
                        in_ids,
                        step.position_ids,
                        step.qo_indptr,
                        step.write_block_ids,
                        step.write_slots,
                        step.block_tables,
                        step.seq_lens,
                    )
                out = logits if active == batch else logits[:, :active]
            except BaseException:
                cache.end_static_step(publish=False)
                raise
            cache.end_static_step()
        return out
