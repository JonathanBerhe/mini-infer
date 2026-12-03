"""Host-memory KV block pool for tiered prefix caching and swap preemption.

`HostBlockPool` pre-allocates fixed-size KV blocks in CPU RAM (pinned memory
when backing a CUDA `BlockPool`) and moves blocks between device and host on a
dedicated CUDA copy stream when available.

Two callers share this pool:
1. Tier-2 prefix cache: when `BlockPool.allocate()` evicts an idle GPU prefix
   block, it offloads that block's tensors here. A later request with the same
   prompt prefix promotes the block back to the GPU instead of re-prefilling.
2. Swap preemption: when `ContinuousScheduler` hits mid-step OOM under
   `preemption_mode="swap"`, it swaps a running slot's GPU blocks here and
   swaps them back when GPU blocks free up.
"""

from __future__ import annotations

import dataclasses
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from mini_infer.cache.block_pool import StreamSpec
from mini_infer.device import is_cuda_device
from mini_infer.exceptions import OutOfMemoryError

if TYPE_CHECKING:
    from mini_infer.cache.block_pool import BlockPool


@dataclasses.dataclass(frozen=True)
class _HostPrefixEntry:
    host_block_id: int
    block_hash: bytes
    token_ids: tuple[int, ...]


class HostBlockPool:
    """Pre-allocated host-RAM pool of KV blocks paired with one device `BlockPool`."""

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        layer_streams: Sequence[Sequence[StreamSpec]],
        dtype: torch.dtype,
        pin_memory: bool = False,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.pin_memory = pin_memory
        self._layer_stream_specs: list[list[StreamSpec]] = [
            list(streams) for streams in layer_streams
        ]
        self._storage: list[dict[str, torch.Tensor]] = []
        for streams in self._layer_stream_specs:
            layer_map: dict[str, torch.Tensor] = {}
            for spec in streams:
                layer_map[spec.name] = torch.zeros(
                    num_blocks,
                    block_size,
                    spec.num_kv_heads,
                    spec.head_dim,
                    dtype=dtype,
                    device="cpu",
                    pin_memory=pin_memory,
                )
            self._storage.append(layer_map)

        self._free_list: list[int] = list(range(num_blocks))
        # OrderedDict preserves LRU order: oldest entry at the front.
        self._prefix_entries: OrderedDict[bytes, _HostPrefixEntry] = OrderedDict()
        self._copy_stream: Any = (
            torch.cuda.Stream()  # type: ignore[no-untyped-call]
            if pin_memory and torch.cuda.is_available()
            else None
        )

        # Telemetry counters for benchmarks and unit tests.
        self.offload_count = 0
        self.promote_count = 0
        self.swap_out_count = 0
        self.swap_in_count = 0

    @classmethod
    def for_device_pool(cls, device_pool: BlockPool, *, num_blocks: int) -> HostBlockPool:
        """Build a `HostBlockPool` matching the stream layout of `device_pool`."""
        if device_pool.kv_quant is not None:
            raise NotImplementedError(
                f"HostBlockPool requires kv_quant=None; got kv_quant={device_pool.kv_quant!r}"
            )
        layer_streams = [
            device_pool.stream_specs(layer_idx) for layer_idx in range(device_pool.num_layers)
        ]
        first_tensor = device_pool.storage_for_stream(0, layer_streams[0][0].name)
        pin = is_cuda_device(first_tensor.device)
        return cls(
            num_blocks=num_blocks,
            block_size=device_pool.block_size,
            layer_streams=layer_streams,
            dtype=device_pool.dtype,
            pin_memory=pin,
        )

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_list)

    @property
    def num_cached_prefix_blocks(self) -> int:
        return len(self._prefix_entries)

    def _allocate_host_block(self) -> int:
        if self._free_list:
            return self._free_list.pop()
        if self._prefix_entries:
            _, evicted = self._prefix_entries.popitem(last=False)
            return evicted.host_block_id
        raise OutOfMemoryError("HostBlockPool: no free host blocks available")

    def _copy_device_to_host(
        self, device_pool: BlockPool, gpu_block_id: int, host_block_id: int
    ) -> None:
        if self._copy_stream is not None:
            current = torch.cuda.current_stream()
            self._copy_stream.wait_stream(current)
            with torch.cuda.stream(self._copy_stream):
                for layer_idx, streams in enumerate(self._layer_stream_specs):
                    for spec in streams:
                        src = device_pool.storage_for_stream(layer_idx, spec.name)[gpu_block_id]
                        self._storage[layer_idx][spec.name][host_block_id].copy_(
                            src, non_blocking=True
                        )
            # Synchronize the copy stream so the caller can safely reuse `gpu_block_id`.
            current.wait_stream(self._copy_stream)
            return
        for layer_idx, streams in enumerate(self._layer_stream_specs):
            for spec in streams:
                src = device_pool.storage_for_stream(layer_idx, spec.name)[gpu_block_id]
                self._storage[layer_idx][spec.name][host_block_id].copy_(src)

    def _copy_host_to_device(
        self, device_pool: BlockPool, host_block_id: int, gpu_block_id: int
    ) -> None:
        if self._copy_stream is not None:
            current = torch.cuda.current_stream()
            self._copy_stream.wait_stream(current)
            with torch.cuda.stream(self._copy_stream):
                for layer_idx, streams in enumerate(self._layer_stream_specs):
                    for spec in streams:
                        src = self._storage[layer_idx][spec.name][host_block_id]
                        device_pool.storage_for_stream(layer_idx, spec.name)[gpu_block_id].copy_(
                            src, non_blocking=True
                        )
            current.wait_stream(self._copy_stream)
            return
        for layer_idx, streams in enumerate(self._layer_stream_specs):
            for spec in streams:
                src = self._storage[layer_idx][spec.name][host_block_id]
                device_pool.storage_for_stream(layer_idx, spec.name)[gpu_block_id].copy_(src)

    def offload_prefix_block(
        self,
        device_pool: BlockPool,
        gpu_block_id: int,
        block_hash: bytes,
        token_ids: tuple[int, ...],
    ) -> int | None:
        """Save an evicted GPU prefix block into host RAM.

        Returns the host block id, or None when host RAM holds only pinned swap
        blocks and cannot accept the offload.
        """
        existing = self._prefix_entries.get(block_hash)
        if existing is not None and existing.token_ids == token_ids:
            self._prefix_entries.move_to_end(block_hash)
            return existing.host_block_id
        try:
            host_block_id = self._allocate_host_block()
        except OutOfMemoryError:
            return None
        self._copy_device_to_host(device_pool, gpu_block_id, host_block_id)
        self._prefix_entries[block_hash] = _HostPrefixEntry(
            host_block_id=host_block_id,
            block_hash=block_hash,
            token_ids=token_ids,
        )
        self.offload_count += 1
        return host_block_id

    def lookup_prefix_chain(
        self, block_hashes: Sequence[tuple[bytes, tuple[int, ...]]]
    ) -> list[tuple[bytes, tuple[int, ...], int]]:
        """Return `(block_hash, token_ids, host_block_id)` for consecutive host hits."""
        hits: list[tuple[bytes, tuple[int, ...], int]] = []
        for block_hash, expected_tokens in block_hashes:
            entry = self._prefix_entries.get(block_hash)
            if entry is None or entry.token_ids != expected_tokens:
                break
            hits.append((block_hash, expected_tokens, entry.host_block_id))
        return hits

    def promote_prefix_block(
        self,
        device_pool: BlockPool,
        block_hash: bytes,
        host_block_id: int,
        gpu_block_id: int,
    ) -> None:
        """Copy one cached prefix block from host RAM back into `gpu_block_id`."""
        self._copy_host_to_device(device_pool, host_block_id, gpu_block_id)
        if block_hash in self._prefix_entries:
            self._prefix_entries.move_to_end(block_hash)
        self.promote_count += 1

    def swap_out_blocks(self, device_pool: BlockPool, gpu_block_ids: Sequence[int]) -> list[int]:
        """Copy `gpu_block_ids` into host RAM for preemption. Returns host block ids."""
        host_ids: list[int] = []
        try:
            for _ in gpu_block_ids:
                host_ids.append(self._allocate_host_block())
        except OutOfMemoryError:
            for hid in host_ids:
                self._free_list.append(hid)
            raise
        for gpu_bid, host_bid in zip(gpu_block_ids, host_ids, strict=True):
            self._copy_device_to_host(device_pool, gpu_bid, host_bid)
        self.swap_out_count += len(host_ids)
        return host_ids

    def swap_in_blocks(
        self,
        device_pool: BlockPool,
        host_block_ids: Sequence[int],
        gpu_block_ids: Sequence[int],
    ) -> None:
        """Restore swapped host blocks into `gpu_block_ids` and free the host blocks."""
        if len(host_block_ids) != len(gpu_block_ids):
            raise ValueError(
                f"host_block_ids ({len(host_block_ids)}) and gpu_block_ids "
                f"({len(gpu_block_ids)}) must match in length"
            )
        for host_bid, gpu_bid in zip(host_block_ids, gpu_block_ids, strict=True):
            self._copy_host_to_device(device_pool, host_bid, gpu_bid)
            self._free_list.append(host_bid)
        self.swap_in_count += len(host_block_ids)

    def free_swapped_blocks(self, host_block_ids: Sequence[int]) -> None:
        """Return host swap blocks to the free list without copying back."""
        self._free_list.extend(host_block_ids)
