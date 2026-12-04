import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch
from transformers import DynamicCache

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.cache.turbo_kernel import (
    fused_materialize_packed_kv,
    supports_fused_kernel,
)
from mini_infer.device import is_cuda_device, is_tpu_device
from mini_infer.exceptions import OutOfMemoryError


@dataclasses.dataclass(frozen=True)
class SwappedSlot:
    """Host-memory snapshot of one preempted `PagedKVCache` slot."""

    host_block_ids: tuple[int, ...]
    num_tokens: int
    prompt_token_ids: tuple[int, ...]


@dataclasses.dataclass
class StaticStep:
    """The fixed device buffers of one captured step: `rows` query rows over `slots` requests.

    A CUDA graph replays the step with the same tensors every time, so the
    per-step index that `append_kv_packed` and `page_index` build must live in
    buffers that `begin_static_step` refills in place. The cache's requests
    take the first slots and their new tokens the first rows. The other slots
    are padding and hold the other rows: their K/V goes into `scratch_block`,
    they attend to it, and the caller drops their logits. A decode step has as
    many rows as slots, one row per slot.

    `flat` holds every integer buffer on the device and `staging` is its host
    twin (pinned on CUDA), so one copy per step moves them all. The views
    `write_block_ids` and `write_slots` (one entry per row), `qo_indptr`,
    `indptr`, `indices` and `last_page_len` slice `flat`. `indices` has room
    for `capacity` pages: the pool's block count, plus a scratch page for each
    padding slot and each block of padding rows.
    """

    rows: int
    slots: int
    scratch_block: int
    capacity: int
    flat: torch.Tensor
    staging: torch.Tensor
    write_block_ids: torch.Tensor
    write_slots: torch.Tensor
    qo_indptr: torch.Tensor
    indptr: torch.Tensor
    indices: torch.Tensor
    last_page_len: torch.Tensor
    # Pinned host views of `qo_indptr`, `indptr` and `last_page_len` inside
    # `staging`. FlashInfer reads the boundaries on the host when it plans, and
    # host tensors spare it a copy back from the device that waits for the GPU.
    host_qo_indptr: torch.Tensor
    host_indptr: torch.Tensor
    host_last_page_len: torch.Tensor
    # The query boundaries of the step in progress, padding slots included.
    cu_seqlens_q: list[int]
    # The cache's requests and their new tokens in the step in progress.
    active: int = 0
    active_rows: int = 0
    # The attention parameters the FlashInfer backend planned with, recorded on
    # the first eager run of the step and reused to plan before each replay.
    plan_params: tuple[Any, ...] | None = None
    # Per-(window, kv_heads, head_dim) attention parameters for hybrid/heterogeneous models.
    plan_params_by_window: dict[Any, tuple[Any, ...]] = dataclasses.field(default_factory=dict)
    # A CUDA event after the last copy out of `staging`; None on other devices.
    copy_done: Any = None
    # Optional TPU Pallas static-step views inside `flat` and `staging`
    # (allocated only when `max_pages > 0`). Packing them at the tail of `flat`
    # keeps `max_pages == 0` (CUDA) unchanged while letting TPU move all step
    # metadata in one host-to-device copy.
    max_pages: int = 0
    block_tables: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    host_block_tables: torch.Tensor | None = None
    host_seq_lens: torch.Tensor | None = None
    host_position_ids: torch.Tensor | None = None
    # Host staging ring for non-blocking TPU H2D transfers so pipelined steps
    # never overwrite a host staging buffer while DMA is still reading it.
    staging_ring: tuple[torch.Tensor, ...] = ()
    staging_idx: int = 0

    def rotate_staging(self) -> None:
        """Switch `staging` and its host views to the next ring buffer on TPU."""
        if len(self.staging_ring) <= 1:
            return
        self.staging_idx = (self.staging_idx + 1) % len(self.staging_ring)
        buf = self.staging_ring[self.staging_idx]
        qo_end = 2 * self.rows + self.slots + 1
        indptr_end = qo_end + self.slots + 1
        indices_end = indptr_end + self.capacity
        last_page_end = indices_end + self.slots
        self.staging = buf
        self.host_qo_indptr = buf[2 * self.rows : qo_end]
        self.host_indptr = buf[qo_end:indptr_end]
        self.host_last_page_len = buf[indices_end:last_page_end]
        if self.max_pages > 0:
            bt_end = last_page_end + self.slots * self.max_pages
            sl_end = bt_end + self.slots
            pos_end = sl_end + self.rows
            self.host_block_tables = buf[last_page_end:bt_end].view(self.slots, self.max_pages)
            self.host_seq_lens = buf[bt_end:sl_end]
            self.host_position_ids = buf[sl_end:pos_end].view(1, self.rows)

    @property
    def padded(self) -> bool:
        """Whether the step in progress has padding slots or padding rows."""
        return self.active < self.slots or self.active_rows < self.rows

    @classmethod
    def allocate(
        cls,
        rows: int,
        slots: int,
        scratch_block: int,
        num_blocks: int,
        device: torch.device,
        *,
        max_pages: int = 0,
    ) -> "StaticStep":
        if not 0 < slots <= rows:
            raise ValueError(f"a step needs 0 < slots <= rows, got {slots} slots and {rows} rows")
        if max_pages < 0:
            raise ValueError(f"max_pages must be non-negative, got {max_pages}")
        capacity = num_blocks + slots + rows
        qo_end = 2 * rows + slots + 1
        indptr_end = qo_end + slots + 1
        indices_end = indptr_end + capacity
        last_page_end = indices_end + slots
        bt_end = last_page_end + slots * max_pages
        sl_end = bt_end + slots
        pos_end = sl_end + rows
        length = pos_end if max_pages > 0 else last_page_end
        on_cuda = is_cuda_device(device)
        flat = torch.zeros(length, dtype=torch.int32, device=device)
        staging = torch.zeros(length, dtype=torch.int32, pin_memory=on_cuda)
        # One row per slot and the rest in the last slot, as an empty capture lays them out.
        cu_seqlens_q = [*range(slots), rows]
        flat[2 * rows : qo_end] = torch.tensor(cu_seqlens_q, dtype=torch.int32)
        staging[2 * rows : qo_end] = torch.tensor(cu_seqlens_q, dtype=torch.int32)

        block_tables: torch.Tensor | None = None
        seq_lens: torch.Tensor | None = None
        position_ids: torch.Tensor | None = None
        host_block_tables: torch.Tensor | None = None
        host_seq_lens: torch.Tensor | None = None
        host_position_ids: torch.Tensor | None = None
        staging_ring: tuple[torch.Tensor, ...] = ()
        if max_pages > 0:
            host_block_tables = staging[last_page_end:bt_end].view(slots, max_pages)
            host_seq_lens = staging[bt_end:sl_end]
            host_position_ids = staging[sl_end:pos_end].view(1, rows)
            host_block_tables.fill_(scratch_block)
            host_seq_lens.fill_(1)
            flat.copy_(staging, non_blocking=on_cuda)
            block_tables = flat[last_page_end:bt_end].view(slots, max_pages)
            seq_lens = flat[bt_end:sl_end]
            position_ids = flat[sl_end:pos_end].view(1, rows)
            staging_ring = (staging, staging.clone(), staging.clone(), staging.clone())

        return cls(
            rows=rows,
            slots=slots,
            scratch_block=scratch_block,
            capacity=capacity,
            flat=flat,
            staging=staging,
            write_block_ids=flat[:rows],
            write_slots=flat[rows : 2 * rows],
            qo_indptr=flat[2 * rows : qo_end],
            indptr=flat[qo_end:indptr_end],
            indices=flat[indptr_end:indices_end],
            last_page_len=flat[indices_end:last_page_end],
            host_qo_indptr=staging[2 * rows : qo_end],
            host_indptr=staging[qo_end:indptr_end],
            host_last_page_len=staging[indices_end:last_page_end],
            cu_seqlens_q=cu_seqlens_q,
            max_pages=max_pages,
            block_tables=block_tables,
            seq_lens=seq_lens,
            position_ids=position_ids,
            host_block_tables=host_block_tables,
            host_seq_lens=host_seq_lens,
            host_position_ids=host_position_ids,
            staging_ring=staging_ring,
        )


class PagedKVCache(DynamicCache):  # type: ignore[misc]
    """Paged KV cache that natively holds state for B requests.

    A fresh cache has `batch_size=0`. Each `add_request_slot()` appends a new
    request with its own block list and seq_len; `remove_request(batch_idx)`
    frees its blocks and shifts later indices down by one. The patched Qwen2
    attention reads per-request `block_tables_per_request_tensor()` and
    `seq_lens_list()` and dispatches `paged_attention_decode_batched(...)`,
    so a single forward pass over `(B, 1)` decode tokens works without any
    further plumbing.

    `update()` still satisfies HF's `Cache` contract for the prefill path
    (called by HF's stock attention when q_len > 1, B always 1 in our flow);
    it materializes per-request K/V padded to `max_seq_len` when B > 1 so
    HF's attention can mask via `attention_mask`. The hot decode path bypasses
    `update()` entirely and uses `append_kv()`.

    Prefix caching: if the underlying `BlockPool` was constructed with a
    `PrefixCache`, `add_request_slot(prompt_token_ids=...)` looks up cached
    block-hash chains and pre-populates the slot's blocks (with refcounts
    held in the prefix cache). On the last layer of each step's
    `append_kv_packed`, blocks that just filled with prompt tokens are
    published into the prefix cache so future requests can hit them.
    """

    def __init__(self, pool: BlockPool) -> None:
        super().__init__()
        self._pool = pool
        self._prefix_cache = pool.prefix_cache
        self._block_ids: list[list[int]] = []
        self._num_tokens: list[int] = []
        # Per-slot tracking for prefix-cache publish. Empty/0/None when prefix
        # caching is disabled OR when the slot was created without a prompt
        # (e.g., the legacy single-request prefill cache).
        self._slot_prompt_tokens: list[list[int]] = []
        self._slot_num_published: list[int] = []
        self._slot_parent_hash: list[bytes | None] = []
        # NVFP4 mode keeps a per-slot bf16 shadow of the slot's currently-
        # active (last) block across all (layer, side). The shadow is the
        # only place we hold bf16 K/V long enough to re-quantize the page
        # whenever a new token lands in it. Allocated lazily on first
        # write per slot; reset when the slot's active block changes.
        self._nvfp4_shadow: list[torch.Tensor | None] = []
        self._nvfp4_shadow_block_id: list[int | None] = []
        # Per-step host state that every layer of a step reuses. Reading a
        # device tensor on the host (`int(t)`, `t.tolist()`) or copying a host
        # list to the device makes the CPU wait for the GPU. Done once per
        # layer, that stalls the GPU dozens of times per token on MPS.
        # `_layout_changed` drops the indices when slot lengths or block ids
        # change.
        self._step_cu_seqlens_q: torch.Tensor | None = None
        self._step_cu_seqlens_q_list: list[int] = []
        # (cu_seqlens_q, device, pool block ids, pool slots) of this step's new tokens.
        self._write_index: tuple[list[int], torch.device, torch.Tensor, torch.Tensor] | None = None
        # (device, pool block ids, pool slots, cu_seqlens_k) of every cached token.
        self._gather_index: tuple[torch.device, torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            None
        )
        # (device, page indptr, page indices, last page lengths) of every cached token.
        self._page_index: tuple[torch.device, torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            None
        )
        # (device, block_ids, offsets, valid, cu_seqlens_k) cached across layers for turbo3 reads.
        self._turbo3_task_index: (
            tuple[torch.device, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        # The captured step in progress, if any (see `begin_static_step`), and a
        # count of layout changes that a kernel plan can key on.
        self._static_step: StaticStep | None = None
        self._layout_serial = 0

    @property
    def batch_size(self) -> int:
        return len(self._num_tokens)

    @property
    def layout_serial(self) -> int:
        """Counts the layout changes; two reads with the same value saw the same layout."""
        return self._layout_serial

    @property
    def static_step(self) -> "StaticStep | None":
        """The captured step in progress, between `begin_static_step` and `end_static_step`."""
        return self._static_step

    def add_request_slot(self, prompt_token_ids: list[int] | None = None) -> int:
        """Append a request slot; returns its batch_idx.

        If `prompt_token_ids` is provided AND the pool has a prefix cache, the
        slot is pre-populated with cached blocks for any matching prompt prefix.
        On return, `self._num_tokens[batch_idx]` reflects how many tokens are
        already in the slot's K/V cache (zero if no hit, or no prefix cache).

        The "last-token rule": if the entire prompt is cached, we drop the last
        cached block so that at least one token of the prompt remains
        unprocessed. The scheduler relies on running forward over at least one
        token to obtain logits for the next sample; if everything is cached,
        there is nothing to run.
        """
        self._layout_changed()
        self._num_tokens.append(0)
        self._block_ids.append([])
        self._slot_prompt_tokens.append(list(prompt_token_ids) if prompt_token_ids else [])
        self._slot_num_published.append(0)
        self._slot_parent_hash.append(None)
        self._nvfp4_shadow.append(None)
        self._nvfp4_shadow_block_id.append(None)
        batch_idx = self.batch_size - 1

        if not prompt_token_ids or self._prefix_cache is None:
            return batch_idx

        chain = PrefixCache.compute_block_hashes(prompt_token_ids, self._pool.block_size)
        if not chain:
            return batch_idx

        # Last-token rule: leave at least one token un-prefilled so the
        # scheduler's first forward over this slot produces logits.
        max_cached_blocks = len(chain)
        if max_cached_blocks * self._pool.block_size >= len(prompt_token_ids):
            max_cached_blocks -= 1
        if max_cached_blocks <= 0:
            return batch_idx

        matched = self._prefix_cache.lookup(chain[:max_cached_blocks])
        slot_blocks: list[int] = []
        for block_id in matched:
            self._prefix_cache.incref(block_id)
            slot_blocks.append(block_id)

        # Tier-2 prefix promotion: check HostBlockPool for blocks right after
        # the GPU prefix match and copy them back into fresh GPU blocks.
        host_pool = self._pool.host_pool
        if host_pool is not None and len(slot_blocks) < max_cached_blocks:
            remaining = chain[len(slot_blocks) : max_cached_blocks]
            host_hits = host_pool.lookup_prefix_chain(remaining)
            for block_hash, token_ids, host_block_id in host_hits:
                try:
                    gpu_block_id = self._pool.allocate()
                except OutOfMemoryError:
                    break
                host_pool.promote_prefix_block(self._pool, block_hash, host_block_id, gpu_block_id)
                canonical_id, was_dup = self._prefix_cache.publish(
                    block_hash, token_ids, gpu_block_id
                )
                if was_dup:
                    self._pool.free(gpu_block_id)
                slot_blocks.append(canonical_id)

        if not slot_blocks:
            return batch_idx

        num_cached_blocks = len(slot_blocks)
        self._block_ids[batch_idx] = slot_blocks
        self._num_tokens[batch_idx] = num_cached_blocks * self._pool.block_size
        self._slot_num_published[batch_idx] = num_cached_blocks
        self._slot_parent_hash[batch_idx] = chain[num_cached_blocks - 1][0]
        return batch_idx

    def swap_out_slot(self, batch_idx: int) -> SwappedSlot:
        """Copy `batch_idx`'s GPU blocks to `HostBlockPool` and remove its GPU slot."""
        host_pool = self._pool.host_pool
        if host_pool is None:
            raise RuntimeError("swap_out_slot requires a BlockPool with an attached HostBlockPool")
        if not 0 <= batch_idx < self.batch_size:
            raise IndexError(f"batch_idx={batch_idx} out of range for batch_size={self.batch_size}")
        gpu_blocks = list(self._block_ids[batch_idx])
        num_tokens = self._num_tokens[batch_idx]
        prompt_tokens = tuple(self._slot_prompt_tokens[batch_idx])
        host_ids = host_pool.swap_out_blocks(self._pool, gpu_blocks)
        self.remove_request(batch_idx)
        return SwappedSlot(
            host_block_ids=tuple(host_ids),
            num_tokens=num_tokens,
            prompt_token_ids=prompt_tokens,
        )

    def swap_in_slot(self, swapped: SwappedSlot) -> int:
        """Allocate fresh GPU blocks, copy `swapped` back from host RAM, and return `batch_idx`."""
        host_pool = self._pool.host_pool
        if host_pool is None:
            raise RuntimeError("swap_in_slot requires a BlockPool with an attached HostBlockPool")
        gpu_ids: list[int] = []
        try:
            for _ in swapped.host_block_ids:
                gpu_ids.append(self._pool.allocate())
        except OutOfMemoryError:
            for bid in gpu_ids:
                self._pool.free(bid)
            raise
        host_pool.swap_in_blocks(self._pool, swapped.host_block_ids, gpu_ids)
        self._layout_changed()
        self._block_ids.append(gpu_ids)
        self._num_tokens.append(swapped.num_tokens)
        self._slot_prompt_tokens.append(list(swapped.prompt_token_ids))
        # Restored swap blocks stay private to this slot so `remove_request` frees them cleanly.
        self._slot_num_published.append(0)
        self._slot_parent_hash.append(None)
        self._nvfp4_shadow.append(None)
        self._nvfp4_shadow_block_id.append(None)
        return self.batch_size - 1

    def remove_request(self, batch_idx: int) -> None:
        """Free this request's blocks and remove its slot. Shifts later indices down by 1."""
        if not 0 <= batch_idx < self.batch_size:
            raise IndexError(f"batch_idx={batch_idx} out of range for batch_size={self.batch_size}")
        self._layout_changed()
        for block_id in self._block_ids[batch_idx]:
            self._pool.free(block_id)
        self._block_ids.pop(batch_idx)
        self._num_tokens.pop(batch_idx)
        self._slot_prompt_tokens.pop(batch_idx)
        self._slot_num_published.pop(batch_idx)
        self._slot_parent_hash.pop(batch_idx)
        self._nvfp4_shadow.pop(batch_idx)
        self._nvfp4_shadow_block_id.pop(batch_idx)

    def truncate_to(self, batch_idx: int, new_seq_len: int) -> None:
        """Roll back this slot to `new_seq_len`; free blocks beyond the new boundary.

        Frees blocks whose entire token range lies past `new_seq_len`. The
        block that contains `new_seq_len` is kept (its tail K/V values become
        stale and will be overwritten by the next append).

        Idempotent at the current length. Raises `ValueError` if asked to
        grow, or if the truncation would land inside a published prompt block
        (the block's K/V is shared with other slots via the prefix cache; we
        can't rewrite part of it on a later append without corrupting the
        cached entry).

        Common use: speculative decoding rolls back after rejected draft
        candidates. Spec-decode only truncates within decode-time blocks
        (never published), so the published-block guard never trips in that
        flow; it's a safety net for general use.
        """
        if not 0 <= batch_idx < self.batch_size:
            raise IndexError(f"batch_idx={batch_idx} out of range for batch_size={self.batch_size}")
        current = self._num_tokens[batch_idx]
        if new_seq_len < 0:
            raise ValueError(f"new_seq_len={new_seq_len} must be non-negative")
        if new_seq_len > current:
            raise ValueError(
                f"truncate_to(new_seq_len={new_seq_len}) > current {current}; "
                "truncation only shrinks"
            )
        if new_seq_len == current:
            return

        block_size = self._pool.block_size
        published_threshold = self._slot_num_published[batch_idx] * block_size
        if new_seq_len < published_threshold:
            raise ValueError(
                f"truncate_to(new_seq_len={new_seq_len}) lands inside a published "
                f"prompt block (published_threshold={published_threshold}); refusing "
                "to avoid corrupting the cache entry's K/V"
            )

        self._layout_changed()
        required_blocks = (new_seq_len + block_size - 1) // block_size
        blocks_to_free = self._block_ids[batch_idx][required_blocks:]
        self._block_ids[batch_idx] = self._block_ids[batch_idx][:required_blocks]
        for block_id in blocks_to_free:
            self._pool.free(block_id)
        self._num_tokens[batch_idx] = new_seq_len

    def merge_request(self, other: "PagedKVCache") -> int:
        """Absorb a single-request cache from prefill. Returns the new batch_idx in self.

        Transfers ownership of `other`'s blocks; `other` is cleared so its `free()`
        becomes a no-op. The blocks themselves stay allocated (now owned by `self`).
        """
        if other.batch_size != 1:
            raise ValueError(f"merge_request expects batch_size=1, got {other.batch_size}")
        if other._pool is not self._pool:
            raise ValueError("cannot merge caches backed by different pools")
        self._layout_changed()
        other._layout_changed()
        self._block_ids.append(other._block_ids[0])
        self._num_tokens.append(other._num_tokens[0])
        self._slot_prompt_tokens.append(other._slot_prompt_tokens[0])
        self._slot_num_published.append(other._slot_num_published[0])
        self._slot_parent_hash.append(other._slot_parent_hash[0])
        self._nvfp4_shadow.append(other._nvfp4_shadow[0])
        self._nvfp4_shadow_block_id.append(other._nvfp4_shadow_block_id[0])
        other._block_ids = []
        other._num_tokens = []
        other._slot_prompt_tokens = []
        other._slot_num_published = []
        other._slot_parent_hash = []
        other._nvfp4_shadow = []
        other._nvfp4_shadow_block_id = []
        return len(self._num_tokens) - 1

    def block_ids_for_request(self, batch_idx: int) -> list[int]:
        """Return a copy of the block-id list for one request."""
        return list(self._block_ids[batch_idx])

    def block_tables_per_request_tensor(
        self, device: torch.device | str, dtype: torch.dtype = torch.int32
    ) -> list[torch.Tensor]:
        """Per-request 1D block-id tensors on `device` for the batched paged kernel."""
        return [torch.tensor(ids, device=device, dtype=dtype) for ids in self._block_ids]

    def seq_lens_list(self) -> list[int]:
        return list(self._num_tokens)

    def block_table_padded(
        self, device: torch.device | str, dtype: torch.dtype = torch.int32
    ) -> torch.Tensor:
        """Padded `(B, max_blocks)` block-id tensor for FlashAttention's paged varlen API.

        Each row is one request's block IDs, padded with zeros to `max_blocks`.
        FA's varlen + `block_table` path uses `cache_seqlens` (from
        `seq_lens_tensor`) to know how many of each row's slots are real, so
        the zero padding is never read.
        """
        if not self._block_ids:
            return torch.zeros((0, 0), device=device, dtype=dtype)
        max_blocks = max(len(ids) for ids in self._block_ids)
        if max_blocks == 0:
            return torch.zeros((self.batch_size, 0), device=device, dtype=dtype)
        table = torch.zeros((self.batch_size, max_blocks), device=device, dtype=dtype)
        for batch_idx, ids in enumerate(self._block_ids):
            if ids:
                table[batch_idx, : len(ids)] = torch.tensor(ids, device=device, dtype=dtype)
        return table

    def seq_lens_tensor(
        self, device: torch.device | str, dtype: torch.dtype = torch.int32
    ) -> torch.Tensor:
        """Per-request seq_lens as a `(B,)` tensor on `device`."""
        return torch.tensor(self._num_tokens, device=device, dtype=dtype)

    def cu_seqlens_q_list(self, cu_seqlens_q: torch.Tensor) -> list[int]:
        """This step's `cu_seqlens_q` as a host list.

        Every layer of a step passes the same tensor object, so only the first
        call reads it from the device. Layer 0 of `append_kv_packed` always
        reads it again, so a tensor that a caller updates in place between
        steps stays correct.
        """
        if self._static_step is not None:
            return self._static_step.cu_seqlens_q
        if cu_seqlens_q is not self._step_cu_seqlens_q:
            return self._read_cu_seqlens_q(cu_seqlens_q)
        return self._step_cu_seqlens_q_list

    def cu_seqlens_k_list(self) -> list[int]:
        """Cumulative K lengths `[0, len_0, len_0 + len_1, ...]` as a host list."""
        cu_seqlens_k = [0]
        for seq_len in self._num_tokens:
            cu_seqlens_k.append(cu_seqlens_k[-1] + seq_len)
        return cu_seqlens_k

    def pool_storage_for_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(K_pool, V_pool)` slices for one layer, shape
        `(num_blocks, block_size, num_kv_heads_l, head_dim_l)` each.

        Used by FA's paged varlen path to read K/V directly from blocks.
        Compressed-mode pools don't expose direct bf16 storage; the FA
        paged path is unsupported there and the dispatcher should fall
        back to the materialized path.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError(
                "pool_storage_for_layer is uncompressed-only; "
                f"got kv_quant={self._pool.kv_quant!r}. The FA paged path "
                "doesn't support compressed K/V; use the materialized path."
            )
        return self._pool.storage_for_layer(layer_idx)

    def pool_storage_for_stream(self, layer_idx: int, stream_name: str) -> torch.Tensor:
        """Return one named stream's pool storage for a layer, shape
        `(num_blocks, block_size, num_heads_s, head_dim_s)`.

        The named-stream counterpart of `pool_storage_for_layer`, for kernels
        that read a non-legacy layout (e.g. MiniMax-M3's `k`/`v`/`index_k`
        streams) directly from blocks via the block table.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError(
                "pool_storage_for_stream is uncompressed-only; "
                f"got kv_quant={self._pool.kv_quant!r}. Kernel paged paths "
                "don't support compressed K/V; use the materialized path."
            )
        return self._pool.storage_for_stream(layer_idx, stream_name)

    def materialize_packed_kv(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Gather per-request K/V from blocks into packed (varlen) form.

        Returns `(K_packed, V_packed, cu_seqlens_k, max_seqlen_k)`:
          K_packed, V_packed : `(total_k, num_kv_heads, head_dim)` — every request's
              full K/V history concatenated along dim 0, no padding.
          cu_seqlens_k       : `(batch_size + 1,)` int32 cumulative K boundaries on
              the same device as the pool storage.
          max_seqlen_k       : longest per-request seq_len (used by FlashAttention).

        This is the packed counterpart of `_materialize`, which pads to a 4D
        rectangular tensor for HF's stock attention. The packed form is what
        `flash_attn_varlen_func` and our PyTorch reference both consume.

        Compressed pool (`kv_quant="turbo4"`): per-block read goes through
        `pool.read_compressed_block`, which decompresses + inverse-rotates
        each block back to bf16 before slicing the relevant prefix.
        """
        step = self._static_step
        if step is not None and step.padded:
            raise RuntimeError(
                "a padded static step reads its K/V through FlashInfer, "
                "not through materialize_packed_kv"
            )
        num_kv_heads = self._pool.num_kv_heads_for_layer(layer_idx)
        head_dim = self._pool.head_dim_for_layer(layer_idx)
        block_size = self._pool.block_size
        dtype = self._pool.dtype
        if self._pool.kv_quant is None:
            device = self._pool.storage_for_layer(layer_idx)[0].device
        elif self._pool.kv_quant == "fp8":
            assert self._pool._fp8_storage is not None
            device = self._pool._fp8_storage.device
        elif self._pool.kv_quant == "nvfp4":
            assert self._pool._nvfp4_storage is not None
            device = self._pool._nvfp4_storage.device
        else:
            assert self._pool._compressed_storage is not None
            device = self._pool._compressed_storage.device

        seq_lens = self._num_tokens
        if not seq_lens or all(seq_len == 0 for seq_len in seq_lens):
            empty_kv = torch.empty((0, num_kv_heads, head_dim), dtype=dtype, device=device)
            cu_seqlens_k = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
            return empty_kv, empty_kv, cu_seqlens_k, 0

        if self._pool.kv_quant is None:
            # Uncompressed fast path: one gather from pool storage, with an
            # index that every layer of the step shares.
            k_pool, v_pool = self._pool.storage_for_layer(layer_idx)
            block_ids, slots, cu_seqlens_k = self._step_gather_index(device)
            if self._pool.kv_layout == "heads_first":
                k_out = k_pool[:, block_ids, slots].transpose(0, 1)
                v_out = v_pool[:, block_ids, slots].transpose(0, 1)
                return k_out, v_out, cu_seqlens_k, max(seq_lens)
            return k_pool[block_ids, slots], v_pool[block_ids, slots], cu_seqlens_k, max(seq_lens)

        cu_seqlens_k_list = self.cu_seqlens_k_list()
        total_k = cu_seqlens_k_list[-1]

        key_packed = torch.empty((total_k, num_kv_heads, head_dim), dtype=dtype, device=device)
        value_packed = torch.empty_like(key_packed)

        if self._pool.kv_quant == "turbo3" and supports_fused_kernel(device):
            # Fused fast path: a single Triton kernel per K/V replaces the
            # per-block Python loop below. Cache task tensors once per step
            # so every layer reuses them without per-layer H2D copies.
            task_block_ids_t, task_offsets_t, task_valid_t, cu_seqlens_k = self._step_turbo3_tasks(
                device
            )
            fused_materialize_packed_kv(
                self._pool,
                layer_idx,
                task_block_ids=task_block_ids_t,
                task_offsets=task_offsets_t,
                task_valid=task_valid_t,
                key_out=key_packed,
                value_out=value_packed,
            )
            return key_packed, value_packed, cu_seqlens_k, max(seq_lens)

        cu_seqlens_k = torch.tensor(cu_seqlens_k_list, dtype=torch.int32, device=device)

        if self._pool.kv_quant == "fp8":
            # FP8 path used by the CPU/MPS reference fallback (the CUDA
            # FlashInfer path skips materialize entirely). Dequant per
            # request: gather fp8 K/V, cast to fp32, multiply by per-head
            # scale, cast to the pool's bf16/fp16 dtype.
            assert self._pool._fp8_storage is not None
            assert self._pool._fp8_scales is not None
            for batch_idx in range(self.batch_size):
                seq_len = seq_lens[batch_idx]
                if seq_len == 0:
                    continue
                offset = cu_seqlens_k_list[batch_idx]
                positions = torch.arange(seq_len, device=device)
                block_ids_lookup = torch.tensor(self._block_ids[batch_idx], device=device)
                block_ids_per_pos = block_ids_lookup[positions // block_size]
                slots_per_pos = positions % block_size
                k_fp8 = self._pool._fp8_storage[layer_idx, 0, block_ids_per_pos, slots_per_pos]
                v_fp8 = self._pool._fp8_storage[layer_idx, 1, block_ids_per_pos, slots_per_pos]
                k_scale = self._pool._fp8_scales[layer_idx, 0]  # (num_kv_heads,)
                v_scale = self._pool._fp8_scales[layer_idx, 1]
                key_packed[offset : offset + seq_len] = (
                    k_fp8.to(torch.float32) * k_scale.view(1, -1, 1)
                ).to(dtype)
                value_packed[offset : offset + seq_len] = (
                    v_fp8.to(torch.float32) * v_scale.view(1, -1, 1)
                ).to(dtype)
        elif self._pool.kv_quant == "nvfp4":
            # NVFP4 path: paged storage is read directly by FlashInfer's
            # attention kernel; the bf16 materialize path is only used by
            # CPU/MPS reference fallbacks that the FlashInfer-required
            # nvfp4 mode never reaches. We raise here rather than silently
            # return zeros so a misrouted call surfaces fast.
            raise NotImplementedError(
                "materialize_packed_kv is not supported for kv_quant='nvfp4': "
                "FlashInfer reads paged FP4 storage directly via the attention "
                "kernel, and FlashInfer does not currently expose a working "
                "paged-FP4 dequant helper for the bf16 fallback path."
            )
        else:
            # Compressed slow path: read each block (dequant + inverse-rotate),
            # then slice the seq_len-bounded prefix into the packed output.
            # Hit on non-CUDA, missing Triton, or kv_quant=="turbo4".
            for batch_idx in range(self.batch_size):
                seq_len = seq_lens[batch_idx]
                if seq_len == 0:
                    continue
                offset = cu_seqlens_k_list[batch_idx]
                pos_in_packed = 0
                num_blocks_used = (seq_len + block_size - 1) // block_size
                for block_idx_in_slot in range(num_blocks_used):
                    block_id = self._block_ids[batch_idx][block_idx_in_slot]
                    full_block_k = self._pool.read_compressed_block(layer_idx, 0, block_id)
                    full_block_v = self._pool.read_compressed_block(layer_idx, 1, block_id)
                    # How many slots of this block contain valid data.
                    block_start = block_idx_in_slot * block_size
                    valid_in_block = min(block_size, seq_len - block_start)
                    key_packed[offset + pos_in_packed : offset + pos_in_packed + valid_in_block] = (
                        full_block_k[:valid_in_block]
                    )
                    value_packed[
                        offset + pos_in_packed : offset + pos_in_packed + valid_in_block
                    ] = full_block_v[:valid_in_block]
                    pos_in_packed += valid_in_block

        return key_packed, value_packed, cu_seqlens_k, max(seq_lens)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # key_states / value_states shape: (B, num_kv_heads, new_seq_len, head_dim).
        # HF Cache contract: write the new K/V and return full materialized history.
        # In our flow, this path is hit only for prefill (q_len > 1, always B=1) since
        # the patched decode bypasses `update()`. The B > 1 branch is here only for
        # safety against future code paths that hit it.
        self.append_kv(key_states, value_states, layer_idx)
        return self._materialize(layer_idx)

    def append_kv(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> None:
        """Write new K/V into block storage without materializing.

        Uniform-length wrapper around `append_kv_packed`. Input shape
        `(B, num_kv_heads, new_seq_len, head_dim)` with B == cache.batch_size and
        the same `new_seq_len` for every request. For prefill, B=1 and
        new_seq_len=prompt_len; for batched decode, B=batch_size and new_seq_len=1.

        Use `append_kv_packed` directly when slots receive different numbers of
        new tokens in the same step (chunked prefill mixed with decoders).
        """
        b_in = key_states.shape[0]
        new_seq_len = key_states.shape[2]
        if b_in != self.batch_size:
            raise ValueError(
                f"append_kv: input batch={b_in} but cache batch_size={self.batch_size}"
            )
        # Convert (B, num_kv_heads, new_seq_len, head_dim) to packed
        # (B * new_seq_len, num_kv_heads, head_dim) with batch-major ordering, so
        # request b's tokens occupy packed indices [b*N, (b+1)*N).
        num_kv_heads = key_states.shape[1]
        head_dim = key_states.shape[3]
        packed_k = key_states.transpose(1, 2).reshape(-1, num_kv_heads, head_dim)
        packed_v = value_states.transpose(1, 2).reshape(-1, num_kv_heads, head_dim)
        cu_seqlens_q_new = torch.arange(
            0,
            (self.batch_size + 1) * new_seq_len,
            new_seq_len,
            dtype=torch.int32,
            device=key_states.device,
        )
        self.append_kv_packed(packed_k, packed_v, cu_seqlens_q_new, layer_idx)

    def append_kv_packed(
        self,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
        layer_idx: int,
    ) -> None:
        """Write new K/V to per-slot positions in packed (varlen) form.

        Each batch slot receives `cu_seqlens_q_new[batch_idx + 1] -
        cu_seqlens_q_new[batch_idx]` new tokens this step (zero is allowed and
        means "no append for that slot"). The packed K/V tensors have all new
        tokens concatenated along the leading dim; `cu_seqlens_q_new` slices
        them per-slot.

        Shapes:
          packed_k, packed_v : (total_new_tokens, num_kv_heads, head_dim)
          cu_seqlens_q_new   : (batch_size + 1,) int, monotonically non-decreasing

        Block allocation only happens on layer 0 (counts advance once per step).
        Layer 0 also reads `cu_seqlens_q_new` from the device, once for the
        whole step; later layers reuse that host copy.

        Inside a static step the host work already happened in
        `begin_static_step`, and every layer writes through the step's index.
        """
        if self._static_step is not None:
            self._write_static(layer_idx, packed_k, packed_v)
            return
        self._check_new_token_boundaries(cu_seqlens_q_new)
        if layer_idx == 0:
            self._reserve_new_tokens(cu_seqlens_q_new)
        self._write_packed_kv(layer_idx, packed_k, packed_v, cu_seqlens_q_new)
        self._publish_step(layer_idx)

    def append_kv_with(
        self,
        cu_seqlens_q_new: torch.Tensor,
        layer_idx: int,
        write: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> None:
        """`append_kv_packed` for a caller that stores the K/V rows itself.

        The cache does the bookkeeping of `append_kv_packed` and calls
        `write(block_ids, slots)` with the pool position of every new token in
        packed row order, so a fused kernel can store K and V straight into the
        pool tensors of `storage_for_layer`. Uncompressed pools only. Inside a
        static step `write` gets the step's fixed index.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError("append_kv_with writes the uncompressed KV pool only")
        step = self._static_step
        if step is not None:
            write(step.write_block_ids, step.write_slots)
            return
        self._check_new_token_boundaries(cu_seqlens_q_new)
        if layer_idx == 0:
            self._reserve_new_tokens(cu_seqlens_q_new)
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        device = self._pool.storage_for_layer(layer_idx)[0].device
        write(*self._step_write_index(cu_seqlens, device))
        self._publish_step(layer_idx)

    def _check_new_token_boundaries(self, cu_seqlens_q_new: torch.Tensor) -> None:
        if cu_seqlens_q_new.shape[0] != self.batch_size + 1:
            raise ValueError(
                f"cu_seqlens_q_new has {cu_seqlens_q_new.shape[0]} entries; "
                f"expected batch_size+1 = {self.batch_size + 1}"
            )

    def _reserve_new_tokens(self, cu_seqlens_q_new: torch.Tensor) -> None:
        """Layer 0 of a step: advance each slot's count and allocate its blocks.

        Before any change, so an allocation failure part way through leaves no
        stale index behind. Reads `cu_seqlens_q_new` from the device once for
        the whole step; later layers reuse that host copy.
        """
        self._layout_changed()
        cu_seqlens = self._read_cu_seqlens_q(cu_seqlens_q_new)
        block_size = self._pool.block_size
        for batch_idx in range(self.batch_size):
            new_tokens = cu_seqlens[batch_idx + 1] - cu_seqlens[batch_idx]
            if new_tokens == 0:
                continue
            new_total = self._num_tokens[batch_idx] + new_tokens
            required_blocks = (new_total + block_size - 1) // block_size
            while len(self._block_ids[batch_idx]) < required_blocks:
                self._block_ids[batch_idx].append(self._pool.allocate())
            self._num_tokens[batch_idx] = new_total

    def _publish_step(self, layer_idx: int) -> None:
        """Publish prompt blocks that just filled, on the LAST layer only.

        Earlier layers' K/V is not written yet, so the cached entry would be
        incomplete. By the last layer's append, every layer has been written.
        """
        if self._prefix_cache is not None and layer_idx == self._pool.num_layers - 1:
            for batch_idx in range(self.batch_size):
                self._publish_filled_blocks(batch_idx)

    def append_stream_packed(
        self,
        stream_packed: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
        layer_idx: int,
        stream_name: str,
    ) -> None:
        """Generalized varlen append for one named stream of one layer.

        Counterpart to `append_kv_packed` for the stream-descriptor API.
        Writes `stream_packed` (`(total_new_tokens, num_kv_heads_s,
        head_dim_s)`) into the per-stream pool storage; on the first
        stream of layer 0, also advances per-slot token counts and
        allocates fresh blocks.

        Used by MLA models that write per-layer streams of differing
        shape (`compressed_kv` 1xkv_lora_rank, `k_rope` 1xqk_rope_head_dim)
        rather than the standard K/V pair.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError(
                f"`append_stream_packed` is uncompressed-only; got "
                f"kv_quant={self._pool.kv_quant!r}."
            )
        step = self._static_step
        if step is not None:
            stream_pool = self._pool.storage_for_stream(layer_idx, stream_name)
            vals = stream_packed.to(stream_pool.dtype)
            if self._pool.kv_layout == "heads_first":
                num_kv_heads = stream_pool.shape[0]
                if num_kv_heads == 1:
                    stream_pool[0, step.write_block_ids, step.write_slots] = vals[:, 0]
                else:
                    head_ids = torch.arange(
                        num_kv_heads,
                        device=stream_pool.device,
                        dtype=step.write_block_ids.dtype,
                    )[:, None]
                    stream_pool[
                        head_ids, step.write_block_ids[None, :], step.write_slots[None, :]
                    ] = vals.transpose(0, 1)
            else:
                stream_pool[step.write_block_ids, step.write_slots] = vals
            return
        # Advance counters and allocate blocks once per step. Callers append
        # streams in the order returned by `pool.stream_names(0)`. The first
        # stream of layer 0 triggers the single host read of `cu_seqlens_q_new`.
        first_stream_of_layer_0 = self._pool.stream_names(0)[0]
        if layer_idx == 0 and stream_name == first_stream_of_layer_0:
            self._reserve_new_tokens(cu_seqlens_q_new)
        # Write every new token for this stream in one vectorized scatter that
        # shares `_step_write_index` across all streams and layers of the step.
        stream_pool = self._pool.storage_for_stream(layer_idx, stream_name)
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        block_ids, slots = self._step_write_index(cu_seqlens, stream_pool.device)
        if block_ids.numel() > 0:
            rows = slice(cu_seqlens[0], cu_seqlens[-1])
            vals = stream_packed[rows].to(stream_pool.dtype)
            if self._pool.kv_layout == "heads_first":
                stream_pool[:, block_ids, slots] = vals.transpose(0, 1)
            else:
                stream_pool[block_ids, slots] = vals
        # Publish prompt blocks once the LAST stream of the LAST layer
        # has been written this step (mirrors legacy `append_kv_packed`'s
        # publish logic).
        last_layer = self._pool.num_layers - 1
        last_stream = self._pool.stream_names(last_layer)[-1]
        if (
            self._prefix_cache is not None
            and layer_idx == last_layer
            and stream_name == last_stream
        ):
            for batch_idx in range(self.batch_size):
                self._publish_filled_blocks(batch_idx)

    def materialize_packed_stream(
        self, layer_idx: int, stream_name: str
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Gather one named stream's per-slot history into varlen-packed form.

        Returns `(stream_packed, cu_seqlens_k, max_seqlen_k)` where
        `stream_packed` is `(total_k, num_kv_heads_s, head_dim_s)` —
        every request's full history of this stream concatenated along
        dim 0, no padding.

        Generalizes `materialize_packed_kv` to a single named stream.
        Uncompressed pool only; compressed paths still go through the
        legacy 2-stream `materialize_packed_kv`.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError(
                f"`materialize_packed_stream` is uncompressed-only; got "
                f"kv_quant={self._pool.kv_quant!r}."
            )
        spec = self._pool.stream_spec(layer_idx, stream_name)
        dtype = self._pool.dtype
        stream_pool = self._pool.storage_for_stream(layer_idx, stream_name)
        device = stream_pool.device

        seq_lens = self._num_tokens
        if not seq_lens or all(seq_len == 0 for seq_len in seq_lens):
            empty = torch.empty((0, spec.num_kv_heads, spec.head_dim), dtype=dtype, device=device)
            cu_seqlens_k = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
            return empty, cu_seqlens_k, 0

        # Share one cached gather index across all streams and layers of the step.
        block_ids, slots, cu_seqlens_k = self._step_gather_index(device)
        if self._pool.kv_layout == "heads_first":
            gathered = stream_pool[:, block_ids, slots].transpose(0, 1).contiguous()
        else:
            gathered = stream_pool[block_ids, slots]
        return gathered, cu_seqlens_k, max(seq_lens)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Returns max seq_len across the batch (HF assumes a single value).

        HF uses this to size attention masks / position embeddings. For batched
        decode with ragged seq_lens we return the max so HF allocates enough; the
        per-request seq_lens_list() drives our paged kernel directly.
        """
        if not self._num_tokens:
            return 0
        return max(self._num_tokens)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        """Return (kv_length, kv_offset) for HF's causal-mask construction.

        HF calls this BEFORE the attention forward to size the 4D causal mask.
        `kv_length` must be the size of the K/V that attention will see AFTER
        this step's append (existing cached tokens + the new query_length tokens).
        `kv_offset` is the absolute starting position of the K/V tensor (always 0
        for us — we materialize from position 0 every call).

        We override DynamicCache's default because DynamicCache infers the sizes
        from `self.layers`, which is empty for us (we store K/V in `BlockPool`,
        not in DynamicCache's per-layer tensor list). Without this override HF
        builds a mask with `kv_length == query_length`, which truncates attention
        to only the new chunk's K/V and produces wrong outputs for chunked prefill.
        """
        existing = max(self._num_tokens) if self._num_tokens else 0
        return existing + query_length, 0

    def free(self) -> None:
        self._layout_changed()
        for ids in self._block_ids:
            for block_id in ids:
                self._pool.free(block_id)
        self._block_ids.clear()
        self._num_tokens.clear()
        self._slot_prompt_tokens.clear()
        self._slot_num_published.clear()
        self._slot_parent_hash.clear()

    def _publish_filled_blocks(self, batch_idx: int) -> None:
        """Publish any blocks of this slot's prompt that just became fully filled.

        A block is publishable when (a) it lies entirely within the slot's
        prompt and (b) its block_size'th token has been written. We track
        which blocks are already published in `_slot_num_published`.

        On a duplicate publish (another slot's prompt produced the identical
        chained hash), the prefix cache returns its canonical block id; we
        return our just-allocated block to the pool and rewrite the slot's
        block list to point at the canonical block. The K/V values in the
        canonical block are bit-equal to ours (same tokens, same model), so
        attention reads after the swap are correct.
        """
        assert self._prefix_cache is not None
        prompt = self._slot_prompt_tokens[batch_idx]
        if not prompt:
            return
        block_size = self._pool.block_size
        num_full_prompt_blocks = len(prompt) // block_size
        target_count = min(self._num_tokens[batch_idx] // block_size, num_full_prompt_blocks)
        already = self._slot_num_published[batch_idx]
        if target_count <= already:
            return

        parent_hash = self._slot_parent_hash[batch_idx]
        for block_idx_in_slot in range(already, target_count):
            token_start = block_idx_in_slot * block_size
            token_end = token_start + block_size
            tokens = tuple(prompt[token_start:token_end])
            block_hash = PrefixCache.hash_block(parent_hash, tokens)
            block_id = self._block_ids[batch_idx][block_idx_in_slot]
            canonical_id, was_dup = self._prefix_cache.publish(
                block_hash, tokens, block_id, parent_hash=parent_hash
            )
            if was_dup:
                self._layout_changed()
                self._pool.free(block_id)
                self._block_ids[batch_idx][block_idx_in_slot] = canonical_id
            parent_hash = block_hash
        self._slot_num_published[batch_idx] = target_count
        self._slot_parent_hash[batch_idx] = parent_hash

    def _write_packed_kv(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        if self._pool.kv_quant is None:
            self._write_packed_kv_uncompressed(layer_idx, packed_k, packed_v, cu_seqlens_q_new)
        elif self._pool.kv_quant == "fp8":
            self._write_packed_kv_fp8(layer_idx, packed_k, packed_v, cu_seqlens_q_new)
        elif self._pool.kv_quant == "nvfp4":
            self._write_packed_kv_nvfp4(layer_idx, packed_k, packed_v, cu_seqlens_q_new)
        else:
            self._write_packed_kv_compressed(layer_idx, packed_k, packed_v, cu_seqlens_q_new)

    def _write_packed_kv_uncompressed(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        k_pool, v_pool = self._pool.storage_for_layer(layer_idx)
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        block_ids, slots = self._step_write_index(cu_seqlens, k_pool.device)
        # Packed rows [cu[0], cu[-1]) hold every slot's new tokens in slot order,
        # which is the row order of the index.
        rows = slice(cu_seqlens[0], cu_seqlens[-1])
        if self._pool.kv_layout == "heads_first":
            # Index every leading axis (head, block, slot) so XLA scatter
            # keeps `head_dim` as the sole update window dim and preserves the
            # `{3,2,1,0}` layout Pallas expects without a full-pool transpose.
            k_vals = packed_k[rows].to(k_pool.dtype)
            v_vals = packed_v[rows].to(v_pool.dtype)
            num_kv_heads = k_pool.shape[0]
            if num_kv_heads == 1:
                k_pool[0, block_ids, slots] = k_vals[:, 0]
                v_pool[0, block_ids, slots] = v_vals[:, 0]
            else:
                head_ids = torch.arange(num_kv_heads, device=k_pool.device, dtype=block_ids.dtype)[
                    :, None
                ]
                b_ids = block_ids[None, :]
                s_ids = slots[None, :]
                k_pool[head_ids, b_ids, s_ids] = k_vals.transpose(0, 1)
                v_pool[head_ids, b_ids, s_ids] = v_vals.transpose(0, 1)
        else:
            k_pool[block_ids, slots] = packed_k[rows].to(k_pool.dtype)
            v_pool[block_ids, slots] = packed_v[rows].to(v_pool.dtype)

    def _read_cu_seqlens_q(self, cu_seqlens_q: torch.Tensor) -> list[int]:
        """Read `cu_seqlens_q` from the device and keep it for the rest of the step."""
        self._step_cu_seqlens_q = cu_seqlens_q
        self._step_cu_seqlens_q_list = [int(x) for x in cu_seqlens_q.tolist()]
        return self._step_cu_seqlens_q_list

    def _layout_changed(self) -> None:
        """Drop the per-step indices. Call before any change to slot lengths or block ids."""
        self._write_index = None
        self._gather_index = None
        self._page_index = None
        self._turbo3_task_index = None
        self._layout_serial += 1

    def _step_turbo3_tasks(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build and cache per-block turbo3 dequant tasks on `device` once per step."""
        cached = self._turbo3_task_index
        if cached is not None and cached[0] == device:
            return cached[1], cached[2], cached[3], cached[4]
        cu_seqlens_k_list = self.cu_seqlens_k_list()
        block_size = self._pool.block_size
        task_block_ids: list[int] = []
        task_offsets: list[int] = []
        task_valid: list[int] = []
        for batch_idx, seq_len in enumerate(self._num_tokens):
            if seq_len == 0:
                continue
            offset = cu_seqlens_k_list[batch_idx]
            pos_in_packed = 0
            num_blocks_used = (seq_len + block_size - 1) // block_size
            for block_idx_in_slot in range(num_blocks_used):
                valid_in_block = min(block_size, seq_len - block_idx_in_slot * block_size)
                task_block_ids.append(self._block_ids[batch_idx][block_idx_in_slot])
                task_offsets.append(offset + pos_in_packed)
                task_valid.append(valid_in_block)
                pos_in_packed += valid_in_block
        task_block_ids_t = torch.tensor(task_block_ids, dtype=torch.int32, device=device)
        task_offsets_t = torch.tensor(task_offsets, dtype=torch.int32, device=device)
        task_valid_t = torch.tensor(task_valid, dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor(cu_seqlens_k_list, dtype=torch.int32, device=device)
        self._turbo3_task_index = (
            device,
            task_block_ids_t,
            task_offsets_t,
            task_valid_t,
            cu_seqlens_k,
        )
        return task_block_ids_t, task_offsets_t, task_valid_t, cu_seqlens_k

    def _block_slot_index(
        self, ranges: list[tuple[int, int]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `(block_ids, slots)` on `device` for positions `[start, end)` of each slot.

        `ranges[batch_idx]` is that slot's position range. Rows follow slot
        order, then position order, which is the packed layout. The index is
        built on the host and reaches the device in a single copy.
        """
        block_size = self._pool.block_size
        block_parts: list[torch.Tensor] = []
        slot_parts: list[torch.Tensor] = []
        for batch_idx, (start, end) in enumerate(ranges):
            if end == start:
                continue
            positions = torch.arange(start, end)
            table = torch.tensor(self._block_ids[batch_idx])
            block_parts.append(table[positions // block_size])
            slot_parts.append(positions % block_size)
        if not block_parts:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty
        index = torch.stack([torch.cat(block_parts), torch.cat(slot_parts)]).to(device)
        return index[0], index[1]

    def _step_write_index(
        self, cu_seqlens: list[int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `(block_ids, slots)` of this step's new tokens, built once per step.

        Valid after layer 0 advanced the counts: each slot's new tokens are its
        last `cu[b + 1] - cu[b]` positions.
        """
        cached = self._write_index
        if cached is None or cached[0] != cu_seqlens or cached[1] != device:
            ranges = []
            for batch_idx, seq_len in enumerate(self._num_tokens):
                new_tokens = cu_seqlens[batch_idx + 1] - cu_seqlens[batch_idx]
                ranges.append((seq_len - new_tokens, seq_len))
            block_ids, slots = self._block_slot_index(ranges, device)
            cached = (list(cu_seqlens), device, block_ids, slots)
            self._write_index = cached
        return cached[2], cached[3]

    def _step_gather_index(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `(block_ids, slots)` of every cached token, plus `cu_seqlens_k` on `device`.

        Built once per step and shared by every layer.
        """
        cached = self._gather_index
        if cached is None or cached[0] != device:
            block_ids, slots = self._block_slot_index(
                [(0, seq_len) for seq_len in self._num_tokens], device
            )
            cu_seqlens_k = torch.tensor(self.cu_seqlens_k_list(), dtype=torch.int32, device=device)
            cached = (device, block_ids, slots, cu_seqlens_k)
            self._gather_index = cached
        return cached[1], cached[2], cached[3]

    def page_index(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The page index of every cached token on `device`, built once per step.

        Returns `(indptr, indices, last_page_len)`, all int32, in the CSR form
        that paged attention kernels (FlashInfer) take:
          indptr        : `(batch_size + 1,)` cumulative page count per slot.
          indices       : `(total pages,)` pool block ids of the used pages.
          last_page_len : `(batch_size,)` tokens in each slot's last page: in
              `[1, block_size]` for a slot with tokens (a full last page reports
              `block_size`, not 0), and 0 for an empty slot.

        The three lists are built on the host and reach the device in one copy.
        Every layer of the step gets the same tensors, so a kernel plan made
        from them serves the whole step.
        """
        step = self._static_step
        if step is not None:
            return step.indptr, step.indices, step.last_page_len
        cached = self._page_index
        if cached is None or cached[0] != device:
            block_size = self._pool.block_size
            indptr = [0]
            indices: list[int] = []
            last_page_lens: list[int] = []
            for batch_idx, seq_len in enumerate(self._num_tokens):
                num_pages = (seq_len + block_size - 1) // block_size
                indices.extend(self._block_ids[batch_idx][:num_pages])
                indptr.append(indptr[-1] + num_pages)
                remainder = seq_len % block_size
                last_page_lens.append(block_size if seq_len and remainder == 0 else remainder)
            flat = torch.tensor(indptr + indices + last_page_lens, dtype=torch.int32).to(device)
            end_indptr = len(indptr)
            end_indices = end_indptr + len(indices)
            cached = (device, flat[:end_indptr], flat[end_indptr:end_indices], flat[end_indices:])
            self._page_index = cached
        return cached[1], cached[2], cached[3]

    def begin_static_decode(self, step: StaticStep, active: int) -> None:
        """`begin_static_step` for a decode step: each of the `active` slots takes one token."""
        if active != self.batch_size:
            raise ValueError(f"active={active} must equal batch_size={self.batch_size}")
        self.begin_static_step(step, list(range(active + 1)))

    def begin_static_step(self, step: StaticStep, cu_seqlens_q: Sequence[int]) -> None:
        """Do the host work of a step with these query boundaries, then switch to `step`.

        `cu_seqlens_q` has an entry per request of the cache plus one, as the
        eager forward takes it. Until `end_static_step`, `append_kv_packed`
        writes through the step's index, `page_index` returns the step's
        buffers and `cu_seqlens_q_list` returns its boundaries, all without a
        host read, so a CUDA graph can replay the layers. The slots advance and
        get their blocks here, slot by slot, as layer 0 of `append_kv_packed`
        does, so an `OutOfMemoryError` leaves the same state for the caller's
        rollback.

        The rows after the new tokens are padding. Each padding slot takes one
        of them while they last, and the last padding slot takes the rest. A
        padding slot with `q` rows writes them into the scratch block and
        attends to `max(1, ceil(q / block_size))` scratch pages.
        """
        active = self.batch_size
        if len(cu_seqlens_q) != active + 1:
            raise ValueError(
                f"cu_seqlens_q has {len(cu_seqlens_q)} entries; expected batch_size+1 = "
                f"{active + 1}"
            )
        new_tokens = [cu_seqlens_q[i + 1] - cu_seqlens_q[i] for i in range(active)]
        total = cu_seqlens_q[-1]
        if cu_seqlens_q[0] != 0 or min(new_tokens, default=0) < 0:
            raise ValueError(f"cu_seqlens_q {list(cu_seqlens_q)} must start at 0 and never fall")
        if active > step.slots:
            raise ValueError(f"{active} requests do not fit a step of {step.slots} slots")
        if total > step.rows:
            raise ValueError(f"{total} new tokens do not fit a step of {step.rows} rows")
        padding_slots = step.slots - active
        padding_rows = step.rows - total
        if padding_rows and not padding_slots:
            raise ValueError(f"{padding_rows} padding rows but no padding slot to hold them")
        if self._pool.kv_quant not in (None, "fp8"):
            raise RuntimeError("the static step writes uncompressed or fp8 KV pools only")
        if self._static_step is not None:
            raise RuntimeError("a static step is already in progress")
        if step.copy_done is not None:
            # The previous copy out of `staging` must finish before this one overwrites it.
            step.copy_done.synchronize()
        self._layout_changed()
        block_size = self._pool.block_size
        write_block_ids: list[int] = []
        write_slots: list[int] = []
        qo_indptr = list(cu_seqlens_q)
        indptr = [0]
        indices: list[int] = []
        last_page_lens: list[int] = []
        for batch_idx, count in enumerate(new_tokens):
            new_total = self._num_tokens[batch_idx] + count
            required_blocks = (new_total + block_size - 1) // block_size
            while len(self._block_ids[batch_idx]) < required_blocks:
                self._block_ids[batch_idx].append(self._pool.allocate())
            self._num_tokens[batch_idx] = new_total
            blocks = self._block_ids[batch_idx]
            for position in range(new_total - count, new_total):
                write_block_ids.append(blocks[position // block_size])
                write_slots.append(position % block_size)
            indices.extend(blocks[:required_blocks])
            indptr.append(indptr[-1] + required_blocks)
            remainder = new_total % block_size
            last_page_lens.append(block_size if new_total and remainder == 0 else remainder)
        left = padding_rows
        for index in range(padding_slots):
            rows = left if index == padding_slots - 1 else min(1, left)
            left -= rows
            write_block_ids.extend([step.scratch_block] * rows)
            write_slots.extend(row % block_size for row in range(rows))
            qo_indptr.append(qo_indptr[-1] + rows)
            pages = max(1, (rows + block_size - 1) // block_size)
            indices.extend([step.scratch_block] * pages)
            indptr.append(indptr[-1] + pages)
            last_page_lens.append(rows - (pages - 1) * block_size if rows else 1)
        if len(indices) > step.capacity:
            raise RuntimeError(
                f"{len(indices)} pages exceed the step's capacity of {step.capacity}"
            )
        staging = step.staging
        head = write_block_ids + write_slots + qo_indptr + indptr
        staging[: len(head)] = torch.tensor(head, dtype=torch.int32)
        start = len(head)
        staging[start : start + len(indices)] = torch.tensor(indices, dtype=torch.int32)
        start += step.capacity
        last_page_end = start + step.slots
        staging[start:last_page_end] = torch.tensor(last_page_lens, dtype=torch.int32)
        non_blocking = is_cuda_device(step.flat.device) or is_tpu_device(step.flat.device)
        if step.max_pages > 0:
            max_pages = step.max_pages
            scratch = step.scratch_block
            bt_flat: list[int] = []
            sl_flat: list[int] = []
            for batch_idx in range(active):
                blocks = self._block_ids[batch_idx]
                seq_len = self._num_tokens[batch_idx]
                n_pages = (seq_len + block_size - 1) // block_size
                if n_pages > max_pages:
                    raise RuntimeError(
                        f"slot {batch_idx} needs {n_pages} pages, exceeding static step "
                        f"max_pages={max_pages}"
                    )
                bt_flat.extend(blocks[:n_pages])
                if n_pages < max_pages:
                    bt_flat.extend([scratch] * (max_pages - n_pages))
                sl_flat.append(seq_len)
            if padding_slots:
                bt_flat.extend([scratch] * (padding_slots * max_pages))
                sl_flat.extend([1] * padding_slots)
            bt_sl_end = last_page_end + step.slots * max_pages + step.slots
            staging[last_page_end:bt_sl_end] = torch.tensor(bt_flat + sl_flat, dtype=torch.int32)
        step.flat.copy_(staging, non_blocking=non_blocking)
        if is_cuda_device(step.flat.device):
            step.copy_done = torch.cuda.Event()  # type: ignore[no-untyped-call]
            step.copy_done.record()
        step.active = active
        step.active_rows = total
        step.cu_seqlens_q = qo_indptr
        self._static_step = step
        self._step_cu_seqlens_q = None
        self._step_cu_seqlens_q_list = step.cu_seqlens_q

    def end_static_step(self, *, publish: bool = True) -> None:
        """Leave the static step; the next eager layer 0 rebuilds its own indices.

        With a prefix cache and `publish`, the prompt blocks that the step
        filled are published here, as the last layer of an eager step publishes
        them. A caller whose step failed passes `publish=False`, so no block
        with unwritten K/V reaches the prefix cache.
        """
        step = self._static_step
        self._static_step = None
        if step is not None and publish and self._prefix_cache is not None:
            for batch_idx in range(self.batch_size):
                self._publish_filled_blocks(batch_idx)
        self._layout_changed()

    def _write_static(self, layer_idx: int, packed_k: torch.Tensor, packed_v: torch.Tensor) -> None:
        """Write one layer's new K/V of a static step through its fixed index."""
        step = self._static_step
        assert step is not None
        if self._pool.kv_quant == "fp8":
            self._write_fp8_rows(
                layer_idx, packed_k, packed_v, step.write_block_ids, step.write_slots
            )
            return
        k_pool, v_pool = self._pool.storage_for_layer(layer_idx)
        if self._pool.kv_layout == "heads_first":
            # Index all three leading axes so XLA scatter avoids relayouting the
            # entire KV pool between `{3,0,2,1}` and Pallas's `{3,2,1,0}` layout.
            k_vals = packed_k.to(k_pool.dtype)
            v_vals = packed_v.to(v_pool.dtype)
            num_kv_heads = k_pool.shape[0]
            if num_kv_heads == 1:
                k_pool[0, step.write_block_ids, step.write_slots] = k_vals[:, 0]
                v_pool[0, step.write_block_ids, step.write_slots] = v_vals[:, 0]
            else:
                head_ids = torch.arange(
                    num_kv_heads, device=k_pool.device, dtype=step.write_block_ids.dtype
                )[:, None]
                b_ids = step.write_block_ids[None, :]
                s_ids = step.write_slots[None, :]
                k_pool[head_ids, b_ids, s_ids] = k_vals.transpose(0, 1)
                v_pool[head_ids, b_ids, s_ids] = v_vals.transpose(0, 1)
        else:
            k_pool[step.write_block_ids, step.write_slots] = packed_k.to(k_pool.dtype)
            v_pool[step.write_block_ids, step.write_slots] = packed_v.to(v_pool.dtype)

    def _write_fp8_rows(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        block_ids: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """Quantize packed K/V to e4m3 and scatter into `_fp8_storage` with cached host scales."""
        pool = self._pool
        assert pool._fp8_storage is not None
        assert pool._fp8_scales is not None
        assert pool._fp8_scales_initialized is not None

        fp8_max = 448.0  # max representable value for float8_e4m3fn
        layer_scales = pool._fp8_scales_host[layer_idx]
        for kv_idx, packed in ((0, packed_k), (1, packed_v)):
            scale = layer_scales[kv_idx]
            if scale is None:
                abs_max = float(packed.abs().max().to(torch.float32).item())
                scale = max(abs_max, 1e-6) / fp8_max
                pool._fp8_scales[layer_idx, kv_idx].fill_(scale)
                pool._fp8_scales_initialized[layer_idx, kv_idx] = True
                layer_scales[kv_idx] = scale

            quantized = (
                (packed.to(torch.float32) / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            )
            pool._fp8_storage[layer_idx, kv_idx, block_ids, slots] = quantized

    def _write_packed_kv_fp8(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        """Vectorized FP8 e4m3fn write path with cached host scales and step write indices."""
        if packed_k.shape[0] == 0:
            return
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        block_ids, slots = self._step_write_index(cu_seqlens, packed_k.device)
        self._write_fp8_rows(layer_idx, packed_k, packed_v, block_ids, slots)

    def _write_packed_kv_nvfp4(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        """NVFP4 write path via FlashInfer's paged quantizer.

        Mirrors the FP8 path's structure but with a per-slot bf16
        "shadow" of the active tail page. FlashInfer's
        `nvfp4_quantize_paged_kv_cache` quantizes a whole
        `(num_pages, block_size, num_kv_heads, head_dim)` bf16 input
        and produces FP4-packed `uint8` + per-page FP8 scales the
        wrapper consumes via `kv_cache_sf`. Because the API only
        operates on whole pages, we re-quantize each affected page
        on every step; the shadow holds the bf16 K/V of the
        currently-being-filled page so prior tokens of an in-flight
        page are available alongside this step's new tokens.

        First call per (layer, side) auto-computes the global scale
        from the batch's amax; we cache it on the pool and reuse on
        every subsequent call so re-quantizing a partially-filled
        page over multiple decode steps stays self-consistent.
        """
        from flashinfer.fp4_quantization import (  # type: ignore[import-not-found]
            nvfp4_quantize_paged_kv_cache,
        )

        pool = self._pool
        assert pool._nvfp4_storage is not None
        assert pool._nvfp4_block_scales is not None
        assert pool._nvfp4_global_sf is not None
        assert pool._nvfp4_initialized is not None

        block_size = pool.block_size
        num_kv_heads = pool.num_kv_heads
        head_dim = pool.head_dim
        device = pool._nvfp4_storage.device
        bf16_dtype = pool.dtype

        # Group writes by (batch_idx, block_id) so each affected page
        # is touched exactly once.
        cu_q = self.cu_seqlens_q_list(cu_seqlens_q_new)
        writes: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for batch_idx in range(self.batch_size):
            packed_start = cu_q[batch_idx]
            packed_end = cu_q[batch_idx + 1]
            new_tokens = packed_end - packed_start
            if new_tokens == 0:
                continue
            start_token = self._num_tokens[batch_idx] - new_tokens
            for token_offset in range(new_tokens):
                position = start_token + token_offset
                block_id = self._block_ids[batch_idx][position // block_size]
                slot_in_block = position % block_size
                packed_idx = packed_start + token_offset
                writes.setdefault((batch_idx, block_id), []).append((slot_in_block, packed_idx))

        if not writes:
            return

        # Lazy-allocate the bf16 shadow for each slot that has writes.
        for batch_idx in {b for (b, _) in writes}:
            if self._nvfp4_shadow[batch_idx] is None:
                self._nvfp4_shadow[batch_idx] = torch.zeros(
                    pool.num_layers,
                    2,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    dtype=bf16_dtype,
                    device=device,
                )

        affected = list(writes.keys())
        n_pages = len(affected)
        k_pages = torch.zeros(
            n_pages, block_size, num_kv_heads, head_dim, dtype=bf16_dtype, device=device
        )
        v_pages = torch.zeros_like(k_pages)
        for i, (batch_idx, block_id) in enumerate(affected):
            shadow = self._nvfp4_shadow[batch_idx]
            assert shadow is not None
            if self._nvfp4_shadow_block_id[batch_idx] == block_id:
                k_pages[i] = shadow[layer_idx, 0]
                v_pages[i] = shadow[layer_idx, 1]
            for slot_in_block, packed_idx in writes[(batch_idx, block_id)]:
                k_pages[i, slot_in_block] = packed_k[packed_idx]
                v_pages[i, slot_in_block] = packed_v[packed_idx]

        # Explicit global_sf: on first call per (layer, side), set from
        # this batch's amax using the textbook NVFP4 formula
        # `global_sf = (FP8_E4M3_MAX * FP4_E2M1_MAX) / amax = (448 * 6) /
        # amax`. This matches FlashInfer's reference helper
        # (`ref_fp4_quant` in `tests/test_helpers/utils_fp4.py`) and gives
        # full per-block-scale dynamic range (the largest block scale
        # lands exactly at the FP8 e4m3 saturation point of 448). Reusing
        # the same value on subsequent calls keeps decode-step
        # quantization consistent with the prefill.
        fp8_max_x_fp4_max = 448.0 * 6.0
        layer_sf = pool._nvfp4_global_sf_host[layer_idx]
        if layer_sf[0] is None:
            amax_k = max(float(k_pages.float().abs().max().item()), 1e-6)
            sf_k = fp8_max_x_fp4_max / amax_k
            pool._nvfp4_global_sf[layer_idx, 0] = sf_k
            pool._nvfp4_initialized[layer_idx, 0] = True
            layer_sf[0] = sf_k
        if layer_sf[1] is None:
            amax_v = max(float(v_pages.float().abs().max().item()), 1e-6)
            sf_v = fp8_max_x_fp4_max / amax_v
            pool._nvfp4_global_sf[layer_idx, 1] = sf_v
            pool._nvfp4_initialized[layer_idx, 1] = True
            layer_sf[1] = sf_v

        k_global_sf_arg = pool._nvfp4_global_sf[layer_idx, 0:1]
        v_global_sf_arg = pool._nvfp4_global_sf[layer_idx, 1:2]

        (k_packed, v_packed), (k_sf, v_sf), _k_scale_f, _v_scale_f = nvfp4_quantize_paged_kv_cache(
            k_pages,
            v_pages,
            kv_layout="NHD",
            k_global_sf=k_global_sf_arg,
            v_global_sf=v_global_sf_arg,
        )

        # Scatter per-page output into paged storage. FlashInfer
        # returns block scales as uint8 bytes; reinterpret as the
        # FP8 e4m3 storage dtype before assignment (byte width
        # matches; the wrapper reads them as FP8 on the dequant path).
        k_sf_e4m3 = k_sf.view(torch.float8_e4m3fn)
        v_sf_e4m3 = v_sf.view(torch.float8_e4m3fn)
        for i, (_, block_id) in enumerate(affected):
            pool._nvfp4_storage[layer_idx, 0, block_id] = k_packed[i]
            pool._nvfp4_storage[layer_idx, 1, block_id] = v_packed[i]
            pool._nvfp4_block_scales[layer_idx, 0, block_id] = k_sf_e4m3[i]
            pool._nvfp4_block_scales[layer_idx, 1, block_id] = v_sf_e4m3[i]

        # Update the shadow so it tracks each slot's new active block.
        for batch_idx in {b for (b, _) in writes}:
            if not self._block_ids[batch_idx]:
                continue
            active_block_id = self._block_ids[batch_idx][-1]
            shadow = self._nvfp4_shadow[batch_idx]
            assert shadow is not None
            if self._nvfp4_shadow_block_id[batch_idx] != active_block_id:
                shadow.zero_()
                self._nvfp4_shadow_block_id[batch_idx] = active_block_id
            key = (batch_idx, active_block_id)
            if key in writes:
                for slot_in_block, packed_idx in writes[key]:
                    shadow[layer_idx, 0, slot_in_block] = packed_k[packed_idx]
                    shadow[layer_idx, 1, slot_in_block] = packed_v[packed_idx]

    def _write_packed_kv_turbo3(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        """Quantize and scatter only the new tokens directly into turbo3 storage.

        Turbo3 stores an independent radius and nibble slice per `(token, head)`.
        Writing only new tokens avoids full-block dequantization, avoids repeated
        quantization error on prior tokens, and runs with zero host syncs.
        """
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        total = cu_seqlens[-1]
        if total == 0:
            return
        pool = self._pool
        assert pool._compressed_storage is not None
        assert pool._radii_storage is not None
        assert pool._rotation is not None
        assert pool._k_codebook is not None
        assert pool._k_midpoints is not None
        assert pool._v_midpoints is not None

        device = packed_k.device
        block_ids, slots = self._step_write_index(cu_seqlens, device)
        rot = pool._rotation[layer_idx]
        num_kv_heads = pool.num_kv_heads
        head_dim = pool.head_dim
        sqrt_hd = head_dim**0.5
        tiny = torch.finfo(torch.float32).tiny
        row_bytes = num_kv_heads * (head_dim // 2)

        def _quantize_rows(
            rows: torch.Tensor,
            midpoints: torch.Tensor,
            codebook: torch.Tensor | None,
            *,
            use_qjl: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rotated = torch.matmul(rows.to(rot.dtype), rot)
            rows_f32 = rotated.float()
            radii = rows_f32.norm(dim=-1).clamp_min(tiny)
            scaled = (rows_f32 / radii.unsqueeze(-1)) * sqrt_hd
            idx = torch.searchsorted(midpoints, scaled.contiguous())
            if use_qjl:
                assert codebook is not None
                centers = codebook[idx]
                sign = (scaled >= centers).to(torch.uint8)
                nibbles = idx.to(torch.uint8) | (sign << 3)
            else:
                nibbles = idx.to(torch.uint8)
            pairs = nibbles.view(total, row_bytes, 2)
            packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.int8)
            return packed, radii.to(pool.dtype)

        packed_k_bytes, radii_k = _quantize_rows(
            packed_k, pool._k_midpoints, pool._k_codebook, use_qjl=True
        )
        packed_v_bytes, radii_v = _quantize_rows(packed_v, pool._v_midpoints, None, use_qjl=False)

        num_blocks = pool.num_blocks
        block_size = pool.block_size
        pool._compressed_storage[layer_idx, 0].view(num_blocks, block_size, row_bytes)[
            block_ids, slots
        ] = packed_k_bytes
        pool._compressed_storage[layer_idx, 1].view(num_blocks, block_size, row_bytes)[
            block_ids, slots
        ] = packed_v_bytes
        pool._radii_storage[layer_idx, 0][block_ids, slots] = radii_k
        pool._radii_storage[layer_idx, 1][block_ids, slots] = radii_v

    def _write_packed_kv_compressed(
        self,
        layer_idx: int,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        cu_seqlens_q_new: torch.Tensor,
    ) -> None:
        """Write packed K/V into a compressed (`turbo3` or `turbo4`) pool."""
        if self._pool.kv_quant == "turbo3":
            self._write_packed_kv_turbo3(layer_idx, packed_k, packed_v, cu_seqlens_q_new)
            return
        cu_seqlens = self.cu_seqlens_q_list(cu_seqlens_q_new)
        block_size = self._pool.block_size
        for batch_idx in range(self.batch_size):
            packed_start = cu_seqlens[batch_idx]
            packed_end = cu_seqlens[batch_idx + 1]
            new_tokens = packed_end - packed_start
            if new_tokens == 0:
                continue
            start_token = self._num_tokens[batch_idx] - new_tokens
            end_token = start_token + new_tokens

            first_block_idx = start_token // block_size
            last_block_idx = (end_token - 1) // block_size

            for block_idx_in_slot in range(first_block_idx, last_block_idx + 1):
                block_id = self._block_ids[batch_idx][block_idx_in_slot]
                block_token_start = block_idx_in_slot * block_size
                block_token_end = block_token_start + block_size

                full_block_k = self._pool.read_compressed_block(layer_idx, 0, block_id)
                full_block_v = self._pool.read_compressed_block(layer_idx, 1, block_id)

                write_token_start = max(start_token, block_token_start)
                write_token_end = min(end_token, block_token_end)
                slot_start = write_token_start - block_token_start
                slot_end = write_token_end - block_token_start
                p_start = packed_start + (write_token_start - start_token)
                p_end = packed_start + (write_token_end - start_token)
                full_block_k[slot_start:slot_end] = packed_k[p_start:p_end]
                full_block_v[slot_start:slot_end] = packed_v[p_start:p_end]

                self._pool.write_compressed_block(layer_idx, 0, block_id, full_block_k)
                self._pool.write_compressed_block(layer_idx, 1, block_id, full_block_v)

    def _materialize(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (B, num_kv_heads, max_seq_len, head_dim), zero-padded for shorter requests.

        HF `Cache.update()` compatibility path, used only by the legacy
        single-request prefill flow. Compressed-mode pools must reach
        attention via the packed-varlen path (`materialize_packed_kv`);
        this method raises rather than allocate the bf16 fallback.
        """
        if self._pool.kv_quant is not None:
            raise RuntimeError(
                "_materialize (HF Cache.update path) is uncompressed-only; "
                f"got kv_quant={self._pool.kv_quant!r}. Compressed pools should "
                "reach attention via the packed-varlen forward path."
            )
        k_pool, v_pool = self._pool.storage_for_layer(layer_idx)
        num_kv_heads = self._pool.num_kv_heads_for_layer(layer_idx)
        head_dim = self._pool.head_dim_for_layer(layer_idx)
        device = k_pool.device
        dtype = k_pool.dtype

        if self.batch_size == 0:
            shape = (0, num_kv_heads, 0, head_dim)
            empty = torch.empty(shape, dtype=dtype, device=device)
            return empty, empty

        max_seq = max(self._num_tokens)
        if max_seq == 0:
            shape = (self.batch_size, num_kv_heads, 0, head_dim)
            empty = torch.empty(shape, dtype=dtype, device=device)
            return empty, empty

        block_size = self._pool.block_size

        key_full = torch.zeros(
            (self.batch_size, num_kv_heads, max_seq, head_dim), dtype=dtype, device=device
        )
        value_full = torch.zeros_like(key_full)

        for batch_idx in range(self.batch_size):
            seq_len = self._num_tokens[batch_idx]
            if seq_len == 0:
                continue
            # Gather K/V for this request from its blocks: shape
            # (seq_len, num_kv_heads, head_dim) after advanced indexing.
            positions = torch.arange(seq_len, device=device)
            block_ids_lookup = torch.tensor(self._block_ids[batch_idx], device=device)
            block_ids_per_pos = block_ids_lookup[positions // block_size]
            slots_per_pos = positions % block_size
            if self._pool.kv_layout == "heads_first":
                keys_in_hf_layout = k_pool[:, block_ids_per_pos, slots_per_pos]
                values_in_hf_layout = v_pool[:, block_ids_per_pos, slots_per_pos]
            else:
                keys_gathered = k_pool[block_ids_per_pos, slots_per_pos]
                values_gathered = v_pool[block_ids_per_pos, slots_per_pos]
                # Reorder to HF's (num_kv_heads, seq_len, head_dim) and copy into the
                # padded (num_kv_heads, max_seq, head_dim) slot for this request.
                keys_in_hf_layout = keys_gathered.permute(1, 0, 2)
                values_in_hf_layout = values_gathered.permute(1, 0, 2)
            key_full[batch_idx, :, :seq_len, :] = keys_in_hf_layout
            value_full[batch_idx, :, :seq_len, :] = values_in_hf_layout

        return key_full, value_full
