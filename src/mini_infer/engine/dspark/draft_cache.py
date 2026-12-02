"""The drafter's own small, unpaged K/V cache.

DeepSpec's inference loop uses a plain HF `DynamicCache` for the drafter and
crops it back every round (`past_key_values_draft.crop(start)`), discarding
that round's mask-token K/V unconditionally while the target-context
injections it received via `update()` accumulate permanently. That accumulated
piece is what "grows with sequence length" here, at the same linear rate any
ordinary KV cache grows (see ADR-027); it is NOT a re-derivation over a
widening prompt window, which is why this doesn't need `PagedKVCache`'s block
paging. Five small layers, batch size 1, is not worth paging.

`truncate_to` mirrors `PagedKVCache.truncate_to`'s contract (idempotent at the
current length, raises on growth) so the two caches read the same way at a
call site, even though this one is plain tensor slicing with no block table.
"""

from __future__ import annotations

import torch


class DSparkDraftCache:
    """Per-layer `(keys, values)` accumulator for the DSpark drafter, batch size 1.

    Stores K and V in pre-allocated contiguous buffers per layer. Each `update`
    writes the new slice in place and returns a prefix view up to the new length.
    `truncate_to` moves the per-layer length cursor back with zero copies.
    """

    def __init__(self, num_layers: int, *, initial_capacity: int | None = None) -> None:
        self._keys: list[torch.Tensor | None] = [None] * num_layers
        self._values: list[torch.Tensor | None] = [None] * num_layers
        self._lengths: list[int] = [0] * num_layers
        self._initial_capacity = initial_capacity

    def _default_capacity(self, device: torch.device, required: int) -> int:
        if self._initial_capacity is not None:
            return max(self._initial_capacity, required)
        base = 2048 if device.type == "cuda" else 256
        return max(base, required * 2)

    def update(
        self, layer_idx: int, new_keys: torch.Tensor, new_values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append `(new_keys, new_values)` (`(1, num_kv_heads, new_len, head_dim)`) and
        return the full accumulated `(keys, values)` view for this layer.
        """
        new_len = int(new_keys.shape[2])
        cur = self._lengths[layer_idx]
        end = cur + new_len
        buf_k = self._keys[layer_idx]
        buf_v = self._values[layer_idx]
        if buf_k is None:
            cap = self._default_capacity(new_keys.device, end)
            shape = (new_keys.shape[0], new_keys.shape[1], cap, new_keys.shape[3])
            buf_k = torch.empty(shape, dtype=new_keys.dtype, device=new_keys.device)
            buf_v = torch.empty(shape, dtype=new_values.dtype, device=new_values.device)
            self._keys[layer_idx] = buf_k
            self._values[layer_idx] = buf_v
        elif end > buf_k.shape[2]:
            assert buf_v is not None
            new_cap = max(buf_k.shape[2] * 2, end)
            shape = (buf_k.shape[0], buf_k.shape[1], new_cap, buf_k.shape[3])
            grown_k = torch.empty(shape, dtype=buf_k.dtype, device=buf_k.device)
            grown_v = torch.empty(shape, dtype=buf_v.dtype, device=buf_v.device)
            if cur > 0:
                grown_k[:, :, :cur, :].copy_(buf_k[:, :, :cur, :])
                grown_v[:, :, :cur, :].copy_(buf_v[:, :, :cur, :])
            buf_k = grown_k
            buf_v = grown_v
            self._keys[layer_idx] = buf_k
            self._values[layer_idx] = buf_v
        assert buf_v is not None
        buf_k[:, :, cur:end, :].copy_(new_keys)
        buf_v[:, :, cur:end, :].copy_(new_values)
        self._lengths[layer_idx] = end
        return buf_k[:, :, :end, :], buf_v[:, :, :end, :]

    def get_seq_length(self) -> int:
        """Current cached length. Uniform across layers (every layer appends in lockstep)."""
        return self._lengths[0] if self._lengths else 0

    def truncate_to(self, new_seq_len: int) -> None:
        """Roll every layer back to `new_seq_len` positions. Idempotent at the current length."""
        current = self.get_seq_length()
        if new_seq_len < 0:
            raise ValueError(f"new_seq_len={new_seq_len} must be non-negative")
        if new_seq_len > current:
            raise ValueError(
                f"truncate_to(new_seq_len={new_seq_len}) > current {current}; "
                "truncation only shrinks"
            )
        if new_seq_len == current:
            return
        for layer_idx in range(len(self._lengths)):
            if self._keys[layer_idx] is not None:
                self._lengths[layer_idx] = new_seq_len
