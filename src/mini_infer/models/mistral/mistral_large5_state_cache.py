"""Per-request state cache for Mistral 5 (NemoChonk).

Each Mistral Large 5 decoder block owns one mixer:

  - Gated DeltaProduct (GDP) blocks keep a fixed-size fp32 recurrent state
    `(B, num_v_heads, head_k_dim, head_v_dim)` and one fused depthwise conv
    tail `(B, conv_channels, conv_kernel_size)` holding the latest raw inputs,
    newest last.
  - Sparse MQA blocks keep append-only per-token K and V buffers
    `(B, buffer_len, num_kv_heads, head_dim)` and `(B, buffer_len,
    num_kv_heads, v_head_dim)`. Blocks that own a DSA lightning indexer also
    keep an append-only indexer key buffer `(B, buffer_len, index_head_dim)`.

This cache follows the same lifecycle as `NemotronHStateCache` and
`Qwen35StateCache` so `StateCacheContinuousScheduler` and
`TpuCompiledStateDecode` operate on it without special cases.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mini_infer.cache.contiguous_attention import ContiguousFlashInferPlan, padded_buffer_len


@dataclass(frozen=True)
class MistralGdpStateSpec:
    """Static shape of one GDP block state."""

    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_channels: int
    conv_kernel_size: int


@dataclass(frozen=True)
class MistralSparseMqaStateSpec:
    """Static shape of one Sparse MQA block state."""

    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    max_seq_len: int
    index_head_dim: int | None


MistralLarge5StateLayerSpec = MistralGdpStateSpec | MistralSparseMqaStateSpec


@dataclass
class MistralGdpLayerState:
    """Mutable per-request state of one GDP block."""

    recurrent_state: torch.Tensor  # (B, num_v_heads, head_k_dim, head_v_dim) fp32
    conv: torch.Tensor  # (B, conv_channels, conv_kernel_size), newest last


@dataclass
class MistralSparseMqaLayerState:
    """Mutable per-request state of one Sparse MQA block."""

    k: torch.Tensor  # (B, buffer_len, num_kv_heads, head_dim)
    v: torch.Tensor  # (B, buffer_len, num_kv_heads, v_head_dim)
    indexer_k: torch.Tensor | None = None  # (B, buffer_len, index_head_dim)
    plan: ContiguousFlashInferPlan | None = None


MistralLarge5LayerState = MistralGdpLayerState | MistralSparseMqaLayerState


class MistralLarge5StateCache:
    """Per-request fixed-size state pool for Mistral 5 (NemoChonk)."""

    def __init__(
        self,
        layer_specs: list[MistralLarge5StateLayerSpec],
        *,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if not layer_specs:
            raise ValueError("layer_specs must be non-empty")
        self.layer_specs = layer_specs
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.dtype = dtype
        self._layers: list[MistralLarge5LayerState] = []
        for spec in layer_specs:
            if isinstance(spec, MistralGdpStateSpec):
                self._layers.append(
                    MistralGdpLayerState(
                        recurrent_state=torch.zeros(
                            batch_size,
                            spec.num_v_heads,
                            spec.head_k_dim,
                            spec.head_v_dim,
                            device=self.device,
                            dtype=torch.float32,
                        ),
                        conv=torch.zeros(
                            batch_size,
                            spec.conv_channels,
                            spec.conv_kernel_size,
                            device=self.device,
                            dtype=dtype,
                        ),
                    )
                )
            else:
                if spec.max_seq_len <= 0:
                    raise ValueError(f"max_seq_len must be positive, got {spec.max_seq_len}")
                buffer_len = padded_buffer_len(spec.max_seq_len)
                k = torch.zeros(
                    batch_size,
                    buffer_len,
                    spec.num_kv_heads,
                    spec.head_dim,
                    device=self.device,
                    dtype=dtype,
                )
                v = torch.zeros(
                    batch_size,
                    buffer_len,
                    spec.num_kv_heads,
                    spec.v_head_dim,
                    device=self.device,
                    dtype=dtype,
                )
                indexer_k = (
                    torch.zeros(
                        batch_size,
                        buffer_len,
                        spec.index_head_dim,
                        device=self.device,
                        dtype=dtype,
                    )
                    if spec.index_head_dim is not None
                    else None
                )
                self._layers.append(MistralSparseMqaLayerState(k=k, v=v, indexer_k=indexer_k))
        self.start_pos = 0
        self.populated_len: int | None = 0

    def layer(self, layer_idx: int) -> MistralLarge5LayerState:
        return self._layers[layer_idx]

    def advance_start_pos(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        self.start_pos += n
        if self.populated_len is not None and self.start_pos > self.populated_len:
            self.populated_len = self.start_pos

    def note_write(self, end_pos: int | None) -> None:
        """Record how far KV slots have been populated, or None when unknown on host."""
        if end_pos is None:
            self.populated_len = None
        elif self.populated_len is not None and end_pos > self.populated_len:
            self.populated_len = end_pos

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @property
    def max_seq_len(self) -> int:
        lengths = [
            spec.max_seq_len
            for spec in self.layer_specs
            if isinstance(spec, MistralSparseMqaStateSpec)
        ]
        return min(lengths) if lengths else 2**62

    def check_capacity(self, end_pos: int) -> None:
        """Raise before a write that passes the attention buffers."""
        limit = self.max_seq_len
        if end_pos > limit:
            raise ValueError(
                f"sequence position {end_pos} exceeds cache max_seq_len {limit}. "
                "Admit fewer tokens or build the cache with a larger max_seq_len"
            )

    def copy_row_from(
        self,
        src_cache: MistralLarge5StateCache,
        *,
        src_row: int,
        dst_row: int,
        num_tokens: int | None = None,
    ) -> None:
        """Copy one request state from `src_cache[src_row]` into `dst_row` in place."""
        if src_cache.num_layers != self.num_layers:
            raise ValueError(
                f"layer count mismatch: src has {src_cache.num_layers}, dst has {self.num_layers}"
            )
        bound = num_tokens if num_tokens is not None else src_cache.populated_len
        for layer_idx in range(self.num_layers):
            src = src_cache.layer(layer_idx)
            dst = self._layers[layer_idx]
            if type(src) is not type(dst):
                raise ValueError(f"layer {layer_idx}: state kind mismatch between caches")
            if isinstance(src, MistralGdpLayerState) and isinstance(dst, MistralGdpLayerState):
                dst.recurrent_state[dst_row] = src.recurrent_state[src_row]
                dst.conv[dst_row] = src.conv[src_row]
            elif isinstance(src, MistralSparseMqaLayerState) and isinstance(
                dst, MistralSparseMqaLayerState
            ):
                span = min(dst.k.shape[1], src.k.shape[1])
                if bound is not None:
                    span = min(span, bound)
                if span > 0:
                    dst.k[dst_row, :span] = src.k[src_row, :span]
                    dst.v[dst_row, :span] = src.v[src_row, :span]
                    if src.indexer_k is not None and dst.indexer_k is not None:
                        dst.indexer_k[dst_row, :span] = src.indexer_k[src_row, :span]
        if bound is None:
            self.populated_len = None
        elif self.populated_len is not None and bound > self.populated_len:
            self.populated_len = bound
