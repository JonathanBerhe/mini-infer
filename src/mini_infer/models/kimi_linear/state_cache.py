"""Per-request state cache for hybrid KDA/MLA models (Kimi Linear, Kimi K3).

A Kimi-family layer carries one of two kinds of decode state, neither of
which fits the paged one-entry-per-token KV model:

  - **KDA layers** (linear attention): a fixed-size fp32 matrix state
    `(num_heads, head_dim_k, head_dim_v)` updated by the gated delta rule,
    plus three short-convolution tails `(conv_channels, kernel)` holding the
    last `kernel` RAW pre-conv inputs for the q/k/v convolutions (FLA cache
    layout, newest last). Constant size per request regardless of context
    length; this is where Kimi Linear's 75% cache reduction comes from.
  - **MLA layers** (the 1-in-4 full-attention layers): an append-only
    per-token buffer of the COMPRESSED `kv_a_proj_with_mqa` output
    (`kv_lora_rank + qk_rope_head_dim` wide, shared across heads), with
    the latent part already through `kv_a_layernorm`. A prefill span
    rebuilds the per-head K/V on read like `blocks/mla.py`; a decode step
    attends to the rows directly (the absorbed form). Kimi's MLA is NoPE,
    so nothing position-dependent is baked in. On Kimi
    K3.1 the MLA layers are DeepSeek Sparse Attention layers, and a second
    append-only buffer holds the indexer key of each token
    (`index_head_dim` wide).

This mirrors `StateCache` (the DeepSeek-V4 per-request cache) in lifecycle:
one instance per request slot (or one batched instance whose rows are
slots), a global `start_pos` the model reads at decode time, and
`copy_row_from` so the continuous-batching scheduler can move a prefilled
request into a batch row. It is deliberately a separate class rather than
new fields on `StateCache`: the V4 state (SWA ring + compressor
accumulators) and the Kimi state (recurrent matrix + conv tails + dense MLA
history) share no tensors, and keeping each cache's indexing visible at its
own call sites is the point of the state-cache design.

Cross-request prefix sharing (`StatePrefixCache`) is V4-only for now; a
KDA-state snapshot cache (what Moonshot upstreamed to vLLM as "KDA with
prefill cache") is a follow-up.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KimiKdaStateSpec:
    """Static shape of one KDA layer's state.

    Attributes:
        num_heads: KDA heads (`linear_attn_config.num_heads`).
        head_dim: per-head key AND value dim (`linear_attn_config.head_dim`;
            Kimi uses square states).
        conv_channels: channels of each short conv (`num_heads * head_dim`).
        conv_kernel_size: taps per channel
            (`linear_attn_config.short_conv_kernel_size`).
    """

    num_heads: int
    head_dim: int
    conv_channels: int
    conv_kernel_size: int


@dataclass(frozen=True)
class KimiMlaStateSpec:
    """Static shape of one MLA layer's state.

    Attributes:
        kv_width: width of one cached entry, `kv_lora_rank +
            qk_rope_head_dim` (the `kv_a_proj_with_mqa` output, its latent
            part normalized).
        max_seq_len: dense per-request capacity. Sized by the caller to
            prompt + generation budget; unlike the paged path this is a
            hard bound, admission control must respect it.
        index_head_dim: width of one DSA indexer key (Kimi K3.1), or 0 for
            a dense MLA layer, which keeps no indexer keys.
    """

    kv_width: int
    max_seq_len: int
    index_head_dim: int = 0


KimiStateLayerSpec = KimiKdaStateSpec | KimiMlaStateSpec


@dataclass
class KimiKdaLayerState:
    """Mutable KDA state. The attention block reads/writes these directly."""

    # Delta-rule matrix state, always fp32 (matches the FLA kernels'
    # `initial_state must be in float32` contract).
    recurrent_state: torch.Tensor  # (B, num_heads, head_dim, head_dim)
    # Last `kernel` raw pre-conv inputs per conv, newest at [..., -1].
    conv_q: torch.Tensor  # (B, conv_channels, kernel)
    conv_k: torch.Tensor  # (B, conv_channels, kernel)
    conv_v: torch.Tensor  # (B, conv_channels, kernel)


@dataclass
class KimiMlaLayerState:
    """Mutable MLA state: append-only compressed-KV history, and on a DSA
    layer the append-only history of indexer keys."""

    kv: torch.Tensor  # (B, max_seq_len, kv_width)
    index_k: torch.Tensor | None = None  # (B, max_seq_len, index_head_dim)


KimiLayerState = KimiKdaLayerState | KimiMlaLayerState


class KimiStateCache:
    """Per-request fixed-size pool for hybrid KDA/MLA attention state.

    Same lifecycle contract as `StateCache`: construct with per-layer specs
    and a batch size, prefill populates it, each decode step reads and
    extends it, and the caller advances `start_pos` after every forward.
    """

    def __init__(
        self,
        layer_specs: list[KimiStateLayerSpec],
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
        self._layers: list[KimiLayerState] = []
        for spec in layer_specs:
            if isinstance(spec, KimiKdaStateSpec):
                self._layers.append(
                    KimiKdaLayerState(
                        recurrent_state=torch.zeros(
                            batch_size,
                            spec.num_heads,
                            spec.head_dim,
                            spec.head_dim,
                            device=self.device,
                            dtype=torch.float32,
                        ),
                        conv_q=torch.zeros(
                            batch_size,
                            spec.conv_channels,
                            spec.conv_kernel_size,
                            device=self.device,
                            dtype=dtype,
                        ),
                        conv_k=torch.zeros(
                            batch_size,
                            spec.conv_channels,
                            spec.conv_kernel_size,
                            device=self.device,
                            dtype=dtype,
                        ),
                        conv_v=torch.zeros(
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
                if spec.index_head_dim < 0:
                    raise ValueError(
                        f"index_head_dim must be non-negative, got {spec.index_head_dim}"
                    )
                index_k = None
                if spec.index_head_dim > 0:
                    index_k = torch.zeros(
                        batch_size,
                        spec.max_seq_len,
                        spec.index_head_dim,
                        device=self.device,
                        dtype=dtype,
                    )
                self._layers.append(
                    KimiMlaLayerState(
                        kv=torch.zeros(
                            batch_size,
                            spec.max_seq_len,
                            spec.kv_width,
                            device=self.device,
                            dtype=dtype,
                        ),
                        index_k=index_k,
                    )
                )
        # Global token position (advanced by the caller after each forward).
        self.start_pos = 0

    def layer(self, layer_idx: int) -> KimiLayerState:
        """Per-layer state; the attention block reads/writes the tensors directly."""
        return self._layers[layer_idx]

    def advance_start_pos(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        self.start_pos += n

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @property
    def max_seq_len(self) -> int | None:
        """Dense MLA buffer capacity, or None when the cache has no MLA layers."""
        for spec in self.layer_specs:
            if isinstance(spec, KimiMlaStateSpec):
                return spec.max_seq_len
        return None

    def check_capacity(self, end_pos: int) -> None:
        """Raise before a static decode step that would write past the MLA buffer."""
        limit = self.max_seq_len
        if limit is not None and end_pos > limit:
            raise ValueError(
                f"sequence position {end_pos} exceeds the cache's max_seq_len {limit}; "
                "admit fewer tokens or build the cache with a larger max_seq_len"
            )

    def copy_row_from(self, src_cache: KimiStateCache, *, src_row: int, dst_row: int) -> None:
        """Copy one request's full per-layer state from `src_cache[src_row]`
        into this cache's row `dst_row` (the scheduler's admit-into-slot move)."""
        if src_cache.num_layers != self.num_layers:
            raise ValueError(
                f"layer count mismatch: src has {src_cache.num_layers}, dst has {self.num_layers}"
            )
        for layer_idx in range(self.num_layers):
            src = src_cache.layer(layer_idx)
            dst = self._layers[layer_idx]
            if isinstance(src, KimiKdaLayerState) != isinstance(dst, KimiKdaLayerState):
                raise ValueError(f"layer {layer_idx}: state kind mismatch between caches")
            if isinstance(src, KimiKdaLayerState) and isinstance(dst, KimiKdaLayerState):
                dst.recurrent_state[dst_row] = src.recurrent_state[src_row]
                dst.conv_q[dst_row] = src.conv_q[src_row]
                dst.conv_k[dst_row] = src.conv_k[src_row]
                dst.conv_v[dst_row] = src.conv_v[src_row]
            elif isinstance(src, KimiMlaLayerState) and isinstance(dst, KimiMlaLayerState):
                if (src.index_k is None) != (dst.index_k is None):
                    raise ValueError(f"layer {layer_idx}: only one cache keeps indexer keys")
                # Capacities may differ (per-request temp vs batched cache);
                # copy the overlap, which the scheduler bounds by max_seq_len.
                span = min(src.kv.shape[1], dst.kv.shape[1])
                dst.kv[dst_row, :span] = src.kv[src_row, :span]
                if src.index_k is not None and dst.index_k is not None:
                    dst.index_k[dst_row, :span] = src.index_k[src_row, :span]

    def snapshot_row(self, *, row: int = 0) -> dict[str, object]:
        """Clone row `row` across all KDA and MLA layers for prefix caching."""
        pos = self.start_pos
        layers: list[tuple[object, ...]] = []
        for layer in self._layers:
            if isinstance(layer, KimiKdaLayerState):
                layers.append(
                    (
                        "kda",
                        layer.recurrent_state[row : row + 1].clone(),
                        layer.conv_q[row : row + 1].clone(),
                        layer.conv_k[row : row + 1].clone(),
                        layer.conv_v[row : row + 1].clone(),
                    )
                )
            else:
                idx_snap = (
                    None if layer.index_k is None else layer.index_k[row : row + 1, :pos].clone()
                )
                layers.append(("mla", layer.kv[row : row + 1, :pos].clone(), idx_snap))
        return {"kind": "kimi", "position": pos, "layers": layers}

    def restore_row(self, snapshot: dict[str, object], *, row: int = 0) -> None:
        """Restore a row snapshot produced by `snapshot_row` into row `row`."""
        if snapshot.get("kind") != "kimi":
            raise TypeError(f"expected kimi snapshot, got {snapshot.get('kind')!r}")
        raw_layers = snapshot["layers"]
        assert isinstance(raw_layers, list)
        if len(raw_layers) != self.num_layers:
            raise ValueError("snapshot layer count does not match the target KimiStateCache")
        for layer_idx, item in enumerate(raw_layers):
            dst = self._layers[layer_idx]
            kind = item[0]
            if kind == "kda" and isinstance(dst, KimiKdaLayerState):
                dst.recurrent_state[row : row + 1].copy_(item[1])
                dst.conv_q[row : row + 1].copy_(item[2])
                dst.conv_k[row : row + 1].copy_(item[3])
                dst.conv_v[row : row + 1].copy_(item[4])
            elif kind == "mla" and isinstance(dst, KimiMlaLayerState):
                kv_snap: torch.Tensor = item[1]
                span = kv_snap.shape[1]
                dst.kv[row : row + 1, :span].copy_(kv_snap)
                if dst.index_k is not None and item[2] is not None:
                    idx_snap: torch.Tensor = item[2]
                    dst.index_k[row : row + 1, :span].copy_(idx_snap)
            else:
                raise ValueError(
                    f"layer {layer_idx}: snapshot kind {kind!r} mismatches KimiStateCache"
                )
        pos = snapshot["position"]
        assert isinstance(pos, int)
        self.start_pos = pos
