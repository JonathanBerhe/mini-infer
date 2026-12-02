"""Qwen hybrid text model (Qwen3.5, Qwen3.6, Qwen3.8) on the state-cache path.

Qwen3.8 ships under the `qwen3_5` architecture: `Qwen/Qwen3.8-27B` declares
`architectures: ["Qwen3_5ForConditionalGeneration"]`, and the same class
covers Qwen3.5-4B/9B/27B and Qwen3.6-27B. They differ only in dims and in
the Gated DeltaNet head ratio.

The decoder is a 3:1 hybrid given explicitly by the config's `layer_types`
list: three Gated DeltaNet (linear attention) layers for every one Gated
Attention (softmax) layer. For the 27B that is 48 linear and 16 full over
64 layers.

  - **Gated DeltaNet** layers carry a fixed-size recurrent matrix state plus
    one fused short-convolution tail, not per-token KV. The one-token
    recurrence is `blocks/kda.py` (see `qwen/gdn.py` for why that reuse is
    exact), and prefill runs the scalar-gate chunk form `gdn_chunkwise`;
    this file supplies the projections around them. The 27B broadcasts
    16 key heads up to 48 value heads, a 3x ratio where the 4B and 9B use 2x,
    so the ratio is always read from the config and never assumed.
  - **Gated Attention** layers are ordinary grouped-query attention with two
    twists: the output gate is FUSED into `q_proj` (which is therefore
    `num_attention_heads * head_dim * 2` wide and split per head, not as
    `[all queries | all gates]`), and rotary embedding is partial, covering
    only the leading `head_dim * partial_rotary_factor` dimensions.

Every RMSNorm in the decoder is the `(1 + weight)` form with zero-stored
weights, which is `GemmaRMSNorm`. The one exception is the norm inside the
Gated DeltaNet output gate, which is a plain ones-init affine and lives in
`qwen/gdn.py`.

Serving: `USES_STATE_CACHE = True` routes this family to the per-request
`Qwen35StateCache` and the state-cache scheduler, the same seam the Kimi
Linear port generalized.

Latent Sparse Attention (`qwen/lsa.py`) is opt-in through `enable_lsa`. Each
full-attention layer then reads only the keys its index selects, on the
cached prefill and decode paths. The stateless `forward` stays dense.

Text only. The released checkpoints bundle a vision tower and a
multi-token-prediction head; both are dropped at load. The text backbone's
rotary embedding is nominally a three-component mrope, but for text-only
input all three position streams are identical and the interleaved mrope
then reduces to plain 1D partial rope exactly, so that is what this
implementation computes. `tests/unit/models/qwen/test_qwen3_5_parity.py` pins the
equivalence against the reference.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from mini_infer.cache.contiguous_attention import (
    contiguous_attention,
    contiguous_backend,
    plan_contiguous_step,
)
from mini_infer.models import register_model
from mini_infer.models.base import BaseCausalLM, KVCacheDims
from mini_infer.models.blocks import GemmaRMSNorm, RotaryEmbedding, SwiGLU
from mini_infer.models.blocks.kda import (
    causal_conv1d_prefill,
    causal_conv1d_step,
    kda_recurrent,
    l2norm,
)
from mini_infer.models.blocks.rope import apply_rotary_pos_emb_partial
from mini_infer.models.qwen.gdn import (
    broadcast_gate,
    gated_rmsnorm_silu,
    gdn_chunkwise,
    gdn_gate,
)
from mini_infer.models.qwen.gdn_decode_kernel import gdn_decode_step, supports_gdn_decode_kernel
from mini_infer.models.qwen.lsa import (
    IndexProjection,
    LsaConfig,
    attend_selected,
    cluster_blocks,
    index_key_input,
    index_query_input,
    select_keys,
)
from mini_infer.models.qwen.qwen3_5_state_cache import (
    Qwen35StateCache,
    QwenAttentionLayerState,
    QwenAttentionStateSpec,
    QwenGdnLayerState,
    QwenGdnStateSpec,
    QwenStateLayerSpec,
)

LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"

# Tensors the released checkpoints ship that this text-only port does not use:
# the vision tower and the multi-token-prediction head.
_DROP_RE = re.compile(r"^(model\.visual\.|mtp\.)")
# The multimodal checkpoint nests the text backbone one level deeper than a
# text-only one would.
_LANGUAGE_MODEL_PREFIX = "model.language_model."
# Bytes one LSA prefill sub-chunk may use. Each query reads its own key list,
# so a chunk of S queries gathers S full lists of keys and values.
_LSA_CHUNK_BYTES = 1 << 28


@dataclass
class Qwen35Config:
    """Text-backbone configuration for the Qwen hybrid families."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: list[str]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    @property
    def rotary_dim(self) -> int:
        """Leading slice of each head that actually rotates."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_channels(self) -> int:
        """Width of the fused q/k/v convolution."""
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def linear_head_ratio(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @classmethod
    def from_hf(cls, hf_config: Any) -> Qwen35Config:
        """Build from a HuggingFace config, nested `text_config` or flat.

        The released checkpoints are multimodal, so the text fields sit under
        `text_config`. A raw `SimpleNamespace` (what the loader falls back to
        when it avoids `trust_remote_code`) can carry that as a plain dict,
        so both forms are accepted.
        """
        text = getattr(hf_config, "text_config", None) or hf_config
        if isinstance(text, dict):
            text = _DictNamespace(text)

        def get(name: str, default: Any = _MISSING) -> Any:
            value = getattr(text, name, _MISSING)
            if value is _MISSING:
                if default is _MISSING:
                    raise ValueError(f"Qwen3.5 config is missing required field {name!r}")
                return default
            return value

        # These are the assumptions the math below hardcodes. transformers
        # 5.14 hardcodes them too (neither flag appears anywhere in its
        # qwen3_5 module), so a checkpoint that set them differently would be
        # silently mis-served rather than loudly rejected.
        if get("attention_bias", False):
            raise ValueError("Qwen3.5 port assumes attention_bias=False")
        if not get("attn_output_gate", True):
            raise ValueError("Qwen3.5 port assumes attn_output_gate=True (gate fused into q_proj)")
        gate_type = get("output_gate_type", "swish")
        if gate_type != "swish":
            raise ValueError(f"Qwen3.5 port assumes output_gate_type='swish', got {gate_type!r}")

        rope = get("rope_parameters", None) or {}
        if not isinstance(rope, dict):
            rope = dict(getattr(rope, "__dict__", {}))
        rope_type = rope.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(f"Qwen3.5 port assumes rope_type='default', got {rope_type!r}")
        rope_theta = float(rope.get("rope_theta", get("rope_theta", 10000.0)))
        partial = float(rope.get("partial_rotary_factor", get("partial_rotary_factor", 0.25)))

        num_layers = int(get("num_hidden_layers"))
        layer_types = get("layer_types", None)
        if layer_types is None:
            interval = int(get("full_attention_interval", 4))
            layer_types = [
                FULL_ATTENTION if (i + 1) % interval == 0 else LINEAR_ATTENTION
                for i in range(num_layers)
            ]
        layer_types = [str(t) for t in layer_types]
        if len(layer_types) != num_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries but num_hidden_layers is {num_layers}"
            )
        unknown = sorted(set(layer_types) - {LINEAR_ATTENTION, FULL_ATTENTION})
        if unknown:
            raise ValueError(f"unsupported layer_types {unknown}")

        num_k_heads = int(get("linear_num_key_heads"))
        num_v_heads = int(get("linear_num_value_heads"))
        if num_k_heads <= 0 or num_v_heads % num_k_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({num_v_heads}) must be a positive multiple of "
                f"linear_num_key_heads ({num_k_heads})"
            )

        hidden_size = int(get("hidden_size"))
        return cls(
            vocab_size=int(get("vocab_size")),
            hidden_size=hidden_size,
            intermediate_size=int(get("intermediate_size")),
            num_hidden_layers=num_layers,
            num_attention_heads=int(get("num_attention_heads")),
            num_key_value_heads=int(get("num_key_value_heads")),
            head_dim=int(get("head_dim", hidden_size // int(get("num_attention_heads")))),
            layer_types=layer_types,
            linear_num_key_heads=num_k_heads,
            linear_num_value_heads=num_v_heads,
            linear_key_head_dim=int(get("linear_key_head_dim")),
            linear_value_head_dim=int(get("linear_value_head_dim")),
            linear_conv_kernel_dim=int(get("linear_conv_kernel_dim", 4)),
            rms_norm_eps=float(get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            partial_rotary_factor=partial,
            tie_word_embeddings=bool(get("tie_word_embeddings", False)),
            max_position_embeddings=int(get("max_position_embeddings", 32768)),
        )


_MISSING = object()


class _DictNamespace:
    """Attribute view over a dict, for raw configs that nest `text_config` as one."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def build_qwen35_state_cache_specs(
    cfg: Qwen35Config, *, max_seq_len: int, lsa: LsaConfig | None = None
) -> list[QwenStateLayerSpec]:
    """One cache spec per decoder layer, keyed off `cfg.layer_types`.

    `lsa` gives every full-attention layer its bucket buffers.
    """
    specs: list[QwenStateLayerSpec] = []
    for kind in cfg.layer_types:
        if kind == LINEAR_ATTENTION:
            specs.append(
                QwenGdnStateSpec(
                    num_v_heads=cfg.linear_num_value_heads,
                    head_k_dim=cfg.linear_key_head_dim,
                    head_v_dim=cfg.linear_value_head_dim,
                    conv_channels=cfg.linear_conv_channels,
                    conv_kernel_size=cfg.linear_conv_kernel_dim,
                )
            )
        else:
            specs.append(
                QwenAttentionStateSpec(
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    max_seq_len=max_seq_len,
                    lsa=lsa,
                )
            )
    return specs


class _DepthwiseConv1d(nn.Module):
    """Holder for the fused depthwise conv taps.

    The checkpoint stores `(channels, 1, kernel)`; the taps are squeezed to
    `(channels, kernel)` at load so this stays the shape `blocks/kda.py`'s
    convolution helpers expect.
    """

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, kernel_size))


class _GdnOutputNorm(nn.Module):
    """Ones-init affine for the Gated DeltaNet output gate.

    Separate from the decoder's `GemmaRMSNorm` because this one is a plain
    RMSNorm affine, not the `(1 + weight)` form.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class _QwenGatedDeltaNet(nn.Module):
    """Linear-attention layer: fused q/k/v projection, short conv, delta rule.

    Attribute names mirror the checkpoint so weights load with no remapping
    beyond the prefix strip and the conv squeeze.
    """

    def __init__(self, cfg: Qwen35Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, cfg.linear_conv_channels, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, cfg.linear_value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, cfg.linear_num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, cfg.linear_num_value_heads, bias=False)
        self.conv1d = _DepthwiseConv1d(cfg.linear_conv_channels, cfg.linear_conv_kernel_dim)
        self.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads))
        self.norm = _GdnOutputNorm(cfg.linear_value_head_dim)
        self.out_proj = nn.Linear(cfg.linear_value_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        layer_state: QwenGdnLayerState | None,
        row_starts: torch.Tensor,
        kv_len: int | None,
    ) -> torch.Tensor:
        del row_starts, kv_len  # A linear-attention layer is position-free.
        cfg = self.cfg
        batch, seq_len, _ = hidden.shape

        if layer_state is not None and seq_len == 1 and supports_gdn_decode_kernel(hidden.device):
            # The fused step: the same math as below in two launches.
            gated_step = gdn_decode_step(
                self.in_proj_qkv(hidden)[:, 0],
                layer_state.conv,
                self.conv1d.weight,
                self.in_proj_a(hidden)[:, 0],
                self.in_proj_b(hidden)[:, 0],
                self.A_log,
                self.dt_bias,
                layer_state.recurrent_state,
                self.in_proj_z(hidden)[:, 0],
                self.norm.weight,
                num_k_heads=cfg.linear_num_key_heads,
                head_k_dim=cfg.linear_key_head_dim,
                head_v_dim=cfg.linear_value_head_dim,
                rms_eps=cfg.rms_norm_eps,
            )
            fused_out: torch.Tensor = self.out_proj(gated_step.view(batch, 1, -1))
            return fused_out

        # z, beta and the decay gate read the PRE-convolution hidden state;
        # only the fused q/k/v path is convolved.
        z = self.in_proj_z(hidden)
        beta = self.in_proj_b(hidden).sigmoid().float()
        gate = gdn_gate(self.in_proj_a(hidden), self.A_log, self.dt_bias)

        mixed = self.in_proj_qkv(hidden)
        conv_state = layer_state.conv if layer_state is not None else None
        if layer_state is not None and seq_len == 1:
            conved, new_conv = causal_conv1d_step(mixed[:, 0], self.conv1d.weight, layer_state.conv)
            conved = conved.unsqueeze(1)
        else:
            conved, new_conv = causal_conv1d_prefill(mixed, self.conv1d.weight, conv_state)
        if layer_state is not None:
            # Write in place, as the Kimi KDA layer does. Rebinding would turn the
            # cache tensor into an inference tensor that the scheduler's row copy
            # then cannot update outside `torch.inference_mode()`.
            layer_state.conv.copy_(new_conv)

        key_dim = cfg.linear_key_dim
        query, key, value = torch.split(conved, [key_dim, key_dim, cfg.linear_value_dim], dim=-1)
        query = query.reshape(batch, seq_len, -1, cfg.linear_key_head_dim)
        key = key.reshape(batch, seq_len, -1, cfg.linear_key_head_dim)
        value = value.reshape(batch, seq_len, -1, cfg.linear_value_head_dim)

        ratio = cfg.linear_head_ratio
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=2)
            key = key.repeat_interleave(ratio, dim=2)

        # The reference normalizes and scales inside its kernel; we keep it at
        # the call site so the shared recurrence stays the bare delta rule.
        query = l2norm(query) * (cfg.linear_key_head_dim**-0.5)
        key = l2norm(key)

        initial_state = layer_state.recurrent_state if layer_state is not None else None
        if layer_state is not None and seq_len == 1:
            gate_channels = broadcast_gate(gate, cfg.linear_key_head_dim)
            core, final_state = kda_recurrent(
                query, key, value, gate_channels, beta, initial_state=initial_state
            )
        else:
            core, final_state = gdn_chunkwise(
                query, key, value, gate, beta, initial_state=initial_state
            )
        if layer_state is not None:
            layer_state.recurrent_state.copy_(final_state)

        core = core.reshape(-1, cfg.linear_value_head_dim)
        gated = gated_rmsnorm_silu(
            core, z.reshape(-1, cfg.linear_value_head_dim), self.norm.weight, cfg.rms_norm_eps
        )
        out: torch.Tensor = self.out_proj(gated.reshape(batch, seq_len, -1))
        return out


class _QwenGatedAttention(nn.Module):
    """Grouped-query attention with a fused output gate and partial rotary.

    `q_proj` is twice the usual width: each head's slice holds its query and
    its gate side by side, so the split is per head. Splitting the flat
    projection into `[all queries | all gates]` produces a plausible-looking
    but numerically wrong result.
    """

    def __init__(self, cfg: Qwen35Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim * 2, bias=False
        )
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = GemmaRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.rotary = (
            rotary if rotary is not None else RotaryEmbedding(cfg.rotary_dim, base=cfg.rope_theta)
        )
        # Latent Sparse Attention, set by `enable_lsa`.
        self.lsa: LsaConfig | None = None
        self.lsa_projection: IndexProjection | None = None

    def enable_lsa(self, lsa: LsaConfig, query_map: torch.Tensor, key_map: torch.Tensor) -> None:
        """Read only the keys LSA selects, with these `[input_dim, index_dim]` maps."""
        self.lsa = lsa
        device = self.k_proj.weight.device
        self.lsa_projection = IndexProjection(query_map.to(device), key_map.to(device))

    def forward(
        self,
        hidden: torch.Tensor,
        layer_state: QwenAttentionLayerState | None,
        row_starts: torch.Tensor,
        kv_len: int | None,
        host_starts: list[int] | None = None,
        positions: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`kv_len` is the cache length after this span, known on the host.

        A cached span longer than one token (prefill or a prefill chunk) needs
        it to slice the K/V buffers. A one-token step with a cache ignores it.
        `host_starts` is each row's first position, known on the host. LSA
        needs it to cluster the key blocks this span closes.
        """
        cfg = self.cfg
        batch, seq_len, _ = hidden.shape
        heads, kv_heads, head_dim = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )

        query, gate = torch.chunk(
            self.q_proj(hidden).view(batch, seq_len, -1, head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(batch, seq_len, -1)
        query = self.q_norm(query.reshape(batch, seq_len, heads, head_dim)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden).view(batch, seq_len, kv_heads, head_dim)).transpose(
            1, 2
        )
        value = self.v_proj(hidden).view(batch, seq_len, kv_heads, head_dim).transpose(1, 2)

        # Absolute positions per row, so a chunked-prefill continuation or a
        # ragged decode step positions each request correctly.
        if positions is None:
            offsets = torch.arange(seq_len, device=hidden.device, dtype=torch.long)
            positions = row_starts.view(batch, 1) + offsets.view(1, seq_len)
        if position_embeddings is None:
            cos, sin = self.rotary(hidden, positions)
        else:
            cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb_partial(query, key, cos, sin)

        if layer_state is None:
            keys, values = key, value
            key_positions = positions
        else:
            rows = torch.arange(batch, device=hidden.device).view(batch, 1)
            layer_state.k[rows, positions] = key.transpose(1, 2).to(layer_state.k.dtype)
            layer_state.v[rows, positions] = value.transpose(1, 2).to(layer_state.v.dtype)
            if self.lsa is not None:
                attn = self._lsa_attention(query, layer_state, positions, kv_len, host_starts)
                return self._gated_output(attn, gate)
            # Both kernels read each row only up to its last written key,
            # with no mask and no per-head copy of K and V.
            backend = contiguous_backend(layer_state.k)
            if backend == "flash_attn":
                attn = contiguous_attention(
                    query.transpose(1, 2),
                    layer_state.k,
                    layer_state.v,
                    positions[:, -1] + 1,
                    head_dim**-0.5,
                )
                return self._gated_output(attn, gate)
            if backend == "flashinfer":
                if layer_state.plan is None:
                    raise RuntimeError("plan the step first (plan_contiguous_step)")
                attn = layer_state.plan.run(query.transpose(1, 2), layer_state.k, layer_state.v)
                return self._gated_output(attn, gate)
            if seq_len == 1:
                attn = self._decode_attention(query, layer_state, positions)
                return self._gated_output(attn, gate)
            if kv_len is None:
                raise ValueError("a cached span longer than one token needs kv_len")
            keys = layer_state.k[:, :kv_len].transpose(1, 2).to(query.dtype)
            values = layer_state.v[:, :kv_len].transpose(1, 2).to(query.dtype)
            key_positions = (
                torch.arange(kv_len, device=hidden.device).view(1, kv_len).expand(batch, kv_len)
            )

        # A key is visible to a query when it is at or before the query's
        # absolute position. With a cache this also masks the buffer slots
        # this request has not written yet.
        allowed = key_positions.view(batch, 1, 1, -1) <= positions.view(batch, 1, seq_len, 1)
        keys = keys.repeat_interleave(heads // kv_heads, dim=1)
        values = values.repeat_interleave(heads // kv_heads, dim=1)
        attn = functional.scaled_dot_product_attention(
            query, keys, values, attn_mask=allowed, scale=head_dim**-0.5
        )
        return self._gated_output(attn.transpose(1, 2), gate)

    def _decode_attention(
        self,
        query: torch.Tensor,
        layer_state: QwenAttentionLayerState,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """One new token per row, over the whole K/V buffer.

        The buffer length is fixed and the mask comes from `positions` on the
        device, so this has no host sync and no data-dependent shape, which
        lets a CUDA graph capture the step. Slots past a row's position are
        masked out. The query heads that share a KV head are stacked on the
        query axis: that is grouped-query attention without copying K and V
        once per query head.

        Returns `(batch, 1, num_attention_heads, head_dim)`, the layout
        `_gated_output` takes.
        """
        cfg = self.cfg
        batch = query.shape[0]
        kv_heads, head_dim = cfg.num_key_value_heads, cfg.head_dim
        group = cfg.num_attention_heads // kv_heads
        buffer_len = layer_state.k.shape[1]
        grouped_query = query.reshape(batch, kv_heads, group, head_dim)
        keys = layer_state.k.transpose(1, 2).to(query.dtype)
        values = layer_state.v.transpose(1, 2).to(query.dtype)
        slots = torch.arange(buffer_len, device=query.device)
        allowed = (slots.view(1, buffer_len) <= positions.view(batch, 1)).view(
            batch, 1, 1, buffer_len
        )
        attn = functional.scaled_dot_product_attention(
            grouped_query, keys, values, attn_mask=allowed, scale=head_dim**-0.5
        )
        return attn.reshape(batch, cfg.num_attention_heads, 1, head_dim).transpose(1, 2)

    def _lsa_attention(
        self,
        query: torch.Tensor,
        layer_state: QwenAttentionLayerState,
        positions: torch.Tensor,
        kv_len: int | None,
        host_starts: list[int] | None,
    ) -> torch.Tensor:
        """Attention over the keys Latent Sparse Attention selects.

        `query` is `(batch, heads, seq_len, head_dim)` and the span's K/V are
        already in the cache. With `host_starts`, the blocks this span closes
        are clustered first, so a later query of the same span can read them.
        Without it they must already be clustered.

        A prefill span runs in sub-chunks, because each query gathers its own
        key list. A decode step keeps the full list width and every bucket
        row, so its shapes do not depend on the context length.

        Returns `(batch, seq_len, heads, head_dim)`, the layout
        `_gated_output` takes.
        """
        cfg, lsa, projection = self.cfg, self.lsa, self.lsa_projection
        assert lsa is not None and projection is not None
        centroids, members = layer_state.lsa_centroids, layer_state.lsa_members
        if centroids is None or members is None:
            raise ValueError(
                "LSA is on but the state cache has no bucket buffers; "
                "build the cache after enable_lsa"
            )
        seq_len = query.shape[2]
        if host_starts is not None:
            self._lsa_close_blocks(layer_state, host_starts, seq_len)
        query = query.transpose(1, 2)
        index_queries = projection.index_queries(
            index_query_input(query, cfg.num_key_value_heads, cfg.rotary_dim)
        )

        width = lsa.list_width
        if seq_len > 1 and kv_len is not None:
            # No query of this span sees a block past the one before its
            # last key, and no list is longer than the cache.
            rows = (kv_len - 1) // lsa.window_size * lsa.block_bucket_count
            centroids, members = centroids[:, :rows], members[:, :rows]
            width = min(width, kv_len)
        # Per query: the gathered keys and values, the int64 candidate keys
        # with their running count and destination, and the sorted scores.
        gathered = 2 * width * cfg.num_key_value_heads * cfg.head_dim * layer_state.k.element_size()
        candidates = 24 * lsa.top_p * lsa.bucket_cap + 16 * centroids.shape[1]
        span = max(1, _LSA_CHUNK_BYTES // (query.shape[0] * (gathered + candidates)))

        outputs = []
        for start in range(0, seq_len, span):
            stop = min(start + span, seq_len)
            selected, _ = select_keys(
                index_queries[:, start:stop], positions[:, start:stop], centroids, members, lsa
            )
            outputs.append(
                attend_selected(
                    query[:, start:stop],
                    layer_state.k,
                    layer_state.v,
                    selected[..., :width],
                    cfg.head_dim**-0.5,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)

    def _lsa_close_blocks(
        self, layer_state: QwenAttentionLayerState, host_starts: list[int], seq_len: int
    ) -> None:
        """Cluster the key blocks that the span `[start, start + seq_len)` of each row closes.

        A block closes when its last key is written. Every block before a
        query's own block is then clustered before the query reads.
        """
        lsa, projection = self.lsa, self.lsa_projection
        assert lsa is not None and projection is not None
        assert layer_state.lsa_centroids is not None and layer_state.lsa_members is not None
        window = lsa.window_size
        closing = [
            (row, block)
            for row, start in enumerate(host_starts)
            for block in range(start // window, (start + seq_len) // window)
        ]
        if not closing:
            return
        device = layer_state.k.device
        rows = torch.tensor([row for row, _ in closing], device=device).view(-1, 1)
        blocks = torch.tensor([block for _, block in closing], device=device)
        key_positions = blocks.view(-1, 1) * window + torch.arange(window, device=device)
        keys = layer_state.k[rows, key_positions]  # (blocks, window, kv_heads, head_dim)
        index_keys = projection.index_keys(index_key_input(keys, self.cfg.rotary_dim))
        buckets = cluster_blocks(index_keys, blocks * window, lsa)
        count = lsa.block_bucket_count
        bucket_rows = blocks.view(-1, 1) * count + torch.arange(count, device=device)
        layer_state.lsa_centroids[rows, bucket_rows] = buckets.centroids
        layer_state.lsa_members[rows, bucket_rows] = buckets.members

    def _gated_output(self, attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """`attn` is `(batch, seq_len, heads, head_dim)`; apply the sigmoid gate and project."""
        batch, seq_len = attn.shape[:2]
        flat = attn.reshape(batch, seq_len, self.cfg.num_attention_heads * self.cfg.head_dim)
        out: torch.Tensor = self.o_proj(flat * torch.sigmoid(gate))
        return out


class _QwenDecoderLayer(nn.Module):
    """One decoder layer; `layer_kind` picks which mixer it holds."""

    def __init__(
        self,
        cfg: Qwen35Config,
        layer_kind: str,
        rotary: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.layer_kind = layer_kind
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if layer_kind == LINEAR_ATTENTION:
            self.linear_attn = _QwenGatedDeltaNet(cfg)
        else:
            self.self_attn = _QwenGatedAttention(cfg, rotary=rotary)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        hidden: torch.Tensor,
        layer_state: QwenGdnLayerState | QwenAttentionLayerState | None,
        row_starts: torch.Tensor,
        kv_len: int | None,
        host_starts: list[int] | None = None,
        positions: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        normed = self.input_layernorm(hidden)
        if self.layer_kind == LINEAR_ATTENTION:
            mixed = self.linear_attn(normed, layer_state, row_starts, kv_len)
        else:
            mixed = self.self_attn(
                normed,
                layer_state,
                row_starts,
                kv_len,
                host_starts,
                positions=positions,
                position_embeddings=position_embeddings,
            )
        hidden = hidden + mixed
        out: torch.Tensor = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return out


class _QwenInnerModel(nn.Module):
    def __init__(self, cfg: Qwen35Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = RotaryEmbedding(cfg.rotary_dim, base=cfg.rope_theta)
        self.layers = nn.ModuleList(
            _QwenDecoderLayer(cfg, kind, rotary=self.rotary_emb) for kind in cfg.layer_types
        )
        self.norm = GemmaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


@register_model
class Qwen35ForConditionalGeneration(BaseCausalLM):
    """Qwen hybrid text backbone (Qwen3.5 / Qwen3.6 / Qwen3.8)."""

    HF_ARCHITECTURE: ClassVar[str] = "Qwen3_5ForConditionalGeneration"
    Config: ClassVar[type] = Qwen35Config
    USES_STATE_CACHE: ClassVar[bool] = True
    # `decode_step_static` is safe to capture in a CUDA graph.
    SUPPORTS_DECODE_CUDA_GRAPH: ClassVar[bool] = True

    def __init__(self, cfg: Qwen35Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _QwenInnerModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        # Latent Sparse Attention sizes once `enable_lsa` ran, else None.
        self.lsa: LsaConfig | None = None

    def enable_lsa(
        self,
        maps: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        lsa: LsaConfig | None = None,
    ) -> None:
        """Make every full-attention layer read only the keys LSA selects.

        Call it before building a state cache, which then gets the bucket
        buffers. A captured decode step cannot cluster the key blocks it
        closes, so `after_decode_step` does that after each step.

        Args:
            maps: decoder layer index -> `(query_map, key_map)`, each
                `[num_key_value_heads * (head_dim - rotary_dim), index_dim]`.
                Every full-attention layer needs a pair. Other entries are
                ignored.
            lsa: selection sizes, the served flat design by default.
        """
        lsa = lsa or LsaConfig()
        cfg = self.cfg
        input_dim = cfg.num_key_value_heads * (cfg.head_dim - cfg.rotary_dim)
        full = [i for i, kind in enumerate(cfg.layer_types) if kind == FULL_ATTENTION]
        missing = sorted(set(full) - set(maps))
        if missing:
            raise ValueError(f"LSA maps are missing full-attention layers {missing}")
        for layer_idx in full:
            for name, tensor in zip(("query", "key"), maps[layer_idx], strict=True):
                if tuple(tensor.shape) != (input_dim, lsa.index_dim):
                    raise ValueError(
                        f"layer {layer_idx} {name} map is {tuple(tensor.shape)}, "
                        f"expected ({input_dim}, {lsa.index_dim})"
                    )
        for layer_idx in full:
            attention = self.model.layers[layer_idx].self_attn
            assert isinstance(attention, _QwenGatedAttention)
            query_map, key_map = maps[layer_idx]
            attention.enable_lsa(lsa, query_map, key_map)
        self.lsa = lsa

    def disable_lsa(self) -> None:
        """Go back to dense attention in every full-attention layer.

        A state cache built while LSA was on no longer fits the model, so
        build a new one.
        """
        for layer in self.model.layers:
            attention = getattr(layer, "self_attn", None)
            if isinstance(attention, _QwenGatedAttention):
                attention.lsa = None
                attention.lsa_projection = None
        self.lsa = None

    def _plan_attention(
        self, state_cache: Qwen35StateCache, lengths: list[int], q_len: int
    ) -> None:
        """Plan the FlashInfer attention of one step, when FlashInfer runs it.

        `lengths[b]` is row `b`'s cache length after the span of `q_len`
        tokens, on the host. LSA layers select their own keys and need no plan.
        """
        if self.lsa is not None:
            return
        states = [
            state
            for state in (state_cache.layer(i) for i in range(state_cache.num_layers))
            if isinstance(state, QwenAttentionLayerState)
        ]
        plan_contiguous_step(
            states,
            lengths,
            q_len,
            num_q_heads=self.cfg.num_attention_heads,
            scale=self.cfg.head_dim**-0.5,
        )

    def before_decode_step(self, positions: torch.Tensor, state_cache: Qwen35StateCache) -> None:
        """Plan the attention of the `decode_step_static` call that comes next.

        `DecodeCudaGraph` calls this before every replay, with the positions
        it replays. Host positions cost no sync.
        """
        lengths = [int(p) + 1 for p in positions.tolist()]
        self._plan_attention(state_cache, lengths, 1)

    def after_decode_step(self, positions: torch.Tensor, state_cache: Qwen35StateCache) -> None:
        """Cluster the LSA key blocks that a `decode_step_static` call closed.

        The static step writes each row's key at `positions[b]` but cannot
        cluster, because Ward merging decides its rounds on the host. A row
        closes a block when its position is the block's last. `DecodeCudaGraph`
        calls this after every replay, with the positions it replayed. Host
        positions cost no sync. Without LSA this does nothing.
        """
        if self.lsa is None:
            return
        host_starts = [int(p) for p in positions.tolist()]
        for layer_idx, layer in enumerate(self.model.layers):
            attention = getattr(layer, "self_attn", None)
            if isinstance(attention, _QwenGatedAttention):
                layer_state = state_cache.layer(layer_idx)
                assert isinstance(layer_state, QwenAttentionLayerState)
                attention._lsa_close_blocks(layer_state, host_starts, 1)

    def _run(
        self,
        input_ids: torch.Tensor,
        state_cache: Qwen35StateCache | None,
        row_starts: torch.Tensor,
        kv_len: int | None = None,
        host_starts: list[int] | None = None,
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """`kv_len`: cache length after this span, for cached spans of 2+ tokens.

        `host_starts`: each row's first position on the host, which LSA
        layers need to cluster the key blocks the span closes.
        """
        hidden = self.model.embed_tokens(input_ids)
        batch, seq_len = input_ids.shape
        offsets = torch.arange(seq_len, device=hidden.device, dtype=torch.long)
        positions = row_starts.view(batch, 1) + offsets.view(1, seq_len)
        position_embeddings = self.model.rotary_emb(hidden, positions)
        for layer_idx, layer_module in enumerate(self.model.layers):
            layer_state = state_cache.layer(layer_idx) if state_cache is not None else None
            hidden = layer_module(
                hidden,
                layer_state,
                row_starts,
                kv_len,
                host_starts,
                positions=positions,
                position_embeddings=position_embeddings,
            )
        if last_token_only:
            hidden = hidden[:, -1:, :]
        hidden = self.model.norm(hidden)
        logits: torch.Tensor = self.lm_head(hidden)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        cu_seqlens_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standalone stateless prefill: `(B, T)` -> `(B, T, vocab)` logits.

        `past_key_values` and `cu_seqlens_q` keep the registry signature but
        are unused; this family decodes through `forward_decode_with_cache`,
        not PagedKVCache. `position_ids`, when given, supplies each row's
        starting absolute position.
        """
        del past_key_values, cu_seqlens_q
        batch = input_ids.shape[0]
        if position_ids is None:
            row_starts = torch.zeros(batch, dtype=torch.long, device=input_ids.device)
        else:
            row_starts = position_ids.reshape(batch, -1)[:, 0].to(torch.long)
        return self._run(input_ids, None, row_starts)

    @property
    def kv_cache_dims(self) -> KVCacheDims:
        """Reported size only; the family uses `Qwen35StateCache`.

        Only the full-attention layers hold per-token entries, so the
        reported per-token cost counts those heads.
        """
        return KVCacheDims(
            num_layers=sum(1 for k in self.cfg.layer_types if k == FULL_ATTENTION),
            num_kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
        )

    def build_state_cache(
        self,
        *,
        max_seq_len: int,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Qwen35StateCache:
        return Qwen35StateCache(
            build_qwen35_state_cache_specs(self.cfg, max_seq_len=max_seq_len, lsa=self.lsa),
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    def forward_prefill_with_cache(
        self,
        input_ids: torch.Tensor,
        *,
        state_cache: Qwen35StateCache,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Cache-aware prefill of `(B, T)`, CONTINUING from `state_cache.start_pos`.

        At `start_pos == 0` this is a fresh prefill; at `start_pos > 0` it is
        a chunked-prefill continuation, where the recurrent state and conv
        tails carry the left context and the attention buffers append at the
        offset. The caller advances `state_cache.start_pos` by `T` afterwards.
        When `last_token_only` is True, only the final position passes through
        `norm` and `lm_head`, returning `(B, 1, vocab)`.
        """
        self._check_cache(state_cache)
        batch, seq_len = input_ids.shape
        state_cache.check_capacity(state_cache.start_pos + seq_len)
        row_starts = torch.full(
            (batch,), state_cache.start_pos, dtype=torch.long, device=input_ids.device
        )
        end = state_cache.start_pos + seq_len
        self._plan_attention(state_cache, [end] * batch, seq_len)
        return self._run(
            input_ids,
            state_cache,
            row_starts,
            end,
            [state_cache.start_pos] * batch,
            last_token_only=last_token_only,
        )

    def forward_decode_with_cache(
        self,
        input_id: torch.Tensor,
        *,
        start_pos: int,
        state_cache: Qwen35StateCache,
    ) -> torch.Tensor:
        """One decode step at a uniform position: `(B, 1)` -> `(B, 1, vocab)`."""
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache expects shape (B, 1), got {tuple(input_id.shape)}"
            )
        self._check_cache(state_cache)
        state_cache.check_capacity(start_pos + 1)
        batch = input_id.shape[0]
        positions = torch.full((batch,), start_pos, dtype=torch.long, device=input_id.device)
        self._plan_attention(state_cache, [start_pos + 1] * batch, 1)
        return self._run(input_id, state_cache, positions, host_starts=[start_pos] * batch)

    def forward_decode_with_cache_ragged(
        self,
        input_id: torch.Tensor,
        *,
        positions: torch.Tensor,
        state_cache: Qwen35StateCache,
    ) -> torch.Tensor:
        """One ragged decode step: B requests, each at its own `positions[b]`.

        The Gated DeltaNet layers are position-free so for them this is the
        batched step; only the full-attention layers consult `positions`, for
        per-row buffer offsets, rotary angles and causal lengths.
        """
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache_ragged expects (B, 1), got {tuple(input_id.shape)}"
            )
        self._check_cache(state_cache)
        batch = input_id.shape[0]
        if positions.shape != (batch,):
            raise ValueError(f"positions shape {tuple(positions.shape)} != (B={batch},)")
        if self.lsa is not None:
            # LSA clusters the blocks this step closes, which needs every
            # row's position on the host. This is the step's one sync.
            host_starts = [int(p) for p in positions.tolist()]
            state_cache.check_capacity(max(host_starts) + 1)
            return self._run(
                input_id, state_cache, positions.to(torch.long), host_starts=host_starts
            )
        # One sync for the host positions, which the capacity check and the
        # attention plan both need.
        host_positions = [int(p) for p in positions.tolist()]
        state_cache.check_capacity(max(host_positions) + 1)
        self._plan_attention(state_cache, [p + 1 for p in host_positions], 1)
        return self.decode_step_static(input_id, positions.to(torch.long), state_cache)

    def decode_step_static(
        self,
        input_id: torch.Tensor,
        positions: torch.Tensor,
        state_cache: Qwen35StateCache,
    ) -> torch.Tensor:
        """The ragged decode step without the host-side checks.

        `(B, 1)` token ids and `(B,)` int64 positions, both on the model's
        device. It has no host sync and no data-dependent shape, and it
        updates `state_cache` only in place, so `DecodeCudaGraph` can capture
        it. The caller checks capacity and shapes. When FlashInfer runs the
        attention, the caller plans the step first with `before_decode_step`.
        With LSA on, the caller also runs `after_decode_step` after each step.
        `DecodeCudaGraph` does both.
        """
        return self._run(input_id, state_cache, positions)

    def _check_cache(self, state_cache: Qwen35StateCache) -> None:
        if state_cache.num_layers != self.cfg.num_hidden_layers:
            raise ValueError(
                f"state_cache has {state_cache.num_layers} layers, "
                f"model has {self.cfg.num_hidden_layers}"
            )
        for spec in state_cache.layer_specs:
            if isinstance(spec, QwenAttentionStateSpec) and spec.lsa != self.lsa:
                raise ValueError(
                    f"state_cache was built for LSA {spec.lsa}, model runs LSA {self.lsa}; "
                    "rebuild the cache after enable_lsa"
                )

    def expected_missing_state_keys(self) -> set[str]:
        return {"lm_head.weight"} if self.cfg.tie_word_embeddings else set()

    @classmethod
    def from_checkpoint(
        cls,
        name_or_path: str,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Qwen35ForConditionalGeneration:
        """Build the model in `dtype` on `device`, then stream the weights in.

        The generic `load_model` builds the model in fp32 on the host and then
        holds the whole checkpoint next to it, about 4x the bf16 weights. For
        the 4B that is more than a 16 GB machine has. Here the model is built
        directly in `dtype` on `device` and the checkpoint is copied in one
        shard at a time, so peak memory is the model plus one shard.
        `StateCacheGenerator.from_pretrained` calls this method.
        """
        from transformers import AutoConfig

        cfg = Qwen35Config.from_hf(AutoConfig.from_pretrained(name_or_path))
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(device):
                model = cls(cfg)
        finally:
            torch.set_default_dtype(previous_dtype)
        model.eval()
        cls.load_weights_streaming(model, name_or_path)
        return model

    @staticmethod
    def load_weights(model: BaseCausalLM, hf_state_dict: dict[str, torch.Tensor]) -> None:
        if not isinstance(model, Qwen35ForConditionalGeneration):
            raise TypeError(
                f"Qwen35ForConditionalGeneration.load_weights expects a "
                f"Qwen35ForConditionalGeneration, got {type(model).__name__}"
            )
        _require_single_rank()
        remapped = _remap_qwen35_state(hf_state_dict)
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        missing_set = set(missing) - model.expected_missing_state_keys()
        if missing_set or unexpected:
            raise ValueError(
                f"weight load mismatch for Qwen35ForConditionalGeneration: "
                f"missing={sorted(missing_set)}, unexpected={sorted(unexpected)}"
            )

    @staticmethod
    def load_weights_streaming(model: BaseCausalLM, name_or_path: str) -> None:
        """Copy a safetensors checkpoint into `model` one shard at a time.

        Same key handling and coverage check as `load_weights`. Each shard is
        read on the host in the model's dtype, copied into the existing
        parameters (which keep their device), and released before the next
        shard loads.
        """
        if not isinstance(model, Qwen35ForConditionalGeneration):
            raise TypeError(
                f"Qwen35ForConditionalGeneration.load_weights_streaming expects a "
                f"Qwen35ForConditionalGeneration, got {type(model).__name__}"
            )
        _require_single_rank()
        from mini_infer.models.loader import iter_safetensors_shards

        dtype = next(model.parameters()).dtype
        model_keys = set(model.state_dict().keys())
        consumed: set[str] = set()
        for shard in iter_safetensors_shards(name_or_path, device="cpu", dtype=dtype):
            remapped = _remap_qwen35_state(shard)
            # Drop this loop's references before the next shard loads, or two
            # shards are alive at once.
            del shard
            if remapped:
                missing, unexpected = model.load_state_dict(remapped, strict=False)
                if unexpected:
                    raise ValueError(
                        f"weight load mismatch for Qwen35ForConditionalGeneration: "
                        f"unexpected={sorted(unexpected)}"
                    )
                consumed |= model_keys - set(missing)
            del remapped
        leftover = model_keys - consumed - model.expected_missing_state_keys()
        if leftover:
            raise ValueError(
                f"weight load mismatch for Qwen35ForConditionalGeneration: "
                f"missing={sorted(leftover)}"
            )


def _require_single_rank() -> None:
    from mini_infer.distributed.group import get_world_size

    if get_world_size() != 1:
        raise NotImplementedError(
            "Qwen35ForConditionalGeneration is single-rank only for now: TP would "
            "shard the fused Gated DeltaNet conv channels and the per-head matrix "
            "state. A follow-up, like Kimi Linear."
        )


def _remap_qwen35_state(hf_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint keys to module keys.

    Three adjustments: drop the vision tower and the multi-token-prediction
    head, lift the text backbone out of `model.language_model.` (the
    multimodal wrapper's nesting), and squeeze the depthwise conv taps from
    `(channels, 1, kernel)` to `(channels, kernel)`.
    """
    remapped: dict[str, torch.Tensor] = {}
    for key, tensor in hf_state_dict.items():
        if _DROP_RE.match(key):
            continue
        name = key
        if name.startswith(_LANGUAGE_MODEL_PREFIX):
            name = "model." + name[len(_LANGUAGE_MODEL_PREFIX) :]
        if name.endswith("conv1d.weight") and tensor.dim() == 3:
            tensor = tensor.squeeze(1)
        remapped[name] = tensor
    return remapped


__all__ = [
    "Qwen35Config",
    "Qwen35ForConditionalGeneration",
    "build_qwen35_state_cache_specs",
]
