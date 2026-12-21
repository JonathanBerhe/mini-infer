"""Mistral 5 (NemoChonk) hybrid text model on the state-cache path.

Mistral 5 (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and
`mistralai/NemoChonk-Flash-422B-A24B-Preview`) combines four primitives on top
of a 3-stream wide residual highway:

  - Wide residual streams (`WideResidualConnection` / `WideResidualReadout`):
    each sublayer reads a learned sigmoid-weighted sum of `S` residual streams
    (3 in Nano and Flash) in fp32, normalizes it with RMSNorm, and writes its
    output back in fp32 with learned write and retention gates.
  - Gated DeltaProduct (GDP) linear attention (`M` sublayers): fixed-size fp32
    matrix state per head with `num_householder` (3) rank-1 delta-rule updates
    per token, depthwise causal conv1d + SiLU, softplus scalar decay with an
    optional lower clamp (`-20.0` in Flash), and Mamba-2 gated group RMSNorm.
  - DeepSeek Sparse Attention (DSA) MQA (`*` sublayers): NoPE multi-query
    attention (`n_kv_heads=1`, `head_dim=256`) paired with a lightning indexer
    that selects the top `index_topk` (2048) keys per query.
  - Clamped squared-ReLU FFNs (`-` sublayers) and Shortcut Latent MoE (`E`
    sublayers): non-gated MLPs with `relu(scale * tanh(x / scale))^2`. In MoE
    blocks (`shortcut_moe_pos1=True`), the router and latent routed experts
    read the wide residual streams BEFORE the mixer writes to them, while the
    shared expert reads the post-mixer streams.

Serving: `USES_STATE_CACHE = True` routes both `MistralLarge5ForCausalLM` and
`MistralLarge5ForConditionalGeneration` (text-only) to
`MistralLarge5StateCache`, `StateCacheContinuousScheduler`, and
`TpuCompiledStateDecode`. On TPU, `decode_step_static` runs with static shapes
and zero host syncs, routing MoE through `grouped_expert_mlp`.

Text only. The vision encoder, patch merger, and multi-token prediction layers
are dropped at load time. Consolidated checkpoints ship BF16 linears next to
`.qscale_weight` (ignored in BF16 mode) and MXFP4 packed routed experts
(`experts.{e}.w{1,2}.weight` + `.weight_scale`), which the loader transfers as
compact bytes and dequantizes to BF16 on the target device.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from mini_infer.cache.contiguous_attention import (
    contiguous_attention,
    contiguous_backend,
    plan_contiguous_step,
)
from mini_infer.device import is_cuda_device, is_tpu_device
from mini_infer.models import register_model
from mini_infer.models.base import BaseCausalLM, KVCacheDims
from mini_infer.models.blocks.kda import (
    causal_conv1d_prefill,
    causal_conv1d_step,
    l2norm,
)
from mini_infer.models.blocks.moe.grouped_experts import (
    grouped_expert_mlp,
    supports_grouped_experts,
)
from mini_infer.models.blocks.rmsnorm import RMSNorm
from mini_infer.models.mistral.gdp import (
    gdp_chunkwise,
    gdp_gated_group_rmsnorm,
    gdp_log_decay,
    gdp_recurrent,
)
from mini_infer.models.mistral.mistral_large5_state_cache import (
    MistralGdpLayerState,
    MistralGdpStateSpec,
    MistralLarge5StateCache,
    MistralLarge5StateLayerSpec,
    MistralSparseMqaLayerState,
    MistralSparseMqaStateSpec,
)
from mini_infer.quant.mxfp4 import mx_scale_to_fp32
from mini_infer.quant.nvfp4 import dequantize_nvfp4_to_bf16

LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
FFN_NONE = "none"
FFN_DENSE = "dense"
FFN_MOE = "moe"

_HYBRID_MIXER_SYMBOLS: dict[str, str] = {
    "M": LINEAR_ATTENTION,
    "*": FULL_ATTENTION,
}
_HYBRID_FFN_SYMBOLS: dict[str, str] = {
    "-": FFN_DENSE,
    "E": FFN_MOE,
}

# Up to this many (token, expert) pairs on CPU or non-Hopper CUDA, gather active
# expert weights without a host sync. Larger prefills loop over active experts.
_GATHER_EXPERT_LIMIT = 64

# Streaming checkpoint batch size (~1 GiB) so peak host RAM stays bounded.
_STREAM_BATCH_BYTES = 1 << 30

# Query tile sizes that bound peak workspace memory during long sparse prefills.
_INDEXER_QUERY_TILE = 512
_SPARSE_ATTN_QUERY_TILE = 64

# Retention logit that gives `1 - 0.1 * sigmoid(-logit) ~= 0.999` at init.
_DEFAULT_RETENTION_LOGIT = 4.6

_SUBLAYER_WEIGHT_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_EXPERT_WEIGHT_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_packed|weight_scale)$"
)
_CONV_WEIGHT_RE = re.compile(r"^(model\.layers\.\d+\.self_attn)\.(q|k|v)_conv1d\.weight$")
_GDP_PROJ_RE = re.compile(
    r"^(model\.layers\.\d+\.self_attn)\.(wq|wk|wv|wo_gate|w_decay|w_beta)\.weight$"
)
_MQA_PROJ_RE = re.compile(r"^(model\.layers\.\d+\.self_attn)\.(wq|wk|wv)\.weight$")
_INDEXER_PROJ_RE = re.compile(
    r"^(model\.layers\.\d+\.self_attn\.indexer)\.(wk|weights_proj)\.weight$"
)
_DROP_PREFIXES = (
    "mtp_",
    "mtp.",
    "vision_encoder.",
    "vision_tower.",
    "multi_modal_projector.",
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Mistral 5 `hybrid_layer_pattern` into mixer and FFN lists.

    Each character is one sublayer. Mixers are `M` (GDP) and `*` (Sparse MQA).
    An FFN character (`-` dense or `E` MoE) attaches to the mixer directly
    before it. A mixer followed by another mixer gets `"none"` for its FFN.
    """
    if not pattern:
        raise ValueError("hybrid_layer_pattern must be non-empty")
    mixers: list[str] = []
    ffns: list[str] = []
    for idx, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append(FFN_NONE)
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == FFN_NONE:
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"unexpected {symbol!r} at position {idx} of hybrid_layer_pattern {pattern!r}"
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in `pattern` to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        elif symbol not in _HYBRID_FFN_SYMBOLS or block < 0:
            raise ValueError(f"invalid hybrid_layer_pattern {pattern!r}")
        blocks.append(block)
    return blocks


def _expand_sublayer_pattern(values: list[str], target_len: int) -> list[str]:
    if not values:
        raise ValueError("sublayer pattern must be non-empty")
    if len(values) == target_len:
        return values
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"cannot expand pattern of length {len(values)} to {target_len}")


@dataclass(frozen=True)
class MistralLarge5LayerSpec:
    """Architecture choices of one Mistral Large 5 decoder block."""

    layer_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str  # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == LINEAR_ATTENTION

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == FFN_MOE

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != FFN_NONE


@dataclass
class MistralLarge5Config:
    """Text-backbone configuration for Mistral 5 (NemoChonk Nano and Flash)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    hybrid_layer_pattern: str
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    moe_latent_size: int
    v_head_dim: int | None = None
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576
    residual_in_fp32: bool = False
    unemb_logits_in_fp32: bool = True
    softmax_tanh_gating: float | None = None
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    activation_tanh_clamp_scale: float = 16.0
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    n_shared_experts: int = 1
    routed_scaling_factor: float = 1.0
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    index_topk_pattern: tuple[str, ...] | None = None
    _cached_specs: tuple[MistralLarge5LayerSpec, ...] = field(init=False, repr=False, compare=False)
    _cached_sublayer_blocks: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.linear_num_key_heads != self.linear_num_value_heads:
            raise ValueError(
                f"Mistral 5 GDP requires linear_num_key_heads == linear_num_value_heads, "
                f"got {self.linear_num_key_heads} and {self.linear_num_value_heads}"
            )
        if self.scoring_func not in ("sigmoid", "softmax"):
            raise ValueError(f"unsupported scoring_func {self.scoring_func!r}")
        if self.router_bias_space not in ("score", "logit"):
            raise ValueError(f"unsupported router_bias_space {self.router_bias_space!r}")
        self._cached_specs = tuple(self._build_layer_specs())
        self._cached_sublayer_blocks = tuple(blocks_of_sublayers(self.hybrid_layer_pattern))

    def _build_layer_specs(self) -> list[MistralLarge5LayerSpec]:
        mixers, ffns = parse_hybrid_layer_pattern(self.hybrid_layer_pattern)
        use_dsa = self.index_topk is not None
        pattern = self.index_topk_pattern
        if pattern is not None and len(pattern) != len(mixers):
            raise ValueError(
                f"index_topk_pattern length {len(pattern)} != block count {len(mixers)}"
            )
        specs: list[MistralLarge5LayerSpec] = []
        seen_full_indexer = False
        for idx, (mixer, ffn) in enumerate(zip(mixers, ffns, strict=True)):
            if not use_dsa or mixer != FULL_ATTENTION:
                is_sparse = False
                has_indexer = False
            elif pattern is not None:
                mode = pattern[idx]
                if mode not in ("D", "F", "S"):
                    raise ValueError(f"unsupported index_topk_pattern mode {mode!r}")
                if mode == "S" and not seen_full_indexer:
                    raise ValueError(
                        f"index_topk_pattern has 'S' at block {idx} before any 'F' block"
                    )
                is_sparse = mode in ("F", "S")
                has_indexer = mode == "F"
                if has_indexer:
                    seen_full_indexer = True
            else:
                is_sparse = True
                has_indexer = True
                seen_full_indexer = True
            specs.append(
                MistralLarge5LayerSpec(
                    layer_idx=idx,
                    mixer_type=mixer,
                    ffn_type=ffn,
                    use_sparse=is_sparse,
                    has_indexer=has_indexer,
                )
            )
        return specs

    @property
    def effective_v_head_dim(self) -> int:
        return self.v_head_dim if self.v_head_dim is not None else self.head_dim

    @property
    def layer_specs(self) -> list[MistralLarge5LayerSpec]:
        return list(self._cached_specs)

    @property
    def num_hidden_layers(self) -> int:
        return len(self._cached_specs)

    @property
    def sublayer_blocks(self) -> list[int]:
        return list(self._cached_sublayer_blocks)

    @property
    def gdp_q_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_num_householder * self.linear_key_head_dim

    @property
    def gdp_v_dim(self) -> int:
        return (
            self.linear_num_value_heads * self.linear_num_householder * self.linear_value_head_dim
        )

    @property
    def gdp_output_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdp_conv_channels(self) -> int:
        return self.gdp_q_dim + self.gdp_k_dim + self.gdp_v_dim

    @classmethod
    def from_hf(cls, hf_config: Any) -> MistralLarge5Config:
        """Build from a native Mistral `params.json` or an adapted HF config."""
        if isinstance(hf_config, dict):
            hf_config = SimpleNamespace(**hf_config)
        text = getattr(hf_config, "text_config", None) or hf_config
        if isinstance(text, dict):
            text = SimpleNamespace(**text)
        if getattr(text, "gdp", None) is not None:
            return cls._from_mistral_params(text)
        return cls._from_adapted_config(text)

    @classmethod
    def _from_mistral_params(cls, raw: Any) -> MistralLarge5Config:
        def get(name: str, default: Any = None, *, required: bool = False) -> Any:
            val = getattr(raw, name, None)
            if val is None:
                if required:
                    raise ValueError(f"Mistral 5 params.json is missing required field {name!r}")
                return default
            return val

        layer_naming = get("layer_naming_convention", "megatron")
        if layer_naming != "megatron":
            raise ValueError(
                f"Mistral 5 expects layer_naming_convention='megatron', got {layer_naming!r}"
            )
        ffn_type = get("ffn_type", "squared_relu")
        if ffn_type != "squared_relu":
            raise ValueError(f"Mistral 5 expects ffn_type='squared_relu', got {ffn_type!r}")
        nope = get("nope", "nope")
        if nope != "nope":
            raise ValueError(f"Mistral 5 expects nope='nope', got {nope!r}")

        pattern = str(get("hybrid_layer_pattern", required=True))
        n_sublayers = int(get("n_layers", len(pattern)))
        if len(pattern) != n_sublayers:
            raise ValueError(
                f"hybrid_layer_pattern has {len(pattern)} sublayers, but n_layers={n_sublayers}"
            )
        mixers, _ = parse_hybrid_layer_pattern(pattern)

        gdp = dict(get("gdp", required=True))
        decay = gdp.get("decay") or {
            "activation": "softplus",
            "lower_bound": gdp.get("decay_lower_bound"),
        }
        if (
            int(gdp["n_v_heads"]) != int(gdp["n_qk_heads"])
            or gdp.get("output_gate") != "mamba2"
            or decay.get("activation") != "softplus"
        ):
            raise ValueError(
                f"Mistral 5 GDP requires n_qk_heads == n_v_heads, output_gate='mamba2', "
                f"and softplus decay, got {gdp!r}"
            )
        lower_bound = decay.get("lower_bound")

        residual = dict(get("residual", required=True))
        wide_residual = dict(residual["wide_residual"])
        retention = dict(wide_residual["retention"])

        moe = dict(get("moe", required=True))
        if not moe.get("shortcut_moe_pos1", True):
            raise ValueError("Mistral 5 expects moe.shortcut_moe_pos1=True")
        if not moe.get("expert_latent_rms_norm", True):
            raise ValueError("Mistral 5 expects moe.expert_latent_rms_norm=True")
        renorm_strategy = str(moe.get("renorm_strategy", "NORMALIZED_SIGMOID"))
        scoring_func = "sigmoid" if renorm_strategy == "NORMALIZED_SIGMOID" else "softmax"
        norm_topk_prob = renorm_strategy in ("NORMALIZED_SIGMOID", "WEIGHTS")

        dsa = get("dsa")
        index_topk: int | None = None
        index_n_heads = 4
        index_head_dim = 128
        indexer_norm_eps = 1e-6
        index_topk_pattern: tuple[str, ...] | None = None
        if isinstance(dsa, dict) and dsa.get("topk"):
            index_topk = int(dsa["topk"])
            index_n_heads = int(dsa["n_heads"])
            index_head_dim = int(dsa["head_dim"])
            indexer_norm_eps = float(dsa.get("norm_eps", 1e-6))
            sharing_raw = dsa.get("sharing")
            if sharing_raw is not None:
                raw_parts = (
                    [str(part).strip() for part in sharing_raw]
                    if isinstance(sharing_raw, (list, tuple))
                    else [part.strip() for part in str(sharing_raw).split(",")]
                )
                sublayer_sharing = _expand_sublayer_pattern(raw_parts, len(pattern))
                block_modes = [
                    {"full": "F", "shared": "S", "off": "D"}[mode]
                    for mode, ch in zip(sublayer_sharing, pattern, strict=True)
                    if ch in _HYBRID_MIXER_SYMBOLS
                ]
                index_topk_pattern = tuple(block_modes)
            else:
                index_topk_pattern = tuple("F" if lt == FULL_ATTENTION else "D" for lt in mixers)

        max_pos = max(
            int(get("max_position_embeddings", 0) or 0),
            int(get("max_seq_len", 0) or 0),
            128_000,
        )
        soft_cap = get("softmax_tanh_gating")
        v_head_dim = get("v_head_dim")
        return cls(
            vocab_size=int(get("vocab_size", required=True)),
            hidden_size=int(get("dim", required=True)),
            intermediate_size=int(get("hidden_dim", required=True)),
            hybrid_layer_pattern=pattern,
            num_attention_heads=int(get("n_heads", required=True)),
            num_key_value_heads=int(get("n_kv_heads", 1)),
            head_dim=int(get("head_dim", required=True)),
            v_head_dim=None if v_head_dim is None else int(v_head_dim),
            rms_norm_eps=float(get("norm_eps", 1e-5)),
            tie_word_embeddings=bool(get("tied_embeddings", False)),
            max_position_embeddings=max_pos,
            residual_in_fp32=bool(get("residual_in_fp32", False)),
            unemb_logits_in_fp32=bool(get("unemb_logits_in_fp32", True)),
            softmax_tanh_gating=None if soft_cap is None else float(soft_cap),
            num_residual_streams=int(wide_residual["num_residuals"]),
            wide_residual_max_forget=float(retention["max_forget"]),
            activation_tanh_clamp_scale=float(get("squared_relu_tanh_clamp_scale", 16.0)),
            linear_num_key_heads=int(gdp["n_qk_heads"]),
            linear_num_value_heads=int(gdp["n_v_heads"]),
            linear_key_head_dim=int(gdp["qk_head_dim"]),
            linear_value_head_dim=int(gdp["v_head_dim"]),
            linear_conv_kernel_dim=int(gdp.get("conv_kernel_size", 4)),
            linear_num_householder=int(gdp.get("num_householder", 3)),
            linear_decay_lower_bound=None if lower_bound is None else float(lower_bound),
            n_routed_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            moe_intermediate_size=int(moe["expert_hidden_dim"]),
            moe_latent_size=int(moe["expert_latent_dim"]),
            n_shared_experts=int(moe.get("num_shared_experts", 1)),
            routed_scaling_factor=float(moe.get("routed_scale", 1.0)),
            scoring_func=scoring_func,
            norm_topk_prob=norm_topk_prob,
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe.get("router_bias_space", "score")),
            index_topk=index_topk,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            indexer_norm_eps=indexer_norm_eps,
            index_topk_pattern=index_topk_pattern,
        )

    @classmethod
    def _from_adapted_config(cls, cfg: Any) -> MistralLarge5Config:
        def get(name: str, default: Any = None, *, required: bool = False) -> Any:
            val = getattr(cfg, name, None)
            if val is None:
                if required:
                    raise ValueError(f"Mistral 5 config is missing required field {name!r}")
                return default
            return val

        pattern = get("hybrid_layer_pattern")
        if pattern is None:
            layer_types = get("layer_types", required=True)
            ffn_types = get("ffn_layer_types", required=True)
            parts: list[str] = []
            for mixer, ffn in zip(layer_types, ffn_types, strict=True):
                parts.append("M" if mixer == LINEAR_ATTENTION else "*")
                if ffn == FFN_DENSE:
                    parts.append("-")
                elif ffn == FFN_MOE:
                    parts.append("E")
            pattern = "".join(parts)

        raw_topk_pattern = get("index_topk_pattern")
        topk_pattern = (
            tuple(str(x) for x in raw_topk_pattern) if raw_topk_pattern is not None else None
        )
        lower_bound = get("linear_decay_lower_bound")
        soft_cap = get("softmax_tanh_gating")
        v_head_dim = get("v_head_dim")
        index_topk = get("index_topk")
        head_dtype = get("head_dtype")
        unemb_fp32 = bool(get("unemb_logits_in_fp32", head_dtype == "float32"))

        return cls(
            vocab_size=int(get("vocab_size", required=True)),
            hidden_size=int(get("hidden_size", required=True)),
            intermediate_size=int(get("intermediate_size", required=True)),
            hybrid_layer_pattern=str(pattern),
            num_attention_heads=int(get("num_attention_heads", required=True)),
            num_key_value_heads=int(get("num_key_value_heads", 1)),
            head_dim=int(get("head_dim", required=True)),
            v_head_dim=None if v_head_dim is None else int(v_head_dim),
            rms_norm_eps=float(get("rms_norm_eps", 1e-5)),
            tie_word_embeddings=bool(get("tie_word_embeddings", False)),
            max_position_embeddings=int(get("max_position_embeddings", 1048576)),
            residual_in_fp32=bool(get("residual_in_fp32", False)),
            unemb_logits_in_fp32=unemb_fp32,
            softmax_tanh_gating=None if soft_cap is None else float(soft_cap),
            num_residual_streams=int(get("num_residual_streams", 3)),
            wide_residual_max_forget=float(get("wide_residual_max_forget", 0.1)),
            activation_tanh_clamp_scale=float(get("activation_tanh_clamp_scale", 16.0)),
            linear_num_key_heads=int(get("linear_num_key_heads", required=True)),
            linear_num_value_heads=int(get("linear_num_value_heads", required=True)),
            linear_key_head_dim=int(get("linear_key_head_dim", required=True)),
            linear_value_head_dim=int(get("linear_value_head_dim", required=True)),
            linear_conv_kernel_dim=int(get("linear_conv_kernel_dim", 4)),
            linear_num_householder=int(get("linear_num_householder", 3)),
            linear_decay_lower_bound=None if lower_bound is None else float(lower_bound),
            n_routed_experts=int(get("n_routed_experts", required=True)),
            num_experts_per_tok=int(get("num_experts_per_tok", required=True)),
            moe_intermediate_size=int(get("moe_intermediate_size", required=True)),
            moe_latent_size=int(get("moe_latent_size", required=True)),
            n_shared_experts=int(get("n_shared_experts", 1)),
            routed_scaling_factor=float(get("routed_scaling_factor", 1.0)),
            scoring_func=str(get("scoring_func", "sigmoid")),
            norm_topk_prob=bool(get("norm_topk_prob", True)),
            use_load_balancing_bias=bool(get("use_load_balancing_bias", True)),
            router_bias_space=str(get("router_bias_space", "score")),
            index_topk=None if index_topk is None else int(index_topk),
            index_n_heads=int(get("index_n_heads", 4)),
            index_head_dim=int(get("index_head_dim", 128)),
            indexer_norm_eps=float(get("indexer_norm_eps", 1e-6)),
            index_topk_pattern=topk_pattern,
        )


def build_mistral_large5_state_cache_specs(
    cfg: MistralLarge5Config, *, max_seq_len: int
) -> list[MistralLarge5StateLayerSpec]:
    """Build one state-cache specification per Mistral Large 5 decoder block."""
    specs: list[MistralLarge5StateLayerSpec] = []
    for layer_spec in cfg.layer_specs:
        if layer_spec.is_linear_attention:
            specs.append(
                MistralGdpStateSpec(
                    num_v_heads=cfg.linear_num_value_heads,
                    head_k_dim=cfg.linear_key_head_dim,
                    head_v_dim=cfg.linear_value_head_dim,
                    conv_channels=cfg.gdp_conv_channels,
                    conv_kernel_size=cfg.linear_conv_kernel_dim,
                )
            )
        else:
            specs.append(
                MistralSparseMqaStateSpec(
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    v_head_dim=cfg.effective_v_head_dim,
                    max_seq_len=max_seq_len,
                    index_head_dim=cfg.index_head_dim if layer_spec.has_indexer else None,
                )
            )
    return specs


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Compute `relu(clamp_scale * tanh(x.float() / clamp_scale))^2`."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return functional.relu(clamped).square().to(x.dtype)


class WideResidualReadout(nn.Module):
    """Mixes `num_residuals` wide residual streams into one model-width tensor."""

    _FP32_PARAM_NAMES: ClassVar[tuple[str, ...]] = ("read_logit",)

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32))

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> WideResidualReadout:
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]
        for attr in self._FP32_PARAM_NAMES:
            param = getattr(self, attr, None)
            if isinstance(param, nn.Parameter) and param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
        return self

    def _mix_fp32(self, streams: torch.Tensor) -> torch.Tensor:
        residuals = streams.reshape(*streams.shape[:-1], self.num_residuals, -1)
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        factors = torch.sigmoid(self.read_logit.float()).view(shape)
        return (residuals.float() * factors).sum(dim=-2)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        return self._mix_fp32(streams).to(streams.dtype)

    def read_normed(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        out: torch.Tensor = norm(self._mix_fp32(streams).to(norm.weight.dtype))
        return out


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer input from wide residual streams and writes its output."""

    _FP32_PARAM_NAMES: ClassVar[tuple[str, ...]] = (
        "read_logit",
        "write_logit",
        "retention_logit",
    )

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.full((num_residuals,), _DEFAULT_RETENTION_LOGIT, dtype=torch.float32)
        )

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = streams.reshape(*streams.shape[:-1], self.num_residuals, -1)
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write_scale = (2.0 * torch.sigmoid(self.write_logit.float())).view(shape)
        retention = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).view(
            shape
        )
        mixed = torch.addcmul(
            residuals.float() * retention,
            update.float().unsqueeze(-2),
            write_scale,
        )
        return mixed.to(residuals.dtype).flatten(-2)


class _DepthwiseConv1d(nn.Module):
    """Stacked depthwise conv taps `(channels, kernel_size)` with no bias."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, kernel_size))


class _GdpOutputNorm(nn.Module):
    """Per-channel affine weight for the GDP Mamba-2 gated group RMSNorm."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class MistralGDPAttention(nn.Module):
    """Gated DeltaProduct linear-attention mixer for Mistral 5."""

    def __init__(self, cfg: MistralLarge5Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.num_householder = cfg.linear_num_householder
        self.decay_lower_bound = cfg.linear_decay_lower_bound

        self.q_dim = cfg.gdp_q_dim
        self.k_dim = cfg.gdp_k_dim
        self.v_dim = cfg.gdp_v_dim
        self.conv_channels = cfg.gdp_conv_channels
        self.output_dim = cfg.gdp_output_dim
        self.beta_dim = self.num_v_heads * self.num_householder

        self.wqkv_gate = nn.Linear(
            cfg.hidden_size, self.conv_channels + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(cfg.hidden_size, self.num_v_heads + self.beta_dim, bias=False)
        self.conv1d = _DepthwiseConv1d(self.conv_channels, cfg.linear_conv_kernel_dim)
        self.A_log = nn.Parameter(torch.arange(1, self.num_v_heads + 1, dtype=torch.float32).log())
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.o_norm = _GdpOutputNorm(self.output_dim)
        self.o_proj = nn.Linear(self.output_dim, cfg.hidden_size, bias=False)

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> MistralGDPAttention:
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]
        for param in (self.A_log, self.dt_bias):
            if param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
        return self

    def forward(
        self,
        hidden: torch.Tensor,
        layer_state: MistralGdpLayerState | None,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden.shape
        qkv_gate = self.wqkv_gate(hidden)
        mixed_qkv = qkv_gate[..., : self.conv_channels]
        gate = qkv_gate[..., self.conv_channels :]

        decay_beta = self.w_decay_beta(hidden)
        decay_raw = decay_beta[..., : self.num_v_heads]
        beta_raw = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        g = gdp_log_decay(decay_raw, self.A_log, self.dt_bias, self.decay_lower_bound)
        beta = beta_raw.float().sigmoid()

        if layer_state is not None and seq_len == 1:
            conved, new_conv = causal_conv1d_step(
                mixed_qkv[:, 0], self.conv1d.weight, layer_state.conv
            )
            conved = conved.unsqueeze(1)
        else:
            conv_state = layer_state.conv if layer_state is not None else None
            conved, new_conv = causal_conv1d_prefill(mixed_qkv, self.conv1d.weight, conv_state)
        if layer_state is not None:
            layer_state.conv.copy_(new_conv)

        q_raw, k_raw, v_raw = torch.split(conved, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = q_raw.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k_raw.reshape(batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim)
        v = v_raw.reshape(batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim)

        q = l2norm(q) * (self.head_k_dim**-0.5)
        k = l2norm(k)

        initial_state = layer_state.recurrent_state if layer_state is not None else None
        if seq_len == 1:
            core, final_state = gdp_recurrent(q, k, v, g, beta, initial_state=initial_state)
        else:
            core, final_state = gdp_chunkwise(q, k, v, g, beta, initial_state=initial_state)
        if layer_state is not None:
            layer_state.recurrent_state.copy_(final_state)

        flat_core = core.reshape(batch, seq_len, self.output_dim)
        normed = gdp_gated_group_rmsnorm(
            flat_core,
            gate,
            self.o_norm.weight,
            group_size=self.head_v_dim,
            eps=self.cfg.rms_norm_eps,
        )
        out: torch.Tensor = self.o_proj(normed)
        return out


def _topk_lower_index_on_ties(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Return `scores.topk(k).indices` breaking equal scores toward the lower index.

    Packs each fp32 score into an order-preserving signed int32 in the high
    32 bits and `width - 1 - index` in the low 32 bits of an int64 key. Equal
    scores (such as multiple `0.0` values after ReLU) then select the same
    indices regardless of buffer width or platform sort order, with zero host
    syncs.
    """
    width = scores.shape[-1]
    bits = (scores.float() + 0.0).contiguous().view(torch.int32)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    tie_break = (width - 1 - torch.arange(width, device=scores.device, dtype=torch.int64)).view(
        *([1] * (scores.ndim - 1)), width
    )
    keys = (ordered.to(torch.int64) << 32) | tie_break
    return torch.topk(keys, k, dim=-1, largest=True, sorted=True).indices


class MistralLarge5Indexer(nn.Module):
    """DSA lightning indexer for Mistral 5 Sparse MQA layers (NoPE)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        index_topk: int,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.index_topk = index_topk
        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.wk_weights_proj = nn.Linear(hidden_size, head_dim + num_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=norm_eps)
        self.weights_scale = (head_dim**-0.5) * (num_heads**-0.5)

    def project_keys_and_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized `(B, T, head_dim)` indexer keys and `(B, T, H)` head weights."""
        kw = self.wk_weights_proj(x)
        k_raw = kw[..., : self.head_dim]
        w_raw = kw[..., self.head_dim :]
        k = functional.layer_norm(
            k_raw.float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(x.dtype)
        return k, w_raw.float() * self.weights_scale

    def keys(self, x: torch.Tensor) -> torch.Tensor:
        """Compute normalized indexer keys `(B, T, hidden)` -> `(B, T, head_dim)`."""
        return self.project_keys_and_weights(x)[0]

    def _select_tile(
        self,
        q_tile: torch.Tensor,
        w_tile: torch.Tensor,
        keys_t: torch.Tensor,
        valid_tile: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tile_len, _ = w_tile.shape
        key_len = keys_t.shape[2]
        q_flat = q_tile.reshape(batch, tile_len * self.num_heads, self.head_dim)
        raw_scores = torch.matmul(q_flat, keys_t).view(batch, tile_len, self.num_heads, key_len)
        per_head = functional.relu(raw_scores.float())
        scores = (per_head * w_tile.unsqueeze(-1)).sum(dim=2)
        scores = scores.masked_fill(~valid_tile, float("-inf"))
        top_indices = _topk_lower_index_on_ties(scores, self.index_topk)
        top_valid = valid_tile.gather(-1, top_indices)
        return top_indices, top_valid

    def select_indices(
        self,
        x: torch.Tensor,
        keys: torch.Tensor,
        valid: torch.Tensor,
        *,
        precomputed_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top `index_topk` key indices and their validity mask.

        Args:
            x: `(B, T, hidden)` normalized attention inputs.
            keys: `(B, K, head_dim)` cached indexer keys.
            valid: `(B, T, K)` causal validity mask.
            precomputed_weights: optional `(B, T, num_heads)` scaled weights from
                `project_keys_and_weights`.

        Returns:
            `(top_indices, top_valid)`, each of shape `(B, T, index_topk)`.
        """
        batch, seq_len, _ = x.shape
        q_in = functional.layer_norm(
            x.float(),
            (self.hidden_size,),
            self.q_input_norm.weight.float(),
            self.q_input_norm.bias.float(),
            self.q_input_norm.eps,
        ).to(x.dtype)
        q = self.wq_b(q_in).view(batch, seq_len, self.num_heads, self.head_dim)
        if precomputed_weights is not None:
            weights = precomputed_weights
        else:
            w_slice = self.wk_weights_proj.weight[self.head_dim :]
            weights = functional.linear(x, w_slice).float() * self.weights_scale

        keys_t = keys.to(q.dtype).transpose(1, 2)
        if seq_len <= _INDEXER_QUERY_TILE:
            return self._select_tile(q, weights, keys_t, valid)

        idx_chunks: list[torch.Tensor] = []
        val_chunks: list[torch.Tensor] = []
        for start in range(0, seq_len, _INDEXER_QUERY_TILE):
            end = min(seq_len, start + _INDEXER_QUERY_TILE)
            t_idx, t_val = self._select_tile(
                q[:, start:end], weights[:, start:end], keys_t, valid[:, start:end]
            )
            idx_chunks.append(t_idx)
            val_chunks.append(t_val)
        return torch.cat(idx_chunks, dim=1), torch.cat(val_chunks, dim=1)


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA lightning indexer."""

    def __init__(
        self,
        cfg: MistralLarge5Config,
        *,
        use_sparse: bool,
        has_indexer: bool,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_sparse = use_sparse
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.v_head_dim = cfg.effective_v_head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.k_dim = self.num_kv_heads * self.head_dim
        self.v_dim = self.num_kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5
        self.index_topk = cfg.index_topk

        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_dim + self.k_dim + self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, cfg.hidden_size, bias=False)
        self.indexer: MistralLarge5Indexer | None = (
            MistralLarge5Indexer(
                hidden_size=cfg.hidden_size,
                num_heads=cfg.index_n_heads,
                head_dim=cfg.index_head_dim,
                index_topk=cfg.index_topk,
                norm_eps=cfg.indexer_norm_eps,
            )
            if has_indexer and cfg.index_topk is not None
            else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        layer_state: MistralSparseMqaLayerState | None,
        row_starts: torch.Tensor,
        kv_len: int | None,
        shared_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        uniform_start: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch, seq_len, _ = hidden.shape
        qkv = self.qkv_proj(hidden)
        q_raw, k_raw, v_raw = torch.split(qkv, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        query = q_raw.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = k_raw.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        value = v_raw.reshape(batch, seq_len, self.num_kv_heads, self.v_head_dim)

        offsets = torch.arange(seq_len, device=hidden.device, dtype=torch.long)
        positions = row_starts.view(batch, 1) + offsets.view(1, seq_len)

        stateless_dense = layer_state is None and not (
            self.use_sparse and self.index_topk is not None and seq_len > self.index_topk
        )
        idx_k_new: torch.Tensor | None = None
        idx_weights: torch.Tensor | None = None
        if self.indexer is not None and not stateless_dense:
            idx_k_new, idx_weights = self.indexer.project_keys_and_weights(hidden)

        if layer_state is not None:
            if uniform_start is not None and seq_len > 1:
                end_pos = uniform_start + seq_len
                layer_state.k[:, uniform_start:end_pos] = key.to(layer_state.k.dtype)
                layer_state.v[:, uniform_start:end_pos] = value.to(layer_state.v.dtype)
                if idx_k_new is not None:
                    if layer_state.indexer_k is None:
                        raise RuntimeError(
                            "sparse attention layer with indexer lacks indexer_k buffer"
                        )
                    layer_state.indexer_k[:, uniform_start:end_pos] = idx_k_new.to(
                        layer_state.indexer_k.dtype
                    )
            else:
                rows = torch.arange(batch, device=hidden.device).view(batch, 1)
                layer_state.k[rows, positions] = key.to(layer_state.k.dtype)
                layer_state.v[rows, positions] = value.to(layer_state.v.dtype)
                if idx_k_new is not None:
                    if layer_state.indexer_k is None:
                        raise RuntimeError(
                            "sparse attention layer with indexer lacks indexer_k buffer"
                        )
                    layer_state.indexer_k[rows, positions] = idx_k_new.to(
                        layer_state.indexer_k.dtype
                    )

        # Decode path (seq_len == 1, cached). Static when kv_len is None.
        if layer_state is not None and seq_len == 1:
            return self._decode_cached(
                hidden,
                query,
                layer_state,
                positions,
                shared_topk,
                kv_len=kv_len,
                idx_weights=idx_weights,
            )

        # Prefill or stateless forward.
        if layer_state is None:
            keys = key.transpose(1, 2)
            values = value.transpose(1, 2)
            idx_keys = idx_k_new
            key_positions = positions
        else:
            if kv_len is None:
                raise ValueError("a cached span longer than one token needs kv_len")
            keys = layer_state.k[:, :kv_len].transpose(1, 2).to(query.dtype)
            values = layer_state.v[:, :kv_len].transpose(1, 2).to(query.dtype)
            idx_keys = (
                layer_state.indexer_k[:, :kv_len] if layer_state.indexer_k is not None else None
            )
            key_positions = (
                torch.arange(kv_len, device=hidden.device).view(1, kv_len).expand(batch, kv_len)
            )

        k_len = keys.shape[2]
        needs_sparse = self.use_sparse and self.index_topk is not None and k_len > self.index_topk

        # Use fast dense contiguous backends on CUDA when every key stays.
        if layer_state is not None and not needs_sparse and self.head_dim == self.v_head_dim:
            backend = contiguous_backend(layer_state.k)
            if backend == "flash_attn":
                attn = contiguous_attention(
                    query.transpose(1, 2),
                    layer_state.k,
                    layer_state.v,
                    positions[:, -1] + 1,
                    self.scale,
                )
                return self._project(attn), shared_topk
            if backend == "flashinfer":
                if layer_state.plan is None:
                    raise RuntimeError("plan the step first (plan_contiguous_step)")
                attn = layer_state.plan.run(query.transpose(1, 2), layer_state.k, layer_state.v)
                return self._project(attn), shared_topk

        valid = key_positions.view(batch, 1, k_len) <= positions.view(batch, seq_len, 1)
        group = self.num_heads // self.num_kv_heads

        if needs_sparse:
            if self.indexer is not None:
                assert idx_keys is not None
                shared_topk = self.indexer.select_indices(
                    hidden, idx_keys, valid, precomputed_weights=idx_weights
                )
            if shared_topk is None:
                raise RuntimeError("shared sparse attention layer received no topk selection")
            top_indices, top_valid = shared_topk
            return self._sparse_gathered_sdpa(query, keys, values, top_indices, top_valid), (
                shared_topk
            )

        if group == 1:
            attn = functional.scaled_dot_product_attention(
                query,
                keys,
                values,
                attn_mask=valid.unsqueeze(1),
                scale=self.scale,
            )
            return self._project(attn.transpose(1, 2)), shared_topk

        q_grouped = (
            query.view(batch, self.num_kv_heads, group, seq_len, self.head_dim)
            .transpose(2, 3)
            .reshape(batch, self.num_kv_heads, seq_len * group, self.head_dim)
        )
        mask_grouped = (
            valid.unsqueeze(1)
            .unsqueeze(3)
            .expand(batch, 1, seq_len, group, k_len)
            .reshape(batch, 1, seq_len * group, k_len)
        )
        attn_grouped = functional.scaled_dot_product_attention(
            q_grouped,
            keys,
            values,
            attn_mask=mask_grouped,
            scale=self.scale,
        )
        attn_flat = (
            attn_grouped.view(batch, self.num_kv_heads, seq_len, group, self.v_head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, seq_len, self.num_heads * self.v_head_dim)
        )
        return self.o_proj(attn_flat), shared_topk

    def _sparse_gathered_sdpa(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        top_indices: torch.Tensor,
        top_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Attend only `index_topk` gathered keys per query in bounded memory tiles."""
        batch, _, seq_len, _ = query.shape
        topk = top_indices.shape[-1]
        group = self.num_heads // self.num_kv_heads
        q_bt = query.transpose(1, 2).reshape(
            batch, seq_len, self.num_kv_heads, group, self.head_dim
        )
        keys_bt = keys.transpose(1, 2).contiguous()
        values_bt = values.transpose(1, 2).contiguous()
        row_idx = torch.arange(batch, device=query.device).view(batch, 1, 1)

        out_tiles: list[torch.Tensor] = []
        for start in range(0, seq_len, _SPARSE_ATTN_QUERY_TILE):
            end = min(seq_len, start + _SPARSE_ATTN_QUERY_TILE)
            span = end - start
            idx_tile = top_indices[:, start:end]
            val_tile = top_valid[:, start:end]
            k_sel = (
                keys_bt[row_idx, idx_tile]
                .permute(0, 1, 3, 2, 4)
                .reshape(batch * span, self.num_kv_heads, topk, self.head_dim)
            )
            v_sel = (
                values_bt[row_idx, idx_tile]
                .permute(0, 1, 3, 2, 4)
                .reshape(batch * span, self.num_kv_heads, topk, self.v_head_dim)
            )
            q_tile = q_bt[:, start:end].reshape(
                batch * span, self.num_kv_heads, group, self.head_dim
            )
            m_tile = val_tile.reshape(batch * span, 1, 1, topk)
            attn_tile = functional.scaled_dot_product_attention(
                q_tile,
                k_sel,
                v_sel,
                attn_mask=m_tile,
                scale=self.scale,
            )
            out_tiles.append(attn_tile.reshape(batch, span, self.num_heads * self.v_head_dim))
        out: torch.Tensor = self.o_proj(torch.cat(out_tiles, dim=1))
        return out

    def _decode_cached(
        self,
        hidden: torch.Tensor,
        query: torch.Tensor,
        layer_state: MistralSparseMqaLayerState,
        positions: torch.Tensor,
        shared_topk: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        kv_len: int | None,
        idx_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """One-token decode over `kv_len` active slots (or full static buffer when None)."""
        batch = query.shape[0]
        bound = layer_state.k.shape[1] if kv_len is None else kv_len
        group = self.num_heads // self.num_kv_heads
        needs_sparse = self.use_sparse and self.index_topk is not None and bound > self.index_topk

        if not needs_sparse and self.head_dim == self.v_head_dim:
            backend = contiguous_backend(layer_state.k)
            if backend == "flash_attn":
                attn = contiguous_attention(
                    query.transpose(1, 2),
                    layer_state.k,
                    layer_state.v,
                    positions[:, -1] + 1,
                    self.scale,
                )
                return self._project(attn), shared_topk
            if backend == "flashinfer":
                if layer_state.plan is None:
                    raise RuntimeError("plan the step first (plan_contiguous_step)")
                attn = layer_state.plan.run(query.transpose(1, 2), layer_state.k, layer_state.v)
                return self._project(attn), shared_topk

        slots = torch.arange(bound, device=query.device)
        valid = (slots.view(1, bound) <= positions.view(batch, 1)).view(batch, 1, bound)
        grouped_query = query.reshape(batch, self.num_kv_heads, group, self.head_dim)

        if needs_sparse:
            if self.indexer is not None:
                if layer_state.indexer_k is None:
                    raise RuntimeError("sparse attention layer with indexer lacks indexer_k buffer")
                idx_buf = (
                    layer_state.indexer_k if kv_len is None else layer_state.indexer_k[:, :bound]
                )
                shared_topk = self.indexer.select_indices(
                    hidden, idx_buf, valid, precomputed_weights=idx_weights
                )
            if shared_topk is None:
                raise RuntimeError("shared sparse attention layer received no topk selection")
            top_indices, top_valid = shared_topk
            idx_flat = top_indices[:, 0, :]
            row_idx = torch.arange(batch, device=query.device).unsqueeze(1)
            k_sel = layer_state.k[row_idx, idx_flat].transpose(1, 2).to(query.dtype)
            v_sel = layer_state.v[row_idx, idx_flat].transpose(1, 2).to(query.dtype)
            attn = functional.scaled_dot_product_attention(
                grouped_query,
                k_sel,
                v_sel,
                attn_mask=top_valid.unsqueeze(1),
                scale=self.scale,
            )
        else:
            k_buf = layer_state.k if kv_len is None else layer_state.k[:, :bound]
            v_buf = layer_state.v if kv_len is None else layer_state.v[:, :bound]
            keys = k_buf.transpose(1, 2).to(query.dtype)
            values = v_buf.transpose(1, 2).to(query.dtype)
            attn = functional.scaled_dot_product_attention(
                grouped_query,
                keys,
                values,
                attn_mask=valid.unsqueeze(1),
                scale=self.scale,
            )
        attn_out = attn.reshape(batch, self.num_heads, 1, self.v_head_dim).transpose(1, 2)
        return self._project(attn_out), shared_topk

    def _project(self, attn: torch.Tensor) -> torch.Tensor:
        batch, seq_len = attn.shape[:2]
        out: torch.Tensor = self.o_proj(attn.reshape(batch, seq_len, -1))
        return out


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared-ReLU activation."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        clamp_scale: float,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.w2(clamped_relu2(self.w1(hidden), self.clamp_scale))
        return out


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(self, cfg: MistralLarge5Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.clamp_scale = cfg.activation_tanh_clamp_scale
        self.shortcut_wide_residual = WideResidualReadout(cfg.num_residual_streams)
        self.shortcut_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, fused=True)

        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False)
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
            if cfg.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(cfg.hidden_size, cfg.moe_latent_size, bias=False)
        self.routed_expert_norm = RMSNorm(cfg.moe_latent_size, eps=cfg.rms_norm_eps, fused=True)
        self.routed_expert_up_proj = nn.Linear(cfg.moe_latent_size, cfg.hidden_size, bias=False)

        self.experts_w1 = nn.Parameter(
            torch.empty(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size)
        )
        self.experts_w2 = nn.Parameter(
            torch.empty(cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size)
        )
        if not self.experts_w1.is_meta:
            nn.init.normal_(self.experts_w1, std=0.02)
            nn.init.normal_(self.experts_w2, std=0.02)

        self.shared_experts = ClampedReLU2FeedForward(
            cfg.hidden_size,
            cfg.moe_intermediate_size * cfg.n_shared_experts,
            clamp_scale=cfg.activation_tanh_clamp_scale,
        )

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> MistralLatentMoE:
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]
        if self.router_biases is not None and self.router_biases.dtype != torch.float32:
            self.router_biases.data = self.router_biases.data.to(dtype=torch.float32)
        return self

    def _clamped_relu2(self, x: torch.Tensor) -> torch.Tensor:
        return clamped_relu2(x, self.clamp_scale)

    def route(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(topk_indices, topk_weights)` in fp32."""
        cfg = self.cfg
        logits = functional.linear(router_input.float(), self.gate.weight.float())
        if cfg.scoring_func == "sigmoid":
            scores = torch.sigmoid(logits)
        elif cfg.scoring_func == "softmax":
            scores = functional.softmax(logits, dim=-1)
        else:
            raise ValueError(f"unsupported scoring_func {cfg.scoring_func!r}")

        if self.router_biases is not None:
            bias = self.router_biases.float()
            if cfg.router_bias_space == "logit":
                keys = logits + bias
            elif cfg.router_bias_space == "score":
                keys = scores + bias
            else:
                raise ValueError(f"unsupported router_bias_space {cfg.router_bias_space!r}")
        else:
            keys = scores

        topk_ids = torch.topk(keys, k=cfg.num_experts_per_tok, dim=-1).indices
        topk_weights = scores.gather(-1, topk_ids)
        if cfg.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_weights = topk_weights * cfg.routed_scaling_factor
        return topk_ids, topk_weights

    def forward(self, ffn_input: torch.Tensor, shortcut_input: torch.Tensor) -> torch.Tensor:
        shape = ffn_input.shape
        flat_ffn = ffn_input.reshape(-1, shape[-1])
        flat_shortcut = shortcut_input.reshape(-1, shape[-1])

        topk_ids, topk_weights = self.route(flat_shortcut)
        routed_in = self.routed_expert_down_proj(flat_shortcut)

        if supports_grouped_experts(routed_in.device, routed_in.dtype):
            routed = grouped_expert_mlp(
                routed_in,
                topk_ids,
                topk_weights,
                self.experts_w1,
                self.experts_w2,
                self._clamped_relu2,
                num_experts=self.cfg.n_routed_experts,
                accumulate_dtype=torch.float32,
            )
        elif routed_in.shape[0] * self.cfg.num_experts_per_tok <= _GATHER_EXPERT_LIMIT:
            routed = self._gathered(routed_in, topk_ids, topk_weights)
        else:
            routed = self._looped(routed_in, topk_ids, topk_weights)

        routed = self.routed_expert_norm(routed)
        routed = self.routed_expert_up_proj(routed)
        shared = self.shared_experts(flat_ffn)
        out: torch.Tensor = (routed + shared).view(shape)
        return out

    def _gathered(
        self, flat: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Gather active expert weights with no host sync."""
        up = clamped_relu2(
            torch.einsum("td,tkid->tki", flat, self.experts_w1[indices]),
            self.clamp_scale,
        )
        down = torch.einsum("tki,tkdi->tkd", up, self.experts_w2[indices])
        return (down.float() * weights[..., None]).sum(dim=1).to(flat.dtype)

    def _looped(
        self, flat: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Run each hit expert once over its tokens (cheaper for long CPU prefills)."""
        out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        mask = functional.one_hot(indices, num_classes=self.cfg.n_routed_experts).permute(2, 1, 0)
        hit = torch.nonzero(mask.sum(dim=(1, 2)) > 0).squeeze(-1).tolist()
        for expert in hit:
            slot, token = torch.where(mask[expert])
            up = clamped_relu2(
                functional.linear(flat[token], self.experts_w1[expert]),
                self.clamp_scale,
            )
            down = functional.linear(up, self.experts_w2[expert])
            out.index_add_(0, token, (down.float() * weights[token, slot, None]))
        return out.to(flat.dtype)


class MistralLarge5DecoderLayer(nn.Module):
    """One Mistral Large 5 wide-residual block: mixer + optional FFN or shortcut MoE."""

    def __init__(self, cfg: MistralLarge5Config, spec: MistralLarge5LayerSpec) -> None:
        super().__init__()
        self.spec = spec
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, fused=True)
        self.attention_wide_residual = WideResidualConnection(
            cfg.num_residual_streams, cfg.wide_residual_max_forget
        )

        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(cfg)
        else:
            self.self_attn = MistralSparseMQAAttention(
                cfg,
                use_sparse=spec.use_sparse,
                has_indexer=spec.has_indexer,
            )

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps, fused=True
            )
            self.ffn_wide_residual = WideResidualConnection(
                cfg.num_residual_streams, cfg.wide_residual_max_forget
            )
            if spec.is_moe:
                self.mlp = MistralLatentMoE(cfg)
            else:
                self.mlp = ClampedReLU2FeedForward(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    clamp_scale=cfg.activation_tanh_clamp_scale,
                )

    def forward(
        self,
        streams: torch.Tensor,
        layer_state: MistralGdpLayerState | MistralSparseMqaLayerState | None,
        row_starts: torch.Tensor,
        kv_len: int | None,
        shared_topk: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        uniform_start: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        mixer_in = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        shortcut_in: torch.Tensor | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            # Shortcut MoE reads the wide residual streams BEFORE the mixer write.
            shortcut_in = self.mlp.shortcut_wide_residual.read_normed(
                streams, self.mlp.shortcut_norm
            )

        if isinstance(self.self_attn, MistralGDPAttention):
            if layer_state is not None and not isinstance(layer_state, MistralGdpLayerState):
                raise TypeError(f"expected MistralGdpLayerState, got {type(layer_state).__name__}")
            mixer_out = self.self_attn(mixer_in, layer_state)
        else:
            if layer_state is not None and not isinstance(layer_state, MistralSparseMqaLayerState):
                raise TypeError(
                    f"expected MistralSparseMqaLayerState, got {type(layer_state).__name__}"
                )
            mixer_out, shared_topk = self.self_attn(
                mixer_in,
                layer_state,
                row_starts,
                kv_len,
                shared_topk,
                uniform_start=uniform_start,
            )

        streams = self.attention_wide_residual.write(streams, mixer_out)

        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_in = self.ffn_wide_residual.read_normed(streams, self.post_attention_layernorm)
            if isinstance(self.mlp, MistralLatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams, shared_topk


class _MistralLarge5InnerModel(nn.Module):
    def __init__(self, cfg: MistralLarge5Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            MistralLarge5DecoderLayer(cfg, spec) for spec in cfg.layer_specs
        )
        self.wide_residual_readout = WideResidualReadout(cfg.num_residual_streams)
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, fused=True)


def map_mistral_large5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a native or adapted Mistral 5 checkpoint key to `MistralLarge5ForCausalLM`.

    Returns None for keys that this text-only port drops (vision encoder,
    multi-token prediction, fake quantizers, and BF16 companion `qscale_weight`
    tensors).
    """
    if name.startswith("language_model."):
        name = name.removeprefix("language_model.")
    if (
        name.startswith(_DROP_PREFIXES)
        or name == "image_tokens_fake_quantizer"
        or name.startswith("image_tokens_fake_quantizer.")
        or ".image_tokens_fake_quantizer" in name
    ):
        return None
    if name.endswith(".qscale_weight"):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT_RE.match(name)
    if match is None:
        return name
    sublayer_idx = int(match.group(1))
    if sublayer_idx >= len(sublayer_blocks):
        raise ValueError(
            f"sublayer index {sublayer_idx} in {name!r} exceeds pattern length "
            f"{len(sublayer_blocks)}"
        )
    block_idx = sublayer_blocks[sublayer_idx]
    mapped_rest = _map_layer_subname(match.group(2))
    return f"model.layers.{block_idx}.{mapped_rest}"


def _map_layer_subname(rest: str) -> str:
    conn = _CONNECTION_LOGIT_RE.match(rest)
    if conn is not None:
        branch, kind = conn.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")):
        return f"mlp.{rest}"
    return rest


@register_model
class MistralLarge5ForCausalLM(BaseCausalLM):
    """Mistral 5 (NemoChonk) hybrid text model."""

    HF_ARCHITECTURE: ClassVar[str] = "MistralLarge5ForCausalLM"
    Config: ClassVar[type] = MistralLarge5Config
    USES_STATE_CACHE: ClassVar[bool] = True
    SUPPORTS_DECODE_CUDA_GRAPH: ClassVar[bool] = True

    def __init__(self, cfg: MistralLarge5Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _MistralLarge5InnerModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def can_capture_decode(self, device: torch.device | str) -> bool:
        """Return True when every mixer and MoE block runs without host syncs on `device`."""
        if is_tpu_device(device):
            return True
        has_moe = any(spec.is_moe for spec in self.cfg.layer_specs)
        if not has_moe:
            return True
        model_dtype = self.model.embed_tokens.weight.dtype
        return supports_grouped_experts(device, model_dtype)

    def _run(
        self,
        input_ids: torch.Tensor,
        state_cache: MistralLarge5StateCache | None,
        row_starts: torch.Tensor,
        kv_len: int | None = None,
        *,
        last_token_only: bool = False,
        uniform_start: int | None = None,
    ) -> torch.Tensor:
        hidden = self.model.embed_tokens(input_ids)
        if self.cfg.residual_in_fp32:
            hidden = hidden.float()
        streams = hidden.repeat(1, 1, self.cfg.num_residual_streams)

        shared_topk: tuple[torch.Tensor, torch.Tensor] | None = None
        for layer_idx, block in enumerate(self.model.layers):
            layer_state = state_cache.layer(layer_idx) if state_cache is not None else None
            streams, shared_topk = block(
                streams,
                layer_state,
                row_starts,
                kv_len,
                shared_topk,
                uniform_start=uniform_start,
            )

        if last_token_only:
            streams = streams[:, -1:, :]
        out_hidden = self.model.wide_residual_readout.read_normed(streams, self.model.norm)
        logits: torch.Tensor = self.lm_head(out_hidden.to(self.lm_head.weight.dtype))
        if self.cfg.unemb_logits_in_fp32:
            logits = logits.float()
        if self.cfg.softmax_tanh_gating is not None:
            cap = self.cfg.softmax_tanh_gating
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        cu_seqlens_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stateless prefill: `(B, T)` -> `(B, T, vocab)` logits."""
        del past_key_values, cu_seqlens_q
        batch = input_ids.shape[0]
        if position_ids is None:
            row_starts = torch.zeros(batch, dtype=torch.long, device=input_ids.device)
        else:
            row_starts = position_ids.reshape(batch, -1)[:, 0].to(torch.long)
        return self._run(input_ids, None, row_starts)

    @property
    def kv_cache_dims(self) -> KVCacheDims:
        return KVCacheDims(
            num_layers=sum(1 for s in self.cfg.layer_specs if not s.is_linear_attention),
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
    ) -> MistralLarge5StateCache:
        return MistralLarge5StateCache(
            build_mistral_large5_state_cache_specs(self.cfg, max_seq_len=max_seq_len),
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    def forward_prefill_with_cache(
        self,
        input_ids: torch.Tensor,
        *,
        state_cache: MistralLarge5StateCache,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Cache-aware prefill of `(B, T)` continuing from `state_cache.start_pos`."""
        self._check_cache(state_cache)
        batch, seq_len = input_ids.shape
        start_pos = state_cache.start_pos
        end = start_pos + seq_len
        state_cache.check_capacity(end)
        state_cache.note_write(end)
        row_starts = torch.full((batch,), start_pos, dtype=torch.long, device=input_ids.device)
        if self._needs_flashinfer_plan(state_cache, end):
            self._plan_attention(state_cache, [end] * batch, seq_len)
        return self._run(
            input_ids,
            state_cache,
            row_starts,
            end,
            last_token_only=last_token_only,
            uniform_start=start_pos,
        )

    def forward_decode_with_cache(
        self,
        input_id: torch.Tensor,
        *,
        start_pos: int,
        state_cache: MistralLarge5StateCache,
    ) -> torch.Tensor:
        """One decode step at a uniform position: `(B, 1)` -> `(B, 1, vocab)`."""
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache expects shape (B, 1), got {tuple(input_id.shape)}"
            )
        self._check_cache(state_cache)
        end_pos = start_pos + 1
        state_cache.check_capacity(end_pos)
        state_cache.note_write(end_pos)
        batch = input_id.shape[0]
        positions = torch.full((batch,), start_pos, dtype=torch.long, device=input_id.device)
        if self._needs_flashinfer_plan(state_cache, end_pos):
            self._plan_attention(state_cache, [end_pos] * batch, 1)
        return self._run(input_id, state_cache, positions, end_pos)

    def forward_decode_with_cache_ragged(
        self,
        input_id: torch.Tensor,
        *,
        positions: torch.Tensor,
        state_cache: MistralLarge5StateCache,
    ) -> torch.Tensor:
        """One ragged decode step for B requests at individual `positions[b]`."""
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache_ragged expects (B, 1), got {tuple(input_id.shape)}"
            )
        self._check_cache(state_cache)
        batch = input_id.shape[0]
        if positions.shape != (batch,):
            raise ValueError(f"positions shape {tuple(positions.shape)} != (B={batch},)")
        host_positions = [int(p) for p in positions.tolist()]
        max_end = max(host_positions) + 1
        state_cache.check_capacity(max_end)
        state_cache.note_write(max_end)
        if self._needs_flashinfer_plan(state_cache, max_end):
            self._plan_attention(state_cache, [p + 1 for p in host_positions], 1)
        return self._run(input_id, state_cache, positions.to(torch.long), max_end)

    def decode_step_static(
        self,
        input_id: torch.Tensor,
        positions: torch.Tensor,
        state_cache: MistralLarge5StateCache,
    ) -> torch.Tensor:
        """Static-shape ragged decode step for `TpuCompiledStateDecode` and CUDA graphs."""
        state_cache.note_write(None)
        return self._run(input_id, state_cache, positions)

    def before_decode_step(
        self, positions: torch.Tensor, state_cache: MistralLarge5StateCache
    ) -> None:
        """Plan contiguous FlashInfer attention for CUDA graphs only when dense FlashInfer runs."""
        first_mqa = next(
            (
                state
                for state in (state_cache.layer(i) for i in range(state_cache.num_layers))
                if isinstance(state, MistralSparseMqaLayerState)
            ),
            None,
        )
        if first_mqa is None:
            return
        buffer_len = first_mqa.k.shape[1]
        if not self._needs_flashinfer_plan(state_cache, buffer_len):
            return
        lengths = [int(p) + 1 for p in positions.tolist()]
        self._plan_attention(state_cache, lengths, 1)

    def _needs_flashinfer_plan(self, state_cache: MistralLarge5StateCache, bound: int) -> bool:
        if self.cfg.head_dim != self.cfg.effective_v_head_dim:
            return False
        if not is_cuda_device(state_cache.device):
            return False
        dense_states = [
            state
            for spec, state in zip(
                self.cfg.layer_specs,
                (state_cache.layer(i) for i in range(state_cache.num_layers)),
                strict=True,
            )
            if isinstance(state, MistralSparseMqaLayerState)
            and not (
                spec.use_sparse and self.cfg.index_topk is not None and bound > self.cfg.index_topk
            )
        ]
        if not dense_states:
            return False
        return contiguous_backend(dense_states[0].k) == "flashinfer"

    def _plan_attention(
        self, state_cache: MistralLarge5StateCache, lengths: list[int], q_len: int
    ) -> None:
        states = [
            state
            for state in (state_cache.layer(i) for i in range(state_cache.num_layers))
            if isinstance(state, MistralSparseMqaLayerState)
        ]
        if not states:
            return
        plan_contiguous_step(
            states,
            lengths,
            q_len,
            num_q_heads=self.cfg.num_attention_heads,
            scale=self.cfg.head_dim**-0.5,
        )

    def _check_cache(self, state_cache: MistralLarge5StateCache) -> None:
        if state_cache.num_layers != self.cfg.num_hidden_layers:
            raise ValueError(
                f"state_cache has {state_cache.num_layers} layers, "
                f"model has {self.cfg.num_hidden_layers}"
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
    ) -> MistralLarge5ForCausalLM:
        """Build on `meta` without host FP32 initialization, then stream weights onto `device`."""
        from transformers import AutoConfig

        from mini_infer.models import _raw_config_namespace

        try:
            hf_config: Any = AutoConfig.from_pretrained(name_or_path)
        except (KeyError, ValueError, OSError):
            hf_config = _raw_config_namespace(name_or_path)
        cfg = MistralLarge5Config.from_hf(hf_config)
        with torch.device("meta"):
            model = cls(cfg)
        if next(model.buffers(), None) is not None:
            raise NotImplementedError(
                f"{cls.__name__} defines buffers that meta construction leaves uninitialized"
            )
        model = model.to(dtype=dtype).to_empty(device=device)
        if model.cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.eval()
        cls.load_weights_streaming(model, name_or_path)
        return model

    @staticmethod
    def load_weights(model: BaseCausalLM, hf_state_dict: dict[str, torch.Tensor]) -> None:
        if not isinstance(model, MistralLarge5ForCausalLM):
            raise TypeError(
                f"MistralLarge5ForCausalLM.load_weights expects a MistralLarge5ForCausalLM, "
                f"got {type(model).__name__}"
            )
        tracker = _MistralLarge5LoadTracker(model)
        tracker.load(hf_state_dict)
        tracker.finish()

    @staticmethod
    def load_weights_streaming(model: BaseCausalLM, name_or_path: str) -> None:
        """Stream a consolidated safetensors checkpoint in ~1 GiB batches into `model`."""
        if not isinstance(model, MistralLarge5ForCausalLM):
            raise TypeError(
                f"MistralLarge5ForCausalLM.load_weights_streaming expects a "
                f"MistralLarge5ForCausalLM, got {type(model).__name__}"
            )
        from mini_infer.models.loader import iter_safetensors_shards

        tracker = _MistralLarge5LoadTracker(model)
        dtype = model.model.embed_tokens.weight.dtype
        for shard in iter_safetensors_shards(
            name_or_path,
            device="cpu",
            dtype=dtype,
            max_bytes=_STREAM_BATCH_BYTES,
        ):
            tracker.load(shard)
            del shard
        tracker.finish()


@register_model
class MistralLarge5ForConditionalGeneration(MistralLarge5ForCausalLM):
    """Text-only wrapper for multimodal Mistral 5 (NemoChonk) checkpoints."""

    HF_ARCHITECTURE: ClassVar[str] = "MistralLarge5ForConditionalGeneration"
    Config: ClassVar[type] = MistralLarge5Config


class _MistralLarge5LoadTracker:
    """Remaps Mistral 5 weights, packs fused projections/convs, and dequantizes MXFP4."""

    def __init__(self, model: MistralLarge5ForCausalLM) -> None:
        self.model = model
        self.cfg = model.cfg
        self.sublayer_blocks = self.cfg.sublayer_blocks
        self.model_keys = set(model.state_dict().keys())
        self.named_params = dict(model.named_parameters())
        self.expert_params = {
            name: param for name, param in self.named_params.items() if ".experts_w" in name
        }
        self.conv_params = {
            name: param
            for name, param in self.named_params.items()
            if name.endswith(".conv1d.weight")
        }
        self.fused_proj_expected: dict[str, set[str]] = {}
        for name in self.named_params:
            if name.endswith(".wqkv_gate.weight"):
                self.fused_proj_expected[name] = {"wq", "wk", "wv", "wo_gate"}
            elif name.endswith(".w_decay_beta.weight"):
                self.fused_proj_expected[name] = {"w_decay", "w_beta"}
            elif name.endswith(".qkv_proj.weight"):
                self.fused_proj_expected[name] = {"wq", "wk", "wv"}
            elif name.endswith(".wk_weights_proj.weight"):
                self.fused_proj_expected[name] = {"wk", "weights_proj"}

        self.consumed: set[str] = set()
        self.experts_loaded: dict[str, set[int]] = {name: set() for name in self.expert_params}
        self.conv_parts_loaded: dict[str, set[str]] = {name: set() for name in self.conv_params}
        self.fused_parts_loaded: dict[str, set[str]] = {
            name: set() for name in self.fused_proj_expected
        }
        self.pending_mxfp4: dict[tuple[str, int], dict[str, torch.Tensor]] = {}

    def _conv_slice(self, part: str) -> slice:
        q_dim, k_dim, v_dim = self.cfg.gdp_q_dim, self.cfg.gdp_k_dim, self.cfg.gdp_v_dim
        if part == "q":
            return slice(0, q_dim)
        if part == "k":
            return slice(q_dim, q_dim + k_dim)
        return slice(q_dim + k_dim, q_dim + k_dim + v_dim)

    def _gdp_proj_target(self, prefix: str, part: str) -> tuple[str, slice]:
        q_dim = self.cfg.gdp_q_dim
        k_dim = self.cfg.gdp_k_dim
        v_dim = self.cfg.gdp_v_dim
        out_dim = self.cfg.gdp_output_dim
        v_heads = self.cfg.linear_num_value_heads
        beta_dim = v_heads * self.cfg.linear_num_householder
        if part == "wq":
            return f"{prefix}.wqkv_gate.weight", slice(0, q_dim)
        if part == "wk":
            return f"{prefix}.wqkv_gate.weight", slice(q_dim, q_dim + k_dim)
        if part == "wv":
            return f"{prefix}.wqkv_gate.weight", slice(q_dim + k_dim, q_dim + k_dim + v_dim)
        if part == "wo_gate":
            conv_ch = q_dim + k_dim + v_dim
            return f"{prefix}.wqkv_gate.weight", slice(conv_ch, conv_ch + out_dim)
        if part == "w_decay":
            return f"{prefix}.w_decay_beta.weight", slice(0, v_heads)
        return f"{prefix}.w_decay_beta.weight", slice(v_heads, v_heads + beta_dim)

    def _mqa_proj_target(self, prefix: str, part: str) -> tuple[str, slice]:
        q_dim = self.cfg.num_attention_heads * self.cfg.head_dim
        k_dim = self.cfg.num_key_value_heads * self.cfg.head_dim
        v_dim = self.cfg.num_key_value_heads * self.cfg.effective_v_head_dim
        if part == "wq":
            return f"{prefix}.qkv_proj.weight", slice(0, q_dim)
        if part == "wk":
            return f"{prefix}.qkv_proj.weight", slice(q_dim, q_dim + k_dim)
        return f"{prefix}.qkv_proj.weight", slice(q_dim + k_dim, q_dim + k_dim + v_dim)

    def _indexer_proj_target(self, prefix: str, part: str) -> tuple[str, slice]:
        h_dim = self.cfg.index_head_dim
        n_heads = self.cfg.index_n_heads
        if part == "wk":
            return f"{prefix}.wk_weights_proj.weight", slice(0, h_dim)
        return f"{prefix}.wk_weights_proj.weight", slice(h_dim, h_dim + n_heads)

    def _store_fused_slice(
        self, fused_name: str, part: str, slc: slice, tensor: torch.Tensor, raw_key: str
    ) -> None:
        param = self.named_params.get(fused_name)
        if param is None:
            raise ValueError(f"weight load mismatch: unexpected projection tensor {raw_key!r}")
        with torch.no_grad():
            param[slc].copy_(tensor.to(device=param.device, dtype=param.dtype))
        self.fused_parts_loaded[fused_name].add(part)

    def _store_expert(self, param_name: str, expert_idx: int, tensor: torch.Tensor) -> None:
        param = self.expert_params.get(param_name)
        if param is None:
            raise ValueError(f"weight load mismatch: unexpected expert param {param_name!r}")
        with torch.no_grad():
            param[expert_idx].copy_(tensor.to(device=param.device, dtype=param.dtype))
        self.experts_loaded[param_name].add(expert_idx)

    def load(self, state_dict: dict[str, torch.Tensor]) -> None:
        plain: dict[str, torch.Tensor] = {}
        for raw_key, tensor in state_dict.items():
            key = map_mistral_large5_weight_name(raw_key, self.sublayer_blocks)
            if key is None:
                continue

            conv_match = _CONV_WEIGHT_RE.match(key)
            if conv_match is not None:
                prefix, part = conv_match.groups()
                conv_name = f"{prefix}.conv1d.weight"
                param = self.conv_params.get(conv_name)
                if param is None:
                    raise ValueError(f"weight load mismatch: unexpected conv tensor {raw_key!r}")
                taps = tensor.squeeze(1) if tensor.dim() == 3 else tensor
                with torch.no_grad():
                    param[self._conv_slice(part)].copy_(
                        taps.to(device=param.device, dtype=param.dtype)
                    )
                self.conv_parts_loaded[conv_name].add(part)
                continue

            idx_proj_match = _INDEXER_PROJ_RE.match(key)
            if idx_proj_match is not None:
                prefix, part = idx_proj_match.groups()
                fused_name, slc = self._indexer_proj_target(prefix, part)
                self._store_fused_slice(fused_name, part, slc, tensor, raw_key)
                continue

            gdp_proj_match = _GDP_PROJ_RE.match(key)
            if gdp_proj_match is not None:
                prefix, part = gdp_proj_match.groups()
                if f"{prefix}.wqkv_gate.weight" in self.named_params:
                    fused_name, slc = self._gdp_proj_target(prefix, part)
                    self._store_fused_slice(fused_name, part, slc, tensor, raw_key)
                    continue

            mqa_proj_match = _MQA_PROJ_RE.match(key)
            if mqa_proj_match is not None:
                prefix, part = mqa_proj_match.groups()
                if f"{prefix}.qkv_proj.weight" in self.named_params:
                    fused_name, slc = self._mqa_proj_target(prefix, part)
                    self._store_fused_slice(fused_name, part, slc, tensor, raw_key)
                    continue

            expert_match = _EXPERT_WEIGHT_RE.match(key)
            if expert_match is not None:
                mlp_prefix, expert_str, proj, leaf = expert_match.groups()
                param_name = f"{mlp_prefix}.experts_{proj}"
                expert_idx = int(expert_str)
                norm_leaf = "weight" if leaf == "weight_packed" else leaf
                if norm_leaf == "weight" and tensor.is_floating_point():
                    self._store_expert(param_name, expert_idx, tensor)
                    continue
                pair_key = (param_name, expert_idx)
                entry = self.pending_mxfp4.setdefault(pair_key, {})
                entry[norm_leaf] = tensor
                if "weight" in entry and "weight_scale" in entry:
                    target_param = self.expert_params.get(param_name)
                    if target_param is None:
                        raise ValueError(
                            f"weight load mismatch: unexpected expert param {param_name!r}"
                        )
                    scale_fp32 = mx_scale_to_fp32(entry["weight_scale"])
                    target_dev = target_param.device
                    if target_dev.type == "meta":
                        deq = dequantize_nvfp4_to_bf16(entry["weight"], scale_fp32)
                    else:
                        packed_dev = entry["weight"].to(device=target_dev)
                        deq = dequantize_nvfp4_to_bf16(packed_dev, scale_fp32.to(device=target_dev))
                    self._store_expert(param_name, expert_idx, deq)
                    del self.pending_mxfp4[pair_key]
                continue

            if key in self.conv_params and tensor.dim() == 3:
                tensor = tensor.squeeze(1)
            plain[key] = tensor

        if not plain:
            return
        missing, unexpected = self.model.load_state_dict(plain, strict=False)
        if unexpected:
            raise ValueError(f"weight load mismatch: unexpected={sorted(unexpected)[:8]}")
        loaded_keys = self.model_keys - set(missing)
        self.consumed |= loaded_keys
        for conv_name in loaded_keys & set(self.conv_params):
            self.conv_parts_loaded[conv_name] = {"q", "k", "v"}
        for exp_name in loaded_keys & set(self.expert_params):
            self.experts_loaded[exp_name] = set(range(self.expert_params[exp_name].shape[0]))
        for fused_name in loaded_keys & set(self.fused_proj_expected):
            self.fused_parts_loaded[fused_name] = set(self.fused_proj_expected[fused_name])

    def finish(self) -> None:
        if self.pending_mxfp4:
            sample = sorted(self.pending_mxfp4)[:4]
            raise ValueError(f"unpaired MXFP4 expert weights or scales: {sample}")
        leftover = (
            self.model_keys
            - self.consumed
            - set(self.expert_params)
            - set(self.conv_params)
            - set(self.fused_proj_expected)
            - self.model.expected_missing_state_keys()
        )
        incomplete_experts = [
            name
            for name, param in self.expert_params.items()
            if len(self.experts_loaded[name]) != param.shape[0]
        ]
        incomplete_convs = [
            name for name, parts in self.conv_parts_loaded.items() if parts != {"q", "k", "v"}
        ]
        incomplete_projs = [
            name
            for name, expected in self.fused_proj_expected.items()
            if self.fused_parts_loaded[name] != expected
        ]
        if leftover or incomplete_experts or incomplete_convs or incomplete_projs:
            raise ValueError(
                f"weight load mismatch for MistralLarge5ForCausalLM: "
                f"missing={sorted(leftover)[:8]}, "
                f"incomplete_experts={incomplete_experts[:4]}, "
                f"incomplete_convs={incomplete_convs[:4]}, "
                f"incomplete_projs={incomplete_projs[:4]}"
            )


__all__ = [
    "ClampedReLU2FeedForward",
    "MistralGDPAttention",
    "MistralLarge5Config",
    "MistralLarge5DecoderLayer",
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5Indexer",
    "MistralLarge5LayerSpec",
    "MistralLatentMoE",
    "MistralSparseMQAAttention",
    "WideResidualConnection",
    "WideResidualReadout",
    "blocks_of_sublayers",
    "build_mistral_large5_state_cache_specs",
    "clamped_relu2",
    "map_mistral_large5_weight_name",
    "parse_hybrid_layer_pattern",
]
