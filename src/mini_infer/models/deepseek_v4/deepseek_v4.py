"""DeepSeek-V4 family: hybrid CSA / HCA attention backbone.

Targets `DeepseekV4ForCausalLM` (paper `huggingface.co/deepseek-ai/
DeepSeek-V4-Pro` once weights are public). The portfolio-relevant piece
is the attention itself (V4 paper §2.3) — `HCAAttention`, `CSAAttention`,
`LightningIndexer`, `TokenLevelCompressor`, `AttentionSink`,
`GroupedOutputProjection`, all bit-parity validated against the upstream
inference reference.

Architectural status vs V4-published:

  - **Hyper-Connections** (V4 paper §2.5): supported. Toggle via
    `cfg.use_hyper_connections=True` + `cfg.hc_mult > 0`. When enabled,
    every decoder layer mediates residuals via Sinkhorn-mixed multi-
    residuals (`HyperConnections`), and an `HCHeadReduction` collapses
    the `hc_mult` copies before the LM head. Default off → vanilla
    pre-norm residuals.
  - **MoE FFN with hash routing** (V4 paper §2.2): supported. Toggle
    via `cfg.use_moe_ffn=True`. The first `cfg.num_hash_routed_layers`
    layers use per-token-id hash routing; the rest use score-topk.
    Default off → SwiGLU FFN.
  - **YaRN long-context scaling** (V4 paper §3.1): supported. Toggle
    via `cfg.yarn_original_seq_len > 0`. Default off → vanilla RoPE.
  - **No on-disk KV** (V4 paper §3.6.2): orthogonal storage layer; not
    in scope for this implementation.

Layer dispatch — per-layer attention type via `compress_ratios`:

  - `compression_ratio == 0` -> pure SWA (sliding window only, no
    compressor or indexer). V4-Pro/Flash use this for the first 2 layers.
  - `compression_ratio == 4` -> CSA (Lightning Indexer + top-k).
  - any other ratio -> HCA (heavy compression, no indexer).

Cache state lives in a per-request `StateCache` (NOT `PagedKVCache`):
SWA circular buffer + per-layer compressed history + compressor in-flight
accumulator. Helper `build_state_cache_layer_specs` translates a config
into the per-layer specs `StateCache.__init__` expects.

`load_weights` walks the HF safetensors state_dict, dequantises the FP8
(e4m3fn) weights to BF16, and (when `cfg.expert_dtype == "fp4"`) keeps the
packed-NVFP4 routed experts resident on `FP4Expert` buffers rather than
dequantising them (the 4x blow-up that overflows 2x B200 HBM). It applies
the same MoE expert renames as V2/V3 (`gate_proj/up_proj/down_proj` ->
`w1/w2/w3`), then dispatches through `load_state_dict_with_tp` so each
column / row / vocab-parallel layer slices its rank's share. The full
V4-Flash storage format is supported end-to-end on the loader path;
per-call FP4 dequant is correct-first, and a Triton-fused FP4 GEMM is the
optimization follow-up.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
from torch import nn

from mini_infer.cache.state_cache import IndexerStateSpec, StateCache, StateLayerSpec
from mini_infer.distributed.embedding import VocabParallelEmbedding
from mini_infer.distributed.linear import ColumnParallelLinear
from mini_infer.distributed.loader import load_state_dict_with_tp
from mini_infer.models import register_model
from mini_infer.models.base import BaseCausalLM, KVCacheDims
from mini_infer.models.blocks.rmsnorm import RMSNorm
from mini_infer.models.blocks.rope import RotaryEmbedding
from mini_infer.models.deepseek_v4.act_quant import ScaleFormat, SimulatedActQuant
from mini_infer.models.deepseek_v4.csa import CSAAttention
from mini_infer.models.deepseek_v4.decoder_layer import DeepseekV4DecoderLayer
from mini_infer.models.deepseek_v4.hash_routed_moe_ffn import HashRoutedMoEFFN
from mini_infer.models.deepseek_v4.hca import HCAAttention
from mini_infer.models.deepseek_v4.hyper_connections import HCHeadReduction
from mini_infer.models.deepseek_v4.swa import SWAAttention

# HF V4 -> mini-infer renames. Same MoE expert structure as V2/V3 (the
# block geometry didn't change across generations), with the additional
# shared-expert collapse: V4 ships `n_shared_experts=1` and we collapse
# `n_shared_experts` sub-blocks into one wider MLP — the rename rules
# below cover the single-shared-expert case.
_V4_RENAME_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\.mlp\.experts\.(\d+)\.gate_proj\.weight$"), r".mlp.experts.\1.w1.weight"),
    (re.compile(r"\.mlp\.experts\.(\d+)\.down_proj\.weight$"), r".mlp.experts.\1.w2.weight"),
    (re.compile(r"\.mlp\.experts\.(\d+)\.up_proj\.weight$"), r".mlp.experts.\1.w3.weight"),
    (re.compile(r"\.mlp\.shared_experts\.gate_proj\.weight$"), r".mlp.shared_experts.w1.weight"),
    (re.compile(r"\.mlp\.shared_experts\.down_proj\.weight$"), r".mlp.shared_experts.w2.weight"),
    (re.compile(r"\.mlp\.shared_experts\.up_proj\.weight$"), r".mlp.shared_experts.w3.weight"),
]

# Real V4-Flash safetensors use the reference (`deepseek_v4_reference/`)
# *compact* naming convention rather than HF-style `model.layers.X.self_attn.…`.
# The rules below remap those names into mini-infer's module hierarchy.
# Applied in order; the order is critical for non-overlapping matches:
#   - per-norm renames go BEFORE the generic `attn.` -> `self_attn.` rule so
#     `attn_norm` isn't accidentally caught by it.
#   - field renames inside the attention block (wq_a -> q_a_proj.weight, ...)
#     run after `attn. -> self_attn.` so they match the post-rename names.
#   - `layers.` -> `model.layers.` runs last on the layer-body keys so the
#     earlier patterns can anchor on `layers.\d+.` cleanly.
_V4_FLASH_RENAME_RULES: list[tuple[re.Pattern[str], str]] = [
    # Layer-local norms.
    (re.compile(r"^(layers\.\d+)\.attn_norm\.weight$"), r"\1.input_layernorm.weight"),
    (re.compile(r"^(layers\.\d+)\.ffn_norm\.weight$"), r"\1.post_attention_layernorm.weight"),
    # Hyper-Connections per-layer params: `hc_attn_base` -> `hc_attn.base`, etc.
    (re.compile(r"^(layers\.\d+)\.hc_attn_(base|fn|scale)$"), r"\1.hc_attn.\2"),
    (re.compile(r"^(layers\.\d+)\.hc_ffn_(base|fn|scale)$"), r"\1.hc_ffn.\2"),
    # Attention prefix: `layers.X.attn.…` -> `layers.X.self_attn.…`.
    (re.compile(r"^(layers\.\d+)\.attn\."), r"\1.self_attn."),
    # FFN prefix: `layers.X.ffn.…` -> `layers.X.mlp.…`.
    (re.compile(r"^(layers\.\d+)\.ffn\."), r"\1.mlp."),
    # Attention sink: `self_attn.attn_sink` -> `self_attn.sink.sink_logits`.
    (re.compile(r"\.self_attn\.attn_sink$"), r".self_attn.sink.sink_logits"),
    # Q low-rank + norm renames.
    (re.compile(r"\.self_attn\.wq_a\.(weight|scale)$"), r".self_attn.q_a_proj.\1"),
    (re.compile(r"\.self_attn\.wq_b\.(weight|scale)$"), r".self_attn.q_b_proj.\1"),
    (re.compile(r"\.self_attn\.q_norm\.weight$"), r".self_attn.q_a_layernorm.weight"),
    # SWA K/V projection.
    (re.compile(r"\.self_attn\.wkv\.(weight|scale)$"), r".self_attn.swa_kv_proj.\1"),
    # Grouped output. `wo_a` is stored as a single Parameter (not nn.Linear)
    # on our side — the `.weight` suffix is dropped.
    (re.compile(r"\.self_attn\.wo_a\.weight$"), r".self_attn.grouped_output.wo_a"),
    (re.compile(r"\.self_attn\.wo_a\.scale$"), r".self_attn.grouped_output.wo_a.scale"),
    (re.compile(r"\.self_attn\.wo_b\.(weight|scale)$"), r".self_attn.grouped_output.wo_b.\1"),
    # Compressor (HCA + CSA): wkv -> kv_proj, wgate -> weight_proj, ape -> position_bias.
    (re.compile(r"\.compressor\.wkv\.(weight|scale)$"), r".compressor.kv_proj.\1"),
    (re.compile(r"\.compressor\.wgate\.(weight|scale)$"), r".compressor.weight_proj.\1"),
    (re.compile(r"\.compressor\.ape$"), r".compressor.position_bias"),
    # Lightning Indexer.
    (re.compile(r"\.indexer\.ws_proj\.(weight|scale)$"), r".indexer.weights_proj.\1"),
    # Final: `layers.X.…` -> `model.layers.X.…` (after all per-layer rules).
    (re.compile(r"^layers\."), r"model.layers."),
    # Top-level renames.
    (re.compile(r"^embed\."), r"model.embed_tokens."),
    (re.compile(r"^norm\.weight$"), r"model.norm.weight"),
    (re.compile(r"^head\."), r"lm_head."),
    (re.compile(r"^hc_head_(base|fn|scale)$"), r"hc_head_reduction.\1"),
]


def _is_v4_flash_native_naming(state_dict_keys: list[str]) -> bool:
    """Heuristic: does the checkpoint use V4-reference compact names?

    V4-Flash ships keys like `embed.weight`, `layers.0.attn.wq_a.weight`,
    `head.weight`. HF transformers ports of V2/V3-style models use the
    longer `model.embed_tokens.weight`, `model.layers.0.self_attn.q_proj`,
    `lm_head.weight`. We test the most distinctive prefix.
    """
    return any(k.startswith("layers.") and ".attn." in k for k in state_dict_keys[:200])


_EXPERT_KEY_RE = re.compile(r"(\.mlp\.experts\.)(\d+)(\.)")


def _remap_expert_indices_to_local_rank(
    state_dict: dict[str, torch.Tensor], *, num_routed_experts: int
) -> dict[str, torch.Tensor]:
    """Filter expert weights to this rank's slice and remap to local indices.

    V4-Flash's safetensors store all `num_routed_experts` experts at their
    GLOBAL indices (`experts.0`..`experts.255` for V4-Flash). mini-infer's
    `HashRoutedMoEFFN` materialises only `num_routed_experts // world_size`
    experts per rank at LOCAL indices `experts.0`..`experts.127`. Rank `r`
    owns global indices `[r * per_rank, (r+1) * per_rank)`; we drop
    out-of-range keys and rewrite in-range ones to `experts.{local_idx}`.

    Non-expert keys pass through unchanged.
    """
    from mini_infer.distributed.group import get_rank, get_world_size

    world_size = get_world_size()
    if world_size <= 1 or num_routed_experts <= 0:
        return state_dict
    if num_routed_experts % world_size != 0:
        raise ValueError(
            f"num_routed_experts={num_routed_experts} must be divisible by "
            f"world_size={world_size} for expert-parallel sharding"
        )
    per_rank = num_routed_experts // world_size
    rank = get_rank()
    local_start = rank * per_rank
    local_end = local_start + per_rank

    out: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        match = _EXPERT_KEY_RE.search(name)
        if match is None:
            out[name] = tensor
            continue
        global_idx = int(match.group(2))
        if not (local_start <= global_idx < local_end):
            # Not this rank's expert; drop silently.
            continue
        local_idx = global_idx - local_start
        new_name = name[: match.start(2)] + str(local_idx) + name[match.end(2) :]
        out[new_name] = tensor
    return out


# Routed-expert weight/scale keys (post-rename canonical form) -> FP4Expert
# buffer names. Matches `.mlp.experts.{j}.w{1,2,3}.{weight,scale}` only;
# `.mlp.shared_experts.` is excluded (shared experts stay BF16 nn.Linear).
_FP4_EXPERT_BUFFER_RE = re.compile(r"(\.mlp\.experts\.\d+\.)(w[123])\.(weight|scale)$")


def _rename_fp4_expert_buffers(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map routed-expert `w{n}.weight` / `w{n}.scale` onto FP4Expert buffers.

    `FP4Expert` stores each weight as two buffers, `w{n}_packed` (packed
    int8) and `w{n}_scale` (per-block scale), rather than an `nn.Linear`
    `w{n}.weight` Parameter. Rewrite the loaded keys to match so the packed
    weight and its scale land on the right buffers:

        ...mlp.experts.{j}.w{n}.weight -> ...mlp.experts.{j}.w{n}_packed
        ...mlp.experts.{j}.w{n}.scale  -> ...mlp.experts.{j}.w{n}_scale

    Non-matching keys (shared experts, attention, gate, norms) pass through.
    """

    def _replace(match: re.Match[str]) -> str:
        suffix = "_packed" if match.group(3) == "weight" else "_scale"
        return match.group(1) + match.group(2) + suffix

    return {
        _FP4_EXPERT_BUFFER_RE.sub(_replace, name): tensor for name, tensor in state_dict.items()
    }


def _apply_v4_flash_renames(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rewrite V4-Flash native keys into mini-infer's naming.

    Walks `_V4_FLASH_RENAME_RULES` in order, applying the first matching
    pattern per key. Drops `mtp.*` entries (multi-token-prediction head;
    not implemented in mini-infer).
    """
    renamed: dict[str, torch.Tensor] = {}
    for hf_name, tensor in state_dict.items():
        if hf_name.startswith("mtp."):
            # Drop MTP head weights — mini-infer's V4 doesn't model the
            # next-token-prediction head, and these would otherwise show
            # up as a flood of "unexpected" keys.
            continue
        new_name = hf_name
        for pattern, replacement in _V4_FLASH_RENAME_RULES:
            if pattern.search(new_name):
                new_name = pattern.sub(replacement, new_name)
        renamed[new_name] = tensor
    return renamed


if TYPE_CHECKING:
    from mini_infer.cache.paged_kv_cache import PagedKVCache


# V4-Flash's `config.json` names its MoE gate scoring function
# `"sqrtsoftplus"`; mini-infer's `HashRoutedGate` uses the equivalent
# `"softplus_sqrt"` (sqrt(softplus(x)), the V4 paper's formula). Map at
# config-parse time so neither side has to know about the other's spelling.
_SCORE_FUNC_NAME_MAP: dict[str, str] = {
    "sqrtsoftplus": "softplus_sqrt",
    "softplus_sqrt": "softplus_sqrt",
    "softmax": "softmax",
    "sigmoid": "sigmoid",
}


def _map_score_func(hf_value: str) -> str:
    """Translate an HF `scoring_func` string into our `moe_score_func`.

    Falls back to the raw value if we don't have a mapping — that way an
    HF-side rename surfaces as a downstream `ScoreFunction` validation
    error with the actual offending name, rather than a silent default."""
    return _SCORE_FUNC_NAME_MAP.get(hf_value, hf_value)


# Substrings that mark an NVFP4 / packed-FP4 expert format inside an HF
# `quantization_config`. The published configs phrase this several ways
# ("NVFP4", "float4_e2m1fn_x2", ...), so we scan rather than match an exact
# schema. Detection is best-effort: the real V4-Flash `config.json` is
# confirmed by the 2x B200 smoke; local FP4 tests set `expert_dtype`
# explicitly and do not depend on this path.
_FP4_CONFIG_MARKERS = ("nvfp4", "fp4", "e2m1", "float4")


def _detect_expert_dtype(cfg_dict: dict[str, Any], explicit: Any) -> str:
    """Resolve the routed-expert storage format from an HF config.

    Precedence: an explicit top-level `expert_dtype` wins; otherwise we
    look for an FP4 marker anywhere in `quantization_config`'s string
    values. Defaults to "bf16" so non-quantized checkpoints are unaffected.
    """
    if isinstance(explicit, str) and explicit:
        return explicit.lower()

    def _has_fp4_marker(value: Any) -> bool:
        if isinstance(value, str):
            lowered = value.lower()
            return any(marker in lowered for marker in _FP4_CONFIG_MARKERS)
        if isinstance(value, dict):
            return any(_has_fp4_marker(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(_has_fp4_marker(item) for item in value)
        return False

    quant_config = cfg_dict.get("quantization_config")
    if isinstance(quant_config, dict) and _has_fp4_marker(quant_config):
        return "fp4"
    return "bf16"


@dataclass
class DeepseekV4Config:
    """Owned mini-infer config for DeepSeek-V4-style hybrid attention.

    Field naming follows mini-infer (HF-aligned where possible) rather than
    the paper's `ModelArgs` shorthand. Field-by-field correspondence:

        vocab_size            <- HF vocab_size
        hidden_size           <- HF hidden_size  (paper: dim)
        intermediate_size     <- HF intermediate_size (used by SwiGLU)
        num_hidden_layers     <- HF num_hidden_layers (paper: n_layers)
        num_attention_heads   <- HF num_attention_heads (paper: n_heads)
        q_lora_rank           <- HF q_lora_rank
        kv_head_dim           <- HF kv_head_dim or head_dim
        rope_head_dim         <- HF rope_head_dim
        o_num_groups          <- HF o_num_groups (paper: o_groups)
        o_lora_rank           <- HF o_lora_rank
        window_size           <- HF window_size
        compress_ratios       <- HF compress_ratios (per-layer tuple)
        index_num_heads       <- HF index_num_heads (paper: index_n_heads)
        index_head_dim        <- HF index_head_dim
        index_top_k           <- HF index_top_k (paper: index_topk)
        rms_norm_eps          <- HF rms_norm_eps  (paper: norm_eps)
        rope_theta            <- HF rope_theta
        compress_rope_theta   <- HF compress_rope_theta (None: same as rope_theta)
        tie_word_embeddings   <- HF tie_word_embeddings (default False)
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    q_lora_rank: int
    kv_head_dim: int
    rope_head_dim: int
    o_num_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    index_num_heads: int
    index_head_dim: int
    index_top_k: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    # YaRN long-context RoPE (V4 paper §3.1). Disabled (no-op) when
    # `yarn_original_seq_len == 0`. The reference's `ModelArgs` carries
    # these as `original_seq_len`, `rope_factor`, `beta_fast`, `beta_slow`;
    # we expose mini-infer-style names that the `RotaryEmbedding` block
    # already accepts. Defaults map to "no YaRN".
    yarn_original_seq_len: int = 0
    yarn_scaling_factor: float = 1.0
    yarn_beta_fast: int = 32
    yarn_beta_slow: int = 1
    # RoPE base of the compressed (CSA / HCA) layers. As in the reference's
    # `Attention.__init__`, compressed layers rotate with
    # `compress_rope_theta` plus the YaRN settings above, while pure
    # sliding-window layers rotate with `rope_theta` and no YaRN. None uses
    # `rope_theta` (V4-Flash ships 160000 here and 10000 as `rope_theta`).
    compress_rope_theta: float | None = None
    # MoE FFN (V4 paper §2.2). Defaults to "off" (every layer uses SwiGLU)
    # for backward compatibility — existing tests built before MoE landed
    # leave `use_moe_ffn=False`. When enabled, every decoder layer uses
    # `HashRoutedMoEFFN`; the routing mode is per-layer:
    #   - `layer_idx < num_hash_routed_layers`: hash routing (per-token-id
    #     lookup table). The first few layers route deterministically by
    #     token id — the V4 paper's design choice for hash routing as an
    #     "early identification" pass.
    #   - else: score-topk routing.
    use_moe_ffn: bool = False
    moe_intermediate_size: int = 0
    num_routed_experts: int = 0
    num_activated_experts: int = 0
    num_hash_routed_layers: int = 0
    moe_score_func: str = "softmax"
    moe_route_scale: float = 1.0
    n_shared_experts: int = 0
    # Storage format of the ROUTED experts. "bf16" (default) materialises
    # them as full-width BF16 `MixtralExpert` weights; "fp4" keeps them
    # NVFP4-resident as `FP4Expert` buffers (packed int8 + per-block scale)
    # and dequantizes per call. V4-Flash needs "fp4": dequantizing its
    # routed-expert params to BF16 is a 4x blow-up that overflows 2x B200
    # HBM (see scripts/deepseek_v4/profile_v4_dequant.py). Shared experts are
    # unaffected (they ship FP8 and dequantize to BF16 regardless).
    expert_dtype: str = "bf16"
    # HF / reference `swiglu_limit`: every expert (routed and shared) clamps
    # its gate projection to `<= limit` and its up projection to
    # `[-limit, limit]` before the SiLU. 0 disables the clamp. Released V4
    # configs set 10.
    moe_swiglu_limit: float = 0.0
    # W4A8 for the FP4 routed experts on the grouped path (ADR-043): quantize
    # each projection's input to e4m3 with one power-of-two scale per 32
    # columns, so `tl.dot_scaled` takes the packed weights without a software
    # decode. None (default): on where the tensor cores run it natively
    # (sm100) and every expert scale is a power of two, else bf16 inputs.
    # True forces it (and needs `expert_dtype="fp4"` and power-of-two scales).
    # False keeps bf16 inputs.
    fp4_fp8_activations: bool | None = None
    # One Triton kernel per RMS norm on CUDA (ADR-045): every `RMSNorm` and
    # the per-head q-norm of the attention. Its sum runs in another order than
    # PyTorch's, so a few outputs differ in the last bit. False keeps PyTorch.
    fused_rms_norm: bool = True
    # Hyper-Connections (V4 paper §2.5). Defaults disable HC -> vanilla
    # pre-norm residuals, hidden state stays `(B, T, dim)`. When enabled,
    # the embedding output is expanded to `(B, T, hc_mult, dim)`, every
    # decoder layer mediates via Sinkhorn-mixed multi-residuals, and an
    # `HCHeadReduction` reduces back to `(B, T, dim)` before the LM head.
    use_hyper_connections: bool = False
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # Reference QAT activation round trips (see `deepseek_v4/act_quant.py`).
    # Off (default): window KV, compressed KV and the Lightning Indexer run
    # at full working precision. On: FP8 e4m3 on the non-RoPE KV dims and
    # Hadamard + FP4 e2m1 on the indexer's queries and keys, exactly where
    # the reference inference code applies them. Needs
    # `kv_head_dim - rope_head_dim` divisible by 64 and a power-of-two
    # `index_head_dim` divisible by 32 (true for every released V4 config).
    # `act_quant_scale_fmt` mirrors the reference's `scale_fmt`: "ue8m0"
    # (power-of-two FP8 scales, every released V4 config) or None.
    simulate_act_quant: bool = False
    act_quant_scale_fmt: str | None = "ue8m0"
    # On top of `simulate_act_quant`: also round-trip the inputs of the
    # linears whose weights are FP8 or FP4 in the released checkpoints
    # through FP8 (block 128), as the reference's `fp8_gemm` / `fp4_gemm`
    # path does (attention `wq_a`/`wq_b`/`wkv`/`wo_b`, indexer `wq_b`, the
    # shared and routed experts). Needs those input widths divisible by 128.
    simulate_fp8_gemm_inputs: bool = False

    def __post_init__(self) -> None:
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios length ({len(self.compress_ratios)}) must equal "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.use_moe_ffn:
            if self.num_routed_experts <= 0:
                raise ValueError(
                    "use_moe_ffn=True requires num_routed_experts > 0; "
                    f"got {self.num_routed_experts}"
                )
            if self.num_activated_experts <= 0:
                raise ValueError(
                    "use_moe_ffn=True requires num_activated_experts > 0; "
                    f"got {self.num_activated_experts}"
                )
            if self.moe_intermediate_size <= 0:
                raise ValueError(
                    "use_moe_ffn=True requires moe_intermediate_size > 0; "
                    f"got {self.moe_intermediate_size}"
                )
            if self.num_hash_routed_layers > self.num_hidden_layers:
                raise ValueError(
                    f"num_hash_routed_layers ({self.num_hash_routed_layers}) cannot exceed "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            if self.expert_dtype not in ("bf16", "fp4"):
                raise ValueError(
                    "use_moe_ffn=True requires expert_dtype in ('bf16', 'fp4'); "
                    f"got {self.expert_dtype!r}"
                )
        if self.moe_swiglu_limit < 0:
            raise ValueError(f"moe_swiglu_limit must be >= 0; got {self.moe_swiglu_limit}")
        if self.fp4_fp8_activations and not (self.use_moe_ffn and self.expert_dtype == "fp4"):
            raise ValueError("fp4_fp8_activations=True requires MoE FFNs with expert_dtype='fp4'")
        if self.use_hyper_connections and self.hc_mult <= 0:
            raise ValueError(f"use_hyper_connections=True requires hc_mult > 0; got {self.hc_mult}")
        if self.act_quant_scale_fmt not in ("ue8m0", None):
            raise ValueError(
                f"act_quant_scale_fmt must be 'ue8m0' or None; got {self.act_quant_scale_fmt!r}"
            )
        if self.simulate_fp8_gemm_inputs and not self.simulate_act_quant:
            raise ValueError(
                "simulate_fp8_gemm_inputs=True requires simulate_act_quant=True: the "
                "reference applies the QAT round trips whenever its GEMMs take FP8 inputs"
            )

    def act_quant(self) -> SimulatedActQuant | None:
        """The per-layer QAT round-trip setting, or None when `simulate_act_quant` is off."""
        if not self.simulate_act_quant:
            return None
        scale_fmt: ScaleFormat = "ue8m0" if self.act_quant_scale_fmt == "ue8m0" else None
        return SimulatedActQuant(
            fp8_scale_fmt=scale_fmt, fp8_gemm_inputs=self.simulate_fp8_gemm_inputs
        )

    def is_csa_layer(self, layer_idx: int) -> bool:
        """CSA layers have compression_ratio == 4 (paper §4.2.1)."""
        return self.compress_ratios[layer_idx] == DeepseekV4DecoderLayer.CSA_COMPRESSION_RATIO

    def is_hash_routed_layer(self, layer_idx: int) -> bool:
        """Layers `[0, num_hash_routed_layers)` use hash routing per V4 §2.2.

        Always False if `use_moe_ffn` is False (no MoE -> no routing distinction).
        """
        return self.use_moe_ffn and layer_idx < self.num_hash_routed_layers

    @classmethod
    def from_hf(cls, hf_config: Any) -> DeepseekV4Config:
        """Parse an HF config into our owned schema.

        Robust to both attribute-style and dict-style access: transformers
        5.x's fallback PretrainedConfig for unknown model_types (like V4
        before transformers ships native support) doesn't always promote
        every dict key to an instance attribute. We look up via attr then
        fall back to `to_dict()` / `__dict__`.
        """

        # Materialise the underlying config dict once so dict-style lookups
        # work even when attribute access doesn't.
        if isinstance(hf_config, dict):
            cfg_dict: dict[str, Any] = dict(hf_config)
        elif hasattr(hf_config, "to_dict"):
            cfg_dict = dict(hf_config.to_dict())
        else:
            cfg_dict = dict(getattr(hf_config, "__dict__", {}))

        def _pick(*candidate_names: str, default_value: Any) -> Any:
            """First non-None value across `candidate_names`, attr-first then dict."""
            for name in candidate_names:
                value = getattr(hf_config, name, None)
                if value is not None:
                    return value
                value = cfg_dict.get(name)
                if value is not None:
                    return value
            return default_value

        # YaRN params land under `rope_scaling` in the real V4-Flash config
        # (`rope_scaling.original_max_position_embeddings`, `rope_scaling.factor`,
        # ...). Older internal configs put them at the top level. Support both.
        rope_scaling = _pick("rope_scaling", "rope_parameters", default_value=None) or {}
        rope_theta_raw = rope_scaling.get("rope_theta") or _pick(
            "rope_theta", default_value=10000.0
        )
        compress_rope_theta_raw = _pick("compress_rope_theta", default_value=None)

        compress_ratios_raw = _pick("compress_ratios", default_value=None)
        if compress_ratios_raw is None:
            raise ValueError("DeepseekV4Config.from_hf: HF config missing `compress_ratios` field")

        # V4-Flash's checkpoint also carries MTP (multi-token-prediction)
        # head layers — `num_nextn_predict_layers` ratios are appended to
        # `compress_ratios` after the standard transformer layers'.
        # mini-infer doesn't implement MTP today, so truncate the tail.
        num_hidden_layers_int = int(_pick("num_hidden_layers", default_value=0))
        compress_ratios_tuple = tuple(int(ratio) for ratio in compress_ratios_raw)
        if len(compress_ratios_tuple) > num_hidden_layers_int > 0:
            compress_ratios_tuple = compress_ratios_tuple[:num_hidden_layers_int]

        return cls(
            vocab_size=int(_pick("vocab_size", default_value=0)),
            hidden_size=int(_pick("hidden_size", default_value=0)),
            intermediate_size=int(_pick("intermediate_size", default_value=0)),
            num_hidden_layers=num_hidden_layers_int,
            num_attention_heads=int(_pick("num_attention_heads", default_value=0)),
            q_lora_rank=int(_pick("q_lora_rank", default_value=0)),
            kv_head_dim=int(_pick("kv_head_dim", "head_dim", default_value=0)),
            # HF: `qk_rope_head_dim`; older paper alias: `rope_head_dim`.
            rope_head_dim=int(_pick("rope_head_dim", "qk_rope_head_dim", default_value=0)),
            # HF: `o_groups`; older paper alias: `o_num_groups`.
            o_num_groups=int(_pick("o_num_groups", "o_groups", default_value=0)),
            o_lora_rank=int(_pick("o_lora_rank", default_value=0)),
            # HF: `sliding_window`; older paper alias: `window_size`.
            window_size=int(_pick("window_size", "sliding_window", default_value=0)),
            compress_ratios=compress_ratios_tuple,
            index_num_heads=int(_pick("index_num_heads", "index_n_heads", default_value=0)),
            index_head_dim=int(_pick("index_head_dim", default_value=0)),
            index_top_k=int(_pick("index_top_k", "index_topk", default_value=0)),
            rms_norm_eps=float(_pick("rms_norm_eps", "norm_eps", default_value=1e-6)),
            rope_theta=float(rope_theta_raw),
            compress_rope_theta=(
                None if compress_rope_theta_raw is None else float(compress_rope_theta_raw)
            ),
            tie_word_embeddings=bool(_pick("tie_word_embeddings", default_value=False)),
            yarn_original_seq_len=int(
                _pick(
                    "yarn_original_seq_len",
                    "original_seq_len",
                    default_value=rope_scaling.get("original_max_position_embeddings", 0),
                )
            ),
            yarn_scaling_factor=float(
                _pick(
                    "yarn_scaling_factor",
                    "rope_factor",
                    default_value=rope_scaling.get("factor", 1.0),
                )
            ),
            yarn_beta_fast=int(
                _pick(
                    "yarn_beta_fast",
                    "beta_fast",
                    default_value=rope_scaling.get("beta_fast", 32),
                )
            ),
            yarn_beta_slow=int(
                _pick(
                    "yarn_beta_slow",
                    "beta_slow",
                    default_value=rope_scaling.get("beta_slow", 1),
                )
            ),
            # MoE FFN. V4-Flash enables hash-routed MoE; we detect this from
            # presence of expert-count fields and propagate the rest.
            # HF spelling: `n_routed_experts`, `num_experts_per_tok`,
            # `n_shared_experts`, `num_hash_layers`, `moe_intermediate_size`,
            # `scoring_func` ("sqrtsoftplus" maps to our internal "softplus_sqrt").
            use_moe_ffn=bool(
                _pick("use_moe_ffn", default_value=None)
                if _pick("use_moe_ffn", default_value=None) is not None
                else _pick("n_routed_experts", default_value=0) > 0
            ),
            moe_intermediate_size=int(_pick("moe_intermediate_size", default_value=0)),
            num_routed_experts=int(
                _pick("num_routed_experts", "n_routed_experts", default_value=0)
            ),
            num_activated_experts=int(
                _pick("num_activated_experts", "num_experts_per_tok", default_value=0)
            ),
            num_hash_routed_layers=int(
                _pick("num_hash_routed_layers", "num_hash_layers", default_value=0)
            ),
            moe_score_func=_map_score_func(
                _pick("moe_score_func", "scoring_func", default_value="softmax")
            ),
            moe_route_scale=float(
                _pick("moe_route_scale", "routed_scaling_factor", default_value=1.0)
            ),
            n_shared_experts=int(_pick("n_shared_experts", default_value=0)),
            expert_dtype=_detect_expert_dtype(cfg_dict, _pick("expert_dtype", default_value=None)),
            moe_swiglu_limit=float(_pick("moe_swiglu_limit", "swiglu_limit", default_value=0.0)),
            # Not part of the HF schema: auto unless a caller's config dict sets it.
            fp4_fp8_activations=_pick("fp4_fp8_activations", default_value=None),
            fused_rms_norm=bool(_pick("fused_rms_norm", default_value=True)),
            # Hyper-Connections. V4-Flash sets `hc_mult=4`.
            use_hyper_connections=bool(_pick("hc_mult", default_value=0) > 0),
            hc_mult=int(_pick("hc_mult", default_value=0)),
            hc_sinkhorn_iters=int(_pick("hc_sinkhorn_iters", default_value=20)),
            hc_eps=float(_pick("hc_eps", default_value=1e-6)),
            # Not part of the HF schema: off unless a caller's config dict opts in.
            simulate_act_quant=bool(_pick("simulate_act_quant", default_value=False)),
            act_quant_scale_fmt=_pick("act_quant_scale_fmt", default_value="ue8m0"),
            simulate_fp8_gemm_inputs=bool(_pick("simulate_fp8_gemm_inputs", default_value=False)),
        )


def build_state_cache_layer_specs(
    cfg: DeepseekV4Config,
    *,
    max_n_compressed: int | None = None,
    max_seq_len: int | None = None,
) -> list[StateLayerSpec]:
    """Per-layer state specs derived from the config.

    Provide exactly one of:
      - `max_n_compressed`: a single compressed-history cap applied to every
        layer. Simple, but high-ratio layers over-allocate (a ratio-128 layer
        needs 32x fewer slots than a ratio-4 layer for the same length).
      - `max_seq_len`: size each layer to `ceil(max_seq_len / compression_ratio)`
        so every layer holds exactly the history its ratio implies. Preferred
        for real checkpoints, where the per-layer ratio spread is wide.

    Indexer state is allocated only for CSA layers.
    """
    if (max_n_compressed is None) == (max_seq_len is None):
        raise ValueError("provide exactly one of max_n_compressed or max_seq_len")
    layer_specs: list[StateLayerSpec] = []
    for compression_ratio in cfg.compress_ratios:
        is_csa_layer = compression_ratio == DeepseekV4DecoderLayer.CSA_COMPRESSION_RATIO
        if max_seq_len is not None:
            # A ratio-0 (SWA) layer can't be sized this way; StateLayerSpec
            # rejects compression_ratio == 0 regardless, so use a placeholder
            # here to avoid dividing by zero before that error surfaces.
            per_layer_max = (
                (max_seq_len + compression_ratio - 1) // compression_ratio
                if compression_ratio > 0
                else 1
            )
        else:
            assert max_n_compressed is not None  # guaranteed by the guard above
            per_layer_max = max_n_compressed
        layer_specs.append(
            StateLayerSpec(
                kv_head_dim=cfg.kv_head_dim,
                compression_ratio=compression_ratio,
                n_win=cfg.window_size,
                max_n_compressed=per_layer_max,
                overlap_mode=is_csa_layer,
                indexer=(IndexerStateSpec(head_dim=cfg.index_head_dim) if is_csa_layer else None),
            )
        )
    return layer_specs


def build_rotary_tables(cfg: DeepseekV4Config) -> tuple[RotaryEmbedding, RotaryEmbedding]:
    """`(window_table, compressed_table)` RoPE tables, as the reference builds them.

    The reference's `Attention.__init__` picks per layer: a compressed layer
    (`compress_ratio > 0`) rotates with `compress_rope_theta` and YaRN; a pure
    sliding-window layer rotates with `rope_theta` and no YaRN. With the
    defaults (`compress_rope_theta=None`, no YaRN) the two tables are equal.
    """
    window_table = RotaryEmbedding(cfg.rope_head_dim, base=cfg.rope_theta)
    compressed_base = (
        cfg.compress_rope_theta if cfg.compress_rope_theta is not None else cfg.rope_theta
    )
    compressed_table = RotaryEmbedding(
        cfg.rope_head_dim,
        base=compressed_base,
        yarn_original_seq_len=cfg.yarn_original_seq_len,
        yarn_scaling_factor=cfg.yarn_scaling_factor,
        yarn_beta_fast=cfg.yarn_beta_fast,
        yarn_beta_slow=cfg.yarn_beta_slow,
    )
    return window_table, compressed_table


class _DeepseekV4InnerModel(nn.Module):
    """Embed + N decoder layers + final RMSNorm (HF-aligned attribute names)."""

    def __init__(self, cfg: DeepseekV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = VocabParallelEmbedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [self._build_layer(cfg, layer_idx) for layer_idx in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        # ADR-045: the norms of every block run as one Triton kernel on CUDA.
        for module in self.modules():
            if isinstance(module, RMSNorm):
                module.fused = cfg.fused_rms_norm
            elif isinstance(module, CSAAttention | HCAAttention | SWAAttention):
                module.fused_q_norm = cfg.fused_rms_norm

    @staticmethod
    def _build_layer(cfg: DeepseekV4Config, layer_idx: int) -> DeepseekV4DecoderLayer:
        """Construct one decoder layer, picking SwiGLU vs MoE FFN per the config.

        With `cfg.use_moe_ffn=True`, layer `i` gets:
          - `moe_routing_mode="hash"` if `i < cfg.num_hash_routed_layers`
            (V4 paper §2.2: early layers route by token-id lookup).
          - `moe_routing_mode="score_topk"` otherwise.
        """
        layer_kwargs: dict[str, object] = dict(
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_attention_heads,
            q_lora_rank=cfg.q_lora_rank,
            kv_head_dim=cfg.kv_head_dim,
            rope_head_dim=cfg.rope_head_dim,
            num_groups=cfg.o_num_groups,
            o_lora_rank=cfg.o_lora_rank,
            window_size=cfg.window_size,
            compression_ratio=cfg.compress_ratios[layer_idx],
            intermediate_size=cfg.intermediate_size,
            rms_norm_eps=cfg.rms_norm_eps,
            index_num_heads=cfg.index_num_heads,
            index_head_dim=cfg.index_head_dim,
            index_top_k=cfg.index_top_k,
            act_quant=cfg.act_quant(),
        )
        if cfg.use_moe_ffn:
            routing_mode = "hash" if cfg.is_hash_routed_layer(layer_idx) else "score_topk"
            layer_kwargs.update(
                ffn_type="hash_moe",
                moe_intermediate_size=cfg.moe_intermediate_size,
                num_routed_experts=cfg.num_routed_experts,
                num_activated_experts=cfg.num_activated_experts,
                moe_routing_mode=routing_mode,
                moe_score_func=cfg.moe_score_func,
                moe_route_scale=cfg.moe_route_scale,
                moe_vocab_size=cfg.vocab_size if routing_mode == "hash" else None,
                n_shared_experts=cfg.n_shared_experts,
                expert_dtype=cfg.expert_dtype,
                moe_swiglu_limit=cfg.moe_swiglu_limit,
                fp4_fp8_activations=cfg.fp4_fp8_activations,
            )
        if cfg.use_hyper_connections:
            layer_kwargs.update(
                use_hyper_connections=True,
                hc_mult=cfg.hc_mult,
                hc_sinkhorn_iters=cfg.hc_sinkhorn_iters,
                hc_eps=cfg.hc_eps,
            )
        return DeepseekV4DecoderLayer(**layer_kwargs)  # type: ignore[arg-type]


@register_model
class DeepseekV4ForCausalLM(BaseCausalLM):
    """Owned implementation of the hybrid CSA/HCA backbone."""

    HF_ARCHITECTURE: ClassVar[str] = "DeepseekV4ForCausalLM"
    Config: ClassVar[type] = DeepseekV4Config
    # V4 decodes via a per-request StateCache, not the shared PagedKVCache.
    USES_STATE_CACHE: ClassVar[bool] = True
    # `decode_step_static` is safe to capture in a CUDA graph where
    # `can_capture_decode` says so.
    SUPPORTS_DECODE_CUDA_GRAPH: ClassVar[bool] = True

    def __init__(self, cfg: DeepseekV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _DeepseekV4InnerModel(cfg)
        # Two RoPE tables, chosen per layer by `rotary_for_layer`, as in the
        # reference: pure sliding-window layers use `window_rotary_emb`,
        # compressed layers (and their compressed entries and indexer) use
        # `compress_rotary_emb`.
        self.window_rotary_emb, self.compress_rotary_emb = build_rotary_tables(cfg)
        self.lm_head = ColumnParallelLinear(
            cfg.hidden_size, cfg.vocab_size, bias=False, gather_output=True
        )
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        # When Hyper-Connections is on, hidden state through the layers
        # carries `hc_mult` copies; the head needs a single (B, T, dim)
        # summary, so this sub-block applies the reference's
        # `ParallelHead.hc_head` reduction.
        self.hc_head_reduction: HCHeadReduction | None
        if cfg.use_hyper_connections:
            self.hc_head_reduction = HCHeadReduction(
                hidden_size=cfg.hidden_size,
                hc_mult=cfg.hc_mult,
                hc_eps=cfg.hc_eps,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            self.hc_head_reduction = None

    def rotary_for_layer(self, layer_idx: int) -> RotaryEmbedding:
        """The RoPE table of `layer_idx`: compressed layers get `compress_rotary_emb`."""
        if self.cfg.compress_ratios[layer_idx] > 0:
            return self.compress_rotary_emb
        return self.window_rotary_emb

    def _token_rope_tables(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """`(window, compressed)` `(cos, sin)` pairs for token `positions` `(B, T)`.

        Each `cos` / `sin` is `(B, T, rope_head_dim)` in the dtype of
        `hidden_states` `(B, T, ...)`; the caller picks one pair per layer.
        """
        return (
            self.window_rotary_emb(hidden_states, positions),
            self.compress_rotary_emb(hidden_states, positions),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        past_key_values: PagedKVCache | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standalone packed prefill (no cache).

        Args:
            input_ids: `(B, T)`. `T` must be a multiple of every layer's
                `compression_ratio` — for a hybrid model that means
                `T % lcm(compress_ratios) == 0`.
            position_ids: `(B, T)` or None (defaults to `arange(T)`).

        The `past_key_values` and `cu_seqlens_q` parameters keep the signature
        compatible with the rest of the registry but are ignored — V4 uses
        `StateCache` (not PagedKVCache). Use `forward_decode_with_cache` for
        decoding through cached state.
        """
        batch_size, seqlen = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
            )

        hidden_states = self.model.embed_tokens(input_ids)
        # RoPE tables computed BEFORE expanding to hc_mult copies — they only
        # depend on the per-token shape (B, T, ...), not on the residual fan-out.
        window_token_pe, compressed_token_pe = self._token_rope_tables(
            hidden_states, position_ids
        )  # each (cos, sin), (B, T, rope_head_dim)

        if self.cfg.use_hyper_connections:
            # Expand `(B, T, dim)` -> `(B, T, hc_mult, dim)` by replicating the
            # embedded hidden state across the `hc_mult` axis. `contiguous()`
            # because subsequent layers may slice on the hc axis.
            hidden_states = (
                hidden_states.unsqueeze(2)
                .expand(batch_size, seqlen, self.cfg.hc_mult, self.cfg.hidden_size)
                .contiguous()
            )

        # Build compressed block RoPE tables once per unique compression ratio.
        empty_block_pe: tuple[torch.Tensor, torch.Tensor] | None = None
        block_pe_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for compression_ratio in set(self.cfg.compress_ratios):
            if compression_ratio == 0:
                empty_block_table = torch.zeros(
                    batch_size,
                    0,
                    self.cfg.rope_head_dim,
                    device=input_ids.device,
                    dtype=hidden_states.dtype,
                )
                empty_block_pe = (empty_block_table, empty_block_table)
            else:
                num_compressed_blocks = seqlen // compression_ratio
                block_positions = (
                    (
                        torch.arange(num_compressed_blocks, device=input_ids.device)
                        * compression_ratio
                    )
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )  # (B, T // m)
                block_pe_by_ratio[compression_ratio] = self.compress_rotary_emb(
                    torch.zeros(
                        batch_size,
                        num_compressed_blocks,
                        device=input_ids.device,
                        dtype=hidden_states.dtype,
                    ),
                    block_positions,
                )  # each (B, T // m, rope_head_dim)

        for layer_idx, layer in enumerate(self.model.layers):
            compression_ratio = self.cfg.compress_ratios[layer_idx]
            if compression_ratio == 0:
                token_position_embeddings = window_token_pe
                assert empty_block_pe is not None
                compressed_position_embeddings = empty_block_pe
            else:
                token_position_embeddings = compressed_token_pe
                compressed_position_embeddings = block_pe_by_ratio[compression_ratio]
            hidden_states = layer(
                hidden_states,
                token_position_embeddings,
                compressed_position_embeddings,
                input_ids=input_ids if self.cfg.use_moe_ffn else None,
            )

        if self.hc_head_reduction is not None:
            hidden_states = self.hc_head_reduction(hidden_states)

        hidden_states = self.model.norm(hidden_states)
        logits: torch.Tensor = self.lm_head(hidden_states)
        return logits

    def build_state_cache(
        self,
        *,
        max_seq_len: int,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> StateCache:
        """Pre-sized per-request cache for this model.

        The factory seam the state-cache generator and scheduler construct
        caches through, so they stay agnostic of which cache class a family
        uses (V4's `StateCache` here; Kimi's `KimiStateCache` elsewhere).
        """
        return StateCache(
            build_state_cache_layer_specs(self.cfg, max_seq_len=max_seq_len),
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    def forward_prefill_with_cache(
        self,
        input_ids: torch.Tensor,
        *,
        state_cache: StateCache,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Cache-aware prefill: process the full prompt and populate `state_cache`.

        The counterpart to `forward`. Instead of discarding per-token KV, each
        layer writes its SWA window + compressed history + in-flight compressor
        state into `state_cache`, so `forward_decode_with_cache` continues the
        prompt rather than decoding from a zeroed cache.

        Unlike `forward`, `T` need NOT be a multiple of every layer's
        `compression_ratio`: the cache-aware compressor stashes the trailing
        remainder in the in-flight accumulator.

        Args:
            input_ids: `(B, T)`.
            state_cache: pre-allocated for this model (use
                `build_state_cache_layer_specs` + `StateCache(specs, ...)`).

        Returns:
            `(B, T, vocab_size)` logits; the last position predicts the first
            generated token.

        Prefill always starts at absolute position 0 (a fresh request), so the
        token and compressed-block positions are both derived from `arange`.

        SWA (`compression_ratio == 0`) layers are not supported yet (see
        `DeepseekV4DecoderLayer.forward_prefill_with_cache`). The caller is
        responsible for advancing `state_cache.start_pos` to `T` afterwards.
        """
        if state_cache.num_layers != self.cfg.num_hidden_layers:
            raise ValueError(
                f"state_cache has {state_cache.num_layers} layers, "
                f"model has {self.cfg.num_hidden_layers}"
            )

        batch_size, seqlen = input_ids.shape
        token_positions = (
            torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        )

        hidden_states = self.model.embed_tokens(input_ids)
        window_token_pe, compressed_token_pe = self._token_rope_tables(
            hidden_states, token_positions
        )  # each (cos, sin), (B, T, rope_head_dim)

        if self.cfg.use_hyper_connections:
            hidden_states = (
                hidden_states.unsqueeze(2)
                .expand(batch_size, seqlen, self.cfg.hc_mult, self.cfg.hidden_size)
                .contiguous()
            )

        # Build compressed block RoPE tables once per unique compression ratio.
        empty_block_pe: tuple[torch.Tensor, torch.Tensor] | None = None
        block_pe_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for compression_ratio in set(self.cfg.compress_ratios):
            if compression_ratio == 0:
                empty_block_table = torch.zeros(
                    batch_size,
                    0,
                    self.cfg.rope_head_dim,
                    device=input_ids.device,
                    dtype=hidden_states.dtype,
                )
                empty_block_pe = (empty_block_table, empty_block_table)
            else:
                num_compressed_blocks = seqlen // compression_ratio
                block_positions = (
                    (
                        torch.arange(num_compressed_blocks, device=input_ids.device)
                        * compression_ratio
                    )
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )  # (B, T // m)
                block_pe_by_ratio[compression_ratio] = self.compress_rotary_emb(
                    torch.zeros(
                        batch_size,
                        num_compressed_blocks,
                        device=input_ids.device,
                        dtype=hidden_states.dtype,
                    ),
                    block_positions,
                )  # each (B, T // m, rope_head_dim)

        for layer_idx, layer_module in enumerate(self.model.layers):
            layer = cast(DeepseekV4DecoderLayer, layer_module)
            compression_ratio = self.cfg.compress_ratios[layer_idx]
            if compression_ratio == 0:
                token_position_embeddings = window_token_pe
                assert empty_block_pe is not None
                compressed_position_embeddings = empty_block_pe
            else:
                token_position_embeddings = compressed_token_pe
                compressed_position_embeddings = block_pe_by_ratio[compression_ratio]
            hidden_states = layer.forward_prefill_with_cache(
                hidden_states,
                state_cache=state_cache,
                layer_idx=layer_idx,
                token_position_embeddings=token_position_embeddings,
                compressed_position_embeddings=compressed_position_embeddings,
                input_ids=input_ids if self.cfg.use_moe_ffn else None,
            )

        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]

        if self.hc_head_reduction is not None:
            hidden_states = self.hc_head_reduction(hidden_states)

        hidden_states = self.model.norm(hidden_states)
        prefill_logits: torch.Tensor = self.lm_head(hidden_states)
        return prefill_logits

    def forward_decode_with_cache(
        self,
        input_id: torch.Tensor,
        *,
        start_pos: int,
        state_cache: StateCache,
    ) -> torch.Tensor:
        """One decode step: read state from `state_cache`, emit logits.

        Args:
            input_id: `(B, 1)` integer token ids.
            start_pos: Global token position of this token (0-indexed).
                The caller is responsible for advancing `state_cache.start_pos`
                AFTER this method returns.
            state_cache: Pre-allocated for this model (use
                `build_state_cache_layer_specs` + `StateCache(specs, ...)`).

        Returns:
            `(B, 1, vocab_size)` logits for the new token.
        """
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache expects shape (B, 1), got {tuple(input_id.shape)}"
            )
        if state_cache.num_layers != self.cfg.num_hidden_layers:
            raise ValueError(
                f"state_cache has {state_cache.num_layers} layers, "
                f"model has {self.cfg.num_hidden_layers}"
            )

        batch_size = input_id.shape[0]
        hidden_state = self.model.embed_tokens(input_id)  # (B, 1, hidden_size)
        token_position = torch.tensor([[start_pos]], device=input_id.device).expand(batch_size, -1)
        window_token_pe, compressed_token_pe = self._token_rope_tables(
            hidden_state, token_position
        )  # each (cos, sin), (B, 1, rope_head_dim)

        if self.cfg.use_hyper_connections:
            hidden_state = (
                hidden_state.unsqueeze(2)
                .expand(batch_size, 1, self.cfg.hc_mult, self.cfg.hidden_size)
                .contiguous()
            )

        # Build flushed block RoPE once per ratio that flushes on this step.
        block_pe_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for compression_ratio in set(self.cfg.compress_ratios) - {0}:
            if (start_pos + 1) % compression_ratio == 0:
                flushed_block_position_value = (start_pos // compression_ratio) * compression_ratio
                flushed_block_position = torch.tensor(
                    [[flushed_block_position_value]], device=input_id.device
                ).expand(batch_size, -1)  # (B, 1)
                block_pe_by_ratio[compression_ratio] = self.compress_rotary_emb(
                    torch.zeros(
                        batch_size, 1, device=input_id.device, dtype=hidden_state.dtype
                    ),
                    flushed_block_position,
                )  # each (B, 1, rope_head_dim)

        for layer_idx, layer_module in enumerate(self.model.layers):
            # `nn.ModuleList` stores items as `nn.Module`; narrow for mypy so
            # `forward_decode` resolves on the concrete subclass.
            layer = cast(DeepseekV4DecoderLayer, layer_module)
            compression_ratio = self.cfg.compress_ratios[layer_idx]
            token_position_embeddings = (
                compressed_token_pe if compression_ratio != 0 else window_token_pe
            )
            block_position_embeddings = block_pe_by_ratio.get(compression_ratio)

            hidden_state = layer.forward_decode(
                hidden_state,
                start_pos=start_pos,
                state_cache=state_cache,
                layer_idx=layer_idx,
                token_position_embeddings=token_position_embeddings,
                block_position_embeddings=block_position_embeddings,
                input_ids=input_id if self.cfg.use_moe_ffn else None,
            )

        if self.hc_head_reduction is not None:
            hidden_state = self.hc_head_reduction(hidden_state)

        hidden_state = self.model.norm(hidden_state)
        logits: torch.Tensor = self.lm_head(hidden_state)
        return logits

    def forward_decode_with_cache_ragged(
        self,
        input_id: torch.Tensor,
        *,
        positions: torch.Tensor,
        state_cache: StateCache,
    ) -> torch.Tensor:
        """One ragged decode step: B requests, each at its own `positions[b]`.

        The per-request counterpart of `forward_decode_with_cache`: one batched
        forward serves a cohort whose rows sit at different positions, so the
        whole batch shares the model weights and attention kernels even though
        each request is at a distinct point in its own generation.

        Args:
            input_id: `(B, 1)` integer token ids (one new token per request).
            positions: `(B,)` global position of each request's new token. The
                caller owns these; this method advances no counter.
            state_cache: per-request `StateCache` (row `b` is request `b`).

        Returns `(B, 1, vocab_size)` logits.
        """
        if input_id.shape[-1] != 1:
            raise ValueError(
                f"forward_decode_with_cache_ragged expects (B, 1), got {tuple(input_id.shape)}"
            )
        if state_cache.num_layers != self.cfg.num_hidden_layers:
            raise ValueError(
                f"state_cache has {state_cache.num_layers} layers, "
                f"model has {self.cfg.num_hidden_layers}"
            )
        batch_size = input_id.shape[0]
        if positions.shape != (batch_size,):
            raise ValueError(f"positions shape {tuple(positions.shape)} != (B={batch_size},)")
        state_cache.check_capacity(int(positions.max()) + 1)
        return self.decode_step_static(input_id, positions.to(torch.int64), state_cache)

    def can_capture_decode(self, device: torch.device | str) -> bool:
        """Whether `decode_step_static` runs on `device` without a host sync.

        The per-expert MoE loop syncs to find the tokens of each expert, so
        every MoE block must run its experts as grouped matmuls.
        """
        dtype = self.model.embed_tokens.weight.dtype
        return all(
            block.runs_grouped(device, dtype)
            for block in self.modules()
            if isinstance(block, HashRoutedMoEFFN)
        )

    def decode_step_static(
        self,
        input_id: torch.Tensor,
        positions: torch.Tensor,
        state_cache: StateCache,
    ) -> torch.Tensor:
        """The ragged decode step without the host-side checks.

        `(B, 1)` token ids and `(B,)` int64 positions, both on the model's
        device. Each layer attends over its whole compressed history buffer
        with the blocks a row has not reached masked, and writes the blocks of
        this step with a masked select. So the step has no host sync and no
        data-dependent shape, and it updates `state_cache` only in place:
        `DecodeCudaGraph` can capture it where `can_capture_decode` allows.
        The caller checks shapes and capacity (`StateCache.check_capacity`).
        """
        batch_size = input_id.shape[0]
        hidden_state = self.model.embed_tokens(input_id)  # (B, 1, hidden_size)
        window_token_pe, compressed_token_pe = self._token_rope_tables(
            hidden_state, positions.unsqueeze(1)
        )  # each (cos, sin), (B, 1, rope_head_dim)

        if self.cfg.use_hyper_connections:
            hidden_state = (
                hidden_state.unsqueeze(2)
                .expand(batch_size, 1, self.cfg.hc_mult, self.cfg.hidden_size)
                .contiguous()
            )

        # Every row gets RoPE for its own block position `(pos // m) * m`, once
        # per compression ratio; rows that do not flush this step ignore it.
        block_pe_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for compression_ratio in set(self.cfg.compress_ratios) - {0}:
            block_position = (positions // compression_ratio) * compression_ratio  # (B,)
            block_pe_by_ratio[compression_ratio] = self.compress_rotary_emb(
                torch.zeros(batch_size, 1, device=input_id.device, dtype=hidden_state.dtype),
                block_position.unsqueeze(1),
            )  # each (B, 1, rope_head_dim)

        for layer_idx, layer_module in enumerate(self.model.layers):
            layer = cast(DeepseekV4DecoderLayer, layer_module)
            compression_ratio = self.cfg.compress_ratios[layer_idx]
            token_position_embeddings = (
                compressed_token_pe if compression_ratio != 0 else window_token_pe
            )
            hidden_state = layer.forward_decode_ragged(
                hidden_state,
                positions=positions,
                state_cache=state_cache,
                layer_idx=layer_idx,
                token_position_embeddings=token_position_embeddings,
                block_position_embeddings=block_pe_by_ratio.get(compression_ratio),
                input_ids=input_id if self.cfg.use_moe_ffn else None,
            )

        if self.hc_head_reduction is not None:
            hidden_state = self.hc_head_reduction(hidden_state)

        hidden_state = self.model.norm(hidden_state)
        logits: torch.Tensor = self.lm_head(hidden_state)
        return logits

    @property
    def kv_cache_dims(self) -> KVCacheDims:
        """Reported size — V4 uses StateCache, not PagedKVCache; consumers that
        expect KV-per-token will see `kv_head_dim` and a placeholder head count."""
        return KVCacheDims(
            num_layers=self.cfg.num_hidden_layers,
            num_kv_heads=1,
            head_dim=self.cfg.kv_head_dim,
        )

    def required_attention_backend(self) -> str | None:
        """V4 attention is fully orchestrated inside HCA/CSA; the global
        attention dispatcher in `packed_attention.py` is bypassed entirely."""
        return None

    def expected_missing_state_keys(self) -> set[str]:
        if self.cfg.tie_word_embeddings:
            return {"lm_head.weight"}
        return set()

    @staticmethod
    def load_weights(
        model: BaseCausalLM,
        hf_state_dict: dict[str, torch.Tensor],
        *,
        target_device: torch.device | str | None = None,
    ) -> None:
        """Load HF DeepSeek-V4 weights into the model under tensor parallelism.

        Pipeline:
          1. Dequant non-expert weights to BF16: V4 ships FP8 (e4m3fn,
             with a 128x128 e8m0 block scale) for attention projections,
             the MoE gate, compressors, and shared experts. These
             dequantize to BF16 here against their sibling `.scale`.

             The packed-NVFP4 routed experts (int8 bytes + a 32-wide
             e8m0 block scale) are handled per `cfg.expert_dtype`:
               - "fp4" (V4-Flash): kept NVFP4-resident. The packed weight
                 and its scale are routed onto the `FP4Expert` buffers
                 (Step 2b) and dequantized per call at forward time.
                 Dequantizing them to BF16 here would be a 4x blow-up
                 that overflows 2x B200 HBM (see
                 `scripts/deepseek_v4/profile_v4_dequant.py`).
               - "bf16": dequantized to BF16 like everything else (used
                 by tiny synthetic checkpoints and non-FP4 families).
          2. Rename: HF V4 names follow the V2/V3 pattern for MoE experts
             (`mlp.experts.{j}.{gate,up,down}_proj.weight`); we map to
             our `w1/w2/w3` names with the same rules as V2. Step 2b then
             maps FP4-resident expert weights/scales onto FP4Expert's
             `w{n}_packed` / `w{n}_scale` buffers.
          3. TP-aware load: dispatch through `load_state_dict_with_tp`
             so per-rank slicing falls out of the column/row-parallel
             layers automatically (and FP4Expert buffers load as buffers).

        At `world_size=1` this is bit-equivalent to a non-TP load — the
        TP layers behave as plain `nn.Linear` / `nn.Embedding`.
        """
        if not isinstance(model, DeepseekV4ForCausalLM):
            raise TypeError(
                f"DeepseekV4ForCausalLM.load_weights expects a DeepseekV4ForCausalLM, "
                f"got {type(model).__name__}"
            )

        # Step 1: dequant.
        # V4-Flash ships block-quantized weights in two storage formats:
        #   - Most weights (attention projections, MoE gate, compressors)
        #     are `float8_e4m3fn` paired with a `(M/128, N/128)` `e8m0fnu`
        #     scale at the sibling `.scale` key.
        #   - MoE expert weights are packed NVFP4 (`float4_e2m1fn_x2`),
        #     paired with a `(M, N/32)` `e8m0fnu` scale at `.scale`.
        # The pairing convention is "same stem with `.weight` -> `.scale`"
        # (period prefix), NOT `_scale` suffix — `hc_attn_scale` is a real
        # parameter, not a companion.
        from mini_infer.quant.nvfp4 import (
            dequantize_block_fp8_to_bf16,
            dequantize_nvfp4_to_bf16,
            is_packed_nvfp4,
        )

        def _sibling_scale_key(weight_key: str) -> str | None:
            """Return the sibling scale-companion key if it exists.

            Convention: `foo.bar.weight` -> `foo.bar.scale` (period prefix);
            we deliberately do NOT match `foo_scale` (underscore prefix),
            which is reserved for stand-alone scale parameters like the
            HC `hc_attn_scale` that aren't companions.
            """
            if not weight_key.endswith(".weight"):
                return None
            candidate = weight_key[: -len(".weight")] + ".scale"
            return candidate if candidate in hf_state_dict else None

        # When the config marks routed experts FP4-resident, their packed
        # NVFP4 weights are kept as-is (no BF16 dequant: that's the 4x
        # blow-up that overflows HBM) and their `.scale` companion -- which
        # the dequant path would consume -- is propagated so Step 2b can
        # route it onto the matching `FP4Expert.{w}_scale` buffer. Only
        # packed-NVFP4 weights take this path; shared experts, the MoE gate,
        # and attention all ship FP8 and dequantize to BF16 as before.
        keep_experts_fp4 = model.cfg.expert_dtype == "fp4"

        dequantized: dict[str, torch.Tensor] = {}
        for hf_name, tensor in hf_state_dict.items():
            # Sibling scale keys are normally consumed by their paired
            # weight's dequant. For FP4-resident experts they instead ride
            # along to a `_scale` buffer, so propagate rather than drop them.
            if hf_name.endswith(".scale"):
                paired_weight_key = hf_name[: -len(".scale")] + ".weight"
                if paired_weight_key in hf_state_dict:
                    paired_weight = hf_state_dict[paired_weight_key]
                    if keep_experts_fp4 and is_packed_nvfp4(paired_weight):
                        dequantized[hf_name] = tensor
                    # else: consumed by the paired weight's dequant; drop it.
                    continue
                # No paired weight — fall through, treat as a regular tensor.

            scale_key = _sibling_scale_key(hf_name)
            if scale_key is not None:
                scale_tensor = hf_state_dict[scale_key]
                if is_packed_nvfp4(tensor):
                    if keep_experts_fp4:
                        # Keep the packed int8 weight; its scale was
                        # propagated above. Both are renamed onto FP4Expert
                        # buffers in Step 2b.
                        dequantized[hf_name] = tensor
                    else:
                        dequantized[hf_name] = dequantize_nvfp4_to_bf16(tensor, scale_tensor)
                elif tensor.dtype == torch.float8_e4m3fn:
                    dequantized[hf_name] = dequantize_block_fp8_to_bf16(
                        tensor, scale_tensor, block_size=(128, 128)
                    )
                else:
                    # Unknown quantization — pass through and hope the
                    # downstream loader catches the dtype mismatch.
                    dequantized[hf_name] = tensor
            elif tensor.dtype == torch.float8_e4m3fn:
                # Bare FP8 without a scale — direct cast (older paper-internal
                # convention; not used by V4-Flash).
                dequantized[hf_name] = tensor.to(torch.bfloat16)
            else:
                dequantized[hf_name] = tensor

        # Step 2: rename HF / V4-reference names into our module hierarchy.
        # Two distinct conventions ship in the wild:
        #   - HF transformers V2/V3-style (`model.embed_tokens.weight`,
        #     `model.layers.0.self_attn.q_proj.weight`, ...). Original
        #     `_V4_RENAME_RULES` cover the MoE expert sub-renames here.
        #   - V4-reference compact (`embed.weight`,
        #     `layers.0.attn.wq_a.weight`, `layers.0.ffn.experts.0.w1.weight`).
        #     V4-Flash on HF ships in this convention.
        # `_is_v4_flash_native_naming` heuristically picks the right path.
        if _is_v4_flash_native_naming(list(dequantized.keys())):
            remapped = _apply_v4_flash_renames(dequantized)
        else:
            remapped = {}
            for hf_name, tensor in dequantized.items():
                new_name = hf_name
                for pattern, replacement in _V4_RENAME_RULES:
                    if pattern.search(new_name):
                        new_name = pattern.sub(replacement, new_name)
                        break
                remapped[new_name] = tensor

        # Step 2b: route FP4-resident routed experts onto their FP4Expert
        # buffers (`w{n}.weight` -> `w{n}_packed`, `w{n}.scale` ->
        # `w{n}_scale`). Runs on the canonical post-rename names, so it is
        # naming-convention agnostic. No-op for BF16 experts.
        if keep_experts_fp4:
            remapped = _rename_fp4_expert_buffers(remapped)

        # Step 2.5: expert-parallel remap. V4-Flash ships ALL routed
        # experts as global indices `experts.0`..`experts.{N-1}`, but the
        # HashRoutedMoEFFN materialises only this rank's `N // world_size`
        # share at LOCAL indices `experts.0`..`experts.{N/ws - 1}`. We
        # remap in-range global indices to local, drop out-of-range ones,
        # and leave non-expert keys untouched.
        if model.cfg.use_moe_ffn:
            remapped = _remap_expert_indices_to_local_rank(
                remapped, num_routed_experts=model.cfg.num_routed_experts
            )

        # Step 3: TP-aware load. `load_state_dict_with_tp` slices each
        # full weight via the matching `load_full_weight` / `load_full_logits`
        # / `load_full_wo_a` helper on the TP-aware layers.
        missing, unexpected = load_state_dict_with_tp(model, remapped, target_device=target_device)
        whitelist = model.expected_missing_state_keys()
        missing = {m for m in missing if m not in whitelist}
        if missing or unexpected:
            raise ValueError(
                f"weight load mismatch for DeepseekV4ForCausalLM: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )

    @classmethod
    def from_checkpoint(
        cls,
        name_or_path: str,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> DeepseekV4ForCausalLM:
        """Load a V4 checkpoint into a ready-to-run model on `device`.

        Factors out the load sequence the 2x B200 smoke runs per rank, so the
        generator and the multi-GPU script share one path:

          1. Read the raw `config.json`. transformers 5.x drops unknown-model
             fields when it builds a fallback config, so V4-only keys
             (`compress_ratios`, indexer dims, ...) are read straight from
             JSON rather than via AutoConfig.
          2. Construct on the `meta` device so no full-size random init is
             allocated; `load_weights` then materialises each parameter from
             the checkpoint (slicing per rank under tensor parallelism).
          3. Re-materialise the rotary `inv_freq` buffer: it is computed from
             config (a non-persistent buffer, absent from the checkpoint), so
             meta construction leaves it a meta tensor that `load_weights`
             does not fill.

        `name_or_path` is a local checkpoint directory or an HF Hub repo id.
        Under tensor parallelism, initialise the process group and set the
        per-rank CUDA device BEFORE calling this; `load_weights` reads the
        current rank / world size to slice each shard.

        `config_overrides` replaces fields of the parsed `DeepseekV4Config`
        before construction, for example `{"simulate_act_quant": True}` to run
        the reference's QAT round trips on a released checkpoint. An unknown
        field name raises `ValueError`; the config's own validation then runs
        on the result.
        """
        from mini_infer.models.loader import load_safetensors_state_dict

        candidate = Path(name_or_path)
        if candidate.is_dir():
            config_path = candidate / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            config_path = Path(hf_hub_download(name_or_path, "config.json"))
        with config_path.open() as config_file:
            hf_config = json.load(config_file)
        cfg = DeepseekV4Config.from_hf(hf_config)
        if config_overrides:
            known_fields = {field.name for field in fields(cfg)}
            unknown = sorted(set(config_overrides) - known_fields)
            if unknown:
                raise ValueError(
                    f"unknown DeepseekV4Config field(s) in config_overrides: {unknown}"
                )
            cfg = replace(cfg, **config_overrides)

        # Meta construction: allocate parameter metadata without backing
        # storage, then let `load_weights` place each tensor on `device`.
        with torch.device("meta"):
            model = cls(cfg)
        model.eval()

        state_dict = load_safetensors_state_dict(name_or_path, device="cpu", dtype=dtype)
        cls.load_weights(model, state_dict, target_device=device)
        del state_dict

        # Rebuild both rotary `inv_freq` tables off-meta (config-derived, not loaded).
        model.rematerialize_rotary_tables(device)
        return model

    def rematerialize_rotary_tables(self, device: torch.device | str) -> None:
        """Recompute both RoPE `inv_freq` buffers from the config on `device`.

        They are non-persistent buffers that no checkpoint carries, so meta
        construction leaves them as meta tensors.
        """
        window_table, compressed_table = build_rotary_tables(self.cfg)
        self.window_rotary_emb.inv_freq = window_table.inv_freq.to(device=device)
        self.compress_rotary_emb.inv_freq = compressed_table.inv_freq.to(device=device)
