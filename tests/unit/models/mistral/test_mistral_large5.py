"""Unit, parity, and checkpoint tests for Mistral 5 (NemoChonk)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional

from mini_infer.engine.state_cache_generator import StateCacheGenerator
from mini_infer.models import (
    REGISTRY,
    architecture_uses_state_cache,
    checkpoint_architecture,
    load_model,
)
from mini_infer.models.blocks.moe import grouped_experts
from mini_infer.models.mistral.gdp import (
    gdp_chunkwise,
    gdp_gated_group_rmsnorm,
    gdp_log_decay,
    gdp_recurrent,
)
from mini_infer.models.mistral.mistral_large5 import (
    ClampedReLU2FeedForward,
    MistralGDPAttention,
    MistralLarge5Config,
    MistralLarge5DecoderLayer,
    MistralLarge5ForCausalLM,
    MistralLarge5ForConditionalGeneration,
    MistralLatentMoE,
    MistralSparseMQAAttention,
    WideResidualConnection,
    WideResidualReadout,
    blocks_of_sublayers,
    clamped_relu2,
    map_mistral_large5_weight_name,
    parse_hybrid_layer_pattern,
)

NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)


def _tiny_cfg(
    *,
    pattern: str = "M-M*EM",
    index_topk: int | None = 8,
    index_topk_pattern: tuple[str, ...] | None = None,
    router_bias_space: str = "score",
    linear_decay_lower_bound: float | None = None,
    residual_in_fp32: bool = False,
    unemb_logits_in_fp32: bool = True,
    n_routed_experts: int = 6,
    num_experts_per_tok: int = 2,
    tie_word_embeddings: bool = False,
) -> MistralLarge5Config:
    return MistralLarge5Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        hybrid_layer_pattern=pattern,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=linear_decay_lower_bound,
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=24,
        moe_latent_size=16,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        router_bias_space=router_bias_space,
        index_topk=index_topk,
        index_n_heads=2,
        index_head_dim=16,
        index_topk_pattern=index_topk_pattern,
        residual_in_fp32=residual_in_fp32,
        unemb_logits_in_fp32=unemb_logits_in_fp32,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=tie_word_embeddings,
    )


def _sample_params(*, flash: bool = False, with_vision: bool = True) -> dict[str, Any]:
    pattern = FLASH_PATTERN if flash else NANO_PATTERN
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)
    params: dict[str, Any] = {
        "dim": 5632 if flash else 3072,
        "n_layers": len(pattern),
        "head_dim": 256,
        "hidden_dim": 22528 if flash else 12288,
        "n_heads": 32 if flash else 16,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "residual_in_fp32": flash,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {
            "topk": 2048,
            "n_heads": 8 if flash else 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "gdp": {
            "n_qk_heads": 40 if flash else 24,
            "n_v_heads": 40 if flash else 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0 if flash else None},
            "num_householder": 3,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168 if flash else 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536 if flash else 768,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit" if flash else "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
    }
    if with_vision:
        params["vision_encoder"] = {"hidden_size": 2048, "patch_size": 14}
    return params


def test_pattern_parsing_nano_and_flash() -> None:
    nano_mixers, nano_ffns = parse_hybrid_layer_pattern(NANO_PATTERN)
    assert len(nano_mixers) == 40
    assert nano_mixers.count("linear_attention") == 32
    assert nano_mixers.count("full_attention") == 8
    assert nano_ffns.count("dense") == 4
    assert nano_ffns.count("moe") == 28
    assert nano_ffns.count("none") == 8
    assert len(blocks_of_sublayers(NANO_PATTERN)) == 72

    flash_mixers, flash_ffns = parse_hybrid_layer_pattern(FLASH_PATTERN)
    assert len(flash_mixers) == 52
    assert flash_mixers.count("linear_attention") == 40
    assert flash_mixers.count("full_attention") == 12
    assert flash_ffns.count("dense") == 4
    assert flash_ffns.count("moe") == 36
    assert flash_ffns.count("none") == 12
    assert blocks_of_sublayers(FLASH_PATTERN)[:9] == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_config_from_native_params_and_registry(tmp_path: Path) -> None:
    assert REGISTRY.lookup("MistralLarge5ForCausalLM") is MistralLarge5ForCausalLM
    assert (
        REGISTRY.lookup("MistralLarge5ForConditionalGeneration")
        is MistralLarge5ForConditionalGeneration
    )

    nano_cfg = MistralLarge5Config.from_hf(_sample_params(flash=False))
    assert nano_cfg.num_hidden_layers == 40
    assert nano_cfg.router_bias_space == "score"
    assert nano_cfg.linear_decay_lower_bound is None
    assert sum(1 for s in nano_cfg.layer_specs if s.has_indexer) == 8

    flash_cfg = MistralLarge5Config.from_hf(_sample_params(flash=True))
    assert flash_cfg.num_hidden_layers == 52
    assert flash_cfg.router_bias_space == "logit"
    assert flash_cfg.linear_decay_lower_bound == pytest.approx(-20.0)
    assert flash_cfg.residual_in_fp32 is True
    assert sum(1 for s in flash_cfg.layer_specs if s.has_indexer) == 12

    # Local checkpoint directory with params.json only.
    ckpt_dir = tmp_path / "nemochonk_mm"
    ckpt_dir.mkdir()
    (ckpt_dir / "params.json").write_text(json.dumps(_sample_params(flash=False, with_vision=True)))
    assert checkpoint_architecture(str(ckpt_dir)) == "MistralLarge5ForConditionalGeneration"
    assert architecture_uses_state_cache(str(ckpt_dir)) is True

    text_dir = tmp_path / "nemochonk_text"
    text_dir.mkdir()
    (text_dir / "params.json").write_text(json.dumps(_sample_params(flash=True, with_vision=False)))
    assert checkpoint_architecture(str(text_dir)) == "MistralLarge5ForCausalLM"


def test_gdp_chunkwise_matches_recurrent() -> None:
    torch.manual_seed(7)
    batch, seq_len, heads, dim_k, dim_v, num_hh = 2, 37, 4, 16, 8, 3
    q = functional.normalize(torch.randn(batch, seq_len, heads, dim_k), dim=-1) * (dim_k**-0.5)
    k = functional.normalize(torch.randn(batch, seq_len, heads, num_hh, dim_k), dim=-1)
    v = torch.randn(batch, seq_len, heads, num_hh, dim_v)
    a_log = torch.randn(heads) * 0.5
    dt_bias = torch.randn(heads) * 0.2
    decay_raw = torch.randn(batch, seq_len, heads)
    g = gdp_log_decay(decay_raw, a_log, dt_bias, lower_bound=-20.0)
    beta = torch.sigmoid(torch.randn(batch, seq_len, heads, num_hh))
    init_state = torch.randn(batch, heads, dim_k, dim_v) * 0.1

    out_rec, state_rec = gdp_recurrent(q, k, v, g, beta, initial_state=init_state)
    out_chk, state_chk = gdp_chunkwise(q, k, v, g, beta, initial_state=init_state, chunk_size=16)
    torch.testing.assert_close(out_chk, out_rec, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state_chk, state_rec, rtol=1e-4, atol=1e-4)

    # Single-token decode step must match feeding one token at a time.
    out_s1, state_s1 = gdp_recurrent(
        q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1], initial_state=init_state
    )
    torch.testing.assert_close(out_s1, out_rec[:, :1], rtol=1e-5, atol=1e-5)
    out_s2, state_s2 = gdp_recurrent(
        q[:, 1:2], k[:, 1:2], v[:, 1:2], g[:, 1:2], beta[:, 1:2], initial_state=state_s1
    )
    torch.testing.assert_close(out_s2, out_rec[:, 1:2], rtol=1e-5, atol=1e-5)
    assert state_s2.dtype == torch.float32


def test_clamped_relu2_and_gated_group_rmsnorm_and_wide_residual() -> None:
    x = torch.tensor([-50.0, -1.0, 0.0, 2.5, 100.0], dtype=torch.float32)
    y = clamped_relu2(x, 16.0)
    expected = functional.relu(16.0 * torch.tanh(x / 16.0)).square()
    torch.testing.assert_close(y, expected)
    assert y[0].item() == 0.0
    assert y[-1].item() == pytest.approx(256.0, rel=1e-4)

    # Mamba-2 gated group RMSNorm (`norm_before_gate=False`).
    torch.manual_seed(3)
    h = torch.randn(2, 5, 32)
    gate = torch.randn(2, 5, 32)
    w = torch.randn(32)
    got_norm = gdp_gated_group_rmsnorm(h, gate, w, group_size=8, eps=1e-5)
    gated = (h * functional.silu(gate)).view(2, 5, 4, 8)
    ref_norm = (gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + 1e-5)).view(2, 5, 32) * w
    torch.testing.assert_close(got_norm, ref_norm)

    # Wide residual read and write formulas.
    conn = WideResidualConnection(num_residuals=3, max_forget=0.1)
    readout = WideResidualReadout(num_residuals=3)
    with torch.no_grad():
        conn.read_logit.copy_(torch.tensor([0.1, -0.2, 0.5]))
        conn.write_logit.copy_(torch.tensor([-0.3, 0.4, 0.2]))
        conn.retention_logit.copy_(torch.tensor([1.0, 2.0, -1.0]))
        readout.read_logit.copy_(torch.tensor([0.3, 0.0, -0.4]))
    streams = torch.randn(2, 4, 3 * 16)
    update = torch.randn(2, 4, 16)
    written = conn.write(streams, update)
    s_unflat = streams.reshape(2, 4, 3, 16)
    ret = (1.0 - 0.1 * torch.sigmoid(-conn.retention_logit)).view(1, 1, 3, 1)
    w_scale = (2.0 * torch.sigmoid(conn.write_logit)).view(1, 1, 3, 1)
    ref_written = (s_unflat * ret + update.unsqueeze(-2) * w_scale).flatten(-2)
    torch.testing.assert_close(written, ref_written)
    ref_read = (
        written.reshape(2, 4, 3, 16) * torch.sigmoid(readout.read_logit).view(1, 1, 3, 1)
    ).sum(dim=-2)
    torch.testing.assert_close(readout.read(written), ref_read)


def test_shortcut_latent_moe_and_tpu_static_dispatch_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    for bias_space in ("score", "logit"):
        cfg = _tiny_cfg(router_bias_space=bias_space, n_routed_experts=8, num_experts_per_tok=2)
        moe = MistralLatentMoE(cfg).eval()
        with torch.no_grad():
            assert moe.router_biases is not None
            moe.router_biases.normal_(std=0.5)

        ffn_in = torch.randn(2, 3, cfg.hidden_size)
        shortcut_in = torch.randn(2, 3, cfg.hidden_size)

        # Verify shortcut routing separates ffn_in (shared) from shortcut_in (routed).
        out_a = moe(ffn_in, shortcut_in)
        out_b = moe(ffn_in * 0.0, shortcut_in)
        diff_shared = moe.shared_experts(ffn_in) - moe.shared_experts(ffn_in * 0.0)
        torch.testing.assert_close(out_a - out_b, diff_shared, rtol=1e-5, atol=1e-5)

        # Compare CPU gathered, CPU looped, TPU gather (T*K <= E), and TPU einsum (T*K > E).
        flat_ffn_small = torch.randn(2, cfg.hidden_size)  # 2*2=4 <= 8 -> TPU gather branch
        flat_sc_small = torch.randn(2, cfg.hidden_size)
        flat_ffn_big = torch.randn(6, cfg.hidden_size)  # 6*2=12 > 8 -> TPU einsum branch
        flat_sc_big = torch.randn(6, cfg.hidden_size)

        with torch.inference_mode():
            ref_small = moe(flat_ffn_small, flat_sc_small)
            ref_big = moe(flat_ffn_big, flat_sc_big)
            # Force CPU looped reference explicitly.
            ids_big, w_big = moe.route(flat_sc_big)
            looped_routed = moe._looped(moe.routed_expert_down_proj(flat_sc_big), ids_big, w_big)
            looped_big = moe.routed_expert_up_proj(
                moe.routed_expert_norm(looped_routed)
            ) + moe.shared_experts(flat_ffn_big)
            torch.testing.assert_close(ref_big, looped_big, rtol=1e-5, atol=1e-5)

        monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
        with torch.inference_mode():
            tpu_small = moe(flat_ffn_small, flat_sc_small)
            tpu_big = moe(flat_ffn_big, flat_sc_big)
        monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: False)

        torch.testing.assert_close(tpu_small, ref_small, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tpu_big, ref_big, rtol=1e-5, atol=1e-5)


def test_sparse_mqa_dense_and_sparse_and_shared_modes() -> None:
    torch.manual_seed(19)
    # 1. When seq_len <= index_topk, sparse MQA equals dense MQA bit for bit.
    cfg_sparse = _tiny_cfg(pattern="M*E", index_topk=16)
    cfg_dense = _tiny_cfg(pattern="M*E", index_topk=None)
    m_sparse = MistralLarge5ForCausalLM(cfg_sparse).eval()
    m_dense = MistralLarge5ForCausalLM(cfg_dense).eval()
    # Copy all non-indexer weights into dense model.
    dense_sd = {k: v for k, v in m_sparse.state_dict().items() if ".indexer." not in k}
    m_dense.load_state_dict(dense_sd)
    ids = torch.randint(0, cfg_sparse.vocab_size, (1, 10))
    with torch.inference_mode():
        torch.testing.assert_close(m_sparse(ids), m_dense(ids), rtol=1e-5, atol=1e-5)

    # 2. When seq_len > index_topk, prefill + step decode + ragged decode all agree,
    #    including with shared DSA indexer ("F" -> "S").
    cfg_shared = _tiny_cfg(
        pattern="M-*E*E",
        index_topk=4,
        index_topk_pattern=("D", "F", "S"),
        router_bias_space="logit",
        linear_decay_lower_bound=-20.0,
        residual_in_fp32=True,
    )
    model = MistralLarge5ForCausalLM(cfg_shared).eval()
    tokens = torch.randint(0, cfg_shared.vocab_size, (1, 12))

    with torch.inference_mode():
        stateless = model(tokens)

        cache_prefill = model.build_state_cache(max_seq_len=32, batch_size=1)
        prefill_out = model.forward_prefill_with_cache(tokens, state_cache=cache_prefill)
        torch.testing.assert_close(prefill_out, stateless, rtol=1e-4, atol=1e-4)

        # Prefill 7 tokens, then decode 5 tokens one by one (crossing index_topk=4).
        cache_step = model.build_state_cache(max_seq_len=32, batch_size=1)
        out_head = model.forward_prefill_with_cache(tokens[:, :7], state_cache=cache_step)
        cache_step.advance_start_pos(7)
        step_outs = [out_head]
        for pos in range(7, 12):
            step_outs.append(
                model.forward_decode_with_cache(
                    tokens[:, pos : pos + 1], start_pos=pos, state_cache=cache_step
                )
            )
        combined = torch.cat(step_outs, dim=1)
        torch.testing.assert_close(combined, stateless, rtol=1e-4, atol=1e-4)


def test_weight_loading_native_consolidated_with_mxfp4_experts(tmp_path: Path) -> None:
    torch.manual_seed(29)
    # Minimal pattern covering standalone GDP, standalone dense FFN, fused DSA + shortcut MoE,
    # and fused GDP + shortcut MoE.
    pattern = "M-*EMEM"
    cfg = _tiny_cfg(pattern=pattern, n_routed_experts=4, num_experts_per_tok=2)
    # MXFP4 requires in_dim divisible by 32 for block_size=32.
    cfg.moe_latent_size = 32
    cfg.moe_intermediate_size = 32
    ref_model = MistralLarge5ForCausalLM(cfg).eval()

    # Build a synthetic native consolidated checkpoint state dict from `ref_model`.
    sublayer_blocks = blocks_of_sublayers(pattern)
    # Map block index -> (mixer sublayer idx, ffn sublayer idx)
    mixer_sub: dict[int, int] = {}
    ffn_sub: dict[int, int] = {}
    for sub_idx, ch in enumerate(pattern):
        blk = sublayer_blocks[sub_idx]
        if ch in ("M", "*"):
            mixer_sub[blk] = sub_idx
        else:
            ffn_sub[blk] = sub_idx

    native_sd: dict[str, torch.Tensor] = {}
    native_sd["mm_embeddings.tok_embeddings.weight"] = ref_model.model.embed_tokens.weight.clone()
    native_sd["norm.weight"] = ref_model.model.norm.weight.clone()
    native_sd["output.weight"] = ref_model.lm_head.weight.clone()
    native_sd["wide_residual_readout.read_logit"] = (
        ref_model.model.wide_residual_readout.read_logit.clone()
    )
    # Extra vision / MTP / qscale keys that must be ignored cleanly.
    native_sd["vision_encoder.patch_conv.weight"] = torch.zeros(4, 3, 2, 2)
    native_sd["mtp_norm.weight"] = torch.ones(cfg.hidden_size)

    for blk_idx, raw_layer in enumerate(ref_model.model.layers):
        assert isinstance(raw_layer, MistralLarge5DecoderLayer)
        layer = raw_layer
        m_sub = mixer_sub[blk_idx]
        native_sd[f"layers.{m_sub}.attention_norm.weight"] = layer.input_layernorm.weight.clone()
        native_sd[f"layers.{m_sub}.attention_connection.reader.read_logit"] = (
            layer.attention_wide_residual.read_logit.clone()
        )
        native_sd[f"layers.{m_sub}.attention_connection.writer.write_logit"] = (
            layer.attention_wide_residual.write_logit.clone()
        )
        native_sd[f"layers.{m_sub}.attention_connection.writer.discount.retention_logit"] = (
            layer.attention_wide_residual.retention_logit.clone()
        )
        attn = layer.self_attn
        native_sd[f"layers.{m_sub}.attention.wo.weight"] = attn.o_proj.weight.clone()
        native_sd[f"layers.{m_sub}.attention.wq.qscale_weight"] = torch.ones(1)

        if isinstance(attn, MistralGDPAttention):
            wq, wk, wv, wo_gate = torch.split(
                attn.wqkv_gate.weight,
                [cfg.gdp_q_dim, cfg.gdp_k_dim, cfg.gdp_v_dim, cfg.gdp_output_dim],
                dim=0,
            )
            w_decay, w_beta = torch.split(
                attn.w_decay_beta.weight,
                [
                    cfg.linear_num_value_heads,
                    cfg.linear_num_value_heads * cfg.linear_num_householder,
                ],
                dim=0,
            )
            native_sd[f"layers.{m_sub}.attention.wq.weight"] = wq.clone()
            native_sd[f"layers.{m_sub}.attention.wk.weight"] = wk.clone()
            native_sd[f"layers.{m_sub}.attention.wv.weight"] = wv.clone()
            native_sd[f"layers.{m_sub}.attention.wo_gate.weight"] = wo_gate.clone()
            native_sd[f"layers.{m_sub}.attention.w_decay.weight"] = w_decay.clone()
            native_sd[f"layers.{m_sub}.attention.w_beta.weight"] = w_beta.clone()
            native_sd[f"layers.{m_sub}.attention.decay.A_log"] = attn.A_log.clone()
            native_sd[f"layers.{m_sub}.attention.decay.dt_bias"] = attn.dt_bias.clone()
            native_sd[f"layers.{m_sub}.attention.o_norm.weight"] = attn.o_norm.weight.clone()
            q_c, k_c, v_c = torch.split(
                attn.conv1d.weight, [cfg.gdp_q_dim, cfg.gdp_k_dim, cfg.gdp_v_dim], dim=0
            )
            native_sd[f"layers.{m_sub}.attention.q_conv1d.weight"] = q_c.unsqueeze(1).clone()
            native_sd[f"layers.{m_sub}.attention.k_conv1d.weight"] = k_c.unsqueeze(1).clone()
            native_sd[f"layers.{m_sub}.attention.v_conv1d.weight"] = v_c.unsqueeze(1).clone()
        else:
            assert isinstance(attn, MistralSparseMQAAttention)
            wq, wk, wv = torch.split(
                attn.qkv_proj.weight, [attn.q_dim, attn.k_dim, attn.v_dim], dim=0
            )
            native_sd[f"layers.{m_sub}.attention.wq.weight"] = wq.clone()
            native_sd[f"layers.{m_sub}.attention.wk.weight"] = wk.clone()
            native_sd[f"layers.{m_sub}.attention.wv.weight"] = wv.clone()
            if attn.indexer is not None:
                idxr = attn.indexer
                idx_wk, idx_w = torch.split(
                    idxr.wk_weights_proj.weight,
                    [cfg.index_head_dim, cfg.index_n_heads],
                    dim=0,
                )
                native_sd[f"layers.{m_sub}.attention.indexer.q_input_norm.weight"] = (
                    idxr.q_input_norm.weight.clone()
                )
                native_sd[f"layers.{m_sub}.attention.indexer.q_input_norm.bias"] = (
                    idxr.q_input_norm.bias.clone()
                )
                native_sd[f"layers.{m_sub}.attention.indexer.wq_b.weight"] = (
                    idxr.wq_b.weight.clone()
                )
                native_sd[f"layers.{m_sub}.attention.indexer.wk.weight"] = idx_wk.clone()
                native_sd[f"layers.{m_sub}.attention.indexer.k_norm.weight"] = (
                    idxr.k_norm.weight.clone()
                )
                native_sd[f"layers.{m_sub}.attention.indexer.k_norm.bias"] = (
                    idxr.k_norm.bias.clone()
                )
                native_sd[f"layers.{m_sub}.attention.indexer.weights_proj.weight"] = idx_w.clone()

        if layer.mlp is not None:
            # Dense FFN lives on its own sublayer. Shortcut MoE lives on the mixer sublayer.
            f_sub = m_sub if layer.spec.is_moe else ffn_sub[blk_idx]
            assert layer.post_attention_layernorm is not None
            assert layer.ffn_wide_residual is not None
            native_sd[f"layers.{f_sub}.ffn_norm.weight"] = (
                layer.post_attention_layernorm.weight.clone()
            )
            native_sd[f"layers.{f_sub}.ffn_connection.reader.read_logit"] = (
                layer.ffn_wide_residual.read_logit.clone()
            )
            native_sd[f"layers.{f_sub}.ffn_connection.writer.write_logit"] = (
                layer.ffn_wide_residual.write_logit.clone()
            )
            native_sd[f"layers.{f_sub}.ffn_connection.writer.discount.retention_logit"] = (
                layer.ffn_wide_residual.retention_logit.clone()
            )
            if isinstance(layer.mlp, MistralLatentMoE):
                moe = layer.mlp
                native_sd[f"layers.{f_sub}.shortcut_moe_pre_norm.weight"] = (
                    moe.shortcut_norm.weight.clone()
                )
                native_sd[f"layers.{f_sub}.shortcut_moe_reader.read_logit"] = (
                    moe.shortcut_wide_residual.read_logit.clone()
                )
                native_sd[f"layers.{f_sub}.gate.weight"] = moe.gate.weight.clone()
                assert moe.router_biases is not None
                native_sd[f"layers.{f_sub}.router_biases"] = moe.router_biases.clone()
                native_sd[f"layers.{f_sub}.routed_expert_down_proj.weight"] = (
                    moe.routed_expert_down_proj.weight.clone()
                )
                native_sd[f"layers.{f_sub}.routed_expert_norm.weight"] = (
                    moe.routed_expert_norm.weight.clone()
                )
                native_sd[f"layers.{f_sub}.routed_expert_up_proj.weight"] = (
                    moe.routed_expert_up_proj.weight.clone()
                )
                native_sd[f"layers.{f_sub}.shared_experts.w1.weight"] = (
                    moe.shared_experts.w1.weight.clone()
                )
                native_sd[f"layers.{f_sub}.shared_experts.w2.weight"] = (
                    moe.shared_experts.w2.weight.clone()
                )
                # Pack experts as MXFP4 (1.0 -> E2M1 nibble 0x2, byte 0x22, scale 127 = 2^0).
                for e in range(cfg.n_routed_experts):
                    with torch.no_grad():
                        moe.experts_w1[e].fill_(1.0)
                        moe.experts_w2[e].fill_(0.5)
                    # E2M1 code 2 = 1.0 (0x22), code 1 = 0.5 (0x11), E8M0 127 = 2^0.
                    native_sd[f"layers.{f_sub}.experts.{e}.w1.weight"] = torch.full(
                        (cfg.moe_intermediate_size, cfg.moe_latent_size // 2),
                        0x22,
                        dtype=torch.uint8,
                    )
                    native_sd[f"layers.{f_sub}.experts.{e}.w1.weight_scale"] = torch.full(
                        (cfg.moe_intermediate_size, cfg.moe_latent_size // 32),
                        127,
                        dtype=torch.uint8,
                    )
                    native_sd[f"layers.{f_sub}.experts.{e}.w2.weight"] = torch.full(
                        (cfg.moe_latent_size, cfg.moe_intermediate_size // 2),
                        0x11,
                        dtype=torch.uint8,
                    )
                    native_sd[f"layers.{f_sub}.experts.{e}.w2.weight_scale"] = torch.full(
                        (cfg.moe_latent_size, cfg.moe_intermediate_size // 32),
                        127,
                        dtype=torch.uint8,
                    )
            else:
                assert isinstance(layer.mlp, ClampedReLU2FeedForward)
                native_sd[f"layers.{f_sub}.ffn.ffn.w1.weight"] = layer.mlp.w1.weight.clone()
                native_sd[f"layers.{f_sub}.ffn.ffn.w2.weight"] = layer.mlp.w2.weight.clone()

    # Save as a local consolidated Mistral checkpoint (params.json + safetensors index).
    ckpt_dir = tmp_path / "ml5_ckpt"
    ckpt_dir.mkdir()
    params = {
        "dim": cfg.hidden_size,
        "n_layers": len(pattern),
        "head_dim": cfg.head_dim,
        "hidden_dim": cfg.intermediate_size,
        "n_heads": cfg.num_attention_heads,
        "n_kv_heads": cfg.num_key_value_heads,
        "norm_eps": cfg.rms_norm_eps,
        "vocab_size": cfg.vocab_size,
        "tied_embeddings": cfg.tie_word_embeddings,
        "max_position_embeddings": cfg.max_position_embeddings,
        "nope": "nope",
        "residual_in_fp32": cfg.residual_in_fp32,
        "unemb_logits_in_fp32": cfg.unemb_logits_in_fp32,
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": cfg.activation_tanh_clamp_scale,
        "dsa": {
            "topk": cfg.index_topk,
            "n_heads": cfg.index_n_heads,
            "head_dim": cfg.index_head_dim,
            "norm_eps": cfg.indexer_norm_eps,
            "sharing": ",".join("full" if ch == "*" else "off" for ch in pattern),
        },
        "gdp": {
            "n_qk_heads": cfg.linear_num_key_heads,
            "n_v_heads": cfg.linear_num_value_heads,
            "qk_head_dim": cfg.linear_key_head_dim,
            "v_head_dim": cfg.linear_value_head_dim,
            "conv_kernel_size": cfg.linear_conv_kernel_dim,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": cfg.linear_decay_lower_bound},
            "num_householder": cfg.linear_num_householder,
        },
        "moe": {
            "num_experts": cfg.n_routed_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "routed_scale": cfg.routed_scaling_factor,
            "expert_hidden_dim": cfg.moe_intermediate_size,
            "num_shared_experts": cfg.n_shared_experts,
            "expert_latent_dim": cfg.moe_latent_size,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": cfg.router_bias_space,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": cfg.num_residual_streams,
                "retention": {"init": 0.999, "max_forget": cfg.wide_residual_max_forget},
            }
        },
        "vision_encoder": {"hidden_size": 32},
    }
    (ckpt_dir / "params.json").write_text(json.dumps(params))
    shard_name = "consolidated-00001-of-00001.safetensors"
    save_file(native_sd, str(ckpt_dir / shard_name))
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in native_sd}})
    )

    loaded = load_model(str(ckpt_dir), dtype=torch.float32, device="cpu")
    assert isinstance(loaded, MistralLarge5ForConditionalGeneration)

    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.inference_mode():
        torch.testing.assert_close(loaded(ids), ref_model(ids), rtol=1e-5, atol=1e-5)

    # Also verify direct weight-name mapping on representative keys.
    assert (
        map_mistral_large5_weight_name("mtp_layers.0.attention.wq.weight", sublayer_blocks) is None
    )
    assert (
        map_mistral_large5_weight_name("layers.0.attention.wq.qscale_weight", sublayer_blocks)
        is None
    )
    assert (
        map_mistral_large5_weight_name("layers.0.attention.decay.A_log", sublayer_blocks)
        == "model.layers.0.self_attn.A_log"
    )
    assert (
        map_mistral_large5_weight_name("image_tokens_fake_quantizer.scale", sublayer_blocks) is None
    )
    assert map_mistral_large5_weight_name("vision_tower.patch_conv.weight", sublayer_blocks) is None
    assert (
        map_mistral_large5_weight_name(
            "language_model.model.layers.0.self_attn.o_proj.weight", sublayer_blocks
        )
        == "model.layers.0.self_attn.o_proj.weight"
    )

    # Also verify streaming `from_checkpoint` and `StateCacheGenerator.from_pretrained`
    # on a native `params.json` + `tekken.json` directory (with no `config.json`).
    tekken_vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")} for i in range(256)
    ]
    tekken_payload = {
        "config": {
            "pattern": r"\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+",
            "default_num_special_tokens": 8,
            "default_vocab_size": 264,
        },
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": True},
            {"rank": 1, "token_str": "<s>", "is_control": True},
            {"rank": 2, "token_str": "</s>", "is_control": True},
            {"rank": 3, "token_str": "[INST]", "is_control": True},
            {"rank": 4, "token_str": "[/INST]", "is_control": True},
        ],
        "vocab": tekken_vocab,
    }
    params["vocab_size"] = 264
    native_sd["mm_embeddings.tok_embeddings.weight"] = torch.randn(264, cfg.hidden_size)
    native_sd["output.weight"] = torch.randn(264, cfg.hidden_size)
    (ckpt_dir / "params.json").write_text(json.dumps(params))
    (ckpt_dir / "tekken.json").write_text(json.dumps(tekken_payload))
    save_file(native_sd, str(ckpt_dir / shard_name))

    streamed_bf16 = MistralLarge5ForConditionalGeneration.from_checkpoint(
        str(ckpt_dir), device="cpu", dtype=torch.bfloat16
    )
    assert streamed_bf16.model.embed_tokens.weight.dtype == torch.bfloat16
    # Explicit FP32 parameters must stay FP32 after `.to(dtype=torch.bfloat16)`.
    assert streamed_bf16.model.wide_residual_readout.read_logit.dtype == torch.float32
    first_blk = streamed_bf16.model.layers[0]
    assert isinstance(first_blk, MistralLarge5DecoderLayer)
    assert first_blk.attention_wide_residual.retention_logit.dtype == torch.float32
    assert isinstance(first_blk.self_attn, MistralGDPAttention)
    assert first_blk.self_attn.A_log.dtype == torch.float32
    assert first_blk.self_attn.dt_bias.dtype == torch.float32
    moe_blk = streamed_bf16.model.layers[2]
    assert isinstance(moe_blk, MistralLarge5DecoderLayer)
    assert isinstance(moe_blk.mlp, MistralLatentMoE)
    assert moe_blk.mlp.router_biases is not None
    assert moe_blk.mlp.router_biases.dtype == torch.float32

    gen = StateCacheGenerator.from_pretrained(str(ckpt_dir), device="cpu", dtype=torch.bfloat16)
    encoded = gen.tokenizer.encode("Hi")
    assert encoded[0] == 1  # Tekken BOS id (`<s>`)
    assert all(t >= 8 for t in encoded[1:])
    generated = gen.generate_ids([1, 80, 113], max_new_tokens=3)
    assert len(generated) == 3


def test_bf16_wide_residual_retention_and_routing_and_config_guards() -> None:
    # 1. BF16 wide-residual write must accumulate `x * retention + update * write` in FP32
    #    before rounding once to BF16, matching vLLM's Triton kernel rather than rounding
    #    `retention ~= 0.999` to `1.0` in BF16 first.
    conn = WideResidualConnection(num_residuals=3, max_forget=0.1).to(dtype=torch.bfloat16)
    assert conn.retention_logit.dtype == torch.float32
    assert conn.write_logit.dtype == torch.float32
    streams = torch.full((1, 2, 3 * 16), 16.0, dtype=torch.bfloat16)
    small_update = torch.full((1, 2, 16), -0.05, dtype=torch.bfloat16)
    written_bf16 = conn.write(streams, small_update)
    # In FP32: 16.0 * ~0.999 + (-0.05) * 1.0 ~= 15.934 -> rounds to BF16 15.9375 (not 16.0).
    assert float(written_bf16.float().mean().item()) == pytest.approx(15.9375)

    # 2. Softmax routing must honor `router_bias_space="logit"` vs `"score"`.
    cfg_logit = _tiny_cfg(router_bias_space="logit", n_routed_experts=4, num_experts_per_tok=2)
    cfg_logit.scoring_func = "softmax"
    cfg_score = _tiny_cfg(router_bias_space="score", n_routed_experts=4, num_experts_per_tok=2)
    cfg_score.scoring_func = "softmax"
    moe_logit = MistralLatentMoE(cfg_logit).eval()
    moe_score = MistralLatentMoE(cfg_score).eval()
    with torch.no_grad():
        moe_logit.gate.weight.zero_()
        moe_logit.gate.weight[0, 0] = 4.0
        moe_logit.gate.weight[1, 0] = 3.9
        moe_logit.gate.weight[2, 0] = 0.0
        moe_score.gate.weight.copy_(moe_logit.gate.weight)
        assert moe_logit.router_biases is not None
        assert moe_score.router_biases is not None
        bias = torch.tensor([0.0, 0.0, 0.6, 0.0], dtype=torch.float32)
        moe_logit.router_biases.copy_(bias)
        moe_score.router_biases.copy_(bias)
    x = torch.zeros(1, cfg_logit.hidden_size)
    x[0, 0] = 1.0
    ids_logit, _ = moe_logit.route(x)
    ids_score, _ = moe_score.route(x)
    # In logit space, 0.0 + 0.6 = 0.6 < 3.9, so top-2 stays {0, 1}.
    # In score space, softmax([4.0, 3.9, 0.0, 0.0])[2] + 0.6 > 0.5, promoting expert 2.
    assert set(ids_logit[0].tolist()) == {0, 1}
    assert 2 in set(ids_score[0].tolist())

    # 3. `can_capture_decode` returns True on TPU and False on CPU when MoE is present.
    model = MistralLarge5ForCausalLM(cfg_logit)
    assert model.can_capture_decode("tpu") is True
    assert model.can_capture_decode("cpu") is False

    # 4. Config validation catches unequal GDP head counts and S-before-F indexer patterns.
    with pytest.raises(ValueError, match="linear_num_key_heads == linear_num_value_heads"):
        MistralLarge5Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            hybrid_layer_pattern="M-M*EM",
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=16,
            linear_value_head_dim=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=24,
            moe_latent_size=16,
        )
    with pytest.raises(ValueError, match="before any 'F' block"):
        _tiny_cfg(pattern="M-*E*E", index_topk=4, index_topk_pattern=("D", "S", "F"))
