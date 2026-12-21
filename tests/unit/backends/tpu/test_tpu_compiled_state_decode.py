"""Tests for `TpuCompiledStateDecode` across StateCache hybrid model families."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.tpu_compiled_state_decode import (
    TpuCompiledStateDecode,
    supports_tpu_compiled_state_decode,
)


def _assert_state_decode_matches_eager(
    model: Any,
    *,
    vocab_size: int,
    batch_size: int = 2,
    max_seq_len: int = 32,
    steps: int = 6,
) -> None:
    """Verify `TpuCompiledStateDecode` (host tensors + DeviceTokens) matches eager ragged decode."""
    model.eval()
    cache_ref = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=batch_size, device="cpu", dtype=torch.float32
    )
    cache_tpu = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=batch_size, device="cpu", dtype=torch.float32
    )
    cache_async = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=batch_size, device="cpu", dtype=torch.float32
    )

    # Prefill unequal prompt lengths into each row to exercise ragged positions.
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8]]
    for row, p_ids in enumerate(prompts):
        for cache in (cache_ref, cache_tpu, cache_async):
            tmp = model.build_state_cache(
                max_seq_len=max_seq_len, batch_size=1, device="cpu", dtype=torch.float32
            )
            with torch.inference_mode():
                model.forward_prefill_with_cache(
                    torch.tensor([p_ids], dtype=torch.long), state_cache=tmp
                )
            cache.copy_row_from(tmp, src_row=0, dst_row=row)

    runner_sync = TpuCompiledStateDecode(
        model,
        cache_tpu,
        batch_size=batch_size,
        device="cpu",
        compile_backend=None,
        validate_device=False,
    )
    runner_async = TpuCompiledStateDecode(
        model,
        cache_async,
        batch_size=batch_size,
        device="cpu",
        compile_backend=None,
        validate_device=False,
    )

    positions = torch.tensor([len(p) for p in prompts], dtype=torch.long)
    tok_ids = torch.tensor([[9], [11]], dtype=torch.long)
    dev_tokens = DeviceTokens(tok_ids[:, 0].clone(), tuple(range(batch_size)))

    for _step in range(steps):
        with torch.inference_mode():
            ref = model.forward_decode_with_cache_ragged(
                tok_ids, positions=positions, state_cache=cache_ref
            )
        got_sync = runner_sync.replay(tok_ids, positions, non_blocking=False)
        got_async = runner_async.replay(dev_tokens, positions, non_blocking=False)
        torch.testing.assert_close(got_sync, ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_async, ref, rtol=1e-4, atol=1e-4)

        next_tok = torch.argmax(ref[:, -1, :], dim=-1)
        tok_ids = next_tok.unsqueeze(1)
        dev_tokens = DeviceTokens(torch.argmax(got_async[:, -1, :], dim=-1), (0, 1))
        positions = positions + 1


def test_tpu_compiled_state_decode_qwen35_hybrid() -> None:
    """Tiny Qwen3.5 (GDN linear + full attention) matches eager through TpuCompiledStateDecode."""
    from mini_infer.models.qwen.qwen3_5 import Qwen35Config, Qwen35ForConditionalGeneration

    torch.manual_seed(11)
    cfg = Qwen35Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        tie_word_embeddings=True,
        max_position_embeddings=64,
    )
    model = Qwen35ForConditionalGeneration(cfg)
    assert not supports_tpu_compiled_state_decode(model, "cpu")
    assert supports_tpu_compiled_state_decode(model, "tpu")
    _assert_state_decode_matches_eager(model, vocab_size=cfg.vocab_size)


def test_tpu_compiled_state_decode_nemotron_h_with_static_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny Nemotron-H (Mamba2 + static TPU MoE + attention) matches eager."""
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs
    from mini_infer.models.nemotron_h.nemotron_h import NemotronHConfig, NemotronHForCausalLM

    torch.manual_seed(17)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        layer_types=("mamba", "moe", "attention"),
        norm_eps=1e-5,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_bias=False,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=2,
        conv_kernel=4,
        use_conv_bias=True,
        use_bias=False,
        chunk_size=4,
        time_step_limit=(0.0, float("inf")),
        intermediate_size=64,
        mlp_bias=False,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        moe_latent_size=None,
    )
    model = NemotronHForCausalLM(cfg)
    assert supports_tpu_compiled_state_decode(model, "tpu")
    monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
    prepare_tpu_moe_packs(model)
    _assert_state_decode_matches_eager(model, vocab_size=cfg.vocab_size)


def test_tpu_compiled_state_decode_deepseek_v4_with_static_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny DeepSeek-V4 (SWA + HCA + CSA + static TPU MoE) matches eager."""
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs
    from mini_infer.models.deepseek_v4.deepseek_v4 import (
        DeepseekV4Config,
        DeepseekV4ForCausalLM,
    )

    torch.manual_seed(23)
    cfg = DeepseekV4Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        q_lora_rank=16,
        kv_head_dim=16,
        rope_head_dim=8,
        o_num_groups=2,
        o_lora_rank=16,
        window_size=6,
        compress_ratios=(0, 4, 4),
        index_num_heads=2,
        index_head_dim=8,
        index_top_k=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        use_moe_ffn=True,
        moe_intermediate_size=16,
        num_routed_experts=4,
        num_activated_experts=2,
        num_hash_routed_layers=1,
        n_shared_experts=1,
    )
    model = DeepseekV4ForCausalLM(cfg)
    assert supports_tpu_compiled_state_decode(model, "tpu")
    monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
    prepare_tpu_moe_packs(model)
    _assert_state_decode_matches_eager(model, vocab_size=cfg.vocab_size)


def test_tpu_compiled_state_decode_kimi_linear_with_static_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny Kimi Linear (KDA + static MLA + static TPU MoE) matches eager."""
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs
    from mini_infer.models.kimi_linear.kimi_linear import (
        KimiLinearConfig,
        KimiLinearForCausalLM,
    )

    torch.manual_seed(29)
    cfg = KimiLinearConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        kda_num_heads=4,
        kda_head_dim=8,
        kda_conv_kernel_size=4,
        kda_layers=(1,),
        full_attn_layers=(2,),
        intermediate_size=64,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_token=2,
        num_shared_experts=1,
        routed_scaling_factor=1.0,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_expert_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    model = KimiLinearForCausalLM(cfg)
    assert supports_tpu_compiled_state_decode(model, "tpu")
    monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
    prepare_tpu_moe_packs(model)
    _assert_state_decode_matches_eager(model, vocab_size=cfg.vocab_size)


def test_tpu_compiled_state_decode_mistral_large5_with_static_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny Mistral 5 (GDP-3 + Sparse MQA + Shortcut Latent MoE) matches eager."""
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.mistral.mistral_large5 import (
        MistralLarge5Config,
        MistralLarge5ForCausalLM,
    )

    monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)

    # Nano-style: score bias, unbounded decay, sparse DSA active (max_seq_len=32 > index_topk=4).
    torch.manual_seed(31)
    nano_cfg = MistralLarge5Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        hybrid_layer_pattern="M-M*EM",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=None,
        n_routed_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        moe_latent_size=16,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        router_bias_space="score",
        index_topk=4,
        index_n_heads=2,
        index_head_dim=16,
        residual_in_fp32=False,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=True,
    )
    nano_model = MistralLarge5ForCausalLM(nano_cfg)
    assert supports_tpu_compiled_state_decode(nano_model, "tpu")
    _assert_state_decode_matches_eager(nano_model, vocab_size=nano_cfg.vocab_size)

    # Flash-style: logit bias, decay clamp -20, fp32 residual, shared DSA indexer F + S.
    torch.manual_seed(37)
    flash_cfg = MistralLarge5Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        hybrid_layer_pattern="M-*E*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=-20.0,
        n_routed_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        moe_latent_size=16,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        router_bias_space="logit",
        index_topk=4,
        index_n_heads=2,
        index_head_dim=16,
        index_topk_pattern=("D", "F", "S"),
        residual_in_fp32=True,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=True,
    )
    flash_model = MistralLarge5ForCausalLM(flash_cfg)
    assert supports_tpu_compiled_state_decode(flash_model, "tpu")
    _assert_state_decode_matches_eager(flash_model, vocab_size=flash_cfg.vocab_size)


def test_state_cache_scheduler_validates_tpu_compile_preconditions() -> None:
    """`StateCacheContinuousScheduler(tpu_compile=True)` rejects non-TPU devices."""
    from mini_infer.engine.state_cache_generator import StateCacheGenerator
    from mini_infer.models.qwen.qwen3_5 import Qwen35Config, Qwen35ForConditionalGeneration
    from mini_infer.scheduler.state_cache_continuous_scheduler import (
        StateCacheContinuousScheduler,
    )

    cfg = Qwen35Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        tie_word_embeddings=True,
        max_position_embeddings=64,
    )
    gen = StateCacheGenerator(Qwen35ForConditionalGeneration(cfg), device="cpu")
    with pytest.raises(ValueError, match="tpu_compile=True needs a TPU device"):
        StateCacheContinuousScheduler(gen, tpu_compile=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        StateCacheContinuousScheduler(gen, cuda_graph=True, tpu_compile=True)
