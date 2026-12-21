"""CPU unit tests for block-aligned hybrid `StatePrefixCache` across state-cache families."""

from __future__ import annotations

import pytest
import torch

from mini_infer.cache.state_prefix_cache import StatePrefixCache
from mini_infer.engine.state_cache_generator import prefill_with_prefix_cache
from mini_infer.models.deepseek_v4.deepseek_v4 import DeepseekV4Config, DeepseekV4ForCausalLM
from mini_infer.models.kimi_linear.kimi_linear import KimiLinearConfig, KimiLinearForCausalLM
from mini_infer.models.nemotron_h.nemotron_h import NemotronHConfig, NemotronHForCausalLM
from mini_infer.models.qwen.qwen3_5 import Qwen35Config, Qwen35ForConditionalGeneration


def _make_v4() -> DeepseekV4ForCausalLM:
    torch.manual_seed(0)
    return DeepseekV4ForCausalLM(
        DeepseekV4Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            q_lora_rank=16,
            kv_head_dim=16,
            rope_head_dim=8,
            o_num_groups=2,
            o_lora_rank=16,
            window_size=8,
            compress_ratios=(4, 4),
            index_num_heads=2,
            index_head_dim=8,
            index_top_k=2,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    ).eval()


def _make_qwen35() -> Qwen35ForConditionalGeneration:
    torch.manual_seed(1)
    return Qwen35ForConditionalGeneration(
        Qwen35Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
            tie_word_embeddings=False,
            max_position_embeddings=64,
        )
    ).eval()


def _make_nemotron_h() -> NemotronHForCausalLM:
    import transformers

    torch.manual_seed(2)
    hf_cfg = transformers.NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        layers_block_type=["mamba", "moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=2,
        chunk_size=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        num_nextn_predict_layers=0,
    )
    return NemotronHForCausalLM(NemotronHConfig.from_hf(hf_cfg)).eval()


def _make_kimi_linear() -> KimiLinearForCausalLM:
    torch.manual_seed(3)
    return KimiLinearForCausalLM(
        KimiLinearConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            kda_layers=[1],
            full_attn_layers=[2],
            kda_num_heads=4,
            kda_head_dim=8,
            kda_conv_kernel_size=4,
            kv_lora_rank=16,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            v_head_dim=8,
            moe_intermediate_size=16,
            num_experts=None,
            num_experts_per_token=0,
            num_shared_experts=0,
            routed_scaling_factor=1.0,
            moe_renormalize=False,
            moe_router_activation_func="sigmoid",
            num_expert_group=1,
            topk_group=1,
            first_k_dense_replace=2,
            moe_layer_freq=1,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
        )
    ).eval()


@pytest.mark.parametrize(
    "factory",
    [_make_v4, _make_qwen35, _make_nemotron_h, _make_kimi_linear],
    ids=["deepseek_v4", "qwen35", "nemotron_h", "kimi_linear"],
)
def test_block_aligned_hybrid_prefix_cache_matches_fresh_prefill(factory) -> None:
    """Two prompts sharing an uncached prefix hit the block-aligned checkpoint."""
    model = factory()
    shared = [1, 2, 3, 4, 5, 6, 7, 8]  # 8 tokens -> hits checkpoint_interval=4 at 4 and 8
    prompt_a = [*shared, 10, 11, 12]
    prompt_b = [*shared, 20, 21, 22]

    # Fresh reference prefill of prompt_b + 1 decode step.
    ref_cache = model.build_state_cache(
        max_seq_len=32, batch_size=1, device="cpu", dtype=torch.float32
    )
    with torch.inference_mode():
        ref_prefill = model.forward_prefill_with_cache(
            torch.tensor([prompt_b], dtype=torch.long), state_cache=ref_cache
        )
        ref_cache.advance_start_pos(len(prompt_b))
        ref_first_logits = ref_prefill[0, -1, :]
        ref_tok = int(ref_first_logits.argmax().item())
        ref_second = model.forward_decode_with_cache(
            torch.tensor([[ref_tok]], dtype=torch.long),
            start_pos=ref_cache.start_pos,
            state_cache=ref_cache,
        )[0, -1, :]

    # Cached run: prefill prompt_a (creates checkpoints at 4, 8, and 11), then prompt_b.
    prefix_cache = StatePrefixCache(max_entries=16, checkpoint_interval=4)
    cache_a = model.build_state_cache(
        max_seq_len=32, batch_size=1, device="cpu", dtype=torch.float32
    )
    prefill_with_prefix_cache(
        model, prompt_a, state_cache=cache_a, prefix_cache=prefix_cache, device="cpu"
    )
    # Prompt_b was never sent, nor was `shared` sent alone, yet `shared` (len 8) must hit!
    matched_len, snap = prefix_cache.match(prompt_b)
    assert matched_len == 8 and snap is not None

    cache_b = model.build_state_cache(
        max_seq_len=32, batch_size=1, device="cpu", dtype=torch.float32
    )
    got_first_logits = prefill_with_prefix_cache(
        model, prompt_b, state_cache=cache_b, prefix_cache=prefix_cache, device="cpu"
    )
    assert torch.allclose(got_first_logits, ref_first_logits, atol=1e-4, rtol=1e-4)
    got_tok = int(got_first_logits.argmax().item())
    assert got_tok == ref_tok

    with torch.inference_mode():
        got_second = model.forward_decode_with_cache(
            torch.tensor([[got_tok]], dtype=torch.long),
            start_pos=cache_b.start_pos,
            state_cache=cache_b,
        )[0, -1, :]
    assert torch.allclose(got_second, ref_second, atol=1e-4, rtol=1e-4)


def test_state_prefix_cache_lru_eviction_keeps_hot_prefix() -> None:
    cache = StatePrefixCache(max_entries=2)
    dummy_logits = torch.zeros(4)
    from mini_infer.cache.state_prefix_cache import PrefixSnapshot

    cache.insert([1, 2], PrefixSnapshot(position=2, next_logits=dummy_logits))
    cache.insert([3, 4], PrefixSnapshot(position=2, next_logits=dummy_logits))
    # Touch [1, 2] so [3, 4] becomes the LRU entry.
    assert cache.match([1, 2, 9])[0] == 2
    cache.insert([5, 6], PrefixSnapshot(position=2, next_logits=dummy_logits))
    assert cache.match([1, 2])[0] == 2
    assert cache.match([3, 4])[0] == 0
    assert cache.match([5, 6])[0] == 2
