"""Parity tests for Pallas absorbed-MLA decode attention and DeepSeek-V2 TPU compile."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from mini_infer.backends.tpu.pallas_mla_attention import (  # noqa: E402
    pallas_paged_mla_attention,
)


def _mla_reference(
    q_nope_abs: np.ndarray,
    q_pe: np.ndarray,
    kv_latent_pages: np.ndarray,
    k_rope_pages: np.ndarray,
    kv_norm_weight: np.ndarray,
    block_tables: np.ndarray,
    lengths: np.ndarray,
    scale: float,
    eps: float,
) -> np.ndarray:
    num_seqs, num_heads, kv_lora_rank = q_nope_abs.shape
    max_pages = block_tables.shape[1]
    out = np.zeros_like(q_nope_abs)
    for s in range(num_seqs):
        length = int(lengths[s])
        if length == 0:
            continue
        lat_raw = np.concatenate(
            [kv_latent_pages[0, block_tables[s, pi]] for pi in range(max_pages)], axis=0
        )[:length]
        rope = np.concatenate(
            [k_rope_pages[0, block_tables[s, pi]] for pi in range(max_pages)], axis=0
        )[:length]
        rms = np.sqrt(np.mean(lat_raw * lat_raw, axis=-1, keepdims=True) + eps)
        c = (lat_raw / rms) * kv_norm_weight.reshape(1, kv_lora_rank)
        for h in range(num_heads):
            scores = (c @ q_nope_abs[s, h] + rope @ q_pe[s, h]) * scale
            scores -= scores.max()
            w = np.exp(scores)
            w /= w.sum()
            out[s, h] = w @ c
    return out


def test_pallas_mla_decode_matches_reference_with_head_tiling_and_zero_slot() -> None:
    """Tests head tiling (40 heads > bh=32), shuffled pages, RMSNorm, and length=0 slot."""
    rng = np.random.default_rng(7)
    num_seqs, num_heads, kv_lora_rank, qk_rope_dim = 3, 40, 64, 16
    page_size, max_pages = 8, 6
    num_pages = num_seqs * max_pages + 4
    q_nope_abs = rng.standard_normal((num_seqs, num_heads, kv_lora_rank)).astype(np.float32)
    q_pe = rng.standard_normal((num_seqs, num_heads, qk_rope_dim)).astype(np.float32)
    kv_latent_pages = rng.standard_normal((1, num_pages, page_size, kv_lora_rank)).astype(
        np.float32
    )
    k_rope_pages = rng.standard_normal((1, num_pages, page_size, qk_rope_dim)).astype(np.float32)
    kv_norm_weight = (0.5 + rng.random((kv_lora_rank,))).astype(np.float32)
    perm = rng.permutation(num_pages)
    block_tables = np.zeros((num_seqs, max_pages), dtype=np.int32)
    lengths = np.array([29, 0, 11], dtype=np.int32)
    cursor = 0
    for s in range(num_seqs):
        n_used = (int(lengths[s]) + page_size - 1) // page_size
        for pi in range(max_pages):
            block_tables[s, pi] = perm[cursor] if pi < n_used else perm[0]
            if pi < n_used:
                cursor += 1

    scale = 1.0 / np.sqrt(kv_lora_rank + qk_rope_dim)
    got = np.asarray(
        pallas_paged_mla_attention(
            jnp.asarray(q_nope_abs),
            jnp.asarray(q_pe),
            jnp.asarray(kv_latent_pages),
            jnp.asarray(k_rope_pages),
            jnp.asarray(kv_norm_weight),
            jnp.asarray(block_tables),
            jnp.asarray(lengths),
            scale=scale,
            rms_norm_eps=1e-6,
            interpret=True,
        )
    )
    ref = _mla_reference(
        q_nope_abs,
        q_pe,
        kv_latent_pages,
        k_rope_pages,
        kv_norm_weight,
        block_tables,
        lengths,
        scale,
        1e-6,
    )
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got[1], np.zeros_like(got[1]))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_deepseek_v2_mla_and_moe_match_eager_through_tpu_compiled_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny DeepSeek-V2 (MLA + MoE) through Pallas MLA and static TPU MoE matches eager."""
    from mini_infer.backends.tpu import torchtpu_ops
    from mini_infer.cache.block_pool import BlockPool
    from mini_infer.cache.paged_kv_cache import PagedKVCache
    from mini_infer.engine.tpu_compiled_decode import TpuCompiledDecode
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs
    from mini_infer.models.deepseek_v2.deepseek_v2 import (
        DeepseekV2Config,
        DeepseekV2ForCausalLM,
    )

    torch.manual_seed(55)
    cfg = DeepseekV2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        kv_lora_rank=16,
        q_lora_rank=None,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        norm_topk_prob=False,
        routed_scaling_factor=1.0,
        attention_bias=False,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = DeepseekV2ForCausalLM(cfg).eval()
    assert model.required_attention_backend_for("tpu") is None

    pool_eager = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        attention_backend="torch",
        kv_layout="nhd",
        layer_streams=model.per_layer_streams(),
    )
    pool_tpu = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
        layer_streams=model.per_layer_streams(),
    )

    def _to_jax(t: torch.Tensor) -> Any:
        return jnp.asarray(t.detach().cpu().numpy())

    def _interpret_mla(
        qn: torch.Tensor,
        qp: torch.Tensor,
        lat: torch.Tensor,
        rope: torch.Tensor,
        nw: torch.Tensor,
        bt: torch.Tensor,
        ln: torch.Tensor,
    ) -> torch.Tensor:
        out = pallas_paged_mla_attention(
            _to_jax(qn),
            _to_jax(qp),
            _to_jax(lat),
            _to_jax(rope),
            _to_jax(nw),
            _to_jax(bt),
            _to_jax(ln),
            scale=1.0,
            rms_norm_eps=1e-6,
            interpret=True,
        )
        return torch.from_numpy(np.asarray(out).copy()).to(device=qn.device, dtype=qn.dtype)

    cache_eager = PagedKVCache(pool_eager)
    cache_tpu = PagedKVCache(pool_tpu)
    cache_eager.add_request_slot()
    cache_tpu.add_request_slot()

    # Prefill both caches eagerly (prefill uses standard materialized MLA).
    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    pos = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    cu = torch.tensor([0, 5], dtype=torch.int32)
    with torch.inference_mode():
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_eager, cu_seqlens_q=cu)
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_tpu, cu_seqlens_q=cu)

    # Capture eager reference decode logits before enabling TPU paths.
    eager_logits: list[torch.Tensor] = []
    for step_idx in range(5):
        tok = (step_idx + 9) % cfg.vocab_size
        pos_val = 5 + step_idx
        with torch.inference_mode():
            ref = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long),
                position_ids=torch.tensor([[pos_val]], dtype=torch.long),
                past_key_values=cache_eager,
                cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            )
        eager_logits.append(ref)

    # Now enable absorbed Pallas MLA + static TPU MoE + TpuCompiledDecode.
    monkeypatch.setattr("mini_infer.device.is_tpu_device", lambda _d: True)
    monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(torchtpu_ops, "supports_torchtpu_pallas_ops", lambda _d=None: True)
    monkeypatch.setattr(torchtpu_ops, "_get_registered_mla_op", lambda _eps=1e-6: _interpret_mla)
    prepare_tpu_moe_packs(model)

    tpu_decode = TpuCompiledDecode(
        model,
        pool_tpu,
        device="cpu",
        batch_buckets=(2,),
        page_buckets=(4,),
        compile_backend=None,
        validate_device=False,
    )
    for step_idx in range(5):
        tok = (step_idx + 9) % cfg.vocab_size
        pos_val = 5 + step_idx
        got = tpu_decode.replay(cache_tpu, [tok], [pos_val])
        torch.testing.assert_close(got, eager_logits[step_idx], rtol=1e-4, atol=1e-4)
