"""Unit tests for TorchTPU plumbing, heads-first BlockPool, and Pallas routing.

Every test here runs on CPU with no TPU hardware. The Pallas interpret-mode
bridge tests skip automatically when JAX is not installed in the environment.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_infer.backends.tpu.torchtpu_ops import (
    PallasPagedOps,
    tpu_pallas_packed_attention_forward,
)
from mini_infer.cache.block_pool import BlockPool, StreamSpec
from mini_infer.cache.packed_attention import effective_attention_backend, packed_attention_torch
from mini_infer.cache.paged_kv_cache import PagedKVCache, StaticStep
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.device import is_tpu_device, synchronize_device, tpu_is_available
from mini_infer.distributed import group as dist_group
from mini_infer.engine import model_runner
from mini_infer.engine.tpu_compiled_decode import (
    TpuCompiledDecode,
    tpu_compiled_decode_blocker,
)


def test_is_tpu_device_handles_strings_and_device_objects() -> None:
    assert is_tpu_device("tpu") is True
    assert is_tpu_device("tpu:0") is True
    assert is_tpu_device("cuda") is False
    assert is_tpu_device("cpu") is False
    assert is_tpu_device(torch.device("cpu")) is False


def test_tpu_is_available_false_when_torch_tpu_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(torch, "tpu", raising=False)
    monkeypatch.setattr("mini_infer.device._load_torch_tpu", lambda: None)
    assert tpu_is_available() is False


def test_tpu_is_available_and_synchronize_with_mock_torch_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synced: list[bool] = []
    fake_tpu = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: synced.append(True),
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    assert tpu_is_available() is True
    synchronize_device("tpu")
    assert synced == [True]


def test_tpu_is_available_uses_accelerator_when_internal_hook_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_internal() -> bool:
        raise RuntimeError("internal PrivateUse1 hook")

    synced: list[bool] = []
    fake_tpu = SimpleNamespace(is_available=_raise_internal)
    fake_accel = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="tpu"),
        synchronize=lambda: synced.append(True),
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    monkeypatch.setattr(torch, "accelerator", fake_accel, raising=False)
    assert tpu_is_available() is True
    synchronize_device("tpu")
    assert synced == [True]


def test_model_runner_device_and_dtype_for_tpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(model_runner, "tpu_is_available", lambda: True)
    assert model_runner._resolve_device("auto") == "tpu"
    assert model_runner._dtype_for("tpu") == torch.bfloat16
    assert model_runner._dtype_for("tpu:0") == torch.bfloat16


def test_init_distributed_auto_selects_tpu_dist(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dist_group, "tpu_is_available", lambda: True)
    monkeypatch.setattr(dist_group.dist, "is_available", lambda: True)
    monkeypatch.setattr(dist_group.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        dist_group.dist,
        "init_process_group",
        lambda **kwargs: captured.update(kwargs),
    )
    dist_group.init_distributed(world_size=4, rank=0, backend="auto")
    assert captured["backend"] == "tpu_dist"
    assert captured["world_size"] == 4
    assert captured["rank"] == 0


def test_effective_attention_backend_routes_tpu_pallas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mini_infer.cache.packed_attention.supports_torchtpu_pallas_ops",
        lambda device=None: True,
    )
    assert effective_attention_backend("tpu_pallas", "tpu") == "tpu_pallas"
    assert effective_attention_backend("flash_attn", "tpu") == "tpu_pallas"
    assert effective_attention_backend("torch", "tpu") == "torch"
    assert effective_attention_backend("tpu_pallas", "cpu") == "torch"


def test_block_pool_heads_first_validation_and_shapes() -> None:
    pool = BlockPool(
        num_blocks=16,
        block_size=8,
        num_layers=2,
        num_kv_heads=4,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
    )
    assert pool.kv_layout == "heads_first"
    k_pool, v_pool = pool.storage_for_layer(0)
    assert k_pool.shape == (4, 16, 8, 16)
    assert v_pool.shape == (4, 16, 8, 16)

    k_view, v_view = pool.view(3, 1)
    assert k_view.shape == (8, 4, 16)
    k_view[2, 1, 5] = 7.25
    assert float(pool.storage_for_layer(1)[0][1, 3, 2, 5]) == 7.25
    assert v_view.shape == (8, 4, 16)

    with pytest.raises(ValueError, match="unsupported kv_layout"):
        BlockPool(
            num_blocks=4,
            block_size=8,
            num_layers=1,
            num_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device="cpu",
            kv_layout="bad",
        )
    with pytest.raises(ValueError, match="kv_layout='heads_first' requires kv_quant=None"):
        BlockPool(
            num_blocks=4,
            block_size=8,
            num_layers=1,
            num_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device="cpu",
            kv_quant="turbo4",
            kv_layout="heads_first",
        )


def test_heads_first_paged_kv_cache_matches_nhd_bit_for_bit() -> None:
    torch.manual_seed(0)
    num_layers, num_kv_heads, head_dim, block_size = 2, 2, 16, 8

    pool_nhd = BlockPool(
        num_blocks=32,
        block_size=block_size,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        prefix_cache=PrefixCache(block_size=block_size),
        kv_layout="nhd",
    )
    pool_hf = BlockPool(
        num_blocks=32,
        block_size=block_size,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        prefix_cache=PrefixCache(block_size=block_size),
        kv_layout="heads_first",
    )

    cache_nhd = PagedKVCache(pool_nhd)
    cache_hf = PagedKVCache(pool_hf)
    for _ in range(2):
        cache_nhd.add_request_slot()
        cache_hf.add_request_slot()

    # Step 1: ragged prefill (seq 0 gets 10 tokens, seq 1 gets 5 tokens).
    cu_q1 = torch.tensor([0, 10, 15], dtype=torch.int32)
    for layer_idx in range(num_layers):
        k1 = torch.randn(15, num_kv_heads, head_dim)
        v1 = torch.randn(15, num_kv_heads, head_dim)
        cache_nhd.append_kv_packed(k1, v1, cu_q1, layer_idx)
        cache_hf.append_kv_packed(k1, v1, cu_q1, layer_idx)

    # Step 2: mixed decode + chunked prefill (seq 0 gets 1, seq 1 gets 4).
    cu_q2 = torch.tensor([0, 1, 5], dtype=torch.int32)
    for layer_idx in range(num_layers):
        k2 = torch.randn(5, num_kv_heads, head_dim)
        v2 = torch.randn(5, num_kv_heads, head_dim)
        cache_nhd.append_kv_packed(k2, v2, cu_q2, layer_idx)
        cache_hf.append_kv_packed(k2, v2, cu_q2, layer_idx)

    for layer_idx in range(num_layers):
        kn, vn, cu_kn, max_n = cache_nhd.materialize_packed_kv(layer_idx)
        kh, vh, cu_kh, max_h = cache_hf.materialize_packed_kv(layer_idx)
        assert max_n == max_h == 11
        assert torch.equal(cu_kn, cu_kh)
        assert torch.equal(kn, kh)
        assert torch.equal(vn, vh)

        kn_full, vn_full = cache_nhd._materialize(layer_idx)
        kh_full, vh_full = cache_hf._materialize(layer_idx)
        assert torch.equal(kn_full, kh_full)
        assert torch.equal(vn_full, vh_full)


def test_heads_first_stream_api_matches_nhd() -> None:
    torch.manual_seed(1)
    streams = [[StreamSpec("latent", 1, 16), StreamSpec("rope", 1, 8)]]
    pool_nhd = BlockPool(
        num_blocks=16,
        block_size=8,
        num_layers=1,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        kv_layout="nhd",
        layer_streams=streams,
    )
    pool_hf = BlockPool(
        num_blocks=16,
        block_size=8,
        num_layers=1,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        kv_layout="heads_first",
        layer_streams=streams,
    )
    c_nhd = PagedKVCache(pool_nhd)
    c_hf = PagedKVCache(pool_hf)
    for _ in range(2):
        c_nhd.add_request_slot()
        c_hf.add_request_slot()
    cu = torch.tensor([0, 9, 12], dtype=torch.int32)
    lat = torch.randn(12, 1, 16)
    rope = torch.randn(12, 1, 8)
    for name, data in (("latent", lat), ("rope", rope)):
        c_nhd.append_stream_packed(data, cu, 0, name)
        c_hf.append_stream_packed(data, cu, 0, name)
        out_n, cu_n, max_n = c_nhd.materialize_packed_stream(0, name)
        out_h, cu_h, max_h = c_hf.materialize_packed_stream(0, name)
        assert max_n == max_h == 9
        assert torch.equal(cu_n, cu_h)
        assert torch.equal(out_n, out_h)


def _make_interpret_pallas_ops(*, window: int | None = None) -> PallasPagedOps:
    """Wrap the real Pallas kernels in interpret mode for CPU parity tests."""
    import jax.numpy as jnp
    import numpy as np

    from mini_infer.backends.tpu.pallas_paged_attention import (
        pallas_paged_attention,
        pallas_paged_mixed_attention,
        pallas_paged_prefill_attention,
    )

    def _to_jax(t: torch.Tensor) -> Any:
        return jnp.asarray(t.detach().cpu().numpy())

    def _to_torch(arr: Any, ref: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(np.asarray(arr).copy()).to(device=ref.device, dtype=ref.dtype)

    return PallasPagedOps(
        decode=lambda q, k, v, bt, ln: _to_torch(
            pallas_paged_attention(
                _to_jax(q),
                _to_jax(k),
                _to_jax(v),
                _to_jax(bt),
                _to_jax(ln),
                window=window,
                interpret=True,
            ),
            q,
        ),
        prefill=lambda q, k, v, bt, ln: _to_torch(
            pallas_paged_prefill_attention(
                _to_jax(q),
                _to_jax(k),
                _to_jax(v),
                _to_jax(bt),
                _to_jax(ln),
                window=window,
                interpret=True,
            ),
            q,
        ),
        mixed=lambda q, k, v, bt, ln, ql: _to_torch(
            pallas_paged_mixed_attention(
                _to_jax(q),
                _to_jax(k),
                _to_jax(v),
                _to_jax(bt),
                _to_jax(ln),
                _to_jax(ql),
                window=window,
                interpret=True,
            ),
            q,
        ),
    )


@pytest.mark.parametrize(
    ("step_q_lens", "custom_scale"),
    [
        ([1, 1, 1], None),  # decode-only
        ([4, 4, 4], None),  # uniform prefill
        ([1, 5, 2], None),  # mixed prefill + decode
        ([1, 3, 1], 0.125),  # mixed with non-default softmax scale
    ],
)
def test_tpu_pallas_packed_attention_matches_torch_reference(
    step_q_lens: list[int],
    custom_scale: float | None,
) -> None:
    pytest.importorskip("jax")
    torch.manual_seed(42)

    num_q_heads, num_kv_heads, head_dim, block_size = 8, 2, 16, 8
    pool = BlockPool(
        num_blocks=64,
        block_size=block_size,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
    )
    cache = PagedKVCache(pool)
    for _ in range(len(step_q_lens)):
        cache.add_request_slot()

    # Seed unequal history lengths so physical blocks interleave across slots.
    init_lens = [10, 6, 13]
    cu_init = torch.tensor([0, 10, 16, 29], dtype=torch.int32)
    cache.append_kv_packed(
        torch.randn(sum(init_lens), num_kv_heads, head_dim),
        torch.randn(sum(init_lens), num_kv_heads, head_dim),
        cu_init,
        layer_idx=0,
    )

    # Append this step's new tokens.
    cu_list = [0]
    for ql in step_q_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_q = torch.tensor(cu_list, dtype=torch.int32)
    total_q = cu_list[-1]
    cache.append_kv_packed(
        torch.randn(total_q, num_kv_heads, head_dim),
        torch.randn(total_q, num_kv_heads, head_dim),
        cu_q,
        layer_idx=0,
    )

    q = torch.randn(total_q, num_q_heads, head_dim)
    scale = custom_scale if custom_scale is not None else 1.0 / math.sqrt(head_dim)

    ops = _make_interpret_pallas_ops()
    got = tpu_pallas_packed_attention_forward(q, cache, 0, cu_q, scale, ops=ops)

    k_packed, v_packed, _, _ = cache.materialize_packed_kv(0)
    ref = packed_attention_torch(
        q,
        k_packed,
        v_packed,
        cache.cu_seqlens_q_list(cu_q),
        cache.cu_seqlens_k_list(),
        scale,
    )

    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_static_step_tpu_buffers_and_pallas_static_fast_path() -> None:
    pytest.importorskip("jax")
    torch.manual_seed(7)

    num_q_heads, num_kv_heads, head_dim, block_size = 8, 2, 16, 8
    pool = BlockPool(
        num_blocks=32,
        block_size=block_size,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
    )
    scratch = pool.allocate()
    cache = PagedKVCache(pool)
    cache.add_request_slot()
    cache.add_request_slot()

    # Prefill 2 requests with unequal lengths (10 and 5 tokens).
    cu_init = torch.tensor([0, 10, 15], dtype=torch.int32)
    cache.append_kv_packed(
        torch.randn(15, num_kv_heads, head_dim),
        torch.randn(15, num_kv_heads, head_dim),
        cu_init,
        layer_idx=0,
    )

    # Static decode step bucketed to 4 slots (2 active + 2 padding) and 8 pages.
    step = StaticStep.allocate(4, 4, scratch, pool.num_blocks, torch.device("cpu"), max_pages=8)
    assert step.block_tables is not None and step.block_tables.shape == (4, 8)
    assert step.seq_lens is not None and step.seq_lens.shape == (4,)

    cache.begin_static_decode(step, active=2)
    try:
        assert step.seq_lens.tolist() == [11, 6, 1, 1]
        assert step.block_tables[2].tolist() == [scratch] * 8
        assert step.block_tables[3].tolist() == [scratch] * 8

        k_new = torch.randn(4, num_kv_heads, head_dim)
        v_new = torch.randn(4, num_kv_heads, head_dim)
        cache.append_kv_packed(k_new, v_new, step.qo_indptr, layer_idx=0)

        q_padded = torch.randn(4, num_q_heads, head_dim)
        scale = 1.0 / math.sqrt(head_dim)
        got = tpu_pallas_packed_attention_forward(
            q_padded, cache, 0, step.qo_indptr, scale, ops=_make_interpret_pallas_ops()
        )
    finally:
        cache.end_static_step()

    k_packed, v_packed, _, _ = cache.materialize_packed_kv(0)
    ref = packed_attention_torch(
        q_padded[:2],
        k_packed,
        v_packed,
        [0, 1, 2],
        cache.cu_seqlens_k_list(),
        scale,
    )
    torch.testing.assert_close(got[:2], ref, rtol=1e-4, atol=1e-4)


def test_tpu_compiled_decode_blocker_checks_preconditions() -> None:
    pool_nhd = BlockPool(
        num_blocks=16,
        block_size=8,
        num_layers=1,
        num_kv_heads=2,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        attention_backend="torch",
        kv_layout="nhd",
    )
    assert "TPU device" in (tpu_compiled_decode_blocker(pool_nhd, "cpu") or "")
    assert "tpu_pallas" in (tpu_compiled_decode_blocker(pool_nhd, "tpu") or "")


def test_tpu_compiled_decode_matches_eager_on_tiny_qwen2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise TpuCompiledDecode end to end on CPU with interpret-mode Pallas.

    Verifies bucket padding (active=1 in batch bucket 2), multi-step page growth,
    `packed_attention_forward` routing through `tpu_pallas_packed_attention_forward`
    static fast path, and numerical parity against eager Qwen2ForCausalLM.
    """
    pytest.importorskip("jax")
    from mini_infer.backends.tpu import torchtpu_ops
    from mini_infer.models.qwen.qwen2 import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg).eval()

    pool_eager = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        attention_backend="torch",
        kv_layout="heads_first",
    )
    pool_static = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
    )
    monkeypatch.setattr("mini_infer.cache.packed_attention.is_tpu_device", lambda _d: True)
    monkeypatch.setattr(
        "mini_infer.cache.packed_attention.supports_torchtpu_pallas_ops", lambda _d=None: True
    )
    monkeypatch.setattr(
        torchtpu_ops, "_REGISTERED_OPS_BY_WINDOW", {None: _make_interpret_pallas_ops()}
    )

    tpu_decode = TpuCompiledDecode(
        model,
        pool_static,
        "cpu",
        batch_buckets=(2, 4),
        page_buckets=(2, 4),
        compile_backend=None,
        validate_device=False,
    )

    cache_eager = PagedKVCache(pool_eager)
    cache_static = PagedKVCache(pool_static)
    cache_eager.add_request_slot()
    cache_static.add_request_slot()

    # Prefill 3 tokens eagerly on both caches.
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    pos = torch.tensor([[0, 1, 2]], dtype=torch.long)
    cu = torch.tensor([0, 3], dtype=torch.int32)
    with torch.inference_mode():
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_eager, cu_seqlens_q=cu)
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_static, cu_seqlens_q=cu)

    # Decode 7 tokens (crosses page bucket 2 -> 4 at token 9).
    for step_idx in range(7):
        tok = (step_idx + 5) % cfg.vocab_size
        pos_val = 3 + step_idx
        assert tpu_decode.accepts([0, 1], cache_static)
        got = tpu_decode.replay(cache_static, [tok], [pos_val])
        with torch.inference_mode():
            ref = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long),
                position_ids=torch.tensor([[pos_val]], dtype=torch.long),
                past_key_values=cache_eager,
                cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            )
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # Both (batch=2, pages=2) and (batch=2, pages=4) buckets were exercised.
    assert tpu_decode.compiled_buckets == ((2, 2), (2, 4))


def test_static_step_packs_tpu_metadata_into_single_flat_buffer() -> None:
    """TPU static steps pack block_tables, seq_lens, and position_ids into `flat`."""
    step_tpu = StaticStep.allocate(4, 4, 0, 32, torch.device("cpu"), max_pages=8)
    assert step_tpu.block_tables is not None
    assert step_tpu.seq_lens is not None
    assert step_tpu.position_ids is not None
    assert step_tpu.block_tables.untyped_storage().data_ptr() == (
        step_tpu.flat.untyped_storage().data_ptr()
    )
    assert step_tpu.seq_lens.untyped_storage().data_ptr() == (
        step_tpu.flat.untyped_storage().data_ptr()
    )
    assert step_tpu.position_ids.untyped_storage().data_ptr() == (
        step_tpu.flat.untyped_storage().data_ptr()
    )

    # Default `max_pages=0` leaves the CUDA layout unchanged.
    step_cuda = StaticStep.allocate(4, 4, 0, 32, torch.device("cpu"))
    assert step_cuda.block_tables is None
    assert step_cuda.seq_lens is None
    assert step_cuda.position_ids is None
    assert step_cuda.staging_ring == ()

    # TPU staging ring rotates across 4 distinct host buffers and rebinds views.
    ptrs = []
    for _ in range(4):
        step_tpu.rotate_staging()
        assert step_tpu.host_position_ids is not None
        assert step_tpu.host_position_ids.untyped_storage().data_ptr() == (
            step_tpu.staging.untyped_storage().data_ptr()
        )
        ptrs.append(step_tpu.staging.untyped_storage().data_ptr())
    assert len(set(ptrs)) == 4


def test_tpu_compiled_decode_device_tokens_matches_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeviceTokens replay matches synchronous Sequence[int] replay for full and padded batches."""
    pytest.importorskip("jax")
    from mini_infer.backends.tpu import torchtpu_ops
    from mini_infer.engine.device_tokens import DeviceTokens
    from mini_infer.models.qwen.qwen2 import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(321)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    monkeypatch.setattr("mini_infer.cache.packed_attention.is_tpu_device", lambda _d: True)
    monkeypatch.setattr(
        "mini_infer.cache.packed_attention.supports_torchtpu_pallas_ops", lambda _d=None: True
    )
    monkeypatch.setattr(
        torchtpu_ops, "_REGISTERED_OPS_BY_WINDOW", {None: _make_interpret_pallas_ops()}
    )

    for active, buckets in [(2, (2,)), (1, (2,))]:
        pool_sync = BlockPool(
            num_blocks=32,
            block_size=4,
            num_layers=2,
            num_kv_heads=2,
            head_dim=8,
            dtype=torch.float32,
            device="cpu",
            attention_backend="tpu_pallas",
            kv_layout="heads_first",
        )
        pool_async = BlockPool(
            num_blocks=32,
            block_size=4,
            num_layers=2,
            num_kv_heads=2,
            head_dim=8,
            dtype=torch.float32,
            device="cpu",
            attention_backend="tpu_pallas",
            kv_layout="heads_first",
        )
        dec_sync = TpuCompiledDecode(
            model,
            pool_sync,
            "cpu",
            batch_buckets=buckets,
            page_buckets=(4,),
            compile_backend=None,
            validate_device=False,
        )
        dec_async = TpuCompiledDecode(
            model,
            pool_async,
            "cpu",
            batch_buckets=buckets,
            page_buckets=(4,),
            compile_backend=None,
            validate_device=False,
        )
        cache_sync = PagedKVCache(pool_sync)
        cache_async = PagedKVCache(pool_async)
        for _ in range(active):
            cache_sync.add_request_slot()
            cache_async.add_request_slot()

        prompt_ids = [1, 2, 3]
        packed = torch.tensor([prompt_ids * active], dtype=torch.long)
        pos = torch.tensor([[0, 1, 2] * active], dtype=torch.long)
        cu = torch.tensor([i * 3 for i in range(active + 1)], dtype=torch.int32)
        with torch.inference_mode():
            lg_sync = model(
                input_ids=packed, position_ids=pos, past_key_values=cache_sync, cu_seqlens_q=cu
            )
            lg_async = model(
                input_ids=packed, position_ids=pos, past_key_values=cache_async, cu_seqlens_q=cu
            )

        last_rows = [i * 3 + 2 for i in range(active)]
        toks_sync = [int(t) for t in lg_sync[0, last_rows].argmax(dim=-1).tolist()]
        dev_toks = DeviceTokens(lg_async[0, last_rows].argmax(dim=-1), tuple(range(active)))

        for step_idx in range(4):
            positions = [3 + step_idx] * active
            out_sync = dec_sync.replay(cache_sync, toks_sync, positions)
            out_async = dec_async.replay(cache_async, dev_toks, positions)
            torch.testing.assert_close(out_async, out_sync, rtol=1e-5, atol=1e-5)
            toks_sync = [int(t) for t in out_sync[0].argmax(dim=-1).tolist()]
            dev_toks = DeviceTokens(out_async[0].argmax(dim=-1), tuple(range(active)))


def test_model_runner_shards_kv_heads_under_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under TP (world_size > 1), ModelRunner builds BlockPool with local KV heads."""
    from mini_infer.engine.model_runner import ModelRunner
    from mini_infer.models.base import KVCacheDims

    class _FakeTPModel:
        def __init__(self) -> None:
            self.kv_cache_dims = KVCacheDims(num_layers=2, num_kv_heads=4, head_dim=16)

        def required_attention_backend(self) -> None:
            return None

        def per_layer_attention(self) -> list[str]:
            return ["full", "full"]

        def per_layer_kv_shape(self) -> None:
            return None

        def per_layer_streams(self) -> None:
            return None

    monkeypatch.setattr("mini_infer.engine.model_runner.Tokenizer.from_pretrained", lambda _n: None)
    monkeypatch.setattr(
        "mini_infer.engine.model_runner.load_model", lambda _n, **_kw: _FakeTPModel()
    )
    monkeypatch.setattr("mini_infer.engine.model_runner.get_world_size", lambda: 4)

    runner = ModelRunner.from_pretrained(
        "fake-7b",
        device="cpu",
        dtype=torch.float32,
        num_blocks=8,
        block_size=4,
        attention_backend="torch",
    )
    assert runner.block_pool.num_kv_heads == 1


def test_vocab_embedding_spmd_buffers_and_spmd_safe_predicate() -> None:
    """Rank-bound buffers stay non-persistent and `_model_is_spmd_safe` checks row biases."""
    from mini_infer.distributed.embedding import VocabParallelEmbedding
    from mini_infer.distributed.linear import RowParallelLinear
    from mini_infer.engine.tpu_compiled_decode import _model_is_spmd_safe

    emb = VocabParallelEmbedding(16, 8)
    assert list(emb.state_dict().keys()) == ["weight"]

    m_no_bias = torch.nn.Sequential(RowParallelLinear(8, 8, bias=False))
    m_with_bias = torch.nn.Sequential(RowParallelLinear(8, 8, bias=True))
    assert _model_is_spmd_safe(m_no_bias) is True
    assert _model_is_spmd_safe(m_with_bias) is False


def test_device_tokens_gather_uses_non_blocking_on_tpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-contiguous `DeviceTokens.gather()` passes `non_blocking=True` on TPU."""
    from mini_infer.engine import device_tokens as dt_mod
    from mini_infer.engine.device_tokens import DeviceTokens

    seen_non_blocking: list[bool] = []
    orig_to = torch.Tensor.to

    def _recording_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        seen_non_blocking.append(bool(kwargs.get("non_blocking", False)))
        return orig_to(self, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(dt_mod, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(torch.Tensor, "to", _recording_to)

    tokens = DeviceTokens(torch.tensor([10, 20, 30, 40]), rows=(0, 2, 3))
    gathered = tokens.gather()
    assert gathered.tolist() == [10, 30, 40]
    assert seen_non_blocking == [True]


def test_tpu_compiled_decode_supports_sliding_window_and_heterogeneous_gemma4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`TpuCompiledDecode` runs heterogeneous sliding + full layers (Gemma 4 shape)."""
    pytest.importorskip("jax")
    from mini_infer.backends.tpu import torchtpu_ops
    from mini_infer.models.gemma.gemma4 import Gemma4Config, Gemma4ForCausalLM

    torch.manual_seed(77)
    cfg = Gemma4Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_global_key_value_heads=1,
        global_head_dim=16,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=6,
        rms_norm_eps=1e-6,
        rope_theta_local=10000.0,
        rope_theta_global=1000000.0,
        rope_partial_rotary_factor_global=0.5,
        final_logit_softcapping=None,
        tie_word_embeddings=True,
    )
    model = Gemma4ForCausalLM(cfg).eval()
    assert model.required_attention_backend_for("tpu") is None

    pool_eager = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        attention_backend="torch",
        kv_layout="heads_first",
        layer_attention=model.per_layer_attention(),
        layer_kv_shape=model.per_layer_kv_shape(),
    )
    pool_static = BlockPool(
        num_blocks=32,
        block_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
        layer_attention=model.per_layer_attention(),
        layer_kv_shape=model.per_layer_kv_shape(),
    )
    monkeypatch.setattr("mini_infer.cache.packed_attention.is_tpu_device", lambda _d: True)
    monkeypatch.setattr(
        "mini_infer.cache.packed_attention.supports_torchtpu_pallas_ops", lambda _d=None: True
    )
    monkeypatch.setattr(
        torchtpu_ops,
        "_get_registered_ops",
        lambda window=None: _make_interpret_pallas_ops(window=window),
    )
    assert tpu_compiled_decode_blocker(pool_static, "tpu") is None

    tpu_decode = TpuCompiledDecode(
        model,
        pool_static,
        device="cpu",
        batch_buckets=(2,),
        page_buckets=(4,),
        compile_backend=None,
        validate_device=False,
    )

    cache_eager = PagedKVCache(pool_eager)
    cache_static = PagedKVCache(pool_static)
    cache_eager.add_request_slot()
    cache_static.add_request_slot()

    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    pos = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    cu = torch.tensor([0, 5], dtype=torch.int32)
    with torch.inference_mode():
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_eager, cu_seqlens_q=cu)
        model(input_ids=prompt, position_ids=pos, past_key_values=cache_static, cu_seqlens_q=cu)

    # Decode 6 steps so the sliding-window layer (window=6) expires early tokens.
    for step_idx in range(6):
        tok = (step_idx + 7) % cfg.vocab_size
        pos_val = 5 + step_idx
        got = tpu_decode.replay(cache_static, [tok], [pos_val])
        with torch.inference_mode():
            ref = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long),
                position_ids=torch.tensor([[pos_val]], dtype=torch.long),
                past_key_values=cache_eager,
                cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            )
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_tpu_static_moe_matches_loop_experts_across_both_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static TPU MoE dispatch matches `_loop_experts` for both gather and einsum branches."""
    from mini_infer.models.blocks.moe import grouped_experts
    from mini_infer.models.blocks.moe.mixtral_moe import MoEFFN, prepare_tpu_moe_packs

    torch.manual_seed(91)
    moe = MoEFFN(hidden_size=16, intermediate_size=32, num_experts=8, top_k=2).eval()

    # T=2 -> T*K=4 <= 8 (gather branch); T=6 -> T*K=12 > 8 (dense einsum branch).
    for num_tokens in (2, 6):
        x = torch.randn(1, num_tokens, 16)
        with torch.inference_mode():
            ref = moe(x)

        monkeypatch.setattr(grouped_experts, "is_tpu_device", lambda _d: True)
        prepare_tpu_moe_packs(moe)
        with torch.inference_mode():
            got = moe(x)
        monkeypatch.undo()
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    # Also test partial local expert slice (expert parallelism: rank owns experts [2, 6)).
    gate_up = torch.randn(4, 64, 16)
    down = torch.randn(4, 16, 32)

    def _act(gu: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(gu[:, :32]) * gu[:, 32:]

    for num_tokens in (1, 5):
        x = torch.randn(num_tokens, 16)
        topk_idx = torch.randint(0, 8, (num_tokens, 2))
        topk_w = torch.softmax(torch.randn(num_tokens, 2), dim=-1)
        got_ep = grouped_experts._tpu_static_expert_mlp(
            x, topk_idx, topk_w, gate_up, down, _act, num_experts=8, expert_start=2
        )
        # Reference loop over local slice [2, 6).
        ref_ep = torch.zeros_like(x)
        for t in range(num_tokens):
            for k in range(2):
                e = int(topk_idx[t, k].item())
                if 2 <= e < 6:
                    le = e - 2
                    gu = x[t : t + 1] @ gate_up[le].T
                    h = _act(gu)
                    ref_ep[t] += (h @ down[le].T)[0] * topk_w[t, k]
        torch.testing.assert_close(got_ep, ref_ep, rtol=1e-5, atol=1e-5)
