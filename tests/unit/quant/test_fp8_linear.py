"""CPU unit tests for W8A8 FP8 dense linear quantization."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional

from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.quant import (
    Fp8Linear,
    dequantize_per_channel_fp8,
    quantize_activations_fp8,
    quantize_model_to_fp8,
    quantize_per_channel_fp8,
)
from tests.unit._dspark_doubles import micro_setup


def test_quantize_and_dequantize_per_channel_fp8_accuracy() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 64)
    w[5].zero_()  # all-zero row must stay zero with finite scale
    q_w, scales = quantize_per_channel_fp8(w)
    assert q_w.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float32
    assert scales.shape == (32,)
    assert torch.isfinite(scales).all()

    dq = dequantize_per_channel_fp8(q_w, scales, torch.float32)
    assert torch.equal(dq[5], torch.zeros(64))
    cos = functional.cosine_similarity(w.flatten(), dq.flatten(), dim=0)
    assert cos.item() > 0.998


def test_fp8_linear_matches_float_linear_on_3d_input_with_bias() -> None:
    torch.manual_seed(1)
    linear = nn.Linear(64, 48, bias=True).eval()
    fp8 = Fp8Linear.from_float(linear)
    x = torch.randn(2, 5, 64)
    with torch.inference_mode():
        ref = linear(x)
        got = fp8(x)
    assert got.shape == ref.shape
    assert got.dtype == x.dtype
    cos = functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0)
    assert cos.item() > 0.995


def test_quantize_model_to_fp8_skips_lm_head_and_preserves_logits() -> None:
    micro, _ = micro_setup(seed=4)
    model = micro._model
    tokens = [1, 2, 3, 4]
    cache_ref = PagedKVCache(micro.block_pool)
    cache_ref.add_request_slot()
    with torch.inference_mode():
        ref_logits = micro.forward_step_packed(
            cache_ref, tokens, [0, len(tokens)], [0], last_rows_only=False
        )
    cache_ref.remove_request(0)

    replaced = quantize_model_to_fp8(model, skip_modules={"lm_head"})
    assert replaced > 0
    assert not isinstance(model.lm_head, Fp8Linear)

    cache_got = PagedKVCache(micro.block_pool)
    cache_got.add_request_slot()
    with torch.inference_mode():
        got_logits = micro.forward_step_packed(
            cache_got, tokens, [0, len(tokens)], [0], last_rows_only=False
        )
    cache_got.remove_request(0)

    cos = functional.cosine_similarity(ref_logits.flatten(), got_logits.flatten(), dim=0)
    assert cos.item() > 0.99


def test_fp8_validation_errors() -> None:
    with pytest.raises(ValueError, match="2D"):
        quantize_per_channel_fp8(torch.zeros(4))
    with pytest.raises(ValueError, match="2D"):
        quantize_activations_fp8(torch.zeros(2, 3, 4))
    with pytest.raises(ValueError, match="mismatches"):
        dequantize_per_channel_fp8(
            torch.zeros(4, 8, dtype=torch.float8_e4m3fn), torch.ones(3), torch.float32
        )
