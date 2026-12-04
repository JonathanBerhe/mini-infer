"""CPU unit tests for Prefill Context Parallelism (Ring Attention)."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from mini_infer.distributed import (
    ring_attention_prefill,
    simulate_ring_attention_prefill,
)


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize(
    ("seq_len", "num_q_heads", "num_kv_heads", "causal"),
    [
        (32, 4, 4, True),  # MHA, even split, causal
        (32, 8, 2, True),  # GQA, even split, causal
        (29, 8, 2, True),  # GQA, uneven split across 4 ranks, causal
        (24, 4, 2, False),  # GQA, bidirectional
    ],
)
def test_simulate_ring_attention_matches_sdpa(
    cp_size: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    causal: bool,
) -> None:
    torch.manual_seed(100 + cp_size + seq_len)
    batch_size = 2
    head_dim = 16
    q = torch.randn(batch_size, num_q_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)
    v = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)

    ref = functional.scaled_dot_product_attention(
        q, k, v, is_causal=causal, enable_gqa=(num_q_heads != num_kv_heads)
    )
    got = simulate_ring_attention_prefill(q, k, v, cp_size=cp_size, causal=causal)

    assert got.shape == ref.shape
    assert got.dtype == q.dtype
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4)


def test_single_rank_ring_attention_and_validation() -> None:
    torch.manual_seed(7)
    q = torch.randn(1, 4, 12, 8)
    k = torch.randn(1, 2, 12, 8)
    v = torch.randn(1, 2, 12, 8)

    ref = functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    got = ring_attention_prefill(q, k, v, cp_rank=0, cp_size=1, causal=True)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4)

    with pytest.raises(ValueError, match="4D"):
        ring_attention_prefill(torch.zeros(4, 8), k, v)
    with pytest.raises(ValueError, match="cp_rank"):
        ring_attention_prefill(q, k, v, cp_rank=2, cp_size=2)
    with pytest.raises(RuntimeError, match="initialized process group"):
        ring_attention_prefill(q, k, v, cp_rank=0, cp_size=2)
