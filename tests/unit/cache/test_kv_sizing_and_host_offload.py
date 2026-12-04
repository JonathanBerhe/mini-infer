"""Unit tests for auto KV pool sizing, `HostBlockPool`, and tiered prefix caching."""

from __future__ import annotations

import pytest
import torch

from mini_infer.cache.block_pool import BlockPool, StreamSpec
from mini_infer.cache.host_block_pool import HostBlockPool
from mini_infer.cache.kv_sizing import (
    bytes_per_block,
    compute_num_blocks_from_memory,
    estimate_num_blocks_for_device,
)
from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.exceptions import OutOfMemoryError


def test_bytes_per_block_covers_uncompressed_mla_and_quant_modes() -> None:
    # Homogeneous bf16: 2 layers * 2 (K/V) * 16 tokens * 4 heads * 64 dim * 2 bytes.
    assert (
        bytes_per_block(
            block_size=16,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.bfloat16,
        )
        == 2 * 2 * 16 * 4 * 64 * 2
    )
    # Multi-stream MLA layout.
    mla_streams = [
        [StreamSpec("compressed_kv", 1, 512), StreamSpec("k_rope", 1, 64)],
        [StreamSpec("compressed_kv", 1, 512), StreamSpec("k_rope", 1, 64)],
    ]
    assert (
        bytes_per_block(
            block_size=16,
            num_layers=2,
            num_kv_heads=1,
            head_dim=512,
            dtype=torch.bfloat16,
            layer_streams=mla_streams,
        )
        == 2 * 16 * (512 + 64) * 2
    )
    # FP8 uses 1 byte per element (half of bf16).
    fp8_bytes = bytes_per_block(
        block_size=16,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        dtype=torch.bfloat16,
        kv_quant="fp8",
    )
    assert fp8_bytes == 2 * 2 * 16 * 4 * 64
    # NVFP4 uses head_dim/2 packed bytes + head_dim/16 scale bytes.
    nvfp4_bytes = bytes_per_block(
        block_size=16,
        num_layers=1,
        num_kv_heads=4,
        head_dim=64,
        dtype=torch.bfloat16,
        kv_quant="nvfp4",
    )
    assert nvfp4_bytes == 2 * 16 * 4 * (32 + 4)


def test_compute_num_blocks_and_estimate_for_device() -> None:
    gib = 1024**3
    # 80 GiB GPU, 60 GiB free (20 GiB used by weights), 85% target = 68 GiB -> 48 GiB left.
    blocks = compute_num_blocks_from_memory(
        free_bytes=60 * gib,
        total_bytes=80 * gib,
        block_bytes=1024 * 1024,  # 1 MiB per block
        gpu_memory_utilization=0.85,
        reserved_bytes=2 * gib,
    )
    assert blocks == 46 * 1024

    with pytest.raises(OutOfMemoryError, match="below min_blocks"):
        compute_num_blocks_from_memory(
            free_bytes=10 * gib,
            total_bytes=80 * gib,
            block_bytes=1024 * 1024,
            gpu_memory_utilization=0.85,
            min_blocks=16,
        )

    # Off CUDA without mem_info_fn returns fallback_blocks.
    assert (
        estimate_num_blocks_for_device(device="cpu", block_bytes=4096, fallback_blocks=321) == 321
    )
    # Injected mem_info_fn works in CPU tests and raises OOM when nothing fits.
    with pytest.raises(OutOfMemoryError, match="below min_blocks"):
        estimate_num_blocks_for_device(
            device="cuda",
            block_bytes=1024 * 1024,
            gpu_memory_utilization=0.5,
            mem_info_fn=lambda: (8 * gib, 16 * gib),
        )


def test_estimate_num_blocks_injected_oom_and_success() -> None:
    gib = 1024**3
    ok = estimate_num_blocks_for_device(
        device="cuda",
        block_bytes=1024 * 1024,
        gpu_memory_utilization=0.75,
        mem_info_fn=lambda: (12 * gib, 16 * gib),
    )
    # target = 12 GiB, used = 4 GiB -> 8 GiB available = 8192 blocks.
    assert ok == 8192


def test_tier2_host_prefix_offload_and_bit_exact_promotion() -> None:
    prefix_cache = PrefixCache(block_size=4)
    pool = BlockPool(
        num_blocks=3,
        block_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        prefix_cache=prefix_cache,
        attention_backend="torch",
    )
    host_pool = HostBlockPool.for_device_pool(pool, num_blocks=6)
    pool.attach_host_pool(host_pool)
    cache = PagedKVCache(pool)

    # Prompt A fills 2 full blocks (8 tokens) + 1 partial token (9 tokens -> 3 blocks total).
    prompt_a = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    slot_a = cache.add_request_slot(prompt_token_ids=prompt_a)
    torch.manual_seed(0)
    k0 = torch.randn(9, 2, 8)
    v0 = torch.randn(9, 2, 8)
    k1 = torch.randn(9, 2, 8)
    v1 = torch.randn(9, 2, 8)
    cu = torch.tensor([0, 9], dtype=torch.int32)
    cache.append_kv_packed(k0, v0, cu, 0)
    cache.append_kv_packed(k1, v1, cu, 1)
    assert prefix_cache.num_cached == 2
    cache.remove_request(slot_a)
    assert prefix_cache.num_evictable == 2

    # Prompt B allocates all 3 GPU blocks, evicting both of A's cached blocks to host RAM.
    prompt_b = [20, 21, 22, 23, 24, 25, 26, 27, 28]
    slot_b = cache.add_request_slot(prompt_token_ids=prompt_b)
    kb = torch.zeros(9, 2, 8)
    vb = torch.zeros(9, 2, 8)
    cache.append_kv_packed(kb, vb, cu, 0)
    cache.append_kv_packed(kb, vb, cu, 1)
    assert host_pool.offload_count == 2
    assert host_pool.num_cached_prefix_blocks == 2
    cache.remove_request(slot_b)

    # Prompt A arrives again: misses GPU prefix cache, promotes both blocks from HostBlockPool!
    slot_c = cache.add_request_slot(prompt_token_ids=prompt_a)
    assert host_pool.promote_count == 2
    assert cache.seq_lens_list()[slot_c] == 8
    restored_blocks = cache._block_ids[slot_c]
    assert len(restored_blocks) == 2
    # Check bit-exact K/V bytes for both promoted blocks across both layers.
    got_k0 = torch.cat([pool.view(bid, 0)[0] for bid in restored_blocks], dim=0)
    got_v0 = torch.cat([pool.view(bid, 0)[1] for bid in restored_blocks], dim=0)
    got_k1 = torch.cat([pool.view(bid, 1)[0] for bid in restored_blocks], dim=0)
    got_v1 = torch.cat([pool.view(bid, 1)[1] for bid in restored_blocks], dim=0)
    assert torch.equal(got_k0, k0[:8])
    assert torch.equal(got_v0, v0[:8])
    assert torch.equal(got_k1, k1[:8])
    assert torch.equal(got_v1, v1[:8])


def test_swap_out_and_swap_in_preserve_exact_kv_and_mla_streams() -> None:
    mla_streams = [
        [StreamSpec("compressed_kv", 1, 16), StreamSpec("k_rope", 1, 4)],
    ]
    pool = BlockPool(
        num_blocks=4,
        block_size=4,
        num_layers=1,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
        attention_backend="torch",
        layer_streams=mla_streams,
    )
    host_pool = HostBlockPool.for_device_pool(pool, num_blocks=4)
    pool.attach_host_pool(host_pool)
    cache = PagedKVCache(pool)

    slot = cache.add_request_slot()
    torch.manual_seed(7)
    comp = torch.randn(6, 1, 16)
    rope = torch.randn(6, 1, 4)
    cu = torch.tensor([0, 6], dtype=torch.int32)
    cache.append_stream_packed(comp, cu, 0, "compressed_kv")
    cache.append_stream_packed(rope, cu, 0, "k_rope")
    assert pool.num_free_blocks == 2

    swapped = cache.swap_out_slot(slot)
    assert cache.batch_size == 0
    assert pool.num_free_blocks == 4
    assert host_pool.swap_out_count == 2

    # Overwrite GPU storage with zeros before swapping back in.
    pool.storage_for_stream(0, "compressed_kv").zero_()
    pool.storage_for_stream(0, "k_rope").zero_()

    restored_slot = cache.swap_in_slot(swapped)
    assert cache.seq_lens_list()[restored_slot] == 6
    assert host_pool.swap_in_count == 2
    assert host_pool.num_free_blocks == host_pool.num_blocks
    bids = cache._block_ids[restored_slot]
    got_comp = torch.cat([pool.storage_for_stream(0, "compressed_kv")[b] for b in bids], dim=0)[:6]
    got_rope = torch.cat([pool.storage_for_stream(0, "k_rope")[b] for b in bids], dim=0)[:6]
    assert torch.equal(got_comp, comp)
    assert torch.equal(got_rope, rope)
