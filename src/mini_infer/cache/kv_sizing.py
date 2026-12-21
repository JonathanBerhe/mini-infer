"""Automatic KV-cache block sizing from available GPU memory.

Computes exact per-block byte sizes across uncompressed (homogeneous,
heterogeneous, and multi-stream MLA) and quantized (`fp8`, `nvfp4`, `turbo4`,
`turbo3`) pools, then sizes `num_blocks` from free VRAM after warmup.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from mini_infer.cache.block_pool import StreamSpec
from mini_infer.device import is_cuda_device
from mini_infer.exceptions import OutOfMemoryError

DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
DEFAULT_MIN_AUTO_BLOCKS = 16


def bytes_per_block(
    *,
    block_size: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    kv_quant: str | None = None,
    layer_kv_shape: Sequence[tuple[int, int]] | None = None,
    layer_streams: Sequence[Sequence[StreamSpec]] | None = None,
) -> int:
    """Return the exact storage bytes consumed by one KV block across all layers."""
    if block_size <= 0 or num_layers <= 0:
        raise ValueError(
            f"block_size ({block_size}) and num_layers ({num_layers}) must be positive"
        )
    elem_bytes = torch.empty((), dtype=dtype).element_size()

    if kv_quant is None:
        if layer_streams is not None:
            total = 0
            for streams in layer_streams:
                for spec in streams:
                    total += block_size * spec.num_kv_heads * spec.head_dim * elem_bytes
            return total
        shapes = (
            list(layer_kv_shape)
            if layer_kv_shape is not None
            else [(num_kv_heads, head_dim)] * num_layers
        )
        return sum(2 * block_size * kv_l * hd_l * elem_bytes for kv_l, hd_l in shapes)

    if kv_quant == "fp8":
        return num_layers * 2 * block_size * num_kv_heads * head_dim
    if kv_quant == "nvfp4":
        packed = head_dim // 2
        scales = head_dim // 16
        return num_layers * 2 * block_size * num_kv_heads * (packed + scales)
    if kv_quant == "turbo4":
        packed = (block_size * num_kv_heads * head_dim) // 2
        scales = num_kv_heads * head_dim * 2 * elem_bytes
        return num_layers * 2 * (packed + scales)
    if kv_quant == "turbo3":
        packed = (block_size * num_kv_heads * head_dim) // 2
        radii = block_size * num_kv_heads * elem_bytes
        return num_layers * 2 * (packed + radii)
    raise ValueError(f"unsupported kv_quant={kv_quant!r}")


def compute_num_blocks_from_memory(
    *,
    free_bytes: int,
    total_bytes: int,
    block_bytes: int,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    reserved_bytes: int = 0,
    min_blocks: int = DEFAULT_MIN_AUTO_BLOCKS,
    max_blocks: int | None = None,
) -> int:
    """Compute how many KV blocks fit inside the target GPU memory budget.

    `target_bytes = total_bytes * gpu_memory_utilization`. The budget left for
    the KV pool is `target_bytes - (total_bytes - free_bytes) - reserved_bytes`.
    Raises `OutOfMemoryError` when fewer than `min_blocks` fit.
    """
    if not 0.0 < gpu_memory_utilization <= 1.0:
        raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")
    if free_bytes < 0 or total_bytes <= 0 or free_bytes > total_bytes:
        raise ValueError(
            f"invalid memory figures: free_bytes={free_bytes}, total_bytes={total_bytes}"
        )
    if reserved_bytes < 0:
        raise ValueError(f"reserved_bytes must be >= 0, got {reserved_bytes}")
    if min_blocks < 1:
        raise ValueError(f"min_blocks must be >= 1, got {min_blocks}")

    used_bytes = total_bytes - free_bytes
    target_bytes = int(total_bytes * gpu_memory_utilization)
    available = target_bytes - used_bytes - reserved_bytes
    num_blocks = available // block_bytes
    if num_blocks < min_blocks:
        raise OutOfMemoryError(
            f"auto KV sizing found room for {max(0, num_blocks)} blocks "
            f"(available={available} bytes, block_bytes={block_bytes}), "
            f"below min_blocks={min_blocks}"
        )
    if max_blocks is not None:
        num_blocks = min(num_blocks, max_blocks)
    return int(num_blocks)


def estimate_num_blocks_for_device(
    *,
    device: str,
    block_bytes: int,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    reserved_bytes: int = 0,
    fallback_blocks: int = 1024,
    min_blocks: int = DEFAULT_MIN_AUTO_BLOCKS,
    max_blocks: int | None = None,
    mem_info_fn: Any | None = None,
) -> int:
    """Size `num_blocks` from CUDA free memory, or return `fallback_blocks` off CUDA.

    `mem_info_fn` allows CPU unit tests to inject `(free_bytes, total_bytes)`
    without a CUDA GPU.
    """
    if mem_info_fn is None and not is_cuda_device(device):
        return fallback_blocks
    if mem_info_fn is None:
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    else:
        free_bytes, total_bytes = mem_info_fn()
    return compute_num_blocks_from_memory(
        free_bytes=int(free_bytes),
        total_bytes=int(total_bytes),
        block_bytes=block_bytes,
        gpu_memory_utilization=gpu_memory_utilization,
        reserved_bytes=reserved_bytes,
        min_blocks=min_blocks,
        max_blocks=max_blocks,
    )
