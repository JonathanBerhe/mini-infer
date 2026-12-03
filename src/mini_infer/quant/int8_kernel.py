"""INT8-weight x bf16-activation matmul (W8A16) for the decode step, via Triton.

The naive ``Int8Linear.forward`` materializes the dequantized weight matrix
to HBM on every call (`W.to(bf16) * scales`) and then passes it to
``F.linear``. That round-trip burns the bandwidth savings of having the
weights stored as INT8.

``fused_w8a16_linear`` keeps the weights as INT8 in HBM for the shapes where
the weight bytes set the time: a decode step of up to `_DECODE_ROWS` rows.
One kernel serves it. `_w8a16_splitk_kernel` runs one program per (n-tile,
K split), loads int8 tiles, dequantizes them in registers and accumulates in
fp32; the K split gives enough programs in flight to keep the memory system
busy on the narrow shapes (`down_proj` of Qwen2.5-7B has N=3584 and
K=18944). Each program stores its partial sums and bumps a counter of its
n-tile; the program that arrives last sums the splits in a fixed order,
applies the per-channel scale and the bias, casts, and resets the counter.
So the result is deterministic, and one launch does the whole call, which
matters twice: in the decode graph every launch is a node, and in the eager
prefill every launch costs host time. On one H100 the kernel reads the int8
weights of the 7B MLP shapes at 2.1 to 2.25 TB/s, 1.6 to 1.7 times faster
than cuBLAS bf16.

Above `_DECODE_ROWS` rows (a prefill chunk) the GEMM is compute-bound and
the byte saving does not pay, so the weight is dequantized to the activation
dtype and cuBLAS runs it. A K that the tile does not divide takes the same
path.

Runs on CUDA; on CPU tensors only under `TRITON_INTERPRET=1`. Calls on
other devices fall back via the dispatch in ``Int8Linear.forward``.
"""

from __future__ import annotations

import dataclasses
import os

import torch

from mini_infer.device import is_cuda_device, require_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / no-CUDA installs typically lack triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


# Runtime toggle for benchmarking. When True, `supports_fused_kernel`
# reports False even on CUDA, forcing `Int8Linear.forward` to take the
# naive dequant-then-matmul path. The bench uses this to A/B fused vs
# naive on the same model load. Not a public API; internal-only knob.
_FUSED_DISABLED_FOR_BENCH = False

# The split-K kernel serves up to this many rows; `tl.dot` pads them to 16, 32 or 64.
_DECODE_ROWS = 64
# Medium batches up to this many rows use the 2D tiled W8A16 kernel without HBM dequant.
_TILED_MAX_ROWS = 512
# The split-K path aims at this many programs, about four per SM of an H100.
_DECODE_TARGET_PROGRAMS = 512
_TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_ORIG_GET_DEVICE_CAPABILITY = torch.cuda.get_device_capability
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}


@dataclasses.dataclass(frozen=True)
class DecodeTile:
    """The tile of the split-K decode kernel. `split_k=0` picks the split from the shape."""

    block_n: int = 128
    block_k: int = 128
    split_k: int = 0
    num_warps: int = 8
    num_stages: int = 3


# The tiles come from sweeps over the Qwen2.5-7B shapes at 1 to 16 rows, with
# the calls captured in a CUDA graph and the reduce in the kernel. Each pair
# is the one with the lowest per-layer time at 1 and 8 rows. On one H100 the
# best tiles are 64 wide with 4 warps: 104 us per layer at 8 rows against
# 127 us for the 128 by 128, 8-warp tile of the separate-reduce kernel. The
# long-K shape (`down_proj`, K=18944) wants two more pipeline stages, and the
# split from the shape is 4. On one B200 the best tiles are 128 wide with 4
# warps, and the long-K shape wants 64-wide K tiles and one more stage.
_HOPPER_TILE = DecodeTile(block_n=64, block_k=128, split_k=0, num_warps=4, num_stages=3)
_HOPPER_LONG_K_TILE = DecodeTile(block_n=64, block_k=128, split_k=0, num_warps=4, num_stages=5)
_BLACKWELL_TILE = DecodeTile(block_n=128, block_k=128, split_k=0, num_warps=4, num_stages=3)
_BLACKWELL_LONG_K_TILE = DecodeTile(block_n=128, block_k=64, split_k=0, num_warps=4, num_stages=4)
_LONG_K = 8192

# A tile set here wins over `decode_tile_for`; a bench swaps it to sweep the configurations.
_DECODE_TILE: DecodeTile | None = None

# The arrival counters of each weight, one int32 per n-tile, keyed by the
# weight's storage and tile count. They are zero between two calls: the last
# program of every n-tile resets its counter, so no call needs a memset. A
# weight that leaves and another that lands on the same address get a fresh
# zero tensor when their tile counts differ, and share a zero one otherwise.
_counters: dict[tuple[int, torch.device, int], torch.Tensor] = {}


def _cached_device_capability(device: torch.device | str) -> tuple[int, int]:
    """Return `(major, minor)` using a per-device cache when not monkeypatched."""
    if torch.cuda.get_device_capability is not _ORIG_GET_DEVICE_CAPABILITY:
        return torch.cuda.get_device_capability(device)
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = _ORIG_GET_DEVICE_CAPABILITY(idx)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def decode_tile_for(device: torch.device | str, k_dim: int) -> DecodeTile:
    """The tile for this GPU and this K: Blackwell gets its own, every other device the H100's."""
    if _DECODE_TILE is not None:
        return _DECODE_TILE
    long_k = k_dim >= _LONG_K
    if is_cuda_device(device) and torch.cuda.is_available():
        major, _ = _cached_device_capability(device)
        if major >= 10:
            return _BLACKWELL_LONG_K_TILE if long_k else _BLACKWELL_TILE
    return _HOPPER_LONG_K_TILE if long_k else _HOPPER_TILE


def split_k_for(k_dim: int, block_k: int, n_tiles: int) -> int:
    """The largest power-of-two split that lifts the program count toward the target.

    K must stay divisible by `split * block_k`, so every program sees whole
    tiles and the kernel needs no K mask.
    """
    split = 1
    while n_tiles * split < _DECODE_TARGET_PROGRAMS and k_dim % (split * 2 * block_k) == 0:
        split *= 2
    return split


def block_m_for(m_dim: int) -> int:
    """The smallest of 16, 32 and 64 that holds `m_dim` rows."""
    for block_m in (16, 32, 64):
        if m_dim <= block_m:
            return block_m
    raise ValueError(f"{m_dim} rows exceed the {_DECODE_ROWS} rows of the decode kernel")


def supports_fused_kernel(device: torch.device | str) -> bool:
    """Whether the fused W8A16 kernel can run on this device.

    Today: CUDA + Triton only. Non-CUDA falls back to the naive path
    inside ``Int8Linear.forward``. `_FUSED_DISABLED_FOR_BENCH` overrides
    the answer to False for A/B benchmarking.
    """
    if _FUSED_DISABLED_FOR_BENCH:
        return False
    if not _TRITON_AVAILABLE:
        return False
    return is_cuda_device(device)


def tile_counters(weight: torch.Tensor, n_tiles: int) -> torch.Tensor:
    """The zeroed arrival counters of `weight` for `n_tiles` column tiles.

    Allocate them before a CUDA graph capture (the eager warm-up of the
    decode graph does), so the captured kernel reads a tensor that outlives
    the graph.
    """
    key = (weight.data_ptr(), weight.device, n_tiles)
    counters = _counters.get(key)
    if counters is None:
        counters = torch.zeros(n_tiles, dtype=torch.int32, device=weight.device)
        _counters[key] = counters
    return counters


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _w8a16_splitk_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_ptr,
        part_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        counter_ptr,
        M,
        N,
        K_PER_SPLIT,
        SPLIT_K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ps,
        stride_pm,
        stride_pn,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_SPLIT_K: tl.constexpr,
    ) -> None:
        """One program per (n-tile, K split). Uses operand-A weight dequantization.

        When `IS_SPLIT_K=False` (split == 1), stores directly to `out_ptr` without
        a partial buffer or atomic counter.
        """
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        offs_xm = offs_m % M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_wn = offs_n % N
        offs_k = pid_s * K_PER_SPLIT + tl.arange(0, BLOCK_K)
        # Load weights as (BLOCK_N, BLOCK_K) for coalesced K reads and operand-A dequant.
        w_ptrs = w_ptr + (offs_wn[:, None] * stride_wn + offs_k[None, :] * stride_wk)
        x_ptrs = x_ptr + (offs_k[:, None] * stride_xk + offs_xm[None, :] * stride_xm)
        accumulator = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for _ in range(0, K_PER_SPLIT, BLOCK_K):
            w_int8 = tl.load(w_ptrs)
            x_chunk = tl.load(x_ptrs)
            accumulator = tl.dot(w_int8.to(x_chunk.dtype), x_chunk, accumulator)
            w_ptrs += BLOCK_K * stride_wk
            x_ptrs += BLOCK_K * stride_xk
        n_mask = offs_n < N
        tile_mask = n_mask[:, None] & (offs_m[None, :] < M)
        if not IS_SPLIT_K:
            scales = tl.load(scales_ptr + offs_n, mask=n_mask, other=0.0)
            total = accumulator * scales.to(tl.float32)[:, None]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
                total = total + bias.to(tl.float32)[:, None]
            tl.store(
                out_ptr + offs_m[None, :] * stride_om + offs_n[:, None] * stride_on,
                total.to(out_ptr.dtype.element_ty),
                mask=tile_mask,
            )
            return
        tile_offs = offs_m[None, :] * stride_pm + offs_n[:, None] * stride_pn
        tl.store(part_ptr + pid_s * stride_ps + tile_offs, accumulator, mask=tile_mask)
        # Every thread's partial is stored before one thread announces arrival.
        tl.debug_barrier()
        ticket = tl.atomic_add(counter_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLIT_K - 1:
            tl.debug_barrier()
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for split in range(0, SPLIT_K):
                # The partials of the other programs sit in L2, so read past L1.
                total += tl.load(
                    part_ptr + split * stride_ps + tile_offs,
                    mask=tile_mask,
                    other=0.0,
                    cache_modifier=".cg",
                )
            scales = tl.load(scales_ptr + offs_n, mask=n_mask, other=0.0)
            total = total * scales.to(tl.float32)[:, None]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
                total = total + bias.to(tl.float32)[:, None]
            tl.store(
                out_ptr + offs_m[None, :] * stride_om + offs_n[:, None] * stride_on,
                total.to(out_ptr.dtype.element_ty),
                mask=tile_mask,
            )
            tl.store(counter_ptr + pid_n, 0)

    @triton.jit  # type: ignore[untyped-decorator]
    def _w8a16_tiled_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ) -> None:
        """2D tiled W8A16 GEMM for medium batches without materializing bf16 weights."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_xm = tl.minimum(offs_m, M - 1)
        offs_wn = tl.minimum(offs_n, N - 1)
        offs_k = tl.arange(0, BLOCK_K)
        w_ptrs = w_ptr + (offs_wn[:, None] * stride_wn + offs_k[None, :] * stride_wk)
        x_ptrs = x_ptr + (offs_k[:, None] * stride_xk + offs_xm[None, :] * stride_xm)
        accumulator = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            w_int8 = tl.load(w_ptrs)
            x_chunk = tl.load(x_ptrs)
            accumulator = tl.dot(w_int8.to(x_chunk.dtype), x_chunk, accumulator)
            w_ptrs += BLOCK_K * stride_wk
            x_ptrs += BLOCK_K * stride_xk
        n_mask = offs_n < N
        tile_mask = n_mask[:, None] & (offs_m[None, :] < M)
        scales = tl.load(scales_ptr + offs_n, mask=n_mask, other=0.0)
        total = accumulator * scales.to(tl.float32)[:, None]
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
            total = total + bias.to(tl.float32)[:, None]
        tl.store(
            out_ptr + offs_m[None, :] * stride_om + offs_n[:, None] * stride_on,
            total.to(out_ptr.dtype.element_ty),
            mask=tile_mask,
        )


def fused_w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """INT8-weight x float-activation matmul. Output dtype matches x.

    Shapes:
        x:      `(..., K)` bf16/fp16. Any leading dims are flattened.
        weight: `(N, K)` int8 (PyTorch ``nn.Linear``-style row layout).
        scales: `(N,)`, broadcasts along K.
        bias:   `(N,)` or None.

    Returns:
        `(..., N)` in `x.dtype`. Same numerical contract as
        ``F.linear(x, weight.to(x.dtype) * scales[:, None], bias)``. Up to
        `_DECODE_ROWS` rows the split-K kernel reads the int8 weight as is;
        more rows, or a K that the tile does not divide, dequantize it and
        run cuBLAS.

    Runs on CPU tensors only under `TRITON_INTERPRET=1`.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton not available; cannot run fused W8A16 kernel")
    if not _TRITON_INTERPRET:
        require_cuda_device(x.device, "fused_w8a16_linear")
    if weight.dtype != torch.int8:
        raise ValueError(f"weight must be int8, got {weight.dtype}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"x.shape[-1]={x.shape[-1]} doesn't match weight.shape[1]={weight.shape[1]}"
        )

    # Flatten leading dims so the kernel sees a 2D x.
    orig_shape = x.shape
    k_dim = weight.shape[1]
    x_2d = x.reshape(-1, k_dim).contiguous()
    m_dim = x_2d.shape[0]
    n_dim = weight.shape[0]

    tile = decode_tile_for(x.device, k_dim)
    if m_dim > _TILED_MAX_ROWS or k_dim % tile.block_k != 0:
        w_dq = weight.to(x.dtype) * scales.to(x.dtype).unsqueeze(1)
        bias_dq = bias.to(x.dtype) if bias is not None else None
        return torch.nn.functional.linear(x, w_dq, bias_dq)

    # Scales / bias must match x's dtype so the dequant + accumulator match.
    scales_x = scales.to(x.dtype).contiguous()
    if bias is not None:
        bias_x: torch.Tensor = bias.to(x.dtype).contiguous()
        has_bias = True
    else:
        bias_x = scales_x
        has_bias = False
    out = torch.empty((m_dim, n_dim), dtype=x.dtype, device=x.device)
    if m_dim <= _DECODE_ROWS:
        _decode_split_k(x_2d, weight, scales_x, bias_x, has_bias, out, tile)
    else:
        _tiled_w8a16(x_2d, weight, scales_x, bias_x, has_bias, out, tile)
    return out.reshape(*orig_shape[:-1], n_dim)


def _tiled_w8a16(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    has_bias: bool,
    out: torch.Tensor,
    tile: DecodeTile,
) -> None:
    """2D tiled W8A16 GEMM for medium batches (`64 < M <= 512`)."""
    m_dim, k_dim = x_2d.shape
    n_dim = weight.shape[0]
    block_m = 64
    block_n = 128
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _w8a16_tiled_kernel[grid](
        x_2d,
        weight,
        scales,
        bias,
        out,
        m_dim,
        n_dim,
        k_dim,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=tile.block_k,
        HAS_BIAS=has_bias,
        num_warps=4,
        num_stages=tile.num_stages,
    )


def _decode_split_k(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    has_bias: bool,
    out: torch.Tensor,
    tile: DecodeTile,
) -> None:
    """One launch: partial sums per K split into fp32, and the last split writes `out`."""
    m_dim, k_dim = x_2d.shape
    n_dim = weight.shape[0]
    n_tiles = triton.cdiv(n_dim, tile.block_n)
    split = tile.split_k if tile.split_k > 0 else split_k_for(k_dim, tile.block_k, n_tiles)
    if k_dim % (split * tile.block_k) != 0:
        raise ValueError(f"K={k_dim} is not divisible by split {split} x block {tile.block_k}")
    is_split_k = split > 1
    if is_split_k:
        part = torch.empty((split, m_dim, n_dim), dtype=torch.float32, device=x_2d.device)
        counters = tile_counters(weight, n_tiles)
        stride_ps, stride_pm, stride_pn = part.stride(0), part.stride(1), part.stride(2)
    else:
        part = out
        counters = out
        stride_ps, stride_pm, stride_pn = 0, 0, 0
    _w8a16_splitk_kernel[(n_tiles, split)](
        x_2d,
        weight,
        part,
        scales,
        bias,
        out,
        counters,
        m_dim,
        n_dim,
        k_dim // split,
        split,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        stride_ps,
        stride_pm,
        stride_pn,
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m_for(m_dim),
        BLOCK_N=tile.block_n,
        BLOCK_K=tile.block_k,
        HAS_BIAS=has_bias,
        IS_SPLIT_K=is_split_k,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
