"""FlashInfer paged-attention backend for mini-infer.

[FlashInfer](https://github.com/flashinfer-ai/flashinfer) is the kernel
library that powers vLLM and SGLang. It exposes paged attention with
the same `(num_pages, page_size, num_kv_heads, head_dim)` NHD layout
mini-infer's bf16 `BlockPool._storage` already uses, and is selectable
via `attention_backend="flashinfer"` on the engine.

A single `BatchPrefillWithPagedKVCacheWrapper` and
`BatchDecodeWithPagedKVCacheWrapper` share one persistent 256 MiB
uint8 workspace buffer per process, lazy-initialized on first use.
`plan()` runs once per step: the paged cache builds its page index once
per step, and `flashinfer_attention_forward` plans again only when that
index, the query boundaries or the attention parameters changed. A plan
per layer made the host wait for the GPU several times per layer.
`run()` executes the attention math against the paged K/V cache, once
per layer.

CUDA-only. Imports are guarded so non-CUDA installs (M1, CI) still
load this module without flashinfer-python installed.
"""

from __future__ import annotations

from typing import Any

import torch

from mini_infer.cache.paged_kv_cache import PagedKVCache, StaticStep
from mini_infer.device import is_cuda_device, require_cuda_device

try:
    import flashinfer  # type: ignore[import-not-found]

    _FLASHINFER_AVAILABLE = True
except ImportError:  # macOS / no-CUDA / linux without the wheel installed
    _FLASHINFER_AVAILABLE = False
    flashinfer = None


# Runtime toggle for A/B benchmarking on the same model load. When True,
# `supports_flashinfer_backend` reports False even on CUDA, forcing
# `packed_attention_forward` through the flash-attn paths. Mirrors the
# `_FUSED_DISABLED_FOR_BENCH` pattern in `turbo_kernel.py`.
_FLASHINFER_DISABLED_FOR_BENCH = False

# Persistent workspace shared by the prefill and decode wrappers, allocated
# lazily on first use so non-CUDA imports stay free. A captured step plans its
# split-KV buffers for the largest grid of its shape, and that grid grows with
# the SM count: on a B200 the 512-token bucket of the prefill graph asks for
# 136 MB, more than FlashInfer's default of 128 MiB.
_WORKSPACE_BYTES = 256 * 1024 * 1024
_SECONDARY_WORKSPACE_BYTES = 256 * 1024 * 1024
_workspace_buffer: torch.Tensor | None = None
# Eager wrappers are keyed by `(kv_class, is_decode, shape_key)`.
# A model with multiple window or head shapes (such as Gemma 3 and Gemma 4)
# gets a dedicated 64 MiB workspace for each extra shape so alternating layers
# keep their plans cached without overwriting each other.
_prefill_wrappers: dict[tuple[Any, ...], Any] = {}
_decode_wrapper: Any = None
# Last plan per workspace id: (wrapper, page indptr tensor, layout serial,
# query boundaries, attention parameters). `_last_plan` mirrors the latest
# entry so tests that reset `_last_plan = None` clear all cached plans.
_last_plan: tuple[Any, torch.Tensor, int, tuple[int, ...], tuple[Any, ...]] | None = None
_last_plans: dict[int, tuple[Any, torch.Tensor, int, tuple[int, ...], tuple[Any, ...]]] = {}
# Fixed-buffer wrappers of the captured steps, by (KV class, slots, rows, capacity, shape_key).
_graph_wrappers: dict[tuple[Any, ...], Any] = {}
# Dedicated secondary workspaces per extra (window, num_kv_heads, head_dim) key so
# full-attention, sliding-window, and heterogeneous-KV graph wrappers keep separate metadata.
_window_workspaces: dict[Any, torch.Tensor] = {}


def _plan_slot(wrapper: Any) -> int:
    """Return the workspace slot id that holds this wrapper's plan metadata."""
    ws = getattr(wrapper, "_float_workspace_buffer", None)
    return id(ws) if ws is not None else id(wrapper)


def _record_plan(
    wrapper: Any,
    indptr: torch.Tensor,
    serial: int,
    qo_indptr: tuple[int, ...],
    params: tuple[Any, ...],
) -> None:
    global _last_plan
    entry = (wrapper, indptr, serial, qo_indptr, params)
    _last_plans[_plan_slot(wrapper)] = entry
    _last_plan = entry


def _planned(
    wrapper: Any,
    indptr: torch.Tensor,
    serial: int,
    qo_indptr: tuple[int, ...],
    params: tuple[Any, ...],
) -> bool:
    """Return True when `wrapper` holds the plan for this page index and parameters."""
    if _last_plan is None:
        _last_plans.clear()
        return False
    last = _last_plans.get(_plan_slot(wrapper))
    return (
        last is not None
        and last[0] is wrapper
        and last[1] is indptr
        and last[2] == serial
        and last[3] == qo_indptr
        and last[4] == params
    )


def _wrapper_key(kv_quant: str | None) -> str:
    """Return the prefill-wrapper key: the KV storage class of the pool.

    In one class the (q, kv) dtypes never change, so the first-plan backend stays correct.
    """
    return kv_quant if kv_quant is not None else "default"


def _graph_wrapper_for_window(
    device: torch.device,
    kv_quant: str | None,
    step: StaticStep,
    window: int | None = None,
    shape_key: tuple[int, int] | None = None,
) -> Any:
    """Return the fixed-buffer FlashInfer wrapper for a captured static step, window, and shape."""
    global _workspace_buffer
    if _workspace_buffer is None:
        _workspace_buffer = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    assert flashinfer is not None  # _FLASHINFER_AVAILABLE checked at call site
    ws_key: Any = (window, shape_key) if shape_key is not None else window
    key = (_wrapper_key(kv_quant), step.slots, step.rows, step.capacity, ws_key)
    wrapper = _graph_wrappers.get(key)
    if wrapper is None:
        use_primary = window is None and (
            not _window_workspaces
            or not any(k[4] != ws_key and k[0] == _wrapper_key(kv_quant) for k in _graph_wrappers)
        )
        if use_primary:
            ws = _workspace_buffer
        else:
            win_ws = _window_workspaces.get(ws_key)
            if win_ws is None or win_ws.device != device:
                ws_bytes = (
                    _WORKSPACE_BYTES if step.rows > step.slots else _SECONDARY_WORKSPACE_BYTES
                )
                win_ws = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
                _window_workspaces[ws_key] = win_ws
            ws = win_ws
        is_decode_graph = step.rows == step.slots
        backend = "fa2" if is_decode_graph else "auto"
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws,
            kv_layout="NHD",
            backend=backend,
            use_cuda_graph=True,
            qo_indptr_buf=torch.empty(step.slots + 1, dtype=torch.int32, device=device),
            paged_kv_indptr_buf=torch.empty(step.slots + 1, dtype=torch.int32, device=device),
            paged_kv_indices_buf=torch.empty(step.capacity, dtype=torch.int32, device=device),
            paged_kv_last_page_len_buf=torch.empty(step.slots, dtype=torch.int32, device=device),
        )
        _graph_wrappers[key] = wrapper
    return wrapper


def _graph_wrapper(device: torch.device, kv_quant: str | None, step: StaticStep) -> Any:
    """Return the default full-attention fixed-buffer FlashInfer wrapper."""
    return _graph_wrapper_for_window(device, kv_quant, step, window=None)


_DEFAULT_GRAPH_WRAPPER = _graph_wrapper


def supports_flashinfer_backend(device: torch.device | str) -> bool:
    """Whether the FlashInfer paged-attention backend can run on this device.

    Today: CUDA + flashinfer-python only. Non-CUDA falls through to the
    PyTorch reference path inside `packed_attention_forward`.
    `_FLASHINFER_DISABLED_FOR_BENCH` overrides to False for A/B benchmarks.
    """
    if _FLASHINFER_DISABLED_FOR_BENCH:
        return False
    if not _FLASHINFER_AVAILABLE:
        return False
    return is_cuda_device(device)


def _ensure_wrappers_for_shape(
    device: torch.device,
    kv_quant: str | None,
    *,
    is_decode: bool = False,
    shape_key: tuple[Any, ...] = (),
) -> tuple[Any, Any]:
    """Lazy-initialize persistent workspace and per-shape wrapper instances."""
    global _workspace_buffer, _decode_wrapper
    if _workspace_buffer is None:
        _workspace_buffer = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    assert flashinfer is not None  # _FLASHINFER_AVAILABLE checked at call site
    kv_class = _wrapper_key(kv_quant)
    key = (kv_class, is_decode, shape_key)
    if key not in _prefill_wrappers:
        has_sibling = any(k[0] == kv_class and k[1] == is_decode for k in _prefill_wrappers)
        ws = (
            torch.empty(_SECONDARY_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            if has_sibling
            else _workspace_buffer
        )
        backend = "fa2" if is_decode else "auto"
        _prefill_wrappers[key] = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, kv_layout="NHD", backend=backend
        )
    if _decode_wrapper is None:
        _decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _workspace_buffer, kv_layout="NHD"
        )
    return _prefill_wrappers[key], _decode_wrapper


def _ensure_wrappers(device: torch.device, kv_quant: str | None) -> tuple[Any, Any]:
    """Lazy-initialize the default persistent workspace and wrapper instances."""
    return _ensure_wrappers_for_shape(device, kv_quant)


_DEFAULT_ENSURE_WRAPPERS = _ensure_wrappers


def flashinfer_attention_forward(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    window: int | None = None,
) -> torch.Tensor:
    """Paged attention via FlashInfer.

    Same contract as `_packed_attention_paged_flash` in `packed_attention.py`:
    given `q` packed across requests and a `PagedKVCache`, produce the
    causal-masked attention output. Routes through FlashInfer's
    decode-only wrapper if all q_lens == 1, otherwise through the
    prefill wrapper (which handles mixed prefill/decode batches via
    `qo_indptr`).

    Args:
        q: `(total_q, num_q_heads, head_dim)` bf16/fp16 packed across
            requests. Must be CUDA-resident and contiguous.
        cache: `PagedKVCache` whose underlying pool is uncompressed
            (FlashInfer reads K/V directly from the bf16 storage).
        layer_idx: which layer's K/V to attend over.
        cu_seqlens_q: `(B+1,)` int cumulative q boundaries.
        softmax_scale: typically `1/sqrt(head_dim)`.
        window: when set, enables sliding-window attention via
            FlashInfer's `window_left=window-1` plan arg (each query
            attends to the most recent `window` keys). `None` =
            full causal.

    Returns:
        `(total_q, num_q_heads, head_dim)` attention output.
    """
    if not _FLASHINFER_AVAILABLE:
        raise RuntimeError(
            "flashinfer-python not installed; install via the [cuda] extra "
            "or use a different attention_backend"
        )
    require_cuda_device(q.device, "FlashInfer paged attention")

    if cache._pool.kv_quant not in (None, "fp8", "nvfp4"):
        raise RuntimeError(
            f"FlashInfer backend supports kv_quant in (None, 'fp8', 'nvfp4'); "
            f"got {cache._pool.kv_quant!r}."
        )

    device = q.device
    num_q_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = cache._pool.num_kv_heads_for_layer(layer_idx)
    page_size = cache._pool.block_size

    qo_indptr_list = tuple(cache.cu_seqlens_q_list(cu_seqlens_q))
    is_decode = len(qo_indptr_list) > 1 and all(
        qo_indptr_list[i + 1] - qo_indptr_list[i] == 1 for i in range(len(qo_indptr_list) - 1)
    )
    step = cache.static_step
    if step is not None:
        # A captured step runs on a wrapper with fixed buffers for its shape and window.
        if _graph_wrapper is _DEFAULT_GRAPH_WRAPPER:
            shape_pair = (num_kv_heads, head_dim)
            prefill_wrapper = _graph_wrapper_for_window(
                device, cache._pool.kv_quant, step, window=window, shape_key=shape_pair
            )
        else:
            prefill_wrapper = _graph_wrapper(device, cache._pool.kv_quant, step)
        decode_wrapper = None
    else:
        shape_key = (window, num_q_heads, num_kv_heads, head_dim)
        if _ensure_wrappers is _DEFAULT_ENSURE_WRAPPERS:
            prefill_wrapper, decode_wrapper = _ensure_wrappers_for_shape(
                device, cache._pool.kv_quant, is_decode=is_decode, shape_key=shape_key
            )
        else:
            prefill_wrapper, decode_wrapper = _ensure_wrappers(device, cache._pool.kv_quant)

    # The CSR page index triple that FlashInfer wants, built by the cache once
    # per step and shared by every layer (see `PagedKVCache.page_index`).
    paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len = cache.page_index(device)

    # Layer slice. For uncompressed pools the storage is bf16; for fp8
    # pools we read from `_fp8_storage` and pass per-head scales to
    # FlashInfer's run() so the kernel dequants on-the-fly. For nvfp4
    # pools we additionally pass per-block FP8 scales via `kv_cache_sf`
    # (the V side has TRT-LLM's 4-token swizzle baked in by the writer).
    kv_cache_sf: tuple[torch.Tensor, torch.Tensor] | None = None
    if cache._pool.kv_quant == "fp8":
        assert cache._pool._fp8_storage is not None
        assert cache._pool._fp8_scales is not None
        k_cache = cache._pool._fp8_storage[layer_idx, 0]
        v_cache = cache._pool._fp8_storage[layer_idx, 1]
        kv_data_type: torch.dtype = torch.float8_e4m3fn
        # Read cached host scales to avoid per-layer GPU syncs.
        host_scales = cache._pool._fp8_scales_host[layer_idx]
        k_scale: float | None = (
            host_scales[0]
            if host_scales[0] is not None
            else float(cache._pool._fp8_scales[layer_idx, 0].max().item())
        )
        v_scale: float | None = (
            host_scales[1]
            if host_scales[1] is not None
            else float(cache._pool._fp8_scales[layer_idx, 1].max().item())
        )
    elif cache._pool.kv_quant == "nvfp4":
        assert cache._pool._nvfp4_storage is not None
        assert cache._pool._nvfp4_block_scales is not None
        assert cache._pool._nvfp4_global_sf is not None
        assert cache._pool._nvfp4_initialized is not None
        k_cache = cache._pool._nvfp4_storage[layer_idx, 0]
        v_cache = cache._pool._nvfp4_storage[layer_idx, 1]
        kv_cache_sf = (
            cache._pool._nvfp4_block_scales[layer_idx, 0],
            cache._pool._nvfp4_block_scales[layer_idx, 1],
        )
        # FlashInfer's plan() reads the packed-FP4 storage as uint8.
        kv_data_type = torch.uint8
        host_sf = cache._pool._nvfp4_global_sf_host[layer_idx]
        if host_sf[0] is None or host_sf[1] is None:
            raise RuntimeError(
                f"NVFP4 attention before any K/V written for layer {layer_idx}; "
                "the writer initializes per-(layer, side) global scales on first append."
            )
        k_scale = 1.0 / host_sf[0]
        v_scale = 1.0 / host_sf[1]
    else:
        k_cache, v_cache = cache._pool.storage_for_layer(layer_idx)
        kv_data_type = q.dtype
        k_scale = None
        v_scale = None
    kv_cache: tuple[torch.Tensor, torch.Tensor] | torch.Tensor = (k_cache, v_cache)

    # Always go through the prefill wrapper. FlashInfer's decode wrapper
    # is faster but only supports power-of-2 GQA group sizes (1, 2, 4,
    # 8, 16); models like Qwen2.5 use group_size=7 which the decode
    # kernel rejects. The prefill wrapper handles arbitrary group_size
    # via `qo_indptr` (q_len=1 per request collapses to the decode case
    # internally).
    _ = decode_wrapper
    # Reuse one plan per wrapper across all layers that share its parameters.
    params = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q.dtype,
        kv_data_type,
        window,
        softmax_scale,
    )
    serial = cache.layout_serial
    if not _planned(prefill_wrapper, paged_kv_indptr, serial, qo_indptr_list, params):
        if is_cuda_device(device) and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInfer plan() cannot run inside a CUDA graph capture; "
                "plan the static step before the capture (plan_static_step)"
            )
        qo_indptr = (
            step.qo_indptr if step is not None else torch.tensor(qo_indptr_list, dtype=torch.int32)
        )
        prefill_wrapper.plan(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            pos_encoding_mode="NONE",
            sm_scale=softmax_scale,
            q_data_type=q.dtype,
            kv_data_type=kv_data_type,
            window_left=(window - 1) if window is not None else -1,
        )
        _record_plan(
            prefill_wrapper,
            paged_kv_indptr,
            serial,
            qo_indptr_list,
            params,
        )
        if step is not None:
            step.plan_params = params
            step.plan_params_by_window[(window, num_kv_heads, head_dim)] = params
    if kv_cache_sf is not None:
        out: torch.Tensor = prefill_wrapper.run(
            q, kv_cache, k_scale=k_scale, v_scale=v_scale, kv_cache_sf=kv_cache_sf
        )
    elif k_scale is not None:
        out = prefill_wrapper.run(q, kv_cache, k_scale=k_scale, v_scale=v_scale)
    else:
        out = prefill_wrapper.run(q, kv_cache)
    return out


def flashinfer_paged_stream_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache: PagedKVCache,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    window: int | None = None,
) -> torch.Tensor:
    """Run FlashInfer paged attention directly over named-stream K and V pool tensors."""
    if not _FLASHINFER_AVAILABLE:
        raise RuntimeError(
            "flashinfer-python not installed; install via the [cuda] extra "
            "or use a different attention_backend"
        )
    require_cuda_device(q.device, "FlashInfer paged stream attention")

    device = q.device
    num_q_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = k_cache.shape[2]
    page_size = k_cache.shape[1]

    qo_indptr_list = tuple(cache.cu_seqlens_q_list(cu_seqlens_q))
    is_decode = len(qo_indptr_list) > 1 and all(
        qo_indptr_list[i + 1] - qo_indptr_list[i] == 1 for i in range(len(qo_indptr_list) - 1)
    )
    shape_key = (window, num_q_heads, num_kv_heads, head_dim)
    if _ensure_wrappers is _DEFAULT_ENSURE_WRAPPERS:
        prefill_wrapper, _ = _ensure_wrappers_for_shape(
            device, None, is_decode=is_decode, shape_key=shape_key
        )
    else:
        prefill_wrapper, _ = _ensure_wrappers(device, None)

    paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len = cache.page_index(device)
    params = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q.dtype,
        k_cache.dtype,
        window,
        softmax_scale,
    )
    serial = cache.layout_serial
    if not _planned(prefill_wrapper, paged_kv_indptr, serial, qo_indptr_list, params):
        qo_indptr = torch.tensor(qo_indptr_list, dtype=torch.int32)
        prefill_wrapper.plan(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            pos_encoding_mode="NONE",
            sm_scale=softmax_scale,
            q_data_type=q.dtype,
            kv_data_type=k_cache.dtype,
            window_left=(window - 1) if window is not None else -1,
        )
        _record_plan(prefill_wrapper, paged_kv_indptr, serial, qo_indptr_list, params)
    out: torch.Tensor = prefill_wrapper.run(q, (k_cache, v_cache))
    return out


def plan_static_step(cache: PagedKVCache, device: torch.device) -> None:
    """Plan every attention window of the static step on `cache` before replay.

    The first run of a captured step is eager and records the attention
    parameters per window on the step. A replay runs no Python, so this call
    plans each window's fixed-buffer wrapper before replay.
    """
    step = cache.static_step
    if step is None:
        raise RuntimeError("plan_static_step needs a static step in progress")
    if step.plan_params_by_window:
        all_params = tuple(step.plan_params_by_window.values())
    elif step.plan_params is not None:
        all_params = (step.plan_params,)
    else:
        return
    with torch.inference_mode():
        for params in all_params:
            (
                num_q_heads,
                num_kv_heads,
                head_dim,
                page_size,
                q_dtype,
                kv_dtype,
                window,
                softmax_scale,
            ) = params
            if _graph_wrapper is _DEFAULT_GRAPH_WRAPPER:
                wrapper = _graph_wrapper_for_window(
                    device,
                    cache._pool.kv_quant,
                    step,
                    window=window,
                    shape_key=(num_kv_heads, head_dim),
                )
            else:
                wrapper = _graph_wrapper(device, cache._pool.kv_quant, step)
            wrapper.plan(
                step.host_qo_indptr,
                step.host_indptr,
                step.indices,
                step.host_last_page_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                page_size,
                causal=True,
                pos_encoding_mode="NONE",
                sm_scale=softmax_scale,
                q_data_type=q_dtype,
                kv_data_type=kv_dtype,
                window_left=(window - 1) if window is not None else -1,
                non_blocking=True,
            )
            _record_plan(
                wrapper,
                step.indptr,
                cache.layout_serial,
                tuple(step.cu_seqlens_q),
                params,
            )
    if step.copy_done is not None:
        step.copy_done = torch.cuda.Event()  # type: ignore[no-untyped-call]
        step.copy_done.record()
