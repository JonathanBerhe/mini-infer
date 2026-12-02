"""TorchTPU bridge for the Pallas paged-attention kernels (ADR-060).

Wraps `pallas_paged_attention`, `pallas_paged_prefill_attention`, and
`pallas_paged_mixed_attention` with `torch.tpu.pallas.jax_op` so they accept
native PyTorch TPU tensors inside `packed_attention_forward`.

This module is safe to import without `torch_tpu` or `jax`. When either package
is missing, `supports_torchtpu_pallas_ops` returns False and no JAX code runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mini_infer.backends.tpu.pallas_mla_attention import (
    pallas_paged_mla_attention,
    supports_pallas_mla_attention,
)
from mini_infer.backends.tpu.pallas_paged_attention import (
    pallas_paged_attention,
    pallas_paged_mixed_attention,
    pallas_paged_prefill_attention,
    supports_pallas_paged_attention,
)
from mini_infer.device import is_tpu_device, tpu_is_available

if TYPE_CHECKING:
    from mini_infer.cache.paged_kv_cache import PagedKVCache


@dataclass(frozen=True)
class PallasPagedOps:
    """Callable triplet for decode, uniform prefill, and mixed paged attention."""

    decode: Callable[..., torch.Tensor]
    prefill: Callable[..., torch.Tensor]
    mixed: Callable[..., torch.Tensor]


_REGISTERED_OPS_BY_WINDOW: dict[int | None, PallasPagedOps] = {}
_REGISTERED_MLA_OPS: dict[float, Callable[..., torch.Tensor]] = {}


def _get_jax_op_decorator() -> Any | None:
    """Return `torch.tpu.pallas.jax_op` when TorchTPU exposes it, else `None`."""
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None and not tpu_is_available():
        return None
    tpu_mod = getattr(torch, "tpu", None)
    pallas_mod = getattr(tpu_mod, "pallas", None) if tpu_mod is not None else None
    jax_op = getattr(pallas_mod, "jax_op", None) if pallas_mod is not None else None
    return jax_op if callable(jax_op) else None


def supports_torchtpu_pallas_ops(device: torch.device | str | None = None) -> bool:
    """Whether the TorchTPU Pallas custom operators can run on `device`.

    Requires JAX (for the Pallas kernel definitions), `torch.tpu.pallas.jax_op`
    (from TorchTPU), and a TPU device when `device` is given.
    """
    if not supports_pallas_paged_attention():
        return False
    if device is not None and not is_tpu_device(device):
        return False
    return _get_jax_op_decorator() is not None


def _get_registered_ops(window: int | None = None) -> PallasPagedOps:
    """Register the three Pallas paged kernels for `window` once."""
    if window is not None and window <= 0:
        raise ValueError(f"window must be positive when set; got {window}")
    cached = _REGISTERED_OPS_BY_WINDOW.get(window)
    if cached is not None:
        return cached

    jax_op = _get_jax_op_decorator()
    if jax_op is None or not supports_pallas_paged_attention():
        raise RuntimeError(
            "TorchTPU Pallas operators require both `torch_tpu` and `jax` on a TPU host."
        )

    import jax

    def _decode_fn(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
    ) -> Any:
        return pallas_paged_attention(
            q, k_pages, v_pages, block_tables, lengths, window=window, interpret=False
        )

    def _prefill_fn(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
    ) -> Any:
        return pallas_paged_prefill_attention(
            q, k_pages, v_pages, block_tables, lengths, window=window, interpret=False
        )

    def _mixed_fn(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
        q_lens: Any,
    ) -> Any:
        return pallas_paged_mixed_attention(
            q, k_pages, v_pages, block_tables, lengths, q_lens, window=window, interpret=False
        )

    # `torch.tpu.pallas.jax_op` validates runtime annotations against `jax.Array`.
    # Assign real `jax.Array` objects here so PEP 563 string annotations never fail.
    _decode_fn.__annotations__ = {
        "q": jax.Array,
        "k_pages": jax.Array,
        "v_pages": jax.Array,
        "block_tables": jax.Array,
        "lengths": jax.Array,
        "return": jax.Array,
    }
    _prefill_fn.__annotations__ = {
        "q": jax.Array,
        "k_pages": jax.Array,
        "v_pages": jax.Array,
        "block_tables": jax.Array,
        "lengths": jax.Array,
        "return": jax.Array,
    }
    _mixed_fn.__annotations__ = {
        "q": jax.Array,
        "k_pages": jax.Array,
        "v_pages": jax.Array,
        "block_tables": jax.Array,
        "lengths": jax.Array,
        "q_lens": jax.Array,
        "return": jax.Array,
    }

    suffix = f"_w{window}" if window is not None else ""
    ops = PallasPagedOps(
        decode=jax_op(f"mini_infer::pallas_paged_decode{suffix}")(_decode_fn),
        prefill=jax_op(f"mini_infer::pallas_paged_prefill{suffix}")(_prefill_fn),
        mixed=jax_op(f"mini_infer::pallas_paged_mixed{suffix}")(_mixed_fn),
    )
    _REGISTERED_OPS_BY_WINDOW[window] = ops
    return ops


def ensure_torchtpu_pallas_ops_registered(window: int | None = None) -> PallasPagedOps:
    """Register the Pallas custom operators eagerly before `torch.compile` traces."""
    return _get_registered_ops(window=window)


def tpu_pallas_packed_attention_forward(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    *,
    window: int | None = None,
    ops: PallasPagedOps | None = None,
) -> torch.Tensor:
    """Run packed-varlen attention through the TorchTPU Pallas paged kernels.

    Reads K and V directly from `cache`'s `heads_first` block pool without
    materializing full sequences. Selects the specialized decode, uniform
    prefill, or mixed prefill/decode kernel from the step's per-request query
    lengths.

    Args:
        q: `(total_q, num_q_heads, head_dim)` packed queries.
        cache: `PagedKVCache` with `kv_layout="heads_first"`.
        layer_idx: Transformer layer index.
        cu_seqlens_q: `(batch_size + 1,)` cumulative query boundaries.
        softmax_scale: Attention score scale factor.
        window: Optional sliding window size (`None` for full causal).
        ops: Optional override for the three Pallas operators, used by CPU
            interpret-mode tests.

    Returns:
        `(total_q, num_q_heads, head_dim)` attention output.
    """
    if cache._pool.kv_layout != "heads_first":
        raise ValueError(
            "tpu_pallas attention requires BlockPool kv_layout='heads_first'; "
            f"got {cache._pool.kv_layout!r}"
        )

    k_pages, v_pages = cache.pool_storage_for_layer(layer_idx)
    q_in = q.to(k_pages.dtype) if q.dtype != k_pages.dtype else q
    default_scale = 1.0 / math.sqrt(q.shape[-1])
    if abs(softmax_scale - default_scale) > 1e-6:
        q_in = (q_in.float() * (softmax_scale / default_scale)).to(q_in.dtype)

    resolved_ops = ops if ops is not None else _get_registered_ops(window=window)

    # Static-step fast path (ADR-060 Phase 3): read pre-padded `block_tables`
    # and `seq_lens` directly with zero Python loops or dynamic allocations, so
    # `torch.compile(backend="tpu")` captures the whole decode step cleanly.
    static_step = cache.static_step
    if (
        static_step is not None
        and static_step.block_tables is not None
        and static_step.seq_lens is not None
        and static_step.rows == static_step.slots
    ):
        out = resolved_ops.decode(
            q_in, k_pages, v_pages, static_step.block_tables, static_step.seq_lens
        )
        return out.to(q.dtype)

    cu_q = cache.cu_seqlens_q_list(cu_seqlens_q)
    batch_size = len(cu_q) - 1
    if batch_size == 0 or q.shape[0] == 0:
        return torch.empty_like(q)

    q_lens_list = [cu_q[i + 1] - cu_q[i] for i in range(batch_size)]
    block_tables = cache.block_table_padded(q.device, dtype=torch.int32)
    lengths = cache.seq_lens_tensor(q.device, dtype=torch.int32)

    if all(q_len == 1 for q_len in q_lens_list):
        out = resolved_ops.decode(q_in, k_pages, v_pages, block_tables, lengths)
        return out.to(q.dtype)

    if len(set(q_lens_list)) == 1 and q_lens_list[0] > 1:
        q_len = q_lens_list[0]
        q_4d = q_in.reshape(batch_size, q_len, q.shape[1], q.shape[2])
        out_4d = resolved_ops.prefill(q_4d, k_pages, v_pages, block_tables, lengths)
        return out_4d.reshape(q.shape).to(q.dtype)

    max_q_len = max(q_lens_list)
    q_padded = torch.zeros(
        (batch_size, max_q_len, q.shape[1], q.shape[2]),
        dtype=q_in.dtype,
        device=q.device,
    )
    for req_idx, q_len in enumerate(q_lens_list):
        if q_len > 0:
            start = cu_q[req_idx]
            q_padded[req_idx, :q_len] = q_in[start : start + q_len]

    q_lens_tensor = torch.tensor(q_lens_list, dtype=torch.int32, device=q.device)
    out_padded = resolved_ops.mixed(
        q_padded, k_pages, v_pages, block_tables, lengths, q_lens_tensor
    )

    out = torch.empty_like(q)
    for req_idx, q_len in enumerate(q_lens_list):
        if q_len > 0:
            start = cu_q[req_idx]
            out[start : start + q_len] = out_padded[req_idx, :q_len].to(q.dtype)
    return out


def _get_registered_mla_op(rms_norm_eps: float = 1e-6) -> Callable[..., torch.Tensor]:
    """Register the Pallas absorbed-MLA decode operator for `rms_norm_eps` once."""
    cached = _REGISTERED_MLA_OPS.get(rms_norm_eps)
    if cached is not None:
        return cached

    jax_op = _get_jax_op_decorator()
    if jax_op is None or not supports_pallas_mla_attention():
        raise RuntimeError(
            "TorchTPU Pallas MLA operator requires both `torch_tpu` and `jax` on a TPU host."
        )

    import jax

    def _mla_decode_fn(
        q_nope_abs: Any,
        q_pe: Any,
        kv_latent_pages: Any,
        k_rope_pages: Any,
        kv_norm_weight: Any,
        block_tables: Any,
        lengths: Any,
    ) -> Any:
        # Callers fold `softmax_scale` into `q_nope_abs` and `q_pe`, so `scale=1.0`.
        return pallas_paged_mla_attention(
            q_nope_abs,
            q_pe,
            kv_latent_pages,
            k_rope_pages,
            kv_norm_weight,
            block_tables,
            lengths,
            scale=1.0,
            rms_norm_eps=rms_norm_eps,
            interpret=False,
        )

    _mla_decode_fn.__annotations__ = {
        "q_nope_abs": jax.Array,
        "q_pe": jax.Array,
        "kv_latent_pages": jax.Array,
        "k_rope_pages": jax.Array,
        "kv_norm_weight": jax.Array,
        "block_tables": jax.Array,
        "lengths": jax.Array,
        "return": jax.Array,
    }

    eps_tag = f"{rms_norm_eps:.0e}".replace("-", "m").replace("+", "p").replace(".", "_")
    op: Callable[..., torch.Tensor] = jax_op(f"mini_infer::pallas_paged_mla_decode_{eps_tag}")(
        _mla_decode_fn
    )
    _REGISTERED_MLA_OPS[rms_norm_eps] = op
    return op


def ensure_torchtpu_mla_op_registered(rms_norm_eps: float = 1e-6) -> Callable[..., torch.Tensor]:
    """Register the Pallas MLA custom operator eagerly before `torch.compile` traces."""
    return _get_registered_mla_op(rms_norm_eps=rms_norm_eps)


def tpu_pallas_mla_decode_forward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_b_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    *,
    num_heads_local: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    softmax_scale: float,
    rms_norm_eps: float,
    mla_op: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run absorbed paged MLA decode directly on `"heads_first"` streams on TPU.

    Args:
        q_nope: `(total_q, num_heads_local, qk_nope_head_dim)`.
        q_pe: `(total_q, num_heads_local, qk_rope_head_dim)`.
        kv_b_weight: `(num_heads_local * (qk_nope_head_dim + v_head_dim), kv_lora_rank)`.
        kv_norm_weight: `(kv_lora_rank,)` weight of `kv_a_layernorm`.
        cache: `PagedKVCache` with `"kv_latent"` and `"k_rope"` streams in `"heads_first"`.
        layer_idx: Transformer layer index.
        num_heads_local: Local attention head count on this rank.
        qk_nope_head_dim: Non-rotary Q/K head dim.
        v_head_dim: Value head dim.
        softmax_scale: Attention score scale factor.
        rms_norm_eps: Epsilon of `kv_a_layernorm`.
        mla_op: Optional override for CPU interpret-mode unit tests.

    Returns:
        `(total_q, num_heads_local, v_head_dim)` attention output.
    """
    if cache._pool.kv_layout != "heads_first":
        raise ValueError(
            "tpu_pallas MLA requires BlockPool kv_layout='heads_first'; "
            f"got {cache._pool.kv_layout!r}"
        )

    kv_latent_pages = cache._pool.storage_for_stream(layer_idx, "kv_latent")
    k_rope_pages = cache._pool.storage_for_stream(layer_idx, "k_rope")
    pool_dtype = kv_latent_pages.dtype

    kv_lora_rank = kv_b_weight.shape[1]
    kv_b_view = kv_b_weight.view(num_heads_local, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    w_uk = kv_b_view[:, :qk_nope_head_dim, :]  # (H, qk_nope, L)
    w_uv = kv_b_view[:, qk_nope_head_dim:, :]  # (H, v_dim, L)

    # Fold W_UK and softmax_scale into the queries.
    q_nope_abs = torch.einsum("qhd,hdl->qhl", q_nope.to(w_uk.dtype), w_uk)
    q_nope_abs = (q_nope_abs.float() * softmax_scale).to(pool_dtype)
    q_pe_scaled = (q_pe.float() * softmax_scale).to(pool_dtype)
    norm_w = kv_norm_weight.reshape(1, kv_lora_rank).to(pool_dtype)

    resolved_op = mla_op if mla_op is not None else _get_registered_mla_op(rms_norm_eps)

    static_step = cache.static_step
    if (
        static_step is not None
        and static_step.block_tables is not None
        and static_step.seq_lens is not None
        and static_step.rows == static_step.slots
    ):
        block_tables = static_step.block_tables
        lengths = static_step.seq_lens
    else:
        block_tables = cache.block_table_padded(q_nope.device, dtype=torch.int32)
        lengths = cache.seq_lens_tensor(q_nope.device, dtype=torch.int32)

    out_latent = resolved_op(
        q_nope_abs,
        q_pe_scaled,
        kv_latent_pages,
        k_rope_pages,
        norm_w,
        block_tables,
        lengths,
    )
    out = torch.einsum("qhl,hvl->qhv", out_latent.to(w_uv.dtype), w_uv)
    return out.to(q_nope.dtype)
