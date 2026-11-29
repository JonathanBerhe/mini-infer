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


_REGISTERED_OPS: PallasPagedOps | None = None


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


def _get_registered_ops() -> PallasPagedOps:
    """Register the three Pallas paged kernels as TorchTPU custom operators once."""
    global _REGISTERED_OPS
    if _REGISTERED_OPS is not None:
        return _REGISTERED_OPS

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
        return pallas_paged_attention(q, k_pages, v_pages, block_tables, lengths, interpret=False)

    def _prefill_fn(
        q: Any,
        k_pages: Any,
        v_pages: Any,
        block_tables: Any,
        lengths: Any,
    ) -> Any:
        return pallas_paged_prefill_attention(
            q, k_pages, v_pages, block_tables, lengths, interpret=False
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
            q, k_pages, v_pages, block_tables, lengths, q_lens, interpret=False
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

    _REGISTERED_OPS = PallasPagedOps(
        decode=jax_op("mini_infer::pallas_paged_decode")(_decode_fn),
        prefill=jax_op("mini_infer::pallas_paged_prefill")(_prefill_fn),
        mixed=jax_op("mini_infer::pallas_paged_mixed")(_mixed_fn),
    )
    return _REGISTERED_OPS


def ensure_torchtpu_pallas_ops_registered() -> PallasPagedOps:
    """Register the Pallas custom operators eagerly before `torch.compile` traces."""
    return _get_registered_ops()


def tpu_pallas_packed_attention_forward(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    *,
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

    resolved_ops = ops if ops is not None else _get_registered_ops()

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
