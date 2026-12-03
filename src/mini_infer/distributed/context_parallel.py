"""Prefill Context Parallelism via causal Ring Attention.

Splits a long prompt sequence across `cp_size` ranks along the sequence axis.
Each rank keeps its local query chunk and rotates key/value chunks around the
ring while accumulating attention outputs with exact online log-sum-exp (LSE)
merging. Causal blocks strictly in the future (`kv_rank > cp_rank`) are skipped.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import Tensor

from mini_infer.distributed.group import is_initialized


def _expand_kv_heads(x: Tensor, num_q_heads: int) -> Tensor:
    """Repeat KV heads along dim 1 to match `num_q_heads` for GQA."""
    num_kv_heads = x.shape[1]
    if num_kv_heads == num_q_heads:
        return x
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    repeats = num_q_heads // num_kv_heads
    return x.repeat_interleave(repeats, dim=1)


def _attention_block_lse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sm_scale: float,
    causal_local: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute unnormalized block attention output, block max, and block LSE in fp32.

    `q` has shape `(B, H_q, S_q, D)`, `k` and `v` have shape `(B, H_kv, S_k, D)`.
    Returns `(out_unnorm, m_blk, lse_blk)` where `out_unnorm` equals
    `sum_j exp(score_j - m_blk) * v_j`.
    """
    num_q_heads = q.shape[1]
    k_exp = _expand_kv_heads(k, num_q_heads)
    v_exp = _expand_kv_heads(v, num_q_heads)

    scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * sm_scale
    if causal_local:
        sq, sk = scores.shape[-2], scores.shape[-1]
        mask = torch.triu(
            torch.ones((sq, sk), dtype=torch.bool, device=scores.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

    m_blk = scores.amax(dim=-1, keepdim=True)
    exp_scores = torch.exp(scores - m_blk)
    l_blk = exp_scores.sum(dim=-1, keepdim=True)
    lse_blk = m_blk + torch.log(l_blk)
    out_unnorm = torch.matmul(exp_scores, v_exp.float())
    return out_unnorm, m_blk, lse_blk


def _merge_online_softmax(
    out_acc: Tensor,
    lse_acc: Tensor,
    out_unnorm: Tensor,
    m_blk: Tensor,
    lse_blk: Tensor,
) -> tuple[Tensor, Tensor]:
    """Merge one attention block into the running normalized output and LSE."""
    new_lse = torch.logaddexp(lse_acc, lse_blk)
    prev_scale = torch.where(
        torch.isinf(lse_acc),
        torch.zeros_like(new_lse),
        torch.exp(lse_acc - new_lse),
    )
    blk_scale = torch.exp(m_blk - new_lse)
    merged_out = out_acc * prev_scale + out_unnorm * blk_scale
    return merged_out, new_lse


def ring_attention_prefill(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cp_rank: int = 0,
    cp_size: int = 1,
    cp_group: dist.ProcessGroup | None = None,
    causal: bool = True,
    sm_scale: float | None = None,
) -> Tensor:
    """Compute Ring Attention over local `(q, k, v)` chunks across `cp_size` ranks.

    Expects `q` of shape `(B, H_q, S_local, D)` and `k`, `v` of shape
    `(B, H_kv, S_local, D)`. At `cp_size == 1`, runs locally with zero
    collectives. When `cp_size > 1`, rotates `(k, v)` around `cp_group` using
    ring send/recv and skips future KV chunks under `causal=True`.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("ring_attention_prefill expects 4D (B, H, S, D) tensors")
    if cp_size < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}")
    if not (0 <= cp_rank < cp_size):
        raise ValueError(f"cp_rank must be in [0, {cp_size}), got {cp_rank}")

    scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else sm_scale
    out_acc = torch.zeros_like(q, dtype=torch.float32)
    lse_acc = torch.full(
        (q.shape[0], q.shape[1], q.shape[2], 1),
        float("-inf"),
        dtype=torch.float32,
        device=q.device,
    )

    if cp_size == 1:
        out_unnorm, m_blk, lse_blk = _attention_block_lse(
            q, k, v, sm_scale=scale, causal_local=causal
        )
        out_acc, _ = _merge_online_softmax(out_acc, lse_acc, out_unnorm, m_blk, lse_blk)
        return out_acc.to(q.dtype)

    if not is_initialized():
        raise RuntimeError(
            "ring_attention_prefill with cp_size > 1 requires an initialized process group"
        )

    cur_k = k.contiguous()
    cur_v = v.contiguous()
    send_to = (cp_rank + 1) % cp_size
    recv_from = (cp_rank - 1) % cp_size

    for step in range(cp_size):
        kv_rank = (cp_rank - step) % cp_size
        if not causal or kv_rank <= cp_rank:
            out_unnorm, m_blk, lse_blk = _attention_block_lse(
                q,
                cur_k,
                cur_v,
                sm_scale=scale,
                causal_local=causal and (kv_rank == cp_rank),
            )
            out_acc, lse_acc = _merge_online_softmax(out_acc, lse_acc, out_unnorm, m_blk, lse_blk)

        if step + 1 < cp_size:
            next_k = torch.empty_like(cur_k)
            next_v = torch.empty_like(cur_v)
            ops = [
                dist.P2POp(dist.isend, cur_k, send_to, group=cp_group),
                dist.P2POp(dist.isend, cur_v, send_to, group=cp_group),
                dist.P2POp(dist.irecv, next_k, recv_from, group=cp_group),
                dist.P2POp(dist.irecv, next_v, recv_from, group=cp_group),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            cur_k = next_k
            cur_v = next_v

    return out_acc.to(q.dtype)


def simulate_ring_attention_prefill(
    q_full: Tensor,
    k_full: Tensor,
    v_full: Tensor,
    *,
    cp_size: int,
    causal: bool = True,
    sm_scale: float | None = None,
) -> Tensor:
    """Run deterministic multi-rank Ring Attention in one process without sockets.

    Splits `(q_full, k_full, v_full)` into `cp_size` sequence chunks (supporting
    uneven lengths), executes the exact ring step loop and online LSE merge per
    simulated rank, and concatenates the output chunks along sequence dim `-2`.
    """
    if q_full.dim() != 4 or k_full.dim() != 4 or v_full.dim() != 4:
        raise ValueError("simulate_ring_attention_prefill expects 4D (B, H, S, D) tensors")
    if cp_size < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}")

    scale = (1.0 / math.sqrt(q_full.shape[-1])) if sm_scale is None else sm_scale
    q_chunks = list(torch.tensor_split(q_full, cp_size, dim=2))
    k_chunks = list(torch.tensor_split(k_full, cp_size, dim=2))
    v_chunks = list(torch.tensor_split(v_full, cp_size, dim=2))

    per_rank_outputs: list[Tensor] = []
    for cp_rank in range(cp_size):
        q_r = q_chunks[cp_rank]
        if q_r.shape[2] == 0:
            per_rank_outputs.append(q_r)
            continue
        out_acc = torch.zeros_like(q_r, dtype=torch.float32)
        lse_acc = torch.full(
            (q_r.shape[0], q_r.shape[1], q_r.shape[2], 1),
            float("-inf"),
            dtype=torch.float32,
            device=q_r.device,
        )
        for step in range(cp_size):
            kv_rank = (cp_rank - step) % cp_size
            if causal and kv_rank > cp_rank:
                continue
            k_src = k_chunks[kv_rank]
            v_src = v_chunks[kv_rank]
            if k_src.shape[2] == 0:
                continue
            out_unnorm, m_blk, lse_blk = _attention_block_lse(
                q_r,
                k_src,
                v_src,
                sm_scale=scale,
                causal_local=causal and (kv_rank == cp_rank),
            )
            out_acc, lse_acc = _merge_online_softmax(out_acc, lse_acc, out_unnorm, m_blk, lse_blk)
        per_rank_outputs.append(out_acc.to(q_r.dtype))

    return torch.cat(per_rank_outputs, dim=2)
