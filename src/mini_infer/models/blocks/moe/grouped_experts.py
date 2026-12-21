"""Routed MoE experts as two grouped matmuls over all (token, expert) pairs.

The per-expert loop in the MoE blocks gathers one expert's tokens, runs its
MLP and scatters the result back. That is about ten small launches per
expert, plus a host sync to learn which experts got any tokens. Here the
(token, expert) pairs are sorted by expert on the GPU and each projection
runs once over every expert's slice of the sorted rows. Nothing reads back
to the host, so the same code also runs inside a captured CUDA graph.

The weights must be stacked per expert: `gate_up` `(E, G, in)` and `down`
`(E, out, I)`. `G` is `I` for a plain MLP and `2I` for a gated one with the
gate rows first. Plain tensors (bf16) go through `functional.grouped_mm`;
`BlockFp8Weight`s (e4m3 with 128x128 block scales) go through
`fp8_grouped_kernel.block_fp8_grouped_mm`, a Triton kernel or, for many rows
on sm90 and sm100, a Gluon kernel. `BlockFp4Weight`s (packed e2m1 with one
scale per row and 32 columns) go through the Triton kernel of
`fp4_grouped_kernel.py`, with bf16 inputs or, when they carry e8m0 scales,
as W4A8 with e4m3 inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional

from mini_infer.device import is_hopper_or_newer_device, is_tpu_device
from mini_infer.models.blocks.moe.fp4_grouped_kernel import block_fp4_grouped_mm, quantize_e4m3_rows
from mini_infer.models.blocks.moe.fp8_grouped_kernel import block_fp8_grouped_mm

# Runtime toggle for benchmarking. When True, `supports_grouped_experts`
# reports False, so the blocks run their per-expert path. The bench uses it to
# A/B the two paths on one model load. Not a public API.
_DISABLED_FOR_BENCH = False


def supports_grouped_experts(device: torch.device | str, dtype: torch.dtype | None = None) -> bool:
    """Whether the MoE blocks route their experts through `grouped_expert_mlp`.

    On TPU, plain stacked weights take a static-shape XLA path with zero dynamic
    token counts or host syncs so `torch.compile(backend="tpu")` captures MoE
    layers cleanly. On CUDA, `functional.grouped_mm` runs CUTLASS grouped GEMMs
    on Hopper and Blackwell for bf16 inputs only. Older GPUs, CPU, and other
    CUDA dtypes keep the per-expert loop.
    """
    if _DISABLED_FOR_BENCH:
        return False
    if is_tpu_device(device):
        return True
    if not hasattr(functional, "grouped_mm"):
        return False
    if dtype is not None and dtype != torch.bfloat16:
        return False
    return is_hopper_or_newer_device(device)


@dataclass(frozen=True)
class BlockFp8Weight:
    """Stacked block-FP8 expert weights for `grouped_expert_mlp`.

    `weight` is `(E, N, K)` `float8_e4m3fn` and `scale` its fp32 scale per
    `block x block` tile, `(E, ceil(N / block), ceil(K / block))`.
    """

    weight: torch.Tensor
    scale: torch.Tensor
    block: int

    @property
    def shape(self) -> torch.Size:
        return self.weight.shape


@dataclass(frozen=True)
class BlockFp4Weight:
    """Stacked packed-FP4 expert weights for `grouped_expert_mlp`.

    `packed` is `(E, N, K / 2)` bytes, each holding two e2m1 values (the low
    nibble first), and `scale` its fp32 scale per row and `block` columns,
    `(E, N, K / block)`. With `e8m0_scale`, the same scales as e8m0 bytes,
    the matmuls run W4A8: each input is quantized to e4m3 first (ADR-043).
    """

    packed: torch.Tensor
    scale: torch.Tensor
    block: int
    e8m0_scale: torch.Tensor | None = None

    @property
    def shape(self) -> torch.Size:
        """`(E, N, K)`, the shape of the dequantized weights."""
        experts, rows, half_cols = self.packed.shape
        return torch.Size((experts, rows, half_cols * 2))


ExpertWeight = torch.Tensor | BlockFp8Weight | BlockFp4Weight


def _grouped_matmul(
    rows: torch.Tensor,
    weight: ExpertWeight,
    offs: torch.Tensor,
    row_experts: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """`(M, K)` sorted rows times their expert's `(N, K)` weight, `-> (M, N)`."""
    if isinstance(weight, BlockFp8Weight):
        return block_fp8_grouped_mm(
            rows,
            weight.weight,
            weight.scale,
            block=weight.block,
            row_experts=row_experts,
            group_ends=offs,
            num_experts=num_experts,
        )
    if isinstance(weight, BlockFp4Weight):
        if weight.e8m0_scale is not None:
            quantized, act_scale = quantize_e4m3_rows(rows)
            return block_fp4_grouped_mm(
                quantized,
                weight.packed,
                weight.e8m0_scale,
                block=weight.block,
                row_experts=row_experts,
                group_ends=offs,
                act_scale=act_scale,
                out_dtype=rows.dtype,
            )
        return block_fp4_grouped_mm(
            rows,
            weight.packed,
            weight.scale,
            block=weight.block,
            row_experts=row_experts,
            group_ends=offs,
            num_experts=num_experts,
        )
    return functional.grouped_mm(rows, weight.transpose(-2, -1), offs=offs)


# Cap active-expert weight gathering on TPU so 512-expert top-10 batches do not
# materialize multi-gigabyte `(tokens * top_k, inter, in)` tensors in HBM.
_TPU_MAX_GATHER_PAIRS = 64


def _tpu_static_expert_mlp(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_experts: int,
    expert_start: int = 0,
    accumulate_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Static-shape routed expert MLP for XLA/TPU with zero dynamic shapes or host syncs.

    Chooses between two static-shape formulations based on compile-time sizes:
    - When `tokens * top_k <= min(num_local, _TPU_MAX_GATHER_PAIRS)` (small
      decode batches): gather only the active experts so HBM reads scale with
      active pairs rather than every local expert.
    - Otherwise (larger batches or high pair counts): run batched einsums so
      each local expert weight matrix is read once with zero temporary weight
      duplication in HBM, then combine through the static `(tokens, num_local)`
      routing matrix.
    """
    tokens, top_k = topk_indices.shape
    num_local = gate_up.shape[0]
    result_dtype = out_dtype or x.dtype
    if tokens == 0:
        return x.new_zeros(0, down.shape[1], dtype=result_dtype)
    acc_dtype = accumulate_dtype or x.dtype

    local_ids = topk_indices - expert_start if expert_start else topk_indices
    partial = num_local != num_experts
    if partial:
        on_rank = (local_ids >= 0) & (local_ids < num_local)
        safe_ids = local_ids.clamp(0, num_local - 1)
        eff_weights = torch.where(on_rank, topk_weights, torch.zeros_like(topk_weights))
    else:
        safe_ids = local_ids
        eff_weights = topk_weights

    if tokens * top_k <= min(num_local, _TPU_MAX_GATHER_PAIRS):
        flat_ids = safe_ids.reshape(-1)
        x_rep = x[:, None, :].expand(tokens, top_k, x.shape[-1]).reshape(-1, x.shape[-1])
        w_gu = gate_up.index_select(0, flat_ids)
        gu_out = torch.bmm(w_gu, x_rep[:, :, None]).squeeze(-1)
        hidden = activation(gu_out)
        w_down = down.index_select(0, flat_ids)
        out_pairs = torch.bmm(w_down, hidden[:, :, None]).squeeze(-1)
        weighted = out_pairs.to(acc_dtype) * eff_weights.reshape(-1).to(acc_dtype)[:, None]
        return weighted.view(tokens, top_k, -1).sum(dim=1).to(result_dtype)

    gu_all = torch.einsum("ti,egi->etg", x, gate_up)
    hidden_all = activation(gu_all.reshape(-1, gu_all.shape[-1])).reshape(num_local, tokens, -1)
    out_all = torch.einsum("eti,eoi->eto", hidden_all, down)
    one_hot = functional.one_hot(safe_ids.to(torch.long), num_classes=num_local).to(acc_dtype)
    routing = (one_hot * eff_weights.to(acc_dtype)[:, :, None]).sum(dim=1)
    out = torch.einsum("te,eto->to", routing, out_all.to(acc_dtype))
    return out.to(result_dtype)


def grouped_expert_mlp(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_experts: int,
    expert_start: int = 0,
    accumulate_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Weighted sum of each token's routed experts, `(T, in)` -> `(T, out)`.

    `topk_indices` and `topk_weights` are `(T, k)`: global expert ids and
    their routing weights. `gate_up` and `down` hold this rank's experts,
    global ids `[expert_start, expert_start + E)`. When `num_experts` is
    larger than `E` (expert parallelism), pairs routed to other ranks add
    zero, as in the per-expert loop. `activation` maps the first projection
    `(rows, G)` to `(rows, I)`. The weighted sum over a token's k experts
    runs in `accumulate_dtype` (default `x.dtype`). The result has
    `out_dtype` (default `x.dtype`).
    """
    if (
        is_tpu_device(x.device)
        and isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
    ):
        return _tpu_static_expert_mlp(
            x,
            topk_indices,
            topk_weights,
            gate_up,
            down,
            activation,
            num_experts=num_experts,
            expert_start=expert_start,
            accumulate_dtype=accumulate_dtype,
            out_dtype=out_dtype,
        )
    tokens, top_k = topk_indices.shape
    num_local = gate_up.shape[0]
    result_dtype = out_dtype or x.dtype
    if tokens == 0:
        return x.new_zeros(0, down.shape[1], dtype=result_dtype)
    acc_dtype = accumulate_dtype or x.dtype

    local_ids = topk_indices.reshape(-1)
    if expert_start:
        local_ids = local_ids - expert_start
    partial = num_local != num_experts
    if partial:
        # Off-rank pairs get id E: they sort after every local group.
        on_rank = (local_ids >= 0) & (local_ids < num_local)
        local_ids = torch.where(on_rank, local_ids, num_local)
    sorted_ids, order = torch.sort(local_ids, stable=True)
    # offs[e] is the end row of expert e's group in the sorted order.
    bounds = torch.arange(num_local, device=x.device, dtype=sorted_ids.dtype)
    offs = torch.searchsorted(sorted_ids, bounds, right=True).to(torch.int32)

    token_order = order // top_k
    if isinstance(gate_up, BlockFp4Weight) and gate_up.e8m0_scale is not None:
        # Quantize each token once before duplicating across top_k experts.
        quantized_x, act_scale_x = quantize_e4m3_rows(x.contiguous())
        q_rows = quantized_x.index_select(0, token_order)
        s_rows = act_scale_x.index_select(0, token_order)
        gate_up_out = block_fp4_grouped_mm(
            q_rows,
            gate_up.packed,
            gate_up.e8m0_scale,
            block=gate_up.block,
            row_experts=sorted_ids,
            group_ends=offs,
            act_scale=s_rows,
            out_dtype=x.dtype,
        )
        hidden = activation(gate_up_out)
    else:
        rows = x.index_select(0, token_order)
        hidden = activation(_grouped_matmul(rows, gate_up, offs, sorted_ids, num_experts))
    out_rows = _grouped_matmul(hidden, down, offs, sorted_ids, num_experts)

    weighted = out_rows.to(acc_dtype) * topk_weights.reshape(-1)[order].to(acc_dtype)[:, None]
    if partial:
        # Rows past the last group are never written by the grouped matmul.
        weighted = torch.where((sorted_ids < num_local)[:, None], weighted, 0)
    per_pair = torch.empty_like(weighted).index_copy_(0, order, weighted)
    return per_pair.view(tokens, top_k, -1).sum(dim=1).to(result_dtype)
