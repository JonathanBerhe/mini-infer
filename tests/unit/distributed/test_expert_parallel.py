"""CPU unit tests for ParallelTopology, Expert Parallelism, and DP-Attention helpers."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional

from mini_infer.distributed import (
    DpAttentionBatch,
    ExpertParallelDispatcher,
    ExpertPartition,
    ParallelTopology,
    pad_dp_hidden_states,
    simulate_ep_moe,
    sync_dp_token_counts,
    unpad_dp_hidden_states,
)


class _ReferenceMoE(nn.Module):
    """Small per-expert SwiGLU MoE reference for exact EP parity checks."""

    def __init__(self, num_experts: int, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.ModuleList(
            [nn.Linear(hidden, intermediate, bias=False) for _ in range(num_experts)]
        )
        self.up = nn.ModuleList(
            [nn.Linear(hidden, intermediate, bias=False) for _ in range(num_experts)]
        )
        self.down = nn.ModuleList(
            [nn.Linear(intermediate, hidden, bias=False) for _ in range(num_experts)]
        )

    def run_expert(self, expert_id: int, x: Tensor) -> Tensor:
        return self.down[expert_id](
            functional.silu(self.gate[expert_id](x)) * self.up[expert_id](x)
        )

    def forward_reference(self, x: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> Tensor:
        num_tokens, hidden_dim = x.shape
        out = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=x.device)
        for token_idx in range(num_tokens):
            for k in range(topk_ids.shape[1]):
                eid = int(topk_ids[token_idx, k].item())
                w = float(topk_weights[token_idx, k].item())
                out[token_idx] += w * self.run_expert(eid, x[token_idx : token_idx + 1]).squeeze(0)
        return out.to(x.dtype)


def test_parallel_topology_mesh_coordinates_and_validation() -> None:
    single = ParallelTopology.single()
    assert (single.world_size, single.tp_size, single.ep_size, single.dp_size, single.cp_size) == (
        1,
        1,
        1,
        1,
        1,
    )

    # DP-Attention + EP-MoE on 4 ranks.
    for rank in range(4):
        topo = ParallelTopology.from_mesh(4, rank, tp_size=1, dp_size=4, ep_size=4)
        assert topo.tp_rank == 0
        assert topo.dp_rank == rank
        assert topo.ep_rank == rank

    # Hybrid 8-rank mesh: tp=2, cp=2, dp=2, ep=4.
    seen = set()
    for rank in range(8):
        topo = ParallelTopology.from_mesh(8, rank, tp_size=2, cp_size=2, dp_size=2, ep_size=4)
        seen.add((topo.dp_rank, topo.cp_rank, topo.tp_rank))
        assert topo.ep_rank == rank % 4
    assert len(seen) == 8

    with pytest.raises(ValueError, match="must equal world_size"):
        ParallelTopology.from_mesh(4, 0, tp_size=2, dp_size=4)
    with pytest.raises(ValueError, match="divisible by ep_size"):
        ParallelTopology.from_mesh(4, 0, tp_size=4, ep_size=3)


def test_expert_partition_even_uneven_and_sparse() -> None:
    # 6 experts across 4 ranks -> [2, 2, 1, 1]
    parts = [ExpertPartition(num_experts=6, ep_size=4, ep_rank=r) for r in range(4)]
    assert [p.num_local_experts for p in parts] == [2, 2, 1, 1]
    assert [(p.local_start, p.local_end) for p in parts] == [(0, 2), (2, 4), (4, 5), (5, 6)]

    all_ids = torch.arange(6)
    owners = parts[0].owner_ranks(all_ids)
    assert owners.tolist() == [parts[0].owner_rank(e) for e in range(6)]
    assert owners.tolist() == [0, 0, 1, 1, 2, 3]

    # More EP ranks than experts -> trailing ranks own 0 experts cleanly.
    sparse = [ExpertPartition(num_experts=2, ep_size=4, ep_rank=r) for r in range(4)]
    assert [p.num_local_experts for p in sparse] == [1, 1, 0, 0]
    assert sparse[0].owner_ranks(torch.tensor([0, 1])).tolist() == [0, 1]


def test_single_rank_dispatcher_matches_reference_moe() -> None:
    torch.manual_seed(11)
    moe = _ReferenceMoE(num_experts=6, hidden=16, intermediate=24).eval()
    x = torch.randn(7, 16)
    topk_ids = torch.randint(0, 6, (7, 2))
    topk_weights = functional.softmax(torch.randn(7, 2), dim=-1)

    dispatcher = ExpertParallelDispatcher(ExpertPartition(num_experts=6, ep_size=1, ep_rank=0))
    with torch.inference_mode():
        ref = moe.forward_reference(x, topk_ids, topk_weights)
        dispatched = dispatcher.dispatch(x, topk_ids, topk_weights)
        local_out = torch.empty_like(dispatched.hidden_states)
        for row_idx in range(dispatched.hidden_states.shape[0]):
            eid = int(dispatched.local_expert_ids[row_idx].item())
            local_out[row_idx] = moe.run_expert(
                eid, dispatched.hidden_states[row_idx : row_idx + 1]
            ).squeeze(0)
        got = dispatcher.combine(local_out, dispatched.state)

    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "rank_token_counts"),
    [
        (8, 2, [5, 7]),
        (6, 4, [4, 3, 5, 2]),  # uneven expert split across 4 ranks
        (8, 4, [6, 0, 4, 3]),  # idle DP rank (T=0) still serves other ranks' experts
    ],
)
def test_simulate_ep_moe_matches_single_rank_reference(
    num_experts: int, ep_size: int, rank_token_counts: list[int]
) -> None:
    torch.manual_seed(21 + num_experts + ep_size)
    hidden = 16
    top_k = 2
    moe = _ReferenceMoE(num_experts=num_experts, hidden=hidden, intermediate=20).eval()
    partitions = [
        ExpertPartition(num_experts=num_experts, ep_size=ep_size, ep_rank=r) for r in range(ep_size)
    ]

    per_rank_inputs: list[tuple[Tensor, Tensor, Tensor]] = []
    expected_outputs: list[Tensor] = []
    with torch.inference_mode():
        for count in rank_token_counts:
            x = torch.randn(count, hidden)
            ids = torch.randint(0, num_experts, (count, top_k))
            weights = functional.softmax(torch.randn(count, top_k), dim=-1)
            per_rank_inputs.append((x, ids, weights))
            expected_outputs.append(moe.forward_reference(x, ids, weights))

        def _local_fn(ep_rank: int, recv_h: Tensor, local_ids: Tensor) -> Tensor:
            part = partitions[ep_rank]
            out = torch.empty_like(recv_h)
            for row_idx in range(recv_h.shape[0]):
                global_eid = part.local_to_global(int(local_ids[row_idx].item()))
                out[row_idx] = moe.run_expert(global_eid, recv_h[row_idx : row_idx + 1]).squeeze(0)
            return out

        got_outputs = simulate_ep_moe(
            per_rank_inputs, num_experts=num_experts, local_expert_fn=_local_fn
        )

    for got, ref in zip(got_outputs, expected_outputs, strict=True):
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_simulate_ep_moe_skewed_single_hot_expert_with_empty_receiver_ranks() -> None:
    torch.manual_seed(99)
    moe = _ReferenceMoE(num_experts=8, hidden=12, intermediate=16).eval()
    partitions = [ExpertPartition(num_experts=8, ep_size=4, ep_rank=r) for r in range(4)]

    # Every token on every rank routes exclusively to expert 0 (owned by rank 0).
    per_rank_inputs = [
        (torch.randn(3, 12), torch.zeros((3, 2), dtype=torch.long), torch.full((3, 2), 0.5))
        for _ in range(4)
    ]
    received_counts: dict[int, int] = {}

    def _local_fn(ep_rank: int, recv_h: Tensor, local_ids: Tensor) -> Tensor:
        received_counts[ep_rank] = recv_h.shape[0]
        part = partitions[ep_rank]
        if recv_h.shape[0] == 0:
            return torch.empty_like(recv_h)
        out = torch.empty_like(recv_h)
        for row_idx in range(recv_h.shape[0]):
            global_eid = part.local_to_global(int(local_ids[row_idx].item()))
            out[row_idx] = moe.run_expert(global_eid, recv_h[row_idx : row_idx + 1]).squeeze(0)
        return out

    with torch.inference_mode():
        got = simulate_ep_moe(per_rank_inputs, num_experts=8, local_expert_fn=_local_fn)
        refs = [moe.forward_reference(x, ids, w) for x, ids, w in per_rank_inputs]

    assert received_counts == {0: 24, 1: 0, 2: 0, 3: 0}
    for g, r in zip(got, refs, strict=True):
        assert torch.allclose(g, r, atol=1e-6, rtol=1e-5)


def test_dp_attention_sync_and_padding_helpers() -> None:
    batch = sync_dp_token_counts(5, dp_size=1)
    assert batch == DpAttentionBatch(local_num_tokens=5, per_rank_tokens=(5,))
    assert batch.max_tokens == 5
    assert batch.has_any_tokens

    empty_batch = sync_dp_token_counts(0, dp_size=1)
    assert not empty_batch.has_any_tokens

    x = torch.randn(3, 8)
    padded = pad_dp_hidden_states(x, 6)
    assert padded.shape == (6, 8)
    assert torch.equal(padded[:3], x)
    assert torch.equal(padded[3:], torch.zeros(3, 8))
    assert torch.equal(unpad_dp_hidden_states(padded, 3), x)
