"""Expert-parallel MoE token dispatch and data-parallel attention coordination.

Under expert parallelism (EP), each rank holds a contiguous subset of MoE
experts (`ExpertPartition`). On each MoE layer, `ExpertParallelDispatcher`
sorts `(token, expert)` assignments by destination rank, exchanges token rows
with `all_to_all_single`, runs local experts, reverses the `all_to_all_single`,
and reduces the weighted outputs per token.

Under data-parallel attention with expert-parallel MoE (DP-Attn + EP-MoE),
different DP ranks can hold different numbers of active tokens (including zero).
`sync_dp_token_counts` exchanges batch sizes across DP ranks so idle ranks stay
in lockstep for EP collectives instead of deadlocking.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from mini_infer.distributed.comm import all_to_all_single
from mini_infer.distributed.group import is_initialized


@dataclass(frozen=True)
class ExpertPartition:
    """Contiguous partition of `num_experts` across `ep_size` ranks."""

    num_experts: int
    ep_size: int
    ep_rank: int

    def __post_init__(self) -> None:
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if self.ep_size < 1:
            raise ValueError(f"ep_size must be >= 1, got {self.ep_size}")
        if not (0 <= self.ep_rank < self.ep_size):
            raise ValueError(f"ep_rank must be in [0, {self.ep_size}), got {self.ep_rank}")

    @property
    def local_start(self) -> int:
        """First global expert id owned by `ep_rank`."""
        q, rem = divmod(self.num_experts, self.ep_size)
        if self.ep_rank < rem:
            return self.ep_rank * (q + 1)
        return rem * (q + 1) + (self.ep_rank - rem) * q

    @property
    def num_local_experts(self) -> int:
        """Count of experts owned by `ep_rank`."""
        q, rem = divmod(self.num_experts, self.ep_size)
        return q + (1 if self.ep_rank < rem else 0)

    @property
    def local_end(self) -> int:
        """Exclusive upper global expert id owned by `ep_rank`."""
        return self.local_start + self.num_local_experts

    def owner_rank(self, expert_id: int) -> int:
        """Return the EP rank that owns `expert_id`."""
        if not (0 <= expert_id < self.num_experts):
            raise ValueError(f"expert_id {expert_id} out of range [0, {self.num_experts})")
        q, rem = divmod(self.num_experts, self.ep_size)
        cutoff = rem * (q + 1)
        if expert_id < cutoff:
            return expert_id // (q + 1)
        return rem + (expert_id - cutoff) // q

    def owner_ranks(self, expert_ids: Tensor) -> Tensor:
        """Vectorized `owner_rank` for a 1D integer tensor of global expert ids."""
        if expert_ids.numel() == 0:
            return torch.empty_like(expert_ids, dtype=torch.long)
        ids = expert_ids.to(torch.long)
        if int(ids.min().item()) < 0 or int(ids.max().item()) >= self.num_experts:
            raise ValueError(f"expert_ids contains out-of-range ids for E={self.num_experts}")
        q, rem = divmod(self.num_experts, self.ep_size)
        cutoff = rem * (q + 1)
        high_rank = torch.div(ids, q + 1, rounding_mode="floor")
        if q == 0:
            return high_rank
        low_rank = rem + torch.div(ids - cutoff, q, rounding_mode="floor")
        return torch.where(ids < cutoff, high_rank, low_rank)

    def global_to_local(self, expert_ids: Tensor) -> Tensor:
        """Convert global expert ids owned by `ep_rank` to local `[0, num_local_experts)`."""
        local_ids = expert_ids.to(torch.long) - self.local_start
        if local_ids.numel() > 0:
            lo = int(local_ids.min().item())
            hi = int(local_ids.max().item())
            if lo < 0 or hi >= self.num_local_experts:
                raise ValueError(
                    f"received expert ids outside rank {self.ep_rank} range "
                    f"[{self.local_start}, {self.local_end})"
                )
        return local_ids

    def local_to_global(self, local_expert_id: int) -> int:
        """Convert a local expert index on `ep_rank` back to its global id."""
        if not (0 <= local_expert_id < self.num_local_experts):
            raise ValueError(
                f"local_expert_id {local_expert_id} out of range [0, {self.num_local_experts})"
            )
        return self.local_start + local_expert_id


@dataclass(frozen=True)
class DispatchState:
    """Bookkeeping produced by `dispatch` and consumed by `combine`."""

    num_tokens: int
    top_k: int
    hidden_dim: int
    dtype: torch.dtype
    send_splits: list[int]
    recv_splits: list[int]
    sort_order: Tensor
    topk_weights: Tensor


@dataclass(frozen=True)
class DispatchedTokens:
    """Local-rank payload returned by `ExpertParallelDispatcher.dispatch`."""

    hidden_states: Tensor
    local_expert_ids: Tensor
    state: DispatchState


class ExpertParallelDispatcher:
    """All-to-all token dispatcher and combiner for expert-parallel MoE layers."""

    def __init__(
        self,
        partition: ExpertPartition,
        *,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.partition = partition
        self.ep_group = ep_group

    def prepare_send_buffers(
        self,
        hidden_states: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
    ) -> tuple[Tensor, Tensor, list[int], DispatchState]:
        """Expand and sort `(token, top_k)` rows into destination-rank order."""
        if hidden_states.dim() != 2:
            raise ValueError(
                f"hidden_states must be 2D (T, H), got shape {tuple(hidden_states.shape)}"
            )
        num_tokens, hidden_dim = hidden_states.shape
        if topk_ids.dim() != 2 or topk_ids.shape[0] != num_tokens:
            raise ValueError(
                f"topk_ids must have shape ({num_tokens}, K), got {tuple(topk_ids.shape)}"
            )
        if topk_weights.shape != topk_ids.shape:
            raise ValueError(
                f"topk_weights shape {tuple(topk_weights.shape)} mismatches "
                f"topk_ids shape {tuple(topk_ids.shape)}"
            )
        top_k = topk_ids.shape[1]
        device = hidden_states.device
        dtype = hidden_states.dtype

        if num_tokens == 0 or top_k == 0:
            empty_hidden = torch.empty((0, hidden_dim), dtype=dtype, device=device)
            empty_ids = torch.empty((0,), dtype=torch.long, device=device)
            empty_order = torch.empty((0,), dtype=torch.long, device=device)
            zeros = [0] * self.partition.ep_size
            state = DispatchState(
                num_tokens=num_tokens,
                top_k=top_k,
                hidden_dim=hidden_dim,
                dtype=dtype,
                send_splits=zeros,
                recv_splits=list(zeros),
                sort_order=empty_order,
                topk_weights=topk_weights,
            )
            return empty_hidden, empty_ids, zeros, state

        flat_ids = topk_ids.reshape(-1).to(torch.long)
        dest_ranks = self.partition.owner_ranks(flat_ids)
        sort_order = torch.argsort(dest_ranks, stable=True)

        token_indices = torch.div(sort_order, top_k, rounding_mode="floor")
        send_hidden = hidden_states.index_select(0, token_indices).contiguous()
        send_ids = flat_ids.index_select(0, sort_order).contiguous()
        counts = torch.bincount(dest_ranks, minlength=self.partition.ep_size)
        send_splits = [int(c) for c in counts.tolist()]

        state = DispatchState(
            num_tokens=num_tokens,
            top_k=top_k,
            hidden_dim=hidden_dim,
            dtype=dtype,
            send_splits=send_splits,
            recv_splits=list(send_splits),
            sort_order=sort_order,
            topk_weights=topk_weights,
        )
        return send_hidden, send_ids, send_splits, state

    def dispatch(
        self,
        hidden_states: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
    ) -> DispatchedTokens:
        """Route each `(token, k)` row to the EP rank owning its target expert."""
        send_hidden, send_ids, send_splits, state = self.prepare_send_buffers(
            hidden_states, topk_ids, topk_weights
        )
        if self.partition.ep_size == 1:
            local_ids = self.partition.global_to_local(send_ids)
            return DispatchedTokens(
                hidden_states=send_hidden,
                local_expert_ids=local_ids,
                state=state,
            )

        device = hidden_states.device
        send_counts_t = torch.tensor(send_splits, dtype=torch.int64, device=device)
        recv_counts_t = torch.empty_like(send_counts_t)
        all_to_all_single(recv_counts_t, send_counts_t, group=self.ep_group)
        recv_splits = [int(c) for c in recv_counts_t.tolist()]
        total_recv = sum(recv_splits)

        recv_hidden = torch.empty((total_recv, state.hidden_dim), dtype=state.dtype, device=device)
        recv_ids = torch.empty((total_recv,), dtype=torch.long, device=device)
        all_to_all_single(
            recv_hidden,
            send_hidden,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )
        all_to_all_single(
            recv_ids,
            send_ids,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )
        local_ids = self.partition.global_to_local(recv_ids)
        updated_state = DispatchState(
            num_tokens=state.num_tokens,
            top_k=state.top_k,
            hidden_dim=state.hidden_dim,
            dtype=state.dtype,
            send_splits=send_splits,
            recv_splits=recv_splits,
            sort_order=state.sort_order,
            topk_weights=state.topk_weights,
        )
        return DispatchedTokens(
            hidden_states=recv_hidden,
            local_expert_ids=local_ids,
            state=updated_state,
        )

    def unpermute_and_reduce(self, returned_outputs: Tensor, state: DispatchState) -> Tensor:
        """Invert the dispatch sort and apply weighted top-k reduction."""
        device = returned_outputs.device
        if state.num_tokens == 0 or state.top_k == 0:
            return torch.zeros(
                (state.num_tokens, state.hidden_dim), dtype=state.dtype, device=device
            )
        total_slots = state.num_tokens * state.top_k
        restored = torch.empty((total_slots, state.hidden_dim), dtype=torch.float32, device=device)
        restored.index_copy_(0, state.sort_order, returned_outputs.float())
        restored = restored.reshape(state.num_tokens, state.top_k, state.hidden_dim)
        weights = state.topk_weights.float().unsqueeze(-1)
        reduced = (restored * weights).sum(dim=1)
        return reduced.to(state.dtype)

    def combine(self, local_outputs: Tensor, state: DispatchState) -> Tensor:
        """Send local expert outputs back to origin ranks and reduce per token."""
        if self.partition.ep_size == 1:
            return self.unpermute_and_reduce(local_outputs, state)

        total_return = sum(state.send_splits)
        returned = torch.empty(
            (total_return, state.hidden_dim),
            dtype=local_outputs.dtype,
            device=local_outputs.device,
        )
        all_to_all_single(
            returned,
            local_outputs.contiguous(),
            output_split_sizes=state.send_splits,
            input_split_sizes=state.recv_splits,
            group=self.ep_group,
        )
        return self.unpermute_and_reduce(returned, state)


def simulate_ep_moe(
    per_rank_inputs: Sequence[tuple[Tensor, Tensor, Tensor]],
    *,
    num_experts: int,
    local_expert_fn: Callable[[int, Tensor, Tensor], Tensor],
) -> list[Tensor]:
    """Run deterministic multi-rank EP dispatch, local expert MLP, and combine in one process.

    `per_rank_inputs` holds `(hidden_states, topk_ids, topk_weights)` for each
    simulated EP rank. `local_expert_fn(ep_rank, hidden_states, local_expert_ids)`
    runs the experts owned by `ep_rank`. This lets CPU unit tests compare EP
    output against single-rank MoE without sockets.
    """
    ep_size = len(per_rank_inputs)
    if ep_size < 1:
        raise ValueError("per_rank_inputs must be non-empty")

    dispatchers = [
        ExpertParallelDispatcher(
            ExpertPartition(num_experts=num_experts, ep_size=ep_size, ep_rank=rank)
        )
        for rank in range(ep_size)
    ]

    prepared = [
        dispatcher.prepare_send_buffers(hidden, ids, weights)
        for dispatcher, (hidden, ids, weights) in zip(dispatchers, per_rank_inputs, strict=True)
    ]

    # Forward all-to-all across simulated ranks.
    send_hidden_chunks = [
        list(torch.split(send_h, send_splits, dim=0)) for send_h, _, send_splits, _ in prepared
    ]
    send_id_chunks = [
        list(torch.split(send_ids, send_splits, dim=0)) for _, send_ids, send_splits, _ in prepared
    ]

    local_outputs_per_rank: list[Tensor] = []
    recv_splits_per_rank: list[list[int]] = []
    for dst_rank in range(ep_size):
        recv_splits = [prepared[src][2][dst_rank] for src in range(ep_size)]
        recv_splits_per_rank.append(recv_splits)
        recv_h = torch.cat([send_hidden_chunks[src][dst_rank] for src in range(ep_size)], dim=0)
        recv_ids = torch.cat([send_id_chunks[src][dst_rank] for src in range(ep_size)], dim=0)
        local_ids = dispatchers[dst_rank].partition.global_to_local(recv_ids)
        local_out = local_expert_fn(dst_rank, recv_h, local_ids)
        local_outputs_per_rank.append(local_out)

    # Reverse all-to-all across simulated ranks.
    return_chunks = [
        list(torch.split(local_outputs_per_rank[src], recv_splits_per_rank[src], dim=0))
        for src in range(ep_size)
    ]

    final_outputs: list[Tensor] = []
    for origin_rank in range(ep_size):
        returned = torch.cat([return_chunks[src][origin_rank] for src in range(ep_size)], dim=0)
        state = prepared[origin_rank][3]
        final_outputs.append(dispatchers[origin_rank].unpermute_and_reduce(returned, state))
    return final_outputs


@dataclass(frozen=True)
class DpAttentionBatch:
    """Cross-rank token count summary for DP-Attention + EP-MoE lockstep steps."""

    local_num_tokens: int
    per_rank_tokens: tuple[int, ...]

    @property
    def max_tokens(self) -> int:
        return max(self.per_rank_tokens) if self.per_rank_tokens else 0

    @property
    def has_any_tokens(self) -> bool:
        return any(count > 0 for count in self.per_rank_tokens)


def sync_dp_token_counts(
    local_num_tokens: int,
    *,
    dp_size: int = 1,
    dp_group: dist.ProcessGroup | None = None,
    device: torch.device | str = "cpu",
) -> DpAttentionBatch:
    """Gather active token counts across DP ranks so idle ranks stay in EP lockstep."""
    if local_num_tokens < 0:
        raise ValueError(f"local_num_tokens must be >= 0, got {local_num_tokens}")
    if dp_size <= 1 or not is_initialized():
        return DpAttentionBatch(
            local_num_tokens=local_num_tokens,
            per_rank_tokens=(local_num_tokens,),
        )
    local_t = torch.tensor([local_num_tokens], dtype=torch.int64, device=device)
    gathered = [torch.empty_like(local_t) for _ in range(dp_size)]
    dist.all_gather(gathered, local_t, group=dp_group)
    counts = tuple(int(t.item()) for t in gathered)
    return DpAttentionBatch(local_num_tokens=local_num_tokens, per_rank_tokens=counts)


def pad_dp_hidden_states(hidden_states: Tensor, target_tokens: int) -> Tensor:
    """Zero-pad a `(T, H)` tensor along dim 0 to `target_tokens` rows."""
    if hidden_states.dim() != 2:
        raise ValueError(f"expected 2D hidden_states, got shape {tuple(hidden_states.shape)}")
    cur_tokens, hidden_dim = hidden_states.shape
    if target_tokens < cur_tokens:
        raise ValueError(f"target_tokens ({target_tokens}) must be >= cur_tokens ({cur_tokens})")
    if target_tokens == cur_tokens:
        return hidden_states
    pad = torch.zeros(
        (target_tokens - cur_tokens, hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    return torch.cat([hidden_states, pad], dim=0)


def unpad_dp_hidden_states(hidden_states: Tensor, real_tokens: int) -> Tensor:
    """Slice a padded `(P, H)` tensor back to its first `real_tokens` rows."""
    if real_tokens < 0 or real_tokens > hidden_states.shape[0]:
        raise ValueError(f"real_tokens ({real_tokens}) out of range [0, {hidden_states.shape[0]}]")
    return hidden_states[:real_tokens]
