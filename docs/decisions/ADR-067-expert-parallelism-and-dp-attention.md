# ADR-067: Expert Parallelism and Data-Parallel Attention primitives

Date: 2026-12-03
Status: Accepted

## Context

`mini-infer` serves large mixture-of-experts models (DeepSeek-V4, Qwen3-MoE,
Kimi Linear, Nemotron-H) under tensor parallelism. Tensor parallelism replicates
attention KV caches or splits heads across GPUs, while MoE layers benefit from
Expert Parallelism (EP) combined with Data-Parallel Attention (DP-Attn), where
each GPU holds a subset of experts and exchanges routed tokens via `all_to_all`.

## Decision

1. Add `ParallelTopology` to `distributed/group.py` to represent TP, CP, DP,
   and EP coordinates and optional `torch.distributed` process subgroups while
   leaving `get_world_size()`, `get_rank()`, and `replica_scope()` unchanged.
2. Add an optional `group` argument to `all_to_all_single` in
   `distributed/comm.py` so EP collectives run on an explicit EP subgroup.
3. Add `distributed/expert_parallel.py` with:
   - `ExpertPartition` to assign contiguous global expert ranges across EP
     ranks (supporting even, uneven, and sparse splits).
   - `ExpertParallelDispatcher` to sort routed `(token, k)` rows by owner rank,
     exchange split counts and hidden states with `all_to_all_single`, run local
     experts, reverse the `all_to_all_single`, and apply weighted reduction.
   - `simulate_ep_moe` to run the exact multi-rank dispatch and combine logic in
     one CPU process without sockets for deterministic parity tests.
   - `DpAttentionBatch`, `sync_dp_token_counts`, `pad_dp_hidden_states`, and
     `unpad_dp_hidden_states` so idle DP ranks stay in EP collective lockstep.

## Alternatives Considered

- Require multi-process `gloo` or `nccl` launch for every EP test. Rejected,
  because in-process simulation tests balanced, uneven, hot-expert, and idle-DP
  cases on CPU in under one second while sharing the same buffer preparation
  and reduction code as the live collective path.
- Keep using TP all-reduce for all MoE layers. Rejected, because DP-Attn plus
  EP-MoE avoids duplicating KV cache across GPUs and scales sparse expert
  capacity across nodes.

## Consequences

- Multi-GPU MoE models gain reusable EP dispatch, combine, and DP lockstep
  primitives ready for multi-GPU runs without breaking existing TP paths.
- Single-rank `ep_size == 1` paths execute zero collectives and stay bit-exact.
