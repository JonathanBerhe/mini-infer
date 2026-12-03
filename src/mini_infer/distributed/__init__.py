"""Tensor-parallel infrastructure for mini-infer.

This package provides Megatron-style TP primitives:

  - `init_distributed` / `destroy_distributed` / `get_world_size` /
    `get_rank` for process-group lifecycle.
  - `all_reduce_sum`, `all_gather_along_dim`, `all_to_all_single`,
    `broadcast`, `barrier` for the collectives we use.
  - `ColumnParallelLinear`, `RowParallelLinear` for sharded linear layers.
  - `VocabParallelEmbedding` for sharded embedding tables.

All TP-aware modules degrade to their plain-PyTorch equivalents when
`world_size == 1`, so the existing single-device unit tests stay
bit-identical and don't need to know about TP.
"""

from mini_infer.distributed.comm import (
    all_gather_along_dim,
    all_reduce_sum,
    all_to_all_single,
    barrier,
    broadcast,
)
from mini_infer.distributed.context_parallel import (
    ring_attention_prefill,
    simulate_ring_attention_prefill,
)
from mini_infer.distributed.embedding import VocabParallelEmbedding
from mini_infer.distributed.expert_parallel import (
    DispatchedTokens,
    DispatchState,
    DpAttentionBatch,
    ExpertParallelDispatcher,
    ExpertPartition,
    pad_dp_hidden_states,
    simulate_ep_moe,
    sync_dp_token_counts,
    unpad_dp_hidden_states,
)
from mini_infer.distributed.group import (
    ParallelTopology,
    destroy_distributed,
    get_rank,
    get_world_size,
    init_distributed,
    is_initialized,
)
from mini_infer.distributed.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from mini_infer.distributed.loader import (
    load_safetensors_streaming_with_tp,
    load_state_dict_with_tp,
)

__all__ = [
    "ColumnParallelLinear",
    "DispatchState",
    "DispatchedTokens",
    "DpAttentionBatch",
    "ExpertParallelDispatcher",
    "ExpertPartition",
    "ParallelTopology",
    "QKVParallelLinear",
    "RowParallelLinear",
    "VocabParallelEmbedding",
    "all_gather_along_dim",
    "all_reduce_sum",
    "all_to_all_single",
    "barrier",
    "broadcast",
    "destroy_distributed",
    "get_rank",
    "get_world_size",
    "init_distributed",
    "is_initialized",
    "load_safetensors_streaming_with_tp",
    "load_state_dict_with_tp",
    "pad_dp_hidden_states",
    "ring_attention_prefill",
    "simulate_ep_moe",
    "simulate_ring_attention_prefill",
    "sync_dp_token_counts",
    "unpad_dp_hidden_states",
]
