# ADR-066: Streaming shard-by-shard multi-GPU safetensors loader

Date: 2026-12-03
Status: Accepted

## Context

`load_state_dict_with_tp` in `distributed/loader.py` requires the caller to pass
one flat `full_state_dict` that holds every unsharded weight tensor in host RAM.
For checkpoints larger than 100 GB (such as DeepSeek-V4 Flash or MiniMax-M3),
materializing the full unsharded dictionary on every tensor-parallel rank spikes
host memory and fails on standard multi-GPU nodes.

## Decision

1. Add `load_safetensors_streaming_with_tp` to `distributed/loader.py` and
   export it from `mini_infer.distributed`.
2. Resolve shard paths from `model.safetensors.index.json` or a single
   `model.safetensors` file, and open one shard at a time via
   `safetensors.safe_open(..., device="cpu")`.
3. For sharded TP layers (`ColumnParallelLinear`, `QKVParallelLinear`,
   `RowParallelLinear`, and `VocabParallelEmbedding`), read only the local rank
   slice through `handle.get_slice(key)` instead of `handle.get_tensor(key)`.
   Load weights and biases independently so they can live in different shards.
4. Preserve meta-device construction, `target_device` placement, optional
   floating `dtype` casts, registered buffers, optional `key_map` remapping,
   and tied-parameter sharing across meta replacement.
5. Return `(missing, unexpected)` with the same contract as
   `load_state_dict_with_tp`.

## Alternatives Considered

- Keep loading one shard dictionary at a time via `iter_safetensors_shards` and
  slice after loading. Rejected, because a single large shard or a very wide
  embedding table still materializes unsharded tensors on every rank before
  slicing.
- Pre-shard checkpoints offline on disk for a fixed TP world size. Rejected,
  because `mini-infer` loads standard Hugging Face checkpoints directly across
  arbitrary TP counts without an offline conversion step.

## Consequences

- Peak host memory per rank drops from the full checkpoint size to one slice per
  sharded weight plus the rank share of replicated weights.
- Multi-rank CPU tests prove bit-exact weight parity against
  `load_state_dict_with_tp` and show that `get_tensor` never runs on sharded
  TP weights.
