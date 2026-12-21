# ADR-068: Native MTP proposer, Ring Attention CP, and Batched Multi-LoRA

Date: 2026-12-03
Status: Accepted

## Context

Three serving capabilities complete our vLLM feature parity roadmap:
1. Models such as DeepSeek-V4 and Qwen3.5 include native Multi-Token Prediction
   (MTP) heads that draft future tokens from target hidden states without a
   separate draft model.
2. Long-context prefills exceed single-GPU attention memory and latency limits
   and need sequence-axis Context Parallelism (CP).
3. Multi-tenant serving mixes base requests and different LoRA adapters in one
   packed batch without merging weights into the shared base matrices.

## Decision

1. Add `engine/mtp_proposer.py` with `MtpHead`, `LinearMtpHead`, and
   `MtpProposer`. `MtpProposer` implements `DraftProposer`
   ([ADR-061](ADR-061-draft-proposer-and-ngram-speculation.md)) so it plugs
   directly into `ContinuousScheduler`, tapping the last target layer and
   supporting greedy matching and lossless rejection sampling.
2. Add `distributed/context_parallel.py` with `ring_attention_prefill` and
   `simulate_ring_attention_prefill`. Each rank holds its local query chunk,
   rotates key and value chunks around `cp_group`, skips strictly future causal
   blocks, and merges block outputs with exact online log-sum-exp arithmetic
   for both MHA and GQA.
3. Add `engine/lora.py` with `LoRAWeight`, `LoRAAdapter`, `LoRALinear`,
   `LoRAManager`, and `expand_adapter_ids`. `LoRAManager.wrap_model` wraps
   selected `nn.Linear` leaves around one shared batch context so a single
   packed forward runs the frozen base layer once and applies grouped per-row
   low-rank deltas for heterogeneous active adapters.

## Alternatives Considered

- Build a separate MTP scheduler loop. Rejected, because `DraftProposer`
  already handles packed verification, KV truncation, stop sequences, and OOM
  rollback in one place.
- Merge one LoRA adapter into base weights per batch. Rejected, because merging
  forces single-adapter batches and blocks concurrent multi-tenant serving.
- Test Ring Attention only under multi-process NCCL. Rejected, because an
  in-process ring simulator tests exact SDPA parity across MHA, GQA, and uneven
  sequence lengths on CPU in under one second.

## Consequences

- `ContinuousScheduler` now supports three speculative proposers (`DSparkSpec`,
  `NgramProposer`, and `MtpProposer`) through one interface.
- Long-context prefill CP and batched multi-LoRA are available as standalone,
  CPU-tested engine primitives ready for multi-GPU serving runs.
