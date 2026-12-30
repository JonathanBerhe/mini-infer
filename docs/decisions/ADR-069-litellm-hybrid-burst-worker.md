# ADR-069: Serve LiteLLM as a local-first and cloud-burst worker

Date: 2026-12-29
Status: Accepted

## Context

A development team can run mini-infer on local GPUs to cut API spend and keep control of its data. When team load spikes, local GPUs fill the KV cache (the attention memory for active requests) or build a long waiting queue. The team then sends overflow requests to mini-infer workers on Modal GPUs or Google Cloud TPUs with identical weights and tokenizers.

LiteLLM Proxy can route one logical model across priority tiers and spill to a second tier when a primary worker returns HTTP 429. Before this decision, mini-infer lacked three worker features for LiteLLM bursting:

- Streaming endpoints did not emit token counts through `stream_options.include_usage`, which LiteLLM uses for spend tracking.
- `StateCacheContinuousScheduler` and `PDScheduler` did not expose `load_stats()`, so `/metrics` returned no load data for those paths.
- The server queued every incoming request until memory ran out instead of rejecting excess load with HTTP 429.

## Decision

Keep mini-infer as a stateless inference worker and leave routing, budgets, and failover to LiteLLM Proxy. Add four worker features to the HTTP server and schedulers:

1. Support `stream_options.include_usage` on streaming `/v1/completions` and `/v1/chat/completions`, emitting the final usage chunk before `[DONE]`. Wire `MINI_INFER_TPU_COMPILE=1` in `src/mini_infer/api/server.py` so TPU workers run compiled static decode buckets.
2. Implement `load_stats()` on `StateCacheContinuousScheduler` and `PDScheduler`. All three server schedulers now report active requests, waiting requests, and cache use on `/metrics`.
3. Add overload rejection (returning HTTP 429 with a `Retry-After` header before admission). Set its limits with `MINI_INFER_OVERLOAD_KV_USAGE` and `MINI_INFER_OVERLOAD_MAX_WAITING`. When `MINI_INFER_OVERLOAD_MODE=header`, the server rejects only requests that send `X-Mini-Infer-Reject-On-Overload: 1`. LiteLLM sends that header on burst routes (`order: 1` spilling to `order: 2`) and omits it on local-only routes for sensitive code, so private requests queue locally.
4. Expose `mini_infer_overload_rejections_total` on `/metrics`. Document the LiteLLM configuration and the deployments on Modal and Google Cloud TPUs in `docs/litellm.md`.

## Alternatives Considered

- Build a burst router inside mini-infer. A built-in router duplicates virtual keys, budgets, retries, and fallbacks that LiteLLM already provides. It also couples cloud APIs to the inference engine.
- Rely only on `max_parallel_requests` in LiteLLM. A fixed request limit cannot see KV-cache pressure, because four long prompts can fill local VRAM while sixteen short prompts fit easily.
- Route through the llm-d router (ADR-060). The llm-d router targets Kubernetes pods in one cluster and does not manage hybrid on-premises and scale-to-zero Modal endpoints.
- Transfer KV cache from local GPUs to cloud workers mid-request. Sending KV tensors over a wide-area network is slower than running prefill (processing the input prompt) on the cloud worker. CUDA and TPU backends also store KV cache in different layouts.

## Consequences

The worker contract stays small and uses standard HTTP status codes, so mini-infer works with LiteLLM and any other OpenAI-compatible proxy. Local and cloud workers run the same engine, which keeps tokenization and output parity intact during a burst.

On 2026-12-30 we ran a live burst test with LiteLLM Proxy 1.116.0 and `Qwen/Qwen2.5-0.5B-Instruct`. The local worker ran as `order: 1`, and a Spot Google Cloud TPU `v5litepod-1` ran as `order: 2`. Both workers returned the same baseline answer. Four of five burst requests spilled to the TPU on HTTP 429, while `team-coder-local` stayed local ([docs/litellm.md](../litellm.md)).

The design has these costs and limits:

- LiteLLM does not track KV-cache prefixes across multiple local nodes by default. A multi-node local pool can miss prefix caches under `least-busy` routing without a custom hook.
- Modal cold starts take seconds to tens of seconds, and Google Cloud TPUs need warm uptime or a saved compilation cache. LiteLLM timeout and cooldown (a short pause before the router retries a worker) values must match the cloud backend.
- Tool-call parsing for coding agents is handled in a separate follow-up decision.
