# ADR-060: Chat API, stop sequences, and logits-processor hook

Date: 2026-12-03
Status: Accepted

## Context

The HTTP server in `api/server.py` exposed only `/v1/completions`. Callers had
no way to send multi-turn chat messages, stop generation on a string, or pass
structured-output constraints. In addition, `engine/sampler.py` had no hook to
mask logits before sampling. Future grammar-guided decoding needs that hook.

## Decision

1. Add a `LogitsProcessor` protocol and a `logits_processors` tuple on
   `SamplingParams` in `engine/sampler.py`. Processors run on a cloned logit
   vector before temperature, top-k, and top-p, including greedy mode.
   `ContinuousScheduler` skips async token deferral and DSpark speculation for
   any request that carries a processor, because stateful processors read the
   generated ids of the previous step.
2. Add `StopSequenceMatcher` in `engine/stop_sequences.py` and a `stop` tuple
   on `SamplingParams`. The matcher uses a holdback buffer (a short suffix
   queue) so streaming output never leaks a partial stop string. When a request
   ends on EOS, `max_tokens`, or cancellation, the scheduler flushes any held
   suffix before the terminal step. `ContinuousScheduler`,
   `StateCacheContinuousScheduler`, and `PDScheduler` all wire this matcher.
3. Add `Tokenizer.encode_messages` and `Request.prompt_token_ids`. The new
   `/v1/chat/completions` route encodes messages with the tokenizer chat
   template and passes the resulting ids straight to the scheduler. This avoids
   round-tripping special tokens through text or adding an extra BOS token.
4. Add `ResponseFormat` schemas (`text`, `json_object`, `json_schema`, `regex`)
   and an `app.state.response_format_resolver` seam. Requests with non-text
   formats return HTTP 501 until a resolver is attached.

## Alternatives Considered

- Render chat templates to strings and call `tokenizer.encode` in the
  scheduler. Rejected, because `Tokenizer.encode` can prepend a duplicate BOS
  token or misparse template markers.
- Strip stop strings only in the HTTP layer. Rejected, because the engine keeps
  decoding wasted tokens after a match and Python callers lose stop support.
- Run logits processors inside CUDA graphs. Rejected, because processor masks
  stay on the sampling boundary and cost zero allocations when no processor is
  set.

## Consequences

- Requests without stop strings or logits processors keep the exact fast path
  and zero-sync behavior of `sample_tokens`.
- All three schedulers support stop sequences, logits processors, and explicit
  prompt token ids.
- Grammar-guided decoding can enable structured outputs across both HTTP
  endpoints by mounting one `response_format_resolver` on `app.state`.
