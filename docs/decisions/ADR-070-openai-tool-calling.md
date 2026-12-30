# ADR-070: Support OpenAI tool calling on chat completions

Date: 2026-12-30
Status: Accepted

## Context

Coding agents and IDE plugins call `/v1/chat/completions` with OpenAI `tools` definitions and expect structured `tool_calls` in responses and SSE streams. After ADR-069 added LiteLLM burst routing on top of chat completions, mini-infer still ignored `tools` and returned raw model tags as plain text.

Instruction-tuned models already encode tool definitions through their Hugging Face chat templates and emit structured tool-call tags during generation.

## Decision

Add OpenAI function tool calling at the HTTP API layer in four parts:

1. Extend `ChatCompletionRequest`, `ChatMessage`, `ChatCompletionMessage`, and `ChatCompletionDelta` in `src/mini_infer/api/schemas.py` with `tools`, `tool_choice`, `tool_calls`, `tool_call_id`, `name`, and `finish_reason="tool_calls"`.
2. Extend `Tokenizer.encode_messages()` in `src/mini_infer/engine/tokenizer.py` to forward `tools` and full tool-history messages to `apply_chat_template()`. When `tool_choice` is `"none"`, omit tools from the prompt and skip parsing. When `tool_choice` names one function, pass only that function.
3. Add `src/mini_infer/api/tool_parser.py` to extract tool calls for both non-streaming and streaming responses. The parser handles Hermes and Qwen `<tool_call>...</tool_call>` blocks, Mistral `[TOOL_CALLS]` arrays, and raw JSON calls whose function name matches a declared tool. In streaming mode, a prefix buffer holds potential opening tags so raw markers do not leak into `delta.content`. The parser then emits `delta.tool_calls` chunks once each call completes.
4. Expose `MINI_INFER_TOOL_CALL_PARSER` (`auto`, `hermes`, `mistral`, or `json`, default `auto`) so an operator can pin one parser format per deployment.

## Alternatives Considered

- Add constrained grammar decoding (masking invalid JSON tokens during sampling). Grammar decoding adds a heavy native dependency and slows every decode step across CUDA and TPU backends. Post-generation parsing works identically on CUDA, Apple Silicon, and Google Cloud TPUs with zero engine changes.
- Rely on LiteLLM client-side tool parsing. LiteLLM expects OpenAI-compatible backends to return structured `tool_calls` and `finish_reason="tool_calls"`, and raw tags break clients that call mini-infer directly.
- Buffer the entire streaming response before emitting any SSE chunk. Buffering everything ruins time to first token for normal prose replies. Prefix-holding only tag starts keeps normal text streaming at full speed.

## Consequences

Coding agents can call tools through mini-infer directly or behind LiteLLM Proxy across local GPUs, Modal GPUs, and Google Cloud TPUs with identical behavior.

The design has these costs and limits:

- Without grammar constraints, a small model can emit malformed JSON inside a tool block. The parser falls back to plain `content` instead of dropping output.
- Streaming emits each tool call once its closing tag arrives rather than streaming partial argument JSON character by character.
- `tool_choice="required"` passes the tool list to the chat template, but does not force a tool call if the model still chooses plain text.
