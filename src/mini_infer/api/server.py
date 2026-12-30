"""OpenAI-compatible HTTP API for mini-infer.

Security posture (the server is meant to run behind a trusted reverse proxy
or on localhost, so these guards are belt-and-suspenders):

- Defaults to binding `127.0.0.1`. Set `MINI_INFER_HOST=0.0.0.0` to expose.
- Optional bearer-token auth: set `MINI_INFER_API_KEY=<secret>` and clients
  must send `Authorization: Bearer <secret>`. Unset = open access (intended
  for dev / trusted networks).
- Per-request input bounds (`prompt` length, `max_tokens`) are enforced by
  Pydantic in `schemas.py`; oversized payloads return 422 before any
  engine work happens.
- Streaming endpoint polls for client disconnect between yielded tokens
  and cancels the request when the client drops the connection.
- A global exception handler converts uncaught engine errors into a sanitized
  503 instead of letting FastAPI emit a stack trace.
- A dead engine thread gives a 503 `engine_unavailable` until the server restarts.
  A stream that already started gets an SSE error event and then `[DONE]`.
- If the engine fails one request and keeps running, that request gets a 500
  `server_error` (or an SSE error event). Only the server log holds the exception text.
- Requests wait for output on the event loop (`RequestHandle.get_step_async`),
  so no thread pool limits the requests in flight. See ADR-029.
- `/health` and `/metrics` need no API key, as in vLLM, so that probes and
  Prometheus can read them. They return no request content.

Router integration (llm-d and other routers that read vLLM servers): `/metrics`
uses vLLM's metric names, and `MINI_INFER_KV_EVENTS_ENDPOINT` publishes
KV-cache events in vLLM's ZMQ format. See docs/llm-d.md.
"""

import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mini_infer.api.kv_events_publisher import ZmqKVEventPublisher
from mini_infer.api.metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from mini_infer.api.metrics import render_metrics
from mini_infer.api.overload import OVERLOAD_HEADER, OverloadPolicy
from mini_infer.api.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionChoice,
    CompletionChunk,
    CompletionRequest,
    CompletionResponse,
    CompletionUsage,
    FinishReasonLiteral,
    ResponseFormat,
    ToolCallDelta,
    ToolChoiceObject,
)
from mini_infer.api.tool_parser import (
    StreamingToolCallParser,
    ToolParserMode,
    parse_tool_calls,
    tool_parser_from_env,
)
from mini_infer.cache.state_prefix_cache import StatePrefixCache
from mini_infer.engine.cuda_graph_decode import supports_decode_cuda_graph
from mini_infer.engine.model_runner import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_NUM_BLOCKS,
    ModelRunner,
)
from mini_infer.engine.sampler import LogitsProcessor, SamplingParams
from mini_infer.engine.state_cache_generator import StateCacheGenerator
from mini_infer.engine.structured import make_response_format_resolver
from mini_infer.engine.tpu_compiled_state_decode import supports_tpu_compiled_state_decode
from mini_infer.exceptions import EngineNotRunningError, RequestFailedError
from mini_infer.models import architecture_uses_state_cache
from mini_infer.scheduler import (
    ContinuousScheduler,
    Request,
    RequestHandle,
    StateCacheContinuousScheduler,
)
from mini_infer.scheduler.load import SchedulerLoad
from mini_infer.scheduler.request_state import FinishReason
from mini_infer.workers import PDScheduler

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Set to "1" / "true" / "yes" to back the HTTP API with the PD pipeline
# (`PrefillWorker` + `DecodeWorker` + `PDScheduler`) instead of the default
# `ContinuousScheduler`. Same `/v1/completions` surface either way; the
# pick is opaque to clients.
_USE_PD = os.environ.get("MINI_INFER_USE_PD", "").lower() in {"1", "true", "yes"}
# When PD is enabled, pick the threading variant:
#   - "serial":   one engine thread runs prefill + decode in sequence
#   - "parallel": two engine threads (prefill + decode) with a bounded
#                 handoff queue between them; phases overlap on multi-GPU
# Default "parallel" because that's where the PD throughput win is.
# Override with MINI_INFER_PD_MODE=serial to compare or to debug.
_PD_MODE = os.environ.get("MINI_INFER_PD_MODE", "parallel").lower()
if _PD_MODE not in {"serial", "parallel"}:
    raise ValueError(f"MINI_INFER_PD_MODE must be 'serial' or 'parallel'; got {_PD_MODE!r}")
# Cross-request prefix sharing for the StateCache (DeepSeek-V4) path: snapshot
# each prompt's post-prefill state so a later prompt that extends it replays only
# the new suffix instead of re-prefilling the shared prefix. Output is unchanged;
# it trades a bounded (FIFO-capped) snapshot pool for skipped re-prefills. On by
# default for that path; set MINI_INFER_PREFIX_SHARING=0 to disable under memory
# pressure. No effect on the PagedKVCache path (which has its own prefix cache).
_PREFIX_SHARING = os.environ.get("MINI_INFER_PREFIX_SHARING", "1").lower() in {"1", "true", "yes"}

# Structured-output grammar backend for `response_format`: "auto" (xgrammar when
# installed, else pure-Python FSM), "fsm", "xgrammar", or "off".
_GRAMMAR_BACKEND = os.environ.get("MINI_INFER_GRAMMAR_BACKEND", "auto").lower()
if _GRAMMAR_BACKEND not in {"auto", "fsm", "xgrammar", "off"}:
    raise ValueError(
        "MINI_INFER_GRAMMAR_BACKEND must be 'auto', 'fsm', 'xgrammar', or 'off'; "
        f"got {_GRAMMAR_BACKEND!r}"
    )


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes"}


# The lifespan reads the settings below when the server starts, so tests can set them:
#   - MINI_INFER_SERVED_MODEL_NAME: the name that clients send in the `model` field.
#     `/v1/models`, the `/metrics` labels and the default KV-event topic report it.
#     A router matches requests to servers by this name. Default: MINI_INFER_MODEL.
#   - MINI_INFER_PREFIX_CACHE=1: give the paged path a prefix cache, so a request
#     reuses the KV blocks of an earlier prompt with the same start.
#   - MINI_INFER_KV_EVENTS_ENDPOINT: a ZMQ endpoint for KV-cache events (for example
#     `tcp://*:5557`). Setting it also turns on the prefix cache, because the events
#     report its blocks. MINI_INFER_KV_EVENTS_TOPIC sets the topic (default
#     `kv@<served model name>`).

# Default bind is loopback; set MINI_INFER_HOST=0.0.0.0 (or a specific
# interface) to expose. Pairing with MINI_INFER_API_KEY for any non-loopback
# bind is strongly recommended; the server logs a warning at startup if you
# bind publicly without a key.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# Polling interval for client-disconnect detection during SSE. 100 ms keeps
# the per-step overhead negligible while still cancelling within a typical
# token's wall-clock budget.
_DISCONNECT_POLL_SECONDS = 0.1

logger = logging.getLogger(__name__)
_API_KEY = os.environ.get("MINI_INFER_API_KEY")
# `auto_error=False` keeps the Bearer scheme parsing optional so an unset
# MINI_INFER_API_KEY (the default dev case) doesn't reject every request.
# The actual key check happens inside `_verify_auth`.
_AUTH_SCHEME = HTTPBearer(auto_error=False)


async def _verify_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(_AUTH_SCHEME),
) -> None:
    """Bearer-token gate; only active when MINI_INFER_API_KEY is set.

    Returns None on success; raises 401 on missing or wrong token. When the
    env var is unset (typical dev case), this dependency is a no-op so
    requests pass through.
    """
    if _API_KEY is None:
        return
    if creds is None or creds.credentials != _API_KEY:
        raise HTTPException(status_code=401, detail="missing or invalid api key")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_name = os.environ.get("MINI_INFER_MODEL", DEFAULT_MODEL)
    served_model_name = os.environ.get("MINI_INFER_SERVED_MODEL_NAME", model_name)
    kv_events_endpoint = os.environ.get("MINI_INFER_KV_EVENTS_ENDPOINT") or None
    kv_events_topic = os.environ.get("MINI_INFER_KV_EVENTS_TOPIC", f"kv@{served_model_name}")
    overload_policy = OverloadPolicy.from_env()
    tool_call_parser = tool_parser_from_env()
    tpu_compile = _env_flag("MINI_INFER_TPU_COMPILE")
    publisher: ZmqKVEventPublisher | None = None
    scheduler: ContinuousScheduler | PDScheduler | StateCacheContinuousScheduler
    if architecture_uses_state_cache(model_name):
        if kv_events_endpoint is not None:
            raise ValueError(
                f"MINI_INFER_KV_EVENTS_ENDPOINT needs a paged-KV model; {model_name} uses "
                "the state cache, which publishes no KV-cache events"
            )
        generator = StateCacheGenerator.from_pretrained(model_name)
        if tpu_compile and not supports_tpu_compiled_state_decode(
            generator.model, generator.device
        ):
            raise ValueError(
                f"MINI_INFER_TPU_COMPILE=1 requires a TPU device and static state-cache decode; "
                f"{model_name} on {generator.device} does not support it"
            )
        cuda_graph = not tpu_compile and supports_decode_cuda_graph(
            generator.model, generator.device
        )
        logger.info(
            "Backing HTTP API with StateCacheContinuousScheduler for %s "
            "(prefix_sharing=%s, cuda_graph=%s, tpu_compile=%s)",
            model_name,
            _PREFIX_SHARING,
            cuda_graph,
            tpu_compile,
        )
        scheduler = StateCacheContinuousScheduler(
            generator,
            prefix_cache=StatePrefixCache() if _PREFIX_SHARING else None,
            cuda_graph=cuda_graph,
            tpu_compile=tpu_compile,
        )
    else:
        env_num_blocks = os.environ.get("MINI_INFER_NUM_BLOCKS")
        env_block_size = os.environ.get("MINI_INFER_BLOCK_SIZE")
        prefix_cache = _env_flag("MINI_INFER_PREFIX_CACHE") or kv_events_endpoint is not None
        if prefix_cache and _USE_PD:
            raise ValueError(
                "MINI_INFER_PREFIX_CACHE and MINI_INFER_KV_EVENTS_ENDPOINT do not work with "
                "MINI_INFER_USE_PD: the prefill and decode workers have no prefix cache"
            )
        runner = ModelRunner.from_pretrained(
            model_name,
            num_blocks=int(env_num_blocks) if env_num_blocks else DEFAULT_NUM_BLOCKS,
            block_size=int(env_block_size) if env_block_size else DEFAULT_BLOCK_SIZE,
            attention_backend=os.environ.get("MINI_INFER_ATTENTION_BACKEND", "flash_attn"),
            prefix_cache=prefix_cache,
            tpu_compile=tpu_compile,
        )
        if kv_events_endpoint is not None:
            block_prefix_cache = runner.block_pool.prefix_cache
            assert block_prefix_cache is not None
            # Attach before the engine starts, so the router sees every block.
            publisher = ZmqKVEventPublisher(kv_events_endpoint, kv_events_topic)
            block_prefix_cache.set_event_listener(publisher)
        if _USE_PD:
            logger.info(
                "Backing /v1/completions with PDScheduler (mode=%s; MINI_INFER_USE_PD set)",
                _PD_MODE,
            )
            scheduler = PDScheduler(runner, mode=_PD_MODE)  # type: ignore[arg-type]
        else:
            scheduler = ContinuousScheduler(runner)
    scheduler.start()
    app.state.scheduler = scheduler
    app.state.served_model_name = served_model_name
    app.state.overload_policy = overload_policy
    app.state.overload_rejections = 0
    app.state.tool_call_parser = tool_call_parser
    # A scheduler without a tokenizer (such as a test double) serves no
    # `response_format` constraints.
    scheduler_tokenizer = getattr(scheduler, "tokenizer", None)
    if _GRAMMAR_BACKEND != "off" and scheduler_tokenizer is not None:
        app.state.response_format_resolver = make_response_format_resolver(
            scheduler_tokenizer,
            backend=_GRAMMAR_BACKEND,  # type: ignore[arg-type]
        )
    else:
        app.state.response_format_resolver = None
    try:
        yield
    finally:
        scheduler.stop()
        if publisher is not None:
            publisher.close()


app = FastAPI(lifespan=lifespan)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: FastAPIRequest, exc: Exception) -> JSONResponse:
    """Return a sanitized 503 instead of FastAPI's default traceback page.

    The exception is logged server-side with full context; the client gets
    only an opaque error code. Prevents accidentally leaking model paths,
    HF tokens, or internal state via tracebacks in error responses.
    """
    logger.exception("unhandled error in request handler", exc_info=exc)
    return JSONResponse(
        status_code=503,
        content={"error": {"type": "internal_error", "message": "engine error"}},
    )


@app.get("/health")
async def health(fastapi_req: FastAPIRequest) -> Response:
    """Return 200 while the engine thread runs, and 503 after it stops or crashes."""
    if not fastapi_req.app.state.scheduler.is_running:
        return _engine_unavailable_response()
    return Response(status_code=200)


@app.get("/metrics")
async def metrics(fastapi_req: FastAPIRequest) -> Response:
    """Prometheus gauges and overload counter for routers and dashboards."""
    load = _current_load(fastapi_req.app.state.scheduler)
    rejections = int(getattr(fastapi_req.app.state, "overload_rejections", 0))
    return Response(
        render_metrics(
            load,
            fastapi_req.app.state.served_model_name,
            overload_rejections=rejections,
        ),
        media_type=METRICS_CONTENT_TYPE,
    )


@app.get("/v1/models")
async def models(
    fastapi_req: FastAPIRequest,
    _auth: None = Depends(_verify_auth),
) -> JSONResponse:
    """List the one model this server serves, in the OpenAI format."""
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": fastapi_req.app.state.served_model_name,
                    "object": "model",
                    "owned_by": "mini-infer",
                }
            ],
        }
    )


@app.post("/v1/completions", response_model=None)
async def completions(
    req: CompletionRequest,
    fastapi_req: FastAPIRequest,
    _auth: None = Depends(_verify_auth),
) -> StreamingResponse | JSONResponse | CompletionResponse:
    overload_response = _check_overload(fastapi_req)
    if overload_response is not None:
        return overload_response

    scheduler: ContinuousScheduler | PDScheduler | StateCacheContinuousScheduler = (
        fastapi_req.app.state.scheduler
    )
    resolved = _resolve_logits_processors(fastapi_req, req.response_format)
    if isinstance(resolved, JSONResponse):
        return resolved
    internal = Request(
        prompt=req.prompt,
        sampling_params=SamplingParams(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            stop=req.stop_sequences,
            logits_processors=resolved,
        ),
        max_tokens=req.max_tokens,
    )
    completion_id = f"cmpl-{uuid4().hex[:12]}"
    created = int(time.time())

    try:
        handle = scheduler.submit(internal)
    except EngineNotRunningError:
        logger.error("%s: rejected, the engine is not running", completion_id)
        return _engine_unavailable_response()

    if req.stream:

        async def event_stream() -> AsyncIterator[str]:
            """Stream generation steps as SSE.

            A background watcher polls `fastapi_req.is_disconnected` every
            100 ms; on client drop it calls `handle.cancel()`, which makes
            the engine emit a terminal step and wakes the consumer's
            `get_step_async()` so resources (KV blocks, batch slot) are freed
            promptly.

            The 200 status goes out before the first step, so errors arrive as an
            error event, then `[DONE]`, as in vLLM and SGLang. The OpenAI client raises on it.
            """
            watcher = asyncio.create_task(_watch_disconnect(fastapi_req, handle))
            final_reason: FinishReason | None = None
            try:
                while True:
                    try:
                        step = await handle.get_step_async()
                    except EngineNotRunningError:
                        logger.error("%s: the engine stopped mid-stream", completion_id)
                        yield f"data: {json.dumps(_ENGINE_UNAVAILABLE)}\n\n"
                        break
                    except RequestFailedError:
                        logger.error("%s: the engine failed the request mid-stream", completion_id)
                        yield f"data: {json.dumps(_REQUEST_FAILED)}\n\n"
                        break
                    chunk = CompletionChunk(
                        id=completion_id,
                        created=created,
                        model=req.model,
                        choices=[
                            CompletionChoice(text=step.text, finish_reason=step.finish_reason),
                        ],
                    )
                    yield f"data: {_dump_sse_chunk(chunk)}\n\n"
                    if step.finish_reason is not None:
                        final_reason = step.finish_reason
                        break
                if req.include_usage and final_reason is not None:
                    usage_chunk = CompletionChunk(
                        id=completion_id,
                        created=created,
                        model=req.model,
                        choices=[],
                        usage=_usage_from_handle(handle, final_reason),
                    )
                    yield f"data: {_dump_sse_chunk(usage_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                watcher.cancel()
                handle.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Read the steps on the event loop, as the stream does (see ADR-029). If this
    # coroutine is cancelled, the cancel in `finally` frees the batch slot. On a
    # finished request it does nothing.
    try:
        text_parts: list[str] = []
        while True:
            step = await handle.get_step_async()
            if step.finish_reason is not None:
                break
            text_parts.append(step.text)
    except EngineNotRunningError:
        logger.error("%s: the engine stopped before the request finished", completion_id)
        return _engine_unavailable_response()
    except RequestFailedError:
        logger.error("%s: the engine failed the request", completion_id)
        return JSONResponse(status_code=500, content=_REQUEST_FAILED)
    finally:
        handle.cancel()
    result = handle.build_result("".join(text_parts), step.finish_reason)
    return CompletionResponse(
        id=completion_id,
        created=created,
        model=req.model,
        choices=[CompletionChoice(text=result.text, finish_reason=result.finish_reason)],
        usage=CompletionUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=len(result.tokens),
            total_tokens=result.prompt_tokens + len(result.tokens),
        ),
    )


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    req: ChatCompletionRequest,
    fastapi_req: FastAPIRequest,
    _auth: None = Depends(_verify_auth),
) -> StreamingResponse | JSONResponse | ChatCompletionResponse:
    """Serve OpenAI-compatible chat completions through the model chat template."""
    overload_response = _check_overload(fastapi_req)
    if overload_response is not None:
        return overload_response

    scheduler: ContinuousScheduler | PDScheduler | StateCacheContinuousScheduler = (
        fastapi_req.app.state.scheduler
    )
    resolved = _resolve_logits_processors(fastapi_req, req.response_format)
    if isinstance(resolved, JSONResponse):
        return resolved

    tokenizer = getattr(scheduler, "tokenizer", None)
    encode_messages = getattr(tokenizer, "encode_messages", None)
    if encode_messages is None:
        return _invalid_request_response("model tokenizer does not support chat templates")
    active_tools = req.active_tools()
    has_response_format = req.response_format is not None and req.response_format.type != "text"
    if (
        has_response_format
        and active_tools
        and (req.tool_choice == "required" or isinstance(req.tool_choice, ToolChoiceObject))
    ):
        return _invalid_request_response(
            "response_format cannot be combined with forced tool_choice"
        )
    use_tool_parser = bool(active_tools) and not has_response_format
    allowed_tool_names = {t["function"]["name"] for t in active_tools}
    tool_parser = _resolve_tool_parser(fastapi_req)
    template_messages = [message.to_template_dict() for message in req.messages]
    if active_tools and not _supports_kwarg(encode_messages, "tools"):
        return _invalid_request_response("model tokenizer does not support tools")
    try:
        if active_tools:
            prompt_ids = encode_messages(
                template_messages,
                tools=active_tools,
                enable_thinking=req.enable_thinking,
            )
        else:
            prompt_ids = encode_messages(
                template_messages,
                enable_thinking=req.enable_thinking,
            )
    except Exception as exc:
        if isinstance(exc, ValueError) or _is_template_error(exc):
            return _invalid_request_response(str(exc))
        raise

    internal = Request(
        prompt="",
        prompt_token_ids=tuple(prompt_ids),
        sampling_params=SamplingParams(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            stop=req.stop_sequences,
            logits_processors=resolved,
        ),
        max_tokens=req.effective_max_tokens,
    )
    completion_id = f"chatcmpl-{uuid4().hex[:12]}"
    created = int(time.time())

    try:
        handle = scheduler.submit(internal)
    except EngineNotRunningError:
        logger.error("%s: rejected, the engine is not running", completion_id)
        return _engine_unavailable_response()

    if req.stream:

        async def event_stream() -> AsyncIterator[str]:
            watcher = asyncio.create_task(_watch_disconnect(fastapi_req, handle))
            tool_stream = (
                StreamingToolCallParser(allowed_names=allowed_tool_names, parser=tool_parser)
                if use_tool_parser
                else None
            )
            sent_role = False
            final_reason: FinishReason | None = None

            def build_delta_events(
                content_text: str,
                tool_deltas: list[ToolCallDelta],
                *,
                force_role: bool = False,
            ) -> list[str]:
                nonlocal sent_role
                events: list[str] = []
                if content_text or (force_role and not sent_role and not tool_deltas):
                    delta = ChatCompletionDelta(
                        role=None if sent_role else "assistant",
                        content=content_text,
                    )
                    sent_role = True
                    chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=req.model,
                        choices=[ChatCompletionChunkChoice(delta=delta, finish_reason=None)],
                    )
                    events.append(f"data: {_dump_sse_chunk(chunk)}\n\n")
                for td in tool_deltas:
                    delta = ChatCompletionDelta(
                        role=None if sent_role else "assistant",
                        tool_calls=[td],
                    )
                    sent_role = True
                    chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=req.model,
                        choices=[ChatCompletionChunkChoice(delta=delta, finish_reason=None)],
                    )
                    events.append(f"data: {_dump_sse_chunk(chunk)}\n\n")
                return events

            try:
                while True:
                    try:
                        step = await handle.get_step_async()
                    except EngineNotRunningError:
                        logger.error("%s: the engine stopped mid-stream", completion_id)
                        yield f"data: {json.dumps(_ENGINE_UNAVAILABLE)}\n\n"
                        break
                    except RequestFailedError:
                        logger.error("%s: the engine failed the request mid-stream", completion_id)
                        yield f"data: {json.dumps(_REQUEST_FAILED)}\n\n"
                        break
                    if step.finish_reason is not None:
                        if tool_stream is not None:
                            c_tail, t_tail = tool_stream.finish()
                            for ev in build_delta_events(c_tail, t_tail):
                                yield ev
                        wire_reason: FinishReasonLiteral = (
                            "tool_calls"
                            if (
                                tool_stream is not None
                                and tool_stream.has_tool_calls
                                and step.finish_reason != "cancelled"
                            )
                            else step.finish_reason
                        )
                        delta = ChatCompletionDelta(role="assistant" if not sent_role else None)
                        chunk = ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=req.model,
                            choices=[
                                ChatCompletionChunkChoice(delta=delta, finish_reason=wire_reason)
                            ],
                        )
                        yield f"data: {_dump_sse_chunk(chunk)}\n\n"
                        final_reason = step.finish_reason
                        break
                    if tool_stream is not None:
                        content_out, tool_deltas = tool_stream.push(step.text)
                        for ev in build_delta_events(content_out, tool_deltas):
                            yield ev
                    elif not sent_role:
                        for ev in build_delta_events(step.text, [], force_role=True):
                            yield ev
                    elif step.text:
                        for ev in build_delta_events(step.text, []):
                            yield ev
                if req.include_usage and final_reason is not None:
                    usage_chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=req.model,
                        choices=[],
                        usage=_usage_from_handle(handle, final_reason),
                    )
                    yield f"data: {_dump_sse_chunk(usage_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                watcher.cancel()
                handle.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        text_parts: list[str] = []
        while True:
            step = await handle.get_step_async()
            if step.finish_reason is not None:
                break
            text_parts.append(step.text)
    except EngineNotRunningError:
        logger.error("%s: the engine stopped before the request finished", completion_id)
        return _engine_unavailable_response()
    except RequestFailedError:
        logger.error("%s: the engine failed the request", completion_id)
        return JSONResponse(status_code=500, content=_REQUEST_FAILED)
    finally:
        handle.cancel()
    result = handle.build_result("".join(text_parts), step.finish_reason)
    response_finish: FinishReasonLiteral = result.finish_reason
    if use_tool_parser:
        parsed = parse_tool_calls(result.text, allowed_names=allowed_tool_names, parser=tool_parser)
        if parsed.tool_calls:
            message = ChatCompletionMessage(content=parsed.content, tool_calls=parsed.tool_calls)
            if result.finish_reason != "cancelled":
                response_finish = "tool_calls"
        else:
            message = ChatCompletionMessage(content=result.text)
    else:
        message = ChatCompletionMessage(content=result.text)
    response_obj = ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=req.model,
        choices=[ChatCompletionChoice(message=message, finish_reason=response_finish)],
        usage=CompletionUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=len(result.tokens),
            total_tokens=result.prompt_tokens + len(result.tokens),
        ),
    )
    return JSONResponse(content=_dump_chat_response(response_obj))


# Fixed messages, because a response must not carry internal state. A 503 means the
# engine is down for all requests. A 500 means it failed only this request.
_ENGINE_UNAVAILABLE = {"error": {"type": "engine_unavailable", "message": "engine is not running"}}
_REQUEST_FAILED = {
    "error": {
        "type": "server_error",
        "message": "the engine failed while processing this request",
    }
}
_RESPONSE_FORMAT_UNSUPPORTED = {
    "error": {
        "type": "not_implemented_error",
        "message": "structured outputs require a configured response_format_resolver",
    }
}
_WORKER_OVERLOADED = {
    "error": {
        "type": "rate_limit_error",
        "code": "worker_overloaded",
        "message": "worker capacity reached; retry later",
    }
}


def _current_load(scheduler: Any) -> SchedulerLoad | None:
    load_stats = getattr(scheduler, "load_stats", None)
    if load_stats is None:
        return None
    load: SchedulerLoad | None = load_stats()
    return load


def _resolve_overload_policy(fastapi_req: FastAPIRequest) -> OverloadPolicy:
    policy: OverloadPolicy | None = getattr(fastapi_req.app.state, "overload_policy", None)
    if policy is not None:
        return policy
    return OverloadPolicy.from_env()


def _check_overload(fastapi_req: FastAPIRequest) -> JSONResponse | None:
    """Return an HTTP 429 response when overload limits reject this request."""
    policy = _resolve_overload_policy(fastapi_req)
    if not policy.enabled:
        return None
    load = _current_load(fastapi_req.app.state.scheduler)
    header_value = fastapi_req.headers.get(OVERLOAD_HEADER)
    if not policy.should_reject(load, header_value):
        return None
    count = int(getattr(fastapi_req.app.state, "overload_rejections", 0))
    fastapi_req.app.state.overload_rejections = count + 1
    return JSONResponse(
        status_code=429,
        headers={"Retry-After": str(policy.retry_after_seconds)},
        content=_WORKER_OVERLOADED,
    )


def _usage_from_handle(handle: RequestHandle, finish_reason: FinishReason) -> CompletionUsage:
    result = handle.build_result("", finish_reason)
    return CompletionUsage(
        prompt_tokens=result.prompt_tokens,
        completion_tokens=len(result.tokens),
        total_tokens=result.prompt_tokens + len(result.tokens),
    )


def _resolve_tool_parser(fastapi_req: FastAPIRequest) -> ToolParserMode:
    parser: ToolParserMode | None = getattr(fastapi_req.app.state, "tool_call_parser", None)
    if parser is not None:
        return parser
    return tool_parser_from_env()


def _supports_kwarg(fn: Any, name: str) -> bool:
    """Return True when `fn` accepts keyword argument `name` or `**kwargs`."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        or (
            p.name == name
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for p in params
    )


def _is_template_error(exc: Exception) -> bool:
    """Return True for `jinja2.exceptions.TemplateError` without requiring jinja2."""
    return any(
        cls.__name__ == "TemplateError" and cls.__module__.startswith("jinja2")
        for cls in type(exc).__mro__
    )


def _dump_sse_chunk(chunk: CompletionChunk | ChatCompletionChunk) -> str:
    """Serialize an SSE chunk, omitting unset `delta` fields and null `usage`."""
    payload = chunk.model_dump()
    if payload.get("usage") is None:
        payload.pop("usage", None)
    if isinstance(chunk, ChatCompletionChunk):
        for choice in payload["choices"]:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                cleaned = {k: v for k, v in delta.items() if v is not None}
                if "tool_calls" in cleaned:
                    cleaned_calls = []
                    for tc in cleaned["tool_calls"]:
                        tc_clean = {k: v for k, v in tc.items() if v is not None}
                        fn = tc_clean.get("function")
                        if isinstance(fn, dict):
                            tc_clean["function"] = {k: v for k, v in fn.items() if v is not None}
                        cleaned_calls.append(tc_clean)
                    cleaned["tool_calls"] = cleaned_calls
                choice["delta"] = cleaned
    return json.dumps(payload)


def _dump_chat_response(resp: ChatCompletionResponse) -> dict[str, Any]:
    """Serialize a `ChatCompletionResponse`, omitting `tool_calls` when absent."""
    payload = resp.model_dump()
    for choice in payload["choices"]:
        msg = choice.get("message")
        if isinstance(msg, dict) and msg.get("tool_calls") is None:
            msg.pop("tool_calls", None)
    return payload


def _engine_unavailable_response() -> JSONResponse:
    return JSONResponse(status_code=503, content=_ENGINE_UNAVAILABLE)


def _invalid_request_response(message: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": {"type": "invalid_request_error", "message": message}},
    )


def _resolve_logits_processors(
    fastapi_req: FastAPIRequest,
    response_format: ResponseFormat | None,
) -> tuple[LogitsProcessor, ...] | JSONResponse:
    """Resolve `response_format` into logits processors through `app.state`."""
    if response_format is None or response_format.type == "text":
        return ()
    resolver = getattr(fastapi_req.app.state, "response_format_resolver", None)
    if resolver is None:
        return JSONResponse(status_code=501, content=_RESPONSE_FORMAT_UNSUPPORTED)
    try:
        return tuple(resolver(response_format))
    except ValueError as exc:
        return _invalid_request_response(str(exc))


async def _watch_disconnect(fastapi_req: FastAPIRequest, handle: RequestHandle) -> None:
    """Poll the client's connection; cancel the request when it drops.

    Runs as a background task during streaming. When the client closes
    the SSE connection, calling `handle.cancel()` makes the engine emit a
    terminal step at its next safe point, which wakes the main stream
    loop's `get_step_async()` call so the response generator returns and
    FastAPI cleans up.
    """
    try:
        while True:
            await asyncio.sleep(_DISCONNECT_POLL_SECONDS)
            if await fastapi_req.is_disconnected():
                handle.cancel()
                return
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("MINI_INFER_HOST", DEFAULT_HOST)
    port = int(os.environ.get("MINI_INFER_PORT", str(DEFAULT_PORT)))
    if host != "127.0.0.1" and _API_KEY is None:
        logger.warning(
            "binding to %s without MINI_INFER_API_KEY set; the API is unauthenticated",
            host,
        )
    uvicorn.run("mini_infer.api.server:app", host=host, port=port)
