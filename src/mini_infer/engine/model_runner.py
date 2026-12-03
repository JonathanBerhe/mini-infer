import inspect
import logging
from collections.abc import Sequence
from typing import Any

import torch

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.host_block_pool import HostBlockPool
from mini_infer.cache.kv_sizing import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    bytes_per_block,
    estimate_num_blocks_for_device,
)
from mini_infer.cache.packed_attention import effective_attention_backend
from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.device import is_cuda_device, is_tpu_device, tpu_is_available
from mini_infer.distributed.group import get_world_size
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.paged_decode_graph import DEFAULT_BUCKETS, PagedDecodeGraph
from mini_infer.engine.paged_prefill_graph import (
    DEFAULT_MAX_REQUESTS,
    DEFAULT_PREFILL_BUCKETS,
    PagedPrefillGraph,
)
from mini_infer.engine.tokenizer import Tokenizer
from mini_infer.engine.tpu_compiled_decode import (
    DEFAULT_TPU_BATCH_BUCKETS,
    DEFAULT_TPU_PAGE_BUCKETS,
    TpuCompiledDecode,
)
from mini_infer.models import load_model
from mini_infer.models.base import BaseCausalLM
from mini_infer.quant import quantize_model_to_fp8, quantize_model_to_int8

logger = logging.getLogger(__name__)

DEFAULT_NUM_BLOCKS = 1024
DEFAULT_BLOCK_SIZE = 16

# Modules whose names match these (suffix-of-dotted-path) are NOT quantized by
# default. `lm_head` is the embedding-tied output projection; quantization noise
# there directly affects sampling, so industry practice is to leave it in float.
_DEFAULT_QUANT_SKIP = frozenset({"lm_head"})


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    if tpu_is_available():
        return "tpu"
    return "cpu"


def _dtype_for(device: str) -> torch.dtype:
    """fp16 on MPS (M1 has fp16 in hardware; bf16 is software-emulated and crashes on M1)."""
    if device == "mps":
        return torch.float16
    if is_cuda_device(device) or is_tpu_device(device):
        return torch.bfloat16
    return torch.float32


class ModelRunner:
    """Loads a HF causal LM and runs packed-varlen forwards against a paged KV cache.

    All forwards (prefill, decode, chunked prefill) go through
    `forward_step_packed`. It packs the new tokens (q-tokens) of all requests
    into one sequence, runs the varlen (variable-length) path of the patched
    attention layer, and returns logits at every packed position.
    `forward_step` takes the last position of each request from that result.
    The wrappers `prefill`, `decode`, `decode_batch`, and `prefill_chunk` build
    the packed inputs for one request, or for requests with the same q-length,
    and call `forward_step`.
    """

    def __init__(
        self,
        model: BaseCausalLM,
        tokenizer: Tokenizer,
        device: str,
        block_pool: BlockPool,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self.device = device
        self._block_pool = block_pool
        # Set by `enable_decode_graph`: decode-only steps then replay a CUDA graph.
        self._decode_graph: PagedDecodeGraph | None = None
        # Set by `enable_prefill_graph`: other packed steps that fit a bucket replay one.
        self._prefill_graph: PagedPrefillGraph | None = None
        forward_fn = getattr(model, "forward", None)
        self._selects_rows = callable(forward_fn) and (
            "logits_rows" in inspect.signature(forward_fn).parameters
        )
        # Set by `enable_tpu_compiled_decode`: TPU decode steps replay a static compiled bucket.
        self._tpu_compiled_decode: TpuCompiledDecode | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        device: str = "auto",
        dtype: torch.dtype | None = None,
        num_blocks: int | None = DEFAULT_NUM_BLOCKS,
        block_size: int = DEFAULT_BLOCK_SIZE,
        prefix_cache: bool = False,
        quant: str | None = None,
        quant_lm_head: bool = False,
        kv_quant: str | None = None,
        attention_backend: str = "flash_attn",
        cuda_graph: bool = False,
        prefill_graph: bool = False,
        gpu_memory_utilization: float | None = None,
        host_offload_blocks: int = 0,
        tpu_compile: bool = False,
    ) -> "ModelRunner":
        """Load a model and build its block pool.

        `cuda_graph=True` captures the decode step per batch size right away
        (`enable_decode_graph`), and raises `ValueError` when the device, the
        attention backend, the KV format or the model cannot take it.
        `prefill_graph=True` also captures the other packed steps per bucket of
        new tokens (`enable_prefill_graph`), under the same conditions.
        """
        resolved = _resolve_device(device)
        actual_dtype = dtype if dtype is not None else _dtype_for(resolved)
        logger.info("Loading %s on %s with dtype=%s", model_name, resolved, actual_dtype)
        tokenizer = Tokenizer.from_pretrained(model_name)
        model = load_model(model_name, dtype=actual_dtype, device=resolved)

        if quant is not None:
            skip = set() if quant_lm_head else set(_DEFAULT_QUANT_SKIP)
            if quant == "int8":
                n_replaced = quantize_model_to_int8(model, skip_modules=skip)
            elif quant == "fp8":
                n_replaced = quantize_model_to_fp8(model, skip_modules=skip)
            else:
                raise ValueError(f"unsupported quant={quant!r}; expected None, 'int8', or 'fp8'")
            logger.info(
                "Quantized %d nn.Linear modules to %s (skip=%s)", n_replaced, quant, sorted(skip)
            )

        # Each owned model exposes its KV-cache dims; the pool is built from
        # them without re-loading HF's config. SWA-aware models also report
        # a per-layer attention pattern so the dispatcher can window the
        # right layers. Heterogeneous-KV models (Gemma 4 31B, MLA, V4)
        # additionally report per-layer (num_kv_heads, head_dim); the
        # default `None` keeps the pool homogeneous via `kv_cache_dims`.
        dims = model.kv_cache_dims
        # Some models declare a hard kernel constraint that overrides the
        # caller's `attention_backend` (e.g. Gemma 4 31B has head_dim=512
        # on full layers, which neither flash-attn 2 nor FlashInfer
        # prefill supports — they need our materialized SDPA fallback).
        # Mirrors vLLM's `verify_and_update_config` model-side override.
        required_for_fn = getattr(model, "required_attention_backend_for", None)
        required_backend = (
            required_for_fn(resolved)
            if callable(required_for_fn)
            else model.required_attention_backend()
        )
        if required_backend is not None and required_backend != attention_backend:
            logger.info(
                "Forcing attention_backend=%r for %s (required by model; was %r)",
                required_backend,
                type(model).__name__,
                attention_backend,
            )
            attention_backend = required_backend
        effective_backend = effective_attention_backend(attention_backend, resolved, kv_quant)
        if effective_backend != attention_backend and is_cuda_device(resolved):
            logger.warning(
                "attention_backend=%r cannot run in this process (FlashInfer or flash-attn "
                "missing); attention runs on the slower %r path",
                attention_backend,
                effective_backend,
            )
        prefix_cache_obj = PrefixCache(block_size=block_size) if prefix_cache else None
        kv_layout = "heads_first" if effective_backend == "tpu_pallas" else "nhd"
        world_size = get_world_size()
        if world_size > 1 and dims.num_kv_heads > 1:
            if dims.num_kv_heads % world_size != 0:
                raise ValueError(
                    f"num_kv_heads={dims.num_kv_heads} is not divisible by world_size={world_size}"
                )
            local_kv_heads = dims.num_kv_heads // world_size
        else:
            local_kv_heads = dims.num_kv_heads
        raw_layer_kv_shape = model.per_layer_kv_shape()
        layer_kv_shape = (
            [(h // world_size if world_size > 1 and h > 1 else h, d) for h, d in raw_layer_kv_shape]
            if raw_layer_kv_shape is not None
            else None
        )
        layer_streams = model.per_layer_streams()
        if num_blocks is None or gpu_memory_utilization is not None:
            utilization = (
                DEFAULT_GPU_MEMORY_UTILIZATION
                if gpu_memory_utilization is None
                else gpu_memory_utilization
            )
            bpb = bytes_per_block(
                block_size=block_size,
                num_layers=dims.num_layers,
                num_kv_heads=local_kv_heads,
                head_dim=dims.head_dim,
                dtype=actual_dtype,
                kv_quant=kv_quant,
                layer_kv_shape=layer_kv_shape,
                layer_streams=layer_streams,
            )
            resolved_num_blocks = estimate_num_blocks_for_device(
                device=resolved,
                block_bytes=bpb,
                gpu_memory_utilization=utilization,
                fallback_blocks=DEFAULT_NUM_BLOCKS,
            )
            logger.info(
                "Auto-sized KV pool: num_blocks=%d (block_bytes=%d, utilization=%.2f)",
                resolved_num_blocks,
                bpb,
                utilization,
            )
        else:
            resolved_num_blocks = num_blocks
        block_pool = BlockPool(
            num_blocks=resolved_num_blocks,
            block_size=block_size,
            num_layers=dims.num_layers,
            num_kv_heads=local_kv_heads,
            head_dim=dims.head_dim,
            dtype=actual_dtype,
            device=resolved,
            prefix_cache=prefix_cache_obj,
            kv_quant=kv_quant,
            attention_backend=attention_backend,
            kv_layout=kv_layout,
            layer_attention=model.per_layer_attention(),
            layer_kv_shape=layer_kv_shape,
            layer_streams=layer_streams,
        )
        if host_offload_blocks > 0:
            block_pool.attach_host_pool(
                HostBlockPool.for_device_pool(block_pool, num_blocks=host_offload_blocks)
            )

        runner = cls(model=model, tokenizer=tokenizer, device=resolved, block_pool=block_pool)
        if cuda_graph:
            runner.enable_decode_graph()
        if prefill_graph:
            runner.enable_prefill_graph()
        if tpu_compile:
            runner.enable_tpu_compiled_decode()
        return runner

    @property
    def tokenizer(self) -> Tokenizer:
        return self._tokenizer

    @property
    def block_pool(self) -> BlockPool:
        return self._block_pool

    @property
    def decode_graph(self) -> PagedDecodeGraph | None:
        """The captured decode steps, once `enable_decode_graph` ran."""
        return self._decode_graph

    def enable_decode_graph(self, buckets: tuple[int, ...] = DEFAULT_BUCKETS) -> None:
        """Capture the decode step for each batch size in `buckets` and replay it from then on.

        See `PagedDecodeGraph` for what the model, the pool and the device must
        provide. A step that the graph does not serve keeps running eagerly.
        """
        self._decode_graph = PagedDecodeGraph(
            self._model, self._block_pool, self.device, buckets=buckets
        )

    @property
    def prefill_graph(self) -> PagedPrefillGraph | None:
        """The captured packed steps, once `enable_prefill_graph` ran."""
        return self._prefill_graph

    def enable_prefill_graph(
        self,
        buckets: tuple[int, ...] = DEFAULT_PREFILL_BUCKETS,
        max_requests: int = DEFAULT_MAX_REQUESTS,
    ) -> None:
        """Capture a packed step for each token count in `buckets` and replay it from then on.

        A step that the decode graph serves keeps going there. Any other step
        whose new tokens and requests fit a bucket replays it; the rest run
        eagerly. See `PagedPrefillGraph` for what the model, the pool and the
        device must provide.
        """
        self._prefill_graph = PagedPrefillGraph(
            self._model,
            self._block_pool,
            self.device,
            buckets=buckets,
            max_requests=max_requests,
        )

    @property
    def tpu_compiled_decode(self) -> TpuCompiledDecode | None:
        """The static-shape TPU compiled decode runner, once `enable_tpu_compiled_decode` ran."""
        return self._tpu_compiled_decode

    def enable_tpu_compiled_decode(
        self,
        batch_buckets: tuple[int, ...] = DEFAULT_TPU_BATCH_BUCKETS,
        page_buckets: tuple[int, ...] = DEFAULT_TPU_PAGE_BUCKETS,
        *,
        fullgraph: bool = False,
    ) -> None:
        """Enable bucketed `torch.compile(backend="tpu")` for decode-only steps on TPU."""
        self._tpu_compiled_decode = TpuCompiledDecode(
            self._model,
            self._block_pool,
            self.device,
            batch_buckets=batch_buckets,
            page_buckets=page_buckets,
            fullgraph=fullgraph,
        )

    @property
    def supports_hidden_state_taps(self) -> bool:
        """True if the forward of the model accepts `tap_layers` and `hidden_state_sink`.

        The DSpark drafter takes per-layer hidden states of the target as its
        context. Only a model that accepts these kwargs can record them (Qwen3
        today). This property reads the signature, not a list of family names.
        Thus a model that adds tap support reports True with no edit to this
        file. A caller can refuse a model without it before the first forward.
        Without that refusal, the first forward with the kwargs raises a `TypeError`.
        """
        return "tap_layers" in inspect.signature(self._model.forward).parameters

    @property
    def supports_last_rows(self) -> bool:
        """True: `forward_step_packed` takes `last_rows_only`.

        A scheduler reads this before it passes the flag, so a duck-typed
        runner without it keeps getting the logits of every row.
        """
        return True

    def _model_selects_rows(self) -> bool:
        """Whether the model's forward takes `logits_rows` and runs the head on those rows only."""
        return self._selects_rows

    def forward_step(
        self,
        cache: PagedKVCache,
        packed_input_ids: list[int],
        cu_seqlens_q: list[int],
        position_offsets: list[int],
    ) -> list[torch.Tensor]:
        """Run ONE packed-varlen forward; return last-position logits per request.

        This is a wrapper over `forward_step_packed` with `last_rows_only`: for
        request `i` it returns the logits of row `cu_seqlens_q[i + 1] - 1`, at
        any q-length. The wrappers below and the prefill worker use it. A
        caller that reads other positions calls `forward_step_packed`.
        """
        packed_logits = self.forward_step_packed(
            cache, packed_input_ids, cu_seqlens_q, position_offsets, last_rows_only=True
        )
        return [packed_logits[0, batch_idx, :] for batch_idx in range(cache.batch_size)]

    def forward_step_packed(
        self,
        cache: PagedKVCache,
        packed_input_ids: Sequence[int] | DeviceTokens,
        cu_seqlens_q: list[int],
        position_offsets: list[int],
        *,
        tap_layers: frozenset[int] | None = None,
        hidden_state_sink: dict[int, torch.Tensor] | None = None,
        last_rows_only: bool = False,
    ) -> torch.Tensor:
        """Run ONE packed-varlen forward; return the raw packed logits.

        Args:
            cache: shared `PagedKVCache` whose `batch_size` matches the number
                of in-flight requests. The forward writes new K/V into each
                request's slot in place.
            packed_input_ids: every request's q-tokens flattened into one list,
                in cache-slot order. Total length equals `cu_seqlens_q[-1]`.
                A `DeviceTokens` gives one token per slot from a tensor on the
                device instead, so the step starts without a host read of the
                ids; it fits a decode step only (`cu_seqlens_q[-1]` equals the
                batch size).
            cu_seqlens_q: cumulative q-length boundaries; `cu_seqlens_q[-1]` is
                the packed total length.
            position_offsets: per-request absolute position of each request's
                first new q-token. Equals `cache.seq_lens_list()[batch_idx]`
                BEFORE this step's append.
            tap_layers / hidden_state_sink: forwarded to the model only when
                `tap_layers` is set, to collect per-layer hidden states. Used
                by the DSpark drafter, which needs the target's hidden states
                at a fixed set of layers as its injected context
                (`engine/dspark/`). Only models whose `forward` accepts these
                kwargs support it (Qwen3 today); passing them to a model that
                doesn't will raise, which is the intended loud failure rather
                than a silently empty sink.
            last_rows_only: return the logits of each request's last row only.
                A model whose forward takes `logits_rows` runs its head on
                those rows alone; for another model the runner computes every
                row and keeps the last ones. Only a step with this flag can
                replay the prefill graph, which computes the last rows only.

        Returns:
            A `(1, total_q, vocab_size)` tensor with logits at every q
            position, or with `last_rows_only` a `(1, batch_size, vocab_size)`
            tensor whose row `b` is request `b`'s last position. Spec-decode's
            verify phase needs all K+1 positions, not just the last.
        """
        batch_size = cache.batch_size
        if len(position_offsets) != batch_size:
            raise ValueError(
                f"position_offsets has length {len(position_offsets)} but "
                f"cache.batch_size={batch_size}"
            )
        if len(cu_seqlens_q) != batch_size + 1:
            raise ValueError(
                f"cu_seqlens_q has {len(cu_seqlens_q)} entries; expected batch_size+1="
                f"{batch_size + 1}"
            )

        if isinstance(packed_input_ids, DeviceTokens) and len(packed_input_ids) != batch_size:
            raise ValueError(
                f"DeviceTokens holds {len(packed_input_ids)} rows for a batch of {batch_size}; "
                "device-side ids serve one-token-per-slot decode steps only"
            )

        graph = self._decode_graph
        if graph is not None and tap_layers is None and graph.accepts(cu_seqlens_q):
            # One new token per request: the captured step of this batch size.
            # Every row is a last row, so the logits fit both forms of the result.
            return graph.replay(cache, packed_input_ids, position_offsets)
        tpu_decode = self._tpu_compiled_decode
        if (
            tpu_decode is not None
            and tap_layers is None
            and tpu_decode.accepts(cu_seqlens_q, cache)
        ):
            # One new token per request on TPU: static-shape compiled bucket.
            return tpu_decode.replay(cache, packed_input_ids, position_offsets)
        prefill = self._prefill_graph
        if (
            prefill is not None
            and last_rows_only
            and tap_layers is None
            and not isinstance(packed_input_ids, DeviceTokens)
            and prefill.accepts(cu_seqlens_q)
        ):
            # Any other step that fits a bucket of new tokens: its captured step.
            return prefill.replay(cache, packed_input_ids, cu_seqlens_q, position_offsets)

        device = self.device
        if isinstance(packed_input_ids, DeviceTokens):
            input_ids = packed_input_ids.gather().unsqueeze(0)
        else:
            input_ids = torch.tensor([packed_input_ids], device=device, dtype=torch.long)

        # Per-request position ids: positions reset per request so RoPE applies
        # the right rotation for each request's absolute position.
        position_ids_flat: list[int] = []
        for batch_idx in range(batch_size):
            q_len = cu_seqlens_q[batch_idx + 1] - cu_seqlens_q[batch_idx]
            position_ids_flat.extend(
                range(position_offsets[batch_idx], position_offsets[batch_idx] + q_len)
            )
        position_ids = torch.tensor([position_ids_flat], device=device, dtype=torch.long)

        cu_seqlens_q_t = torch.tensor(cu_seqlens_q, dtype=torch.int32, device=device)

        extra: dict[str, Any] = {}
        if tap_layers is not None:
            extra["tap_layers"] = tap_layers
            extra["hidden_state_sink"] = hidden_state_sink
        last_rows: torch.Tensor | None = None
        if last_rows_only:
            last_rows = torch.tensor(
                [cu_seqlens_q[i + 1] - 1 for i in range(batch_size)],
                dtype=torch.long,
                device=device,
            )
            if self._model_selects_rows():
                extra["logits_rows"] = last_rows
                last_rows = None

        with torch.inference_mode():
            logits: torch.Tensor = self._model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=cache,
                cu_seqlens_q=cu_seqlens_q_t,
                **extra,
            )
            if last_rows is not None:
                logits = logits.index_select(1, last_rows)
        return logits

    def prefill(self, prompt_tokens: list[int]) -> tuple[PagedKVCache, torch.Tensor]:
        """Process the full prompt in one forward; return single-request cache + last logits.

        Convenience wrapper for golden tests and the decode-latency benchmark.
        """
        cache = PagedKVCache(self._block_pool)
        cache.add_request_slot()
        return self.prefill_chunk(cache, prompt_tokens, position_offset=0)

    def prefill_chunk(
        self,
        cache: PagedKVCache,
        chunk_tokens: list[int],
        position_offset: int,
    ) -> tuple[PagedKVCache, torch.Tensor]:
        """Process one chunk against an existing single-slot cache.

        Same packed forward as `forward_step`, with batch_size=1 enforced. Used
        as a convenience by tests; the scheduler builds packed inputs directly.
        """
        if cache.batch_size != 1:
            raise ValueError(f"prefill_chunk expects cache.batch_size == 1, got {cache.batch_size}")
        cu_seqlens_q = [0, len(chunk_tokens)]
        logits_list = self.forward_step(cache, chunk_tokens, cu_seqlens_q, [position_offset])
        return cache, logits_list[0]

    def decode(self, cache: PagedKVCache, last_token: int) -> tuple[PagedKVCache, torch.Tensor]:
        """Single-request convenience wrapper around `decode_batch`."""
        cache, logits_list = self.decode_batch(cache, [last_token])
        return cache, logits_list[0]

    def decode_batch(
        self, cache: PagedKVCache, last_tokens: list[int]
    ) -> tuple[PagedKVCache, list[torch.Tensor]]:
        """Run one batched decode step (q_len=1 per request) via `forward_step`.

        Each request contributes one new token; positions come from the cache's
        per-slot seq_lens (the absolute position of the new token).
        """
        batch_size = cache.batch_size
        if len(last_tokens) != batch_size:
            raise ValueError(
                f"last_tokens has length {len(last_tokens)} but cache batch_size={batch_size}"
            )
        cu_seqlens_q = list(range(batch_size + 1))  # [0, 1, 2, ..., B] — q_len=1 per request
        position_offsets = cache.seq_lens_list()
        logits_list = self.forward_step(cache, last_tokens, cu_seqlens_q, position_offsets)
        return cache, logits_list
