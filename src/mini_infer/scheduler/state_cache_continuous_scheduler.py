"""Continuous (ragged) batching scheduler for StateCache models (DeepSeek-V4).

True continuous batching: a running batch of up to `max_batch_size` requests,
each at its OWN position. New requests are admitted into free slots as soon as
they are available (prefilled, then merged into the batch); finished requests
free their slot immediately. Every step issues ONE ragged forward over the
running batch (`forward_decode_with_cache_ragged`), so requests of different
lengths, at different points in their own generation, share the model weights
and attention kernels.

This is the StateCache (DeepSeek-V4) counterpart to the packed-varlen
`ContinuousScheduler` that serves PagedKVCache models: same idea (a running batch
with dynamic admit / evict), but each request sits at its own position and the
batch steps through one ragged forward rather than appending to a paged KV cache.

The decode runs over all `max_batch_size` rows of a single batched `StateCache`.
Free rows compute throwaway output the engine ignores; a later admit overwrites
the row. At steady state (a full batch) there is no waste. Per-request output
equals running that request alone through `StateCacheGenerator` (the ragged
decode is bit-parity self-consistent with the scalar path).

Pass a `StatePrefixCache` to enable cross-request prefix sharing: a request whose
prompt extends a previously prefilled one restores that snapshot and replays only
the new suffix, skipping the shared prefill. This touches only per-slot prefill
(both paths leave the same row state); the decode loop is unchanged and output is
identical.

Pass `cuda_graph=True` to replay the decode step from a CUDA graph
(`DecodeCudaGraph`) instead of launching its kernels one by one. Only models
that declare `SUPPORTS_DECODE_CUDA_GRAPH` on a CUDA device can do this. The
graph is captured in `start()`, right after the batched cache is built.

Same start / stop / submit / run / stream interface as the other schedulers.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import logging
import queue
import threading
from collections.abc import Iterator
from typing import Any

import torch

from mini_infer.cache.state_prefix_cache import StatePrefixCache
from mini_infer.engine.cuda_graph_decode import DecodeCudaGraph, supports_decode_cuda_graph
from mini_infer.engine.sampler import sample
from mini_infer.engine.state_cache_generator import (
    StateCacheGenerator,
    prefill_with_prefix_cache,
)
from mini_infer.engine.stop_sequences import StopSequenceMatcher
from mini_infer.engine.tpu_compiled_state_decode import (
    TpuCompiledStateDecode,
    supports_tpu_compiled_state_decode,
)
from mini_infer.exceptions import EngineNotRunningError
from mini_infer.scheduler.load import SchedulerLoad
from mini_infer.scheduler.request_state import (
    FinishReason,
    GenerationResult,
    GenerationStep,
    Request,
    RequestHandle,
    RunningRequest,
    StepQueue,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _Slot:
    """A row of the batched StateCache and the request occupying it."""

    request: RunningRequest
    position: int  # global position of this request's next token to feed
    next_token: int  # the token to emit, then feed into the next forward


class StateCacheContinuousScheduler:
    """Ragged continuous batching for V4: dynamic admit / evict, one forward per step."""

    DEFAULT_OUTPUT_QUEUE_SIZE = 256
    IDLE_SLEEP_SECONDS = 0.005

    def __init__(
        self,
        generator: StateCacheGenerator,
        *,
        max_batch_size: int = 8,
        max_seq_len: int = 2048,
        prefix_cache: StatePrefixCache | None = None,
        cuda_graph: bool = False,
        tpu_compile: bool = False,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if cuda_graph and tpu_compile:
            raise ValueError("cuda_graph and tpu_compile are mutually exclusive")
        self._generator = generator
        self._model = generator.model
        self._device = generator.device
        self._dtype = generator.dtype
        prefill_fn = getattr(self._model, "forward_prefill_with_cache", None)
        self._prefill_last_token_only = callable(prefill_fn) and (
            "last_token_only" in inspect.signature(prefill_fn).parameters
        )
        if cuda_graph and not supports_decode_cuda_graph(self._model, self._device):
            raise ValueError(
                f"cuda_graph=True needs a CUDA device and a model with "
                f"SUPPORTS_DECODE_CUDA_GRAPH; got {type(self._model).__name__} on {self._device}"
            )
        if tpu_compile and not supports_tpu_compiled_state_decode(self._model, self._device):
            raise ValueError(
                f"tpu_compile=True needs a TPU device and a model with "
                f"decode_step_static; got {type(self._model).__name__} on {self._device}"
            )
        self._cuda_graph = cuda_graph
        self._tpu_compile = tpu_compile
        self._decode_graph: DecodeCudaGraph | TpuCompiledStateDecode | None = None
        self._max_batch_size = max_batch_size
        self._max_seq_len = max_seq_len
        # Opt-in cross-request prefix sharing. When set, a prompt that extends a
        # previously prefilled one restores that snapshot and replays only the
        # suffix, skipping the shared prefill; output is unchanged either way.
        # Off by default: snapshotting every prefill costs memory the caller
        # should choose to spend. Accessed only from the single engine thread.
        self._prefix_cache = prefix_cache
        self._waiting: queue.Queue[RunningRequest] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # The model's own cache class (StateCache for V4, KimiStateCache for
        # Kimi); built through the model factory so this scheduler never
        # names a concrete cache type.
        self._cache: Any = None
        self._slots: list[_Slot | None] = [None] * max_batch_size
        # See `ContinuousScheduler._stopping` and `ContinuousScheduler._crashed`.
        self._stopping = False
        self._crashed = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self._crashed:
            # Requests of the crashed thread must not move to the new one. See ADR-028.
            self._end_in_flight(crashed=True)
        self._stop_event.clear()
        self._crashed = False
        self._cache = self._model.build_state_cache(
            max_seq_len=self._max_seq_len,
            batch_size=self._max_batch_size,
            device=self._device,
            dtype=self._dtype,
        )
        # Capture before any admission: warmup and capture write into every row.
        if self._cuda_graph:
            self._decode_graph = DecodeCudaGraph(
                self._model, self._cache, batch_size=self._max_batch_size, device=self._device
            )
        elif self._tpu_compile:
            self._decode_graph = TpuCompiledStateDecode(
                self._model, self._cache, batch_size=self._max_batch_size, device=self._device
            )
        else:
            self._decode_graph = None
        self._slots = [None] * self._max_batch_size
        self._thread = threading.Thread(
            target=self._engine_loop, name="mini-infer-state-cache-continuous-engine", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Join the engine thread and end what is left, as `ContinuousScheduler.stop` does."""
        self._stopping = True
        try:
            self._stop_event.set()
            thread = self._thread
            if thread is not None:
                thread.join(timeout=timeout)
                self._thread = None
                if not thread.is_alive():
                    self._end_in_flight(crashed=self._crashed)
        finally:
            self._stopping = False

    @property
    def tokenizer(self) -> Any:
        """Return the tokenizer of the underlying generator."""
        return self._generator.tokenizer

    @property
    def is_running(self) -> bool:
        """Whether the engine thread is alive, so False after a crash."""
        return self._thread is not None and self._thread.is_alive()

    def load_stats(self) -> SchedulerLoad:
        """Return queue lengths and batch-slot use for `/metrics` and overload checks.

        Safe to call from any thread without a lock. A value can be one step old.
        """
        running = sum(1 for slot in list(self._slots) if slot is not None)
        return SchedulerLoad(
            num_waiting=self._waiting.qsize(),
            num_running=running,
            kv_cache_usage=running / self._max_batch_size,
            block_size=self._max_seq_len,
            num_blocks=self._max_batch_size,
        )

    def submit(self, request: Request) -> RequestHandle:
        """Enqueue a request. Its handle raises `EngineNotRunningError` if the thread dies."""
        thread = self._thread
        if thread is None or not thread.is_alive():
            raise EngineNotRunningError("scheduler not running; call start() before submit()")
        running = RunningRequest(
            request=request,
            output_queue=StepQueue(maxsize=self.DEFAULT_OUTPUT_QUEUE_SIZE),
        )
        self._waiting.put(running)
        thread_alive = thread.is_alive
        return RequestHandle(running, engine_alive=lambda: thread_alive() or self._stopping)

    def _end_in_flight(self, *, crashed: bool) -> None:
        """End every request in a slot or waiting. Call only after the engine thread exits.

        The cache rows need no cleanup, because `start()` builds a new cache.
        """
        leftover = [slot.request for slot in self._slots if slot is not None]
        self._slots = [None] * self._max_batch_size
        while True:
            try:
                leftover.append(self._waiting.get_nowait())
            except queue.Empty:
                break
        if not crashed:
            for running in leftover:
                self._finish(running, "cancelled")

    def run(self, request: Request) -> GenerationResult:
        return self.submit(request).wait()

    def stream(self, request: Request) -> Iterator[GenerationStep]:
        yield from self.submit(request).steps()

    # ---- engine ----

    def _engine_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                self._admit()
                if not any(self._slots):
                    # Idle: block briefly for an arrival rather than spin, then
                    # requeue it so the next pass admits it.
                    try:
                        running = self._waiting.get(timeout=self.IDLE_SLEEP_SECONDS)
                    except queue.Empty:
                        continue
                    self._waiting.put(running)
                    continue
                self._decode_step()
        except Exception:
            logger.exception("state-cache continuous engine thread crashed")
            self._crashed = True
            raise

    def _admit(self) -> None:
        """Prefill waiting requests into free slots until full or the queue drains."""
        for slot_idx in range(self._max_batch_size):
            if self._slots[slot_idx] is not None:
                continue
            try:
                running = self._waiting.get_nowait()
            except queue.Empty:
                return
            if running.cancel_event.is_set():
                self._finish(running, "cancelled")
                continue
            self._prefill_into_slot(running, slot_idx)

    def _prefill_into_slot(self, running: RunningRequest, slot_idx: int) -> None:
        tokenizer = self._generator.tokenizer
        if running.request.prompt_token_ids is not None:
            running.prompt_token_ids = list(running.request.prompt_token_ids)
        else:
            running.prompt_token_ids = tokenizer.encode(running.request.prompt)
        if running.request.sampling_params.stop:
            running.stop_matcher = StopSequenceMatcher(running.request.sampling_params.stop)
        prompt_ids = running.prompt_token_ids
        if not prompt_ids:
            self._finish(running, "stop")
            return
        if len(prompt_ids) + running.request.max_tokens > self._max_seq_len:
            self._finish(running, "length")
            return

        # Prefill in a temporary single-row cache, then copy the row into our slot.
        temp = self._model.build_state_cache(
            max_seq_len=self._max_seq_len,
            batch_size=1,
            device=self._device,
            dtype=self._dtype,
        )
        params = running.request.sampling_params
        if self._prefix_cache is not None:
            # Reuse a cached prompt prefix: restore + replay only the suffix into
            # `temp` instead of re-prefilling the shared prefix. Same end state.
            next_logits = prefill_with_prefix_cache(
                self._model,
                prompt_ids,
                state_cache=temp,
                prefix_cache=self._prefix_cache,
                device=self._device,
            )
            first_token = sample(next_logits, params, generated_ids=())
        else:
            input_ids = torch.tensor([prompt_ids], device=self._device, dtype=torch.long)
            with torch.inference_mode():
                if self._prefill_last_token_only:
                    model_any: Any = self._model
                    logits = model_any.forward_prefill_with_cache(
                        input_ids, state_cache=temp, last_token_only=True
                    )
                else:
                    logits = self._model.forward_prefill_with_cache(input_ids, state_cache=temp)
                first_token = sample(logits[0, -1, :], params, generated_ids=())
        self._copy_row(temp, src=0, dst=slot_idx)
        self._slots[slot_idx] = _Slot(
            request=running, position=len(prompt_ids), next_token=first_token
        )

    def _copy_row(self, src_cache: Any, *, src: int, dst: int) -> None:
        """Move a prefilled request into a batch row; each cache class owns its
        own row-copy (`StateCache.copy_row_from` / `KimiStateCache.copy_row_from`)."""
        assert self._cache is not None
        self._cache.copy_row_from(src_cache, src_row=src, dst_row=dst)

    def _decode_step(self) -> None:
        assert self._cache is not None
        tokenizer = self._generator.tokenizer
        eos = tokenizer.eos_token_id

        # 1. Emit each active slot's current token; finish + free the slots that stop.
        decode_slots: list[int] = []
        for slot_idx, slot in enumerate(self._slots):
            if slot is None:
                continue
            request = slot.request
            if request.cancel_event.is_set():
                self._finish(request, "cancelled")
                self._slots[slot_idx] = None
                continue
            if eos is not None and slot.next_token == eos:
                self._finish(request, "stop")  # EOS is not emitted
                self._slots[slot_idx] = None
                continue
            request.tokens_generated.append(slot.next_token)
            current_text = tokenizer.decode(request.tokens_generated)
            delta = current_text[len(request.last_text) :]
            request.last_text = current_text
            stopped = False
            if request.stop_matcher is not None:
                delta, stopped = request.stop_matcher.push(delta)
            self._emit(request, GenerationStep(text=delta, num_tokens=1))
            if stopped:
                self._finish(request, "stop")
                self._slots[slot_idx] = None
                continue
            if len(request.tokens_generated) >= request.request.max_tokens:
                self._finish(request, "length")
                self._slots[slot_idx] = None
                continue
            decode_slots.append(slot_idx)

        if not decode_slots:
            return

        # 2. One ragged forward over all rows (free rows compute ignored output).
        input_tokens = torch.zeros(self._max_batch_size, 1, dtype=torch.long)
        positions = torch.zeros(self._max_batch_size, dtype=torch.long)
        for slot_idx, slot in enumerate(self._slots):
            if slot is not None:
                input_tokens[slot_idx, 0] = slot.next_token
                positions[slot_idx] = slot.position
        if self._decode_graph is not None:
            # `positions` is on the host, so this check costs no device sync.
            self._cache.check_capacity(int(positions.max()) + 1)
            logits = self._decode_graph.replay(input_tokens, positions)
        else:
            with torch.inference_mode():
                logits = self._model.forward_decode_with_cache_ragged(
                    input_tokens.to(self._device),
                    positions=positions.to(self._device),
                    state_cache=self._cache,
                )

        # 3. Sample each still-active slot's next token; advance its position.
        for slot_idx in decode_slots:
            slot = self._slots[slot_idx]
            assert slot is not None
            slot.next_token = sample(
                logits[slot_idx, -1, :],
                slot.request.request.sampling_params,
                generated_ids=slot.request.tokens_generated,
            )
            slot.position += 1

    def _emit(self, running: RunningRequest, step: GenerationStep) -> None:
        try:
            running.output_queue.put_nowait(step)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                running.output_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                running.output_queue.put_nowait(step)

    def _finish(self, running: RunningRequest, reason: FinishReason) -> None:
        if running.stop_matcher is not None:
            remainder = running.stop_matcher.flush()
            if remainder:
                self._emit(running, GenerationStep(text=remainder, num_tokens=0))
        running.finish_reason = reason
        terminal = GenerationStep(text="", finish_reason=reason)
        try:
            running.output_queue.put_nowait(terminal)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                running.output_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                running.output_queue.put_nowait(terminal)
