"""Continuous batching scheduler with a dedicated engine thread.

The scheduler accepts requests asynchronously, admits them when the KV block pool
has room, drives them through chunked prefill and decode, and frees blocks when
each completes. A single engine thread owns the model and the running batch;
API threads only enqueue requests and drain per-request output queues.

Each step does:
1. Mark cancelled requests DONE. For DECODING requests, sample the next token
   from prior `last_logits`, emit it, and check finish conditions. Some
   requests transition to DONE here. After a recoverable OOM, a request feeds
   its already emitted tokens again.
2. Reap any DONE requests (free blocks, shift batch indices): those that
   finished in the last verify, by a cancel, or in step 1.
3. Admit waiting requests into the freed slots while the block pool has room.
   New requests get a slot in the shared `_batched_cache` immediately (no
   per-request temp cache); their first chunk lands in this step's forward.
4. Build packed inputs over the alive in-flight set: each prefilling request
   contributes its next chunk's tokens, each decoding request contributes the
   tokens from step 1. ONE `runner.forward_step_packed(...)` call per step.
5. Distribute per-request last-position logits and advance prefill state.

With `dspark` set, admission decides once whether a request speculates. A
speculator feeds `[anchor, *offered]`: its last committed token, then a drafted
block that the same forward verifies. Plain requests share the batch.
Speculators add two phases:

1b. `_draft_speculators`: draft a block from the anchor and the injected
    context (target hidden states at the tap layers).
3b. `_schedule_verify_lengths` (only with `DSparkSpec.capacity`): after
    admission, cut each proposal to the verify length that maximizes the
    expected tokens per second of the step (ADR-061).
5b. `_verify_speculators`: accept a prefix of the draft plus one bonus token,
    emit them, roll the slot back to the committed length, and take the next
    injected context from this forward.

(INV): the target slot length equals the draft cache length plus the context
rows. See ADR-031.

With `async_sampling` on (the default on CUDA), step 5 also samples the next
token of every plain decoder on the device and starts its copy to the host
without waiting. When the next step is a plain decode step with nothing to
admit, step 1 feeds those ids to the device through `DeviceTokens`, launches
the forward, and reads the ids on the host only after that, to emit them and
apply the finish conditions. The host work of a step then overlaps the GPU
work of the step before it. A request that hit EOS or `max_tokens` runs one
extra step, whose row nobody reads.

Throughput-wise this is "Approach 2": prefill chunks and decode tokens share
the same forward pass. The matmul cost amortizes across all in-flight q-tokens.
"""

import contextlib
import dataclasses
import json
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from typing import Any, Literal

import torch

from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.device import is_cuda_device
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.dspark.spec import DSparkSpec
from mini_infer.engine.dspark.verify_scheduler import (
    schedule_verify_lengths,
    survival_probabilities,
)
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.proposer import DraftProposer, DraftState, verify_proposal
from mini_infer.engine.sampler import sample, sample_batch, sample_tokens
from mini_infer.engine.stop_sequences import StopSequenceMatcher
from mini_infer.engine.tokenizer import TextStream, Tokenizer
from mini_infer.exceptions import EngineNotRunningError, OutOfMemoryError
from mini_infer.scheduler.load import SchedulerLoad
from mini_infer.scheduler.request_state import (
    FinishReason,
    GenerationResult,
    GenerationStep,
    Request,
    RequestHandle,
    RequestState,
    RunningRequest,
    StepQueue,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _DeferredTokens:
    """The next tokens of the last forward: sampled on the device, not yet read by the host.

    `tokens` is the `(rows,)` id tensor on the device, one row per request in
    `requests`. `host` is its pinned copy in flight and `ready` the CUDA event
    behind that copy (None off CUDA). The next step can feed `tokens` to the
    device through `DeviceTokens`; `read` gives the host the values.
    """

    tokens: torch.Tensor
    requests: list[RunningRequest]
    host: torch.Tensor
    ready: Any
    _ids: list[int] | None = dataclasses.field(default=None, init=False)
    _rows: dict[int, int] = dataclasses.field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._rows = {id(req): row for row, req in enumerate(self.requests)}

    def row_of(self, req: RunningRequest) -> int | None:
        """The row of `req` in `tokens`, or None when the last forward did not sample for it."""
        return self._rows.get(id(req))

    def read(self) -> list[int]:
        """The ids on the host. The first call waits for the copy."""
        if self._ids is None:
            if self.ready is not None:
                self.ready.synchronize()
            self._ids = self.host.tolist()
        return self._ids


class ContinuousScheduler:
    """FIFO multi-request scheduler with chunked prefill and packed forwards.

    A single engine thread owns the model and one shared `PagedKVCache`. The
    cache holds a slot for every in-flight request (prefilling or decoding).
    Each engine step samples decoders, reaps the requests that finished, admits
    new requests into the freed slots if the pool has capacity, then runs ONE
    batched forward over the alive set via `runner.forward_step_packed(...)`.

    Lifecycle: call `start()` once before `submit()`; call `stop()` at shutdown
    to join the engine thread. The FastAPI lifespan does this for the HTTP
    server; tests do it via a fixture.
    """

    # Per-request output queue cap. Each item is a small GenerationStep; in
    # normal operation the consumer (SSE stream / wait()) drains as fast as the
    # engine produces, so the queue rarely holds more than 1-2 items. 256 is
    # generous headroom for transient consumer hiccups (network blip on a
    # streaming HTTP client) without burning meaningful memory.
    DEFAULT_OUTPUT_QUEUE_SIZE = 256

    # Extra blocks reserved beyond the prompt at admission time, so a request
    # has decode runway before the engine hits the pool again. 8 blocks * 16
    # tokens/block = 128 tokens of decode capacity. If a request needs more, we
    # currently allocate during decode (and may OOM if the pool is full).
    # Production engines preempt instead; that's tracked as a follow-up.
    DEFAULT_DECODE_HEADROOM_BLOCKS = 8

    # Engine-thread idle poll interval. When there's no work, the loop waits
    # this long before checking again. 5 ms = 200 Hz: low enough that newly
    # submitted requests start within ~5 ms (imperceptible for HTTP), high
    # enough not to spin the CPU. A signal-based wake on submit would be better
    # but adds complexity for negligible payoff at our scale.
    IDLE_SLEEP_SECONDS = 0.005

    # Prompt tokens processed per prefilling request per scheduler step. 256 is
    # vLLM/SGLang's default and balances two concerns: small enough that a long
    # prefill doesn't monopolize the engine for too long (so decoders make
    # progress), large enough that the per-step overhead (Python-side input
    # build + model.forward call) doesn't dominate the per-token cost. Tuneable
    # via the constructor; benchmarks should sweep this value.
    DEFAULT_CHUNK_SIZE = 256

    def __init__(
        self,
        runner: ModelRunner,
        max_concurrent: int = 16,
        decode_headroom_blocks: int = DEFAULT_DECODE_HEADROOM_BLOCKS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        trace_out: str | None = None,
        dspark: DSparkSpec | None = None,
        proposer: DraftProposer | None = None,
        async_sampling: bool | None = None,
        preemption_mode: Literal["cancel", "recompute", "swap"] = "cancel",
    ) -> None:
        if preemption_mode not in {"cancel", "recompute", "swap"}:
            raise ValueError(
                f"preemption_mode must be 'cancel', 'recompute', or 'swap'; got {preemption_mode!r}"
            )
        if preemption_mode == "swap" and runner.block_pool.host_pool is None:
            raise ValueError(
                "preemption_mode='swap' requires a BlockPool with an attached HostBlockPool"
            )
        if dspark is not None and proposer is not None:
            raise ValueError("pass either dspark or proposer, not both")
        active_proposer: DraftProposer | None = dspark if dspark is not None else proposer
        # Prefix-cache hits skip the forward, so they give no tapped hidden
        # states for proposers that depend on taps (such as DSpark; ADR-031).
        if (
            active_proposer is not None
            and active_proposer.requires_hidden_state_taps
            and runner.block_pool.prefix_cache is not None
        ):
            raise ValueError(
                "speculative decoding with hidden-state taps cannot run with a prefix cache: "
                "cached prompt positions never produce the tapped hidden states "
                "the drafter needs. Construct the runner with prefix_cache=False."
            )
        if (
            active_proposer is not None
            and active_proposer.requires_hidden_state_taps
            and not runner.supports_hidden_state_taps
        ):
            raise ValueError(
                f"speculative decoding with hidden-state taps needs a target whose forward "
                f"accepts tap_layers/hidden_state_sink; {type(runner).__name__} does not."
            )
        self._runner = runner
        self._proposer = active_proposer
        self._preemption_mode: Literal["cancel", "recompute", "swap"] = preemption_mode
        self._max_concurrent = max_concurrent
        self._decode_headroom = decode_headroom_blocks
        self._chunk_size = chunk_size
        # Sample on the device and read the ids one step late, so the host work
        # of a step overlaps the GPU work of the step before it. None: on CUDA.
        if async_sampling is None:
            async_sampling = is_cuda_device(getattr(runner, "device", "cpu"))
        self._async_sampling = async_sampling
        # Ask the runner for the logits of each request's last row only, when
        # it takes `last_rows_only`. A step that verifies a proposal needs every row.
        self._last_rows_only = bool(getattr(runner, "supports_last_rows", False))
        # The ids of the last forward while the host has not read them.
        self._deferred: _DeferredTokens | None = None
        self._waiting: queue.Queue[RunningRequest] = queue.Queue()
        self._preempted: deque[RunningRequest] = deque()
        self._running: list[RunningRequest] = []
        self._batched_cache: PagedKVCache | None = None
        # Slot lengths before the packed forward, for `_roll_back_partial_append`.
        # Not None only while a forward runs or after one raised.
        self._pre_forward_seq_lens: list[int] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # True while `stop()` runs. Handles then count the engine as alive,
        # because `stop()` sends the terminal steps after the thread exits.
        self._stopping = False
        # Set when an exception kills the engine thread. `stop()` reads it after
        # the join, so that a crash does not become 'cancelled'. See ADR-028.
        self._crashed = False
        # Chrome Trace Event recording. When `trace_out` is set, each engine
        # step that runs a forward appends a duration event to `_trace_events`;
        # `stop()` writes them out as JSON. `_trace_t0` anchors `ts` at zero
        # for the first recorded step so the timeline starts at the origin.
        self._trace_out = trace_out
        self._trace_events: list[dict[str, object]] | None = [] if trace_out is not None else None
        self._trace_t0: float | None = None

    @property
    def tokenizer(self) -> Tokenizer:
        """Return the tokenizer of the underlying runner."""
        return self._runner.tokenizer

    @property
    def is_running(self) -> bool:
        """Whether the engine thread is alive.

        False before `start()`, after `stop()`, and after a crash (any exception
        other than `OutOfMemoryError`).
        """
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Spawn the engine thread. Idempotent if the thread is already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        if self._crashed:
            # No `stop()` ended the requests of the dead thread. Their handles
            # watch that thread, and their state can be half-updated.
            self._end_in_flight(crashed=True)
        self._stop_event.clear()
        self._crashed = False
        self._thread = threading.Thread(
            target=self._engine_loop, name="mini-infer-engine", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal the engine thread to exit, join it, and end the requests left.

        After a clean join, each leftover request ends as 'cancelled'. After a
        crash, they get no terminal step, so their handles raise
        `EngineNotRunningError`. Both cases free the blocks, so a later `start()`
        begins empty. If the join times out, `stop()` ends nothing, because the
        thread can still change the state. The handles then fail through the
        liveness check.
        """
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
        if self._trace_events is not None and self._trace_out is not None:
            with open(self._trace_out, "w") as f:
                json.dump({"traceEvents": self._trace_events}, f)

    def load_stats(self) -> SchedulerLoad:
        """Return the queue lengths and KV-cache use now, for `/metrics`.

        Safe to call from any thread. It reads the engine's state without a lock,
        so a value can be one step old.
        """
        pool = self._runner.block_pool
        prefix_cache = pool.prefix_cache
        free_blocks = pool.num_free_blocks
        if prefix_cache is not None:
            free_blocks += prefix_cache.num_evictable
        # `list()` copies in one step, so the engine thread cannot change the
        # list while this counts it.
        running = sum(1 for r in list(self._running) if r.state != RequestState.DONE)
        return SchedulerLoad(
            num_waiting=self._waiting.qsize(),
            num_running=running,
            kv_cache_usage=1.0 - free_blocks / pool.num_blocks,
            block_size=pool.block_size,
            num_blocks=pool.num_blocks,
        )

    def submit(self, request: Request) -> RequestHandle:
        """Enqueue a request and return a handle the caller drains for output.

        The handle watches the engine thread that runs now, not a later one. It
        raises `EngineNotRunningError` if that thread dies.
        """
        thread = self._thread
        if thread is None or not thread.is_alive():
            raise EngineNotRunningError("scheduler not running; call start() before submit()")
        running = RunningRequest(
            request=request,
            output_queue=StepQueue(maxsize=self.DEFAULT_OUTPUT_QUEUE_SIZE),
        )
        self._waiting.put(running)
        # Read the thread before `_stopping`. Then a dead thread with `_stopping`
        # False means a crash or a `stop()` that already pushed its terminal steps.
        thread_alive = thread.is_alive
        return RequestHandle(running, engine_alive=lambda: thread_alive() or self._stopping)

    def _end_in_flight(self, *, crashed: bool) -> None:
        """End every request still running or waiting, and free their blocks.

        Callers run this only after the engine thread exited, so no thread
        changes this state. A `submit()` during `stop()` can enqueue after the
        drain. Its handle then fails through the liveness check.
        """
        self._deferred = None
        leftover = [r for r in self._running if r.state != RequestState.DONE]
        host_pool = self._runner.block_pool.host_pool
        while self._preempted:
            preempted_req = self._preempted.popleft()
            if preempted_req.swapped_slot is not None and host_pool is not None:
                host_pool.free_swapped_blocks(preempted_req.swapped_slot.host_block_ids)
                preempted_req.swapped_slot = None
            leftover.append(preempted_req)
        while True:
            try:
                leftover.append(self._waiting.get_nowait())
            except queue.Empty:
                break
        for req in leftover:
            if crashed:
                req.state = RequestState.DONE
            else:
                self._finish(req, "cancelled")
        if not crashed:
            self._reap_done()
            return
        try:
            self._reap_done()
        except Exception:
            # A crash mid-step can leave the cache half-updated. Only these blocks leak.
            logger.exception("stop(): could not free the KV blocks after the crash")
            self._running.clear()
            self._batched_cache = None

    def run(self, request: Request) -> GenerationResult:
        """Submit and block until the request completes; returns the aggregated result."""
        return self.submit(request).wait()

    def stream(self, request: Request) -> Iterator[GenerationStep]:
        """Submit and yield each generation step as the engine produces it."""
        yield from self.submit(request).steps()

    def _engine_loop(self) -> None:
        """Engine-thread main loop; runs `_step()` until `stop()` is signaled.

        Mid-step OOM is recoverable: the pool can hand out blocks during a
        forward (decode growth, partial prefill chunk needing a new block)
        and may run out even after admission accepted everyone. Killing the
        engine thread on that would take down every in-flight request and
        every future one. Instead we preempt the youngest still-prefilling
        request and let the loop retry; the cancelled request returns
        `finish_reason="cancelled"` to its client. Other exceptions still
        crash the thread loudly, because they signal real bugs.

        The crash handler wraps the whole loop, so an OOM-handler error is a crash too.
        """
        try:
            while not self._stop_event.is_set():
                try:
                    self._step()
                except OutOfMemoryError:
                    logger.warning("engine OOM during step; preempting youngest in-flight request")
                    self._preempt_on_oom()
                # When fully idle, wait briefly so we don't spin the CPU.
                if not self._running and not self._preempted and self._waiting.empty():
                    self._stop_event.wait(timeout=self.IDLE_SLEEP_SECONDS)
        except Exception:
            logger.exception("engine thread crashed")
            self._crashed = True
            raise

    def _preempt_on_oom(self) -> None:
        """Cancel the youngest in-flight request and reap so the loop can retry.

        Picks a prefiller over a decoder when possible: prefillers haven't
        emitted any user-visible output yet, so the user-facing damage is
        smaller. Among prefillers we cancel the most recently admitted one
        (FILO), matching the intuition that the most recent admission is
        what pushed us past the watermark.

        The survivors repeat the failed step exactly: slots roll back, plain
        decoders resend `pending_decode_tokens`, and speculators reuse their
        round. So the client never gets a token twice.
        """
        # Roll back before the reap. The snapshot uses the slot indices of the
        # failed forward, and the reap shifts them.
        self._roll_back_partial_append()
        candidates = [
            r
            for r in self._running
            if r.state in (RequestState.PREFILLING, RequestState.CHUNKED_PREFILLING)
        ]
        if not candidates:
            candidates = [r for r in self._running if r.state == RequestState.DECODING]
        if not candidates:
            return
        # `_running` preserves admission order; youngest is at the back.
        victim = candidates[-1]
        alive_count = sum(1 for r in self._running if r.state != RequestState.DONE)
        if self._preemption_mode == "cancel" or alive_count <= 1:
            self._finish(victim, "cancelled")
            self._reap_done()
            return
        if self._preemption_mode == "swap":
            if self._preempt_swap(victim):
                return
            logger.warning("host pool full during swap preemption; falling back to recompute")
        self._preempt_recompute(victim)

    def _evict_running_slot(self, victim: RunningRequest) -> None:
        """Remove `victim` from `self._running` and shift later `batch_idx` values."""
        old_idx = victim.batch_idx
        self._running.remove(victim)
        victim.batch_idx = None
        victim.spec = None
        self._deferred = None
        if old_idx is not None:
            for surviving in self._running:
                if surviving.batch_idx is not None and surviving.batch_idx > old_idx:
                    surviving.batch_idx -= 1
        if not self._running and self._batched_cache is not None:
            self._batched_cache = None

    def _preempt_swap(self, victim: RunningRequest) -> bool:
        """Move `victim`'s KV blocks to `HostBlockPool` and park it in `_preempted`."""
        if self._batched_cache is None or victim.batch_idx is None:
            return False
        slot_len = self._batched_cache.seq_lens_list()[victim.batch_idx]
        if slot_len == 0:
            self._batched_cache.remove_request(victim.batch_idx)
            self._evict_running_slot(victim)
            victim.state = RequestState.WAITING
            self._preempted.appendleft(victim)
            return True
        try:
            swapped = self._batched_cache.swap_out_slot(victim.batch_idx)
        except OutOfMemoryError:
            return False
        self._evict_running_slot(victim)
        victim.swapped_slot = swapped
        self._preempted.appendleft(victim)
        return True

    def _preempt_recompute(self, victim: RunningRequest) -> None:
        """Drop `victim`'s GPU KV blocks and re-queue it to re-prefill its history."""
        if self._batched_cache is not None and victim.batch_idx is not None:
            self._batched_cache.remove_request(victim.batch_idx)
        self._evict_running_slot(victim)
        victim.last_logits = None
        victim.tokens_prefilled = 0
        if victim.tokens_generated:
            victim.recompute_prefill_ids = [*victim.prompt_token_ids, *victim.tokens_generated]
            victim.pending_decode_tokens = None
        victim.state = RequestState.WAITING
        self._preempted.appendleft(victim)

    def _roll_back_partial_append(self) -> None:
        """Return every slot to the length it had before the forward that raised.

        On layer 0, `append_kv_packed` advances each slot's count and allocates
        its blocks before it writes any K/V. An OOM at slot j leaves slots
        0..j-1 with claimed positions that hold no data. Without this rollback,
        the retry writes a plain decoder's token at the wrong position silently.
        A speculator fails its start-vs-slot assertion and kills the engine.

        Speculator state needs no undo: drafting ends before the forward, and
        the retry reuses the proposal. A draft cache rollback on that reuse path
        breaks (INV). Every slot can take `truncate_to`, because it is a no-op at
        the current length. Publication happens on the last layer, so a layer-0
        failure leaves no new published block for `truncate_to` to cut into. The
        slot that raised keeps its new blocks until the retry reuses them or
        `remove_request` frees them. See ADR-031.
        """
        snapshot = self._pre_forward_seq_lens
        self._pre_forward_seq_lens = None
        if snapshot is None or self._batched_cache is None:
            return
        cache = self._batched_cache
        assert len(snapshot) == cache.batch_size, (
            f"saved {len(snapshot)} slot lengths for a batch of {cache.batch_size}; "
            "a slot was added or removed between the forward and the rollback"
        )
        for batch_idx, length in enumerate(snapshot):
            cache.truncate_to(batch_idx, length)

    def _step(self) -> None:
        """One scheduler iteration: sample/draft, reap, admit, forward, verify.

        The reap comes before admission, so that a request that finished (in
        the last verify, by a cancel, or in this step's sampling) frees its
        slot and blocks for a waiting request in this same forward.

        A step whose every request takes its next token from the deferred ids
        of the last forward runs `_async_decode_step` instead, and reads those
        ids after its own forward started.
        """
        step_start = time.perf_counter() if self._trace_events is not None else 0.0

        self._cancel_pending()
        if self._deferred is not None and self._next_step_is_async():
            self._async_decode_step(step_start)
            return
        sampled_decode_tokens = self._sample_decoders()
        draft_start = time.perf_counter()
        sampled_decode_tokens.update(self._draft_speculators())
        draft_seconds = time.perf_counter() - draft_start
        self._reap_done()
        self._admit_waiting()
        # Admission ends rejected, empty, and already-cancelled requests on the
        # spot. Reap them now, so `_running` holds only requests in flight after
        # the step and a rejected speculator's state goes at once.
        self._reap_done()
        alive = [
            r
            for r in self._running
            if r.state
            in (
                RequestState.PREFILLING,
                RequestState.CHUNKED_PREFILLING,
                RequestState.DECODING,
            )
        ]
        # A swapped-in DECODING request rejoined `_running` inside `_admit_waiting`
        # after `_sample_decoders` ran; carry over its already-emitted pending tokens.
        for req in alive:
            if (
                req.state == RequestState.DECODING
                and id(req) not in sampled_decode_tokens
                and req.pending_decode_tokens is not None
            ):
                sampled_decode_tokens[id(req)] = req.pending_decode_tokens

        # The batch is final only after admission, so the verify lengths come last.
        self._schedule_verify_lengths(alive, sampled_decode_tokens, draft_seconds)

        # Snapshot the phase BEFORE `_packed_forward` mutates request states
        # (e.g. PREFILLING -> DECODING when the last chunk lands).
        trace_phase: str | None = None
        n_verify = 0
        if alive and self._trace_events is not None:
            trace_phase = self._classify_phase(alive)
            # Count verify windows now, because the verify phase clears `offered`.
            n_verify = sum(1 for r in alive if r.spec is not None and r.spec.offered is not None)

        total_q = 0
        if alive:
            packed_logits, cu_seqlens_q, sink = self._packed_forward(alive, sampled_decode_tokens)
            total_q = cu_seqlens_q[-1]
            self._verify_speculators(alive, packed_logits, cu_seqlens_q, sink)

        if alive and self._trace_events is not None:
            assert trace_phase is not None
            self._record_step(step_start, trace_phase, len(alive), total_q, n_verify)

    def _record_step(
        self, step_start: float, phase: str, batch: int, total_q: int, n_verify: int
    ) -> None:
        """Append the duration event of a step that ran a forward to the trace."""
        if self._trace_events is None:
            return
        if self._trace_t0 is None:
            self._trace_t0 = step_start
        self._trace_events.append(
            {
                "name": "step",
                "ph": "X",
                "ts": (step_start - self._trace_t0) * 1e6,
                "dur": (time.perf_counter() - step_start) * 1e6,
                "pid": 0,
                "tid": 0,
                # Step cost follows total_q (q-tokens), not B (requests).
                # Prefill chunks and verify windows make total_q exceed B.
                "args": {
                    "B": batch,
                    "phase": phase,
                    "total_q": total_q,
                    "n_verify": n_verify,
                },
            }
        )

    def _next_step_is_async(self) -> bool:
        """Whether the coming step can take every input id from `_deferred` unread.

        After the reap, every request in flight must be a plain decoder whose
        next token sits in the deferred tensor, and admission must have nothing
        to seat. Then the step is a decode step of one device-side token per
        slot. Any other step reads the tokens first and runs the usual path.
        """
        deferred = self._deferred
        assert deferred is not None
        self._reap_done()
        alive = [r for r in self._running if r.state != RequestState.DONE]
        if not alive:
            return False
        for req in alive:
            if (
                req.state != RequestState.DECODING
                or req.spec is not None
                or req.pending_decode_tokens is not None
                or bool(req.request.sampling_params.logits_processors)
                or deferred.row_of(req) is None
            ):
                return False
        return len(alive) >= self._max_concurrent or (not self._preempted and self._waiting.empty())

    def _async_decode_step(self, step_start: float) -> None:
        """A decode step that starts before the host reads the tokens it feeds.

        The forward takes each slot's next token from the deferred tensor of
        the last forward (`DeviceTokens`) and samples its own outputs on the
        device. Only then does the host read the ids of the last forward, emit
        them and apply the finish conditions. So the GPU has this step queued
        while the host handles the previous one. A request that finished at
        the last step has run this step too; nobody reads its row, and the
        reap frees its slot before the next step.
        """
        deferred = self._deferred
        assert deferred is not None and self._batched_cache is not None
        cache = self._batched_cache
        alive = [r for r in self._running if r.state != RequestState.DONE]
        rows: list[int] = []
        for index, req in enumerate(alive):
            # `index` is both the packed position and the slot, as in `_packed_forward`.
            assert req.batch_idx is not None and req.batch_idx == index
            row = deferred.row_of(req)
            assert row is not None, "every decoder of an async step has a deferred token"
            rows.append(row)
        cache_seq_lens = cache.seq_lens_list()
        cu_seqlens_q = list(range(len(alive) + 1))
        self._pre_forward_seq_lens = cache_seq_lens
        packed_logits = self._runner.forward_step_packed(
            cache, DeviceTokens(deferred.tokens, rows), cu_seqlens_q, cache_seq_lens
        )
        self._pre_forward_seq_lens = None
        for index, req in enumerate(alive):
            req.last_logits = packed_logits[0, index, :]
        # Sample this step on the device before the host reads the last one,
        # so the read never stands between two forwards.
        self._deferred = self._defer_sampling(alive, packed_logits[0, : len(alive)])
        self._consume_deferred(deferred)
        self._record_step(step_start, "decode", len(alive), len(alive), 0)

    def _consume_deferred(self, deferred: _DeferredTokens) -> None:
        """Emit the ids of the last forward and finish the requests that are done.

        A request that is no longer a plain decoder with nothing pending (it was
        cancelled, or it finished) takes nothing from here.
        """
        ids = deferred.read()
        for req, token in zip(deferred.requests, ids, strict=True):
            if req.state == RequestState.DECODING and req.pending_decode_tokens is None:
                self._consume_token(req, token)

    def _defer_after_forward(
        self, alive: list[RunningRequest], packed_logits: torch.Tensor, logit_rows: list[int]
    ) -> _DeferredTokens | None:
        """Sample on the device for every plain decoder of the forward that just ran.

        Request `index` has its rows of `packed_logits` from `logit_rows[index]`
        up to `logit_rows[index + 1]`. A request that finished its prefill in
        this forward counts: its last row holds the logits of its first token.
        With no such request, None.
        """
        decoders = [
            (index, req)
            for index, req in enumerate(alive)
            if req.state == RequestState.DECODING
            and req.spec is None
            and not req.request.sampling_params.logits_processors
        ]
        if not decoders:
            return None
        last_rows = [logit_rows[index + 1] - 1 for index, _ in decoders]
        if last_rows == list(range(len(alive))):
            logits = packed_logits[0, : len(alive)]
        else:
            on_cuda = is_cuda_device(packed_logits.device)
            index = torch.tensor(last_rows, dtype=torch.long, pin_memory=on_cuda)
            logits = packed_logits[0].index_select(
                0, index.to(packed_logits.device, non_blocking=on_cuda)
            )
        return self._defer_sampling([req for _, req in decoders], logits)

    def _defer_sampling(
        self, requests: list[RunningRequest], logits: torch.Tensor
    ) -> _DeferredTokens:
        """Sample one id per row on the device and start its copy to the host.

        Nothing here waits for the GPU. The ids feed the next step through
        `DeviceTokens`, and `_DeferredTokens.read` waits for the copy when the
        host needs the values.
        """
        tokens = sample_tokens(logits, [req.request.sampling_params for req in requests])
        on_cuda = is_cuda_device(tokens.device)
        host = torch.empty(len(requests), dtype=torch.long, pin_memory=on_cuda)
        host.copy_(tokens, non_blocking=on_cuda)
        ready = None
        if on_cuda:
            ready = torch.cuda.Event()  # type: ignore[no-untyped-call]
            ready.record()
        return _DeferredTokens(tokens=tokens, requests=list(requests), host=host, ready=ready)

    @staticmethod
    def _classify_phase(alive: list[RunningRequest]) -> str:
        """Label the step as prefill / decode / mixed for the trace timeline."""
        states = {r.state for r in alive}
        if states <= {RequestState.PREFILLING, RequestState.CHUNKED_PREFILLING}:
            return "prefill"
        if states == {RequestState.DECODING}:
            return "decode"
        return "mixed"

    def _cancel_pending(self) -> None:
        """Mark any cancellation-flagged in-flight requests as DONE.

        Cancellation is set on the request handle from the API thread (e.g.
        the SSE generator detecting client disconnect). Picking it up here,
        before sampling and the forward pass, lets the next `_reap_done`
        free the slot's blocks at the same boundary as a natural finish.
        """
        for req in self._running:
            if req.cancel_event.is_set() and req.state != RequestState.DONE:
                self._finish(req, "cancelled")

    def _admit_waiting(self) -> None:
        """Move waiting requests into the running batch while the block pool has room.

        New admits get a slot in the shared `_batched_cache` immediately; their
        first chunk lands in this step's forward. When a prefix cache is
        configured, the slot's blocks are pre-populated with cached prefix
        blocks (no new allocation needed for those positions), and evictable
        cached blocks count toward the admission budget since the pool can
        reclaim them on demand.
        """
        block_pool = self._runner.block_pool
        prefix_cache = block_pool.prefix_cache
        host_pool = block_pool.host_pool
        block_size = block_pool.block_size
        # Count seated requests only. A request that admission ends on the spot
        # (cancelled, empty, or rejected) holds no slot and must not block the
        # waiter behind it.
        seated = sum(1 for r in self._running if r.state != RequestState.DONE)

        # Resume preempted (swapped or recompute) requests ahead of new arrivals.
        while seated < self._max_concurrent and self._preempted:
            resuming = self._preempted[0]
            if resuming.cancel_event.is_set():
                self._preempted.popleft()
                if resuming.swapped_slot is not None and host_pool is not None:
                    host_pool.free_swapped_blocks(resuming.swapped_slot.host_block_ids)
                    resuming.swapped_slot = None
                self._finish(resuming, "cancelled")
                self._running.append(resuming)
                continue

            available_blocks = block_pool.num_free_blocks
            if prefix_cache is not None:
                available_blocks += prefix_cache.num_evictable

            if resuming.swapped_slot is not None:
                swapped = resuming.swapped_slot
                needed = len(swapped.host_block_ids)
                if needed > block_pool.num_blocks:
                    self._preempted.popleft()
                    if host_pool is not None:
                        host_pool.free_swapped_blocks(swapped.host_block_ids)
                    resuming.swapped_slot = None
                    self._finish(resuming, "cancelled")
                    self._running.append(resuming)
                    continue
                required = min(block_pool.num_blocks, needed + self._decode_headroom)
                if available_blocks < required:
                    return
                if self._batched_cache is None:
                    self._batched_cache = PagedKVCache(block_pool)
                resuming.batch_idx = self._batched_cache.swap_in_slot(swapped)
                resuming.swapped_slot = None
                self._preempted.popleft()
                self._running.append(resuming)
                seated += 1
                continue

            prefill_ids = (
                resuming.recompute_prefill_ids
                if resuming.recompute_prefill_ids is not None
                else resuming.prompt_token_ids
            )
            needed = math.ceil(len(prefill_ids) / block_size)
            if needed > block_pool.num_blocks:
                self._preempted.popleft()
                self._finish(resuming, "cancelled")
                self._running.append(resuming)
                continue
            required = min(block_pool.num_blocks, needed + self._decode_headroom)
            if available_blocks < required:
                return
            if self._batched_cache is None:
                self._batched_cache = PagedKVCache(block_pool)
            resuming.batch_idx = self._batched_cache.add_request_slot(prompt_token_ids=prefill_ids)
            resuming.tokens_prefilled = self._batched_cache.seq_lens_list()[resuming.batch_idx]
            resuming.state = RequestState.PREFILLING
            self._preempted.popleft()
            self._running.append(resuming)
            seated += 1

        while seated < self._max_concurrent:
            try:
                running = self._waiting.get_nowait()
            except queue.Empty:
                return

            # API-side cancel before admission: drop without tokenizing.
            if running.cancel_event.is_set():
                self._finish(running, "cancelled")
                self._running.append(running)
                continue

            if running.request.prompt_token_ids is not None:
                running.prompt_token_ids = list(running.request.prompt_token_ids)
            else:
                running.prompt_token_ids = self._runner.tokenizer.encode(running.request.prompt)

            if running.request.sampling_params.stop:
                running.stop_matcher = StopSequenceMatcher(running.request.sampling_params.stop)

            # An empty prompt fails an assertion in `_packed_forward`, which kills
            # the engine thread. Finish it here with no output, as
            # StateCacheContinuousScheduler does.
            if not running.prompt_token_ids:
                logger.info("empty prompt: finishing request without generating")
                self._finish(running, "stop")
                self._running.append(running)
                continue

            running.spec = self._spec_state_for(running)

            block_size = block_pool.block_size
            plain_blocks = (
                math.ceil(len(running.prompt_token_ids) / block_size) + self._decode_headroom
            )
            required_blocks = plain_blocks
            if running.spec is not None:
                assert self._proposer is not None
                # Truncation frees the rejected positions of each round, so only
                # the verify window in flight needs extra blocks. See ADR-031.
                spec_blocks = math.ceil((self._proposer.max_draft_tokens + 1) / block_size) + 1
                if plain_blocks + spec_blocks > block_pool.num_blocks:
                    # Speculation must never refuse a request that the plain path can serve.
                    logger.info(
                        "request not speculating: pool capacity %d cannot hold its prompt "
                        "plus %d blocks of verify-window headroom",
                        block_pool.num_blocks,
                        spec_blocks,
                    )
                    running.spec = None
                else:
                    required_blocks = plain_blocks + spec_blocks

            # Permanent rejection: if the request needs more blocks than the
            # pool can EVER provide, no amount of waiting helps. Reject with
            # finish_reason="cancelled" instead of unconditionally re-enqueuing
            # (which would otherwise let one oversized request block every
            # smaller request behind it forever).
            if required_blocks > block_pool.num_blocks:
                logger.warning(
                    "rejecting request: required_blocks=%d exceeds pool capacity=%d",
                    required_blocks,
                    block_pool.num_blocks,
                )
                self._finish(running, "cancelled")
                self._running.append(running)
                continue

            available_blocks = block_pool.num_free_blocks
            if prefix_cache is not None:
                # Evictable cached blocks are reclaimable by the pool on
                # demand; they count toward what we can give this request.
                available_blocks += prefix_cache.num_evictable
            if available_blocks < required_blocks:
                # Pool is full RIGHT NOW but the request fits in principle.
                # Re-enqueue and try next step once running requests free
                # blocks. Note: the re-enqueue breaks strict FIFO if the
                # queue contains smaller requests behind this one; acceptable
                # trade for now, can be revisited if it matters.
                self._waiting.put(running)
                return

            if self._batched_cache is None:
                self._batched_cache = PagedKVCache(block_pool)
            running.batch_idx = self._batched_cache.add_request_slot(
                prompt_token_ids=running.prompt_token_ids
            )
            # If the prefix cache pre-populated this slot, tokens_prefilled
            # starts non-zero. The PREFILLING -> CHUNKED_PREFILLING transition
            # in `_packed_forward` picks up from there.
            running.tokens_prefilled = self._batched_cache.seq_lens_list()[running.batch_idx]
            running.state = RequestState.PREFILLING
            self._running.append(running)
            seated += 1

    def _spec_state_for(self, running: RunningRequest) -> DraftState | None:
        """Decide at admission whether this request speculates. None means plain."""
        if self._proposer is None:
            return None
        return self._proposer.init_state(running.prompt_token_ids, running.request.sampling_params)

    def _sample_decoders(self) -> dict[int, list[int]]:
        """Sample the next token for each DECODING request and emit it.

        Requests that hit EOS or max_tokens transition to DONE; the rest stay
        DECODING and their next tokens are returned in the result dict (keyed
        by `id(req)` so the caller can look them up after `_reap_done` shifts
        `batch_idx`).

        Each value is a one-token list, the type that speculators also use.
        After a recoverable OOM, a request resends `pending_decode_tokens` and
        does NOT sample again: it already emitted them, and the stream cannot
        take a token back.

        A request whose next token the last forward sampled on the device
        (`_deferred`) takes it from there. That read waits for the forward.
        """
        sampled: dict[int, list[int]] = {}
        deferred = self._deferred
        self._deferred = None
        decoders = [r for r in self._running if r.state == RequestState.DECODING and r.spec is None]
        fresh = [r for r in decoders if r.pending_decode_tokens is None]
        next_tokens: dict[int, int] = {}
        if deferred is not None:
            ids = deferred.read()
            for req in fresh:
                row = deferred.row_of(req)
                if row is not None:
                    next_tokens[id(req)] = ids[row]
        # One batched sample for every other decoder with fresh logits: the ids
        # reach the host in one copy, instead of one wait on the GPU per request.
        to_sample = [r for r in fresh if id(r) not in next_tokens]
        if to_sample:
            logits = torch.stack([self._fresh_logits(r) for r in to_sample])
            params = [r.request.sampling_params for r in to_sample]
            if any(p.logits_processors for p in params):
                tokens = sample_batch(
                    logits,
                    params,
                    generated_ids=[r.tokens_generated for r in to_sample],
                )
            else:
                tokens = sample_batch(logits, params)
            next_tokens.update({id(r): token for r, token in zip(to_sample, tokens, strict=True)})
        for req in decoders:
            if req.pending_decode_tokens is not None:
                sampled[id(req)] = req.pending_decode_tokens
                continue
            next_token = next_tokens[id(req)]
            if self._consume_token(req, next_token):
                req.pending_decode_tokens = [next_token]
                sampled[id(req)] = req.pending_decode_tokens
        return sampled

    def _consume_token(self, req: RunningRequest, next_token: int) -> bool:
        """Emit a sampled token, or finish the request on EOS, stop string, or `max_tokens`.

        Returns True when the request keeps decoding.
        """
        if next_token == self._runner.tokenizer.eos_token_id:
            self._finish(req, "stop")
            return False
        req.tokens_generated.append(next_token)
        if self._emit_new_text(req, 1):
            self._finish(req, "stop")
            return False
        if len(req.tokens_generated) >= req.request.max_tokens:
            self._finish(req, "length")
            return False
        return True

    @staticmethod
    def _fresh_logits(req: RunningRequest) -> torch.Tensor:
        assert req.last_logits is not None, "a decoder without pending tokens has logits"
        return req.last_logits

    def _emit_new_text(self, req: RunningRequest, num_tokens: int) -> bool:
        """Emit the text of the last `num_tokens` ids of `req` as ONE step.

        Returns True when a configured stop sequence matches the output.
        """
        stream = req.text_stream
        if stream is None:
            stream = req.text_stream = self._text_stream()
        delta = stream.push(req.tokens_generated[-num_tokens:])
        req.last_text = stream.text
        if req.stop_matcher is not None:
            safe_delta, stopped = req.stop_matcher.push(delta)
            self._emit(req, GenerationStep(text=safe_delta, num_tokens=num_tokens))
            return stopped
        self._emit(req, GenerationStep(text=delta, num_tokens=num_tokens))
        return False

    def _text_stream(self) -> TextStream:
        """A fresh `TextStream` of the runner's tokenizer, or of its plain `decode`."""
        tokenizer = self._runner.tokenizer
        make = getattr(tokenizer, "text_stream", None)
        if make is not None:
            stream: TextStream = make()
            return stream
        return TextStream(tokenizer.decode)

    def _draft_speculators(self) -> dict[int, list[int]]:
        """Draft one block per speculating DECODING request. Return verify inputs.

        Each entry is `[anchor, *offered]`: the last committed token, then the
        clamped drafted block. A request with no anchor yet (prefill ended last
        step) samples and emits its anchor like a plain decoder, then drafts in
        the same step. A retry after a recoverable OOM reuses its proposal,
        because a second draft breaks stateful proposers such as DSpark.
        """
        if self._proposer is None:
            return {}
        out: dict[int, list[int]] = {}
        tokenizer = self._runner.tokenizer
        for req in [
            r for r in self._running if r.state == RequestState.DECODING and r.spec is not None
        ]:
            spec = req.spec
            assert spec is not None and self._batched_cache is not None
            assert req.batch_idx is not None

            if spec.anchor is None:
                self._proposer.on_prefill_done(spec)

                assert req.last_logits is not None
                anchor = sample(
                    req.last_logits,
                    req.request.sampling_params,
                    generated_ids=req.tokens_generated,
                )
                if anchor == tokenizer.eos_token_id:
                    self._finish(req, "stop")
                    continue
                req.tokens_generated.append(anchor)
                if self._emit_new_text(req, 1):
                    self._finish(req, "stop")
                    continue
                if len(req.tokens_generated) >= req.request.max_tokens:
                    self._finish(req, "length")
                    continue
                spec.anchor = anchor
                spec.start = self._batched_cache.seq_lens_list()[req.batch_idx]

            assert spec.start is not None and spec.anchor is not None
            target_len = self._batched_cache.seq_lens_list()[req.batch_idx]
            assert spec.start == target_len, (
                f"spec.start={spec.start} disagrees with target slot length {target_len}"
            )

            if not (spec.drafted_for_start == spec.start and spec.offered is not None):
                room = req.request.max_tokens - len(req.tokens_generated)
                max_draft = max(0, room - 1)
                proposal = self._proposer.draft(
                    spec,
                    prompt_token_ids=req.prompt_token_ids,
                    generated_ids=req.tokens_generated,
                    anchor=spec.anchor,
                    start=spec.start,
                    max_draft=max_draft,
                    temperature=req.request.sampling_params.temperature,
                )
                # Clamp so the verify forward appends no K/V that cannot commit.
                # The bonus token takes one place of `room`.
                spec.offered = proposal.tokens[:max_draft]
                spec.room_clamped = len(spec.offered) < len(proposal.tokens)
                spec.confidence = proposal.confidence
                spec.draft_probs = proposal.draft_probs
                spec.drafted_for_start = spec.start
                if proposal.ran_drafter_forward:
                    spec.stats.n_drafter_forwards += 1

            assert spec.offered is not None
            out[id(req)] = [spec.anchor, *spec.offered]
        return out

    def _chunk_end(self, req: RunningRequest) -> int:
        """The end of the prompt chunk that a prefilling request feeds to the next forward."""
        active_prefill_ids = (
            req.recompute_prefill_ids
            if req.recompute_prefill_ids is not None
            else req.prompt_token_ids
        )
        return min(req.tokens_prefilled + self._chunk_size, len(active_prefill_ids))

    def _schedule_verify_lengths(
        self,
        alive: list[RunningRequest],
        sampled_decode_tokens: dict[int, list[int]],
        fixed_seconds: float,
    ) -> None:
        """Cut each proposal to the verify length of the batch-global scheduler (ADR-061).

        The forward width `B` counts every query token of the coming forward:
        the prefill chunks, the token of each plain decoder, and the anchor plus
        the kept drafts of each speculator. Each decoding request commits at
        least one token, so `base_tau` counts them. A finishing prefill commits
        no token in this step. `fixed_seconds` is the drafter time of this step,
        which does not change with `B`.

        A cut keeps a prefix, so the draft probs and the confidence still line
        up with `offered`. A retry after a recoverable OOM schedules the kept
        prefix again, and a second cut can only shorten it.
        """
        if not isinstance(self._proposer, DSparkSpec) or self._proposer.capacity is None:
            return
        speculators = [r for r in alive if r.spec is not None and r.spec.offered is not None]
        if not speculators:
            return
        base_tokens = 0
        base_tau = 0
        for req in alive:
            if req.state in (RequestState.PREFILLING, RequestState.CHUNKED_PREFILLING):
                base_tokens += self._chunk_end(req) - req.tokens_prefilled
            elif req.spec is not None:
                base_tokens += 1
                base_tau += 1
            else:
                base_tokens += len(sampled_decode_tokens[id(req)])
                base_tau += 1

        survival: list[list[float]] = []
        for req in speculators:
            spec = req.spec
            assert spec is not None and spec.offered is not None
            # `DSparkSpec` refuses a capacity curve for a drafter with no confidence head.
            assert spec.confidence is not None, "the verify-length scheduler needs confidences"
            survival.append(survival_probabilities(spec.confidence, len(spec.offered)))
        lengths = schedule_verify_lengths(
            survival,
            base_tokens=base_tokens,
            base_tau=base_tau,
            curve=self._proposer.capacity,
            fixed_seconds=fixed_seconds,
        )
        for req, length in zip(speculators, lengths, strict=True):
            spec = req.spec
            assert spec is not None and spec.offered is not None and spec.anchor is not None
            cut = len(spec.offered) - length
            if cut == 0:
                continue
            spec.offered = spec.offered[:length]
            spec.stats.scheduler_cut_tokens += cut
            sampled_decode_tokens[id(req)] = [spec.anchor, *spec.offered]

    def _packed_forward(
        self, alive: list[RunningRequest], sampled_decode_tokens: dict[int, list[int]]
    ) -> tuple[torch.Tensor, list[int], dict[int, torch.Tensor] | None]:
        """Build packed inputs over the alive in-flight set and run ONE forward.

        Order in `alive` matches the cache's slot order (both are derived from
        `self._running` after the reap). `position_offsets` therefore line up
        with `cache.seq_lens_list()`.

        A decoder's q-length is `len(tokens)`. When a request speculates, the
        forward returns every row and request `index` has its last-position
        logits at row `cu_seqlens_q[index + 1] - 1`. Otherwise a runner with
        `supports_last_rows` returns the last rows only, one per request.
        Returns `(packed_logits, cu_seqlens_q, sink)` for `_verify_speculators`.
        `sink` is None when no request speculates. If the forward raises,
        `pending_decode_tokens` stays set, so the retry feeds the same tokens.
        """
        assert self._batched_cache is not None

        packed_input_ids: list[int] = []
        cu_seqlens_q: list[int] = [0]
        position_offsets: list[int] = []
        cache_seq_lens = self._batched_cache.seq_lens_list()

        for index, req in enumerate(alive):
            # `index` is both the packed position and the slot, because a reap keeps
            # `_running` in slot order. A mismatch writes K/V at another request's positions.
            assert req.batch_idx is not None and req.batch_idx == index
            if req.state in (RequestState.PREFILLING, RequestState.CHUNKED_PREFILLING):
                active_prefill_ids = (
                    req.recompute_prefill_ids
                    if req.recompute_prefill_ids is not None
                    else req.prompt_token_ids
                )
                chunk_start = req.tokens_prefilled
                # The slot length and the prefill counter advance together. A slot
                # ahead of its counter holds positions that an append claimed and
                # did not write. This chunk then stores its K/V after a gap, silently.
                assert chunk_start == cache_seq_lens[req.batch_idx], (
                    f"prefill at {chunk_start} disagrees with slot length "
                    f"{cache_seq_lens[req.batch_idx]}"
                )
                chunk_tokens = active_prefill_ids[chunk_start : self._chunk_end(req)]
                # With no rows, the last-position slice reads a neighbor's logits.
                # Admission and the prefix cache keep at least one token here.
                assert chunk_tokens, "prefilling request contributed no tokens"
                packed_input_ids.extend(chunk_tokens)
                cu_seqlens_q.append(cu_seqlens_q[-1] + len(chunk_tokens))
                position_offsets.append(chunk_start)
            else:
                next_tokens = sampled_decode_tokens[id(req)]
                # With no rows, the last-position slice reads a neighbor's logits.
                assert next_tokens, "decoding request contributed no tokens"
                packed_input_ids.extend(next_tokens)
                cu_seqlens_q.append(cu_seqlens_q[-1] + len(next_tokens))
                position_offsets.append(cache_seq_lens[req.batch_idx])

        # Tap hidden states only when a speculating request needs them. Verify
        # steps also need all rows of `packed_logits`, not just the last rows.
        sink: dict[int, torch.Tensor] | None = None
        self._pre_forward_seq_lens = cache_seq_lens
        needs_taps = (
            self._proposer is not None
            and self._proposer.requires_hidden_state_taps
            and any(r.spec is not None for r in alive)
        )
        needs_all_rows = any(r.spec is not None and r.spec.offered is not None for r in alive)
        if needs_taps:
            sink = {}
            assert self._proposer is not None
            packed_logits = self._runner.forward_step_packed(
                self._batched_cache,
                packed_input_ids,
                cu_seqlens_q,
                position_offsets,
                tap_layers=self._proposer.tap_layers,
                hidden_state_sink=sink,
            )
        elif self._last_rows_only and not needs_all_rows:
            packed_logits = self._runner.forward_step_packed(
                self._batched_cache,
                packed_input_ids,
                cu_seqlens_q,
                position_offsets,
                last_rows_only=True,
            )
        else:
            packed_logits = self._runner.forward_step_packed(
                self._batched_cache, packed_input_ids, cu_seqlens_q, position_offsets
            )
        # Every slot now holds its K/V. Clear the snapshot BEFORE anything else
        # can fail, or a later rollback undoes real writes.
        self._pre_forward_seq_lens = None
        # The row boundaries of `packed_logits`: one row per request when the
        # runner returned the last rows only, else the query boundaries.
        if not needs_taps and not needs_all_rows and self._last_rows_only:
            logit_rows = list(range(len(alive) + 1))
        else:
            logit_rows = cu_seqlens_q

        # Distribute logits and advance prefill state.
        for index, req in enumerate(alive):
            last_pos = logit_rows[index + 1] - 1
            if req.state in (RequestState.PREFILLING, RequestState.CHUNKED_PREFILLING):
                tokens_added = cu_seqlens_q[index + 1] - cu_seqlens_q[index]
                req.tokens_prefilled += tokens_added
                if req.spec is not None:
                    assert self._proposer is not None
                    self._proposer.on_prefill_chunk(
                        req.spec,
                        sink,
                        cu_seqlens_q[index],
                        cu_seqlens_q[index + 1],
                    )
                active_prefill_len = (
                    len(req.recompute_prefill_ids)
                    if req.recompute_prefill_ids is not None
                    else len(req.prompt_token_ids)
                )
                if req.tokens_prefilled == active_prefill_len:
                    req.state = RequestState.DECODING
                    req.recompute_prefill_ids = None
                    req.last_logits = packed_logits[0, last_pos, :]
                else:
                    req.state = RequestState.CHUNKED_PREFILLING
            elif req.spec is not None:
                # The last row follows an OFFERED token that verify can reject.
                req.last_logits = None
            else:
                req.last_logits = packed_logits[0, last_pos, :]
                req.pending_decode_tokens = None
        if self._async_sampling:
            self._deferred = self._defer_after_forward(alive, packed_logits, logit_rows)
        return packed_logits, cu_seqlens_q, sink

    def _verify_speculators(
        self,
        alive: list[RunningRequest],
        packed_logits: torch.Tensor,
        cu_seqlens_q: list[int],
        sink: dict[int, torch.Tensor] | None,
    ) -> None:
        """Judge each proposal in flight against the forward that just ran.

        Select by `spec.offered is not None`, never by state: a request that just
        finished prefill is DECODING with no proposal, and verifying it emits
        garbage. Unlike `run_greedy`, the scheduler does not emit EOS. Like it,
        the scheduler clamps the commit to `max_tokens`.
        """
        if self._proposer is None:
            return
        tokenizer = self._runner.tokenizer
        for index, req in enumerate(alive):
            spec = req.spec
            if spec is None or spec.offered is None:
                continue
            assert spec.start is not None
            assert req.batch_idx is not None and self._batched_cache is not None

            lo = cu_seqlens_q[index]
            width = 1 + len(spec.offered)
            # A wrong offset reads ANOTHER request's logits and emits wrong tokens silently.
            assert cu_seqlens_q[index + 1] - lo == width, (
                f"verify window mismatch: cu_seqlens_q spans "
                f"{cu_seqlens_q[index + 1] - lo} rows, expected {width}"
            )
            window = packed_logits[:, lo : lo + width, :]

            accepted, bonus = verify_proposal(
                window,
                offered=spec.offered,
                draft_probs=spec.draft_probs,
                temperature=req.request.sampling_params.temperature,
            )

            if spec.confidence is not None:
                conf_probs = spec.confidence[0].sigmoid().tolist()
                for i in range(len(spec.offered)):
                    spec.stats.confidence_observations.append((float(conf_probs[i]), i < accepted))
            spec.stats.proposal_lengths.append(len(spec.offered))
            spec.stats.accepted_draft_lengths.append(accepted)
            spec.stats.acceptance_lengths.append(accepted + 1)
            if spec.room_clamped:
                spec.stats.room_clamped_rounds += 1
                spec.stats.room_clamped_committed += accepted + 1

            committed = [*spec.offered[:accepted], bonus]
            room = req.request.max_tokens - len(req.tokens_generated)
            emitted: list[int] = []
            hit_eos = False
            for tok in committed[:room]:
                if tok == tokenizer.eos_token_id:
                    hit_eos = True
                    break
                emitted.append(tok)
            hit_stop = False
            if emitted:
                req.tokens_generated.extend(emitted)
                hit_stop = self._emit_new_text(req, len(emitted))

            if hit_stop or hit_eos:
                self._finish(req, "stop")
                continue
            if len(req.tokens_generated) >= req.request.max_tokens:
                self._finish(req, "length")
                continue
            # Roll the slot back to the committed prefix. The next round rewrites
            # the rejected tail. A finished request skips this, because the reap
            # frees its blocks.
            new_start = spec.start + len(emitted)
            self._batched_cache.truncate_to(req.batch_idx, new_start)

            self._proposer.on_verify(
                spec,
                accepted=accepted,
                bonus=bonus,
                new_start=new_start,
                sink=sink,
                lo=lo,
            )
            spec.anchor = bonus
            spec.start = new_start
            spec.offered = None
            spec.draft_probs = None
            spec.confidence = None
            spec.drafted_for_start = None
            spec.room_clamped = False

    def _reap_done(self) -> None:
        """Free blocks for finished requests; shift batch_idx for survivors."""
        # Process highest batch_idx first so each removal shifts only indices we
        # haven't yet processed; the survivor decrement keeps tracking variables
        # in sync.
        done = sorted(
            [r for r in self._running if r.state == RequestState.DONE],
            key=lambda r: r.batch_idx if r.batch_idx is not None else -1,
            reverse=True,
        )
        for finished in done:
            if finished.batch_idx is not None and self._batched_cache is not None:
                self._batched_cache.remove_request(finished.batch_idx)
                for surviving in self._running:
                    if (
                        surviving is not finished
                        and surviving.batch_idx is not None
                        and surviving.batch_idx > finished.batch_idx
                    ):
                        surviving.batch_idx -= 1
            # The API handle keeps the RunningRequest alive after completion,
            # and the draft cache and context must not live that long.
            finished.spec = None
            self._running.remove(finished)

        if not self._running and self._batched_cache is not None:
            # Nothing in flight: drop the empty cache so the next admit starts clean.
            self._batched_cache = None
            self._deferred = None

    def _finish(self, req: RunningRequest, reason: FinishReason) -> None:
        """Mark a request DONE and emit the terminal step with its finish_reason.

        The terminal step is the consumer's signal that the stream is over,
        so this MUST go through; if the queue is full we drop the most
        recent intermediate step to make room rather than block the engine
        thread.

        Summarize speculator stats before the reap drops `spec` and before the
        terminal-step put, which publishes the summary to the API thread.
        """
        if req.stop_matcher is not None:
            remainder = req.stop_matcher.flush()
            if remainder:
                self._emit(req, GenerationStep(text=remainder, num_tokens=0))
        if req.spec is not None:
            assert self._proposer is not None
            req.spec_summary = req.spec.stats.summary(self._proposer.max_draft_tokens)
        req.finish_reason = reason
        req.state = RequestState.DONE
        terminal = GenerationStep(text="", finish_reason=reason)
        try:
            req.output_queue.put_nowait(terminal)
        except queue.Full:
            # Make room by dropping one buffered intermediate step. The
            # consumer sees at most a one-step gap; the terminal step still
            # arrives so the stream terminates.
            with contextlib.suppress(queue.Empty):
                req.output_queue.get_nowait()
            try:
                req.output_queue.put_nowait(terminal)
            except queue.Full:
                logger.error(
                    "output_queue stuck full even after drop; consumer is gone, "
                    "terminal step will be missed (request leaked)"
                )

    def _emit(self, req: RunningRequest, step: GenerationStep) -> None:
        """Non-blocking emit of an intermediate step.

        Engine-thread safety: we never block on `output_queue.put`. A stuck
        consumer (e.g. a streaming HTTP client that disconnected without
        the engine noticing yet) must not be able to wedge the engine. If
        the queue is full we drop the oldest buffered step and put the new
        one; the consumer will see a small gap, which is strictly better
        than a hung engine.
        """
        try:
            req.output_queue.put_nowait(step)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                req.output_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                req.output_queue.put_nowait(step)
