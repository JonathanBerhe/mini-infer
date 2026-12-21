"""Single-request greedy generation for StateCache-based models (DeepSeek-V4).

V4 does not use `PagedKVCache`. It keeps per-request attention state in a
`StateCache` and exposes two cache-aware entry points on the model:

  - `forward_prefill_with_cache(input_ids, state_cache=...)`: process the
    whole prompt and populate the cache (SWA window + compressed history +
    in-flight compressor state per layer).
  - `forward_decode_with_cache(input_id, start_pos=..., state_cache=...)`:
    one decode step that reads and extends that cache.

This generator wires those into a `generate(prompt) -> text` loop: tokenize,
prefill, greedy-decode, detokenize. It is deliberately separate from
`ModelRunner`, which is built around `PagedKVCache` and packed-varlen
forwards; V4's cache and forward signatures don't fit that contract, so a
dedicated driver reads more cleanly than a second branch through every
`ModelRunner` method.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

from mini_infer.cache.state_prefix_cache import StatePrefixCache
from mini_infer.engine.sampler import SamplingParams, sample
from mini_infer.engine.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


@runtime_checkable
class StateCacheModelLike(Protocol):
    """What the state-cache serving stack needs from a model.

    Satisfied by `DeepseekV4ForCausalLM` (StateCache) and
    `KimiLinearForCausalLM` (KimiStateCache): cache-aware forwards plus a
    factory for the model's OWN cache class, so the generator and scheduler
    never construct or introspect a concrete cache type themselves.
    """

    def build_state_cache(
        self,
        *,
        max_seq_len: int,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Any: ...

    def forward_prefill_with_cache(
        self, input_ids: torch.Tensor, *, state_cache: Any
    ) -> torch.Tensor: ...

    def forward_decode_with_cache(
        self, input_id: torch.Tensor, *, start_pos: int, state_cache: Any
    ) -> torch.Tensor: ...

    def forward_decode_with_cache_ragged(
        self, input_id: torch.Tensor, *, positions: torch.Tensor, state_cache: Any
    ) -> torch.Tensor: ...

    def parameters(self) -> Iterator[nn.Parameter]: ...


def _prefill_last_token_logits(
    model: StateCacheModelLike,
    input_ids: torch.Tensor,
    *,
    state_cache: Any,
) -> torch.Tensor:
    """Run `forward_prefill_with_cache`, requesting `last_token_only=True` when supported."""
    prefill_fn: Any = model.forward_prefill_with_cache
    if "last_token_only" in inspect.signature(prefill_fn).parameters:
        out: torch.Tensor = prefill_fn(input_ids, state_cache=state_cache, last_token_only=True)
        return out
    return model.forward_prefill_with_cache(input_ids, state_cache=state_cache)


def prefill_with_prefix_cache(
    model: StateCacheModelLike,
    prompt_ids: list[int],
    *,
    state_cache: Any,
    prefix_cache: StatePrefixCache,
    device: str,
) -> torch.Tensor:
    """Populate a fresh B=1 `state_cache` to the post-prompt state, reusing a
    cached prefix when one exists, and return the logits that predict the first
    token after the prompt.

    When `prefix_cache.checkpoint_interval` is set, intermediate prefix
    boundaries at every multiple of `checkpoint_interval` are also snapshotted
    so prompts sharing an arbitrary prefix reuse the cached recurrent and KV
    state even when that prefix was never sent alone.
    """
    prompt_len = len(prompt_ids)
    interval = prefix_cache.checkpoint_interval
    matched_len, snapshot = prefix_cache.match(prompt_ids)
    if snapshot is not None and matched_len == prompt_len:
        StatePrefixCache.restore_into(snapshot, state_cache)
        return snapshot.next_logits

    if snapshot is not None and matched_len > 0:
        StatePrefixCache.restore_into(snapshot, state_cache)
        start = matched_len
        step_logits: torch.Tensor | None = None
        with torch.inference_mode():
            for position in range(start, prompt_len):
                step_logits = model.forward_decode_with_cache(
                    torch.tensor([[prompt_ids[position]]], device=device, dtype=torch.long),
                    start_pos=state_cache.start_pos,
                    state_cache=state_cache,
                )
                state_cache.advance_start_pos(1)
                done = position + 1
                if interval is not None and done < prompt_len and done % interval == 0:
                    prefix_cache.insert(
                        prompt_ids[:done],
                        StatePrefixCache.snapshot_from_cache(state_cache, step_logits[0, -1, :]),
                    )
        assert step_logits is not None
        next_logits = step_logits[0, -1, :]
    elif interval is not None and prompt_len > interval:
        # Prefill the first block in one call, checkpoint it, then advance
        # through the tail and checkpoint each subsequent multiple of `interval`.
        with torch.inference_mode():
            first_logits = model.forward_prefill_with_cache(
                torch.tensor([prompt_ids[:interval]], device=device, dtype=torch.long),
                state_cache=state_cache,
            )
            state_cache.advance_start_pos(interval)
            prefix_cache.insert(
                prompt_ids[:interval],
                StatePrefixCache.snapshot_from_cache(state_cache, first_logits[0, -1, :]),
            )
            step_logits = None
            for position in range(interval, prompt_len):
                step_logits = model.forward_decode_with_cache(
                    torch.tensor([[prompt_ids[position]]], device=device, dtype=torch.long),
                    start_pos=state_cache.start_pos,
                    state_cache=state_cache,
                )
                state_cache.advance_start_pos(1)
                done = position + 1
                if done < prompt_len and done % interval == 0:
                    prefix_cache.insert(
                        prompt_ids[:done],
                        StatePrefixCache.snapshot_from_cache(state_cache, step_logits[0, -1, :]),
                    )
        assert step_logits is not None
        next_logits = step_logits[0, -1, :]
    else:
        with torch.inference_mode():
            prefill_logits = _prefill_last_token_logits(
                model,
                torch.tensor([prompt_ids], device=device, dtype=torch.long),
                state_cache=state_cache,
            )
        state_cache.advance_start_pos(prompt_len)
        next_logits = prefill_logits[0, -1, :]

    prefix_cache.insert(prompt_ids, StatePrefixCache.snapshot_from_cache(state_cache, next_logits))
    return next_logits


class StateCacheGenerator:
    """Single-request generation over a per-request `StateCache`.

    Construct with an already-loaded model (and optionally a tokenizer). Use
    `generate_ids` for one-shot token-level generation (no tokenizer needed; the
    path CPU tests exercise on synthetic configs, and the per-request scalar
    oracle the batched schedulers validate against), `iter_generate_ids` to
    stream tokens one at a time (emit and react to cancellation between tokens),
    and `generate` for the string-in / string-out convenience wrapper. Batched
    decode for serving lives in the schedulers (`StateCacheContinuousScheduler`),
    which drive the model's ragged forward directly.
    """

    def __init__(
        self,
        model: StateCacheModelLike,
        tokenizer: Tokenizer | None = None,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        # Default device/dtype to the model's own so the StateCache and input
        # tensors land where the weights are. A cpu/float32 default would give
        # a device mismatch (or a silent upcast) against a GPU-resident or
        # bf16 model; an explicit argument still overrides.
        reference_param = next(model.parameters())
        self.device = device if device is not None else str(reference_param.device)
        self.dtype = dtype if dtype is not None else reference_param.dtype

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        *,
        device: str = "auto",
        dtype: torch.dtype | None = None,
    ) -> StateCacheGenerator:
        """Load a StateCache-model checkpoint onto one device and wrap it.

        Dispatches on the checkpoint's registered architecture: classes with
        their own `from_checkpoint` (DeepSeek-V4's meta-device streaming
        constructor, the shard-by-shard ones of the Qwen hybrid, Nemotron-H
        and Kimi Linear) use it; the rest load through the generic
        `load_model` path. This is the
        single-device entry (local CPU/MPS, or one GPU). For multi-GPU tensor
        parallelism, initialise the process group per rank, build the per-rank
        model directly, and construct `StateCacheGenerator(model, tokenizer)`
        around it.
        """
        from mini_infer.engine.model_runner import _dtype_for, _resolve_device
        from mini_infer.models import REGISTRY, checkpoint_architecture, load_model

        resolved_device = _resolve_device(device)
        resolved_dtype = dtype if dtype is not None else _dtype_for(resolved_device)
        arch = checkpoint_architecture(name_or_path)
        if arch is None:
            raise ValueError(f"checkpoint {name_or_path!r} declares no `architectures`")
        model_cls = REGISTRY.lookup(arch)
        # The tokenizer loads first: it takes seconds, and its failure then
        # stops the call before minutes of weight loading.
        tokenizer = Tokenizer.from_pretrained(name_or_path)
        model: StateCacheModelLike
        if hasattr(model_cls, "from_checkpoint"):
            model = model_cls.from_checkpoint(
                name_or_path, device=resolved_device, dtype=resolved_dtype
            )
        else:
            model = load_model(name_or_path, dtype=resolved_dtype, device=resolved_device)  # type: ignore[assignment]
        return cls(model, tokenizer, device=resolved_device, dtype=resolved_dtype)

    @property
    def model(self) -> StateCacheModelLike:
        """The wrapped model (for schedulers that drive prefill / decode directly)."""
        return self._model

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            raise ValueError(
                "StateCacheGenerator has no tokenizer; use generate_ids for "
                "token-level generation, or construct with a Tokenizer"
            )
        return self._tokenizer

    def iter_generate_ids(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        sampling_params: SamplingParams | None = None,
    ) -> Iterator[int]:
        """Yield generated token ids one at a time (the prompt is not echoed).

        Builds the StateCache, prefills, then yields each decoded token. Stops
        before yielding `eos_token_id` (if given), or after `max_new_tokens`.
        `sampling_params` defaults to greedy (temperature 0). Yielding per token
        lets a scheduler stream output and react to cancellation between tokens.

        Each forward + its sample run inside `torch.inference_mode()` that exits
        before the `yield`, so inference mode never spans a suspension point
        (which would leak it into the consumer between tokens).
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

        params = sampling_params if sampling_params is not None else SamplingParams(temperature=0.0)
        # Size each layer's per-token state for the full prompt + output, so
        # high-ratio layers don't inherit the densest layer's slot count.
        state_cache = self._model.build_state_cache(
            max_seq_len=len(prompt_ids) + max_new_tokens,
            batch_size=1,
            device=self.device,
            dtype=self.dtype,
        )
        input_ids = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)

        with torch.inference_mode():
            prefill_logits = _prefill_last_token_logits(
                self._model, input_ids, state_cache=state_cache
            )
            next_token = sample(prefill_logits[0, -1, :], params)
        state_cache.advance_start_pos(len(prompt_ids))

        emitted = 0
        while emitted < max_new_tokens:
            if eos_token_id is not None and next_token == eos_token_id:
                return
            yield next_token
            emitted += 1
            if emitted == max_new_tokens:
                return
            token_tensor = torch.tensor([[next_token]], device=self.device, dtype=torch.long)
            with torch.inference_mode():
                step_logits = self._model.forward_decode_with_cache(
                    token_tensor, start_pos=state_cache.start_pos, state_cache=state_cache
                )
                next_token = sample(step_logits[0, -1, :], params)
            state_cache.advance_start_pos(1)

    def generate_ids(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Greedy-decode up to `max_new_tokens` tokens after `prompt_ids`.

        Returns the generated token ids only (the prompt is not echoed). Stops
        early on `eos_token_id` (the EOS token itself is not included). Thin
        greedy wrapper over `iter_generate_ids`.
        """
        return list(
            self.iter_generate_ids(
                prompt_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id
            )
        )

    def generate_ids_prefix_cached(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        prefix_cache: StatePrefixCache,
    ) -> list[int]:
        """Greedy-decode, reusing a cached prompt prefix when one exists.

        If a prompt stored in `prefix_cache` is a prefix of `prompt_ids` (length
        K), restore that snapshot and replay only the suffix `prompt_ids[K:]` one
        token at a time, instead of re-prefilling the shared prefix; on an
        exact-length hit the stored logits give the first token directly. On a
        miss, a normal full prefill. Either way the full prompt's end state is
        cached for future reuse.

        Output is token-for-token identical to `generate_ids`: prefix sharing
        changes only the work done (skip the shared prefill), not the math. This
        is the readable reference for cross-request prefix sharing; the scheduler
        wires it into serving.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

        params = SamplingParams(temperature=0.0)
        state_cache = self._model.build_state_cache(
            max_seq_len=len(prompt_ids) + max_new_tokens,
            batch_size=1,
            device=self.device,
            dtype=self.dtype,
        )
        next_logits = prefill_with_prefix_cache(
            self._model,
            prompt_ids,
            state_cache=state_cache,
            prefix_cache=prefix_cache,
            device=self.device,
        )

        out: list[int] = []
        next_token = sample(next_logits, params)
        while len(out) < max_new_tokens:
            if eos_token_id is not None and next_token == eos_token_id:
                break
            out.append(next_token)
            if len(out) == max_new_tokens:
                break
            with torch.inference_mode():
                step_logits = self._model.forward_decode_with_cache(
                    torch.tensor([[next_token]], device=self.device, dtype=torch.long),
                    start_pos=state_cache.start_pos,
                    state_cache=state_cache,
                )
                next_token = sample(step_logits[0, -1, :], params)
            state_cache.advance_start_pos(1)
        return out

    def generate(self, prompt: str, *, max_new_tokens: int) -> str:
        """Tokenize `prompt`, greedy-generate `max_new_tokens`, return the text."""
        prompt_ids = self.tokenizer.encode(prompt)
        out_ids = self.generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(out_ids)
