"""Static-shape `torch.compile(backend="tpu")` decode runner for `StateCache` models.

Hybrid recurrent/attention models (`Qwen35ForConditionalGeneration`,
`NemotronHForCausalLM`, `DeepseekV4ForCausalLM`, `KimiLinearForCausalLM`, and
`MistralLarge5ForCausalLM`)
use a per-request fixed-shape `StateCache` instead of `PagedKVCache`. They
already expose `decode_step_static(input_id, positions, state_cache)` with no
host syncs, no data-dependent shapes, and only in-place cache updates.

`TpuCompiledStateDecode` mirrors `DecodeCudaGraph` for TorchTPU:
1. Packs plain `MixtralExpert` MoE modules eagerly before `torch.compile`
   traces the step.
2. Reuses fixed-shape static device buffers (`_input_ids`, `_positions`) backed
   by a 4-slot host staging ring for `non_blocking=True` TPU copies, plus
   zero-copy `DeviceTokens` support when sampled ids stay on the TPU.
3. Passes all mutable cache tensors as explicit compiled-function arguments so
   TorchTPU donates and updates them in place, and applies
   `@torch.tpu.distributed.spmd_safe` under multi-chip tensor parallelism when
   the model has no rank-0-only row-parallel biases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, is_dataclass
from typing import Any

import torch
from torch.profiler import record_function

from mini_infer.device import is_tpu_device
from mini_infer.distributed.group import get_world_size
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.tpu_compiled_decode import _model_is_spmd_safe
from mini_infer.models.blocks.moe.mixtral_moe import prepare_tpu_moe_packs

_HOST_STAGING_SLOTS = 4


def supports_tpu_compiled_state_decode(model: Any, device: torch.device | str) -> bool:
    """Whether `model` can decode through `TpuCompiledStateDecode` on `device`."""
    if not is_tpu_device(device):
        return False
    if not callable(getattr(model, "decode_step_static", None)):
        return False
    can_capture = getattr(model, "can_capture_decode", None)
    return can_capture is None or bool(can_capture(device))


def _collect_state_tensors(obj: Any, seen: set[int], out: list[torch.Tensor]) -> None:
    """Recursively collect every mutable tensor held by a state-cache object."""
    if obj is None:
        return
    if isinstance(obj, torch.Tensor):
        obj_id = id(obj)
        if obj_id not in seen:
            seen.add(obj_id)
            out.append(obj)
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            _collect_state_tensors(getattr(obj, field.name), seen, out)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_state_tensors(item, seen, out)
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_state_tensors(val, seen, out)


def _extract_cache_tensors(state_cache: Any) -> tuple[torch.Tensor, ...]:
    """Return every tensor inside `state_cache` in deterministic layer order."""
    seen: set[int] = set()
    tensors: list[torch.Tensor] = []
    num_layers = getattr(state_cache, "num_layers", None)
    layer_fn = getattr(state_cache, "layer", None)
    if isinstance(num_layers, int) and callable(layer_fn):
        for layer_idx in range(num_layers):
            _collect_state_tensors(layer_fn(layer_idx), seen, tensors)
    else:
        _collect_state_tensors(getattr(state_cache, "_layers", None), seen, tensors)
    return tuple(tensors)


class TpuCompiledStateDecode:
    """Compiled `decode_step_static` runner over a fixed batch and `StateCache`."""

    def __init__(
        self,
        model: Any,
        state_cache: Any,
        *,
        batch_size: int,
        device: torch.device | str,
        compile_backend: str | None = "tpu",
        fullgraph: bool = False,
        validate_device: bool = True,
    ) -> None:
        if validate_device and not supports_tpu_compiled_state_decode(model, device):
            raise ValueError(
                f"{type(model).__name__} on {device} cannot decode through TpuCompiledStateDecode"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self._model = model
        self._state_cache = state_cache
        self._batch_size = batch_size
        self._device = torch.device(device)
        self._compile_backend = compile_backend
        self._before_step = getattr(model, "before_decode_step", None)
        self._after_step = getattr(model, "after_decode_step", None)

        if compile_backend == "tpu":
            prepare_tpu_moe_packs(model)

        self._input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=self._device)
        self._positions = torch.zeros(batch_size, dtype=torch.long, device=self._device)
        self._host_ids_ring = tuple(
            torch.zeros(batch_size, 1, dtype=torch.long, device="cpu")
            for _ in range(_HOST_STAGING_SLOTS)
        )
        self._host_pos_ring = tuple(
            torch.zeros(batch_size, dtype=torch.long, device="cpu")
            for _ in range(_HOST_STAGING_SLOTS)
        )
        self._staging_cursor = 0

        state_tensors = _extract_cache_tensors(state_cache)

        def _forward_fn(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            *_state: torch.Tensor,
        ) -> torch.Tensor:
            logits: torch.Tensor = model.decode_step_static(input_ids, positions, state_cache)
            return logits

        target_fn: Callable[..., torch.Tensor] = _forward_fn
        if compile_backend == "tpu" and get_world_size() > 1 and _model_is_spmd_safe(model):
            tpu_dist_mod = getattr(getattr(torch, "tpu", None), "distributed", None)
            spmd_safe = getattr(tpu_dist_mod, "spmd_safe", None)
            if callable(spmd_safe):
                target_fn = spmd_safe(_forward_fn)

        compiled: Callable[..., torch.Tensor] = (
            torch.compile(target_fn, backend=compile_backend, fullgraph=fullgraph)
            if compile_backend is not None
            else target_fn
        )
        self._state_tensors = state_tensors
        self._compiled_fn = compiled

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def replay(
        self,
        input_ids: torch.Tensor | DeviceTokens,
        positions: torch.Tensor,
        *,
        non_blocking: bool | None = None,
    ) -> torch.Tensor:
        """Run one compiled static decode step for `(B, 1)` tokens and `(B,)` positions.

        Accepts host or device tensors, or `DeviceTokens` for zero-copy on-TPU
        sampling. Host tensors copy through a 4-slot staging ring with
        `non_blocking=True` on TPU by default so CPU prep overlaps TPU compute.
        """
        use_non_blocking = is_tpu_device(self._device) if non_blocking is None else non_blocking

        with record_function("tpu_state_decode.inputs"):
            if isinstance(input_ids, DeviceTokens):
                gathered = input_ids.gather().to(dtype=torch.long)
                if gathered.shape[0] != self._batch_size:
                    raise ValueError(
                        f"DeviceTokens length {gathered.shape[0]} != batch_size={self._batch_size}"
                    )
                self._input_ids[:, 0].copy_(gathered, non_blocking=use_non_blocking)
            elif input_ids.device == self._device:
                self._input_ids.copy_(input_ids.to(torch.long), non_blocking=use_non_blocking)
            else:
                host_ids = self._host_ids_ring[self._staging_cursor]
                host_ids.copy_(input_ids)
                self._input_ids.copy_(host_ids, non_blocking=use_non_blocking)

            if positions.device == self._device:
                self._positions.copy_(positions.to(torch.long), non_blocking=use_non_blocking)
            else:
                host_pos = self._host_pos_ring[self._staging_cursor]
                host_pos.copy_(positions)
                self._positions.copy_(host_pos, non_blocking=use_non_blocking)

            self._staging_cursor = (self._staging_cursor + 1) % _HOST_STAGING_SLOTS

        with torch.inference_mode():
            if self._before_step is not None and not is_tpu_device(self._device):
                self._before_step(positions, self._state_cache)
            with record_function("tpu_state_decode.forward"):
                logits = self._compiled_fn(self._input_ids, self._positions, *self._state_tensors)
            if self._after_step is not None:
                self._after_step(positions, self._state_cache)
        return logits
