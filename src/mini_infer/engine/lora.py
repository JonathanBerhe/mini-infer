"""Batched Multi-LoRA serving over frozen base linear layers.

Wraps target `nn.Linear` modules in `LoRALinear` so one packed batch can mix
base-only rows (`adapter_id=None`) and multiple LoRA adapters with different
ranks without merging adapter weights into the shared base matrix.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional


@dataclass(frozen=True)
class LoRAWeight:
    """One adapter's low-rank pair `(lora_a, lora_b)` and scaling factor.

    `lora_a` has shape `(rank, in_features)` and `lora_b` has shape
    `(out_features, rank)`. The additive delta is `((x @ A^T) @ B^T) * scaling`.
    """

    lora_a: Tensor
    lora_b: Tensor
    scaling: float = 1.0

    def __post_init__(self) -> None:
        if self.lora_a.dim() != 2 or self.lora_b.dim() != 2:
            raise ValueError(
                f"LoRA weights must be 2D, got lora_a={tuple(self.lora_a.shape)}, "
                f"lora_b={tuple(self.lora_b.shape)}"
            )
        if self.lora_a.shape[0] != self.lora_b.shape[1]:
            raise ValueError(
                f"LoRA rank mismatch: lora_a has rank {self.lora_a.shape[0]}, "
                f"lora_b has rank {self.lora_b.shape[1]}"
            )

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.lora_a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.lora_b.shape[0])


@dataclass
class LoRAAdapter:
    """Named LoRA adapter mapping dotted module names to `LoRAWeight` pairs."""

    adapter_id: str
    weights: dict[str, LoRAWeight]


@dataclass
class _LoRABatchContext:
    """Mutable per-step row-to-adapter mapping shared by all wrapped layers."""

    row_adapter_ids: tuple[str | None, ...] | None = None


class LoRALinear(nn.Module):
    """Wrap a base linear module and apply per-row LoRA deltas in one packed batch."""

    def __init__(
        self,
        base: nn.Module,
        *,
        in_features: int,
        out_features: int,
        batch_context: _LoRABatchContext,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = in_features
        self.out_features = out_features
        self._batch_context = batch_context
        self._adapters: dict[str, LoRAWeight] = {}

    def add_adapter(self, adapter_id: str, weight: LoRAWeight) -> None:
        if weight.in_features != self.in_features or weight.out_features != self.out_features:
            raise ValueError(
                f"LoRA weight shape ({weight.out_features}, {weight.in_features}) mismatches "
                f"base linear ({self.out_features}, {self.in_features})"
            )
        self._adapters[adapter_id] = weight

    def remove_adapter(self, adapter_id: str) -> None:
        self._adapters.pop(adapter_id, None)

    def has_adapter(self, adapter_id: str) -> bool:
        return adapter_id in self._adapters

    def forward(self, x: Tensor) -> Tensor:
        base_out: Tensor = self.base(x)
        row_ids = self._batch_context.row_adapter_ids
        if row_ids is None or not self._adapters:
            return base_out

        orig_shape = base_out.shape
        x_2d = x.reshape(-1, self.in_features)
        num_rows = x_2d.shape[0]
        if len(row_ids) != num_rows:
            raise ValueError(
                f"row_adapter_ids length ({len(row_ids)}) must equal flattened rows ({num_rows})"
            )

        grouped: dict[str, list[int]] = {}
        for row_idx, adapter_id in enumerate(row_ids):
            if adapter_id is not None and adapter_id in self._adapters:
                grouped.setdefault(adapter_id, []).append(row_idx)
        if not grouped:
            return base_out

        out_2d = base_out.reshape(num_rows, self.out_features).clone()
        for adapter_id, indices in grouped.items():
            weight = self._adapters[adapter_id]
            idx_t = torch.tensor(indices, dtype=torch.long, device=x.device)
            x_group = x_2d.index_select(0, idx_t)
            lora_a = weight.lora_a.to(device=x.device, dtype=x.dtype)
            lora_b = weight.lora_b.to(device=x.device, dtype=x.dtype)
            hidden = functional.linear(x_group, lora_a)
            delta = functional.linear(hidden, lora_b) * weight.scaling
            out_2d.index_add_(0, idx_t, delta.to(out_2d.dtype))

        return out_2d.reshape(orig_shape)


class LoRAManager:
    """Attach `LoRALinear` wrappers to a model and bind per-step adapter routing."""

    def __init__(self, wrapped: dict[str, LoRALinear], context: _LoRABatchContext) -> None:
        self._wrapped = wrapped
        self._context = context
        self._adapter_ids: set[str] = set()

    @classmethod
    def wrap_model(
        cls,
        model: nn.Module,
        *,
        target_modules: Iterable[str],
    ) -> LoRAManager:
        """Replace matching `nn.Linear` leaves on `model` with `LoRALinear` in place.

        `target_modules` entries match either the full dotted name or a suffix
        (such as `"q_proj"` matching `"model.layers.0.self_attn.q_proj"`).
        """
        targets = frozenset(target_modules)
        context = _LoRABatchContext()
        wrapped: dict[str, LoRALinear] = {}

        def _walk(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, nn.Linear) and any(
                    full_name == t or full_name.endswith(f".{t}") for t in targets
                ):
                    layer = LoRALinear(
                        child,
                        in_features=child.in_features,
                        out_features=child.out_features,
                        batch_context=context,
                    )
                    setattr(parent, child_name, layer)
                    wrapped[full_name] = layer
                else:
                    _walk(child, full_name)

        _walk(model, "")
        return cls(wrapped=wrapped, context=context)

    @property
    def wrapped_modules(self) -> tuple[str, ...]:
        return tuple(sorted(self._wrapped.keys()))

    @property
    def adapter_ids(self) -> frozenset[str]:
        return frozenset(self._adapter_ids)

    def register_adapter(self, adapter: LoRAAdapter) -> None:
        """Attach every weight in `adapter` to its matching wrapped `LoRALinear`."""
        unknown = [name for name in adapter.weights if name not in self._wrapped]
        if unknown:
            raise KeyError(
                f"LoRA adapter {adapter.adapter_id!r} targets unwrapped modules: {unknown}"
            )
        for module_name, weight in adapter.weights.items():
            self._wrapped[module_name].add_adapter(adapter.adapter_id, weight)
        self._adapter_ids.add(adapter.adapter_id)

    def unregister_adapter(self, adapter_id: str) -> None:
        """Remove `adapter_id` from every wrapped layer."""
        for layer in self._wrapped.values():
            layer.remove_adapter(adapter_id)
        self._adapter_ids.discard(adapter_id)

    def set_active_adapters(self, row_adapter_ids: Sequence[str | None] | None) -> None:
        """Bind per-row adapter ids for subsequent forward calls."""
        self._context.row_adapter_ids = (
            tuple(row_adapter_ids) if row_adapter_ids is not None else None
        )

    def clear_active_adapters(self) -> None:
        self._context.row_adapter_ids = None

    @contextmanager
    def active_adapters(self, row_adapter_ids: Sequence[str | None] | None) -> Iterator[None]:
        """Temporarily bind `row_adapter_ids` for the duration of one forward step."""
        previous = self._context.row_adapter_ids
        self.set_active_adapters(row_adapter_ids)
        try:
            yield
        finally:
            self._context.row_adapter_ids = previous


def expand_adapter_ids(
    request_adapter_ids: Sequence[str | None],
    cu_seqlens_q: Sequence[int],
) -> list[str | None]:
    """Expand per-request adapter ids to per-token packed rows using `cu_seqlens_q`."""
    if len(cu_seqlens_q) != len(request_adapter_ids) + 1:
        raise ValueError(
            f"cu_seqlens_q length ({len(cu_seqlens_q)}) must equal "
            f"len(request_adapter_ids) + 1 ({len(request_adapter_ids) + 1})"
        )
    expanded: list[str | None] = []
    for idx, adapter_id in enumerate(request_adapter_ids):
        count = cu_seqlens_q[idx + 1] - cu_seqlens_q[idx]
        if count < 0:
            raise ValueError(f"non-monotonic cu_seqlens_q at index {idx}")
        expanded.extend([adapter_id] * count)
    return expanded
