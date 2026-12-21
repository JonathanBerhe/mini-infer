"""Per-rank weight loading for tensor-parallel models.

Standard PyTorch loading uses `model.load_state_dict(state_dict)` which
requires the state_dict tensors to match the model parameters'
shapes one-for-one. Under TP that contract breaks: a model's
`q_proj.weight` has shape `(out_features // world_size, in_features)`,
while the safetensors file holds the un-sharded `(out_features,
in_features)` weight that we'd need to slice down to our rank's share.

This module provides `load_state_dict_with_tp(model, full_state_dict)`
that bridges the two. For every parameter in the model:

  - If the parent module exposes `load_full_weight(full_tensor)` (our
    TP-aware wrappers do), the function calls it. The TP layer then
    slices the full tensor to the rank's portion.
  - Otherwise, the function does an ordinary `param.copy_(full_tensor)`.

Returns the same `(missing, unexpected)` tuple as `state_dict`'s
`load_state_dict` so existing loader code can compare diagnostics.

At `world_size=1` the `load_full_weight` slicing is the identity
(start=0, end=out_features), so this function is bit-equivalent to the
plain `model.load_state_dict` path.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn

from mini_infer.distributed.embedding import VocabParallelEmbedding
from mini_infer.distributed.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

# `mini_infer.models.deepseek_v4` cannot be imported at module-load time
# without inducing a circular import — `deepseek_v4.py` imports this
# loader, and the `models` package eagerly registers it at first import.
# Resolve V4 sink / grouped-output lazily inside the function.


def _find_parent_and_attr(model: nn.Module, param_name: str) -> tuple[nn.Module, str]:
    """Walk `param_name` (`a.b.c.weight`) and return `(model.a.b.c, "weight")`."""
    parts = param_name.split(".")
    parent: nn.Module = model
    for piece in parts[:-1]:
        parent = getattr(parent, piece)
    return parent, parts[-1]


def load_state_dict_with_tp(
    model: nn.Module,
    full_state_dict: dict[str, torch.Tensor],
    *,
    target_device: torch.device | str | None = None,
) -> tuple[set[str], set[str]]:
    """Load `full_state_dict` into a model that may contain TP-aware layers.

    Slices each full tensor via the TP layer's `load_full_weight` (or
    `load_full_logits` / `load_full_wo_a` for sink / grouped-output
    parameters) where required.

    Args:
        model: a (possibly TP-aware) `nn.Module`. May contain
            `ColumnParallelLinear`, `RowParallelLinear`,
            `VocabParallelEmbedding`, `AttentionSink`,
            `GroupedOutputProjection`.
        full_state_dict: standard HF state_dict — un-sharded tensors keyed
            by HF parameter name. Every rank holds the full state_dict;
            future work will stream per-rank shards.

    Returns:
        `(missing, unexpected)` analogous to `nn.Module.load_state_dict`'s
        return: names present in the model but absent from `full_state_dict`,
        and names in `full_state_dict` that the model didn't consume.
    """
    # Lazy import: `models.deepseek_v4` triggers registry of `deepseek_v4`
    # which imports this loader, so module-level import would deadlock.
    from mini_infer.models.deepseek_v4.grouped_output import GroupedOutputProjection
    from mini_infer.models.deepseek_v4.sink import AttentionSink

    # If the caller passed a target device, we move each loaded tensor
    # there before constructing the replacement Parameter. Used by the
    # V4-Flash smoke: state_dict lives in CPU RAM (158 GB doesn't fit on
    # a single GPU), and load_full_weight slices the rank's share into
    # GPU HBM (~80 GB per rank with TP=2). For non-meta callers, the
    # existing param's device wins and target_device is ignored.
    device_obj = torch.device(target_device) if target_device is not None else None

    def _to_target(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=device_obj) if device_obj is not None else t

    consumed: set[str] = set()
    loaded_param_ids: set[int] = set()

    # Walk state_dict keys in deterministic order. For each key we try to
    # find the corresponding model parameter and dispatch to its TP-aware
    # load helper (or a plain copy for replicated params). State_dict keys
    # that don't correspond to any model parameter are returned as
    # `unexpected`; model parameters not loaded by ANY state_dict key are
    # returned as `missing`.
    #
    # Iterating over state_dict keys (rather than `named_parameters`) is
    # important for tied weights: under `tie_word_embeddings`,
    # `lm_head.weight` and `model.embed_tokens.weight` are the SAME
    # Parameter object, so `named_parameters()` only yields one of them.
    # An HF checkpoint that ships both names would otherwise show the
    # second as "unexpected". Walking state_dict keys instead lets us
    # process both names — loading the same Parameter twice with bit-
    # identical data is idempotent.
    for sd_key in sorted(full_state_dict.keys()):
        full_tensor = full_state_dict[sd_key]
        try:
            parent_module, attr_name = _find_parent_and_attr(model, sd_key)
        except AttributeError:
            # Path doesn't resolve — definitely unexpected.
            continue
        param = getattr(parent_module, attr_name, None)
        if param is None:
            continue

        if isinstance(parent_module, ColumnParallelLinear | RowParallelLinear):
            if attr_name == "weight":
                bias_key = sd_key.rsplit(".", 1)[0] + ".bias"
                bias_tensor = full_state_dict.get(bias_key)
                parent_module.load_full_weight(full_tensor, bias_tensor, target_device=device_obj)
                consumed.add(sd_key)
                loaded_param_ids.add(id(parent_module.weight))
                if bias_tensor is not None and parent_module.bias is not None:
                    consumed.add(bias_key)
                    loaded_param_ids.add(id(parent_module.bias))
            elif attr_name == "bias":
                # Bias was (or will be) loaded alongside `weight`; mark
                # consumed without re-loading.
                consumed.add(sd_key)
                if parent_module.bias is not None:
                    loaded_param_ids.add(id(parent_module.bias))
        elif isinstance(parent_module, VocabParallelEmbedding):
            if attr_name == "weight":
                parent_module.load_full_weight(full_tensor, target_device=device_obj)
                consumed.add(sd_key)
                loaded_param_ids.add(id(parent_module.weight))
        elif isinstance(parent_module, AttentionSink) and attr_name == "sink_logits":
            parent_module.load_full_logits(full_tensor, target_device=device_obj)
            consumed.add(sd_key)
            loaded_param_ids.add(id(parent_module.sink_logits))
        elif isinstance(parent_module, GroupedOutputProjection) and attr_name == "wo_a":
            parent_module.load_full_wo_a(full_tensor, target_device=device_obj)
            consumed.add(sd_key)
            loaded_param_ids.add(id(parent_module.wo_a))
        else:
            # Replicated parameter OR buffer — works for `nn.Linear`,
            # `nn.Embedding`, `nn.Parameter`, RMSNorm weights, and registered
            # buffers (e.g. FP4Expert's packed-weight / scale companions).
            # Handles two paths: meta-device construction (replace the
            # param / buffer) and already-allocated (in-place copy). The meta
            # path is required for multi-hundred-billion-parameter models
            # where allocating random init for every layer at construction
            # would OOM.
            if not isinstance(param, torch.Tensor):
                continue  # not a tensor attribute; can't be in state_dict
            # A replicated param is a plain copy: its shape must match the
            # source exactly (TP-sharded params take the load_full_weight
            # branches above instead). Meta construction otherwise replaces
            # the param wholesale with no shape check, so a wrong-shaped
            # source (e.g. an un-dequantized packed-FP4 weight still at its
            # half-width `(out, in // 2)` shape) would load silently and only
            # surface as a matmul shape error deep in the forward. Fail at the
            # boundary instead, naming the param and both shapes.
            if param.shape != full_tensor.shape:
                raise ValueError(
                    f"shape mismatch loading replicated param {sd_key!r}: "
                    f"model expects {tuple(param.shape)}, "
                    f"state_dict has {tuple(full_tensor.shape)}"
                )
            # Buffers are NOT parameters: load them as buffers so they stay
            # buffers (the meta path below would otherwise wrap them in an
            # `nn.Parameter`, turning a zero-param FP4Expert into one with
            # params). Cast to the buffer's declared dtype, matching the
            # in-place copy path and preserving its storage contract (e.g.
            # FP4Expert's fp32 scales). Buffers don't appear in
            # `named_parameters()`, so they need no `loaded_param_ids` entry.
            if attr_name in parent_module._buffers:
                cast_tensor = full_tensor.to(param.dtype).contiguous()
                if param.is_meta:
                    persistent = attr_name not in parent_module._non_persistent_buffers_set
                    parent_module.register_buffer(
                        attr_name, _to_target(cast_tensor), persistent=persistent
                    )
                else:
                    with torch.no_grad():
                        param.copy_(cast_tensor)
                consumed.add(sd_key)
                continue
            if param.is_meta:
                # Meta-mode: preserve the source tensor's dtype, but route
                # to `target_device` if the caller provided one (so the
                # CPU-resident state_dict can yield per-GPU model params).
                tensor_for_load = _to_target(full_tensor.contiguous())
                new_param = nn.Parameter(tensor_for_load, requires_grad=False)
                setattr(parent_module, attr_name, new_param)
                loaded_param_ids.add(id(new_param))
            else:
                tensor_for_load = full_tensor.to(param.dtype).contiguous()
                with torch.no_grad():
                    param.copy_(tensor_for_load)
                loaded_param_ids.add(id(param))
            consumed.add(sd_key)

    missing = {
        name for name, param in model.named_parameters() if id(param) not in loaded_param_ids
    }
    unexpected = set(full_state_dict.keys()) - consumed
    return missing, unexpected


def _resolve_safetensors_shards(checkpoint_dir: Path) -> list[Path]:
    """Return sorted shard paths for a local safetensors directory."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open() as handle:
            weight_map = json.load(handle)["weight_map"]
        return [checkpoint_dir / name for name in sorted(set(weight_map.values()))]
    single_file = checkpoint_dir / "model.safetensors"
    if single_file.exists():
        return [single_file]
    raise FileNotFoundError(
        f"no model.safetensors or model.safetensors.index.json under {checkpoint_dir}"
    )


def _slice_tp_tensor(
    parent_module: nn.Module,
    attr_name: str,
    tensor_slice: Any,
) -> torch.Tensor | None:
    """Slice only this rank's share from a safetensors slice handle.

    Returns None when `parent_module` is not a sharded TP linear or embedding
    layer. Reading through `get_slice` avoids materializing the full unsharded
    weight tensor in CPU RAM.
    """
    shape = tuple(int(dim) for dim in tensor_slice.get_shape())

    if isinstance(parent_module, QKVParallelLinear):
        if attr_name == "weight":
            expected = (parent_module.out_features, parent_module.in_features)
            if shape != expected:
                raise ValueError(f"full_weight shape {shape} does not match expected {expected}")
            if parent_module.world_size == 1:
                result: torch.Tensor = tensor_slice[:, :]
                return result
            parts: list[torch.Tensor] = []
            offset = 0
            for full_size, per_rank in zip(
                (parent_module.q_size, parent_module.kv_size, parent_module.kv_size),
                parent_module.split_sizes,
                strict=False,
            ):
                start = offset + parent_module.rank * per_rank
                parts.append(tensor_slice[start : start + per_rank, :])
                offset += full_size
            return torch.cat(parts, dim=0)
        if attr_name == "bias":
            if parent_module.bias is None:
                raise ValueError("bias provided for layer constructed with bias=False")
            expected_bias = (parent_module.out_features,)
            if shape != expected_bias:
                raise ValueError(f"full_bias shape {shape} does not match expected {expected_bias}")
            if parent_module.world_size == 1:
                bias_result: torch.Tensor = tensor_slice[:]
                return bias_result
            bias_parts: list[torch.Tensor] = []
            offset = 0
            for full_size, per_rank in zip(
                (parent_module.q_size, parent_module.kv_size, parent_module.kv_size),
                parent_module.split_sizes,
                strict=False,
            ):
                start = offset + parent_module.rank * per_rank
                bias_parts.append(tensor_slice[start : start + per_rank])
                offset += full_size
            return torch.cat(bias_parts, dim=0)
        return None

    if isinstance(parent_module, ColumnParallelLinear):
        start = parent_module.rank * parent_module.out_features_per_rank
        end = start + parent_module.out_features_per_rank
        if attr_name == "weight":
            expected = (parent_module.out_features, parent_module.in_features)
            if shape != expected:
                raise ValueError(f"full_weight shape {shape} does not match expected {expected}")
            col_weight: torch.Tensor = tensor_slice[start:end, :]
            return col_weight
        if attr_name == "bias":
            if parent_module.bias is None:
                raise ValueError("bias provided for layer constructed with bias=False")
            expected_bias = (parent_module.out_features,)
            if shape != expected_bias:
                raise ValueError(f"full_bias shape {shape} does not match expected {expected_bias}")
            col_bias: torch.Tensor = tensor_slice[start:end]
            return col_bias
        return None

    if isinstance(parent_module, RowParallelLinear):
        start = parent_module.rank * parent_module.in_features_per_rank
        end = start + parent_module.in_features_per_rank
        if attr_name == "weight":
            expected = (parent_module.out_features, parent_module.in_features)
            if shape != expected:
                raise ValueError(f"full_weight shape {shape} does not match expected {expected}")
            row_weight: torch.Tensor = tensor_slice[:, start:end]
            return row_weight
        if attr_name == "bias":
            if parent_module.bias is None:
                raise ValueError("bias provided for layer constructed with bias=False")
            expected_bias = (parent_module.out_features,)
            if shape != expected_bias:
                raise ValueError(f"full_bias shape {shape} does not match expected {expected_bias}")
            row_bias: torch.Tensor = tensor_slice[:]
            return row_bias
        return None

    if isinstance(parent_module, VocabParallelEmbedding):
        if attr_name == "weight":
            expected = (parent_module.vocab_size, parent_module.hidden_size)
            if shape != expected:
                raise ValueError(f"full_weight shape {shape} does not match expected {expected}")
            emb_weight: torch.Tensor = tensor_slice[
                parent_module.vocab_start : parent_module.vocab_end, :
            ]
            return emb_weight
        return None

    return None


def _build_tied_param_aliases(model: nn.Module) -> dict[int, list[tuple[nn.Module, str]]]:
    """Map each parameter id to every `(parent_module, attr_name)` that points to it."""
    aliases: dict[int, list[tuple[nn.Module, str]]] = {}
    for full_name, param in model.named_parameters(remove_duplicate=False):
        parent, attr = _find_parent_and_attr(model, full_name)
        aliases.setdefault(id(param), []).append((parent, attr))
    return aliases


def _maybe_cast_meta(tensor: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    """Cast standard floating tensors to `dtype` when requested."""
    if dtype is None or tensor.dtype == dtype:
        return tensor
    if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return tensor.to(dtype=dtype)
    return tensor


def _assign_local_parameter(
    parent_module: nn.Module,
    attr_name: str,
    local_tensor: torch.Tensor,
    *,
    device_obj: torch.device | None,
    dtype: torch.dtype | None,
    tied_aliases: dict[int, list[tuple[nn.Module, str]]],
) -> int:
    """Copy or replace one parameter on `parent_module` and return its new id."""
    param = getattr(parent_module, attr_name)
    assert isinstance(param, torch.Tensor)
    if param.is_meta:
        old_id = id(param)
        prepared = _maybe_cast_meta(local_tensor, dtype).contiguous()
        if device_obj is not None:
            prepared = prepared.to(device=device_obj)
        new_param = nn.Parameter(prepared, requires_grad=False)
        targets = tied_aliases.pop(old_id, [(parent_module, attr_name)])
        for target_parent, target_attr in targets:
            setattr(target_parent, target_attr, new_param)
        tied_aliases[id(new_param)] = targets
        return id(new_param)

    prepared = local_tensor.to(dtype=param.dtype).contiguous()
    with torch.no_grad():
        param.copy_(prepared)
    return id(param)


def load_safetensors_streaming_with_tp(
    model: nn.Module,
    checkpoint_dir: str | Path,
    *,
    target_device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    key_map: Callable[[str], str | None] | None = None,
) -> tuple[set[str], set[str]]:
    """Load a local safetensors checkpoint shard by shard with per-rank TP slicing.

    Opens one shard file at a time with `safetensors.safe_open`. For TP-sharded
    layers (`ColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`,
    and `VocabParallelEmbedding`), reads only this rank's slice via `get_slice`
    so the full unsharded weight tensor never materializes in host RAM.

    Returns `(missing, unexpected)` matching `load_state_dict_with_tp`.
    """
    from mini_infer.models.deepseek_v4.grouped_output import GroupedOutputProjection
    from mini_infer.models.deepseek_v4.sink import AttentionSink

    ckpt_path = Path(checkpoint_dir)
    shard_paths = _resolve_safetensors_shards(ckpt_path)
    device_obj = torch.device(target_device) if target_device is not None else None
    tied_aliases = _build_tied_param_aliases(model)

    def _to_target(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=device_obj) if device_obj is not None else tensor

    all_mapped_keys: set[str] = set()
    consumed: set[str] = set()
    loaded_param_ids: set[int] = set()

    for shard_path in shard_paths:
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for raw_key in sorted(handle.keys()):
                sd_key = key_map(raw_key) if key_map is not None else raw_key
                if sd_key is None:
                    continue
                all_mapped_keys.add(sd_key)

                try:
                    parent_module, attr_name = _find_parent_and_attr(model, sd_key)
                except AttributeError:
                    continue
                param = getattr(parent_module, attr_name, None)
                if param is None or not isinstance(param, torch.Tensor):
                    continue

                tp_local = _slice_tp_tensor(parent_module, attr_name, handle.get_slice(raw_key))
                if tp_local is not None:
                    new_id = _assign_local_parameter(
                        parent_module,
                        attr_name,
                        tp_local,
                        device_obj=device_obj,
                        dtype=dtype,
                        tied_aliases=tied_aliases,
                    )
                    loaded_param_ids.add(new_id)
                    consumed.add(sd_key)
                    continue

                full_tensor = handle.get_tensor(raw_key)
                if isinstance(parent_module, AttentionSink) and attr_name == "sink_logits":
                    parent_module.load_full_logits(full_tensor, target_device=device_obj)
                    loaded_param_ids.add(id(parent_module.sink_logits))
                    consumed.add(sd_key)
                    continue
                if isinstance(parent_module, GroupedOutputProjection) and attr_name == "wo_a":
                    parent_module.load_full_wo_a(full_tensor, target_device=device_obj)
                    loaded_param_ids.add(id(parent_module.wo_a))
                    consumed.add(sd_key)
                    continue

                if param.shape != full_tensor.shape:
                    raise ValueError(
                        f"shape mismatch loading replicated param {sd_key!r}: "
                        f"model expects {tuple(param.shape)}, "
                        f"checkpoint has {tuple(full_tensor.shape)}"
                    )

                if attr_name in parent_module._buffers:
                    cast_tensor = full_tensor.to(param.dtype).contiguous()
                    if param.is_meta:
                        persistent = attr_name not in parent_module._non_persistent_buffers_set
                        parent_module.register_buffer(
                            attr_name, _to_target(cast_tensor), persistent=persistent
                        )
                    else:
                        with torch.no_grad():
                            param.copy_(cast_tensor)
                    consumed.add(sd_key)
                    continue

                new_id = _assign_local_parameter(
                    parent_module,
                    attr_name,
                    full_tensor,
                    device_obj=device_obj,
                    dtype=dtype,
                    tied_aliases=tied_aliases,
                )
                loaded_param_ids.add(new_id)
                consumed.add(sd_key)

    missing = {
        name for name, param in model.named_parameters() if id(param) not in loaded_param_ids
    }
    unexpected = all_mapped_keys - consumed
    return missing, unexpected
