"""CPU unit tests for streaming shard-by-shard TP safetensors loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from mini_infer.distributed import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    load_safetensors_streaming_with_tp,
    load_state_dict_with_tp,
)
from mini_infer.distributed import embedding as dist_embedding
from mini_infer.distributed import linear as dist_linear


class _TinyTpModel(nn.Module):
    def __init__(self, *, tie_lm_head: bool = False) -> None:
        super().__init__()
        self.embed = VocabParallelEmbedding(16, 8)
        self.qkv = QKVParallelLinear(8, num_q_heads=4, num_kv_heads=2, head_dim=4, bias=True)
        self.col = ColumnParallelLinear(8, 12, bias=True)
        self.row = RowParallelLinear(12, 8, bias=True)
        self.norm = nn.LayerNorm(8)
        self.lm_head = ColumnParallelLinear(8, 16, bias=False)
        self.register_buffer("scale_buf", torch.ones(8, dtype=torch.float32))
        if tie_lm_head:
            self.lm_head.weight = self.embed.weight


def _full_weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    return {
        "embed.weight": torch.randn(16, 8),
        "qkv.weight": torch.randn(32, 8),
        "qkv.bias": torch.randn(32),
        "col.weight": torch.randn(12, 8),
        "col.bias": torch.randn(12),
        "row.weight": torch.randn(8, 12),
        "row.bias": torch.randn(8),
        "norm.weight": torch.randn(8),
        "norm.bias": torch.randn(8),
        "lm_head.weight": torch.randn(16, 8),
        "scale_buf": torch.arange(8, dtype=torch.float32) * 0.5,
    }


def _write_sharded_checkpoint(root: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Split tensors across two shards, separating weights and biases."""
    shard_a = {k: v for k, v in tensors.items() if k.endswith(".weight") or k == "scale_buf"}
    shard_b = {k: v for k, v in tensors.items() if k not in shard_a}
    save_file(shard_a, str(root / "model-00001-of-00002.safetensors"))
    save_file(shard_b, str(root / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard_a}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard_b})
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.mark.parametrize("rank", [0, 1])
def test_streaming_loader_matches_load_state_dict_with_tp_per_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    monkeypatch.setattr(dist_linear, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_linear, "get_rank", lambda: rank)
    monkeypatch.setattr(dist_embedding, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_embedding, "get_rank", lambda: rank)

    full = _full_weights()
    _write_sharded_checkpoint(tmp_path, full)

    ref_model = _TinyTpModel()
    ref_missing, ref_unexpected = load_state_dict_with_tp(ref_model, full)

    stream_model = _TinyTpModel()
    got_missing, got_unexpected = load_safetensors_streaming_with_tp(stream_model, tmp_path)

    assert got_missing == ref_missing == set()
    assert got_unexpected == ref_unexpected == set()
    for (name_a, p_a), (name_b, p_b) in zip(
        ref_model.state_dict().items(), stream_model.state_dict().items(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(p_a, p_b)


def test_streaming_loader_uses_get_slice_for_tp_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dist_linear, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_linear, "get_rank", lambda: 1)
    monkeypatch.setattr(dist_embedding, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_embedding, "get_rank", lambda: 1)

    full = _full_weights()
    _write_sharded_checkpoint(tmp_path, full)

    full_reads: list[str] = []
    real_safe_open = safe_open

    class _SpyHandle:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __enter__(self) -> _SpyHandle:
            self._inner.__enter__()  # type: ignore[attr-defined]
            return self

        def __exit__(self, *exc: object) -> None:
            self._inner.__exit__(*exc)  # type: ignore[attr-defined]

        def keys(self) -> list[str]:
            return list(self._inner.keys())  # type: ignore[attr-defined]

        def get_slice(self, key: str) -> object:
            return self._inner.get_slice(key)  # type: ignore[attr-defined]

        def get_tensor(self, key: str) -> torch.Tensor:
            full_reads.append(key)
            return self._inner.get_tensor(key)  # type: ignore[attr-defined]

    import mini_infer.distributed.loader as dist_loader

    monkeypatch.setattr(
        dist_loader,
        "safe_open",
        lambda path, framework="pt", device="cpu": _SpyHandle(
            real_safe_open(path, framework=framework, device=device)
        ),
    )

    model = _TinyTpModel()
    missing, unexpected = load_safetensors_streaming_with_tp(model, tmp_path)
    assert missing == set()
    assert unexpected == set()
    # Only replicated layers (norm and scale_buf) should materialize full tensors.
    assert set(full_reads) == {"norm.weight", "norm.bias", "scale_buf"}


def test_streaming_loader_meta_device_dtype_and_tied_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dist_linear, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_linear, "get_rank", lambda: 0)
    monkeypatch.setattr(dist_embedding, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist_embedding, "get_rank", lambda: 0)

    full = _full_weights()
    del full["lm_head.weight"]  # tied to embed.weight
    save_file(full, str(tmp_path / "model.safetensors"))

    with torch.device("meta"):
        model = _TinyTpModel(tie_lm_head=True)
    assert model.embed.weight.is_meta

    missing, unexpected = load_safetensors_streaming_with_tp(
        model, tmp_path, target_device="cpu", dtype=torch.bfloat16
    )
    assert missing == set()
    assert unexpected == set()
    assert not model.embed.weight.is_meta
    assert model.embed.weight.dtype == torch.bfloat16
    assert model.lm_head.weight is model.embed.weight
    assert torch.equal(model.embed.weight, full["embed.weight"][:8].to(torch.bfloat16))
    assert not model.scale_buf.is_meta
    assert torch.equal(model.scale_buf, full["scale_buf"])


def test_streaming_loader_key_map_unexpected_and_shape_error(tmp_path: Path) -> None:
    full = _full_weights()
    prefixed = {f"model.{k}": v for k, v in full.items()}
    prefixed["model.extra_unused"] = torch.zeros(2)
    prefixed["ignored.meta"] = torch.zeros(1)
    save_file(prefixed, str(tmp_path / "model.safetensors"))

    model = _TinyTpModel()

    def _remap(raw: str) -> str | None:
        if raw.startswith("ignored."):
            return None
        return raw.removeprefix("model.")

    missing, unexpected = load_safetensors_streaming_with_tp(model, tmp_path, key_map=_remap)
    assert missing == set()
    assert unexpected == {"extra_unused"}

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad = dict(full)
    bad["col.weight"] = torch.randn(4, 8)
    save_file(bad, str(bad_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="shape"):
        load_safetensors_streaming_with_tp(_TinyTpModel(), bad_dir)
