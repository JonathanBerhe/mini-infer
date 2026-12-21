"""CPU unit tests for Batched Multi-LoRA serving."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional

from mini_infer.engine.lora import (
    LoRAAdapter,
    LoRALinear,
    LoRAManager,
    LoRAWeight,
    expand_adapter_ids,
)


class _TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(16, 12, bias=True)
        self.k_proj = nn.Linear(16, 12, bias=False)
        self.v_proj = nn.Linear(16, 12, bias=False)


def test_batched_multi_lora_matches_merged_weights_across_mixed_rows() -> None:
    torch.manual_seed(31)
    model = _TinyBlock().eval()
    orig_q_weight = model.q_proj.weight.detach().clone()
    orig_q_bias = model.q_proj.bias.detach().clone()
    orig_v_weight = model.v_proj.weight.detach().clone()

    manager = LoRAManager.wrap_model(model, target_modules={"q_proj", "v_proj"})
    assert manager.wrapped_modules == ("q_proj", "v_proj")
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert not isinstance(model.k_proj, LoRALinear)

    # Two adapters with different ranks and scalings.
    a1_q = LoRAWeight(lora_a=torch.randn(4, 16), lora_b=torch.randn(12, 4), scaling=2.0)
    a1_v = LoRAWeight(lora_a=torch.randn(4, 16), lora_b=torch.randn(12, 4), scaling=2.0)
    a2_q = LoRAWeight(lora_a=torch.randn(8, 16), lora_b=torch.randn(12, 8), scaling=0.5)

    manager.register_adapter(LoRAAdapter("adapter_a", {"q_proj": a1_q, "v_proj": a1_v}))
    manager.register_adapter(LoRAAdapter("adapter_b", {"q_proj": a2_q}))
    assert manager.adapter_ids == frozenset({"adapter_a", "adapter_b"})

    # One packed batch: 2 rows for adapter_a, 1 base-only row, 2 rows for adapter_b.
    cu_seqlens_q = [0, 2, 3, 5]
    row_adapters = expand_adapter_ids(["adapter_a", None, "adapter_b"], cu_seqlens_q)
    assert row_adapters == ["adapter_a", "adapter_a", None, "adapter_b", "adapter_b"]

    x = torch.randn(1, 5, 16)
    with torch.inference_mode(), manager.active_adapters(row_adapters):
        got_q = model.q_proj(x)
        got_v = model.v_proj(x)

    # Exact merged reference per row.
    w_q_a = orig_q_weight + a1_q.scaling * (a1_q.lora_b @ a1_q.lora_a)
    w_q_b = orig_q_weight + a2_q.scaling * (a2_q.lora_b @ a2_q.lora_a)
    w_v_a = orig_v_weight + a1_v.scaling * (a1_v.lora_b @ a1_v.lora_a)

    with torch.inference_mode():
        ref_q = torch.cat(
            [
                functional.linear(x[:, 0:2, :], w_q_a, orig_q_bias),
                functional.linear(x[:, 2:3, :], orig_q_weight, orig_q_bias),
                functional.linear(x[:, 3:5, :], w_q_b, orig_q_bias),
            ],
            dim=1,
        )
        # adapter_b does not target v_proj -> rows 3..5 use base weights only.
        ref_v = torch.cat(
            [
                functional.linear(x[:, 0:2, :], w_v_a),
                functional.linear(x[:, 2:5, :], orig_v_weight),
            ],
            dim=1,
        )

    assert torch.allclose(got_q, ref_q, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_v, ref_v, atol=1e-5, rtol=1e-5)

    # Outside context manager, active adapters reset to None (pure base output).
    with torch.inference_mode():
        base_q = model.q_proj(x)
    assert torch.allclose(base_q, functional.linear(x, orig_q_weight, orig_q_bias), atol=1e-6)

    # Unregistering removes the adapter cleanly.
    manager.unregister_adapter("adapter_a")
    assert manager.adapter_ids == frozenset({"adapter_b"})
    with torch.inference_mode(), manager.active_adapters(["adapter_a"] * 5):
        after_remove = model.q_proj(x)
    assert torch.allclose(after_remove, functional.linear(x, orig_q_weight, orig_q_bias), atol=1e-6)


def test_lora_validation_errors() -> None:
    with pytest.raises(ValueError, match="rank mismatch"):
        LoRAWeight(lora_a=torch.randn(4, 16), lora_b=torch.randn(12, 8))

    model = _TinyBlock()
    manager = LoRAManager.wrap_model(model, target_modules={"q_proj"})
    with pytest.raises(KeyError, match="unwrapped"):
        manager.register_adapter(
            LoRAAdapter(
                "bad",
                {"v_proj": LoRAWeight(lora_a=torch.randn(2, 16), lora_b=torch.randn(12, 2))},
            )
        )
    with pytest.raises(ValueError, match="mismatches"):
        manager.register_adapter(
            LoRAAdapter(
                "bad_shape",
                {"q_proj": LoRAWeight(lora_a=torch.randn(2, 8), lora_b=torch.randn(12, 2))},
            )
        )
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        expand_adapter_ids(["a"], [0, 1, 2])
