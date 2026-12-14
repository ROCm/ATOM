# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""megatron_cfg.freeze_moe_router: NeMo-RL keeps a GRPO MoE's router frozen."""

from __future__ import annotations

import inspect

import pytest
import torch
from atomrl.engine.training import megatron_native_engine as eng
from atomrl.workers.actor_worker import AtomActorWorker


def _layer(with_router: bool) -> torch.nn.Module:
    mlp = torch.nn.Module()
    if with_router:
        mlp.router = torch.nn.Linear(4, 2, bias=False)
    mlp.experts = torch.nn.Linear(4, 4)
    layer = torch.nn.Module()
    layer.mlp = mlp
    layers = torch.nn.ModuleList([layer, layer])
    decoder = torch.nn.Module()
    decoder.layers = layers
    model = torch.nn.Module()
    model.decoder = decoder
    return model


def test_freezes_only_the_router() -> None:
    model = _layer(with_router=True)
    eng._freeze_moe_router(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {
        "decoder.layers.0.mlp.experts.weight",
        "decoder.layers.0.mlp.experts.bias",
    }
    assert not model.decoder.layers[0].mlp.router.weight.requires_grad


def test_refuses_a_model_without_a_router() -> None:
    with pytest.raises(ValueError, match="no MoE router"):
        eng._freeze_moe_router(_layer(with_router=False))


def test_actor_passes_the_flag_to_the_engine() -> None:
    """actor_worker copies megatron_cfg into engine_config key by key; a key it
    does not copy silently does nothing."""
    import inspect

    assert '"freeze_moe_router": meg_cfg.get("freeze_moe_router", False)' in (
        inspect.getsource(AtomActorWorker)
    )


def _gating_grads(monkeypatch, *, frozen: bool, patched: bool):
    """Input and weight gradients of Megatron's fp64 router gating, and how many
    matmuls its backward ran."""
    moe_utils = pytest.importorskip(
        "megatron.core.transformer.moe.moe_utils", exc_type=ImportError
    )
    cls = moe_utils.RouterGatingLinearFunction
    original = getattr(cls, "_atomrl_full_backward", None)
    monkeypatch.setattr(
        cls,
        "backward",
        staticmethod(original) if original else cls.__dict__["backward"],
    )
    monkeypatch.setattr(cls, "_atomrl_frozen_wgrad", False, raising=False)
    if patched:
        eng._skip_frozen_router_wgrad()
    torch.manual_seed(0)
    inp = torch.randn(2, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=not frozen)
    out = moe_utils.router_gating_linear(inp, weight, None, torch.float64)
    grad_out = torch.randn_like(out)
    calls = []
    real_mm = torch.mm

    def counting_mm(*args, **kwargs):
        calls.append(args[0].shape)
        return real_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "mm", counting_mm)
    out.backward(grad_out)
    monkeypatch.setattr(torch, "mm", real_mm)
    return inp.grad, weight.grad, len(calls)


def test_a_frozen_router_skips_its_fp64_weight_gradient(monkeypatch) -> None:
    """The weight gradient of a frozen router is an fp64 GEMM over every token
    that autograd throws away; skipping it leaves the input gradient bit for bit."""
    want, _, full_mms = _gating_grads(monkeypatch, frozen=True, patched=False)
    got, weight_grad, mms = _gating_grads(monkeypatch, frozen=True, patched=True)
    assert full_mms == 2
    assert mms == 1
    assert weight_grad is None
    assert torch.equal(got, want)


def test_a_trained_router_keeps_its_weight_gradient(monkeypatch) -> None:
    want_in, want_w, _ = _gating_grads(monkeypatch, frozen=False, patched=False)
    got_in, got_w, mms = _gating_grads(monkeypatch, frozen=False, patched=True)
    assert mms == 2
    assert torch.equal(got_in, want_in)
    assert torch.equal(got_w, want_w)


def test_skipping_the_frozen_weight_gradient_installs_once(monkeypatch) -> None:
    moe_utils = pytest.importorskip(
        "megatron.core.transformer.moe.moe_utils", exc_type=ImportError
    )
    cls = moe_utils.RouterGatingLinearFunction
    original = getattr(cls, "_atomrl_full_backward", None)
    monkeypatch.setattr(
        cls,
        "backward",
        staticmethod(original) if original else cls.__dict__["backward"],
    )
    monkeypatch.setattr(cls, "_atomrl_frozen_wgrad", False, raising=False)
    eng._skip_frozen_router_wgrad()
    first = cls.__dict__["backward"]
    eng._skip_frozen_router_wgrad()
    assert cls.__dict__["backward"] is first


class _Experts(torch.nn.Module):
    def forward(self, hidden, tokens_per_expert, permuted_probs):
        self.seen = permuted_probs.dtype
        return hidden * permuted_probs.to(hidden.dtype).unsqueeze(-1)


def _moe(experts: torch.nn.Module) -> torch.nn.Module:
    model = _layer(with_router=True)
    model.decoder.layers[0].mlp.experts = experts
    return model


def test_fp64_routing_probabilities_reach_the_experts_as_fp32() -> None:
    """moe_expert_probs_dtype: fp32 keeps the probability-weighted activation out
    of fp64, and the gradient still reaches the router's fp64 probabilities."""
    experts = _Experts()
    eng._cast_expert_probs(_moe(experts), "fp32")
    probs = torch.rand(6, dtype=torch.float64, requires_grad=True)
    experts(torch.randn(6, 4), torch.tensor([6]), probs).sum().backward()
    assert experts.seen == torch.float32
    assert probs.grad is not None and probs.grad.dtype == torch.float64


def test_probabilities_that_are_not_fp64_pass_unchanged() -> None:
    experts = _Experts()
    eng._cast_expert_probs(_moe(experts), "fp32")
    experts(torch.randn(6, 4), torch.tensor([6]), torch.rand(6, dtype=torch.bfloat16))
    assert experts.seen == torch.bfloat16
    experts(
        torch.randn(6, 4),
        torch.tensor([6]),
        permuted_probs=torch.rand(6, dtype=torch.float64),
    )
    assert experts.seen == torch.float32


def test_the_probability_cast_installs_once_and_needs_experts() -> None:
    experts = _Experts()
    model = _moe(experts)
    eng._cast_expert_probs(model, "fp32")
    eng._cast_expert_probs(model, "fp32")
    assert len(experts._forward_pre_hooks) == 1
    with pytest.raises(ValueError, match="no MoE experts"):
        eng._cast_expert_probs(torch.nn.Sequential(torch.nn.Linear(4, 4)), "fp32")
    with pytest.raises(ValueError, match="only 'fp32'"):
        eng._cast_expert_probs(model, "bf16")


def test_actor_passes_the_expert_probs_dtype_to_the_engine() -> None:
    import inspect

    assert '"moe_expert_probs_dtype": meg_cfg.get("moe_expert_probs_dtype", None)' in (
        inspect.getsource(AtomActorWorker)
    )


def test_a_forward_only_engine_casts_the_expert_probabilities_too() -> None:
    """A forward-only engine (build_optimizer=False) returned before the cast,
    so it weighted the experts in fp64 where training uses the requested fp32."""
    src = inspect.getsource(eng.MegatronNativeEngine.initialize)
    assert src.index("_cast_expert_probs(") < src.index(
        'ec.get("build_optimizer", True)'
    )
