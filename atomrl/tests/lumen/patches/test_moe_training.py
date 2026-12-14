# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MoE model-build options shared by the Megatron provider and native engine."""

from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from atomrl.lumen.patches import (
    PatchPhase,
    PatchRegistry,
    apply_args_patches,
    apply_model_build,
)
from torch import nn

_OPTIONS = {
    "freeze_moe_router": True,
    "moe_expert_probs_dtype": "fp32",
    "moe_router_sorted_topk": True,
}


class _Experts(nn.Module):
    def forward(self, hidden, tokens_per_expert, permuted_probs):
        return hidden * permuted_probs


def _model():
    model = nn.Module()
    model.config = SimpleNamespace(num_moe_experts=4)
    model.layer = nn.Module()
    mlp = model.layer.mlp = nn.Module()
    mlp.router = nn.Linear(3, 4)
    mlp.experts = _Experts()
    model.shared = nn.Linear(3, 4)
    return model


def _apply(model, args):
    return apply_model_build(
        config=model.config, model=model, args=args, names={"moe_training"}
    )


@pytest.fixture
def routing(monkeypatch):
    pytest.importorskip("megatron.core", exc_type=ImportError)
    from megatron.core.transformer.moe import moe_utils, router

    cls = moe_utils.RouterGatingLinearFunction
    for flag in ("_atomrl_frozen_wgrad", "_lumen_bwd_bf16"):
        monkeypatch.setattr(cls, flag, False, raising=False)
    original = getattr(cls, "_atomrl_full_backward", cls.backward)
    monkeypatch.setattr(cls, "backward", staticmethod(original))
    monkeypatch.setattr(cls, "_atomrl_full_backward", None, raising=False)
    fn = router.topk_routing_with_score_function
    monkeypatch.setattr(
        router, "topk_routing_with_score_function", getattr(fn, "_atomrl_unsorted", fn)
    )
    return cls, router


@pytest.mark.parametrize("name", ["common_megatron_args", "dsv4_pretrain_args"])
def test_megatron_cli_defaults_and_opt_in(name):
    parser = ArgumentParser()
    apply_args_patches(parser, names={name})
    args = parser.parse_args([])
    assert not args.freeze_moe_router and not args.moe_router_sorted_topk
    assert args.moe_expert_probs_dtype is None
    args = parser.parse_args(
        [
            "--freeze-moe-router",
            "--moe-expert-probs-dtype",
            "fp32",
            "--moe-router-sorted-topk",
        ]
    )
    assert all(getattr(args, k) == v for k, v in _OPTIONS.items())
    with pytest.raises(SystemExit):
        parser.parse_args(["--moe-expert-probs-dtype", "bf16"])


def test_reapply_after_registry_reset_with_other_phases_loaded(monkeypatch):
    from atomrl.lumen.patches import register_patch
    from atomrl.lumen.patches.builders import dsv4, llama, megatron_args, megatron_model

    model = _model()
    # A registry reset reloads builders in place. Restore their globals so
    # previously imported functions and norm classes keep the same identity.
    with ExitStack() as stack:
        for builder in (dsv4, llama, megatron_args, megatron_model):
            stack.enter_context(patch.dict(vars(builder)))
        monkeypatch.setattr(PatchRegistry, "_patches", {})
        # Even the first apply can reload a builder if the registry was empty.
        _apply(model, Namespace())
        PatchRegistry.clear()
        register_patch("unrelated", PatchPhase.IMPORT)(lambda: None)
        for _ in range(2):
            parser = ArgumentParser()
            apply_args_patches(parser, names={"common_megatron_args"})
            assert parser.parse_args([]).freeze_moe_router is False
            assert _apply(model, Namespace())["moe_training"].applied
        assert PatchRegistry.get("unrelated").phase is PatchPhase.IMPORT


def test_default_does_not_patch_dense_model_or_megatron(routing):
    cls, router = routing
    orig = cls.backward, router.topk_routing_with_score_function
    dense = nn.Linear(3, 4)
    dense.config = SimpleNamespace(num_moe_experts=None)
    result = _apply(dense, Namespace())
    assert result["moe_training"].applied
    spec = PatchRegistry.get("moe_training")
    assert spec.phase is PatchPhase.MODEL_BUILD and not spec.default
    assert (cls.backward, router.topk_routing_with_score_function) == orig
    assert dense.weight.requires_grad and not dense._forward_pre_hooks
    with pytest.raises(ValueError, match="needs a MoE model"):
        _apply(dense, Namespace(moe_router_sorted_topk=True))


def test_sft_then_rl_installs_once_and_preserves_gradients(routing):
    cls, router = routing
    model = _model()
    mlp = model.layer.mlp
    _apply(model, Namespace(**_OPTIONS))
    assert not any(p.requires_grad for p in mlp.router.parameters())
    assert model.shared.weight.requires_grad
    first = cls.backward, router.topk_routing_with_score_function
    _apply(model, _OPTIONS)
    assert (cls.backward, router.topk_routing_with_score_function) == first
    assert len(mlp.experts._forward_pre_hooks) == 1
    probs = torch.tensor(
        [0.123456789, 0.876543211], dtype=torch.float64, requires_grad=True
    )
    x = torch.tensor([1.25, -3.5], requires_grad=True)
    actual = mlp.experts(x, [2], permuted_probs=probs)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, x * probs.float())
    actual.sum().backward()
    assert torch.equal(x.grad, probs.float())
    assert torch.equal(probs.grad, x.double())


def test_forward_only_engine_still_casts_and_sorts(routing, monkeypatch):
    cls, router = routing
    model = _model()
    before = cls.backward
    _apply(model, dict(_OPTIONS, build_optimizer=False))
    assert cls.backward is before and model.layer.mlp.router.weight.requires_grad
    logits = torch.tensor(
        [[1.5, 0.25, -1.0, 1.0]], dtype=torch.float64, requires_grad=True
    )
    topk = torch.topk
    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs["sorted"])
        return topk(*args, **kwargs)

    monkeypatch.setattr(torch, "topk", record)
    route = router.topk_routing_with_score_function
    ref, mask = route(logits, 2)
    with torch.no_grad():
        probs, active = route(logits=logits, topk=2)
        assert not torch.is_grad_enabled() and probs.grad_fn is None
        result = model.layer.mlp.experts(torch.ones_like(probs).float(), [2], probs)
    assert seen == [True, True]
    assert torch.equal(mask, active) and torch.equal(ref, probs)
    assert result.dtype == torch.float32 and torch.equal(result, ref.float())


@pytest.mark.parametrize("freeze_first", [False, True])
def test_frozen_router_keeps_bf16_input_gemm_in_either_order(
    routing, monkeypatch, freeze_first
):
    from atomrl.lumen.patches.runtime.megatron_import import install_router_bwd_bf16
    from megatron.core.transformer.moe import moe_utils

    cls, _ = routing
    calls = []

    def gemm(weight, dy, dtype, *, layout, grad):
        calls.append((layout, weight.dtype))
        return (torch.zeros(2, 3),)

    monkeypatch.setattr(moe_utils, "te_general_gemm", gemm)
    model = _model()
    if not freeze_first:
        install_router_bwd_bf16()
    _apply(model, Namespace(freeze_moe_router=True))
    if freeze_first:
        install_router_bwd_bf16()
    ctx = SimpleNamespace(
        needs_input_grad=(True, False, True, False),
        saved_tensors=(torch.ones(2, 3), torch.ones(4, 3), torch.ones(4)),
        input_dtype=torch.float32,
        weight_dtype=torch.float32,
        router_dtype=torch.float32,
    )
    _, dw, db, _ = cls.backward(ctx, torch.ones(2, 4))
    assert calls == [("NN", torch.bfloat16)]
    assert dw is None and torch.equal(db, torch.full((4,), 2.0))
