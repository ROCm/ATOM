# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MoE model-build options shared by the Megatron provider and native engine."""

import sys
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
    apply_config_build,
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
            apply_args_patches(
                parser, names={"common_megatron_args", "llama_pretrain_args"}
            )
            args = parser.parse_args(
                ["--size", "8b", "--nodes", "2", "--gpus-per-node", "8"]
            )
            assert (args.size, args.nodes, args.gpus_per_node) == ("8b", 2, 8)
            assert args.freeze_moe_router is False
            args.apply_rope_fusion = True
            config = SimpleNamespace(
                apply_rope_fusion=False,
                persist_layer_norm=True,
                bias_swiglu_fusion=True,
            )
            result = apply_config_build(config, args, tags={"lumen", "builder"})
            assert result["lumen_gpt_config"].applied
            assert config.apply_rope_fusion is True
            assert config.persist_layer_norm is False
            assert config.bias_swiglu_fusion is False
            assert _apply(model, Namespace())["moe_training"].applied
        assert PatchRegistry.get("unrelated").phase is PatchPhase.IMPORT


def test_cached_phases_repopulate_after_partial_reset(monkeypatch, tmp_path):
    from atomrl.lumen.patches import (
        apply_megatron_source_patches,
        apply_patches,
        apply_training_patches,
        register_patch,
    )
    from atomrl.lumen.patches.runtime import megatron_import

    def selected():
        # Exercise the public installer, but stop before modifying Megatron.
        imports = []

        def dry_import(phase, **kwargs):
            assert phase is PatchPhase.IMPORT
            kwargs["dry_run"] = True
            result = apply_patches(phase, **kwargs)
            imports.append(set(result))
            return result

        with patch("atomrl.lumen.patches.apply_patches", dry_import):
            megatron_import.install_all()
        (runtime,) = imports
        assert {"fused_layer_norm", "moe_fused_router"} <= runtime
        assert runtime.isdisjoint({"cross_entropy", "split_along_dim"})
        source = apply_megatron_source_patches(str(tmp_path), dry_run=True)
        assert "lora_checkpoint_load" not in source
        lora = apply_megatron_source_patches(
            str(tmp_path), tags={"lora"}, default_only=False, dry_run=True
        )
        assert "lora_checkpoint_load" in lora
        return (
            set(apply_training_patches(names={"gc_freeze_hook"}, dry_run=True)),
            runtime,
            set(source),
        )

    monkeypatch.setenv("LUMEN_MOE_FUSED_ROUTER", "1")
    monkeypatch.setattr(PatchRegistry, "_patches", dict(PatchRegistry._patches))
    training, runtime, source = selected()
    assert "gc_freeze_hook" in training
    assert "dsv4_transformer_config" in source
    PatchRegistry.clear()
    register_patch("unrelated", PatchPhase.ARGS)(lambda: None)
    for _ in range(2):
        assert selected() == (training, runtime, source)
        assert PatchRegistry.get("unrelated").phase is PatchPhase.ARGS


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


def test_sorted_topk_accepts_expert_count_from_args(routing):
    _, router = routing
    before = router.topk_routing_with_score_function
    apply_model_build(
        model=_model(),
        config=None,
        args=Namespace(moe_router_sorted_topk=True, num_experts=4),
        names={"moe_training"},
    )
    assert router.topk_routing_with_score_function is not before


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


@pytest.fixture
def router_gemms(routing, monkeypatch):
    from megatron.core.transformer.moe import moe_utils

    calls = []

    def gemm(a, b, dtype, *, layout, grad=False, bias=None):
        assert dtype == torch.float32
        if not grad:
            assert layout == "TN"
            out = b.float() @ a.float().T
            return (out if bias is None else out + bias,)
        assert a.dtype == b.dtype == torch.bfloat16
        calls.append(layout)
        if layout == "NN":
            return (b.float() @ a.float(),)
        assert layout == "NT"
        return (b.float().T @ a.float(),)

    monkeypatch.setattr(moe_utils, "te_general_gemm", gemm)
    return calls


@pytest.mark.parametrize("freeze_first", [False, True])
def test_frozen_router_keeps_bf16_input_gemm_in_either_order(
    router_gemms, freeze_first
):
    from atomrl.lumen.patches.runtime.megatron_import import install_router_bwd_bf16
    from megatron.core.transformer.moe import moe_utils

    model = _model()
    router = model.layer.mlp.router
    with torch.no_grad():
        router.weight.copy_(torch.linspace(-1, 1, 12).view(4, 3))
    if not freeze_first:
        install_router_bwd_bf16()
    _apply(model, Namespace(freeze_moe_router=True))
    if freeze_first:
        install_router_bwd_bf16()

    assert not router.weight.requires_grad
    x = torch.arange(12, dtype=torch.float32).view(2, 2, 3).requires_grad_()
    # A separate trainable bias also exercises the bias gradient path.
    bias = torch.zeros(4, requires_grad=True)
    out = moe_utils.router_gating_linear(x, router.weight, bias, torch.float32)
    dy = torch.linspace(-1, 1, out.numel()).view_as(out)
    out.backward(dy)

    assert router_gemms == ["NN"]
    assert router.weight.grad is None
    expected = dy.bfloat16().float() @ router.weight.bfloat16().float()
    torch.testing.assert_close(x.grad, expected)
    torch.testing.assert_close(bias.grad, dy.sum(dim=(0, 1)))


def test_trainable_router_bf16_backward(router_gemms):
    from atomrl.lumen.patches.runtime.megatron_import import install_router_bwd_bf16
    from megatron.core.transformer.moe import moe_utils

    install_router_bwd_bf16()
    x = torch.arange(12, dtype=torch.bfloat16).view(2, 2, 3).requires_grad_()
    weight = torch.arange(15, dtype=torch.float32).view(5, 3).requires_grad_()
    out = moe_utils.router_gating_linear(x, weight, None, torch.float32)
    dy = torch.linspace(-1, 1, out.numel()).view_as(out)
    out.backward(dy)
    assert router_gemms == ["NN", "NT"]
    rounded = dy.bfloat16().float()
    expected = rounded.flatten(0, 1).T @ x.detach().float().flatten(0, 1)
    torch.testing.assert_close(weight.grad, expected)
    torch.testing.assert_close(x.grad, (rounded @ weight.detach()).bfloat16())


def test_remap_counts_all_token_axes_before_placement(routing, monkeypatch):
    from atomrl.lumen.models import expert_remap
    from megatron.core.transformer.moe.router import TopKRouter

    routes = torch.tensor(
        [[[1, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 0]]], dtype=torch.bool
    )
    probs = routes.float() / 2
    counts = []
    monkeypatch.setattr(
        TopKRouter, "routing", lambda self, logits, mask: (probs, routes)
    )
    training = SimpleNamespace(train=lambda: None)
    monkeypatch.setitem(
        sys.modules, "megatron.training", SimpleNamespace(training=training)
    )
    # Inspect the incoming dtype before the accumulator normalizes it.
    # Importing the full Qwen3 package also initializes GPU kernels.
    monkeypatch.setitem(
        sys.modules,
        "atomrl.lumen.models.qwen3_30b_a3b.fsdp.expert_balance",
        SimpleNamespace(accumulate_layer_counts=lambda i, c: counts.append((i, c))),
    )
    monkeypatch.setenv("LUMEN_EXPERT_REMAP", "1")
    monkeypatch.setattr(expert_remap, "_INSTALLED", False)
    monkeypatch.setattr(expert_remap, "_PLACED", False)
    expert_remap.install_megatron_expert_remap()
    result, active = TopKRouter.routing(SimpleNamespace(layer_number=3), probs)
    assert result is probs and active is routes
    ((layer, actual),) = counts
    assert layer == 2
    torch.testing.assert_close(actual, torch.tensor([3, 2, 3], dtype=torch.float64))
