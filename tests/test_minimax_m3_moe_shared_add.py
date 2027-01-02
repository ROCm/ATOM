# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 on gfx1250: the routed pass scales and adds the shared output."""

import contextlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter

EP = {"use_ep": True, "dp_size": 4, "use_all2all_kernels": True}


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield NS(
            moe=load("atom.model_ops.moe"),
            m3=load("atom.models.minimax_m3.model"),
            mori_v2=load("atom.model_ops.fused_moe.mori_v2_prepare_finalize"),
        )


def _layer(mods, monkeypatch, **attrs):
    for cls in (mods.moe.FusedMoE, mods.moe.Mxfp4MoEMethod):
        monkeypatch.setattr(cls, "__getattr__", lambda *_: None, raising=False)
    layer = object.__new__(mods.moe.FusedMoE)
    torch.nn.Module.__init__(layer)
    method = object.__new__(mods.moe.Mxfp4MoEMethod)
    vars(method).update({"is_gfx1250": True, **attrs.get("flags", {})})
    if attrs.get("use_ep"):
        method.fused_experts = object.__new__(mods.mori_v2.MoriV2ModularKernel)
        torch.nn.Module.__init__(method.fused_experts)
    vars(layer).update({"quant_method": method, "layer_name": "experts", **attrs})
    parallel = {"use_ep": False, "dp_size": 1, "use_all2all_kernels": False}
    parallel.update(pcp_merge=False, dp_logical_ratio=1)
    layer.moe_parallel_config = NS(**{**parallel, **attrs})
    config = NS(
        enable_dp_attention=attrs.get("dp_attention", False),
        compilation_config=NS(static_forward_context={"experts": layer}),
    )
    monkeypatch.setattr(mods.moe, "get_current_atom_config", lambda: config)
    return layer


@pytest.mark.parametrize("scale", [1.0, 0.3])
@pytest.mark.parametrize("takes", [True, False])
def test_scale_and_add_are_applied_once(mods, monkeypatch, takes, scale):
    pending = NS(addend=None, consumed=False)

    @contextlib.contextmanager
    def epilogue(addend, scale):
        pending.addend, pending.scale = addend, scale
        yield pending
        pending.addend = None

    def experts(hidden_states, router_logits):
        pending.consumed, out = takes, hidden_states * 3
        return out * pending.scale + pending.addend if takes else out

    aiter = NS(moe_output_epilogue=epilogue)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.grouped_moe_gfx1250", aiter)
    layer = _layer(mods, monkeypatch)
    layer.forward_impl = experts
    x, shared = torch.randn(2, 6, 16)

    out = layer.forward_add_shared(x, x, shared, scale)

    assert torch.equal(out, x * 3 * scale + shared)
    assert pending.addend is None


@pytest.mark.parametrize(
    "why_not",
    [
        {"flags": {"is_gfx1250": False}},
        {"flags": {"use_triton": True}},
        {"flags": {"use_triton_ep": True}},
        {"quant_method": NS(is_gfx1250=True, use_triton=0, use_triton_ep=0)},
        {"dp_size": 2, "dp_attention": True},
        {"reduce_results": True},
        {**EP, "reduce_results": True},
        {**EP, "_comm_fused_moe": NS(supports=lambda rows: False)},
        {**EP, "sp_mega_moe": NS(runs=lambda rows: False)},
    ],
)
def test_which_layers_take_them_in_the_routed_pass(mods, monkeypatch, why_not):
    assert _layer(mods, monkeypatch).reduce_adds_shared()
    assert _layer(mods, monkeypatch, **EP).reduce_adds_shared()
    assert not _layer(mods, monkeypatch, **why_not).reduce_adds_shared()


@pytest.mark.parametrize("world_size", [1, 4])
def test_megamoes_combine_is_handed_both(mods, monkeypatch, world_size):
    layer = _layer(mods, monkeypatch, **EP)
    x, shared = torch.randn(2, 6, 16)
    calls = []

    def mega(hidden_states, *_args, **kwargs):
        calls.append(kwargs)
        return hidden_states

    mega.max_tokens_per_rank = 64
    kernel = layer.quant_method.fused_experts
    kernel.prepare_finalize = NS(
        mega=mega, num_dispatchers=lambda: 4, combine_wire_for_step=lambda: "bf16"
    )
    kernel._assert_recipe_matches = kernel._recv_bound = lambda *_: None
    context = NS(context=NS(pcp_split=False))
    monkeypatch.setattr(mods.moe, "get_forward_context", lambda: context)
    monkeypatch.setattr(mods.moe, "get_dp_group", lambda: NS(world_size=world_size))
    routes = torch.ones(6, 4), torch.zeros(6, 4, dtype=torch.int32), True
    layer._route, layer.expert_pass = lambda *_: routes, layer._run_experts
    layer.quant_method.fused_moe_extra_args = lambda *_: {}

    layer.forward_add_shared(x, x, shared, 0.3)
    layer.forward_add_shared(x, x, shared, 1.0)

    assert all(call["shared_add"] is shared for call in calls)
    # No scale, no keyword: an AITER without the argument still runs.
    assert calls[0]["routed_scale"] == 0.3 and "routed_scale" not in calls[1]


@pytest.mark.parametrize("case", ["taken", "declined", "no_shared", "tp_mega"])
def test_block(mods, case):
    experts = MagicMock(
        side_effect=lambda hidden_states, router_logits: hidden_states.clone()
    )
    experts.forward_add_shared.side_effect = lambda h, logits, add, k: h * k + add
    experts.reduce_adds_shared.return_value = case != "declined"
    block = object.__new__(mods.m3.MiniMaxM3MoE)
    torch.nn.Module.__init__(block)
    vars(block).update(experts=experts, gate=lambda x: x, tp_mega=case == "tp_mega")
    block.shared_experts = None if case == "no_shared" else lambda x: x * 5
    block.tp_small = block.tp_small_layers = None
    block.routed_scaling_factor, block.routing_folds_routed_scale = 2.0, False
    block.post_load()
    x = torch.randn(6, 16)
    out = block._forward(x)

    assert experts.forward_add_shared.called == (case == "taken")
    assert torch.equal(out, x * 2.0 + (0 if case == "no_shared" else x * 5))
