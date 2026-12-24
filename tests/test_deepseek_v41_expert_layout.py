# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The routed experts' layout where DeepSeek-V4.1's gfx1250 single-launch step reads them in place."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from atom.model_ops import moe
from atom.models.deepseek_v41.mono import gfx1250
from atom.models.deepseek_v41.mono.gfx1250.weights import planes
from atom.mono.runtime.consensus import MonoUnsupported

EXPERTS = 2


def make_experts():
    """A shuffled layer of two experts, as ``FusedMoE`` holds it."""
    layer = nn.Module()
    layer.quant_method = SimpleNamespace(use_triton=False, is_guinterleave=True)
    for name, shape in planes.ROUTED.values():
        weight = nn.Parameter(
            torch.zeros(EXPERTS, *shape, dtype=torch.uint8), requires_grad=False
        )
        weight.is_shuffled = True
        layer.register_parameter(name, weight)
    return layer


@pytest.mark.parametrize("served", [True, False])
def test_only_a_deployment_that_may_run_the_step_keeps_the_layout(monkeypatch, served):
    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    monkeypatch.setattr(gfx1250, "get_current_atom_config", lambda: None)
    monkeypatch.setattr(gfx1250, "refusal", lambda c: None if served else "TP 2")
    method = moe.Mxfp4MoEMethod.__new__(moe.Mxfp4MoEMethod)
    experts = SimpleNamespace(quant_method=method)
    gfx1250.keep_expert_layout([SimpleNamespace(ffn=SimpleNamespace(experts=experts))])
    assert method.keeps_shuffled_layout is served


def test_the_kept_layout_is_never_re_laid(monkeypatch):
    """Whatever aiter entry the method shuffles with, no relayout is allowed."""
    allowed = []

    def shuffle_pair(weight, scale, *args, allow_relayout=True, **kwargs):
        allowed.append(allow_relayout)
        return weight, scale

    monkeypatch.setattr(moe, "moe_shuffle_weight_scale", shuffle_pair, raising=False)
    monkeypatch.setattr(moe, "moe_shuffle_weight", lambda w, **k: w.data)
    monkeypatch.setattr(moe, "moe_shuffle_scale", lambda s, *a, **k: s)
    monkeypatch.setattr(
        moe, "get_current_atom_config", lambda: SimpleNamespace(eplb_enable=False)
    )
    layer = make_experts()
    layer.w13_bias = layer.w2_bias = None
    method = moe.Mxfp4MoEMethod.__new__(moe.Mxfp4MoEMethod)
    vars(method).update(
        is_gfx1250=True,
        use_triton=False,
        use_triton_ep=False,
        use_triton_decode=False,
        is_guinterleave=True,
        num_experts=EXPERTS,
        keeps_shuffled_layout=True,
    )
    method._process_weight_layout_after_loading(layer)
    assert not any(allowed)


@pytest.mark.parametrize("name", ["w13_weight", "w2_weight"])
def test_placed_experts_are_refused(monkeypatch, name):
    layer = make_experts()
    placed = getattr(layer, name)
    module = ModuleType("aiter.ops.flydsl.iod_locality")
    module.is_placed = lambda weight: weight is placed
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(MonoUnsupported, match="IOD-placed"):
        planes.routed_experts(layer)


def test_shuffled_experts_are_read_in_place(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.iod_locality", None)
    layer = make_experts()
    read = planes.routed_experts(layer)
    assert read["mw13"].data_ptr() == layer.w13_weight.data_ptr()
