# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for the merged router + pre_expert_proj path."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn


@pytest.fixture(scope="module")
def stack():
    with atom_without_aiter() as load:
        yield {
            "model": load("atom.models.muse_spark.model"),
            "moe_prep": load("atom.models.muse_spark.moe_prep"),
            "g1_router": load("atom.models.muse_spark.g1_router"),
            "g1_route_kernel": load("atom.models.muse_spark.g1_route_kernel"),
            "math_ops": load("atom.models.muse_spark.math_ops"),
        }


@pytest.fixture()
def prep_state(stack):
    prep = stack["moe_prep"]
    saved = dict(prep._STATE)
    try:
        yield prep._STATE
    finally:
        prep._STATE.clear()
        prep._STATE.update(saved)


def _fake_pre(model_mod, value, *, bias=None, quant_type=None, expert_dim=4096):
    quant_type = model_mod.QuantType.No if quant_type is None else quant_type
    return SimpleNamespace(
        weight=nn.Parameter(value),
        bias=bias,
        quant_type=quant_type,
    )


def test_merged_weight_hook_builds_views_and_runs_after_router(stack):
    model_mod = stack["model"]
    pre_val = torch.full((4096, 8192), 1.5, dtype=torch.bfloat16)
    router_val = torch.full((512, 8192), -2.5, dtype=torch.bfloat16)
    pre = _fake_pre(model_mod, pre_val)
    gate = SimpleNamespace(g1_w2=router_val.clone())
    hook = model_mod._MergedRouterPreproj(lambda: (pre, gate, 4096))
    hook.process_weights_after_loading()
    merged = hook.merged_weight
    assert tuple(merged.shape) == (4608, 8192) and merged.dtype is torch.bfloat16
    assert merged.is_contiguous() and pre.weight.data_ptr() == merged.data_ptr()
    assert gate.g1_w2.data_ptr() == merged[4096:].data_ptr()
    assert torch.equal(merged[:4096], pre_val) and torch.equal(
        merged[4096:], router_val
    )
    assert tuple(pre.weight.shape) == (4096, 8192) and tuple(gate.g1_w2.shape) == (
        512,
        8192,
    )
    assert not hasattr(model_mod.MuseSparkMoE, "post_load")
    # The router keeps main's own post-load hook; the merge is a later child hook.
    assert callable(model_mod.MuseRouter.process_weights_after_loading)
    assert not hasattr(model_mod.MuseSparkMoE, "process_weights_after_loading")
    assert isinstance(model_mod.MuseSparkMoE.router_preproj_weight, property)


def test_merge_rejects_layers_outside_the_merged_layout(stack):
    model_mod = stack["model"]
    merge = model_mod._merged_router_preproj_weight
    pre_val = torch.full((4096, 8192), 1.5, dtype=torch.bfloat16)
    router_val = torch.full((512, 8192), -2.5, dtype=torch.bfloat16)

    def eval_merge(pre, w2):
        gate = SimpleNamespace(g1_w2=w2)
        before = (
            pre.weight.data_ptr() if pre is not None else None,
            w2.data_ptr() if w2 is not None else None,
        )
        merged = merge(pre, gate, 4096)
        assert merged is None
        assert pre.weight.data_ptr() == before[0]
        if w2 is not None:
            assert gate.g1_w2.data_ptr() == before[1]

    eval_merge(_fake_pre(model_mod, pre_val.clone()), None)
    eval_merge(
        _fake_pre(model_mod, pre_val.clone(), bias=torch.zeros(4096)), router_val
    )
    eval_merge(
        _fake_pre(
            model_mod,
            pre_val.clone(),
            quant_type=SimpleNamespace(value=1),
        ),
        router_val,
    )
    eval_merge(_fake_pre(model_mod, pre_val.float()), router_val)
    eval_merge(_fake_pre(model_mod, pre_val.clone()), router_val[:256])
    eval_merge(_fake_pre(model_mod, pre_val[:2048].clone()), router_val)


def _merged_weights():
    pre_weight = torch.full((4096, 8192), 1.0, dtype=torch.bfloat16)
    router_w2 = torch.full((512, 8192), 2.0, dtype=torch.bfloat16)
    merged_weight = torch.cat((pre_weight, router_w2), dim=0)
    return merged_weight, pre_weight, router_w2


@pytest.mark.parametrize("rows", [129, 384])
def test_merged_route_op_dispatches_129_to_384(stack, prep_state, monkeypatch, rows):
    prep, g1_router = stack["moe_prep"], stack["g1_router"]
    assert (prep.MERGED_MIN_ROWS, prep.MERGED_MAX_ROWS) == (129, 384)
    layer = "unit_layer_small"
    prep_state.update({"merged_ok": True, "max_rows": 512, layer: 0})
    x = torch.empty((rows, 8192), dtype=torch.bfloat16)
    merged_weight, pre_weight, router_w2 = _merged_weights()
    w32 = torch.empty((256, 8192), dtype=torch.float32)
    bias = torch.zeros(256, dtype=torch.float32)
    norm_w = torch.zeros(4096, dtype=torch.bfloat16)
    seen = {}
    merged_out = torch.zeros((rows, prep.MERGED_COLS), dtype=torch.float32)
    weights = torch.ones((rows, 8), dtype=torch.float32)
    ids = torch.zeros((rows, 8), dtype=torch.int32)
    y_out = torch.zeros((rows * prep.TOPK, 4096), dtype=torch.bfloat16)

    def fake_gemm(a, b):
        seen["gemm"] = (a, b)
        return merged_out

    def fake_route(a, b):
        seen["route"] = (a, b)
        return weights, ids

    def fake_prep(*a, **k):
        seen["prep"] = a
        return (None,) * 7

    def fake_experts(ex, *a):
        seen["experts"] = a
        return y_out

    monkeypatch.setattr(prep, "router_preproj_gemm", fake_gemm)
    monkeypatch.setattr(g1_router, "route_merged", fake_route)
    monkeypatch.setattr(prep, "moe_prep_fp32", fake_prep)
    monkeypatch.setattr(prep, "_experts_from_prep", fake_experts)
    import atom.config as atom_config

    monkeypatch.setattr(
        atom_config,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={layer: object()})
        ),
    )
    out = prep.moe_experts_route_merged(
        x, merged_weight, pre_weight, router_w2, w32, bias, norm_w, 1e-6, layer
    )
    assert out[0] is y_out and out[1] is weights and out[2] is ids
    assert seen["gemm"] == (x, merged_weight)
    assert seen["route"][0] is merged_out and seen["route"][1] is bias
    assert seen["prep"] == (merged_out, norm_w, 1e-6, ids, 0)
    assert seen["experts"][7] is ids and seen["experts"][8] == prep.sort_block(rows)


def _fallback_case(stack, prep_state, monkeypatch, *, rows=129, x=None, mutate=None):
    prep = stack["moe_prep"]
    layer = "unit_layer_gate"
    state = {"merged_ok": True, "max_rows": 512, layer: 0}
    if mutate is not None:
        mutate(state)
    prep_state.update(state)
    merged_weight, pre_weight, router_w2 = _merged_weights()
    w32 = torch.empty((256, 8192), dtype=torch.float32)
    bias = torch.zeros(256, dtype=torch.float32)
    norm_w = torch.zeros(4096, dtype=torch.bfloat16)
    seen = {}
    if x is None:
        x = torch.empty((rows, 8192), dtype=torch.bfloat16)
    h_out = torch.zeros((x.shape[0], 4096), dtype=torch.bfloat16)
    sentinel = (h_out, "weights", "ids")

    def forbidden(*a, **k):
        raise AssertionError("merged path must not run when a gate conjunct fails")

    monkeypatch.setattr(prep, "router_preproj_gemm", forbidden)
    monkeypatch.setattr(prep, "moe_prep_fp32", forbidden)
    monkeypatch.setattr(
        prep, "_experts_route_impl", lambda *a: seen.update(route=a) or sentinel
    )
    tuned = types.ModuleType("aiter.tuned_gemm")
    tuned.tgemm = SimpleNamespace(
        mm=lambda a, w, b, otype=None: seen.update(mm=(a, w, b, otype)) or h_out
    )
    monkeypatch.setitem(sys.modules, "aiter.tuned_gemm", tuned)
    out = prep.moe_experts_route_merged(
        x, merged_weight, pre_weight, router_w2, w32, bias, norm_w, 1e-6, layer
    )
    assert out is sentinel
    a, w, b, otype = seen["mm"]
    assert a is x and b is None and otype is torch.bfloat16
    assert w is pre_weight  # the layer's own view, never a re-slice of merged_weight
    rw = seen["route"][2]
    assert rw is router_w2 and seen["route"][0] is x and seen["route"][1] is h_out
    return seen


@pytest.mark.parametrize(
    "case",
    [
        "merged_ok_false",
        "rows_below_min",
        "rows_above_max",
        "served_max_rows_cap",
        "layer_not_registered",
        "x_dtype",
        "x_noncontiguous",
        "x_shape",
    ],
)
def test_each_merged_gate_conjunct_falls_back_independently(
    stack, prep_state, monkeypatch, case
):
    kwargs = {}
    if case == "merged_ok_false":
        kwargs["mutate"] = lambda s: s.update({"merged_ok": False})
    elif case == "rows_below_min":
        kwargs["rows"] = 128
    elif case == "rows_above_max":
        kwargs["rows"] = 385
    elif case == "served_max_rows_cap":
        kwargs["rows"] = 257
        kwargs["mutate"] = lambda s: s.update({"max_rows": 256})
    elif case == "layer_not_registered":
        kwargs["mutate"] = lambda s: s.pop("unit_layer_gate")
    elif case == "x_dtype":
        kwargs["x"] = torch.empty((129, 8192), dtype=torch.float32)
    elif case == "x_noncontiguous":
        kwargs["x"] = (
            torch.empty((129, 8192), dtype=torch.bfloat16).t().contiguous().t()
        )
        assert not kwargs["x"].is_contiguous()
    elif case == "x_shape":
        kwargs["x"] = torch.empty((129, 4096), dtype=torch.bfloat16)
    seen = _fallback_case(stack, prep_state, monkeypatch, **kwargs)
    assert "mm" in seen and "route" in seen
