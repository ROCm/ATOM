# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 producers that fuse an E8M0 consumer's activation quant: the dispatch
and the model wiring, on CPU with AITER stubbed."""

import ast
import sys
import types
from pathlib import Path

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]

with atom_under_stubs() as load:
    gate_quant = load("atom.model_ops.triton_fused_sigmoid_mul_quant")
    quantization = load("atom.model_ops.blockscale_kernels.quantization")
    activations = load("atom.model_ops.kimi_k3.activations")


def _method(cls_name, name):
    tree = ast.parse(
        (ROOT / "atom/models/kimi_k3/model.py").read_text(encoding="utf-8")
    )
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    return next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _calls(node, name):
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and name in (getattr(n.func, "id", None), getattr(n.func, "attr", None))
    ]


def _is_self_attr(node, attr):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _assigned_from(fn, attr, callee):
    """Whether ``fn`` sets ``self.<attr>`` from a call to ``callee``."""
    return any(
        isinstance(n, ast.Assign)
        and any(_is_self_attr(t, attr) for t in n.targets)
        and _calls(n.value, callee)
        for n in ast.walk(fn)
    )


def _keyword(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


@pytest.mark.parametrize("transpose_scale", [True, False])
@pytest.mark.parametrize("e8m0_scale", [True, False])
def test_out_gate_per_1x128_quant_follows_the_e8m0_switch(
    monkeypatch, e8m0_scale, transpose_scale
):
    calls = []
    monkeypatch.setattr(
        gate_quant,
        "sigmoid_mul_fp8_e8m0_group_quant",
        lambda attn, gate, transpose: calls.append(("e8m0", transpose)),
    )
    monkeypatch.setattr(
        gate_quant,
        "fused_sigmoid_mul_fp8_quant",
        lambda attn, gate, **kw: calls.append(("fp32", kw["transpose_scale"])),
    )
    x = torch.zeros(4, 256)
    gate_quant.fused_sigmoid_mul_maybe_quant(
        x,
        x,
        quant=True,
        quant_type_value=gate_quant.QuantType.per_1x128.value,
        transpose_scale=transpose_scale,
        e8m0_scale=e8m0_scale,
    )
    assert calls == [("e8m0" if e8m0_scale else "fp32", transpose_scale)]


def test_mla_out_gate_gets_the_o_proj_e8m0_switch():
    assert _assigned_from(
        _method("KimiFullAttention", "__init__"),
        "o_proj_e8m0_scale",
        "_is_e8m0_blockscale",
    )
    (call,) = _calls(
        _method("KimiFullAttention", "_gate"), "fused_sigmoid_mul_maybe_quant"
    )
    assert _is_self_attr(_keyword(call, "e8m0_scale"), "o_proj_e8m0_scale")


# GPU_ARCHS names gfx1250 last, which get_gfx() would follow: the live GPU decides
@pytest.mark.parametrize("live, saturates", [("gfx950", True), ("gfx1250", False)])
def test_inf_as_nan_follows_the_live_gpu_not_gpu_archs(monkeypatch, live, saturates):
    monkeypatch.setenv("GPU_ARCHS", "gfx950;gfx1250")
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: live
    chip_info.get_gfx = lambda: "gfx1250"
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    quantization.fp8_cast_saturates_inf.cache_clear()
    try:
        assert quantization.fp8_cast_saturates_inf() is saturates
    finally:
        quantization.fp8_cast_saturates_inf.cache_clear()


class _LaunchRecorder:
    """A Triton kernel stand-in: ``kernel[grid](...)`` records the keywords."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(kwargs)


@pytest.mark.parametrize("saturates", [True, False])
@pytest.mark.parametrize("e8m0_scale", [True, False])
def test_out_gate_launch_passes_inf_as_nan(monkeypatch, e8m0_scale, saturates):
    kernel = _LaunchRecorder()
    monkeypatch.setattr(
        gate_quant, "_fused_sigmoid_mul_fp8_group_quant_tiled_kernel", kernel
    )
    monkeypatch.setattr(gate_quant, "fp8_cast_saturates_inf", lambda: saturates)
    x = torch.zeros(8, 256, dtype=torch.bfloat16)
    gate_quant.fused_sigmoid_mul_fp8_quant_tiled(
        x, x, transpose_scale=True, block_n=256, e8m0_scale=e8m0_scale
    )
    (launch,) = kernel.launches
    assert launch["INF_AS_NAN"] == (e8m0_scale and saturates)


@pytest.mark.parametrize("preshuffle", ["1", "0"])
@pytest.mark.parametrize("e8m0_scale", [True, False])
def test_situ_quant_follows_the_e8m0_switch(monkeypatch, e8m0_scale, preshuffle):
    # down_proj reads a column-major scale on the preshuffled GEMM, as linear.py
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", preshuffle)
    calls = []
    monkeypatch.setattr(
        activations,
        "situ_and_mul_fp8_e8m0_quant",
        lambda x, beta, linear_beta, transpose: calls.append(("e8m0", transpose)),
    )
    monkeypatch.setattr(
        activations,
        "situ_and_mul_quant",
        lambda x, beta, linear_beta: calls.append(("per_token", None)),
    )
    activations.situ_and_mul_maybe_quant(
        torch.zeros(4, 256), 4.0, 25.0, quant=True, e8m0_scale=e8m0_scale
    )
    expected = ("e8m0", preshuffle == "1") if e8m0_scale else ("per_token", None)
    assert calls == [expected]


# e8m0_scale without quant (down_proj not FP8): the bf16 activation, no quant
def test_situ_without_quant_ignores_the_e8m0_switch(monkeypatch):
    calls = []
    for name in ("situ_and_mul_fp8_e8m0_quant", "situ_and_mul_quant"):
        monkeypatch.setattr(activations, name, lambda *a, n=name: calls.append(n))
    monkeypatch.setattr(activations, "situ_and_mul", lambda *a: calls.append("bf16"))
    activations.situ_and_mul_maybe_quant(
        torch.zeros(4, 256), 4.0, 25.0, quant=False, e8m0_scale=True
    )
    assert calls == ["bf16"]


def test_mlp_activation_gets_the_down_proj_e8m0_switch():
    init = _method("KimiMLP", "__init__")
    (act,) = _calls(init, "SituAndMul")
    switch = _keyword(act, "e8m0_scale")
    assert isinstance(switch, ast.Name)
    assert any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == switch.id for t in n.targets)
        and _calls(n.value, "_is_e8m0_blockscale")
        for n in ast.walk(init)
    )
    # KimiMLP fuses for an E8M0 down_proj too, not only for per-token FP8
    fuse = next(
        n.value
        for n in ast.walk(init)
        if isinstance(n, ast.Assign)
        and any(_is_self_attr(t, "_fuse_act_quant") for t in n.targets)
    )
    assert switch.id in {n.id for n in ast.walk(fuse) if isinstance(n, ast.Name)}
    # an E8M0 down_proj fuses with or without linear_beta
    sets = {
        t.attr: n.value
        for n in ast.walk(_method("SituAndMul", "__init__"))
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Attribute)
    }
    names = {n.id for n in ast.walk(sets["fused_quant"]) if isinstance(n, ast.Name)}
    assert "e8m0_scale" in names
    assert isinstance(sets["e8m0_scale"], ast.Name)
    assert sets["e8m0_scale"].id == "e8m0_scale"
    (call,) = _calls(_method("SituAndMul", "forward"), "situ_and_mul_maybe_quant")
    assert _is_self_attr(_keyword(call, "e8m0_scale"), "e8m0_scale")
    assert _is_self_attr(_keyword(call, "quant"), "fused_quant")


@pytest.mark.parametrize("saturates", [True, False])
def test_situ_launch_passes_inf_as_nan(monkeypatch, saturates):
    kernel = _LaunchRecorder()
    monkeypatch.setattr(activations, "_situ_and_mul_e8m0_kernel", kernel)
    monkeypatch.setattr(activations, "fp8_cast_saturates_inf", lambda: saturates)
    monkeypatch.setattr(
        activations,
        "triton",
        types.SimpleNamespace(
            cdiv=lambda a, b: -(-a // b),
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )
    activations.situ_and_mul_fp8_e8m0_quant(torch.zeros(4, 512), 4.0, 25.0, True)
    (launch,) = kernel.launches
    assert launch["INF_AS_NAN"] is saturates
