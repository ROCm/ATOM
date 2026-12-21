# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 producers that fuse an E8M0 consumer's activation quant: the dispatch
and the model wiring, on CPU with AITER stubbed."""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]

with atom_under_stubs() as load:
    gate_quant = load("atom.model_ops.triton_fused_sigmoid_mul_quant")
    quantization = load("atom.model_ops.blockscale_kernels.quantization")
    activations = load("atom.model_ops.kimi_k3.activations")
    kimi = load("atom.models.kimi_k3.model")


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


@pytest.mark.parametrize("transpose_scale", [True, False])
@pytest.mark.parametrize("e8m0_scale", [True, False])
def test_situ_quant_follows_the_e8m0_switch(monkeypatch, e8m0_scale, transpose_scale):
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
        torch.zeros(4, 256),
        4.0,
        25.0,
        quant=True,
        e8m0_scale=e8m0_scale,
        transpose_scale=transpose_scale,
    )
    expected = ("e8m0", transpose_scale) if e8m0_scale else ("per_token", None)
    assert calls == [expected]


# SituAndMul fuses down_proj's quant: E8M0 with or without linear_beta, per-token
# only with it (aiter's kernel applies the tanh); the E8M0 scale is column-major
# for a preshuffled down_proj, as linear.py reads it
@pytest.mark.parametrize("preshuffle", [True, False])
@pytest.mark.parametrize("linear_beta", [None, 25.0])
@pytest.mark.parametrize("e8m0_scale", [True, False])
@pytest.mark.parametrize("fused_quant", [True, False])
def test_situ_and_mul_fused_quant_truth_table(
    monkeypatch, fused_quant, e8m0_scale, linear_beta, preshuffle
):
    monkeypatch.setattr(
        kimi,
        "envs",
        types.SimpleNamespace(ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=preshuffle),
    )
    act = kimi.SituAndMul(4.0, linear_beta, fused_quant, e8m0_scale)
    assert act.fused_quant == (fused_quant and (e8m0_scale or linear_beta is not None))
    assert act.e8m0_scale == e8m0_scale
    assert act.transpose_scale == (e8m0_scale and preshuffle)
    calls = []
    # forward imports it from the package at call time
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.kimi_k3",
        types.SimpleNamespace(
            situ_and_mul_maybe_quant=lambda x, b, lb, **kw: calls.append(kw)
            or (x, None)
        ),
    )
    act(torch.zeros(2, 256))
    assert calls == [
        {
            "quant": act.fused_quant,
            "e8m0_scale": e8m0_scale,
            "transpose_scale": act.transpose_scale,
        }
    ]


class _Linear(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


# KimiMLP fuses SiTUv2 + down_proj's quant for an FP8 down_proj that is per-token
# or per-1x128 E8M0, and leaves a per-1x128 FP32 or BF16 one to quantize itself
@pytest.mark.parametrize(
    "down, fused, e8m0",
    [
        ("per_1x128_e8m0", True, True),
        ("per_1x128_fp32", False, False),
        ("per_token", True, False),
        ("bf16", False, False),
    ],
)
def test_kimi_mlp_fuses_for_its_down_proj(monkeypatch, down, fused, e8m0):
    QuantType, dtypes = kimi.QuantType, kimi.dtypes
    scheme = {
        "per_1x128_e8m0": (QuantType.per_1x128, dtypes.fp8),
        "per_1x128_fp32": (QuantType.per_1x128, dtypes.fp8),
        "per_token": (QuantType.per_Token, dtypes.fp8),
        "bf16": (QuantType.No, torch.bfloat16),
    }[down]
    for name in ("MergedColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(kimi, name, _Linear)
    monkeypatch.setattr(kimi, "mxfp4_k_pad_align", lambda *a: None)
    monkeypatch.setattr(kimi, "effective_layer_quant", lambda qc, prefix: scheme)
    quant_config = types.SimpleNamespace(blockscale_e8m0_scale=down == "per_1x128_e8m0")
    config = types.SimpleNamespace(
        hidden_size=256,
        intermediate_size=512,
        hidden_act="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    mlp = kimi.KimiMLP(config, quant_config=quant_config, prefix="mlp")
    assert mlp.act_fn.fused_quant is fused
    assert mlp.act_fn.e8m0_scale is e8m0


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
    activations.situ_and_mul_fp8_e8m0_quant(torch.zeros(4, 512), 4.0, 25.0, True)
    (launch,) = kernel.launches
    assert launch["INF_AS_NAN"] is saturates


# decode on gfx1250 takes the Gluon kernel; prefill, and decode elsewhere (no
# Gluon module), the bf16 norm then o_proj's own quant
@pytest.mark.parametrize("transpose_scale", [True, False])
@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("gfx1250", [True, False])
def test_kda_o_norm_e8m0_takes_gluon_in_decode_else_norm_then_quant(
    monkeypatch, is_prefill, transpose_scale, gfx1250
):
    calls = []
    x, gate, weight = torch.zeros(2, 3, 128), torch.zeros(2, 3, 128), torch.ones(128)

    def gluon_norm(x_, w, g, eps, dtype, transpose):
        assert x_ is x and w is weight and g is gate
        assert eps == 1e-6 and dtype == activations.dtypes.fp8
        calls.append(("gluon", transpose))

    gluon = SimpleNamespace(rmsnorm_gated_e8m0=gluon_norm)
    monkeypatch.setattr(
        activations, "_onorm_gluon_module", lambda: gluon if gfx1250 else None
    )
    norm = activations.rmsnorm_gated

    # the unfused fallback: the bf16 norm (prefill's multirow kernel kept), then
    # o_proj's own quant of its [tokens, heads * 128] input
    def bf16_norm(x_, w, g, eps, is_prefill=False):
        assert x_ is x and w is weight and g is gate and eps == 1e-6
        assert is_prefill == prefill
        return torch.zeros(2, 3, 128)

    def quant(y, dtype, transpose):
        assert tuple(y.shape) == (2, 3 * 128) and dtype == activations.dtypes.fp8
        calls.append(("quant", transpose))

    prefill = is_prefill
    monkeypatch.setattr(activations, "rmsnorm_gated", bf16_norm)
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.linear",
        SimpleNamespace(per_1x128_e8m0_quant=quant),
    )
    norm(
        x,
        weight,
        gate,
        1e-6,
        quant_type=activations.QuantType.per_1x128,
        quant_dtype=activations.dtypes.fp8,
        is_prefill=is_prefill,
        e8m0_scale=True,
        transpose_scale=transpose_scale,
    )
    took = "gluon" if gfx1250 and not is_prefill else "quant"
    assert calls == [(took, transpose_scale)]


def test_kda_o_norm_gets_the_o_proj_e8m0_switch():
    init = _method("KimiKDAAttention", "__init__")
    (norm,) = _calls(init, "KimiRMSNormGated")
    switch = _keyword(norm, "e8m0_scale")
    assert isinstance(switch, ast.Name)
    assert any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == switch.id for t in n.targets)
        and _calls(n.value, "_is_e8m0_blockscale")
        for n in ast.walk(init)
    )
    sets = {
        t.attr: n.value
        for n in ast.walk(_method("KimiRMSNormGated", "__init__"))
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Attribute)
    }
    assert isinstance(sets["e8m0_scale"], ast.Name)
    assert sets["e8m0_scale"].id == "e8m0_scale"
    (call,) = _calls(_method("KimiRMSNormGated", "forward"), "rmsnorm_gated")
    assert _is_self_attr(_keyword(call, "e8m0_scale"), "e8m0_scale")


@pytest.mark.parametrize("live, takes_gluon", [("gfx950", False), ("gfx1250", True)])
def test_kda_o_norm_gluon_follows_the_live_gpu(monkeypatch, live, takes_gluon):
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: live
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    package = types.ModuleType("atom.model_ops.kimi_k3")
    package.rmsnorm_gated_gluon = gluon = object()
    monkeypatch.setitem(sys.modules, "atom.model_ops.kimi_k3", package)
    activations._onorm_gluon_module.cache_clear()
    try:
        assert activations._onorm_gluon_module() is (gluon if takes_gluon else None)
    finally:
        activations._onorm_gluon_module.cache_clear()


def test_kda_o_norm_fuses_for_an_e8m0_o_proj_with_128_wide_heads():
    init = _method("KimiKDAAttention", "__init__")
    assigned = {
        t.id: n.value
        for n in ast.walk(init)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    # o_e8m0: an E8M0 o_proj, and a head is one 128-wide quant group
    o_e8m0 = assigned["o_e8m0"]
    assert _calls(o_e8m0, "_is_e8m0_blockscale")
    assert any(
        isinstance(n, ast.Compare)
        and _is_self_attr(n.left, "head_dim")
        and isinstance(n.ops[0], ast.Eq)
        and getattr(n.comparators[0], "value", None) == 128
        for n in ast.walk(o_e8m0)
    )
    # the norm fuses for it, beside per-token FP8
    fuses = assigned["o_norm_fuses_quant"]
    assert any(
        isinstance(n, ast.BoolOp)
        and isinstance(n.op, ast.Or)
        and any(isinstance(v, ast.Name) and v.id == "o_e8m0" for v in n.values)
        for n in ast.walk(fuses)
    )
    (norm,) = _calls(init, "KimiRMSNormGated")
    for kw in ("quant_type", "quant_dtype"):
        test = _keyword(norm, kw)
        assert isinstance(test, ast.IfExp)
        assert isinstance(test.test, ast.Name)
        assert test.test.id == "o_norm_fuses_quant"


# plugin mode: another import's QuantType member, equal only by value
def test_kda_o_norm_per_token_dispatches_a_foreign_quant_type_by_value(monkeypatch):
    calls = []
    monkeypatch.setattr(
        activations,
        "_rmsnorm_gated_per_token_quant",
        lambda x, w, g, eps, dtype: calls.append("per_token"),
    )
    foreign = SimpleNamespace(value=activations.QuantType.per_Token.value)
    assert foreign != activations.QuantType.per_Token
    x = torch.zeros(2, 3, 128)
    activations.rmsnorm_gated(
        x,
        torch.ones(128),
        x,
        1e-6,
        quant_type=foreign,
        quant_dtype=activations.dtypes.fp8,
    )
    assert calls == ["per_token"]


def test_kda_o_norm_e8m0_dispatches_a_foreign_quant_type_by_value(monkeypatch):
    calls = []
    x, gate, weight = torch.zeros(2, 3, 128), torch.zeros(2, 3, 128), torch.ones(128)

    def gluon_norm(x_, w, g, eps, dtype, transpose):
        assert x_ is x and w is weight and g is gate
        assert eps == 1e-6 and dtype == activations.dtypes.fp8
        calls.append("gluon")

    gluon = SimpleNamespace(rmsnorm_gated_e8m0=gluon_norm)
    monkeypatch.setattr(activations, "_onorm_gluon_module", lambda: gluon)
    foreign = SimpleNamespace(value=activations.QuantType.per_1x128.value)
    assert foreign != activations.QuantType.per_1x128
    activations.rmsnorm_gated(
        x,
        weight,
        gate,
        1e-6,
        quant_type=foreign,
        quant_dtype=activations.dtypes.fp8,
        e8m0_scale=True,
    )
    assert calls == ["gluon"]


# a 0-token step (a dummy run) on the unfused path: empty outputs, no launch
def test_kda_o_norm_e8m0_takes_zero_tokens(monkeypatch):
    monkeypatch.setattr(activations, "_onorm_gluon_module", lambda: None)
    x = torch.zeros(0, 3, 128)
    q, s = activations.rmsnorm_gated(
        x,
        torch.ones(128),
        x,
        1e-6,
        quant_type=activations.QuantType.per_1x128,
        quant_dtype=activations.dtypes.fp8,
        e8m0_scale=True,
    )
    assert tuple(q.shape) == (0, 3 * 128) and tuple(s.shape) == (0, 3)


# KimiRMSNormGated binds the E8M0 scale's layout at init (column-major for a
# preshuffled o_proj) and hands it to rmsnorm_gated
@pytest.mark.parametrize("preshuffle", [True, False])
@pytest.mark.parametrize("e8m0_scale", [True, False])
def test_kda_o_norm_binds_the_e8m0_scale_layout(monkeypatch, e8m0_scale, preshuffle):
    monkeypatch.setattr(
        kimi,
        "envs",
        types.SimpleNamespace(ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=preshuffle),
    )
    norm = kimi.KimiRMSNormGated(128, 1e-6, e8m0_scale=e8m0_scale)
    assert norm.transpose_scale == (e8m0_scale and preshuffle)
    calls = []
    # forward imports it from the package at call time
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.kimi_k3",
        types.SimpleNamespace(rmsnorm_gated=lambda *a, **kw: calls.append(kw)),
    )
    x = torch.zeros(2, 3, 128)
    norm(x, x)
    assert calls[0]["e8m0_scale"] == e8m0_scale
    assert calls[0]["transpose_scale"] == norm.transpose_scale


# per_1x128 FP8 without e8m0_scale (FP32 scales) is no fused scheme: it asserts,
# rather than writing E8M0 bytes, and launches nothing
def test_kda_o_norm_per_1x128_without_e8m0_asserts(monkeypatch):
    calls = []
    monkeypatch.setattr(
        activations, "_onorm_gluon_module", lambda: calls.append("gluon")
    )
    monkeypatch.setattr(
        activations,
        "_rmsnorm_gated_per_token_quant",
        lambda *a: calls.append("per_token"),
    )
    x = torch.zeros(2, 3, 128)
    with pytest.raises(AssertionError):
        activations.rmsnorm_gated(
            x,
            torch.ones(128),
            x,
            1e-6,
            quant_type=activations.QuantType.per_1x128,
            quant_dtype=activations.dtypes.fp8,
        )
    assert calls == []
