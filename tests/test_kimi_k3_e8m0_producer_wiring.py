# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 producers that fuse an E8M0 consumer's activation quant: the dispatch
and the model wiring, on CPU with AITER stubbed."""

import ast
from pathlib import Path

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]

with atom_under_stubs() as load:
    gate_quant = load("atom.model_ops.triton_fused_sigmoid_mul_quant")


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
        _method("KimiFullAttention", "_gated_core"), "fused_sigmoid_mul_maybe_quant"
    )
    assert _is_self_attr(_keyword(call, "e8m0_scale"), "o_proj_e8m0_scale")
