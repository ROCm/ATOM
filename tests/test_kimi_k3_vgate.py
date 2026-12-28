# SPDX-License-Identifier: MIT
"""KimiFullAttention._gated_core under the K3.1 hook vgate, on CPU: the gate is
computed before the attention, left to the V-up, and applied by sigmoid_mul
only when no V-up took it."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _gated_core(**names):
    path = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "KimiFullAttention"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_gated_core"
    )
    ns = dict(names, torch=torch)
    code = compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec")
    exec(code, ns)  # noqa: S102 - only the checked-in method body
    return ns["_gated_core"]


@pytest.mark.parametrize("taken", [True, False])
def test_vgate_gate_goes_to_the_v_up_or_to_sigmoid_mul(taken):
    gate = torch.randn(4, 6)
    attn_out = torch.randn(4, 6)
    impl = SimpleNamespace(k31_gate=None)

    def attn(q, kv, k_rope, positions, q_scale=None):
        assert impl.k31_gate is gate  # set before the attention runs
        if taken:
            impl.k31_gate = None
        return attn_out

    attn.impl = impl
    layer = SimpleNamespace(
        _mla_inputs=lambda p, h: ("x", None, "q", None, "kv", "k_rope"),
        g_proj=lambda x, s: gate,
        attn=attn,
        fuse_sigmoid_mul_quant=False,
        folds_launches=False,  # ATOM_DSA_FOLD off
        _gate=lambda *a: pytest.fail("the vgate path computes the gate itself"),
    )
    fn = _gated_core(
        _k31_kern=SimpleNamespace(vgate=True),
        sigmoid_mul=lambda a, g: ("sigmoid_mul", a, g),
    )
    out, scale = fn(layer, None, None)
    assert scale is None and impl.k31_gate is None
    assert out is attn_out if taken else out == ("sigmoid_mul", attn_out, gate)
