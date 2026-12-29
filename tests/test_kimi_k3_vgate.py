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


def _gates_in_op_fn(small, kv_role=None):
    path = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"
    fn = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "_gates_in_op"
    )
    fn.body = [b for b in fn.body if not isinstance(b, ast.ImportFrom)]
    ns = {
        "envs": SimpleNamespace(ATOM_K31_SMALL=small),
        "Config": object,
        "disaggregated_kv_role": lambda config: kv_role,
    }
    code = compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec")
    exec(code, ns)  # noqa: S102 - only the checked-in function body
    return ns["_gates_in_op"]


def test_vg_opaque_half_only_with_vg_and_an_indexer_layer():
    eager = SimpleNamespace(enforce_eager=True)
    assert not _gates_in_op_fn("q,v,situ,sort,nope")(eager, True, 1)
    assert not _gates_in_op_fn("")(SimpleNamespace(enforce_eager=False), True, 1)
    gates = _gates_in_op_fn("q, v,vg")
    assert gates(eager, True, 1)
    assert not gates(eager, False, 1)  # no indexer: not a DSA half
    assert not gates(eager, True, 2)


@pytest.mark.parametrize(
    "eager,kv_role", [(False, None), (True, "kv_consumer"), (False, "kv_producer")]
)
def test_vg_refused_on_decode_or_cuda_graphs(eager, kv_role):
    with pytest.raises(ValueError, match="prefill-only"):
        _gates_in_op_fn("vg", kv_role)(SimpleNamespace(enforce_eager=eager), True, 1)
