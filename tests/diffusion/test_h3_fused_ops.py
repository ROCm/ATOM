# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_H3_FUSED_ELEMENTWISE: the gated residual goes to aiter's
fused_indexed_gated_residual with the eager rounding point and the DiT block
dispatches to it; with the switch on, a missing Triton or aiter op fails the
import with an error naming the switch; with it off, neither is imported."""

import importlib
import sys
import types

import pytest
import torch

from atom.diffusion.models.minimax_h3 import dit, fused

SWITCH = "ATOM_H3_FUSED_ELEMENTWISE"
AITER_OP = "aiter.ops.triton.fusions.fused_indexed_gated_residual"
BF16 = torch.bfloat16


def _fake_triton(mp):
    """Enough of triton for fused.py to define its kernel; nothing launches it here."""
    triton = types.ModuleType("triton")
    language = types.ModuleType("triton.language")
    language.constexpr = int
    triton.language = language
    triton.jit = lambda fn: fn
    mp.setitem(sys.modules, "triton", triton)
    mp.setitem(sys.modules, "triton.language", language)


def _fake_aiter_op(mp, op):
    parent = None
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.triton",
        "aiter.ops.triton.fusions",
        AITER_OP,
    ):
        module = types.ModuleType(name)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[1], module)
        mp.setitem(sys.modules, name, module)
        parent = module
    parent.fused_indexed_gated_residual = op


@pytest.fixture
def load_fused():
    """Re-import fused.py under a given switch and import outcome; restore it after."""
    mp = pytest.MonkeyPatch()

    def load(enabled, gated_residual=None, triton=True):
        mp.setenv(SWITCH, "1" if enabled else "0")
        if gated_residual is None:
            mp.setitem(sys.modules, AITER_OP, None)
        else:
            _fake_aiter_op(mp, gated_residual)
        if triton:
            _fake_triton(mp)
        else:
            mp.setitem(sys.modules, "triton", None)
            mp.setitem(sys.modules, "triton.language", None)
        module = importlib.reload(fused)
        mp.setattr(module, "enabled_for", lambda t: enabled)
        return module

    yield load
    mp.undo()
    importlib.reload(fused)


class _RecordingGatedResidual:
    """Stand-in for aiter's op: records the call, computes the eager expression."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        gate = kwargs["gate"].index_select(0, kwargs["indices"])
        return (kwargs["residual"] + gate * kwargs["x"]).to(BF16)


def _operands(t=6, h=8, rows=3):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(t, h, generator=g).to(BF16)
    other = torch.randn(t, h, generator=g).to(BF16)
    table = torch.randn(rows, 6 * h, generator=g).to(BF16)
    gate = table.chunk(6, dim=-1)[2]  # a row-strided view, as the DiT block passes it
    idx = torch.tensor([0, 0, 1, 2, 2, 1])
    return x, gate, other, idx


def test_gated_residual_calls_aiter_with_the_eager_rounding_point(load_fused):
    op = _RecordingGatedResidual()
    mod = load_fused(True, op)
    x, gate, other, idx = _operands()
    out = mod.modulate_gate(x, gate, other, idx)
    (call,) = op.calls
    assert call["residual"] is x and call["x"] is other and call["gate"] is gate
    assert torch.equal(call["indices"], idx) and call["indices"].is_contiguous()
    assert call["round_intermediate"] is True
    assert torch.equal(out, (x + gate.index_select(0, idx) * other).to(BF16))


def test_dit_block_dispatches_the_gated_residual_to_aiter(load_fused):
    op = _RecordingGatedResidual()
    load_fused(True, op)
    x, gate, other, idx = _operands()
    out = dit._modulate_gate(x, gate, other, idx, dtype=BF16)
    assert len(op.calls) == 1
    assert torch.equal(out, (x + gate.index_select(0, idx) * other).to(BF16))


def test_switch_on_without_the_aiter_op_fails_the_import(load_fused):
    with pytest.raises(
        ImportError, match=f"{SWITCH}=1 needs Triton and aiter's"
    ) as info:
        load_fused(True, None)
    assert "fused_indexed_gated_residual" in str(info.value)
    assert isinstance(info.value.__cause__, ImportError)


def test_switch_on_without_triton_fails_the_import(load_fused):
    with pytest.raises(ImportError, match=f"{SWITCH}=1 needs Triton") as info:
        load_fused(True, _RecordingGatedResidual(), triton=False)
    assert "triton" in str(info.value.__cause__)


def test_switch_off_imports_neither_and_stays_eager(load_fused):
    # Neither aiter's op nor Triton can be imported: loading succeeds only if neither is tried.
    load_fused(False, None, triton=False)
    x, gate, other, idx = _operands()
    out = dit._modulate_gate(x, gate, other, idx, dtype=BF16)
    assert torch.equal(out, (x + gate.index_select(0, idx) * other).to(BF16))
    hidden = torch.randn(4, 16, generator=torch.Generator().manual_seed(3)).to(BF16)
    g, up = hidden.chunk(2, dim=-1)
    assert torch.equal(dit._silu_mul(hidden), torch.nn.functional.silu(g) * up)
