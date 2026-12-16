# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_H3_FUSED_ELEMENTWISE: the gated residual goes to aiter's
fused_indexed_gated_residual with the eager rounding point, the DiT block
dispatches to it, and a kernel that cannot be imported keeps its op unfused
with a warning instead of falling back silently."""

import importlib
import logging
import sys
import types

import pytest
import torch

from atom.diffusion.models.minimax_h3 import dit, fused

SWITCH = "ATOM_H3_FUSED_ELEMENTWISE"
AITER_OP = "aiter.ops.triton.fusions.fused_indexed_gated_residual"
BF16 = torch.bfloat16


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def warnings_logged():
    handler = _Warnings()
    log = logging.getLogger(fused.__name__)
    log.addHandler(handler)
    yield handler.messages
    log.removeHandler(handler)


@pytest.fixture
def load_fused():
    """Re-import fused.py under a given switch and import outcome; restore it after."""
    mp = pytest.MonkeyPatch()

    def load(enabled, gated_residual=None, triton_importable=False):
        mp.setenv(SWITCH, "1" if enabled else "0")
        if gated_residual is None:
            mp.setitem(sys.modules, AITER_OP, None)
        else:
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
            parent.fused_indexed_gated_residual = gated_residual
        if not triton_importable:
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


def test_unimportable_gated_residual_warns_once_and_stays_eager(
    load_fused, warnings_logged
):
    mod = load_fused(True, None)
    assert not mod.gated_residual_available()
    x, gate, other, idx = _operands()
    for _ in range(3):
        out = dit._modulate_gate(x, gate, other, idx, dtype=BF16)
    assert torch.equal(out, (x + gate.index_select(0, idx) * other).to(BF16))
    hits = [m for m in warnings_logged if "fused_indexed_gated_residual" in m]
    assert len(hits) == 1 and SWITCH in hits[0]


def test_unimportable_triton_warns_and_keeps_silu_mul_eager(
    load_fused, warnings_logged
):
    mod = load_fused(True, _RecordingGatedResidual())
    assert mod.gated_residual_available() and not mod.silu_mul_available()
    hidden = torch.randn(4, 16, generator=torch.Generator().manual_seed(3)).to(BF16)
    gate, up = hidden.chunk(2, dim=-1)
    assert torch.equal(dit._silu_mul(hidden), torch.nn.functional.silu(gate) * up)
    assert [m for m in warnings_logged if "Triton" in m and SWITCH in m]


def test_switch_off_loads_neither_kernel_and_warns_nothing(load_fused, warnings_logged):
    # aiter's op is importable and Triton is not: an import attempt of either would show.
    mod = load_fused(False, _RecordingGatedResidual())
    assert not mod.gated_residual_available() and not mod.silu_mul_available()
    assert warnings_logged == []
