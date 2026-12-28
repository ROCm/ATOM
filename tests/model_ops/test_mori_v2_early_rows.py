# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a step tells MegaMoE's early row sends: the rows of every rank when they are
all equal, else nothing. A rank that decided otherwise would leave its peers waiting."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

CTL = "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl"


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.fused_moe.mori_v2_prepare_finalize")


@pytest.fixture
def ctl(monkeypatch):
    parts = CTL.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), ModuleType(parts[i - 1]))
    module = sys.modules[CTL]
    sys.modules[CTL.rpartition(".")[0]].s1f_ctl = module
    module.EA_STEP_ROWS_MAX = "as it was"
    return module


def _step(m, monkeypatch, rows):
    context = None if rows is None else SimpleNamespace(running_tokens_across_dp=rows)
    monkeypatch.setattr(
        m, "get_forward_context", lambda: SimpleNamespace(context=context)
    )
    return m.MoriV2ModularKernel._recv_bound(None, 1 << 20)


@pytest.mark.parametrize("value", ["", "0"])
def test_off_touches_nothing(m, monkeypatch, ctl, value):
    monkeypatch.setattr(m, "_S1F_EARLY", value)
    assert _step(m, monkeypatch, (64, 64)) == 128
    assert ctl.EA_STEP_ROWS_MAX == "as it was"


@pytest.mark.parametrize(
    "rows, told", [((64, 64), 64), ((64, 56), None), ((64, 1), None), (None, None)]
)
def test_on_tells_the_rows_every_rank_runs(m, monkeypatch, ctl, rows, told):
    monkeypatch.setattr(m, "_S1F_EARLY", "4")
    assert _step(m, monkeypatch, rows) == (None if rows is None else sum(rows))
    assert ctl.EA_STEP_ROWS_MAX == told


def test_an_aiter_without_early_sends_is_refused(m, monkeypatch, ctl):
    """The switch would be read by nobody, and a comparison would measure nothing."""
    monkeypatch.setattr(m, "_S1F_EARLY", "4")
    del ctl.EA_STEP_ROWS_MAX
    with pytest.raises(RuntimeError, match="no early row sends"):
        _step(m, monkeypatch, (64, 64))


@pytest.mark.parametrize("value", ["1", "2", "3"])
def test_other_modes_are_refused(m, monkeypatch, ctl, value):
    """Mode 2 also needs early_send() before each layer, which ATOM never calls:
    its first even step would raise inside the dispatch. Only 4 was tested."""
    monkeypatch.setattr(m, "_S1F_EARLY", value)
    with pytest.raises(RuntimeError, match="mode 4 only"):
        _step(m, monkeypatch, (64, 64))
    assert ctl.EA_STEP_ROWS_MAX == "as it was"
