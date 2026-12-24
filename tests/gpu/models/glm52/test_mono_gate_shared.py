# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GLM-5.2's layer ops held to the build gate once a build
(``runner._gate_shared``): a width's layers on one runtime are one kernel,
gated once and launched by every op of that build. Launches no kernel."""

from types import SimpleNamespace

import pytest

import atom.models.glm52.mono.runner as runner_mod
from atom.mono.runtime.build_gate import GateRefused


def _op(build):
    return SimpleNamespace(build_args=build, launch=object())


@pytest.fixture
def gated_ops(monkeypatch):
    """The ops ``_gate`` compiled, in order."""
    calls = []
    monkeypatch.setattr(runner_mod, "_gate", calls.append)
    return calls


def test_one_build_is_gated_once_and_launched_by_every_op(gated_ops):
    gated = {}
    ops = [_op(("S", 1)) for _ in range(75)]
    first = ops[0].launch
    for op in ops:
        runner_mod._gate_shared(op, gated)
    assert gated_ops == [ops[0]]
    assert all(op.launch is first for op in ops)
    assert gated == {("S", 1): first}


def test_each_build_is_gated_on_its_own(gated_ops):
    gated = {}
    one, two = _op(("S", 1)), _op(("S", 2))
    launches = one.launch, two.launch
    for op in (one, two):
        runner_mod._gate_shared(op, gated)
    assert gated_ops == [one, two]
    assert (one.launch, two.launch) == launches


def test_a_refused_build_is_not_kept(monkeypatch):
    def refuse(op):
        raise GateRefused("addresses scratch")

    monkeypatch.setattr(runner_mod, "_gate", refuse)
    gated = {}
    with pytest.raises(GateRefused):
        runner_mod._gate_shared(_op(("S", 1)), gated)
    assert gated == {}


def test_without_a_table_or_a_build_every_op_is_gated(gated_ops):
    built = _op(("S", 1))
    unnamed = SimpleNamespace(launch=object())  # a kernel naming no build
    runner_mod._gate_shared(built, None)
    runner_mod._gate_shared(built, None)
    runner_mod._gate_shared(unnamed, {})
    runner_mod._gate_shared(unnamed, {})
    assert gated_ops == [built, built, unnamed, unnamed]
