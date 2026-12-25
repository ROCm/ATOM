# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GLM-5.2's layer ops held to the build gate once a build
(``runner._gate_shared``): a width's layers on one runtime are one kernel,
gated once and launched by every op of that build. Launches no kernel (on the
CPU job, against AITER's and FlyDSL's stand-ins)."""

from types import SimpleNamespace

import pytest

from tests.aiter_stub import atom_without_aiter, stubbed_flydsl


@pytest.fixture
def mono():
    """The GLM-5.2 mono runner module and the build gate's refusal, imported
    against the stand-ins where AITER cannot run."""
    with atom_without_aiter() as load, stubbed_flydsl():
        yield SimpleNamespace(
            runner=load("atom.models.glm52.mono.runner"),
            GateRefused=load("atom.mono.runtime.build_gate").GateRefused,
        )


def _op(build):
    return SimpleNamespace(build_args=build, launch=object())


@pytest.fixture
def gated_ops(monkeypatch, mono):
    """The ops ``_gate`` compiled, in order."""
    calls = []
    monkeypatch.setattr(mono.runner, "_gate", calls.append)
    return calls


def test_one_build_is_gated_once_and_launched_by_every_op(mono, gated_ops):
    gated = {}
    ops = [_op(("S", 1)) for _ in range(75)]
    first = ops[0].launch
    for op in ops:
        mono.runner._gate_shared(op, gated)
    assert gated_ops == [ops[0]]
    assert all(op.launch is first for op in ops)
    assert gated == {("S", 1): first}


def test_each_build_is_gated_on_its_own(mono, gated_ops):
    gated = {}
    one, two = _op(("S", 1)), _op(("S", 2))
    launches = one.launch, two.launch
    for op in (one, two):
        mono.runner._gate_shared(op, gated)
    assert gated_ops == [one, two]
    assert (one.launch, two.launch) == launches


def test_a_refused_build_is_not_kept(mono, monkeypatch):
    def refuse(op):
        raise mono.GateRefused("addresses scratch")

    monkeypatch.setattr(mono.runner, "_gate", refuse)
    gated = {}
    with pytest.raises(mono.GateRefused):
        mono.runner._gate_shared(_op(("S", 1)), gated)
    assert gated == {}


def test_without_a_table_every_op_is_gated(mono, gated_ops):
    built = _op(("S", 1))
    mono.runner._gate_shared(built, None)
    mono.runner._gate_shared(built, None)
    assert gated_ops == [built, built]


def test_an_op_naming_no_build_is_not_gated_alone(mono, gated_ops):
    """A kernel that stops naming its build (``Glm5MonoKernel.build_args``)
    fails at its first gate rather than compiling every layer again."""
    with pytest.raises(AttributeError):
        mono.runner._gate_shared(SimpleNamespace(launch=object()), {})
    assert gated_ops == []
