# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`launch_replay`: launches recorded with a step's arguments, fired again
with another step's, and a fire checked against a recording, without a
GPU."""

import pytest

from atom.mono.runtime import launch_replay

step = launch_replay.StepArg


class FakeLauncher:
    """A JIT launcher after its first launch: its compiled function kept,
    which the fixture's ``_run_compiled`` calls."""

    def __init__(self, calls):
        self._cf = lambda *args: calls.append((self, args))


@pytest.fixture
def calls(monkeypatch):
    made = []
    monkeypatch.setattr(
        launch_replay,
        "_run_compiled",
        lambda exe, *args, specialization_key=None: exe._cf(*args),
    )
    return made


def test_a_launch_passes_each_step_argument_as_its_value(calls):
    a = FakeLauncher(calls)
    launch_replay.launch(a, step("target", 1000), 5, step("top_p_val", 0.9))

    assert calls == [(a, (1000, 5, 0.9))]


def test_fire_puts_each_step_value_in_its_named_positions(calls):
    a, b = FakeLauncher(calls), FakeLauncher(calls)
    with launch_replay.recording() as rec:
        launch_replay.launch(a, step("target", 1000), 5, step("bonus", 2000))
        launch_replay.launch(b, 7, step("bonus", 2000), step("target", 1000))
    plan = rec.plan()
    calls.clear()

    plan.fire({"target": 3000, "bonus": 4000})

    assert calls == [(a, (3000, 5, 4000)), (b, (7, 4000, 3000))]


def test_fire_moves_a_small_step_scalar_alone_among_equal_arguments(calls):
    # The step's counter equals the batch size, the slots and a stride: only
    # its declared position takes the next step's value.
    a = FakeLauncher(calls)
    with launch_replay.recording() as rec:
        launch_replay.launch(a, 4, 4, step("step", 4), 4, 0)
    plan = rec.plan()
    calls.clear()

    for k in (5, 6):
        plan.fire({"step": k})

    assert calls == [(a, (4, 4, 5, 4, 0)), (a, (4, 4, 6, 4, 0))]


def test_an_argument_equal_to_a_step_value_but_undeclared_stays(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as rec:
        launch_replay.launch(a, 1000, step("target", 1000))
    calls.clear()

    rec.plan().fire({"target": 3000})

    assert calls == [(a, (1000, 3000))]


def test_a_launch_outside_recording_is_not_kept(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as rec:
        pass
    launch_replay.launch(a, step("target", 1000))

    assert rec.plan().launches == () and calls == [(a, (1000,))]


def test_fire_without_a_declared_value_raises(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as rec:
        launch_replay.launch(a, step("step", 1))

    with pytest.raises(KeyError, match="step"):
        rec.plan().fire({})


def test_check_passes_a_recording_of_the_same_step(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as first:
        launch_replay.launch(a, step("target", 1000), 5, step("top_k_val", 50))
    with launch_replay.recording() as second:
        launch_replay.launch(a, step("target", 3000), 5, step("top_k_val", 20))

    first.plan().check(second.plan(), {"target": 3000, "top_k_val": 20})


def test_check_raises_on_an_undeclared_argument_a_step_changed(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as first:
        launch_replay.launch(a, step("target", 1000), 5)
    with launch_replay.recording() as second:
        launch_replay.launch(a, step("target", 3000), 6)

    with pytest.raises(RuntimeError, match="launch 0 differs"):
        first.plan().check(second.plan(), {"target": 3000})


def test_check_raises_on_a_step_argument_declared_elsewhere(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as first:
        launch_replay.launch(a, step("target", 1000), 1000)
    with launch_replay.recording() as second:
        launch_replay.launch(a, 1000, step("target", 1000))

    with pytest.raises(RuntimeError, match="launch 0 differs"):
        first.plan().check(second.plan(), {"target": 1000})


def test_check_raises_on_another_launch_count(calls):
    a = FakeLauncher(calls)
    with launch_replay.recording() as first:
        launch_replay.launch(a, 1)
    with launch_replay.recording() as second:
        launch_replay.launch(a, 1)
        launch_replay.launch(a, 1)

    with pytest.raises(RuntimeError, match="count"):
        first.plan().check(second.plan(), {})


def test_check_raises_on_another_launcher(calls):
    a, b = FakeLauncher(calls), FakeLauncher(calls)
    with launch_replay.recording() as first:
        launch_replay.launch(a, step("target", 1000), 5)
    with launch_replay.recording() as second:
        launch_replay.launch(b, step("target", 3000), 5)

    with pytest.raises(RuntimeError, match="launch 0 differs"):
        first.plan().check(second.plan(), {"target": 3000})


def test_a_fire_launches_through_run_compiled_alone(monkeypatch):
    """A fire hands each launcher and its arguments to ``_run_compiled``, as
    its recording launched them, and reads nothing else of the launcher."""
    launched = []
    monkeypatch.setattr(
        launch_replay,
        "_run_compiled",
        lambda exe, *args, specialization_key=None: launched.append((exe, args)),
    )
    a = object()
    with launch_replay.recording() as rec:
        launch_replay.launch(a, step("target", 1000), 5, "stream")
    launched.clear()

    rec.plan().fire({"target": 3000})

    assert launched == [(a, (3000, 5, "stream"))]
