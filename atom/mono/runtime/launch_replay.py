# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sequence of FlyDSL launches recorded once and fired again with a later
step's arguments (`LaunchPlan`).

A host function launches through `launch`, which launches through aiter's
``_run_compiled``, each argument a step changes declared where it is passed:
a `StepArg`, its name and value (a pointer or a scalar alike). Under
`recording`, each launch also runs as it would and is kept: its launcher,
its argument values, and the position of each `StepArg` by its name.
`LaunchPlan.fire` then puts a later step's values in those positions by name
and launches each launcher again through ``_run_compiled``, in order, none
of the host functions run again. Nothing is matched by value: a step
argument equal to any other argument is still only its own position.

A plan holds every other argument as recorded, so whoever keys plans keys
them by all that the host functions read besides the step arguments (the
batch's structure, the route, the stream, the fixed buffers). A plan's first
fire is checked against a recording of the same step (`LaunchPlan.check`):
an argument a step changes but no launch declared shows there. A key's
recording and check are paid once, its later steps fired, so a caller's
cost past its first steps is its keys' count: what only a step's values
change is a `StepArg`, not a key.
"""

import contextlib
from contextvars import ContextVar
from typing import NamedTuple

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled


class StepArg(NamedTuple):
    """A launch argument a step changes, by its name (module doc): a plan
    fires it with the value its step's values give that name."""

    name: str
    value: object


def plain_values(args) -> tuple:
    """``args`` as a launcher takes them: each `StepArg` its value."""
    return tuple(a.value if type(a) is StepArg else a for a in args)


class _RecordedLaunch:
    """A recorded launch: its launcher, the argument list it is launched
    with (each fire writes its step's values into it in place), and the
    position of each step argument (``(position, name)``)."""

    __slots__ = ("args", "launcher", "step_positions")

    def __init__(self, launcher, args: list, step_positions: tuple):
        self.launcher = launcher
        self.args = args
        self.step_positions = step_positions

    def with_step(self, step_values) -> list:
        """The arguments this launch fires with ``step_values``, as a new
        list."""
        args = list(self.args)
        for at, name in self.step_positions:
            args[at] = step_values[name]
        return args


class LaunchPlan:
    """Recorded launches, fired in order with a step's values (module
    doc). A fire writes each launch's step arguments into its argument list
    in place: a plan is fired by one host thread at a time."""

    __slots__ = ("launches",)

    def __init__(self, launches: tuple):
        self.launches = launches

    def fire(self, step_values) -> None:
        """Every launch, each step argument ``step_values[name]``."""
        for launch in self.launches:
            args = launch.args
            for at, name in launch.step_positions:
                args[at] = step_values[name]
            _run_compiled(launch.launcher, *args)

    def check(self, recorded: "LaunchPlan", step_values) -> None:
        """Raise unless ``recorded`` (the same step, recorded) launches the
        launchers, step arguments and values this plan fires with
        ``step_values``."""
        if len(recorded.launches) != len(self.launches):
            raise RuntimeError("launch_replay: a plan's launches differ in count")
        for i, (mine, theirs) in enumerate(zip(self.launches, recorded.launches)):
            if (
                mine.launcher is not theirs.launcher
                or mine.step_positions != theirs.step_positions
                or mine.with_step(step_values) != theirs.args
            ):
                raise RuntimeError(f"launch_replay: a plan's launch {i} differs")


class Recording:
    """The launches `launch` kept under `recording`, as a `LaunchPlan`
    (``plan()``)."""

    def __init__(self):
        self.launches = []

    def plan(self) -> LaunchPlan:
        return LaunchPlan(tuple(self.launches))


_RECORDING: ContextVar = ContextVar("launch_replay recording", default=None)


@contextlib.contextmanager
def recording():
    """Launches through `launch` here kept, as they run, in the `Recording`
    yielded."""
    rec = Recording()
    token = _RECORDING.set(rec)
    try:
        yield rec
    finally:
        _RECORDING.reset(token)


def launch(launcher, *args) -> None:
    """Launch ``launcher`` with ``args``, each `StepArg` its value (aiter's
    ``_run_compiled``); under `recording` it is also kept (module doc)."""
    plain = plain_values(args)
    _run_compiled(launcher, *plain)
    rec = _RECORDING.get()
    if rec is None:
        return
    step_positions = tuple(
        (at, a.name) for at, a in enumerate(args) if type(a) is StepArg
    )
    rec.launches.append(_RecordedLaunch(launcher, list(plain), step_positions))
