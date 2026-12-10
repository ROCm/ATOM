# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 indexer's background build (``indexer_aot.Preloader``) on the host:
held, refused and missing keys, a build process past its budget, a creating
rank's wait past its own, a process that does not start, and the AOT entry's
key."""

import pickle
import subprocess
import threading
from types import SimpleNamespace

import pytest
import torch

from atom.models.deepseek_v41.mono import indexer_aot as aot
from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono.dsa_indexer import build
from atom.mono.runtime import code_objects as co

PLAN = KeyPlan(
    rows=build.MAX_ROWS,
    world=1,
    dpa=False,
    bound_max=8192,
    full_ratio=None,
    local=False,
    bucketed=False,
    hidden=5120,
    query_rank=1280,
)


class Child:
    """A build process: exits ``code`` at once, or holds until ``release``."""

    def __init__(self, code=0, hold=None):
        self.code, self.hold = code, hold
        self.killed = False

    def wait(self, timeout=None):
        held = self.hold is not None and not self.killed
        if held and not self.hold.wait(timeout):
            raise subprocess.TimeoutExpired("build", timeout)
        return self.code

    def kill(self):
        self.killed = True


@pytest.fixture
def preloader(monkeypatch, tmp_path):
    """A preloader of two widths whose build processes, verdicts and loads
    are the test's: ``verdicts`` key -> what its verdict file holds (absent:
    none), ``children`` the processes it starts."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(aot, "_builders", lambda: 1)
    monkeypatch.setattr(aot, "launcher_for", lambda key, device: ("launcher", key))
    state = SimpleNamespace(verdicts={}, children=[], spawn=None)

    def spawn(keys, device):
        if state.spawn is not None:
            return state.spawn(keys)
        child = Child()
        state.children.append(child)
        return child

    def verdict_path(key):
        path = tmp_path / f"{abs(hash(key))}.pkl"
        if key in state.verdicts:
            path.write_bytes(pickle.dumps(state.verdicts[key]))
        return path

    monkeypatch.setattr(aot, "_spawn_build", spawn)
    monkeypatch.setattr(aot, "_verdict_path", verdict_path)
    monkeypatch.setattr(aot, "_load", lambda handle, args: True)

    def make(widths=(8, 16)):
        return aot.Preloader(PLAN, widths)

    state.make = make
    return state


def test_held_keys_are_handed_over(preloader):
    p = preloader.make()
    for key in p.keys:
        preloader.verdicts[key] = (None, ["k"])
    p.start()
    got = p.launchers(p.keys)
    assert got == {key: ("launcher", key) for key in p.keys}
    assert p.names(p.keys) == ["k"]


def test_a_gate_refusal_refuses_the_step(preloader):
    p = preloader.make()
    preloader.verdicts[p.keys[0]] = ("scratch", ["k"])
    for key in p.keys[1:]:
        preloader.verdicts[key] = (None, ["k"])
    p.start()
    assert p.launchers(p.keys) is False


def test_a_key_without_a_verdict_is_built_at_creation(preloader):
    p = preloader.make()
    preloader.verdicts[p.keys[0]] = (None, ["k"])
    p.start()
    assert p.launchers(p.keys[:1]) == {p.keys[0]: ("launcher", p.keys[0])}
    assert p.launchers(p.keys) is None


def test_a_build_process_past_its_budget_is_killed(preloader, monkeypatch):
    monkeypatch.setattr(aot, "BUILD_TIMEOUT_S", 0.05)
    hold = threading.Event()
    child = Child(hold=hold)
    preloader.spawn = lambda keys: child
    p = preloader.make()
    p.start()
    # the thread kills the process, then loads what it left (nothing here)
    assert p._done.wait(5)
    assert child.killed
    assert p.launchers(p.keys) is None


def test_the_creating_rank_stops_waiting_past_the_budget(preloader, monkeypatch):
    monkeypatch.setattr(aot, "BUILD_TIMEOUT_S", 0.0)
    monkeypatch.setattr(aot, "_LOAD_GRACE_S", 0.05)
    release = threading.Event()

    class Stuck(Child):
        def wait(self, timeout=None):  # a process the kill does not end
            release.wait()
            return 0

    preloader.spawn = lambda keys: Stuck()
    p = preloader.make()
    for key in p.keys:
        preloader.verdicts[key] = (None, ["k"])
    p.start()
    assert p.launchers(p.keys) is None
    # late for good: what the thread loads after is never handed over
    release.set()
    assert p._done.wait(5)
    assert p.launchers(p.keys) is None


def test_a_build_process_that_does_not_start(preloader):
    def no_process(keys):
        raise OSError("fork failed")

    preloader.spawn = no_process
    p = preloader.make()
    p.start()
    assert p.launchers(p.keys) is None


def test_no_widths_no_build(preloader):
    p = preloader.make(widths=())
    p.start()
    assert p.keys == [] and p.launchers([]) == {}


def test_widths_past_the_plan_are_not_built(preloader):
    p = preloader.make(widths=(8, PLAN.rows + 8))
    assert p.widths == [8]


def test_compiled_here_reads_the_compiled_artifact():
    assert aot._compiled_here(SimpleNamespace(_last_compiled=(1, "artifact")))
    assert not aot._compiled_here(SimpleNamespace(_last_compiled=None))
    with pytest.raises(co.CodeObjectError):
        co.compiled_artifact(SimpleNamespace(_last_compiled=None))


def test_entry_key_carries_the_sources():
    # the poll spacing and the FP4 cache addressing are in build.SOURCES:
    # an entry built under another value is another entry
    key = PLAN.key(8)
    assert aot._entry_key(key)[1] == build.SOURCES
    assert aot._entry_key(key) != aot._entry_key(PLAN.key(16))
