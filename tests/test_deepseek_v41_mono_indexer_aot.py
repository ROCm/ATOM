# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The background build (``aot_preload.AotPreloader``) on the host, with the
V4.1 indexer's kernels (``indexer_aot``): held, refused and missing keys, a
build process past its budget, a creating rank's wait past its own, a process
that does not start, the keys a plan's widths take, the AOT entry's key, and
``StepKernels`` taking a step from the preloader. Reading FlyDSL's compiled
artifact needs FlyDSL: tests/compile_only/test_deepseek_v41_mono_indexer_aot.py."""

import pickle
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.models.deepseek_v41.mono import indexer_aot as v41
from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono import polling, polling_env
from atom.mono.dsa_indexer import build
from atom.mono.plan import build_key
from atom.mono.runtime import aot_preload as aot
from atom.mono.runtime import step_kernels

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
    """A V4.1 preloader of two widths whose build processes, verdicts and
    loads are the test's: ``verdicts`` key -> what its verdict file holds
    (absent: none), ``children`` the processes it starts."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(aot, "_builders", lambda: 1)
    monkeypatch.setattr(
        aot, "launcher_for", lambda spec, key, device: ("launcher", key)
    )
    state = SimpleNamespace(verdicts={}, children=[], spawn=None)

    def spawn(spec, keys, device):
        assert spec is v41.KERNELS
        if state.spawn is not None:
            return state.spawn(keys)
        child = Child()
        state.children.append(child)
        return child

    def verdict_path(spec, key):
        path = tmp_path / f"{abs(hash(key))}.pkl"
        if key in state.verdicts:
            path.write_bytes(pickle.dumps(state.verdicts[key]))
        return path

    monkeypatch.setattr(aot, "_spawn_build", spawn)
    monkeypatch.setattr(aot, "_verdict_path", verdict_path)
    monkeypatch.setattr(aot, "_load", lambda handle, args: True)

    def make(widths=(8, 16)):
        return v41.preloader(PLAN, widths)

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


def test_widths_past_the_plan_are_not_built():
    assert v41.preload_keys(PLAN, (8, PLAN.rows + 8)) == v41.preload_keys(PLAN, (8,))


def test_keys_take_the_slowest_kinds_first_widest_first():
    keys = v41.preload_keys(PLAN, (8, 16))
    kinds = sorted(PLAN.kinds(), key=v41.BUILD_ORDER.index)
    assert keys == [PLAN.kind_key(k, w) for k in kinds for w in (16, 8)]


def test_entry_key_carries_the_sources():
    key = PLAN.key(8)
    assert v41.entry_key(key)[1] == build_key.source_digest(*v41.SOURCES)
    assert v41.entry_key(key) != v41.entry_key(PLAN.key(16))
    # the AOT cache declares the same files the digest hashes: every one the
    # builder imports, the FP4 cache addressing and the FP8 amax floor
    # outside atom/mono among them
    assert v41.KERNELS.sources == v41.SOURCES
    atom_dir = Path(build_key.__file__).resolve().parents[2]
    names = {Path(p).relative_to(atom_dir).as_posix() for p in v41.SOURCES}
    assert {
        "mono/dsa_indexer/kernel.py",
        "model_ops/indexer/layout.py",
        "model_ops/blockscale_kernels/quantization.py",
    } <= names


def _digest():
    """The entry's sources digest computed afresh (``source_digest`` is
    cached)."""
    return build_key.source_digest.__wrapped__(*v41.SOURCES)


def test_sources_change_with_the_poll_spacing(monkeypatch):
    # ATOM_MONO_POLL_SLEEP_UNITS is baked into the kernels' s_sleep: an entry
    # built under another value must be another entry
    built = v41.entry_key(PLAN.key(8))[1]
    assert _digest() == built
    other = 2 if polling.POLL_SLEEP_UNITS != 2 else 3
    tag = f"poll_sleep_units={polling_env.units(str(other))}".encode()
    monkeypatch.setattr(polling, "CACHE_TAG", tag)
    assert _digest() != built


@pytest.mark.parametrize(
    "path",
    ["model_ops/indexer/layout.py", "model_ops/blockscale_kernels/quantization.py"],
)
def test_sources_change_with_a_file_outside_mono(monkeypatch, path):
    # the FP4 index cache addressing and the FP8 amax floor live outside
    # atom/mono: an edit there must change the entry
    read = Path.read_bytes
    built = v41.entry_key(PLAN.key(8))[1]

    def edited(file):
        data = read(file)
        if file.as_posix().endswith(path):
            return data + b"\n# edited\n"
        return data

    assert _digest() == built
    monkeypatch.setattr(Path, "read_bytes", edited)
    assert _digest() != built


def test_the_kernels_reach_the_build_process():
    # pickled into the child (``_spawn_build``): by reference, functions
    # included
    spec = pickle.loads(pickle.dumps(v41.KERNELS))
    assert spec == v41.KERNELS
    assert spec.abi(PLAN.key(8)) is build.ABI


class Preloaded:
    """A preloader answering ``launchers`` with ``got``."""

    def __init__(self, got):
        self.got = got

    def launchers(self, keys):
        return self.got

    def names(self, keys):
        return ["k"]


@pytest.mark.parametrize(
    "got,held,built",
    [({"a": "launcher"}, True, False), (False, False, False), (None, True, True)],
)
def test_step_kernels_take_a_step_from_the_preloader(monkeypatch, got, held, built):
    # held: handed over without a build; refused: the step refused; not
    # held: built here
    gated = []

    def build_here(self, step):
        gated.append(step)
        return step_kernels.StepLaunchers({"a": "built"})

    monkeypatch.setattr(step_kernels.StepKernels, "_gated", build_here)
    steps = step_kernels.StepKernels(
        lambda step: ["a"], None, "test", None, Preloaded(got)
    )
    assert steps.prepare(8) is held
    assert gated == ([8] if built else [])
    if held:
        assert dict(steps[8]) == ({"a": "built"} if built else got)
    # decided once
    assert steps.prepare(8) is held and len(gated) == int(built)
