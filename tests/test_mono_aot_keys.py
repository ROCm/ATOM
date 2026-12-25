# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A mono runner's build keys in the AOT cache (``aot_keys``) and the
runners' (the V4.1, Kimi-K3, MiniMax-M3 and DSA indexer ``runner_aot``), on
the host: the entry key, the spec crossing to a build process, the keys a
plan's widths take, the widths and steps a runner's graphs run, the
switch, and a rank whose preload did not start. Every key type having a
builder among its ``BUILDERS``, and the variables the caches' sources read,
need FlyDSL or aiter: tests/compile_only/test_deepseek_v41_mono_runner_aot.py
and tests/compile_only/test_mono_runner_aot_builders.py."""

import dataclasses
import enum
import pickle
import sys
import types
from pathlib import Path

import pytest

from atom.models.deepseek_v41.mono import runner_aot
from atom.models.deepseek_v41.mono.sources import SOURCE_PATHS
from atom.models.kimi_k3.mono import runner_aot as k3_aot
from atom.models.minimax_m3.mono import runner_aot as m3_aot
from atom.mono import polling_env
from atom.mono.dsa_indexer import runner_aot as dsa_aot
from atom.mono.runtime import aot_keys, kernels, step_kernels
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.aot_preload import NoPreload
from atom.mono.runtime.consensus import MonoUnsupported

ATOM = Path(aot_keys.__file__).resolve().parents[2]


class Mode(enum.Enum):
    A = 0
    B = 1


@dataclasses.dataclass(frozen=True)
class Inner:
    rows: int = 4


@dataclasses.dataclass(frozen=True)
class KeyA:
    rows: int = 6
    mode: Mode = Mode.A
    inner: Inner = Inner()


@dataclasses.dataclass(frozen=True)
class KeyB:
    rows: int = 6
    mode: Mode = Mode.A
    inner: Inner = Inner()


@pytest.fixture
def spec():
    return aot_keys.step_kernels("test", "atom_test_cache", ("mono",), ())


def test_entry_key_tells_types_fields_and_sources_apart(spec):
    key = spec.entry_key(KeyA())
    assert key == spec.entry_key(KeyA())
    assert key != spec.entry_key(KeyB())  # same fields, another type
    assert key != spec.entry_key(KeyA(rows=12))
    assert key != spec.entry_key(KeyA(mode=Mode.B))
    assert key != spec.entry_key(KeyA(inner=Inner(rows=8)))  # a nested field
    other = aot_keys.step_kernels("test", "atom_test_cache", SOURCE_PATHS, ())
    assert key != other.entry_key(KeyA())  # another source set


def test_the_cache_is_filed_under_the_sources_and_the_baked_variables(spec):
    assert spec.sources == (str(ATOM / "mono"),)
    assert spec.env[:2] == ("ROCM_PATH", polling_env.ENV)
    extra = aot_keys.step_kernels("t", "n", ("mono",), (), env=("X_VAR",))
    assert extra.env == ("ROCM_PATH", polling_env.ENV, "X_VAR")


def test_the_spec_crosses_to_a_build_process():
    """Pickled into the build process (``aot_preload._spawn_build``): its
    functions module-level, the sources digest and modules bound."""
    spec = pickle.loads(pickle.dumps(runner_aot.KERNELS))
    assert spec.name == "atom_v41_mono_runner"
    assert spec.entry_key(KeyA()) == runner_aot.KERNELS.entry_key(KeyA())


def test_build_and_abi_import_the_registering_modules(monkeypatch):
    """A build process unpickles the key alone: ``build`` / ``abi`` import the
    modules that register its builder first, and build afresh."""
    abi = KernelAbi(("x",))
    built = []
    module = types.ModuleType("atom_test_registers_keya")

    def register():
        kernels.builds(KeyA, abi)(lambda key: built.append(key) or object())

    monkeypatch.setattr(kernels, "_BINDINGS", dict(kernels._BINDINGS))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    imported = []
    real = aot_keys.importlib.import_module

    def import_module(name):
        if name == module.__name__ and not imported:
            imported.append(name)
            register()
        return real(name)

    monkeypatch.setattr(aot_keys.importlib, "import_module", import_module)
    spec = aot_keys.step_kernels("t", "n", ("mono",), (module.__name__,))
    first, second = spec.build(KeyA()), spec.build(KeyA())
    assert imported == [module.__name__]
    assert first is not second and built == [KeyA(), KeyA()]
    assert spec.abi(KeyA()) is abi


def test_launcher_is_held_and_build_is_afresh(monkeypatch):
    monkeypatch.setattr(kernels, "_BINDINGS", dict(kernels._BINDINGS))
    kernels.builds(KeyB, KernelAbi(("x",)))(lambda key: object())
    assert kernels.build(KeyB()) is not kernels.build(KeyB())
    try:
        assert kernels.launcher(KeyB(rows=7)) is kernels.launcher(KeyB(rows=7))
    finally:
        kernels.launcher.cache_clear()


def test_step_keys_take_each_key_once_widest_first():
    of = {1: ["a", "s1"], 4: ["b", "a", "s4"], 2: ["s2", "a"]}
    assert aot_keys.step_keys(of.__getitem__, [2, 1, 4, 4]) == [
        "b",
        "a",
        "s4",
        "s2",
        "s1",
    ]


def _plan(max_rows, block_rows=0):
    return types.SimpleNamespace(max_rows=max_rows, block_rows=block_rows)


def test_plan_widths():
    # a target step: each width within its widest
    assert runner_aot.plan_widths(_plan(48), [6, 12, 48, 96, 0]) == [6, 12, 48]
    # the DSpark draft: down to whole blocks, none of no block
    assert runner_aot.plan_widths(_plan(40, 5), [6, 12, 48, 3]) == [5, 10, 40]


def _config(capture_sizes, spec_tokens, declared=None, seqs=512, tokens=16384):
    spec = (
        None
        if spec_tokens is None
        else types.SimpleNamespace(num_speculative_tokens=spec_tokens)
    )
    return types.SimpleNamespace(
        capture_sizes=capture_sizes,
        speculative_config=spec,
        compilation_config=types.SimpleNamespace(cudagraph_capture_sizes=declared),
        max_num_seqs=seqs,
        max_num_batched_tokens=tokens,
    )


def test_graph_rows_take_the_capture_ladder_in_rows():
    # the default ladder (no declared list) still names the graphs' widths
    assert runner_aot.graph_rows(_config([1, 2, 4], 5)) == [6, 12, 24]
    assert runner_aot.graph_rows(_config([1, 2], None)) == [1, 2]
    # a declared list is the ladder, also taken as rows where whole requests
    assert runner_aot.graph_rows(_config([1, 12], 5, [1, 12])) == [6, 12, 72]


def test_graph_rows_stop_at_the_batches_the_scheduler_fills():
    """``ModelRunner`` captures no batch past ``max_schedulable_decode_bs``:
    here 32 tokens of 4 rows a request, 8 requests."""
    ladder = [1, 2, 4, 8, 16, 64]
    config = _config(ladder, 3, ladder, tokens=32)
    assert aot_keys.max_requests(config) == 8
    assert aot_keys.capture_sizes(config) == [1, 2, 4, 8]
    for rows in (
        runner_aot.graph_rows(config),
        runner_aot.graph_rows(config, 4),
        aot_keys.graph_rows(config),
    ):
        assert rows == [4, 8, 16, 32]
    # bound by the sequences as well: 2 requests
    config = _config(ladder, 3, ladder, seqs=2)
    assert runner_aot.graph_rows(config) == aot_keys.graph_rows(config) == [4, 8]


def test_switched_off_or_no_width_starts_none(monkeypatch):
    config = _config([1, 2], 5)
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", False, raising=False)
    assert runner_aot.start(_plan(48), config, "t") is None
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    assert runner_aot.start(None, config, "t") is None
    assert runner_aot.start(_plan(4), config, "t") is None


def test_a_preloader_that_cannot_start_leaves_the_runner_to_build(monkeypatch):
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)

    def broken(plan, widths):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(runner_aot, "preloader", broken)
    # a preloader holding nothing, not None: the rank still votes
    # (test_a_rank_whose_preload_did_not_start_still_votes)
    got = runner_aot.start(_plan(48), _config([1, 2], 5), "t")
    assert isinstance(got, NoPreload) and got.launchers(["k"]) is None
    # nor does a config without the graphs' fields fail the install
    got = runner_aot.start(_plan(48), types.SimpleNamespace(), "t")
    assert isinstance(got, NoPreload)


def test_a_rank_whose_preload_did_not_start_still_votes(monkeypatch):
    """A start can fail on one rank alone (a thread or a process it could not
    start): its runner gets a preloader holding nothing, not None, so its
    ``StepKernels`` still takes each step's vote its peers take (not held)
    and every rank builds the step. A None skips that vote, and the group's
    collectives pair up wrong."""
    votes, built = [], []

    def vote(mine, group):
        votes.append(mine)
        return mine

    def build_here(self, step):
        built.append(step)
        return step_kernels.StepLaunchers({"k": "built"})

    monkeypatch.setattr(step_kernels, "group_max", vote)
    monkeypatch.setattr(step_kernels.StepKernels, "_gated", build_here)
    steps = step_kernels.StepKernels(
        lambda step: ["k"], object(), "t", None, NoPreload()
    )
    assert steps.prepare(8) and votes == [1] and built == [8]


def test_started_on_the_widths_the_plan_runs(monkeypatch):
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    seen = []

    def fake(plan, widths):
        seen.append(widths)
        return types.SimpleNamespace(start=lambda: "started")

    monkeypatch.setattr(runner_aot, "preloader", fake)
    assert runner_aot.start(_plan(12), _config([1, 2, 4], 5), "t") == "started"
    assert seen == [[6, 12]]


def test_started_on_the_widths_its_model_routes_to_it(monkeypatch):
    """Not the widths its model leaves to the native layers (``takes``)."""
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    seen = []

    def fake(plan, widths):
        seen.append(widths)
        return types.SimpleNamespace(start=lambda: "started")

    monkeypatch.setattr(runner_aot, "preloader", fake)
    config = _config([1, 2, 4, 8], 5)
    assert runner_aot.start(_plan(48), config, "t", lambda rows: rows < 40) == "started"
    assert seen == [[6, 12, 24]]
    assert runner_aot.start(_plan(48), config, "t", lambda rows: False) is None
    assert seen == [[6, 12, 24]]


def test_the_draft_graphs_are_its_blocks(monkeypatch):
    """The DSpark draft's graphs: a batch size's requests, a block of rows
    each -- not the target's rows floored to blocks, which left out 5
    requests' 25 rows."""
    config = _config(list(range(1, 9)), 5)
    blocks = [5, 10, 15, 20, 25, 30, 35, 40]
    assert runner_aot.graph_rows(config, 5) == blocks
    assert (
        runner_aot.plan_widths(_plan(40, 5), runner_aot.graph_rows(config, 5)) == blocks
    )
    monkeypatch.setattr(runner_aot.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    seen = []

    def fake(plan, widths):
        seen.append(widths)
        return types.SimpleNamespace(start=lambda: "started")

    monkeypatch.setattr(runner_aot, "preloader", fake)
    assert runner_aot.start(_plan(40, 5), _config([1, 5, 8, 16], 5), "t") == "started"
    assert seen == [[5, 25, 40]]


@dataclasses.dataclass(frozen=True)
class PeerPlan:
    """A plan whose first key reads the peer embedding (as the draft's K1)."""

    tp: int
    dp: int = 1
    embed_peer: bool = False

    def with_scratch_placed(self):
        return self

    def kernels(self, s):
        return [("k1", s, self.embed_peer), ("k2", s)]


def test_preload_keys_take_the_peer_embedding_either_way():
    """The runner binds the peer embedding after the preload starts
    (``_bind_embedding``): where it may (TP > 1, no DP attention), the keys
    that read it both ways, the others once."""
    assert runner_aot.preload_keys(PeerPlan(tp=8), [5, 10]) == [
        ("k1", 10, True),
        ("k2", 10),
        ("k1", 10, False),
        ("k1", 5, True),
        ("k2", 5),
        ("k1", 5, False),
    ]
    assert runner_aot.preload_keys(PeerPlan(tp=1), [5]) == [("k1", 5, False), ("k2", 5)]
    assert runner_aot.preload_keys(PeerPlan(tp=8, dp=2), [5]) == [
        ("k1", 5, False),
        ("k2", 5),
    ]


def test_any_runners_graph_rows_are_the_v41_targets():
    """``aot_keys.graph_rows``, a runner's whatever its model: the V4.1
    target's (``runner_aot.graph_rows``)."""
    for config in (
        _config([1, 2, 4], 5),
        _config([1, 2], None),
        _config([1, 12], 5, [1, 12]),
        _config([1, 2, 4, 8, 16, 64], 3, [1, 2, 4, 8, 16, 64], tokens=32),
    ):
        assert aot_keys.graph_rows(config) == runner_aot.graph_rows(config)


@dataclasses.dataclass
class FakePreloader:
    spec: object
    keys: list

    def start(self):
        return self


def test_a_runner_preloads_the_keys_of_the_steps_it_serves(monkeypatch):
    """``aot_keys.start``: each key once, the widest step's first; a step the
    plan refuses (``MonoUnsupported``) or a None (a step the DSA indexer does
    not serve) names none."""
    monkeypatch.setattr(aot_keys.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)

    def kernels_of(step):
        if step == 3:
            raise MonoUnsupported("LDS")
        return [("k", step), None, "shared"]

    got = aot_keys.start("spec", kernels_of, lambda: [1, 3, 2])
    assert got.spec == "spec" and got.keys == [("k", 2), "shared", ("k", 1)]


def test_a_runner_preloads_nothing_off_keyless_or_failing(monkeypatch):
    spec = types.SimpleNamespace(what="t")
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)
    monkeypatch.setattr(aot_keys.envs, "ATOM_MONO_AOT_PRELOAD", False, raising=False)
    assert aot_keys.start(spec, lambda step: ["k"], lambda: [1]) is None
    monkeypatch.setattr(aot_keys.envs, "ATOM_MONO_AOT_PRELOAD", True, raising=False)
    assert aot_keys.start(spec, lambda step: [None], lambda: [1]) is None
    # a config without the graphs' fields, a plan failing otherwise: logged
    no_graphs = types.SimpleNamespace()
    failed = aot_keys.start(spec, list, lambda: aot_keys.graph_rows(no_graphs))
    assert isinstance(failed, NoPreload)
    failed = aot_keys.start(spec, lambda step: 1 / 0, lambda: [1])
    assert isinstance(failed, NoPreload)


def test_the_k3_steps_are_its_graphs_rows_at_one_query_length():
    # a 3-draft verify: 4 rows a request, within the runner's rows
    config = _config([1, 2, 16, 32], 3)
    assert k3_aot.graph_steps(config, 64) == [(4, 4), (8, 4), (64, 4)]
    # a plain decode: a token a request
    config = _config([1, 2, 64, 128], None)
    assert k3_aot.graph_steps(config, 64) == [(1, 1), (2, 1), (64, 1)]
    # a query K1 does not take (past ``MAX_QLEN``): none
    assert k3_aot.graph_steps(_config([1], 16), 64) == []


def test_the_m3_widths_stop_where_the_dispatch_routes_mono():
    assert m3_aot.graph_rows(_config([1, 2, 3, 4], 3), 12) == [4, 8, 12]
    config = _config([*range(1, 9), 16], None)
    assert m3_aot.graph_rows(config, 12) == list(range(1, 9))


def test_the_dsa_indexer_steps_are_its_graphs_rows():
    assert dsa_aot.graph_steps(_config([1, 2], 1)) == [(2, 2), (4, 2)]
    assert dsa_aot.graph_steps(_config([1, 2], None)) == [(1, 1), (2, 1)]
