# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A mono runner's build keys in the AOT cache (``aot_keys``) and the
runners' (the V4.1, Kimi-K3, MiniMax-M3 and DSA indexer ``runner_aot``), on
the host: the files an entry is filed under (``build_key.import_closure``),
the entry key, the spec crossing to a build process, the keys a plan's
widths take, the widths and steps a runner's graphs run, and a rank whose
preload did not start. Every key type having a builder among its
``BUILDERS``, the closure holding every module they import, and a cache
building an entry need FlyDSL or aiter:
tests/compile_only/test_deepseek_v41_mono_runner_aot.py and
tests/compile_only/test_mono_runner_aot_builders.py."""

import dataclasses
import enum
import pickle
import sys
import types
from pathlib import Path

import pytest

from atom.models.deepseek_v41.mono import runner_aot
from atom.models.kimi_k3.mono import runner_aot as k3_aot
from atom.models.minimax_m3.mono import runner_aot as m3_aot
from atom.mono import polling_env
from atom.mono.dsa_indexer import runner_aot as dsa_aot
from atom.mono.plan import build_key
from atom.mono.runtime import aot_keys, kernels, step_kernels
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.aot_preload import NoPreload
from atom.mono.runtime.consensus import MonoUnsupported

ATOM = Path(build_key.__file__).resolve().parents[2]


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


def _tree(root: Path, files: dict) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _closure(monkeypatch, tmp_path, files: dict, *modules) -> set:
    """``import_closure(*modules)`` over a package ``files`` lays out
    (relative to the ``atom`` package), each file's name in the digest
    (``build_key._source_name``)."""
    _tree(tmp_path, files)
    monkeypatch.setattr(build_key, "_ATOM", tmp_path)
    got = build_key.import_closure.__wrapped__(*modules)
    return {build_key._source_name(Path(f)) for f in got}


def test_the_closure_follows_what_a_module_and_its_builders_import(
    monkeypatch, tmp_path
):
    """What a module runs when imported, class bodies and branches too, and
    the mono modules a function imports when called (a builder's kernel
    code); not a function's other imports, nor the host's modules."""
    files = {
        "k/__init__.py": "",
        "k/kernel.py": (
            "from atom.k import helper\n"
            "from .rel import X\n"
            "import atom.shared.consts as consts\n"
            "class C:\n"
            "    from atom.k.in_class import Y\n"
            "if X:\n"
            "    from atom.k.in_branch import Z\n"
            "def build():\n"
            "    from atom.k.in_function import W\n"
            "    from atom.k.mono import folds\n"
        ),
        "k/helper.py": "from atom.config import Config\nfrom atom.utils import envs\n",
        "k/rel.py": "X = 1\n",
        "k/in_class.py": "Y = 1\n",
        "k/in_branch.py": "Z = 1\n",
        "k/in_function.py": "W = 1\n",
        "k/mono/__init__.py": "",
        "k/mono/folds.py": "from atom.k.mono.deep import D\n",
        "k/mono/deep.py": "D = 1\n",
        "shared/__init__.py": "",
        "shared/consts.py": "from atom.shared.more import Q\n",
        "shared/more.py": "Q = 1\n",
        "config.py": "",
        "utils/__init__.py": "",
        "utils/envs.py": "",
    }
    assert _closure(monkeypatch, tmp_path, files, "atom.k.kernel") == {
        "k/__init__.py",
        "k/kernel.py",
        "k/helper.py",
        "k/rel.py",
        "k/in_class.py",
        "k/in_branch.py",
        "k/mono/__init__.py",
        "k/mono/folds.py",
        "k/mono/deep.py",
        "shared/__init__.py",
        "shared/consts.py",
        "shared/more.py",
    }


def test_the_closure_names_a_module_that_is_not_there(monkeypatch, tmp_path):
    with pytest.raises(ModuleNotFoundError):
        _closure(monkeypatch, tmp_path, {"k/__init__.py": ""}, "atom.k.gone")


# an installed aiter: a FlyDSL helper importing another, the package
# importing its AOT cache, the aiter package importing every op
AITER = {
    "__init__.py": "from aiter.ops import everything\n",
    "ops/__init__.py": "",
    "ops/everything.py": "",
    "ops/flydsl/__init__.py": "from aiter.aot.flydsl import source_snapshot\n",
    "ops/flydsl/kernels/__init__.py": "",
    "ops/flydsl/kernels/dpp_utils.py": "import torch\nfrom .kernels_common import C\n",
    "ops/flydsl/kernels/kernels_common.py": "C = 1\n",
    "aot/__init__.py": "",
    "aot/flydsl/__init__.py": "",
    "aot/flydsl/source_snapshot.py": "",
}
FILES_IMPORTING_AITER = {
    "k/__init__.py": "",
    "k/kernel.py": "from aiter.ops.flydsl.kernels.dpp_utils import f\n",
}


def test_the_closure_follows_aiter_short_of_its_cache(monkeypatch, tmp_path):
    """The aiter modules an ``atom`` module imports (the FlyDSL helpers its
    kernels are traced with), transitively, each named under aiter's
    directory's parent; not aiter's AOT cache (``aiter.aot``) nor the aiter
    package itself; nor another package's (``torch``)."""
    aiter = tmp_path / "site" / "aiter"
    _tree(aiter, AITER)
    monkeypatch.setattr(build_key, "_installed_dir", {"aiter": aiter}.get)
    got = _closure(
        monkeypatch, tmp_path / "atom", FILES_IMPORTING_AITER, "atom.k.kernel"
    )
    assert got == {
        "k/__init__.py",
        "k/kernel.py",
        "aiter/ops/__init__.py",
        "aiter/ops/flydsl/__init__.py",
        "aiter/ops/flydsl/kernels/__init__.py",
        "aiter/ops/flydsl/kernels/dpp_utils.py",
        "aiter/ops/flydsl/kernels/kernels_common.py",
    }
    # the digest reads aiter's files: an aiter install changing a helper,
    # FlyDSL unchanged, is another entry
    files = build_key.import_closure.__wrapped__("atom.k.kernel")
    before = build_key.source_digest.__wrapped__(*files)
    (aiter / "ops/flydsl/kernels/kernels_common.py").write_text("C = 2\n")
    assert build_key.source_digest.__wrapped__(*files) != before


def test_the_closure_without_aiter_installed(monkeypatch, tmp_path):
    """Where aiter is not installed (the CPU suite), its imports name no
    file."""
    monkeypatch.setattr(build_key, "_installed_dir", lambda package: None)
    got = _closure(monkeypatch, tmp_path, FILES_IMPORTING_AITER, "atom.k.kernel")
    assert got == {"k/__init__.py", "k/kernel.py"}


def _names(sources) -> set:
    return {build_key._source_name(Path(f)) for f in sources}


@pytest.mark.parametrize(
    "module, held",
    [
        (runner_aot, {"model_ops/indexer/layout.py"}),
        (
            k3_aot,
            {
                "model_ops/indexer/layout.py",
                "models/kimi_k3/mono/kernels/layer_folds.py",
            },
        ),
        (
            m3_aot,
            {
                "model_ops/minimax_m3/nvfp4_pages.py",
                "model_ops/minimax_m3/geometry.py",
            },
        ),
        (dsa_aot, {"model_ops/indexer/layout.py"}),
    ],
    ids=["v41", "k3", "m3", "dsa_indexer"],
)
def test_a_runner_cache_is_filed_under_what_its_builders_import(module, held):
    """The constants its kernels bake from outside ``atom/mono`` and the
    model's own directory: the FP8 amax floor (``mono/device/mx.py``) in
    every one, and each model's; Kimi-K3's K2 builder's ``layer_folds``,
    which it imports when called; nothing of the host's (the engine's config,
    its switches), nor V4.1's files no builder imports (the gfx1250 step, the
    hi programs, the contract harness)."""
    names = _names(module.KERNELS.sources)
    assert module.KERNELS.sources == build_key.import_closure(*module.BUILDERS)
    assert {"model_ops/blockscale_kernels/quantization.py", *held} <= names
    assert not {"config.py", "utils/envs.py", "__init__.py"} & names
    v41 = "models/deepseek_v41/mono/"
    assert not any(
        n.startswith((v41 + "gfx1250/", v41 + "hi/")) or n == v41 + "contract.py"
        for n in names
    )


@pytest.fixture
def spec():
    return aot_keys.step_kernels("test", "atom_test_cache", ("atom.mono.polling",))


def test_entry_key_tells_types_fields_and_sources_apart(spec):
    key = spec.entry_key(KeyA())
    assert key == spec.entry_key(KeyA())
    assert key != spec.entry_key(KeyB())  # same fields, another type
    assert key != spec.entry_key(KeyA(rows=12))
    assert key != spec.entry_key(KeyA(mode=Mode.B))
    assert key != spec.entry_key(KeyA(inner=Inner(rows=8)))  # a nested field
    other = aot_keys.step_kernels("test", "atom_test_cache", ("atom.mono.polling_env",))
    assert key != other.entry_key(KeyA())  # another source set


def test_the_cache_is_filed_under_the_closure_and_the_baked_variables(spec):
    assert spec.sources == build_key.import_closure("atom.mono.polling")
    assert "mono/polling.py" in _names(spec.sources)
    assert spec.entry_key(KeyA())[-1] == build_key.source_digest(*spec.sources)
    assert spec.env == build_key.CLOSURE_ENV
    assert {"ROCM_PATH", polling_env.ENV} <= set(spec.env)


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
    monkeypatch.setattr(aot_keys, "import_closure", lambda *modules: ())
    imported = []
    real = aot_keys.importlib.import_module

    def import_module(name):
        if name == module.__name__ and not imported:
            imported.append(name)
            register()
        return real(name)

    monkeypatch.setattr(aot_keys.importlib, "import_module", import_module)
    spec = aot_keys.step_kernels("t", "n", (module.__name__,))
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
    # a step named by a tuple, its width first
    of = {(4, 1): ["d4"], (4, 0): ["t4"], (8, 0): ["t8"]}
    assert aot_keys.step_keys(of.__getitem__, [(4, 0), (8, 0), (4, 1)]) == [
        "t8",
        "d4",
        "t4",
    ]


def _config(capture_sizes, spec_tokens, seqs=512, tokens=16384, eager=False):
    spec = (
        None
        if spec_tokens is None
        else types.SimpleNamespace(num_speculative_tokens=spec_tokens)
    )
    return types.SimpleNamespace(
        capture_sizes=capture_sizes,
        speculative_config=spec,
        max_num_seqs=seqs,
        max_num_batched_tokens=tokens,
        enforce_eager=eager,
    )


def test_graph_rows_are_the_captured_batches_in_rows():
    assert aot_keys.graph_rows(_config([1, 2, 4], 5)) == [24, 12, 6]
    assert aot_keys.graph_rows(_config([1, 2], None)) == [2, 1]
    # the DSpark draft's graphs: a batch size's requests, a block each
    assert aot_keys.graph_rows(_config([1, 2, 4], 5), 5) == [20, 10, 5]


def test_graph_rows_stop_at_the_batches_the_scheduler_fills():
    """``ModelRunner`` captures no batch past ``max_schedulable_decode_bs``:
    here 32 tokens of 4 rows a request, 8 requests; or 2 sequences."""
    ladder = [1, 2, 4, 8, 16, 64]
    assert aot_keys.graph_rows(_config(ladder, 3, tokens=32)) == [32, 16, 8, 4]
    assert aot_keys.graph_rows(_config(ladder, 3, tokens=32), 5) == [40, 20, 10, 5]
    assert aot_keys.graph_rows(_config(ladder, 3, seqs=2)) == [8, 4]


def test_no_graph_rows_under_enforce_eager():
    assert aot_keys.graph_rows(_config([1, 2, 4], 5, eager=True)) == []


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
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)

    def kernels_of(step):
        if step == 3:
            raise MonoUnsupported("LDS")
        return [("k", step), None, "shared"]

    got = aot_keys.start("spec", kernels_of, [1, 3, 2])
    assert got.spec == "spec" and got.keys == [("k", 2), "shared", ("k", 1)]


def test_a_runner_without_keys_still_gets_a_preloader(monkeypatch):
    """No step (``--enforce-eager``) or none served: a started preloader
    holding nothing, so every rank's ``StepKernels`` votes on each step alike
    whatever its own ``kernels_of`` refused."""
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)
    spec = types.SimpleNamespace(what="t")
    assert aot_keys.start(spec, lambda step: ["k"], []).keys == []
    assert aot_keys.start(spec, lambda step: [None], [1]).keys == []


def test_a_preloader_that_cannot_start_leaves_the_runner_to_build(monkeypatch):
    def broken(spec, keys):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(aot_keys, "AotPreloader", broken)
    got = aot_keys.start(types.SimpleNamespace(what="t"), lambda step: ["k"], [1])
    # a preloader holding nothing, not None: the rank still votes
    # (test_a_rank_whose_preload_did_not_start_still_votes)
    assert isinstance(got, NoPreload) and got.launchers(["k"]) is None


def test_a_fault_naming_the_keys_is_raised(monkeypatch):
    """Naming the keys is the plan's arithmetic, alike on every rank: a fault
    there is a bug, raised, not a slow start on every rank logged."""
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)
    with pytest.raises(ZeroDivisionError):
        aot_keys.start(types.SimpleNamespace(what="t"), lambda step: [1 / 0], [1])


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


@dataclasses.dataclass(frozen=True)
class FakePlan:
    """A V4.1 plan: its first key reads the peer embedding (as the draft's
    K1), its widths ``StepPlan.widths``'."""

    name: str
    max_rows: int
    block_rows: int = 0
    embed_peer: bool = False

    def with_scratch_placed(self):
        return self

    def widths(self, sizes):
        block = self.block_rows
        if not block:
            return sorted({s for s in sizes if 0 < s <= self.max_rows})
        return sorted({min(s, self.max_rows) // block * block for s in sizes} - {0})

    def kernels(self, s):
        return [(self.name, "k1", s, self.embed_peer), (self.name, "k2", s)]


def test_runner_keys_take_the_peer_embedding_either_way():
    """The runner binds the peer embedding after the preload starts
    (``_bind_embedding``): where its group can read it
    (``peer_embedding.peer_embedding_fits``), the keys that read it both ways, the
    others once."""
    plan = FakePlan("d", 40, 5)
    assert runner_aot.runner_keys(plan, True)(5) == [
        ("d", "k1", 5, True),
        ("d", "k2", 5),
        ("d", "k1", 5, False),
        ("d", "k2", 5),
    ]
    assert runner_aot.runner_keys(plan, False)(5) == [
        ("d", "k1", 5, False),
        ("d", "k2", 5),
    ]


def test_v41_one_preloader_holds_the_target_and_the_draft(monkeypatch):
    """The target's keys at its graphs' rows its model routes to it
    (``serves``), the DSpark draft's at its blocks: one preloader both take."""
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)
    config = _config([1, 2, 4, 8], 4)
    target, draft = FakePlan("t", 48), FakePlan("d", 40, 5)
    got = runner_aot.start(
        config, [(target, False, lambda rows: rows < 40), (draft, True, None)]
    )
    assert got.spec is runner_aot.KERNELS
    # a step ``(width, runner)``: the draft's (1) first at a width both take
    assert got.keys == [
        key
        for width in (40, 20, 10, 5)
        for key in (
            ("d", "k1", width, True),
            ("d", "k2", width),
            ("d", "k1", width, False),
            *((("t", "k1", width, False), ("t", "k2", width)) if width < 40 else ()),
        )
    ]


def test_v41_preloads_no_key_under_enforce_eager(monkeypatch):
    monkeypatch.setattr(aot_keys, "AotPreloader", FakePreloader)
    config = _config([1, 2, 4, 8], 4, eager=True)
    got = runner_aot.start(config, [(FakePlan("t", 48), False, None)])
    assert got.keys == []


def test_the_k3_steps_are_its_graphs_rows_at_one_query_length():
    # a 3-draft verify: 4 rows a request, within the runner's rows
    config = _config([1, 2, 16, 32], 3)
    assert k3_aot.graph_steps(config, 64) == [(64, 4), (8, 4), (4, 4)]
    # a plain decode: a token a request
    config = _config([1, 2, 64, 128], None)
    assert k3_aot.graph_steps(config, 64) == [(64, 1), (2, 1), (1, 1)]
    # a query length K1 has no build for (``plan.qlen_refusal``): none
    assert k3_aot.graph_steps(_config([1], 16), 64) == []


def test_the_m3_widths_stop_where_the_dispatch_routes_mono():
    assert m3_aot.graph_rows(_config([1, 2, 3, 4], 3), 12) == [12, 8, 4]
    config = _config([*range(1, 9), 16], None)
    assert m3_aot.graph_rows(config, 12) == list(range(8, 0, -1))


def test_the_dsa_indexer_steps_are_its_graphs_rows():
    assert dsa_aot.graph_steps(_config([1, 2], 1)) == [(4, 2), (2, 2)]
    assert dsa_aot.graph_steps(_config([1, 2], None)) == [(2, 1), (1, 1)]
