# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono framework's host mechanisms that need no GPU: TP agreement, kernel
argument tables, compile-only builds, and the framework's dependency rules."""

import ast
import os
import pathlib
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.distributed.group_agreement import group_agree, group_min_each
from atom.mono.runtime import compile as compile_module
from atom.mono.runtime import isa as isa_module
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.compile import (
    compile_only,
    kernel_names,
    kernel_resources,
    used_scratch_bytes,
)
from atom.mono.runtime.hip_ipc import HipRuntime
from atom.mono.runtime.isa import code_objects
from atom.mono.runtime.peer_memory import PeerBuffer

# FlyDSL's compile-only switch, which compile_only() sets
COMPILE_ONLY = "COMPILE_ONLY"
# FlyDSL's location depth, which srcloc.scoped() sets
DEPTH_ENV = "FLYDSL_DEBUG_MAX_LOC_DEPTH"
FRAMEWORK = pathlib.Path(__file__).resolve().parents[1] / "atom" / "mono"


class _Kernel:
    """What ``@flyc.kernel`` leaves: the Python function as ``_func``."""

    def __init__(self, fn):
        self._func = fn


class _Launcher:
    """What ``@flyc.jit`` leaves: the Python function as ``func``."""

    def __init__(self, fn):
        self.func = fn


def test_pack_orders_by_name():
    abi = KernelAbi(("a", "b", "c"))
    assert abi.pack({"c": 3, "a": 1, "b": 2}) == [1, 2, 3]
    assert abi.zeros() == [0, 0, 0]


@pytest.mark.parametrize(
    "values",
    [{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 3, "d": 4}, {"a": 1, "b": 2, "d": 4}],
)
def test_pack_rejects_a_missing_or_unexpected_name(values):
    with pytest.raises(TypeError, match="ABI mismatch"):
        KernelAbi(("a", "b", "c")).pack(values)


def test_check_accepts_matching_signatures():
    def kernel(a, b):
        pass

    def launcher(a, b, stream=None):
        pass

    KernelAbi(("a", "b")).check(_Kernel(kernel), _Launcher(launcher))


def test_check_rejects_a_reordered_kernel():
    def kernel(b, a):
        pass

    def launcher(a, b, stream=None):
        pass

    with pytest.raises(TypeError, match="kernel parameters"):
        KernelAbi(("a", "b")).check(_Kernel(kernel), _Launcher(launcher))


def test_check_rejects_a_launcher_without_stream():
    def kernel(a, b):
        pass

    def launcher(a, b):
        pass

    with pytest.raises(TypeError, match="launcher parameters"):
        KernelAbi(("a", "b")).check(_Kernel(kernel), _Launcher(launcher))


@pytest.mark.parametrize("before", [None, "0"])
def test_compile_only_is_scoped(monkeypatch, before):
    if before is None:
        monkeypatch.delenv(COMPILE_ONLY, raising=False)
    else:
        monkeypatch.setenv(COMPILE_ONLY, before)
    with pytest.raises(RuntimeError), compile_only():
        assert os.environ[COMPILE_ONLY] == "1"
        raise RuntimeError
    assert os.environ.get(COMPILE_ONLY) == before


def test_agree_alone():
    assert group_agree(True, None) and not group_agree(False, None)


def _agree_worker(rank, world, init, refuser, out):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    out[rank] = group_agree(rank != refuser, dist.group.WORLD)
    dist.destroy_process_group()


@pytest.mark.parametrize("refuser", [None, 0, 2])
def test_one_refusing_rank_turns_every_rank_down(refuser):
    world = 3
    with tempfile.TemporaryDirectory() as d:
        out = mp.Manager().dict()
        mp.spawn(
            _agree_worker,
            args=(world, f"file://{d}/store", refuser, out),
            nprocs=world,
            join=True,
        )
    assert dict(out) == {r: refuser is None for r in range(world)}


def _min_each_worker(rank, world, init, out):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    out[rank] = group_min_each((rank, -rank, 7), dist.group.WORLD)
    dist.destroy_process_group()


def test_each_position_is_decided_on_its_own_in_one_collective():
    world = 3
    with tempfile.TemporaryDirectory() as d:
        out = mp.Manager().dict()
        mp.spawn(
            _min_each_worker,
            args=(world, f"file://{d}/store", out),
            nprocs=world,
            join=True,
        )
    assert dict(out) == {r: (0, -2, 7) for r in range(world)}
    assert group_min_each((3, 1), None) == (3, 1)


def _module_files():
    return sorted(FRAMEWORK.rglob("*.py"))


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_framework_imports_no_model(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            assert not name.startswith("atom.models"), f"{path.name} imports {name}"


def test_the_framework_package_is_found():
    # the parametrized rule above passes vacuously on an empty glob
    assert _module_files(), FRAMEWORK


# --------------------------------------------------------------- shared runner parts
from atom.mono.runtime import route
from atom.mono.runtime import widths as widths_module
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.widths import WidthBuilds


def test_bind_agreed_reraises_this_ranks_refusal():
    def refuse():
        raise MonoUnsupported("no drafter")

    with pytest.raises(MonoUnsupported, match="no drafter"):
        bind_agreed(refuse, None)
    bind_agreed(lambda: None, None)


def test_bind_agreed_converts_other_failures_to_refusal():
    """A non-refusal failure must still leave every rank on the same path.

    Peers only ever see MonoUnsupported, so a rank whose bind raised something
    else -- an OOM, typically -- has to refuse the same way instead of dying
    alone with an exception LazyRunner does not catch."""

    def oom():
        raise torch.OutOfMemoryError("out of memory")

    with pytest.raises(MonoUnsupported, match="OutOfMemoryError: out of memory"):
        bind_agreed(oom, None)


class _CompiledLauncher:
    """A compiled launcher's complete MLIR module and synthetic metadata."""

    def __init__(self, value: bytes, name: bytes = b"k_s6", object_format="bin"):
        self.elf = (
            b"\x7fELF\x02\x01"
            + b"\x9b.private_segment_fixed_size"
            + value
            + b"\xa7.symbol"
            + bytes([0xA0 | len(name) + 3])
            + name
            + b".kd\x00"
        )
        escaped = "".join(f"\\{byte:02X}" for byte in self.elf)
        prefix = "bin = " if object_format == "bin" else ""
        self.object_text = (
            f'#gpu.object<#rocdl.target<chip = "gfx950">, {prefix}"{escaped}">'
        )
        self.module_text = f"module {{ gpu.binary @m [{self.object_text}] }}"
        self._mem_cache = {
            "key": type("Artifact", (), {"_ir_text": self.module_text})()
        }

    def __call__(self, *args):  # already compiled: the compile-only call is a no-op
        pass


@pytest.fixture
def full_wave_checked(monkeypatch):
    """The synthetic code is no code to disassemble: ``WidthBuilds``' build
    gate (``full_wave.compile_checked``) records each launcher it checks here
    instead."""
    checked = []
    monkeypatch.setattr(
        widths_module,
        "compile_checked",
        lambda launcher, abi: checked.append((launcher, abi)),
    )
    return checked


@pytest.fixture
def compiled_launcher(monkeypatch, full_wave_checked):
    """Mock only extraction so metadata and width tests also run without FlyDSL.
    ``addresses``: whether the synthetic code has a scratch instruction (the
    disassembly ``used_scratch_bytes`` reads); a private segment no
    instruction addresses is LLVM's orphan spill slot."""
    elfs = {}
    addressing = {}
    monkeypatch.setattr(isa_module, "code_objects", lambda text: [elfs[text]])
    monkeypatch.setattr(compile_module, "_addresses_scratch", addressing.__getitem__)

    def make(value: bytes, name: bytes = b"k_s6", addresses: bool = True):
        launcher = _CompiledLauncher(value, name)
        elfs[launcher.module_text] = launcher.elf
        addressing[launcher.elf] = addresses
        return launcher

    return make


class _NoArgs:
    @staticmethod
    def zeros():
        return ()


@pytest.fixture
def no_scratch(compiled_launcher):
    return compiled_launcher(b"\x00")


@pytest.mark.parametrize(
    "value, size",
    [(b"\x00", 0), (b"\x24", 36), (b"\xcc\x90", 144), (b"\xcd\x14\x8c", 5260)],
)
@pytest.mark.parametrize("reader", ["metadata", "bin", "fatbin"])
def test_used_scratch_bytes_reads_the_code_objects_private_segment(
    request, monkeypatch, reader, value, size
):
    if reader == "metadata":
        launcher = request.getfixturevalue("compiled_launcher")(value)
    else:
        # The current pre-checks unit-tests job does not install FlyDSL, so
        # these Binary/Fatbin parameters skip in CI. They are exercised by
        # manual runs in a FlyDSL-enabled environment, not a CI parser gate.
        pytest.importorskip("flydsl")
        launcher = _CompiledLauncher(value, object_format=reader)
        assert code_objects(launcher.module_text) == [launcher.elf]
        # the synthetic code is no code to disassemble: its segment addressed
        monkeypatch.setattr(compile_module, "_addresses_scratch", lambda elf: True)
    assert used_scratch_bytes(launcher) == size
    assert kernel_names(launcher) == ["k_s6"]


@pytest.mark.parametrize("object_format", ["bin", "fatbin"])
def test_code_objects_reads_every_binary_and_every_object(object_format):
    # Like the real-parser parameters above, this runs manually with FlyDSL;
    # the current pre-checks unit-tests job skips it rather than guarding it.
    pytest.importorskip("flydsl")
    first = _CompiledLauncher(b"\x00", b"first", object_format)
    other_target = _CompiledLauncher(b"\x24", b"other_target", object_format)
    other_binary = _CompiledLauncher(b"\x34", b"other_binary", object_format)
    text = (
        "module {"
        f" gpu.binary @a [{first.object_text}, {other_target.object_text}]"
        f" gpu.binary @b [{other_binary.object_text}]"
        " }"
    )
    assert code_objects(text) == [first.elf, other_target.elf, other_binary.elf]


def _note(key: bytes, value: bytes) -> bytes:
    return bytes([0xA0 | len(key)]) + key + value


@pytest.mark.parametrize(
    "symbol, name",
    [
        (b"_ZN4atom12v41_layer_s6E.kd", "atom::v41_layer_s6"),
        (b"plain_kernel.kd", "plain_kernel"),
    ],
)
def test_kernel_resources_reads_name_registers_scratch_lds_and_spills(symbol, name):
    elf = b"\x7fELF" + b"".join(
        [
            _note(b".vgpr_count", b"\xcc\x9d"),
            _note(b".sgpr_count", b"\x6a"),
            _note(b".private_segment_fixed_size", b"\x00"),
            _note(b".group_segment_fixed_size", b"\xce\x00\x01\x84\xa0"),
            _note(b".sgpr_spill_count", b"\xcc\x8d"),
            b"\xa7.symbol" + b"\xd9" + bytes([len(symbol)]) + symbol,
        ]
    )
    assert kernel_resources(elf) == {
        "name": name, "vgpr": 157, "sgpr": 106, "scratch": 0, "lds": 99488,
        "vgpr_spill": None, "sgpr_spill": 141,
    }  # fmt: skip


def test_used_scratch_bytes_refuses_a_launcher_without_a_binary():
    launcher = type("Uncompiled", (), {"_mem_cache": {}})()
    with pytest.raises(RuntimeError, match="no compiled binary"):
        used_scratch_bytes(launcher)


def test_a_width_is_built_and_compiled_once(no_scratch):
    built, compiled = [], []

    def build(rows):
        built.append(rows)
        return f"k{rows}"

    def kernels(k):
        compiled.append(k)
        return [(no_scratch, _NoArgs)]

    widths = WidthBuilds(build, kernels, None, "test")
    assert widths.prepare(6) and widths.prepare(6)
    assert built == [6] and compiled == ["k6"] and widths[6] == "k6"


def test_each_rank_compiles_its_own_share_of_a_width_first(monkeypatch):
    """Rank r of w compiles every w-th kernel from r first (the ranks side by
    side, not queued on one cache lock), then loads all of them."""
    monkeypatch.setattr(widths_module.dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(widths_module.dist, "get_world_size", lambda group: 3)
    widths = WidthBuilds(lambda key: key, lambda k: [], object(), "test")
    assert widths._share(list(range(7))) == [1, 4]
    assert WidthBuilds(lambda key: key, lambda k: [], None, "test")._share([0, 1]) == [
        0,
        1,
    ]


def test_a_lean_rebuild_leaves_out_what_any_rank_spilled(monkeypatch):
    """A rank whose own kernels did not spill still leaves out the ones at the
    places another rank's spilled: every rank rebuilds into one structure."""

    def all_gather_object(every, places, group):
        every[:] = [places, {1}]  # the other rank spilled the second kernel

    monkeypatch.setattr(widths_module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(widths_module.dist, "all_gather_object", all_gather_object)
    widths = WidthBuilds(lambda key: key, lambda k: [], object(), "test")
    a, b, c = object(), object(), object()
    assert widths._spilled_anywhere({a: 0, b: 0, c: 52}) == [b, c]


def test_a_built_width_logs_its_kernels_names(caplog, compiled_launcher):
    launchers = [compiled_launcher(b"\x00", n) for n in (b"post_s6", b"pre_s6")]
    widths = WidthBuilds(
        lambda key: key, lambda k: [(x, _NoArgs) for x in launchers], None, "test"
    )
    with caplog.at_level("INFO", logger="atom"):
        assert widths.prepare(103)
    assert "test kernels built: post_s6, pre_s6" in caplog.text


def test_a_width_that_fails_to_build_is_not_kept(no_scratch):
    def build(rows):
        raise RuntimeError("trace error")

    widths = WidthBuilds(build, lambda k: [(no_scratch, _NoArgs)], None, "test")
    assert not widths.prepare(12)
    with pytest.raises(KeyError):
        widths[12]


def test_a_refused_width_is_not_built_again(no_scratch):
    tries = []

    def build(rows):
        tries.append(rows)
        raise ValueError("LDS outgrows a CU's")

    widths = WidthBuilds(build, lambda k: [(no_scratch, _NoArgs)], None, "test")
    assert not widths.prepare(48) and not widths.prepare(48)
    assert tries == [48]


def test_a_kernel_with_scratch_refuses_its_width_with_a_warning(
    caplog, compiled_launcher, no_scratch
):
    tries = []

    def build(rows):
        tries.append(rows)
        return f"k{rows}"

    widths = WidthBuilds(
        build,
        lambda k: [
            (no_scratch, _NoArgs),
            (compiled_launcher(b"\x34", b"post_s48"), _NoArgs),
        ],
        None,
        "test",
    )
    with caplog.at_level("WARNING", logger="atom"):
        assert not widths.prepare(48) and not widths.prepare(48)
    assert tries == [48]
    assert "post_s48 needs 52 B of scratch" in caplog.text
    with pytest.raises(KeyError):
        widths[48]


def test_a_private_segment_no_instruction_addresses_serves_its_width(
    compiled_launcher, no_scratch
):
    orphan = compiled_launcher(b"\x24", b"post_s12", addresses=False)
    widths = WidthBuilds(
        lambda rows: f"k{rows}",
        lambda k: [(no_scratch, _NoArgs), (orphan, _NoArgs)],
        None,
        "test",
    )
    assert widths.prepare(12)
    assert widths[12] is not None


def test_a_spilled_kernel_is_rebuilt_lean_and_its_width_served(
    caplog, compiled_launcher, no_scratch
):
    spill = compiled_launcher(b"\x18", b"pre_s56")
    lean_calls = []

    def lean(built, spilled):
        lean_calls.append((built, spilled))
        return "lean"

    widths = WidthBuilds(
        lambda key: "fat",
        lambda k: [(no_scratch, _NoArgs)] + ([(spill, _NoArgs)] if k == "fat" else []),
        None,
        "test",
        lean=lean,
    )
    with caplog.at_level("INFO", logger="atom"):
        assert widths.prepare(56)
    assert lean_calls == [("fat", [spill])] and widths[56] == "lean"
    assert "pre_s56 need scratch, rebuilt lean" in caplog.text


def test_a_lean_rebuild_that_still_spills_refuses_its_width(caplog, compiled_launcher):
    spill = compiled_launcher(b"\x18", b"pre_s56")
    widths = WidthBuilds(
        lambda key: "fat",
        lambda k: [(spill, _NoArgs)],
        None,
        "test",
        lean=lambda built, spilled: "lean",
    )
    with caplog.at_level("WARNING", logger="atom"):
        assert not widths.prepare(56)
    assert "pre_s56 needs 24 B of scratch" in caplog.text


def test_a_spill_with_nothing_leaner_refuses_without_a_rebuild(
    caplog, compiled_launcher
):
    """``lean`` None (a K2 or indexer spill: no K1 build to restage) refuses
    the width on the first build, not after compiling the same one again."""
    spill = compiled_launcher(b"\x18", b"post_s56")
    builds = []

    def build(key):
        builds.append(key)
        return "fat"

    widths = WidthBuilds(
        build, lambda k: [(spill, _NoArgs)], None, "test", lean=lambda b, s: None
    )
    with caplog.at_level("INFO", logger="atom"):
        assert not widths.prepare(56)
    assert builds == [56]
    assert "rebuilt lean" not in caplog.text
    assert "post_s56 needs 24 B of scratch" in caplog.text


def test_a_build_that_refuses_is_logged_by_its_reason(caplog):
    """``build`` raising ``MonoUnsupported`` (a width that cannot fit) refuses
    the width with that reason as a warning, not a traceback."""

    def build(key):
        raise MonoUnsupported("K1's KDA stage needs 200000 B of LDS")

    widths = WidthBuilds(build, lambda k: [], None, "test")
    with caplog.at_level("WARNING", logger="atom"):
        assert not widths.prepare(64)
    assert "width 64 refused: K1's KDA stage needs 200000 B of LDS" in caplog.text
    assert "Traceback" not in caplog.text


def test_an_unreadable_binary_refuses_its_width_instead_of_raising(
    caplog, compiled_launcher
):
    """A launcher whose binary cannot be read (no compiled artifact) is a build
    failure every rank agrees on, not an exception out of ``prepare``."""
    unread = compiled_launcher(b"\x00")
    unread._mem_cache = {}
    widths = WidthBuilds(
        lambda key: "built", lambda k: [(unread, _NoArgs)], None, "test"
    )
    with caplog.at_level("ERROR", logger="atom"):
        assert not widths.prepare(8)
    assert "loading or checking the width-8 kernels failed" in caplog.text


def test_a_build_without_a_kernel_refuses_its_width(caplog):
    """No kernel to compile is no build to vouch for: an empty build must not
    pass for one whose kernels all checked out."""
    widths = WidthBuilds(lambda key: "built", lambda k: [], None, "test")
    with caplog.at_level("ERROR", logger="atom"):
        assert not widths.prepare(8)
    assert "the build has no kernel" in caplog.text


def test_every_kernel_of_a_width_has_its_whole_wave_reductions_checked(
    full_wave_checked, compiled_launcher
):
    launchers = [compiled_launcher(b"\x00", n) for n in (b"post_s6", b"pre_s6")]
    widths = WidthBuilds(
        lambda key: key, lambda k: [(x, _NoArgs) for x in launchers], None, "test"
    )
    assert widths.prepare(6)
    assert [launcher for launcher, _ in full_wave_checked] == launchers


def test_a_kernel_failing_the_whole_wave_check_refuses_its_width(
    caplog, monkeypatch, no_scratch
):
    def partial(launcher, abi):
        raise RuntimeError("lane_max at 0x1a0 under a partial exec mask")

    monkeypatch.setattr(widths_module, "compile_checked", partial)
    widths = WidthBuilds(
        lambda key: key, lambda k: [(no_scratch, _NoArgs)], None, "test"
    )
    with caplog.at_level("ERROR", logger="atom"):
        assert not widths.prepare(6)
    assert "under a partial exec mask" in caplog.text


class _Runner:
    def __init__(self, ok=True):
        self.ok = ok

    def prepare(self, rows):
        return self.ok


def test_lazy_runner_waits_out_a_capture(monkeypatch):
    capturing = [True]
    monkeypatch.setattr(
        route.torch.cuda, "is_current_stream_capturing", lambda: capturing[0]
    )
    mono = route.LazyRunner(_Runner, "test")
    assert not mono.ready(6) and mono.runner is None and mono.enabled
    capturing[0] = False
    assert mono.ready(6) and mono.runner is not None


def test_lazy_runner_create_refusal_is_for_good(monkeypatch):
    """A `create()` refusal is a deployment verdict: mono cannot serve at all."""
    monkeypatch.setattr(route.torch.cuda, "is_current_stream_capturing", lambda: False)

    def create():
        raise MonoUnsupported("TP 8")

    mono = route.LazyRunner(create, "test")
    assert not mono.ready(6) and not mono.enabled and not mono.ready(6)


def test_lazy_runner_width_refusal_spares_other_widths(monkeypatch):
    """A `prepare(width)` refusal is about that width and nothing else.

    A step padded to an uncaptured width must not take mono away from the
    widths that do build -- the runner stays enabled and a later good width
    still runs.
    """
    monkeypatch.setattr(route.torch.cuda, "is_current_stream_capturing", lambda: False)

    class _ByWidth:
        def prepare(self, rows):
            return rows != 20

    mono = route.LazyRunner(_ByWidth, "test")
    assert not mono.ready(20)  # the padded width is declined
    assert mono.enabled  # ...but mono is not switched off
    assert mono.ready(6)  # ...and a width that builds still runs
    assert not mono.ready(20)  # the refused width stays refused


def test_aiter_stub_teardown_leaves_no_second_copy():
    """Dropping a module must clear its parent's attribute too.

    `sys.modules.pop` alone leaves the parent package bound to the same object,
    so a later import builds a fresh module while attribute access still finds
    the old one -- two copies of every class in it, and a dotted-path
    monkeypatch can reach the copy the test is not holding.
    """
    import sys
    import types

    from tests.aiter_stub import _drop

    pkg = types.ModuleType("fake_pkg")
    sub = types.ModuleType("fake_pkg.sub")
    pkg.sub = sub
    sys.modules["fake_pkg"] = pkg
    sys.modules["fake_pkg.sub"] = sub
    try:
        _drop("fake_pkg.sub")
        assert "fake_pkg.sub" not in sys.modules
        assert not hasattr(pkg, "sub"), "parent still points at the dropped module"
    finally:
        sys.modules.pop("fake_pkg.sub", None)
        sys.modules.pop("fake_pkg", None)


def test_aiter_stub_teardown_spares_modules_that_took_nothing():
    """The teardown must drop poisoned `atom` modules and only those.

    Dropping every `atom` module imported under the stub is the two-copies
    bug from the other end: a caller still holding a module that never
    touched AITER gets a second copy of its classes on the next import.
    `test_scheduler_metrics` hit exactly that -- `engine_core_protocol` has
    no AITER dependency, and pickling an enum member out of it raised
    `PicklingError` once the module had been dropped and re-imported.

    Synthetic modules, so the assertion does not depend on which real module
    some earlier test happened to import first.
    """
    import sys
    import types

    from tests.aiter_stub import stubbed_aiter

    # Force the stub path: with a real AITER present nothing is installed and
    # the sweep under test never runs.
    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "aiter" or name.startswith("aiter.")
    }
    clean = types.ModuleType("atom.took_nothing")
    poisoned = types.ModuleType("atom.took_a_mock")
    # Holds a class *from* the poisoned module and nothing from AITER itself,
    # which is how `engine_core` relates to `async_proc`. Keeping it would
    # leave the stale second copy `conftest.atom_modules_are_imported_once`
    # fails on, so the taint has to reach it transitively.
    importer = types.ModuleType("atom.imports_the_poisoned_one")

    class Borrowed:
        pass

    Borrowed.__module__ = "atom.took_a_mock"
    try:
        with stubbed_aiter():
            import aiter

            poisoned.borrowed = aiter.some_symbol
            poisoned.Borrowed = Borrowed
            importer.Borrowed = Borrowed
            sys.modules["atom.took_nothing"] = clean
            sys.modules["atom.took_a_mock"] = poisoned
            sys.modules["atom.imports_the_poisoned_one"] = importer

        assert (
            sys.modules.get("atom.took_nothing") is clean
        ), "a module that never touched AITER was dropped"
        assert "atom.took_a_mock" not in sys.modules, "a poisoned module survived"
        assert "atom.imports_the_poisoned_one" not in sys.modules, (
            "a module holding a class from a dropped module survived; that is "
            "the stale second copy the conftest guard fails on"
        )
    finally:
        for name in (
            "atom.took_nothing",
            "atom.took_a_mock",
            "atom.imports_the_poisoned_one",
        ):
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _aux_drafter(aux_extract):
    from types import SimpleNamespace

    import torch

    config = SimpleNamespace(dspark_target_layer_ids=(1, 3))
    return SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_hf_config=config),
        _aux_buffers=[torch.zeros(4, 8, dtype=torch.bfloat16) for _ in range(2)],
        aux_extract=aux_extract,
    )


def test_bind_aux_taps_carries_the_drafters_extract():
    from atom.mono.runtime.aux_taps import bind_aux_taps

    def extract(output, layer):
        return output[0]

    taps = bind_aux_taps(_aux_drafter(aux_extract=extract), 8)
    assert taps.layer_ids == (1, 3)
    assert taps.extract is extract


def test_bind_aux_taps_refuses_tapped_layers_without_an_extract():
    """`extract` is required whenever a layer is tapped; only the drafterless
    `AuxTaps((), ())` has none."""
    from atom.mono.runtime.aux_taps import AuxTaps, bind_aux_taps

    for kernel in (None, lambda out, layer: out):
        with pytest.raises(MonoUnsupported, match="no aux extract"):
            bind_aux_taps(_aux_drafter(aux_extract=None), 8, kernel)
    assert AuxTaps((), ()).extract is None


def test_bind_aux_taps_refuses_an_extract_the_kernels_do_not_compute():
    """A runner that writes the taps from its kernels never calls ``extract``,
    so a drafter armed with another one would draft from two features."""
    from atom.mono.runtime.aux_taps import bind_aux_taps
    from atom.mono.runtime.consensus import MonoUnsupported

    def kernel(output, layer):
        return output[0]

    def other(output, layer):
        return output[1]

    with pytest.raises(MonoUnsupported, match="aux extract"):
        bind_aux_taps(_aux_drafter(aux_extract=other), 8, kernel)
    assert bind_aux_taps(_aux_drafter(aux_extract=kernel), 8, kernel).extract is kernel
    # a runner that calls the extract itself takes any
    assert bind_aux_taps(_aux_drafter(aux_extract=other), 8).extract is other


@pytest.mark.parametrize("before", [None, "7"])
def test_srcloc_scoped_keeps_depth_frames_then_flydsls_own_setting(monkeypatch, before):
    pytest.importorskip("flydsl")
    from atom.mono.runtime import srcloc

    if before is None:
        monkeypatch.delenv(DEPTH_ENV, raising=False)
    else:
        monkeypatch.setenv(DEPTH_ENV, before)
    with srcloc.scoped():
        assert os.environ[DEPTH_ENV] == str(srcloc.DEPTH)
    assert os.environ.get(DEPTH_ENV) == before


def test_srcloc_unlocated_captures_no_location_in_any_holder(monkeypatch):
    pytest.importorskip("flydsl")
    from atom.mono.runtime import srcloc

    monkeypatch.delenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", raising=False)
    before = [mod.capture_user_location for mod in srcloc._HOLDERS]
    # restored on an error too
    with pytest.raises(KeyError), srcloc.unlocated():
        for mod in srcloc._HOLDERS:
            assert mod.capture_user_location is srcloc._unknown_location
        raise KeyError
    assert [mod.capture_user_location for mod in srcloc._HOLDERS] == before


def test_srcloc_unlocated_keeps_locations_when_debug_info_is_on(monkeypatch):
    """With debug info the locations are in the binary: ``scoped()``'s
    locations, not none."""
    pytest.importorskip("flydsl")
    from atom.mono.runtime import srcloc

    monkeypatch.setenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", "1")
    monkeypatch.delenv(DEPTH_ENV, raising=False)
    before = [mod.capture_user_location for mod in srcloc._HOLDERS]
    with srcloc.unlocated():
        assert [mod.capture_user_location for mod in srcloc._HOLDERS] == before
        assert os.environ[DEPTH_ENV] == str(srcloc.DEPTH)
    assert DEPTH_ENV not in os.environ


class _FakeHip:
    """The HIP calls ``allocate_uncached`` makes, recorded in order."""

    def __init__(self):
        self.calls = []
        for name in (
            "hipIpcGetMemHandle", "hipIpcOpenMemHandle", "hipIpcCloseMemHandle",
            "hipGetErrorString", "hipPointerGetAttribute", "hipFree",
        ):  # fmt: skip
            setattr(self, name, self._call(name))
        self.hipExtMallocWithFlags = self._call("hipExtMallocWithFlags", self._malloc)
        self.hipMemset = self._call("hipMemset")
        self.hipDeviceSynchronize = self._call("hipDeviceSynchronize")

    @staticmethod
    def _malloc(ref, size, flags):
        ref._obj.value = 0x10000

    def _call(self, name, effect=None):
        def call(*args):
            self.calls.append(name)
            if effect is not None:
                effect(*args)
            return 0

        return call


def test_uncached_allocation_returns_once_its_zeros_landed():
    """A peer writes into the buffer as soon as it holds the handle: the
    device is synchronized after the fill, before the address is handed out."""
    hip = _FakeHip()
    assert HipRuntime(hip).allocate_uncached(100) == 0x10000
    assert hip.calls == ["hipExtMallocWithFlags", "hipMemset", "hipDeviceSynchronize"]


def _peers_of(ranks: int) -> PeerBuffer:
    peers = object.__new__(PeerBuffer)
    peers.addresses = torch.zeros(ranks, dtype=torch.int64)
    return peers


def test_a_build_over_the_peer_groups_ranks_is_accepted():
    _peers_of(8).check_ranks(8, "an 8-rank build")


def test_a_build_over_more_ranks_than_the_peer_group_is_refused():
    """An 8-rank build on a 1-rank group would read 7 peer bases past the
    table."""
    with pytest.raises(
        ValueError, match="read 8 ranks' peer buffers, the peer group holds 1"
    ):
        _peers_of(1).check_ranks(8, "an 8-rank build")
