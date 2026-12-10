# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono framework's host mechanisms that need no GPU: TP agreement, kernel
argument tables, compile-only builds, and the framework's dependency rules."""

import ast
import importlib
import os
import pathlib
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.distributed.group_agreement import group_agree, group_min_each
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.build_gate import elf_refusal
from atom.mono.runtime.compile import (
    compile_only,
    kernel_name,
    kernel_resources,
    scratch_bytes,
)
from atom.mono.runtime.hip_ipc import HipRuntime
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
from dataclasses import dataclass, field

from atom.mono.runtime import kernels, route
from atom.mono.runtime import step_kernels as step_kernels_module
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.step_kernels import StepKernels, StepLaunchers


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
    """A compiled launcher's complete MLIR module and synthetic metadata:
    ``value`` its private segment, ``vgpr_spill`` its VGPR spill count (None:
    a code object without one)."""

    def __init__(
        self,
        value: bytes,
        name: bytes = b"k_s6",
        object_format="bin",
        vgpr_spill: bytes | None = b"\x01",
    ):
        spill = b"" if vgpr_spill is None else b"\xb1.vgpr_spill_count" + vgpr_spill
        self.elf = (
            b"\x7fELF\x02\x01"
            + b"\x9b.private_segment_fixed_size"
            + value
            + spill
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
        self._last_compiled = (
            "key",
            type("Artifact", (), {"_ir_text": self.module_text})(),
        )

    def __call__(self, *args):  # already compiled: the compile-only call is a no-op
        pass


def _launcher_elfs(launcher) -> list[bytes]:
    """A synthetic launcher's code objects, read as
    ``code_objects.launcher_code_objects`` reads a compiled one: none (a
    raise) without a compile."""
    if getattr(launcher, "_last_compiled", None) is None:
        raise RuntimeError(f"{launcher!r}: no compiled binary to read")
    return [launcher.elf]


class FakeCompiledCode:
    """``code_objects.CompiledCode`` without FlyDSL: a key's launcher
    (``kernels.launcher``) held to the gate on its synthetic code object
    (``build_gate.elf_refusal``), its compile recorded in ``compiled`` (the
    synthetic launchers are compiled already); ``fault``: what reading any
    key's code raises instead."""

    def __init__(self, fault: Exception | None = None) -> None:
        self.compiled, self.fault = [], fault

    def gate_refusal(self, key) -> str | None:
        if self.fault is not None:
            raise self.fault
        launcher = kernels.launcher(key)
        self.compiled.append((launcher, kernels.abi(key)))
        return elf_refusal(_launcher_elfs(launcher))

    def kernel_names(self, launcher) -> list[str]:
        return [kernel_name(elf) for elf in _launcher_elfs(launcher)]


@pytest.fixture
def compiled_launcher():
    """A synthetic compiled launcher of ``value`` its private segment;
    ``vgpr_spill``: its VGPR spill count; a private segment without VGPR
    spills is LLVM's orphan spill slot."""

    def make(value: bytes, name: bytes = b"k_s6", vgpr_spill: bytes | None = b"\x01"):
        return _CompiledLauncher(value, name, vgpr_spill=vgpr_spill)

    return make


class _NoArgs:
    @staticmethod
    def zeros():
        return ()


@pytest.fixture
def no_scratch(compiled_launcher):
    return compiled_launcher(b"\x00")


def _code_objects_module():
    """``runtime.code_objects``, which reads a compiled module through
    FlyDSL's MLIR bindings: the current pre-checks unit-tests job does not
    install FlyDSL, so a test of it skips in CI and runs where FlyDSL is."""
    pytest.importorskip("flydsl")
    return importlib.import_module("atom.mono.runtime.code_objects")


@pytest.mark.parametrize(
    "value, size",
    [(b"\x00", 0), (b"\x24", 36), (b"\xcc\x90", 144), (b"\xcd\x14\x8c", 5260)],
)
def test_scratch_bytes_reads_the_code_objects_private_segment(
    compiled_launcher, value, size
):
    elf = compiled_launcher(value).elf
    assert scratch_bytes(elf) == size
    assert kernel_name(elf) == "k_s6"


@pytest.mark.parametrize(
    "value, size",
    [(b"\x00", 0), (b"\x24", 36), (b"\xcc\x90", 144), (b"\xcd\x14\x8c", 5260)],
)
@pytest.mark.parametrize("object_format", ["bin", "fatbin"])
def test_used_scratch_bytes_reads_the_compiled_modules_code_object(
    object_format, value, size
):
    co = _code_objects_module()
    launcher = _CompiledLauncher(value, object_format=object_format)
    assert co.code_objects(launcher.module_text) == [launcher.elf]
    assert co.used_scratch_bytes(launcher) == size
    assert co.kernel_names(launcher) == ["k_s6"]


@pytest.mark.parametrize(
    "private, vgpr_spill, counted",
    [
        # a private segment with VGPRs spilled: scratch the code addresses
        (b"\x24", b"\x05", 36),
        # one without: LLVM's orphan SGPR spill slot, no instruction touches it
        (b"\x24", b"\x00", 0),
        (b"\x00", b"\x05", 0),
        (b"\x00", b"\x00", 0),
        # no spill count in the metadata: the segment counts as used
        (b"\x24", None, 36),
    ],
)
def test_scratch_counts_a_private_segment_only_with_vgprs_spilled(
    compiled_launcher, private, vgpr_spill, counted
):
    launcher = compiled_launcher(private, vgpr_spill=vgpr_spill)
    assert scratch_bytes(launcher.elf) == counted


@pytest.mark.parametrize("object_format", ["bin", "fatbin"])
def test_code_objects_reads_every_binary_and_every_object(object_format):
    co = _code_objects_module()
    first = _CompiledLauncher(b"\x00", b"first", object_format)
    other_target = _CompiledLauncher(b"\x24", b"other_target", object_format)
    other_binary = _CompiledLauncher(b"\x34", b"other_binary", object_format)
    text = (
        "module {"
        f" gpu.binary @a [{first.object_text}, {other_target.object_text}]"
        f" gpu.binary @b [{other_binary.object_text}]"
        " }"
    )
    assert co.code_objects(text) == [first.elf, other_target.elf, other_binary.elf]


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
    co = _code_objects_module()
    launcher = type("Uncompiled", (), {"_last_compiled": None})()
    with pytest.raises(RuntimeError, match="no compiled binary"):
        co.used_scratch_bytes(launcher)


def test_a_launchers_binary_is_its_last_compiles_alone(monkeypatch):
    """A launcher holding two specializations: its code is the one the
    compile just before compiled (FlyDSL's ``_last_compiled``), not every
    artifact of its cache, so a check reads only what it checks."""
    co = _code_objects_module()
    texts = {"old": [b"\x7fELF old"], "new": [b"\x7fELF new"]}
    monkeypatch.setattr(co, "code_objects", texts.__getitem__)
    old, new = (type("Artifact", (), {"_ir_text": t})() for t in ("old", "new"))
    launcher = type(
        "Compiled",
        (),
        {"_mem_cache": {"a": old, "b": new}, "_last_compiled": ("b", new)},
    )()
    assert co.compiled_artifact(launcher) is new
    assert co.launcher_code_objects(launcher) == [b"\x7fELF new"]


@dataclass(frozen=True)
class _TestKey:
    """A test build key: its builder records ``name`` and returns
    ``launcher``, or raises ``error``."""

    name: str
    launcher: object = field(default=None, repr=False)
    error: Exception | None = field(default=None, repr=False)


_BUILT = []


@kernels.builds(_TestKey, _NoArgs)
def _build_test_key(key: _TestKey):
    _BUILT.append(key.name)
    if key.error is not None:
        raise key.error
    return key.launcher


@pytest.fixture(autouse=True)
def _fresh_launchers():
    """Every test builds its keys anew (``kernels.launcher`` holds a key's
    launcher for the process)."""
    kernels.launcher.cache_clear()
    _BUILT.clear()


def _step(*keys):
    """A ``kernels(step)`` naming ``keys`` at every step."""
    return lambda step: list(keys)


def test_a_step_is_named_built_and_compiled_once(no_scratch):
    named = []
    key = _TestKey("k6", no_scratch)

    def kernels_of(step):
        named.append(step)
        return [key, key]

    steps = StepKernels(kernels_of, None, "test", FakeCompiledCode())
    assert steps.prepare(6) and steps.prepare(6)
    assert named == [6] and _BUILT == ["k6"]
    assert dict(steps[6]) == {key: no_scratch}


def test_a_step_takes_any_hashable_key(no_scratch):
    steps = StepKernels(
        _step(_TestKey("k", no_scratch)), None, "test", FakeCompiledCode()
    )
    assert steps.prepare((16, 4)) and (16, 4) in steps._held


def test_a_step_names_its_keys_alike_whatever_order_they_come_in(no_scratch):
    """Every rank takes the keys in one order (``repr``), so each rank's share
    of the compiles is the same whatever order the model names them in."""
    keys = [_TestKey(n, no_scratch) for n in ("c", "a", "b")]
    forward = StepKernels(_step(*keys), None, "test", FakeCompiledCode())._keys(6)
    backward = StepKernels(
        _step(*reversed(keys)), None, "test", FakeCompiledCode()
    )._keys(6)
    assert forward == backward == sorted(keys, key=repr)


def test_each_rank_compiles_its_own_share_of_a_step_first(monkeypatch):
    """Rank r of w compiles every w-th kernel from r first (the ranks side by
    side, not queued on one cache lock), then loads all of them."""
    monkeypatch.setattr(step_kernels_module.dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(step_kernels_module.dist, "get_world_size", lambda group: 3)
    steps = StepKernels(_step(), object(), "test", FakeCompiledCode())
    assert steps._share(list(range(7))) == [1, 4]
    assert StepKernels(_step(), None, "test", FakeCompiledCode())._share([0, 1]) == [
        0,
        1,
    ]


def test_a_step_launchers_hold_only_the_keys_it_named(no_scratch):
    """A forward looking up a key its step did not name raises: no launcher
    the gate never saw runs."""
    named = _TestKey("named", no_scratch)
    steps = StepKernels(_step(named), None, "test", FakeCompiledCode())
    assert steps.prepare(6)
    launchers = steps[6]
    assert isinstance(launchers, StepLaunchers) and launchers[named] is no_scratch
    with pytest.raises(KeyError):
        launchers[_TestKey("other", no_scratch)]
    with pytest.raises(TypeError):
        launchers[named] = no_scratch


def test_a_key_type_without_a_builder_is_an_error():
    @dataclass(frozen=True)
    class Unregistered:
        rows: int

    with pytest.raises(TypeError, match="no mono kernel builder registered"):
        kernels.abi(Unregistered(6))
    with pytest.raises(TypeError, match="no mono kernel builder registered"):
        kernels.launcher(Unregistered(6))
    with pytest.raises(ValueError, match="already has a builder"):
        kernels.builds(_TestKey, _NoArgs)(_build_test_key)


def test_a_step_naming_an_unregistered_key_raises_on_every_rank():
    """A key without a builder is a fault in the model's enumeration, not a
    step to refuse: ``prepare`` raises instead of taking the original path."""

    @dataclass(frozen=True)
    class Unregistered:
        rows: int

    steps = StepKernels(_step(Unregistered(6)), None, "test", FakeCompiledCode())
    with pytest.raises(TypeError, match="no mono kernel builder registered"):
        steps.prepare(6)


def test_an_enumeration_fault_raises_instead_of_refusing(monkeypatch):
    """``kernels(step)`` raising anything but ``MonoUnsupported`` raises out of
    ``prepare`` on the rank it raised on, and (the first vote's verdict 2) on
    every other rank too."""

    def broken(step):
        raise ValueError("a plan bug")

    with pytest.raises(ValueError, match="a plan bug"):
        StepKernels(broken, None, "test", FakeCompiledCode()).prepare(6)
    # another rank's enumeration faulted: this rank's own named fine
    monkeypatch.setattr(step_kernels_module, "group_max", lambda verdict, group: 2)
    steps = StepKernels(_step(_TestKey("k")), object(), "test", FakeCompiledCode())
    monkeypatch.setattr(steps, "_share", lambda built: built)
    with pytest.raises(RuntimeError, match="failed on another rank"):
        steps.prepare(6)


def test_a_step_the_model_refuses_while_naming_it_is_refused(caplog):
    """``kernels(step)`` raising ``MonoUnsupported`` (a build that cannot fit)
    refuses the step with that reason as a warning, not a traceback."""

    def refuses(step):
        raise MonoUnsupported("K1's KDA stage needs 200000 B of LDS")

    steps = StepKernels(refuses, None, "test", FakeCompiledCode())
    with caplog.at_level("WARNING", logger="atom"):
        assert not steps.prepare(64) and not steps.prepare(64)
    assert "step 64 refused: K1's KDA stage needs 200000 B of LDS" in caplog.text
    assert "Traceback" not in caplog.text


def test_a_step_another_ranks_gate_refused_is_refused_here(monkeypatch, no_scratch):
    """A rank whose gate passed its own kernels still refuses the step another
    rank's gate refused (a build's ISA may differ between processes): every
    rank takes the original path alike, nothing rebuilt."""
    votes = []

    def agree(ok, group):
        votes.append(ok)
        return False  # the other rank refused at the gate

    monkeypatch.setattr(step_kernels_module, "group_agree", agree)
    monkeypatch.setattr(step_kernels_module, "group_max", lambda verdict, g: verdict)
    steps = StepKernels(
        _step(_TestKey("k6", no_scratch)), object(), "test", FakeCompiledCode()
    )
    monkeypatch.setattr(steps, "_share", lambda built: built)
    assert not steps.prepare(6) and not steps.prepare(6)
    assert votes == [True] and _BUILT == ["k6"]


def test_a_built_step_logs_its_kernels_names(caplog, compiled_launcher):
    keys = [
        _TestKey(n.decode(), compiled_launcher(b"\x00", n))
        for n in (b"post_s6", b"pre_s6")
    ]
    steps = StepKernels(_step(*keys), None, "test", FakeCompiledCode())
    with caplog.at_level("INFO", logger="atom"):
        assert steps.prepare(103)
    assert "test: step 103 kernels built: post_s6, pre_s6" in caplog.text


def test_a_step_that_fails_to_build_is_not_kept(no_scratch):
    steps = StepKernels(
        _step(_TestKey("k", error=RuntimeError("trace error"))),
        None,
        "test",
        FakeCompiledCode(),
    )
    assert not steps.prepare(12)
    with pytest.raises(KeyError):
        steps[12]


def test_a_refused_step_is_not_built_again():
    steps = StepKernels(
        _step(_TestKey("k48", error=ValueError("LDS outgrows a CU's"))),
        None,
        "test",
        FakeCompiledCode(),
    )
    assert not steps.prepare(48) and not steps.prepare(48)
    assert _BUILT == ["k48"]


def test_a_build_that_refuses_is_logged_by_its_reason(caplog):
    """A builder raising ``MonoUnsupported`` refuses the step with that reason
    as a warning, not a traceback."""
    why = MonoUnsupported("512 indexer CTAs cannot all reside")
    steps = StepKernels(
        _step(_TestKey("ix", error=why)), None, "test", FakeCompiledCode()
    )
    with caplog.at_level("WARNING", logger="atom"):
        assert not steps.prepare(64)
    assert "step 64 refused: 512 indexer CTAs cannot all reside" in caplog.text
    assert "Traceback" not in caplog.text


def test_a_kernel_with_scratch_refuses_its_step_with_a_warning(
    caplog, compiled_launcher, no_scratch
):
    keys = [
        _TestKey("ok", no_scratch),
        _TestKey("post_s48", compiled_launcher(b"\x34", b"post_s48")),
    ]
    steps = StepKernels(_step(*keys), None, "test", FakeCompiledCode())
    with caplog.at_level("WARNING", logger="atom"):
        assert not steps.prepare(48) and not steps.prepare(48)
    assert sorted(_BUILT) == ["ok", "post_s48"]
    assert "post_s48 needs 52 B of scratch" in caplog.text
    with pytest.raises(KeyError):
        steps[48]


def test_a_private_segment_without_vgpr_spills_serves_its_step(
    compiled_launcher, no_scratch
):
    orphan = compiled_launcher(b"\x24", b"post_s12", vgpr_spill=b"\x00")
    steps = StepKernels(
        _step(_TestKey("ok", no_scratch), _TestKey("orphan", orphan)),
        None,
        "test",
        FakeCompiledCode(),
    )
    assert steps.prepare(12)
    assert len(steps[12]) == 2


def test_a_spilled_kernel_refuses_its_step_without_a_rebuild(
    caplog, compiled_launcher, no_scratch
):
    """A spill refuses the step on its first build: it takes the original
    path, nothing compiled again."""
    spill = compiled_launcher(b"\x18", b"pre_s56")
    steps = StepKernels(
        _step(_TestKey("ok", no_scratch), _TestKey("pre_s56", spill)),
        None,
        "test",
        FakeCompiledCode(),
    )
    with caplog.at_level("INFO", logger="atom"):
        assert not steps.prepare(56) and not steps.prepare(56)
    assert sorted(_BUILT) == ["ok", "pre_s56"]
    assert "pre_s56 needs 24 B of scratch" in caplog.text
    assert "kernels built" not in caplog.text


def test_a_key_type_may_name_each_keys_abi():
    @dataclass(frozen=True)
    class Wide:
        wide: bool

    narrow_abi, wide_abi = KernelAbi(("x",)), KernelAbi(("x", "y"))
    of_key = kernels.AbiOfKey(lambda key: wide_abi if key.wide else narrow_abi)
    kernels.builds(Wide, of_key)(lambda key: None)
    assert kernels.abi(Wide(True)) is wide_abi
    assert kernels.abi(Wide(False)) is narrow_abi


def test_a_refused_launch_beside_the_layers_refuses_its_step(
    caplog, compiled_launcher, no_scratch
):
    """A launch beside the layers the gate refuses: nothing is left out or
    rebuilt, the step takes the original path."""
    side = compiled_launcher(b"\x18", b"head_s6")
    steps = StepKernels(
        _step(_TestKey("layer", no_scratch), _TestKey("head", side)),
        None,
        "test",
        FakeCompiledCode(),
    )
    with caplog.at_level("WARNING", logger="atom"):
        assert not steps.prepare(6)
    assert "head_s6 needs 24 B of scratch" in caplog.text


def test_an_unreadable_binary_refuses_its_step_instead_of_raising(
    caplog, compiled_launcher
):
    """A launcher whose binary cannot be read (no compiled artifact) is a build
    failure every rank agrees on, not an exception out of ``prepare``."""
    unread = compiled_launcher(b"\x00")
    unread._last_compiled = None
    steps = StepKernels(
        _step(_TestKey("unread", unread)), None, "test", FakeCompiledCode()
    )
    with caplog.at_level("ERROR", logger="atom"):
        assert not steps.prepare(8)
    assert "loading or checking step 8's kernels failed" in caplog.text


def test_a_check_failing_on_one_rank_is_agreed_before_any_other_collective(
    monkeypatch, no_scratch
):
    """A rank whose gate raised votes its build down right there, with every
    other rank: none leaves ``prepare`` with its build while it does not."""
    votes = []

    def agree(ok, group):
        votes.append(ok)
        return ok

    monkeypatch.setattr(step_kernels_module, "group_agree", agree)
    unreadable = FakeCompiledCode(fault=RuntimeError("no gpu.binary object"))
    steps = StepKernels(_step(_TestKey("k", no_scratch)), None, "test", unreadable)
    assert not steps.prepare(6)
    assert votes == [False]


def test_a_step_without_a_kernel_refuses(caplog):
    """No kernel to compile is no build to vouch for: an empty step must not
    pass for one whose kernels all checked out."""
    steps = StepKernels(_step(), None, "test", FakeCompiledCode())
    with caplog.at_level("WARNING", logger="atom"):
        assert not steps.prepare(8)
    assert "the step has no kernel" in caplog.text


def test_every_kernel_of_a_step_passes_the_gate(compiled_launcher):
    keys = [
        _TestKey(n.decode(), compiled_launcher(b"\x00", n))
        for n in (b"post_s6", b"pre_s6")
    ]
    compiled_code = FakeCompiledCode()
    steps = StepKernels(_step(*keys), None, "test", compiled_code)
    assert steps.prepare(6)
    assert compiled_code.compiled == [(key.launcher, _NoArgs) for key in keys]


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


@pytest.mark.parametrize("fails_here", [True, False])
def test_a_peer_buffer_allocation_failing_on_a_rank_is_agreed_before_the_exchange(
    monkeypatch, fails_here
):
    """A rank whose allocation or handle export failed votes the buffer down
    before any rank enters the handle exchange, which would otherwise wait
    for it for ever: every rank refuses (``MonoUnsupported``)."""
    pytest.importorskip("flydsl", reason="the step fence's size is step_begin's")
    from atom.mono.runtime import peer_memory

    votes = []

    def alloc(nbytes):
        if fails_here:
            raise RuntimeError("hipExtMallocWithFlags: out of memory")
        return 0x10000

    class Heap:
        def get_mem_handle_bytes(self, address):
            return b"handle"

        def gather_object_list_via_broadcast(self, group, handle):
            raise AssertionError("the exchange entered after a failed allocation")

    def agree(ok, group):
        votes.append(ok)
        return False  # this rank's or another's failure

    monkeypatch.setattr(peer_memory, "alloc_uncached", alloc)
    monkeypatch.setattr(peer_memory, "DeviceBytes", lambda at, n: torch.zeros(0))
    monkeypatch.setattr(peer_memory, "ipc_heap", Heap)
    monkeypatch.setattr(peer_memory, "group_agree", agree)
    with pytest.raises(MonoUnsupported, match="allocation failed"):
        PeerBuffer(64, object(), 0, 2, torch.device("cpu"))
    assert votes == [not fails_here]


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
