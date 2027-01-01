# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono framework's host mechanisms that need FlyDSL: reading a compiled
module's code objects (``runtime.code_objects``), FlyDSL's source-location
settings (``runtime.srcloc``) and a peer buffer's step fence (``step_begin``).
The ones that need neither FlyDSL nor a GPU are in
``tests/test_mono_runtime.py``."""

import os

import pytest
import torch
from mono_runtime_helpers import CompiledLauncher

from atom.mono.runtime import code_objects as co
from atom.mono.runtime import peer_memory, srcloc
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.peer_memory import PeerBuffer

# FlyDSL's location depth, which srcloc.scoped() sets
DEPTH_ENV = "FLYDSL_DEBUG_MAX_LOC_DEPTH"


@pytest.mark.parametrize(
    "value, size",
    [(b"\x00", 0), (b"\x24", 36), (b"\xcc\x90", 144), (b"\xcd\x14\x8c", 5260)],
)
@pytest.mark.parametrize("object_format", ["bin", "fatbin"])
def test_used_scratch_bytes_reads_the_compiled_modules_code_object(
    object_format, value, size
):
    launcher = CompiledLauncher(value, object_format=object_format)
    assert co.code_objects(launcher.module_text) == [launcher.elf]
    assert co.used_scratch_bytes(launcher) == size
    assert co.kernel_names(launcher) == ["k_s6"]


@pytest.mark.parametrize("object_format", ["bin", "fatbin"])
def test_code_objects_reads_every_binary_and_every_object(object_format):
    first = CompiledLauncher(b"\x00", b"first", object_format)
    other_target = CompiledLauncher(b"\x24", b"other_target", object_format)
    other_binary = CompiledLauncher(b"\x34", b"other_binary", object_format)
    text = (
        "module {"
        f" gpu.binary @a [{first.object_text}, {other_target.object_text}]"
        f" gpu.binary @b [{other_binary.object_text}]"
        " }"
    )
    assert co.code_objects(text) == [first.elf, other_target.elf, other_binary.elf]


def test_used_scratch_bytes_refuses_a_launcher_without_a_binary():
    launcher = type("Uncompiled", (), {"_last_compiled": None})()
    with pytest.raises(RuntimeError, match="no compiled binary"):
        co.used_scratch_bytes(launcher)


def test_a_launchers_binary_is_its_last_compiles_alone(monkeypatch):
    """A launcher holding two specializations: its code is the one the
    compile just before compiled (FlyDSL's ``_last_compiled``), not every
    artifact of its cache, so a check reads only what it checks."""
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


@pytest.mark.parametrize("before", [None, "7"])
def test_srcloc_scoped_keeps_depth_frames_then_flydsls_own_setting(monkeypatch, before):
    if before is None:
        monkeypatch.delenv(DEPTH_ENV, raising=False)
    else:
        monkeypatch.setenv(DEPTH_ENV, before)
    with srcloc.scoped():
        assert os.environ[DEPTH_ENV] == str(srcloc.DEPTH)
    assert os.environ.get(DEPTH_ENV) == before


def test_srcloc_unlocated_captures_no_location_in_any_holder(monkeypatch):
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
    monkeypatch.setenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", "1")
    monkeypatch.delenv(DEPTH_ENV, raising=False)
    before = [mod.capture_user_location for mod in srcloc._HOLDERS]
    with srcloc.unlocated():
        assert [mod.capture_user_location for mod in srcloc._HOLDERS] == before
        assert os.environ[DEPTH_ENV] == str(srcloc.DEPTH)
    assert DEPTH_ENV not in os.environ


@pytest.mark.parametrize("fails_here", [True, False])
def test_a_peer_buffer_allocation_failing_on_a_rank_is_agreed_before_the_exchange(
    monkeypatch, fails_here
):
    """A rank whose allocation or handle export failed votes the buffer down
    before any rank enters the handle exchange, which would otherwise wait
    for it for ever: every rank refuses (``MonoUnsupported``). The step
    fence's size is ``step_begin``'s, a FlyDSL kernel's."""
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
