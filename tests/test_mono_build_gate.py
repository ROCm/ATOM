# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono build gate: ``build_gate.elf_refusal`` holds a compile's code
objects to addressing no scratch (no FlyDSL); ``code_objects.gate_refusal``
/ ``compile_gated`` hold a build key's launcher (``runtime.kernels``) to it,
their compile and code objects patched (the module itself needs FlyDSL)."""

import importlib
from dataclasses import dataclass

import pytest

from atom.mono.runtime import build_gate as build_gate_module
from atom.mono.runtime import kernels
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.build_gate import GateRefused, elf_refusal


class _Elf(bytes):
    def __new__(cls, name):
        out = super().__new__(cls, name.encode())
        out.name = name
        return out


class _Launcher:
    def __init__(self, name):
        self.elf = _Elf(name)


_ABI = KernelAbi(("x",))


@dataclass(frozen=True)
class _GateKey:
    """A build key whose builder makes a launcher of its own ``name``."""

    name: str


@kernels.builds(_GateKey, _ABI)
def _build(key: _GateKey):
    return _Launcher(key.name)


@pytest.fixture
def scratch(monkeypatch):
    """Each code object's scratch by its name (``scratch[name]``), read by
    the gate in place of its metadata."""
    sizes = {}
    monkeypatch.setattr(build_gate_module, "kernel_name", lambda elf: elf.name)
    monkeypatch.setattr(build_gate_module, "scratch_bytes", lambda elf: sizes[elf.name])
    return sizes


def test_code_objects_addressing_no_scratch_pass(scratch):
    scratch.update(pre_s8=0, post_s8=0)
    assert elf_refusal([_Elf("pre_s8"), _Elf("post_s8")]) is None


def test_every_code_object_addressing_scratch_is_named(scratch):
    scratch.update(pre_s96=0, post_s96=52, head_s96=8)
    assert elf_refusal([_Elf("pre_s96"), _Elf("post_s96"), _Elf("head_s96")]) == (
        "post_s96 needs 52 B of scratch a lane; head_s96 needs 8 B of scratch a lane"
    )


@pytest.fixture
def gate(monkeypatch, scratch):
    """``code_objects``' gate on one code object per launcher (``elf``), its
    scratch patched per test (``scratch[name]``); ``compiled`` the (launcher,
    ABI) pairs it compiled. Skips without FlyDSL (the pre-checks job)."""
    pytest.importorskip("flydsl")
    co = importlib.import_module("atom.mono.runtime.code_objects")
    compiled = []
    kernels.launcher.cache_clear()
    monkeypatch.setattr(co, "compile_kernels", compiled.extend)
    monkeypatch.setattr(co, "launcher_code_objects", lambda f: [f.elf])
    return co, scratch, compiled


def test_the_gate_compiles_a_keys_launcher_with_its_abi_and_passes_no_scratch(gate):
    co, scratch, compiled = gate
    key = _GateKey("head_s8")
    scratch["head_s8"] = 0
    assert co.gate_refusal(key) is None
    assert compiled == [(kernels.launcher(key), _ABI)]
    co.compile_gated(kernels.launcher(key), _ABI)


def test_the_gate_refuses_a_key_whose_code_addresses_scratch(gate):
    co, scratch, _ = gate
    key = _GateKey("head_s96")
    scratch["head_s96"] = 52
    assert co.gate_refusal(key) == "head_s96 needs 52 B of scratch a lane"
    with pytest.raises(GateRefused, match="head_s96 needs 52 B of scratch"):
        co.compile_gated(kernels.launcher(key), _ABI)


def test_a_key_type_without_a_builder_has_no_verdict(gate):
    """An unregistered key type is an error, never a default ABI."""
    co, _, _ = gate

    @dataclass(frozen=True)
    class Unregistered:
        rows: int

    with pytest.raises(TypeError, match="no mono kernel builder registered"):
        co.gate_refusal(Unregistered(6))
