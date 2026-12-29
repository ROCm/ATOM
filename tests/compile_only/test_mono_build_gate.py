# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono build gate on a build key: ``code_objects.gate_refusal`` /
``compile_gated`` hold a key's launcher (``runtime.kernels``) to addressing
no scratch, their compile and code objects patched (the module itself needs
FlyDSL). ``build_gate.elf_refusal`` alone is tested in
``tests/test_mono_build_gate.py``."""

from dataclasses import dataclass

import pytest
from mono_build_gate_helpers import Elf, patch_scratch

from atom.mono.runtime import code_objects, kernels
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.build_gate import GateRefused


class _Launcher:
    def __init__(self, name):
        self.elf = Elf(name)


_ABI = KernelAbi(("x",))


@dataclass(frozen=True)
class _GateKey:
    """A build key whose builder makes a launcher of its own ``name``."""

    name: str


@kernels.builds(_GateKey, _ABI)
def _build(key: _GateKey):
    return _Launcher(key.name)


@pytest.fixture
def gate(monkeypatch):
    """``code_objects``' gate on one code object per launcher (``elf``), its
    scratch patched per test (``scratch[name]``); ``compiled`` the (launcher,
    ABI) pairs it compiled."""
    scratch = patch_scratch(monkeypatch)
    compiled = []
    kernels.launcher.cache_clear()
    monkeypatch.setattr(code_objects, "compile_kernels", compiled.extend)
    monkeypatch.setattr(code_objects, "launcher_code_objects", lambda f: [f.elf])
    return code_objects, scratch, compiled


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
