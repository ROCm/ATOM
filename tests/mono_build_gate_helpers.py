# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Synthetic code objects for the mono build gate, shared by its CPU tests
(``tests/test_mono_build_gate.py``) and its FlyDSL tests
(``tests/compile_only/test_mono_build_gate.py``)."""

from atom.mono.runtime import build_gate as build_gate_module


class Elf(bytes):
    """A code object that is only its ``name``."""

    def __new__(cls, name):
        out = super().__new__(cls, name.encode())
        out.name = name
        return out


def patch_scratch(monkeypatch) -> dict:
    """Each code object's scratch by its name (``scratch[name]``), read by
    the gate in place of its metadata."""
    sizes = {}
    monkeypatch.setattr(build_gate_module, "kernel_name", lambda elf: elf.name)
    monkeypatch.setattr(build_gate_module, "scratch_bytes", lambda elf: sizes[elf.name])
    return sizes
