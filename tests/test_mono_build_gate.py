# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono build gate: ``build_gate.elf_refusal`` holds a compile's code
objects to addressing no scratch (no FlyDSL). ``code_objects.gate_refusal``
/ ``compile_gated``, which need FlyDSL, are tested in
``tests/compile_only/test_mono_build_gate.py``."""

import pytest
from mono_build_gate_helpers import Elf, patch_scratch

from atom.mono.runtime.build_gate import elf_refusal


@pytest.fixture
def scratch(monkeypatch):
    """Each code object's scratch by its name (``scratch[name]``), read by
    the gate in place of its metadata."""
    return patch_scratch(monkeypatch)


def test_code_objects_addressing_no_scratch_pass(scratch):
    scratch.update(pre_s8=0, post_s8=0)
    assert elf_refusal([Elf("pre_s8"), Elf("post_s8")]) is None


def test_every_code_object_addressing_scratch_is_named(scratch):
    scratch.update(pre_s96=0, post_s96=52, head_s96=8)
    assert elf_refusal([Elf("pre_s96"), Elf("post_s96"), Elf("head_s96")]) == (
        "post_s96 needs 52 B of scratch a lane; head_s96 needs 8 B of scratch a lane"
    )
