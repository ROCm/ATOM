# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi runtime (``atom/models/deepseek_v41/mono/hi``) with FlyDSL and aiter, without a GPU: the hook
and its entry modules import, the served schedules and a dual-copy program's scratch. A launch's compiled-function
reuse is in tests/gpu/test_deepseek_v41_mono_hi_package.py; the source checks (no engine import, no old project
name) are in tests/test_deepseek_v41_mono_hi_package.py.
"""

import importlib

import pytest

PKG = "atom.models.deepseek_v41.mono.hi"

ENTRIES = (
    "v41.layer",
    "v41.head",
    "v41.draft",
    "v41.engram_io",
    "v41.config",
    "plan.program",
    "runtime.kernel",
    "runtime.peer",
    "runtime.dual",
    "blocks.gfx950.engram",
)


def test_the_hook_and_its_entry_modules_import():
    """The hook's modules and every package module it imports (the blocks are FlyDSL code; their imports take
    aiter's FP8 dtype, and the hi device code re-exports atom.mono.device's primitives).
    """
    importlib.import_module("atom.models.deepseek_v41.mono.hi_runner")
    importlib.import_module("atom.models.deepseek_v41.mono.hi_bridge")
    for entry in ENTRIES:
        importlib.import_module(f"{PKG}.{entry}")


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_the_served_schedules_build_dual_copy_mailboxes(tp):
    """V4.1's schedules (MI355X, TP2, TP4 and TP8) put its tagged mailboxes in dual copies (``NUMA_DUAL``, "numa2"
    regions): the served programs need the run-time half of the dual-copy scratch (``runtime.dual``).
    """
    from atom.models.deepseek_v41.mono.hi.v41 import schedules

    for kind in schedules.KINDS:
        for rows in (6, 12, 24):
            assert schedules.knobs(kind, rows, tp=tp)["NUMA_DUAL"] > 0, (
                kind,
                rows,
            )


@pytest.mark.parametrize("tp", [2, 8])
def test_a_tp_schedule_entry_cannot_set_a_steps_or_a_process_knob(monkeypatch, tp):
    """``schedules._check_entries`` holds ``TP_SCHEDULES`` to the rule ``SCHEDULES`` is held to: a (kind, rows)
    entry never sets a chain knob (``CHAIN_KNOBS``, a step's) or a precision knob (``PRECISION_KNOBS``, a
    process's)."""
    from atom.models.deepseek_v41.mono.hi.v41 import schedules

    schedules._check_entries()  # the shipped tables pass
    for knob in (*schedules.CHAIN_KNOBS, *schedules.PRECISION_KNOBS):
        table = {**schedules.TP_SCHEDULES[tp], (schedules.WINDOW, 6): {knob: True}}
        monkeypatch.setitem(schedules.TP_SCHEDULES, tp, table)
        with pytest.raises(ValueError, match=f"TP{tp} schedule entry"):
            schedules._check_entries()


def test_a_dual_copy_scratch_takes_its_calibrated_word(monkeypatch):
    """``MonoKernel.buffers`` of a dual-copy program: the run area at the start of a 2 MiB page, the copy word
    ``runtime.dual.scratch_word`` calibrates (stubbed here: its probe times the device) in word 0 of the program's
    private buffer; on a shared arena, the arena's word as given (no calibration).
    """
    from types import SimpleNamespace

    import torch

    from atom.models.deepseek_v41.mono.hi.plan.program import DUAL_PAGE, DUAL_RUN
    from atom.models.deepseek_v41.mono.hi.runtime import dual, kernel
    from atom.models.deepseek_v41.mono.hi.target import MI355X

    calls = []

    def word(scratch, area, name=""):
        calls.append((scratch.data_ptr() % DUAL_PAGE, area, name))
        return 0xF00F

    monkeypatch.setattr(dual, "scratch_word", word)
    area = 4 * DUAL_RUN
    k = kernel.MonoKernel.__new__(kernel.MonoKernel)
    k.program = SimpleNamespace(name="dual_prog", dual_on=True, scratch_bytes=area + 4096, dual_bytes=area,
                                private={}, private_bytes=256, dyn_rows=False, target=MI355X)  # fmt: skip
    b = k.buffers(device="cpu", uncached=False)
    assert calls == [(0, area, "dual_prog")]
    assert b.scratch.data_ptr() % DUAL_PAGE == 0 and b.scratch.numel() == area + 4096
    assert int(b.private[:4].view(torch.int32)[0]) == 0xF00F
    raw = torch.zeros(3 * DUAL_PAGE, dtype=torch.uint8)
    arena = raw[-raw.data_ptr() % DUAL_PAGE :][: 2 * DUAL_PAGE]
    b2 = k.buffers(device="cpu", scratch=arena, word=0x1234)
    assert (
        calls == [(0, area, "dual_prog")] and b2.scratch.data_ptr() == arena.data_ptr()
    )
    assert int(b2.private[:4].view(torch.int32)[0]) == 0x1234
    with pytest.raises(ValueError, match="page"):
        k.buffers(device="cpu", scratch=arena[256:], word=0)
