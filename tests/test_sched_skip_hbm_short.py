# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_SCHED_SKIP_HBM_SHORT: a waiting request whose KV does not fit HBM yet
keeps its place at the head while requests behind it that fit are admitted."""

import pytest
from conftest import MockConfig

from atom.model_engine import scheduler as scheduler_mod
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence


def _seq(n):
    return Sequence(list(range(3, 3 + n)), 4)


def _setup(monkeypatch, on, max_s="10"):
    monkeypatch.setenv("ATOM_SCHED_SKIP_HBM_SHORT", "1" if on else "0")
    monkeypatch.setenv("ATOM_SCHED_SKIP_HBM_SHORT_MAX_S", max_s)
    # 10 blocks of 4 tokens; a running 32-token prompt holds 8 of them, so a
    # 16-token prompt does not fit now and a 4-token one does.
    sched = Scheduler(MockConfig(num_kvcache_blocks=10))
    sched.add(_seq(32))
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    sched.add(big)
    sched.add(small)
    return sched, big, small


def _scheduled_ids(sched):
    """The waiting requests this pass admitted (the running one decodes)."""
    waiting = {s.id for s in sched.waiting}
    out = sched.schedule()
    if out is None:
        return set()
    _batch, seqs = out
    return set(seqs) & waiting


def test_off_the_head_blocks_the_queue(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=False)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_on_a_request_behind_an_hbm_short_head_is_admitted(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True)
    assert _scheduled_ids(sched) == {small.id}
    # The short one keeps its place at the head.
    assert sched.waiting[0].id == big.id
    assert big.id in sched._hbm_short_since


def test_past_its_window_the_short_request_blocks_again(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True, max_s="5")
    # Walked past since t=100; at t=200 it is 100 s past a 5 s window.
    sched._hbm_short_since[big.id] = 100.0
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 200.0)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_the_tracked_map_drops_stale_entries(monkeypatch):
    sched, big, _small = _setup(monkeypatch, on=True)
    monkeypatch.setattr(scheduler_mod, "_HBM_SHORT_TRACKED", 2)
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 1000.0)
    sched._hbm_short_since = {-1: 0.0, -2: 0.0}
    assert sched._walk_past_hbm_short(big)
    assert sched._hbm_short_since == {big.id: 1000.0}


@pytest.mark.parametrize("on", [False, True])
def test_the_prefillable_probe_reaches_as_far_as_admission(monkeypatch, on):
    sched, _big, _small = _setup(monkeypatch, on=on)
    probe = getattr(sched, "_can_admit_head_prefill", None) or getattr(
        sched, "_has_prefillable_waiting", None
    )
    if probe is None:
        pytest.skip("no prefillable-work probe in this tree")
    assert bool(probe()) == on
