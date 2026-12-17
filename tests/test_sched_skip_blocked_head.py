# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""On a P/D prefill server, a waiting request whose KV does not fit HBM yet,
or whose chunk does not fit the rest of the step's budget, keeps its place at
the head while requests behind it that fit are admitted."""

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.model_engine import scheduler as scheduler_mod
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence


def _seq(n):
    return Sequence(list(range(3, 3 + n)), 4)


def _producer(monkeypatch, sched, on):
    """`on`: the role that walks past (a P/D prefill server)."""
    monkeypatch.setattr(sched, "_walks_past_blocked_heads", lambda: on)


def _setup(monkeypatch, on, max_s=10.0):
    monkeypatch.setattr(scheduler_mod, "_BLOCKED_HEAD_MAX_S", max_s)
    # 10 blocks of 4 tokens; a running 32-token prompt holds 8 of them, so a
    # 16-token prompt does not fit now and a 4-token one does.
    sched = Scheduler(MockConfig(num_kvcache_blocks=10))
    _producer(monkeypatch, sched, on)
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


def test_another_role_the_head_blocks_the_queue(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=False)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_on_a_request_behind_an_hbm_short_head_is_admitted(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True)
    assert _scheduled_ids(sched) == {small.id}
    # The short one keeps its place at the head.
    assert sched.waiting[0].id == big.id
    assert big.id in sched._blocked_head_since


def test_past_its_window_the_short_request_blocks_again(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True, max_s=5.0)
    # Walked past since t=100; at t=200 it is 100 s past a 5 s window.
    sched._blocked_head_since[big.id] = 100.0
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 200.0)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_a_zero_window_walks_past_nothing(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True, max_s=0.0)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_a_rejected_head_leaves_the_tracked_map(monkeypatch):
    sched, big, _small = _setup(monkeypatch, on=True)
    assert _scheduled_ids(sched)
    assert big.id in sched._blocked_head_since
    sched.waiting.remove(big)
    sched._finish_rejected_waiting(big)
    assert big.id not in sched._blocked_head_since


def test_the_tracked_map_drops_stale_entries(monkeypatch):
    sched, big, _small = _setup(monkeypatch, on=True)
    monkeypatch.setattr(scheduler_mod, "_BLOCKED_HEAD_TRACKED", 2)
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 1000.0)
    sched._blocked_head_since = {-1: 0.0, -2: 0.0}
    assert sched._walk_past_blocked_head(big)
    assert sched._blocked_head_since == {big.id: 1000.0}


@pytest.mark.parametrize("on", [False, True])
def test_the_prefillable_probe_reaches_as_far_as_admission(monkeypatch, on):
    sched, _big, _small = _setup(monkeypatch, on=on)
    assert sched._can_admit_head_prefill() == on


def test_the_probe_reaches_a_fitting_request_past_four_blocked_heads(monkeypatch):
    """Walked-past heads are not counted as examined: four HBM-short heads
    ahead of one that fits still report a prefillable rank, as Phase 2
    admits it."""
    sched, _big, small = _setup(monkeypatch, on=True)
    sched.waiting.remove(small)
    for _ in range(3):
        sched.add(_seq(16))
    sched.add(small)
    assert sched._can_admit_head_prefill()
    assert _scheduled_ids(sched) == {small.id}


def _budget_setup(monkeypatch, on):
    """A 20-token prompt, then a 24-token one that must prefill whole (atomic),
    then an 8-token one, under a 32-token step budget: after the first the
    atomic one does not fit what is left (defer `prefill_budget`), the
    8-token one does."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=64, max_num_batched_tokens=32))
    _producer(monkeypatch, sched, on)
    first, big, small = _seq(20), _seq(24), _seq(8)
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is big)
    for seq in (first, big, small):
        sched.add(seq)
    return sched, first, big, small


def test_another_role_a_head_over_the_budget_blocks_the_queue(monkeypatch):
    sched, first, big, small = _budget_setup(monkeypatch, on=False)
    assert _scheduled_ids(sched) == {first.id}
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_on_a_request_behind_a_head_over_the_budget_is_admitted(monkeypatch):
    sched, first, big, small = _budget_setup(monkeypatch, on=True)
    assert _scheduled_ids(sched) == {first.id, small.id}
    assert [s.id for s in sched.waiting] == [big.id]
    assert big.id in sched._blocked_head_since


def test_admission_ends_the_walked_past_window(monkeypatch):
    sched, _first, big, _small = _budget_setup(monkeypatch, on=True)
    _scheduled_ids(sched)
    assert big.id in sched._blocked_head_since
    # The next step's budget fits it whole: admitted, its window ends.
    assert big.id in _scheduled_ids(sched)
    assert big.id not in sched._blocked_head_since


@pytest.mark.parametrize(
    "connector, walks",
    [
        (None, False),
        (SimpleNamespace(is_producer=False), False),  # P/D decode, offload
        (SimpleNamespace(is_producer=True), True),  # P/D prefill server
    ],
)
def test_only_a_pd_prefill_server_walks_past(connector, walks):
    sched = Scheduler.__new__(Scheduler)
    sched.kv_connector = connector
    assert sched._walks_past_blocked_heads() is walks
