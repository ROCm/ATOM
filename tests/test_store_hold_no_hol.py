# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# ruff: noqa: F811

"""The load-wait hold without head-of-line blocking (`ATOM_STORE_HOLD_NO_HOL`).

`schedule()` already walks past a request whose early load is in flight; what
blocks the ready requests behind such a load is the hold, which waits for every
started load until it landed or the bound ran out. With the flag the hold waits
only for loads this tick could admit and that are expected to land within the
bound.
"""

import logging
import threading
from types import SimpleNamespace

import pytest
from test_offload_load_event_wait import (  # noqa: F401 (fixtures)
    STORE,
    WAITING_LOAD,
    _engine,
    _fire,
    _hook_config,
    _no_doorbell,
    _step,
    _steps_until_prefill,
    aiter_arch,
    cluster,
    engine_core,
    scheduler_clock,
    sim,
)

from atom.kv_transfer.offload import load_wait
from atom.utils import envs


def _no_hol_engine(module, sched, sim, *, tick_s=1.0, dp=1, lat_s=None, **mgr):
    engine, mgr_ = _engine(module, sched, sim, tick_s=tick_s, dp=dp, **mgr)
    hook = load_wait.OffloadLoadWait(engine, dp, hold=True, no_hol=True)
    hook.state.tick_s = tick_s
    hook.state.load_lat_s = lat_s
    engine.step_hooks = (hook,)
    return engine, mgr_, hook


def _two_loads_one_beyond_the_budget(monkeypatch, seq_factory):
    """3 ordinary 16-token waiters (their admission not ready yet), then loads
    a and b: by the tradeoff's estimate a fills the 64-token budget, so the
    hold cannot count b as a gain."""
    sched, _, seqs = _fire(monkeypatch, seq_factory, n=5)
    *ahead, a, b = seqs
    sched.kv_connector.not_ready_ids = {s.id for s in ahead}
    return sched, a, b


# -- off: unchanged ------------------------------------------------------------


def test_flag_off_by_default_and_follows_its_env(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_HOLD_NO_HOL", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", raising=False)
    assert envs.ATOM_STORE_HOLD_NO_HOL is False
    engine = SimpleNamespace(_wake_event=threading.Event())
    config = _hook_config(STORE)
    assert load_wait.load_wait_hook(engine, config).no_hol is False
    monkeypatch.setenv("ATOM_STORE_HOLD_NO_HOL", "1")
    assert load_wait.load_wait_hook(engine, config).no_hol is True
    # Needs the hold: with it off there is nothing to shorten.
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", "0")
    assert load_wait.load_wait_hook(engine, config).no_hol is False


def test_regular_hold_waits_for_a_load_it_cannot_admit(
    engine_core, sim, monkeypatch, seq_factory
):
    """The head-of-line block this flag removes."""
    sched, a, b = _two_loads_one_beyond_the_budget(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=None)
    mgr.delay = {a.id: 0.01, b.id: 0.3}

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now - t0 == pytest.approx(0.3)  # held for b too: a waited 0.29 s
    assert mgr.forwards[-1] == [a.id, b.id]


def test_targets_are_the_tradeoff_gain(monkeypatch, seq_factory):
    sched, a, b = _two_loads_one_beyond_the_budget(monkeypatch, seq_factory)
    started = load_wait.prestart_tier_loads(sched)
    assert started == [a, b]
    targets, cost = load_wait.load_wait_targets(sched, started)
    assert targets == [a] and cost == 3
    assert load_wait.load_wait_tradeoff(sched, started) == (1, 3)


# -- on ------------------------------------------------------------------------


def test_no_hol_does_not_wait_for_a_load_it_cannot_admit(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, a, b = _two_loads_one_beyond_the_budget(monkeypatch, seq_factory)
    engine, mgr, hook = _no_hol_engine(engine_core, sched, sim, tick_s=2.0, delay=None)
    mgr.delay = {a.id: 0.01, b.id: 0.3}

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now - t0 == pytest.approx(0.01)  # a only
    assert a.id in mgr.forwards[-1] and b.id not in mgr.forwards[-1]
    st = hook.state
    assert (st.waits, st.landed, st.timed_out) == (1, 1, 0)
    assert (st.nohol_not_admittable, st.nohol_spared) == (1, 1)
    assert st.load_lat_s == pytest.approx(0.01)  # learned from a's landing
    # b is admitted once its load lands.
    sim.advance(0.5)
    for _ in range(3):
        sched.running.clear()  # handed off (a producer)
        _step(engine_core, engine)
        if b.id in mgr.forwards[-1]:
            break
    assert b.id in mgr.forwards[-1]


def test_no_hol_holds_like_the_regular_hold_for_an_admittable_load(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr, hook = _no_hol_engine(engine_core, sched, sim, tick_s=2.0, delay=0.05)

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now - t0 == pytest.approx(0.05)
    assert mgr.forwards == [[seq.id]]
    assert hook.state.nohol_spared == 0
    assert hook.state.load_lat_s == pytest.approx(0.05)


def test_no_hol_skips_a_load_expected_past_the_bound(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    # Loads take ~1 s, the bound is one 0.1 s tick: not worth holding.
    engine, mgr, hook = _no_hol_engine(
        engine_core, sched, sim, tick_s=0.1, lat_s=1.0, delay=0.02
    )

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now == t0  # no hold
    st = hook.state
    assert (st.waits, st.skipped, st.nohol_late, st.nohol_spared) == (0, 1, 1, 1)
    assert seq.status == WAITING_LOAD
    sim.advance(0.05)
    assert _steps_until_prefill(engine_core, engine, mgr, seq) == 1
    # Its landing, seen outside a hold (pruned at the next pass), bounds its
    # load time from above and brings the estimate down (else a high one
    # would stop every later hold).
    hook._note_started([], sim.now)
    assert hook._load_started == {}
    assert st.load_lat_s == pytest.approx(1.0 + 0.1 * (0.05 - 1.0))


def test_no_hol_does_not_wait_for_a_straggler(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, _mgr, hook = _no_hol_engine(
        engine_core, sched, sim, tick_s=1.0, lat_s=0.01, delay=None
    )
    hook.state.tick_s = 0.0  # cold first step: started, not held
    _step(engine_core, engine)
    assert seq.status == WAITING_LOAD and seq.id in hook._load_started

    # A load is held for in the step after it started only when it started
    # while the last forward ran (`_midforward`); that pass's view of it:
    hook.state.tick_s = 1.0
    sim.advance(0.05)  # 5 load times old: a straggler
    t0 = sim.now
    assert hook._hold_no_hol([seq]) is False

    assert sim.now == t0
    assert hook.state.nohol_late == 1


def test_no_hol_timeout_raises_the_load_time(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (_seq,) = _fire(monkeypatch, seq_factory)
    engine, _mgr, hook = _no_hol_engine(engine_core, sched, sim, tick_s=0.1, delay=None)

    _step(engine_core, engine)

    st = hook.state
    assert (st.waits, st.timed_out) == (1, 1)
    assert st.load_lat_s == pytest.approx(0.1)  # censored at the bound


def test_no_hol_drops_finished_requests(engine_core, sim, monkeypatch, seq_factory):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr, hook = _no_hol_engine(engine_core, sched, sim, tick_s=1.0, delay=0)
    _step(engine_core, engine)
    assert seq.id in mgr.forwards[-1]
    sched.running.clear()  # handed off (a producer)
    _step(engine_core, engine)
    assert hook._load_started == {}


def test_no_hol_log_line(engine_core, sim, monkeypatch, seq_factory, caplog):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _mgr, hook = _no_hol_engine(engine_core, sched, sim, tick_s=1.0, delay=0)
    hook.state._last_log = sim.now - 2 * load_wait.LoadWaitState.LOG_INTERVAL_S
    with caplog.at_level(logging.INFO, logger="atom"):
        _step(engine_core, engine)
    assert "[LOAD-HOL]" in caplog.text
