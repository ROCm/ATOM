# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offload load wait (`atom/kv_transfer/offload/load_wait.py`).

The early tier load runs ahead of `schedule()` and its loads are shipped at
once; after a KV progress doorbell (a worker's load job ended) one completion
answer requested after the ring is fetched before `schedule()`
(`ATOM_OFFLOAD_LOAD_EVENT_WAIT`, on). With `ATOM_OFFLOAD_LOAD_WAIT_HOLD` (on by
default) the step is also held for the loads it started while holding pays:
the hold blocks on the doorbell, not on a sleep, and ends as soon as every
started load landed; its bound comes from the measured forward time and the
requests the hold would delay, not from a constant. All of it is an engine
step hook: the engine and the scheduler carry none of its state.
"""

import ast
import heapq
import itertools
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
from test_mooncake_store_offload import (  # noqa: F401 (fixtures)
    aiter_arch,
    cluster,
    scheduler_clock,
)
from test_scheduler_early_load import _free, _make

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from atom.kv_transfer.offload._offload_common import LoadExecutor, OffloadWorkerMixin
from atom.model_engine.sequence import SequenceStatus

WAITING_LOAD = SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.fixture(autouse=True)
def _no_doorbell():
    progress_doorbell.install(None)
    yield
    progress_doorbell.install(None)


@pytest.fixture
def engine_core(monkeypatch):
    # Scheduling only, not the aiter-backed worker RPC.
    async_proc = ModuleType("atom.model_engine.async_proc")
    async_proc.AsyncIOProcManager = object
    monkeypatch.setitem(sys.modules, "atom.model_engine.async_proc", async_proc)
    from atom.model_engine import engine_core as module

    monkeypatch.setattr(module.tracing, "record_forward", Mock())
    return module


class _SimTime:
    """Simulated time for the hook and the engine step.

    The clock moves only when something waits: an event's timed wait, a
    forward, a pause between steps. A timed action (a load landing, an answer
    arriving) runs on the waiting thread when the clock reaches it, so a hold,
    its bound and what lands within it are decided by the test, never by how
    a loaded runner schedules threads.
    """

    def __init__(self) -> None:
        self.now = 1000.0
        self._actions: list = []  # (at, order, fn, args)
        self._order = itertools.count()

    def monotonic(self) -> float:
        return self.now

    def after(self, delay: float, fn, *args) -> None:
        heapq.heappush(self._actions, (self.now + delay, next(self._order), fn, args))

    def run_next(self, until: float) -> bool:
        """Run the first action due by `until`; False when there is none."""
        if not self._actions or self._actions[0][0] > until:
            return False
        at, _, fn, args = heapq.heappop(self._actions)
        self.now = max(self.now, at)
        fn(*args)
        return True

    def advance(self, seconds: float) -> None:
        until = self.now + seconds
        while self.run_next(until):
            pass
        self.now = until

    def cancel_all(self) -> None:
        self._actions.clear()

    def event(self) -> "_SimEvent":
        return _SimEvent(self)


class _SimEvent:
    """`threading.Event` on simulated time: a timed wait runs the actions due
    before its timeout until one sets the event."""

    def __init__(self, sim: _SimTime) -> None:
        self._sim = sim
        self._flag = False

    def set(self) -> None:
        self._flag = True

    def clear(self) -> None:
        self._flag = False

    def is_set(self) -> bool:
        return self._flag

    def wait(self, timeout: float | None = None) -> bool:
        assert timeout is not None, "an untimed wait never returns on simulated time"
        until = self._sim.now + max(0.0, timeout)
        while not self._flag:
            if not self._sim.run_next(until):
                self._sim.now = max(self._sim.now, until)
                break
        return self._flag


@pytest.fixture
def sim(monkeypatch, engine_core):
    """The load wait's and the engine step's clock, simulated."""
    clock = _SimTime()
    sim_time = SimpleNamespace(monotonic=clock.monotonic)
    monkeypatch.setattr(load_wait, "time", sim_time)
    monkeypatch.setattr(engine_core, "time", sim_time)
    yield clock
    clock.cancel_all()


def _fire(monkeypatch, seq_factory, n=1):
    """A scheduler that admits every tick (no prefill delayer)."""
    sched, delayer, seqs = _make(monkeypatch, seq_factory, n=n)
    sched.set_prefill_delayer(None)
    # Metadata the engine treats as carrying work, so it is shipped.
    sched.kv_connector.build_connector_meta = lambda: SimpleNamespace(
        reqs_to_recv={"load": object()}
    )
    return sched, delayer, seqs


class _Mgr:
    """Runner-manager double.

    A shipped load lands `delay` simulated seconds later (None: only with a
    forward) and rings the doorbell, as `LoadExecutor` does (the marker's
    arrival rings the engine's doorbell, which sets its KV progress event). A
    completion answer is a snapshot taken when it is requested, as a worker
    answers the query when it reaches it, and arrives at once (setting the
    engine's KV progress event); `collect` closes the outstanding one and
    requests the next (`AsyncIOProcManager.call_func_with_aggregation`'s
    pipelining). A forward takes `forward_s` and lands whatever is still in
    flight by its end.
    """

    def __init__(
        self, sched, progress_event, sim, delay=0.0, fail=False, forward_s=0.0
    ):
        self.sched = sched
        self.progress_event = progress_event
        self.sim = sim
        self.delay = delay  # seconds, None, or {seq id: seconds | None}
        self.fail = fail
        self.forward_s = forward_s
        self.lock = threading.Lock()
        self.shipped, self.inflight, self.landed = set(), set(), set()
        self.pending = None  # (requested at, snapshot)
        self.calls, self.forwards = [], []

    def _delay(self, seq_id):
        return self.delay.get(seq_id) if isinstance(self.delay, dict) else self.delay

    def land(self, seq_id):
        with self.lock:
            if seq_id not in self.inflight:
                return
            self.inflight.discard(seq_id)
            self.landed.add(seq_id)
        progress_doorbell.ring()

    def call_func(self, name, *args, **kwargs):
        self.calls.append(name)
        if name == "process_kvconnector_output":
            for seq in list(self.sched.waiting):
                if seq.status != WAITING_LOAD or seq.id in self.shipped:
                    continue
                self.shipped.add(seq.id)
                with self.lock:
                    self.inflight.add(seq.id)
                delay = self._delay(seq.id)
                if delay == 0:
                    self.land(seq.id)
                elif delay is not None:
                    self.sim.after(delay, self.land, seq.id)
            return None
        if name == "forward":
            self.sim.advance(self.forward_s)
            self.forwards.append(list(args[0].req_ids))
            for seq_id in list(self.inflight):
                self.land(seq_id)
            return "fwd"
        raise AssertionError(name)

    def _request(self):
        with self.lock:
            snapshot = set(self.landed)
            self.landed -= snapshot
        self.pending = (self.sim.now, snapshot)
        self.progress_event.set()  # the answer arrives

    def collect(self):
        self.calls.append("poll")
        if self.pending is None:
            self._request()
            return None
        _, snapshot = self.pending
        for seq_id in snapshot:
            # As `_update_from_kv_xfer_finished`: an aborted load only cleans up.
            if self.sched._finish_aborted_load_cleanup(seq_id):
                continue
            target = (
                self.sched.failed_recving_kv_req_ids
                if self.fail
                else self.sched.finished_recving_kv_req_ids
            )
            target.append(seq_id)
        self._request()
        return snapshot


def _engine(module, sched, sim, *, on=True, hold=True, tick_s=1.0, dp=1, **mgr_kwargs):
    """An engine double running the real step (`_process_engine_step_inner`)
    with the real hook (`OffloadLoadWait`) as its only step hook, on simulated
    time; `on=False`: no hook, as with `ATOM_OFFLOAD_LOAD_EVENT_WAIT=0`."""
    event = sim.event()
    mgr = _Mgr(sched, event, sim, **mgr_kwargs)
    engine = SimpleNamespace(
        scheduler=sched,
        kv_transfer_enabled=True,
        runner_mgr=mgr,
        _collect_kv_transfer_progress=mgr.collect,
        _poll_kv_transfer_progress=lambda: bool(mgr.collect()),
        _wake_event=event,
        input_queue=queue.Queue(),
        utility_queue=queue.Queue(),
        output_queue=queue.Queue(),
        _postprocess=Mock(),
        _release_request_resources=Mock(),
        _wait_for_kv_progress=lambda: None,
        _advance_idle_kv_transfer=mgr.collect,
        _advance_pool_before_idle=lambda: None,
        label="test",
        step_hooks=(),
    )
    if on:
        hook = load_wait.OffloadLoadWait(engine, dp, hold=hold)
        hook.state.tick_s = tick_s
        engine.step_hooks = (hook,)
    return engine, mgr


def _stats(engine):
    (hook,) = engine.step_hooks
    return hook.state


def _step(module, engine):
    return module.EngineCore._process_engine_step_inner(engine)


def _steps_until_prefill(module, engine, mgr, seq, limit=6):
    for step in range(1, limit + 1):
        _step(module, engine)
        if mgr.forwards and seq.id in mgr.forwards[-1]:
            return step
    return None


# -- load lands before / while / after the hold ------------------------------


def test_load_that_already_landed_prefills_in_this_step_without_waiting(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, delay=0)  # lands as it ships

    t0 = sim.now
    assert _steps_until_prefill(engine_core, engine, mgr, seq) == 1
    assert sim.now == t0  # no wait
    stats = _stats(engine)
    assert (stats.steps, stats.loads, stats.waits, stats.landed) == (1, 1, 1, 1)
    assert stats.timed_out == 0 and stats.wakes == 1
    assert sched.kv_connector.allocs == [seq.id]  # one admission only
    assert sched._num_parked_remote_kv == 0


def test_hold_ends_on_the_doorbell_not_at_its_bound(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    # Bound 2 s (one tick, nothing else to delay); the load lands at 50 ms.
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=0.05)

    t0 = sim.now
    _step(engine_core, engine)
    elapsed = sim.now - t0

    assert mgr.forwards == [[seq.id]]  # this step's forward
    assert elapsed == pytest.approx(0.05)  # held until the load landed
    # Shipped first; no poll before the doorbell rang (no sleep-polling).
    assert mgr.calls[0] == "process_kvconnector_output"
    held = mgr.calls[: mgr.calls.index("forward")]
    assert held.count("poll") <= 3
    assert _stats(engine).wakes == 1


class _LateReplyMgr(_Mgr):
    """A worker that reaches each completion query late: an answer's snapshot
    is taken when it is collected (so a query requested before a ring can
    carry the completion that rang), and each new query is answered only
    after `reply_s`."""

    def __init__(self, *args, reply_s, **kwargs):
        super().__init__(*args, **kwargs)
        self.reply_s = reply_s
        self.ready_at = 0.0

    def _request(self):
        self.pending = (self.sim.now, set())
        self.ready_at = self.sim.now + self.reply_s
        self.sim.after(self.reply_s, self.progress_event.set)

    def collect(self):
        if self.pending is not None:
            if self.sim.now < self.ready_at:
                self.calls.append("poll")
                return None
            with self.lock:
                snapshot = set(self.landed)
                self.landed -= snapshot
            self.pending = (self.pending[0], snapshot)
        return super().collect()


def test_an_older_answer_that_lands_every_load_ends_the_hold_at_once(
    engine_core, sim, monkeypatch, seq_factory
):
    """A query requested before the ring can already finish every started
    load. The hold re-checks the loads after applying it instead of waiting
    one more query round trip (here 0.5 s) for an answer requested after the
    ring."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, _ = _engine(engine_core, sched, sim, tick_s=2.0, delay=0)
    mgr = _LateReplyMgr(sched, engine._wake_event, sim, delay=0, reply_s=0.5)
    engine.runner_mgr = mgr
    engine._collect_kv_transfer_progress = mgr.collect
    # The query left with the last forward and its answer is in, but the
    # worker reached it only after the load below landed.
    mgr.pending = (sim.now, set())
    mgr.ready_at = 0.0

    t0 = sim.now
    _step(engine_core, engine)
    elapsed = sim.now - t0

    assert mgr.forwards == [[seq.id]]  # this step's forward
    assert elapsed < mgr.reply_s  # not the next answer's 0.5 s round trip
    stats = _stats(engine)
    assert (stats.waits, stats.landed, stats.timed_out) == (1, 1, 0)
    held = mgr.calls[: mgr.calls.index("forward")]
    assert held.count("poll") == 1  # no poll for the next answer


def test_late_load_rides_the_forward_after_the_bound(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=0.05, delay=None)

    t0 = sim.now
    _step(engine_core, engine)
    elapsed = sim.now - t0

    assert elapsed == pytest.approx(0.05)  # held for the bound, one tick
    assert seq.status == WAITING_LOAD
    stats = _stats(engine)
    assert (stats.waits, stats.landed, stats.timed_out, stats.wakes) == (1, 0, 1, 0)
    # It lands later and is admitted when its completion is read, as without
    # the hold; it is not held for again (not a new load).
    mgr.land(seq.id)
    assert _steps_until_prefill(engine_core, engine, mgr, seq) is not None
    assert _stats(engine).waits == 1


def test_failed_load_wakes_the_hold_and_falls_back_to_prefill(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=0.02, fail=True)

    t0 = sim.now
    assert _steps_until_prefill(engine_core, engine, mgr, seq) == 1  # recomputed
    assert sim.now - t0 == pytest.approx(0.02)  # woken by the failure
    assert _stats(engine).landed == 1
    assert sched._num_parked_remote_kv == 0
    assert seq.id not in sched._early_load.entries


def test_without_the_hook_the_same_load_prefills_later(
    engine_core, sim, monkeypatch, seq_factory
):
    # Off: the load lands during step 1's forward and is read only after it.
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, on=False, delay=0)
    assert _steps_until_prefill(engine_core, engine, mgr, seq) >= 2
    assert engine.step_hooks == ()


# -- hold off: doorbell + a fresh answer before schedule() only -----------------


def test_hold_off_does_not_hold_for_a_load_in_flight(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, hold=False, tick_s=2.0, delay=0.3)
    t0 = sim.now
    _step(engine_core, engine)
    assert sim.now == t0  # no hold for the 300 ms load
    assert seq.status == WAITING_LOAD
    stats = _stats(engine)
    assert (stats.steps, stats.loads, stats.waits, stats.skipped) == (1, 1, 0, 0)
    assert mgr.calls[0] == "process_kvconnector_output"  # still shipped early


def _steps_to_prefill_with_pauses(module, engine, mgr, seq, pause_s=0.1):
    """Steps until `seq` prefills, idling `pause_s` between steps (the load
    lands in a pause, not during a forward)."""
    for step in range(1, 7):
        _step(module, engine)
        if mgr.forwards and seq.id in mgr.forwards[-1]:
            return step
        mgr.sim.advance(pause_s)
    return None


def test_hold_off_fresh_answer_admits_a_landed_load_before_schedule(
    engine_core, sim, monkeypatch, seq_factory
):
    """The load lands between steps. The doorbell makes the next step fetch an
    answer requested after the ring before it schedules, so it prefills on
    that step; without the hook it waits for the pipelined answers."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, hold=False, tick_s=2.0, delay=0.03)
    assert _steps_to_prefill_with_pauses(engine_core, engine, mgr, seq) == 2
    stats = _stats(engine)
    assert stats.fresh == 1 and stats.waits == 0

    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, on=False, delay=0.03)
    assert _steps_to_prefill_with_pauses(engine_core, engine, mgr, seq) >= 3


def test_hold_off_fresh_answer_runs_while_a_decode_is_running(
    engine_core, sim, monkeypatch, seq_factory
):
    # No pre-phase load while a decode runs (page reservation), but a load that
    # landed is still read before schedule().
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, hold=False, tick_s=2.0, delay=None)
    _step(engine_core, engine)  # parks and ships the load
    assert seq.status == WAITING_LOAD
    allocs = list(sched.kv_connector.allocs)
    sched.running = deque([_decode()])
    mgr.land(seq.id)  # rings

    (hook,) = engine.step_hooks
    hook.before_schedule()

    assert seq.id in sched.finished_recving_kv_req_ids
    assert hook.state.fresh == 1
    assert sched.kv_connector.allocs == allocs  # nothing allocated ahead


def _bare_hook(tick_s, collect, sim):
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            waiting=[], kv_connector=SimpleNamespace(build_connector_meta=lambda: None)
        ),
        runner_mgr=SimpleNamespace(call_func=Mock()),
        _collect_kv_transfer_progress=collect,
        _wake_event=sim.event(),
        label="test",
    )
    hook = load_wait.OffloadLoadWait(engine, 1, hold=False)
    hook.state.tick_s = tick_s
    return hook


def test_fresh_answer_is_bounded_by_one_tick(sim):
    # A query that is never answered: the step goes on after one tick.
    collect = Mock(return_value=None)
    hook = _bare_hook(0.05, collect, sim)
    progress_doorbell.ring()
    t0 = sim.now
    hook.before_schedule()
    assert sim.now - t0 == pytest.approx(0.05)
    assert hook.state.fresh == 1 and collect.called


def test_no_fresh_answer_without_a_ring_or_before_the_first_forward(sim):
    collect = Mock(return_value=None)
    hook = _bare_hook(0.05, collect, sim)
    hook.before_schedule()  # nothing rang
    assert not collect.called
    cold = _bare_hook(0.0, collect, sim)
    progress_doorbell.ring()
    cold.before_schedule()  # no forward yet: left for the next step
    assert not collect.called and cold.state.fresh == 0


STORE = {"kv_connector": "mooncake_store", "kv_role": "offload"}
DENSE = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
MULTI_STORE = {
    "kv_connector": "multi",
    "connectors": [{"kv_connector": "moriio", "kv_role": "kv_producer"}, STORE],
}


def _hook_config(kv_transfer_config, dp_size=4):
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
    )


def test_load_wait_hook_follows_its_envs(monkeypatch):
    engine = SimpleNamespace(_wake_event=threading.Event())
    config = _hook_config(STORE)
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", raising=False)
    hook = load_wait.load_wait_hook(engine, config)
    assert hook is not None and hook.hold is True  # default: hold on
    assert hook.state.dp_size == 4
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", "0")
    hook = load_wait.load_wait_hook(engine, config)
    assert hook is not None and hook.hold is False  # off: doorbell only
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    assert load_wait.load_wait_hook(engine, config) is None


@pytest.mark.parametrize(
    "kv_transfer_config, has_doorbell",
    [
        (STORE, True),
        (MULTI_STORE, True),  # the store tier beside a P/D transport
        (DENSE, False),  # dense / DSV4 offload cannot load early
        ({"kv_connector": "moriio", "kv_role": "kv_producer"}, False),  # P/D only
        ({}, False),  # no connector
    ],
    ids=["store", "multi-store", "dense", "pd", "none"],
)
def test_one_decision_for_the_hook_the_channel_and_the_load_pool(
    monkeypatch, kv_transfer_config, has_doorbell
):
    """The engine's hook, its channel and its workers' load pools all follow
    `progress_doorbell.enabled`, read from the config before anything is built:
    a doorbell nobody consumes is never served, connected or rung."""
    from atom.kv_transfer.engine_step_hooks import kv_transfer_step_hooks

    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", raising=False)
    engine = SimpleNamespace(_wake_event=threading.Event())
    config = _hook_config(kv_transfer_config)
    assert progress_doorbell.enabled(config) is has_doorbell
    assert (load_wait.load_wait_hook(engine, config) is not None) is has_doorbell
    if not has_doorbell:
        assert kv_transfer_step_hooks(engine, config) == ()
        # The doorbell stays uninstalled: a ring sets no engine event.
        progress_doorbell.ring()
        assert not engine._wake_event.is_set()


def test_cold_engine_never_holds(engine_core, sim, monkeypatch, seq_factory):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=0.0, delay=None)

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now == t0  # no wait
    stats = _stats(engine)
    assert (stats.steps, stats.skipped, stats.waits) == (1, 1, 0)
    assert mgr.calls[0] == "process_kvconnector_output"  # still shipped early


def test_abort_while_held_releases_blocks(engine_core, sim, monkeypatch, seq_factory):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    free = _free(sched)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=0.02, delay=None)
    _step(engine_core, engine)
    assert seq.status == WAITING_LOAD

    assert sched.abort_request(seq.id)
    assert _free(sched) < free  # the aborted-load protocol: freed on its report
    mgr.land(seq.id)
    _step(engine_core, engine)
    _step(engine_core, engine)
    assert _free(sched) == free
    assert sched._num_parked_remote_kv == 0


# -- several requests ----------------------------------------------------------


def test_hold_waits_for_every_started_load(engine_core, sim, monkeypatch, seq_factory):
    sched, _, (a, b) = _fire(monkeypatch, seq_factory, n=2)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=None)
    mgr.delay = {a.id: 0.03, b.id: 0.08}

    t0 = sim.now
    _step(engine_core, engine)
    elapsed = sim.now - t0

    assert mgr.forwards == [[a.id, b.id]]  # both, in arrival order
    assert elapsed == pytest.approx(0.08)  # until the later one landed
    assert _stats(engine).landed == 2
    assert _stats(engine).wakes >= 1


def test_a_load_that_misses_the_bound_does_not_hold_back_one_that_landed(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (a, b) = _fire(monkeypatch, seq_factory, n=2)
    # Both admittable, nothing else to delay: bound = one tick.
    engine, mgr = _engine(engine_core, sched, sim, tick_s=0.1, delay=None)
    mgr.delay = {a.id: None, b.id: 0.02}

    _step(engine_core, engine)

    assert mgr.forwards == [[b.id]]
    assert a.status == WAITING_LOAD
    stats = _stats(engine)
    assert (stats.landed, stats.timed_out) == (1, 1)


# -- the bound: gain against cost, no constant ----------------------------------


def _partial_prefill(remaining=8):
    return SimpleNamespace(
        is_partial_prefill=True, num_tokens=remaining, num_cached_tokens=0
    )


def _decode():
    return SimpleNamespace(is_partial_prefill=False)


def test_budget_formula(engine_core):
    state = load_wait.LoadWaitState(dp_size=1)
    assert state.budget_s(1, 0) == 0.0  # no forward measured yet
    state.tick_s = 0.2
    assert state.budget_s(0, 0) == 0.0  # nothing to gain
    assert state.budget_s(1, 0) == pytest.approx(0.2)  # nothing to delay: 1 tick
    assert state.budget_s(3, 1) == pytest.approx(0.2)  # never past one tick
    assert state.budget_s(1, 4) == pytest.approx(0.05)
    dp = load_wait.LoadWaitState(dp_size=4)
    dp.tick_s = 0.2
    assert dp.budget_s(1, 4) == pytest.approx(0.0125)  # peers pay too
    assert dp.budget_s(1, 0) == pytest.approx(0.05)


def test_tradeoff_on_a_prefill_only_step(monkeypatch, seq_factory):
    sched, _, (a, b, c) = _fire(monkeypatch, seq_factory, n=3)
    sched.kv_connector.not_ready_ids = {a.id}  # a stays an ordinary waiter
    started = load_wait.prestart_tier_loads(sched)
    assert started == [b, c]
    # a (16 tokens) ahead of b and c: both still fit the 64-token budget, and
    # the step carries a anyway.
    assert load_wait.load_wait_tradeoff(sched, started) == (2, 1)
    sched.running = deque([_partial_prefill()])
    sched._partial_prefill_count = 1
    assert load_wait.load_wait_tradeoff(sched, started) == (2, 2)
    # A load that landed or was aborted is not a gain.
    c.status = SequenceStatus.ABORTED
    assert load_wait.load_wait_tradeoff(sched, started) == (1, 2)
    assert load_wait.load_wait_tradeoff(sched, []) == (0, 1)


def test_tradeoff_stops_at_the_token_budget_and_slots(monkeypatch, seq_factory):
    sched, _, seqs = _fire(monkeypatch, seq_factory, n=6)
    *ahead, last = seqs
    sched.kv_connector.not_ready_ids = {s.id for s in ahead}
    started = load_wait.prestart_tier_loads(sched)
    assert started == [last]
    # 5 x 16 tokens ahead fill the 64-token budget: nothing to gain.
    assert load_wait.load_wait_tradeoff(sched, started)[0] == 0
    sched2, _, _ = _fire(monkeypatch, seq_factory)
    started = load_wait.prestart_tier_loads(sched2)
    sched2.running = deque(_partial_prefill(1) for _ in range(sched2.max_num_seqs))
    sched2._partial_prefill_count = sched2.max_num_seqs
    assert load_wait.load_wait_tradeoff(sched2, started)[0] == 0  # no free slot


def test_running_decodes_shrink_the_bound_to_almost_nothing(
    engine_core, monkeypatch, seq_factory
):
    # The same rule, no special case: every running decode is delayed by a
    # hold, so the bound falls with the decode batch.
    sched, _, _ = _fire(monkeypatch, seq_factory)
    started = load_wait.prestart_tier_loads(sched)
    sched.running = deque(_decode() for _ in range(6))
    gain, cost = load_wait.load_wait_tradeoff(sched, started)
    assert (gain, cost) == (1, 6)
    state = load_wait.LoadWaitState(dp_size=4)
    state.tick_s = 0.012  # a decode step
    assert state.budget_s(gain, cost) == pytest.approx(0.0005)


def test_no_pre_phase_load_while_a_decode_is_running(monkeypatch, seq_factory):
    # Ordering, not tuning: the pre-phase allocates, and a running decode's
    # page reservation is installed only inside `_schedule()`.
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sched.running = deque([_decode()])
    free = _free(sched)
    assert load_wait.prestart_tier_loads(sched) == []
    assert sched.kv_connector.allocs == [] and _free(sched) == free
    assert seq.status == SequenceStatus.WAITING
    assert sched._early_load.take_tick_pass()  # `_schedule()` runs its own pass
    sched.running = deque([_partial_prefill(), _decode()])
    sched._partial_prefill_count = 1
    assert load_wait.prestart_tier_loads(sched) == []
    # Partial prefills only (the P/D prefill case): the pre-phase runs.
    sched.running = deque([_partial_prefill()])
    assert load_wait.prestart_tier_loads(sched) == [seq]


def test_no_decode_prefill_only_step_holds(engine_core, sim, monkeypatch, seq_factory):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=0.03)
    assert not sched.has_running_decode()
    _step(engine_core, engine)
    assert mgr.forwards == [[seq.id]]
    assert _stats(engine).waits == 1


def test_forward_time_is_the_tick(engine_core, sim, monkeypatch, seq_factory):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _ = _engine(engine_core, sched, sim, tick_s=2.0, delay=0, forward_s=0.03)
    _step(engine_core, engine)
    assert _stats(engine).tick_s == pytest.approx(0.03)


def test_dp_dummy_forward_updates_the_tick(engine_core, sim, monkeypatch, seq_factory):
    # An idle DP rank runs dummy forwards paired with its peers' real ones:
    # their wall time is the group's step, so the tick follows it instead of
    # keeping this rank's last real (long prefill) forward.
    sched, _, _ = _fire(monkeypatch, seq_factory)
    # A 500 ms prefill was the last real forward.
    engine, _ = _engine(engine_core, sched, sim, tick_s=0.5, dp=8)

    def dummy_execution(name, wait_out=False):
        assert name == "dummy_execution" and wait_out
        sim.advance(0.03)
        return "fwd"

    engine.runner_mgr = SimpleNamespace(call_func=dummy_execution)
    engine.scheduler = SimpleNamespace(running=())
    engine_core.DPEngineCoreProc._execute_dummy_batch(engine)
    state = _stats(engine)
    assert state.tick_s == pytest.approx(0.03)
    assert state.budget_s(1, 0) == pytest.approx(state.tick_s / 8)


def test_a_peer_decode_makes_the_hold_budget_zero(engine_core):
    state = load_wait.LoadWaitState(dp_size=8)
    state.tick_s = 0.03
    # No decode on this rank (cost 0) and a fresh Store hit: tick / dp_size ...
    assert state.budget_s(1, 0) == pytest.approx(0.03 / 8)
    # ... unless a peer decodes: the hold would add to its ITL.
    assert state.budget_s(1, 0, group_decoding=True) == 0.0
    assert state.budget_s(3, 1, group_decoding=True) == 0.0


def test_a_peer_decode_keeps_the_step_from_holding(
    engine_core, sim, monkeypatch, seq_factory
):
    # This rank has no decode, so its pre-phase still starts and ships the
    # load, but a peer's running decode (reduced on `_sync_dp_state`) leaves
    # nothing to hold for: the step goes on and the load rides the forward.
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, dp=4, delay=None)
    engine.dp_group_decoding = True

    t0 = sim.now
    _step(engine_core, engine)

    assert sim.now == t0  # no wait
    stats = _stats(engine)
    assert (stats.steps, stats.loads, stats.skipped, stats.waits) == (1, 1, 1, 0)
    assert mgr.calls[0] == "process_kvconnector_output"  # still shipped early
    assert seq.status == WAITING_LOAD


def test_prefill_only_group_keeps_the_hold_and_its_bound(
    engine_core, sim, monkeypatch, seq_factory
):
    # The measured case (a P/D prefill instance: no decode on any rank): the
    # group flag is clear, the bound is the same formula as before, and the
    # step holds for the load and prefills it in this step.
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, dp=4, delay=0.03)
    engine.dp_group_decoding = False

    _step(engine_core, engine)

    state = _stats(engine)
    assert mgr.forwards == [[seq.id]]
    assert (state.waits, state.landed, state.timed_out) == (1, 1, 0)
    # tick * gain / (max(1, cost) * dp_size) = 2.0 * 1 / (1 * 4): unchanged.
    assert state.budget_total_s == pytest.approx(2.0 / 4)


def test_sync_dp_state_carries_any_rank_decoding(engine_core, monkeypatch):
    # One more flag on the same all_reduce (no new collective): a peer's
    # running decode reaches every rank as `dp_group_decoding`.
    import torch

    p = engine_core.DPEngineCoreProc.__new__(engine_core.DPEngineCoreProc)
    p.label = "dp0"
    p._shutting_down = False
    p.dp_group = object()
    p.scheduler = SimpleNamespace(has_running_decode=lambda: False)
    calls = []
    peer = {"decoding": 1}

    def all_reduce(tensor, op=None, group=None):
        calls.append(tensor.tolist())
        tensor[4] = max(int(tensor[4]), peer["decoding"])

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert p._sync_dp_state(True, False, False) == (True, False, False)
    assert p.dp_group_decoding is True
    peer["decoding"] = 0
    p._sync_dp_state(True, False, False)
    assert p.dp_group_decoding is False
    p.scheduler = SimpleNamespace(has_running_decode=lambda: True)
    p._sync_dp_state(True, False, False)
    assert calls[-1] == [1, 0, 0, 0, 1]  # this rank's own decode is sent
    assert p.dp_group_decoding is True
    assert len(calls) == 3  # one collective per sync


# -- off is main, one early-load pass per step ------------------------------------


def test_off_step_is_unchanged(engine_core, monkeypatch):
    monkeypatch.setattr(
        load_wait,
        "prestart_tier_loads",
        Mock(side_effect=AssertionError("pre-phase ran")),
    )
    batch = SimpleNamespace(
        req_ids=["r"], connector_meta_output=None, total_seqs_num_prefill=1
    )
    order = Mock()
    scheduler = SimpleNamespace(
        schedule=Mock(return_value=(batch, {})),
        take_rejected=Mock(return_value=[]),
        compute_detailed_aggregates=Mock(),
        metrics=SimpleNamespace(record_forward=Mock()),
        prefill_delayer=None,
    )
    order.attach_mock(scheduler.schedule, "schedule")
    runner = SimpleNamespace(call_func=Mock(return_value="fwd"))
    order.attach_mock(runner.call_func, "call_func")
    poll = Mock(return_value=False)
    order.attach_mock(poll, "poll")
    engine = SimpleNamespace(
        step_hooks=(),
        scheduler=scheduler,
        kv_transfer_enabled=True,
        runner_mgr=runner,
        _poll_kv_transfer_progress=poll,
        _wake_event=threading.Event(),
        _postprocess=Mock(),
    )
    assert engine_core.EngineCore._process_engine_step_inner(engine) is True
    assert [c[0] for c in order.mock_calls] == ["schedule", "call_func", "poll"]


@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_one_lookup_prefetch_and_one_early_load_pass_per_step(
    engine_core, sim, monkeypatch, seq_factory, on
):
    sched, _, seqs = _fire(monkeypatch, seq_factory, n=2)
    sched.kv_connector.not_ready_ids = {s.id for s in seqs}  # stay waiting
    events = []
    conn = sched.kv_connector
    prefetch = conn.prefetch_lookups
    early_load = sched._early_load_tier_prefixes

    def counting_prefetch(waiting):
        events.append("prefetch")
        return prefetch(waiting)

    def tracing_early_load():
        events.append("early_load")
        return early_load()

    conn.prefetch_lookups = counting_prefetch
    monkeypatch.setattr(sched, "_early_load_tier_prefixes", tracing_early_load)
    engine, _ = _engine(engine_core, sched, sim, on=on, delay=None)
    for _ in range(3):
        events.clear()
        _step(engine_core, engine)
        assert events == ["prefetch", "early_load"]
    assert sched._early_load.tick == 3


def test_state_load_queued_by_the_pre_phase_ships_with_its_first_build(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    conn = sched.kv_connector
    queued, enqueued, shipped = [], [], []
    record_alloc = conn.update_state_after_alloc

    def update_state_after_alloc(s):
        record_alloc(s)
        queued.append((s.id, "state-hash", 0))

    def take_state_loads():
        out = list(queued)
        queued.clear()
        return out

    def enqueue_state_loads(loads):
        enqueued.extend(loads)
        return True

    def build_connector_meta():
        meta = SimpleNamespace(reqs_to_recv={"load": object()}, state=list(enqueued))
        enqueued.clear()
        return meta

    conn.update_state_after_alloc = update_state_after_alloc
    conn.enqueue_state_loads = enqueue_state_loads
    conn.build_connector_meta = build_connector_meta
    monkeypatch.setattr(
        sched.block_manager, "take_state_loads", take_state_loads, raising=False
    )
    engine, mgr = _engine(engine_core, sched, sim, tick_s=0.01, delay=None)
    inner = mgr.call_func

    def call_func(name, *args, **kwargs):
        if name == "process_kvconnector_output":
            shipped.append(args[0])
        return inner(name, *args, **kwargs)

    mgr.call_func = call_func
    _step(engine_core, engine)
    assert shipped and shipped[0].state == [(seq.id, "state-hash", 0)]


# -- the doorbell -------------------------------------------------------------------


def test_doorbell_coalesces_until_rearmed():
    sent = []
    progress_doorbell.ring()  # not installed: a no-op
    progress_doorbell.install(lambda: sent.append(1))
    progress_doorbell.ring()
    progress_doorbell.ring()
    assert sent == [1]
    progress_doorbell.rearm()
    progress_doorbell.ring()
    assert sent == [1, 1]
    progress_doorbell.install(lambda: sent.append(2), coalesce=False)
    progress_doorbell.ring()
    progress_doorbell.ring()
    assert sent == [1, 1, 2, 2]


def test_a_failed_send_does_not_silence_the_doorbell():
    calls = []

    def send():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("queue closed")

    progress_doorbell.install(send)
    seen = progress_doorbell.rings()
    progress_doorbell.ring()
    assert progress_doorbell.rings() == seen  # a failed send is not a ring
    progress_doorbell.ring()
    assert len(calls) == 2
    assert progress_doorbell.rings() == seen + 1


def test_load_executor_rings_after_the_job_recorded_its_result():
    record, seen = [], []
    progress_doorbell.install(lambda: seen.append(list(record)))
    pool = LoadExecutor(max_workers=1)
    pool.submit(record.append, "done")
    pool.shutdown(wait=True)
    assert seen == [["done"]]


def _doorbell_config(monkeypatch, *, event_wait=True, kv_transfer_config=STORE):
    monkeypatch.setattr(
        progress_doorbell.envs, "ATOM_OFFLOAD_LOAD_EVENT_WAIT", event_wait
    )
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        is_multinode_tp=False,
        parallel_config=SimpleNamespace(data_parallel_master_ip="127.0.0.1"),
        kv_progress_doorbell_addr=None,
    )


@pytest.mark.parametrize(
    "event_wait, kv_transfer_config", [(False, STORE), (True, DENSE), (True, {})]
)
def test_the_engine_serves_no_doorbell_where_nobody_consumes_its_rings(
    monkeypatch, event_wait, kv_transfer_config
):
    config = _doorbell_config(
        monkeypatch, event_wait=event_wait, kv_transfer_config=kv_transfer_config
    )
    assert progress_doorbell.serve(config) is None
    assert config.kv_progress_doorbell_addr is None


def test_a_message_on_the_served_channel_rings_the_engines_doorbell(monkeypatch):
    """The engine binds the channel before its workers start and hands them
    its address; each message rings its doorbell, as `OffloadLoadWait`
    installs it, until the engine closes the channel."""
    config = _doorbell_config(monkeypatch)
    channel = progress_doorbell.serve(config)
    assert config.kv_progress_doorbell_addr == channel.addr
    rung = threading.Semaphore(0)
    progress_doorbell.install(rung.release, coalesce=False)
    seen = progress_doorbell.rings()
    ctx = zmq.Context()
    push = ctx.socket(zmq.PUSH)
    push.connect(channel.addr)
    try:
        push.send(b"")
        push.send(b"")
        assert rung.acquire(timeout=5) and rung.acquire(timeout=5)
        assert progress_doorbell.rings() == seen + 2
    finally:
        push.close(linger=0)
        ctx.term()
        channel.close()
    channel._listener.join(timeout=5)
    assert not channel._listener.is_alive()


class _HeldPush:
    """A worker's push whose sends stay out until released, and that records
    whether two were ever out at once; counts its constructions."""

    made = 0

    def __init__(self, addr):
        type(self).made += 1
        self.inside = threading.Lock()
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()
        self.overlapped = threading.Event()
        _HeldPush.last = self

    def send_bytes(self, data):
        if not self.inside.acquire(blocking=False):
            self.overlapped.set()
            return
        self.entered.release()
        self.release.wait(timeout=5)
        self.inside.release()


def test_a_workers_sends_go_out_one_at_a_time(monkeypatch):
    """A ring after `rearm` may start while the previous send is still out:
    the worker's push takes them one at a time (a ZMQ socket is not
    thread-safe), outside `ring`'s own lock."""
    monkeypatch.setattr(progress_doorbell, "PushSender", _HeldPush)
    assert progress_doorbell.connect("ipc://engine-doorbell")
    push = _HeldPush.last
    seen = progress_doorbell.rings()
    first = threading.Thread(target=progress_doorbell.ring)
    first.start()
    assert push.entered.acquire(timeout=5)
    progress_doorbell.rearm()
    assert progress_doorbell.rings() == seen + 1  # the state lock is free meanwhile
    second = threading.Thread(target=progress_doorbell.ring)
    second.start()
    second.join(timeout=0.2)
    assert second.is_alive()  # waits for the first send, not alongside it
    push.release.set()
    first.join()
    second.join()
    assert not push.overlapped.is_set()
    assert progress_doorbell.rings() == seen + 2


def test_a_worker_connects_once(monkeypatch):
    monkeypatch.setattr(_HeldPush, "made", 0)
    monkeypatch.setattr(progress_doorbell, "PushSender", _HeldPush)
    assert progress_doorbell.connect("ipc://engine-doorbell")
    assert progress_doorbell.connect("ipc://engine-doorbell")
    assert _HeldPush.made == 1
    assert not progress_doorbell.connect(None)


def test_a_workers_load_threads_ring_through_its_own_socket(tmp_path):
    """A burst of rings from the load pool's threads coalesces into one push
    until the worker answers (`rearm`)."""
    addr = f"ipc://{tmp_path}/doorbell"
    ctx = zmq.Context()
    engine = ctx.socket(zmq.PULL)
    engine.bind(addr)
    engine.setsockopt(zmq.RCVTIMEO, 5000)
    try:
        progress_doorbell.connect(addr)
        rings = [threading.Thread(target=progress_doorbell.ring) for _ in range(8)]
        for t in rings:
            t.start()
        for t in rings:
            t.join()
        progress_doorbell.rearm()
        progress_doorbell.ring()
        assert [engine.recv(), engine.recv()] == [b"", b""]
        assert not engine.poll(100)  # the burst before `rearm` sent one
    finally:
        engine.close(linger=0)
        ctx.term()


@pytest.mark.parametrize("addr", ["ipc://engine-doorbell", None])
def test_an_offload_worker_rings_exactly_where_its_engine_serves_a_doorbell(
    monkeypatch, addr
):
    """The worker follows the engine's decision, the address it was handed:
    it reads neither the env nor the connector for it."""
    monkeypatch.setattr(progress_doorbell, "PushSender", _HeldPush)
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    worker = OffloadWorkerMixin.__new__(OffloadWorkerMixin)
    worker._init_worker_common(
        SimpleNamespace(kv_transfer_config=STORE, kv_progress_doorbell_addr=addr)
    )
    try:
        assert progress_doorbell.installed() is (addr is not None)
        assert isinstance(worker._load_executor, LoadExecutor) is (addr is not None)
    finally:
        worker._load_executor.shutdown()
        worker._save_executor.shutdown()


def test_engine_exit_stops_the_doorbell_channel(engine_core, monkeypatch):
    """`exit` only signals the listener, which closes the channel itself."""
    channel = progress_doorbell.serve(_doorbell_config(monkeypatch))
    engine = engine_core.EngineCore.__new__(engine_core.EngineCore)
    engine.label = "test"
    engine.still_running = True
    engine.kv_progress_doorbell = channel
    engine.output_queue = queue.Queue()
    engine.output_thread = SimpleNamespace(join=lambda timeout: None)
    engine.exit()
    channel._listener.join(timeout=5)
    assert not channel._listener.is_alive()


def test_engines_whose_step_runs_no_hooks_serve_no_doorbell(engine_core):
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

    assert engine_core.EngineCore.runs_step_hooks
    assert engine_core.DPEngineCoreProc.runs_step_hooks
    for cls in (
        engine_core.PrefillEngineCore,
        engine_core.DecodeEngineCore,
        PPEngineCoreProc,
    ):
        assert not cls.runs_step_hooks, cls.__name__


def test_offload_worker_rearms_the_doorbell_in_get_finished():
    sent = []
    progress_doorbell.install(lambda: sent.append(1))
    worker = OffloadWorkerMixin.__new__(OffloadWorkerMixin)
    worker._lock = threading.Lock()
    worker._done_load, worker._failed_load, worker._done_save = {"a"}, set(), set()
    worker._connector_completions = set()
    progress_doorbell.ring()
    progress_doorbell.ring()  # coalesced
    assert worker.get_finished().finished_loading == {"a"}
    progress_doorbell.ring()  # rearmed by the answer
    assert sent == [1, 1]


_LOAD_WAIT_STATE_NAMES = frozenset(
    {
        "load_wait",
        "LoadWait",
        "prestart",
        "_load_event_wait",
        "kv_doorbell_event",
        "kv_aggregation_started_at",
        "ATOM_OFFLOAD_LOAD_EVENT_WAIT",
        "ATOM_OFFLOAD_LOAD_WAIT_HOLD",
        "rearm",
    }
)


def _load_wait_state_names(source):
    """Find feature state in identifiers and keys, excluding documentation."""
    tree = ast.parse(source)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    docstrings = set()
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
        ):
            value = node.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                docstrings.add(value)
    found = set()
    for node in ast.walk(tree):
        values = []
        if isinstance(node, ast.Name):
            values.append(node.id)
        elif isinstance(node, ast.Attribute):
            parent = parents.get(node)
            # This existing block-manager operation has its own lifecycle.
            # Its invocation does not introduce load-wait state in the engine.
            prefix_rearm_call = (
                node.attr == "rearm_shared_prefix"
                and isinstance(parent, ast.Call)
                and parent.func is node
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "block_manager"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
            )
            if not prefix_rearm_call:
                values.append(node.attr)
        elif isinstance(node, ast.arg):
            values.append(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            values.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node not in docstrings:
                values.append(node.value)
        elif isinstance(node, ast.alias):
            values.extend(node.name.split("."))
            if node.asname is not None:
                values.append(node.asname)
        elif isinstance(node, ast.ImportFrom):
            values.append(node.module or "")
        found.update(
            name
            for name in _LOAD_WAIT_STATE_NAMES
            if any(name in value for value in values)
        )
    return sorted(found)


def test_shared_engine_classes_carry_no_load_wait_state():
    root = Path(__file__).resolve().parents[1] / "atom" / "model_engine"
    for name in ("engine_core.py", "scheduler.py", "async_proc.py", "model_runner.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert _load_wait_state_names(source) == [], name


@pytest.mark.parametrize(
    "source, expected",
    [
        ("self.block_manager.rearm_shared_prefix(seq)", []),
        ("# rearm is discussed in a comment\npass", []),
        ("self.rearm = None", ["rearm"]),
        ("self._load_wait = object()", ["load_wait"]),
        ("self.load_wait_state = None", ["load_wait"]),
        ("self.rearm_shared_prefix = None", ["rearm"]),
        ("self.other.rearm_shared_prefix(seq)", ["rearm"]),
        ("from atom.offload.load_wait import helper", ["load_wait"]),
        ("setattr(self, '_load_wait', value)", ["load_wait"]),
        ('"""load_wait documentation"""\npass', []),
        ("self._load_event_wait = False", ["_load_event_wait"]),
        ("getattr(self, 'kv_doorbell_event')", ["kv_doorbell_event"]),
        (
            "os.environ.get('ATOM_OFFLOAD_LOAD_WAIT_HOLD')",
            ["ATOM_OFFLOAD_LOAD_WAIT_HOLD"],
        ),
        ("from atom.offload import load_wait", ["load_wait"]),
        ("def prestart(self): pass", ["prestart"]),
        ("def f(rearm): pass", ["rearm"]),
        ("class LoadWait: pass", ["LoadWait"]),
    ],
)
def test_load_wait_state_check_matches_identifiers(source, expected):
    assert _load_wait_state_names(source) == expected


# -- a load parked on its Store lease renewal -----------------------------------------


# The hold's bound while a real-clock thread must release the load: a broken
# release waits it out, a loaded runner's thread delays never come near it.
STALLED_RENEWAL_BOUND_S = 30.0


def _hold_for_a_renewal(engine_core, clock, monkeypatch, *, sim):
    """Hold a step for one load parked on its async Store lease renewal
    (`ATOM_STORE_ASYNC_RENEW`). Each shipped GET lands 20 ms later.

    On simulated time (`sim`) the renewal finishes at 30 ms, bound 2 s.
    Without it the renewal stalls: only the Store client's own expiry alarm,
    a thread on the real clock, can release the load at the renewal's 0.1 s
    timeout, so the hold's bound is `STALLED_RENEWAL_BOUND_S`, far past any
    thread's delay. Returns (seconds held, GETs shipped, loads reported, wait
    stats)."""
    from concurrent.futures import Future

    from test_mooncake_store_offload import (
        _arm_load,
        _config,
        _install_future,
        _seq,
    )

    from atom.kv_transfer.offload.mooncake_store import async_lookup
    from atom.kv_transfer.offload.mooncake_store.scheduler import (
        MooncakeStoreOffloadScheduler,
    )

    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    connector = MooncakeStoreOffloadScheduler(_config("kv_consumer"))
    seq = _seq(59, 50)
    _arm_load(connector, seq, hbm=16, lmc=40)
    clock.now += 2.0  # old enough to need a renewal
    future = Future()
    if sim is None:
        # Real clock: the renewal's timeout passes while the step is held.
        monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", 0.1)
        client = connector._lookup_client
        client.renew_executor.shutdown()
        client.renew_executor = SimpleNamespace(
            submit=lambda fn, keys: future, shutdown=lambda: None
        )
    else:
        _install_future(connector, clock, monkeypatch, future, [])

    event = threading.Event() if sim is None else sim.event()
    shipped, worker_landed, reported = [], set(), set()
    pending = []

    def land():
        worker_landed.add(seq.id)
        progress_doorbell.ring()  # the worker's marker, rung in the engine

    def call_func(name, meta):
        assert name == "process_kvconnector_output"
        shipped.extend(r.load_operation for r in meta.requests)
        if sim is None:
            threading.Timer(0.02, land).start()  # the GET lands 20 ms later
        else:
            sim.after(0.02, land)

    def collect():
        answer = None
        if pending:
            answer = pending.pop()
            reported.update(answer)
        pending.append(set(worker_landed))
        event.set()
        return answer

    monkeypatch.setattr(load_wait, "prestart_tier_loads", lambda sched: [seq])
    monkeypatch.setattr(load_wait, "load_wait_tradeoff", lambda sched, s: (1, 0))
    scheduler = SimpleNamespace(
        kv_connector=connector,
        _still_loading=lambda s: s.id not in reported,
    )
    engine = SimpleNamespace(
        scheduler=scheduler,
        runner_mgr=SimpleNamespace(call_func=call_func),
        _collect_kv_transfer_progress=collect,
        _wake_event=event,
        label="test",
    )
    hook = load_wait.OffloadLoadWait(engine, 1, hold=True)
    if sim is None:
        hook.state.tick_s = STALLED_RENEWAL_BOUND_S
        now = time.monotonic
    else:
        hook.state.tick_s = 2.0
        sim.after(0.03, future.set_result, 5)  # the renewal finishes
        now = sim.monotonic
    try:
        t0 = now()
        hook.before_schedule()
        elapsed = now() - t0
        assert not connector._reqs_need_recv
        return elapsed, shipped, reported, seq, hook.state
    finally:
        connector.close()


def test_renewal_finishing_mid_hold_wakes_it_and_ships_the_load(
    engine_core,
    sim,
    aiter_arch,  # noqa: F811 (fixture)
    cluster,  # noqa: F811 (fixture)
    scheduler_clock,  # noqa: F811 (fixture)
    monkeypatch,
):
    """`ATOM_STORE_ASYNC_RENEW`: the renewal's completion rings the engine's
    doorbell, the hold ships the GET it released, and the GET's own landing
    ends the hold -- long before its bound."""
    elapsed, shipped, reported, seq, stats = _hold_for_a_renewal(
        engine_core, scheduler_clock, monkeypatch, sim=sim
    )
    assert len(shipped) == 1  # the GET went out once, after the renewal
    assert reported == {seq.id}
    # Ended by events (renewal at 30 ms, its GET 20 ms later), not the 2 s bound.
    assert elapsed == pytest.approx(0.05)
    assert (stats.waits, stats.landed, stats.timed_out) == (1, 1, 0)
    assert stats.wakes >= 2  # the renewal, then the GET


def test_renewal_stalled_past_its_timeout_wakes_the_hold_and_ships_the_load(
    engine_core,
    aiter_arch,  # noqa: F811 (fixture)
    cluster,  # noqa: F811 (fixture)
    scheduler_clock,  # noqa: F811 (fixture)
    monkeypatch,
):
    """A renewal that never finishes rings nothing itself, but at its timeout
    the load may go out ("timeout"): the expiry rings the doorbell, the hold
    ships the GET and ends on its landing, not at its bound."""
    elapsed, shipped, reported, seq, stats = _hold_for_a_renewal(
        engine_core, scheduler_clock, monkeypatch, sim=None
    )
    assert len(shipped) == 1  # the GET went out at the renewal's timeout
    assert reported == {seq.id}
    assert 0.1 <= elapsed < STALLED_RENEWAL_BOUND_S
    assert (stats.waits, stats.landed, stats.timed_out) == (1, 1, 0)
    assert stats.wakes >= 2  # the renewal's expiry, then the GET
