# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KV_FRESH_POLL_MS: a send / save done during a forward frees its
request before the next schedule(), not one forward later."""

import logging
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_scheduler import _ConnectorNamespace

from atom.kv_transfer.completion_poll import (
    FreshCompletionPoll,
    fresh_completion_poll_hook,
)
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.async_proc import AsyncIOProcManager

EngineCore = engine_core.EngineCore


def _deferred():
    """A finished producer request deferred on a P/D send and a Store save."""
    sched = Scheduler(MockConfig())
    seq = Sequence([1, 2, 3, 4], 4)
    sched.add(seq)
    sched.schedule()
    send, save = set(), set()

    def process_completions(out):
        save.difference_update(str(r) for r in out.finished_saving)
        return out

    sched.kv_connector = _ConnectorNamespace(
        is_producer=True,
        request_finished=lambda s: (send.add(str(s.id)), save.add(str(s.id))),
        should_defer_free=lambda s: str(s.id) in send or str(s.id) in save,
        send_finished=lambda rid: send.discard(str(rid)),
        process_completions=process_completions,
    )
    sched.postprocess(
        [seq],
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(2,)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
    )
    assert seq.id in sched.deferred_free_blocks
    return sched, seq


def _manager():
    manager = AsyncIOProcManager.__new__(AsyncIOProcManager)
    manager.label = "test-kv-manager"
    manager.proc_num = 1
    manager.kv_output_aggregator = None
    manager.kv_outputs_queues = [queue.Queue()]
    manager._pending_kv_aggregation = None
    return manager


class _Worker:
    """Answers each broadcast aggregation with what is done when it is asked
    (an idle worker answers at once), `delay` seconds later, and wakes the
    engine as the manager's KV output thread does."""

    def __init__(self, manager, event, delay=0.0):
        self.manager, self.event, self.delay = manager, event, delay
        self.sending, self.saving = set(), set()
        self.answering = True
        self.asked = 0
        manager.rpc_broadcast_mq = SimpleNamespace(enqueue=self.enqueue)

    def enqueue(self, msg):
        self.asked += 1
        self.enqueued_at = time.monotonic()
        if not self.answering:
            return
        out = KVConnectorOutput(
            finished_sending=self.sending, finished_saving=self.saving
        )
        self.sending, self.saving = set(), set()
        if self.delay:
            threading.Timer(self.delay, self._reply, (out,)).start()
        else:
            self._reply(out)

    def _reply(self, out):
        self.manager.kv_outputs_queues[0].put(out)
        self.event.set()

    def finish(self, seq):
        self.sending.add(seq.id)
        self.saving.add(seq.id)


def _engine(sched, delay=0.0):
    manager = _manager()
    event = threading.Event()
    worker = _Worker(manager, event, delay)
    engine = SimpleNamespace(
        scheduler=sched,
        runner_mgr=manager,
        kv_transfer_enabled=True,
        _wake_event=event,
        label="test",
    )
    engine._collect_kv_transfer_progress = (
        lambda: EngineCore._collect_kv_transfer_progress(engine)
    )
    engine.has_pending_kv_work = lambda: EngineCore.has_pending_kv_work(engine)
    return engine, worker


def _hook(engine, wait_ms=500.0):
    return FreshCompletionPoll(engine, wait_ms / 1e3)


def _forward(engine, hook, worker, seq):
    """Forward N: the send and save finish while it runs; then, as the engine
    step does, the hooks hear of its end and the post-forward poll applies the
    answer taken before it and asks the next."""
    worker.finish(seq)
    hook.on_forward_done(1.0)
    EngineCore._collect_kv_transfer_progress(engine)


def test_completion_during_a_forward_frees_before_the_next_schedule():
    sched, seq = _deferred()
    engine, worker = _engine(sched, delay=0.02)
    hook = _hook(engine)
    EngineCore._collect_kv_transfer_progress(engine)  # out before forward N
    time.sleep(0.05)  # answered before forward N started
    _forward(engine, hook, worker, seq)
    # The pipelined path: still held until the poll after forward N+1.
    assert seq.id in sched.deferred_free_blocks

    t0 = time.monotonic()
    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    assert time.monotonic() - t0 < 0.5  # the answer's arrival, not the bound


def test_a_query_asked_before_the_forward_is_not_taken_as_fresh():
    sched, seq = _deferred()
    engine, worker = _engine(sched, delay=0.02)
    hook = _hook(engine)
    EngineCore._collect_kv_transfer_progress(engine)  # out before forward N
    # Forward N ends and the post-forward poll found a TP rank's answer
    # missing: the query still out predates the forward.
    worker.finish(seq)
    hook.on_forward_done(1.0)
    time.sleep(0.05)  # that stale answer has arrived by now

    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    assert worker.asked == 3  # before forward N, once after it, then pipelined


def test_no_query_out_asks_one_and_waits_for_it():
    sched, seq = _deferred()
    engine, worker = _engine(sched, delay=0.02)
    hook = _hook(engine)
    worker.finish(seq)
    hook.on_forward_done(1.0)

    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    assert worker.asked == 2  # the one it sent, then pipelined


def test_the_wait_is_bounded_when_no_answer_comes():
    sched, seq = _deferred()
    engine, worker = _engine(sched)
    hook = _hook(engine, wait_ms=50.0)
    EngineCore._collect_kv_transfer_progress(engine)
    worker.answering = False
    _forward(engine, hook, worker, seq)

    t0 = time.monotonic()
    hook.before_schedule()

    assert 0.04 <= time.monotonic() - t0 < 0.5
    assert seq.id in sched.deferred_free_blocks

    # Missed, it still does not wait again within the same forward.
    engine._collect_kv_transfer_progress = Mock(return_value=None)
    hook.before_schedule()
    engine._collect_kv_transfer_progress.assert_not_called()


def test_at_most_one_wait_per_forward_and_none_without_pending_work():
    sched, seq = _deferred()
    engine, worker = _engine(sched)
    hook = _hook(engine)
    EngineCore._collect_kv_transfer_progress(engine)
    _forward(engine, hook, worker, seq)
    hook.before_schedule()
    asked = worker.asked
    assert seq.id not in sched.deferred_free_blocks

    engine.has_pending_kv_work = lambda: True
    hook.before_schedule()  # same forward: no wait
    assert worker.asked == asked

    engine.has_pending_kv_work = lambda: False
    hook.on_forward_done(1.0)  # a new forward, nothing pending
    hook.before_schedule()
    assert worker.asked == asked

    engine.has_pending_kv_work = lambda: True
    hook.before_schedule()  # pending again: one wait
    # The query out since the last poll is stale; one fresh one after it.
    assert worker.asked == asked + 2


def test_a_cold_engine_never_waits():
    sched, _ = _deferred()
    engine, worker = _engine(sched)
    _hook(engine).before_schedule()  # no forward yet
    assert worker.asked == 0


def test_kv_aggregation_asked_at_follows_the_outstanding_query():
    manager = _manager()
    manager.rpc_broadcast_mq = Mock()
    assert manager.kv_aggregation_asked_at() is None
    t0 = time.monotonic()
    assert manager.call_func_with_aggregation("async_proc_aggregation") is None
    asked = manager.kv_aggregation_asked_at()
    assert t0 <= asked <= time.monotonic()
    manager.kv_outputs_queues[0].put(KVConnectorOutput())
    assert manager.call_func_with_aggregation("async_proc_aggregation") is not None
    assert manager.kv_aggregation_asked_at() >= asked  # the next one is out


def test_the_load_wait_takes_the_query_the_fresh_poll_restarted(monkeypatch):
    """Both hooks on. A tier load rang before the fresh poll ran; the fresh
    poll's last apply restarted the query, after that ring, so its answer
    holds the load: the load wait takes it as fresh instead of asking again
    (its query time comes from the manager, its ring time from the ring)."""
    from atom.kv_transfer import progress_doorbell
    from atom.kv_transfer.offload import load_wait

    sched, seq = _deferred()
    sched.kv_connector.build_connector_meta = lambda: None
    engine, worker = _engine(sched, delay=0.02)
    monkeypatch.setattr(load_wait, "prestart_tier_loads", lambda scheduler: [])
    loads = load_wait.OffloadLoadWait(engine, 1, hold=False)
    try:
        loads.state.tick_s = 0.5
        fresh = _hook(engine)
        EngineCore._collect_kv_transfer_progress(engine)  # out before forward N
        time.sleep(0.05)
        _forward(engine, fresh, worker, seq)
        loads.on_forward_done(1.0)
        progress_doorbell.ring()  # a tier load landed

        fresh.before_schedule()
        assert seq.id not in sched.deferred_free_blocks
        asked = worker.asked
        loads.before_schedule()

        assert loads.state.fresh == 1
        # It applied the fresh poll's restarted query, which asked the next.
        assert worker.asked == asked + 1
    finally:
        progress_doorbell.install(None)


def test_a_query_is_dated_no_later_than_its_broadcast():
    """A ring noted after the broadcast but before the stamp must not make an
    answer that misses its completion read as fresh."""
    sched, _ = _deferred()
    engine, worker = _engine(sched)
    worker.answering = False
    EngineCore._collect_kv_transfer_progress(engine)
    assert engine.runner_mgr.kv_aggregation_asked_at() <= worker.enqueued_at


def test_a_ring_not_yet_dated_reads_as_taken_now(monkeypatch):
    from atom.kv_transfer import progress_doorbell
    from atom.kv_transfer.offload import load_wait

    engine = SimpleNamespace(_wake_event=threading.Event())
    loads = load_wait.OffloadLoadWait(engine, 1, hold=False)
    try:
        progress_doorbell.ring()
        noted, rung_at = loads._last_ring
        assert noted == progress_doorbell.rings()
        assert loads._take_doorbell() == rung_at  # dated on arrival
        # A ring counted but not dated yet (its callback still running).
        monkeypatch.setattr(progress_doorbell, "rings", lambda: noted + 1)
        t0 = time.monotonic()
        assert loads._take_doorbell() >= t0
    finally:
        progress_doorbell.install(None)


# -- the engine step ------------------------------------------------------------


def test_the_step_stamps_the_forward_end_before_the_post_forward_poll(monkeypatch):
    """`EngineCore._process_engine_step_inner` runs the hook before
    `schedule()` and tells it the forward ended before the post-forward poll
    asks the next query: that query is the fresh one."""
    monkeypatch.setattr(engine_core.tracing, "record_forward", Mock())
    order = Mock()
    batch = SimpleNamespace(
        req_ids=["r"], connector_meta_output=None, total_seqs_num_prefill=0
    )
    order.schedule.return_value = (batch, {"r": object()})
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            schedule=order.schedule,
            take_rejected=Mock(return_value=[]),
            compute_detailed_aggregates=Mock(),
            metrics=SimpleNamespace(record_forward=Mock()),
            prefill_delayer=None,
        ),
        kv_transfer_enabled=True,
        runner_mgr=SimpleNamespace(call_func=Mock(return_value="forward-result")),
        _wake_event=threading.Event(),
        _postprocess=Mock(),
        label="test",
    )
    hook = FreshCompletionPoll(engine, 0.1)
    hook.before_schedule = order.before_schedule
    engine.step_hooks = (hook,)
    engine._poll_kv_transfer_progress = lambda: order.poll(hook._forward_end)

    t0 = time.monotonic()
    assert EngineCore._process_engine_step_inner(engine) is True

    assert [c[0] for c in order.mock_calls] == ["before_schedule", "schedule", "poll"]
    stamped = order.poll.call_args.args[0]
    assert t0 <= stamped <= time.monotonic()


# -- where the flag applies -------------------------------------------------------


def _config(kv, dp_size=4, enable_dwdp=True):
    return SimpleNamespace(
        kv_transfer_config=kv,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        enable_dwdp=enable_dwdp,
    )


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
_CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
_OFFLOAD = {"kv_connector": "mooncake_store", "kv_role": "offload"}


@pytest.mark.parametrize(
    "kv, dp_size, enable_dwdp, on",
    [
        (_PRODUCER, 4, True, True),
        ({"kv_connector": "multi", "connectors": [_PRODUCER, _OFFLOAD]}, 4, True, True),
        (_PRODUCER, 1, False, False),
        (_PRODUCER, 4, False, False),
        (_CONSUMER, 4, True, False),
        (_OFFLOAD, 4, True, False),
        # An offload tier may take kv_producer (save only): still aggregated.
        ({"kv_connector": "mooncake_store", "kv_role": "kv_producer"}, 4, True, False),
        # A P/D connector without kv_role is a producer.
        ({"kv_connector": "mooncake"}, 4, True, True),
    ],
    ids=[
        "dwdp-producer",
        "dwdp-multi-producer",
        "plain-producer",
        "lockstep-dp-producer",
        "dwdp-decode",
        "dwdp-aggregated",
        "dwdp-aggregated-save-only-tier",
        "dwdp-producer-default-role",
    ],
)
def test_the_flag_runs_on_a_dwdp_prefill_only(
    kv, dp_size, enable_dwdp, on, monkeypatch, caplog
):
    """Measured on a DWDP P/D prefill only; everywhere else it warns and
    stays off."""
    config = _config(kv, dp_size=dp_size, enable_dwdp=enable_dwdp)
    engine = SimpleNamespace(label="test")
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    with caplog.at_level(logging.WARNING, logger="atom"):
        hook = fresh_completion_poll_hook(engine, config)
    assert (hook is not None) is on
    if on:
        assert hook.wait_s == pytest.approx(0.02) and hook._engine is engine
        assert not caplog.records
    else:
        [record] = caplog.records
        assert "stays off: only a DWDP P/D prefill" in record.getMessage()
    caplog.clear()
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "0")
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert fresh_completion_poll_hook(engine, config) is None
    assert not caplog.records  # off by default says nothing


def test_the_fresh_poll_runs_ahead_of_the_load_wait(monkeypatch):
    from atom.kv_transfer import engine_step_hooks
    from atom.kv_transfer.offload import load_wait

    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    other = object()
    monkeypatch.setattr(load_wait, "load_wait_hook", lambda engine, config: other)
    engine = SimpleNamespace(label="test")
    hooks = engine_step_hooks.kv_transfer_step_hooks(engine, _config(_PRODUCER))
    assert len(hooks) == 2
    assert isinstance(hooks[0], FreshCompletionPoll) and hooks[1] is other


def _engine_core(monkeypatch, **overrides):
    """The real `EngineCore.__init__`, its runners, threads and DP group
    stubbed."""
    cls = EngineCore
    monkeypatch.setattr(
        engine_core.threading,
        "Thread",
        lambda **k: SimpleNamespace(start=lambda: None),
    )
    monkeypatch.setattr(
        engine_core,
        "init_exit_handler",
        lambda core: setattr(core, "_finalizer", lambda: None),
    )
    monkeypatch.setattr(cls, "_init_data_parallel", lambda *a: None)
    monkeypatch.setattr(cls, "_post_model_load_hook", lambda *a: None)
    monkeypatch.setattr(engine_core.StateRuntime, "from_wire", lambda wire: None)

    def call(name, *a, **k):
        if name == "get_num_blocks":
            return {"num_kvcache_blocks": 10, "state_runtime": None}
        return True

    monkeypatch.setattr(
        engine_core,
        "AsyncIOProcManager",
        lambda *a, **k: SimpleNamespace(call_func=call),
    )
    monkeypatch.setattr(engine_core, "Scheduler", lambda *a, **k: None)
    monkeypatch.setattr(engine_core, "EngineUtilityHandler", lambda *a, **k: None)
    monkeypatch.setattr(engine_core.tracing, "initialize", lambda: None)
    monkeypatch.setattr(cls, "_freeze_after_startup", lambda *a: None)
    monkeypatch.setattr(cls, "_send_ready_signal", lambda *a: None)
    monkeypatch.setattr(cls, "_init_prefill_delayer", lambda *a, **k: None)
    values = {
        "parallel_config": SimpleNamespace(
            control_address="unused", data_parallel_size=1
        ),
        "tp_world_size": 1,
        "is_multinode_tp": False,
        "pcp_group_size": 1,
        "runner_qualname": "unused",
        "weight_sync_runner": False,
        "enforce_eager": True,
        "disagg_is_decode": False,
        "kv_transfer_config": _PRODUCER,
        "dp_load_balance": "round_robin",
    }
    values.update(overrides)
    return cls(MockConfig(**values), "unused", "unused")


@pytest.mark.parametrize(
    "poll_ms, enable_dwdp, on",
    [("20", True, True), ("0", True, False), ("20", False, False)],
    ids=["dwdp-on", "dwdp-flag-0", "plain-tp"],
)
def test_the_engine_installs_the_hook_on_a_dwdp_prefill(
    monkeypatch, poll_ms, enable_dwdp, on
):
    """Through the real `EngineCore.__init__`: a DWDP P/D prefill engine with
    the flag set runs the fresh poll as a step hook, at the flag's bound; a
    plain-TP prefill does not."""
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", poll_ms)
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    core = _engine_core(monkeypatch, enable_dwdp=enable_dwdp)
    if on:
        [hook] = core.step_hooks
        assert isinstance(hook, FreshCompletionPoll)
        assert hook._engine is core and hook.wait_s == pytest.approx(0.02)
    else:
        assert core.step_hooks == ()


def test_the_flag_reads_its_env(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_KV_FRESH_POLL_MS", raising=False)
    assert envs.ATOM_KV_FRESH_POLL_MS == 0.0
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    assert envs.ATOM_KV_FRESH_POLL_MS == 20.0
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "-1")
    with pytest.raises(ValueError):
        _ = envs.ATOM_KV_FRESH_POLL_MS
