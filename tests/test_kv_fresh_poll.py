# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KV_FRESH_POLL_MS: a send / save done during a forward frees its
request before the next schedule(), not one forward later; and the
`[KV-COMPLETION]` timing that measures that lag."""

import logging
import queue
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_scheduler import _ConnectorNamespace

from atom.kv_transfer.completion_poll import (
    CompletionTiming,
    FreshCompletionPoll,
    completion_timing,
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
        kv_completion_timing=CompletionTiming(dp_rank=0),
        _wake_event=event,
        label="test",
    )
    engine._collect_kv_transfer_progress = (
        lambda: EngineCore._collect_kv_transfer_progress(engine)
    )
    engine.has_pending_kv_work = lambda: EngineCore.has_pending_kv_work(engine)
    return engine, worker


def _hook(engine, wait_ms=500.0):
    return FreshCompletionPoll(engine, wait_ms / 1e3, engine.kv_completion_timing)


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

    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    timing = engine.kv_completion_timing
    assert timing.num_polls == 1 and timing.num_missed == 0
    assert 0.0 < timing.wait_s < 0.5
    assert timing.num_freed == 1


def test_a_query_asked_before_the_forward_is_not_taken_as_fresh():
    sched, seq = _deferred()
    engine, worker = _engine(sched, delay=0.02)
    hook = _hook(engine)
    EngineCore._collect_kv_transfer_progress(engine)  # out before forward N
    time.sleep(0.05)
    # Forward N ends with no post-forward poll (a DP dummy forward).
    worker.finish(seq)
    hook.on_forward_done(1.0)

    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    assert worker.asked == 3  # before forward N, once after it, then pipelined
    assert engine.kv_completion_timing.num_missed == 0


def test_no_query_out_asks_one_and_waits_for_it():
    sched, seq = _deferred()
    engine, worker = _engine(sched, delay=0.02)
    hook = _hook(engine)
    worker.finish(seq)
    hook.on_forward_done(1.0)

    hook.before_schedule()

    assert seq.id not in sched.deferred_free_blocks
    assert engine.kv_completion_timing.num_missed == 0


def test_the_wait_is_bounded_and_counted_when_no_answer_comes():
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
    timing = engine.kv_completion_timing
    assert timing.num_polls == 1 and timing.num_missed == 1
    assert timing.wait_s >= 0.04

    # Missed, it still does not wait again within the same forward.
    asked = worker.asked
    hook.before_schedule()
    assert worker.asked == asked and timing.num_polls == 1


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
    assert engine.kv_completion_timing.num_polls == 1

    engine.has_pending_kv_work = lambda: False
    hook.on_forward_done(1.0)  # a new forward, nothing pending
    hook.before_schedule()
    assert worker.asked == asked

    engine.has_pending_kv_work = lambda: True
    hook.before_schedule()  # pending again: one wait
    # The query out since the last poll is stale; one fresh one after it.
    assert worker.asked == asked + 2
    assert engine.kv_completion_timing.num_polls == 2
    assert engine.kv_completion_timing.num_missed == 0


def test_a_cold_engine_never_waits():
    sched, _ = _deferred()
    engine, worker = _engine(sched)
    _hook(engine).before_schedule()  # no forward yet
    assert worker.asked == 0 and engine.kv_completion_timing.num_polls == 0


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
    hook = FreshCompletionPoll(engine, 0.1, CompletionTiming(dp_rank=0))
    hook.before_schedule = order.before_schedule
    engine.step_hooks = (hook,)
    engine._poll_kv_transfer_progress = lambda: order.poll(hook._forward_end)

    t0 = time.monotonic()
    assert EngineCore._process_engine_step_inner(engine) is True

    assert [c[0] for c in order.mock_calls] == ["before_schedule", "schedule", "poll"]
    stamped = order.poll.call_args.args[0]
    assert t0 <= stamped <= time.monotonic()


def test_a_dp_dummy_forward_ends_a_forward_too():
    engine = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func=Mock(return_value=None)),
        scheduler=SimpleNamespace(running=[]),
    )
    hook = FreshCompletionPoll(engine, 0.1, CompletionTiming(dp_rank=0))
    engine.step_hooks = (hook,)
    t0 = time.monotonic()
    engine_core.DPEngineCoreProc._execute_dummy_batch(engine)
    assert hook._forward_end >= t0


# -- where the flag applies -------------------------------------------------------


def _config(kv, dp_size=1, enable_dwdp=False):
    return SimpleNamespace(
        kv_transfer_config=kv,
        parallel_config=SimpleNamespace(
            data_parallel_rank=3, data_parallel_size=dp_size
        ),
        enable_dwdp=enable_dwdp,
    )


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
_CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


@pytest.mark.parametrize(
    "kv, on",
    [
        (_PRODUCER, True),
        ({"kv_connector": "multi", "connectors": [_PRODUCER, {}]}, True),
        (_CONSUMER, False),
        ({"kv_connector": "mooncake_store", "kv_role": "offload"}, False),
    ],
    ids=["producer", "multi-producer", "consumer", "offload-only"],
)
def test_the_flag_and_the_timing_apply_to_a_producer_only(kv, on, monkeypatch, caplog):
    config = _config(kv)
    timing = completion_timing(config)
    assert (timing is not None) is on
    engine = SimpleNamespace(label="test", kv_completion_timing=timing)
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    with caplog.at_level(logging.WARNING, logger="atom"):
        hook = fresh_completion_poll_hook(engine, config)
    assert (hook is not None) is on
    if on:
        assert hook.wait_s == pytest.approx(0.02) and hook._timing is timing
        assert timing.dp_rank == 3
    else:
        assert "stays off" in caplog.text
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "0")
    assert fresh_completion_poll_hook(engine, config) is None


@pytest.mark.parametrize(
    "dp_size, enable_dwdp, on",
    [(1, False, True), (4, True, True), (4, False, False)],
    ids=["no-dp", "dwdp", "lockstep-dp"],
)
def test_the_flag_stays_off_when_the_dp_ranks_step_in_lockstep(
    dp_size, enable_dwdp, on, monkeypatch, caplog
):
    """A lockstep DP rank's wait would hold the group's forward; DWDP
    engines step alone."""
    config = _config(_PRODUCER, dp_size=dp_size, enable_dwdp=enable_dwdp)
    timing = completion_timing(config)
    assert timing is not None  # timed either way
    engine = SimpleNamespace(label="test", kv_completion_timing=timing)
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    with caplog.at_level(logging.WARNING, logger="atom"):
        hook = fresh_completion_poll_hook(engine, config)
    assert (hook is not None) is on
    assert ("lockstep" in caplog.text) is not on


def test_the_fresh_poll_runs_ahead_of_the_load_wait(monkeypatch):
    from atom.kv_transfer import engine_step_hooks
    from atom.kv_transfer.offload import load_wait

    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    other = object()
    monkeypatch.setattr(load_wait, "load_wait_hook", lambda engine, config: other)
    engine = SimpleNamespace(label="test", kv_completion_timing=CompletionTiming(0))
    hooks = engine_step_hooks.kv_transfer_step_hooks(engine, _config(_PRODUCER))
    assert len(hooks) == 2
    assert isinstance(hooks[0], FreshCompletionPoll) and hooks[1] is other


def test_the_flag_reads_its_env(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_KV_FRESH_POLL_MS", raising=False)
    assert envs.ATOM_KV_FRESH_POLL_MS == 0.0
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "20")
    assert envs.ATOM_KV_FRESH_POLL_MS == 20.0
    monkeypatch.setenv("ATOM_KV_FRESH_POLL_MS", "-1")
    with pytest.raises(ValueError):
        _ = envs.ATOM_KV_FRESH_POLL_MS


# -- the timing ---------------------------------------------------------------------


def test_an_applied_answer_times_the_requests_it_freed():
    sched, seq = _deferred()
    assert seq._deferred_free_at == seq._deferred_save_at  # stamped at finish
    engine, worker = _engine(sched)
    # Deferred 3 s ago; the reclaim clock was refreshed since (a save dispatched).
    seq._deferred_free_at = time.monotonic() - 3.0
    worker.answering = False
    EngineCore._collect_kv_transfer_progress(engine)  # asks; no answer yet
    engine.runner_mgr._pending_kv_aggregation.started_at -= 1.0
    worker.answering = True
    worker.finish(seq)
    worker.enqueue(None)  # the answer to that query, with the done

    EngineCore._collect_kv_transfer_progress(engine)

    assert seq.id not in sched.deferred_free_blocks
    timing = engine.kv_completion_timing
    assert timing.num_freed == timing.num_held == timing.num_lagged == 1
    assert 3.0 <= timing.hold_s < 4.0 and timing.max_hold_s == timing.hold_s
    assert 1.0 <= timing.lag_s < 2.0 and timing.max_lag_s == timing.lag_s


def test_an_answer_that_frees_nothing_times_nothing():
    sched, seq = _deferred()
    engine, worker = _engine(sched)
    worker.answering = False
    EngineCore._collect_kv_transfer_progress(engine)
    worker.answering = True
    worker.sending.add(seq.id)  # the send only: the save still holds it
    worker.enqueue(None)
    EngineCore._collect_kv_transfer_progress(engine)
    assert seq.id in sched.deferred_free_blocks
    assert engine.kv_completion_timing.num_freed == 0


def test_an_untimed_engine_does_not_ask_when_its_query_went_out():
    sched, _ = _deferred()
    engine, _ = _engine(sched)
    engine.kv_completion_timing = None
    engine.runner_mgr.kv_aggregation_asked_at = Mock()
    EngineCore._collect_kv_transfer_progress(engine)
    engine.runner_mgr.kv_aggregation_asked_at.assert_not_called()


def _field(line, name):
    return float(re.search(rf"\b{name}=(-?[\d.]+)", line).group(1))


def test_the_log_line_carries_the_interval_and_resets(caplog, monkeypatch):
    timing = CompletionTiming(dp_rank=2)
    now = time.monotonic()
    held = {
        "a": SimpleNamespace(_deferred_free_at=now - 2.0),
        "b": SimpleNamespace(_deferred_free_at=now - 4.0),
        "c": SimpleNamespace(),  # an abort's, never stamped: freed, no hold
        "d": SimpleNamespace(_deferred_free_at=now - 9.0),  # still held
    }
    timing.note_applied(held, {"d"}, now - 1.0)
    timing.note_poll(0.004, True)
    timing.note_poll(0.002, False)
    monkeypatch.setattr(timing, "_last_log", now - CompletionTiming.LOG_INTERVAL_S)
    with caplog.at_level(logging.INFO, logger="atom"):
        timing.maybe_log(time.monotonic())
    [line] = [r.getMessage() for r in caplog.records]
    assert line.startswith("[KV-COMPLETION] dp=2 last ")
    assert _field(line, "freed") == 3
    assert 3000 <= _field(line, "hold_avg") < 3500  # over the two stamped
    assert 4000 <= _field(line, "hold_max") < 4500
    assert 1000 <= _field(line, "apply_lag_avg") < 1500
    assert _field(line, "fresh_polls") == 2 and _field(line, "fresh_missed") == 1
    assert _field(line, "fresh_wait_avg") == 3.0
    assert _field(line, "fresh_wait_max") == 4.0
    assert timing.num_freed == timing.num_polls == 0 and timing.max_wait_s == 0.0

    caplog.clear()
    monkeypatch.setattr(timing, "_last_log", 0.0)
    with caplog.at_level(logging.INFO, logger="atom"):
        timing.maybe_log(time.monotonic())  # nothing happened: no line
    assert not caplog.records
