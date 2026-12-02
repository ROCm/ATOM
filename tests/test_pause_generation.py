# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pausing generation around a weight update, and resuming after it.

A pause only stops scheduling; what runs waits. The weight update that follows
preempts it (see test_kv_change.py), and after the resume it recomputes its
context on the new weights.
"""

import queue
import threading
from collections import deque
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.model_engine.engine_utility import (
    PAUSE_DRAINED_CMD,
    PAUSE_GENERATION_CMD,
    RESUME_GENERATION_CMD,
    EngineUtilityHandler,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.rollout.async_engine import AsyncLLMEngine
from atom.sampling_params import SamplingParams


def _running(n):
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    seqs = [
        Sequence([10 + i, 11, 12, 13, 14], 4, SamplingParams(max_tokens=40))
        for i in range(n)
    ]
    for seq in seqs:
        sched.add(seq)
    batch, active = sched.schedule()
    sched.postprocess(
        list(active.values()),
        ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True),
        batch=batch,
    )
    return sched, seqs


def _engine(scheduler, cls=EngineCore):
    engine = cls.__new__(cls)
    engine.scheduler = scheduler
    engine.kv_transfer_enabled = False
    engine._next_idle_kv_drain = 0.0
    engine._has_pending_utility = True
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False
    engine._generation_paused = False
    engine._pause_id = None
    engine._ingested_seqs = 0
    engine._wake_event = threading.Event()
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine.label = "test"
    engine._apply_prefix_credit_updates = lambda credits: None
    engine.has_pending_kv_work = lambda: False
    return engine


def _drained(engine):
    """What the manager's poll reads: the engine's reply to ``PAUSE_DRAINED_CMD``."""
    return _run(engine, PAUSE_DRAINED_CMD)["drained"]


def _run(engine, cmd, args=None):
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=engine.scheduler)
    pending = queue.Queue()
    pending.put_nowait((cmd, {} if args is None else args))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    kind, reply = out.get_nowait()
    assert kind == "UTILITY_RESPONSE"
    assert out.empty(), "one answer per command"
    return reply


# ── the commands ───────────────────────────────────────────────────────────


def test_pause_stops_scheduling_and_leaves_what_runs():
    sched, seqs = _running(2)
    engine = _engine(sched)

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "keep"})

    assert reply == {"cmd": PAUSE_GENERATION_CMD}
    assert engine._generation_paused
    assert list(sched.running) == seqs


def test_pause_defaults_to_keep_and_refuses_any_other_mode():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))

    assert "error" not in _run(engine, PAUSE_GENERATION_CMD)
    engine._generation_paused = False

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "abort"})
    assert "unsupported pause mode" in reply["error"]
    assert not engine._generation_paused


def test_resume_lets_the_engine_schedule_again():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _run(engine, PAUSE_GENERATION_CMD)

    reply = _run(engine, RESUME_GENERATION_CMD)

    assert reply == {"cmd": RESUME_GENERATION_CMD}
    assert not engine._generation_paused


def test_paused_update_resumed_recomputes_on_the_new_weights():
    sched, seqs = _running(2)
    engine = _engine(sched)
    handler_runs = []

    _run(engine, PAUSE_GENERATION_CMD)
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=sched)
    handler._execute_utility_command = lambda cmd, args: handler_runs.append(cmd)
    pending = queue.Queue()
    pending.put_nowait(("update_weights", {"sync_id": None}))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    _run(engine, RESUME_GENERATION_CMD)

    assert handler_runs == ["update_weights"]
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 2
    assert sorted(active) == sorted(seq.id for seq in seqs)


# ── the busy loops ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "flag",
    ["_is_rl_weights_offloaded", "_weight_sync_fenced", "_generation_paused"],
)
def test_each_flag_alone_holds_the_engine(flag):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    assert not engine._is_engine_held()

    setattr(engine, flag, True)

    assert engine._is_engine_held()


@pytest.mark.parametrize("offloaded, reported", [(False, [False]), (True, [])])
def test_a_held_engine_reports_kv_transfers_back_but_starts_none(offloaded, reported):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    engine._is_rl_weights_offloaded = offloaded
    engine.has_pending_kv_work = lambda: True
    calls = []
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: calls.append(
        dispatch_new
    )

    engine._report_held_kv_work()

    assert calls == reported, "nothing runs while the KV pool may be released"


def test_one_held_dp_rank_holds_every_rank():
    reported = []
    closed = []

    def sync_dp_state(local_unfinished, shutdown, held, hidden=False):
        reported.append((local_unfinished, held))
        return False, True, held  # everyone agrees to stop

    proc = SimpleNamespace(
        label="test",
        utility_queue=None,
        _is_rl_weights_offloaded=False,
        _weight_sync_fenced=False,
        _generation_paused=True,
        _report_backlog=False,
        _idle_when_blocked=False,
        _dp_group_hidden_work=False,
        pull_and_process_input_queue=lambda: True,
        _sync_dp_state=sync_dp_state,
        _validate_dp_sync_interval=lambda interval: interval,
        _drain_kv_work_at_exit=lambda: None,
        scheduler=SimpleNamespace(
            heartbeat_throughput=lambda _: None,
            is_finished=lambda: False,  # requests are waiting
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: closed.append(True),
        ),
        utility_handler=SimpleNamespace(
            process_queue=lambda *args: None, push_metrics=lambda **kw: None
        ),
    )

    DPEngineCoreProc.busy_loop(proc)

    # It offers no work and asks to be held; the MAX reduction holds the group.
    assert reported == [(False, True)]
    assert closed == [True]


# ── pipeline parallelism ───────────────────────────────────────────────────


def _pp_engine(is_head, in_flight, completes):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), PPEngineCoreProc)
    engine.is_head = is_head
    engine._in_flight = deque(in_flight)

    def collect(poll_ms):
        if completes and engine._in_flight:
            engine._in_flight.popleft()

    engine._collect_pp_completions = collect
    return engine


def test_the_pp_head_pauses_once_its_batches_are_retired():
    engine = _pp_engine(True, ["batch 1", "middle chunk"], completes=True)

    reply = _run(engine, PAUSE_GENERATION_CMD)

    assert "error" not in reply and engine._generation_paused
    assert not engine._in_flight


def test_the_pp_head_refuses_a_pause_its_pipeline_does_not_empty_for():
    engine = _pp_engine(True, ["middle chunk"], completes=False)

    reply = _run(engine, PAUSE_GENERATION_CMD, {"timeout": 0.05})

    assert "still in the pipeline" in reply["error"]
    assert not engine._generation_paused, "paused or not, never half"


def test_a_later_pp_stage_keeps_forwarding_what_the_head_sent():
    engine = _pp_engine(False, ["batch 1"], completes=False)

    reply = _run(engine, PAUSE_GENERATION_CMD)

    assert "error" not in reply
    assert not engine._generation_paused and not engine._is_engine_held()


def test_the_pp_head_has_one_owner_too():
    engine = _pp_engine(True, [], completes=True)

    assert "error" not in _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "A"})
    refused = _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "B"})

    assert "another caller" in refused["error"]
    assert engine._pause_id == "A"
    assert (
        "another caller"
        in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "B"})["error"]
    )
    assert engine._generation_paused, "B's resume reopened nothing of A's hold"
    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "A"})
    assert not engine._generation_paused


# ── the API ────────────────────────────────────────────────────────────────


def test_async_llm_engine_pauses_and_resumes_every_engine():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._pause_id = None
    engine.core_mgr = _manager(sent)

    engine.pause_generation()
    engine.resume_generation()

    assert [cmd for cmd, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[0][1]["mode"] == "keep"
    # the resume carries the id of the pause it undoes
    assert sent[1][1]["pause_id"] == sent[0][1]["pause_id"] is not None


def test_a_second_pause_generation_of_the_same_engine_does_nothing():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._pause_id = None
    engine.core_mgr = _manager(sent)

    engine.pause_generation()
    engine.pause_generation()
    engine.pause_generation(mode="wait")

    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD], "one pause, one id"
    engine.resume_generation()
    engine.pause_generation()  # after the resume it pauses again
    assert [c for c, _ in sent].count(PAUSE_GENERATION_CMD) == 2


def test_pause_returns_the_id_and_resume_ends_only_that_pause():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._pause_id = None
    engine.core_mgr = _manager(sent)

    first = engine.pause_generation("wait")
    assert isinstance(first, str) and engine.pause_generation() == first, "idempotent"
    with pytest.raises(RuntimeError, match="another caller"):
        engine.resume_generation("someone-elses")
    assert engine._pause_id == first, "a refused resume ends nothing"

    assert engine.resume_generation(first) is True
    assert sent[-1][1]["pause_id"] == first
    assert engine.resume_generation() is False, "nothing is paused"
    assert engine.resume_generation("stale") is False


def test_a_failed_resume_leaves_the_pause_in_force_so_it_can_be_retried():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._pause_id = None
    engine.core_mgr = _manager(sent, fail=(RESUME_GENERATION_CMD,))
    held = engine.pause_generation()

    with pytest.raises(RuntimeError, match="another caller holds it"):
        engine.resume_generation()
    assert engine._pause_id == held, "the engines are still held: the id must survive"

    engine.core_mgr = _manager(sent)  # the engines answer now
    assert engine.resume_generation() is True
    assert engine._pause_id is None and sent[-1][1]["pause_id"] == held


# ── mode="wait": admission closes, what has started finishes ──────────────────


def _new_seq():
    return Sequence([1, 2, 3, 4, 5], 4, SamplingParams(max_tokens=8))


def _wait(engine, pause_id="p1"):
    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "wait", "pause_id": pause_id})
    assert reply == {"cmd": PAUSE_GENERATION_CMD}
    return reply


def test_a_wait_closes_admission_a_new_request_queues_and_starts_after_the_resume():
    sched, _ = _running(2)
    engine = _engine(sched)

    _wait(engine)

    assert sched._admission_closed and not engine._generation_paused
    assert engine._pause_id == "p1"
    new = _new_seq()
    sched.add(new)  # an ordinary arrival: the waiting queue, nothing beside it
    assert new in sched.waiting and not _drained(engine), "two are running"
    _, active = sched.schedule()
    assert new.id not in active and new in sched.waiting
    sched.running.clear()  # the running requests have finished
    assert _drained(engine), "a request that has not started is not work"
    assert not sched.schedule()[1] and not sched.has_forward_work()
    assert new in sched.waiting

    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    assert not sched._admission_closed
    _, active = sched.schedule()
    assert new.id in active


def test_a_preempted_request_that_has_produced_tokens_finishes_while_admission_is_closed():
    sched, (victim,) = _running(1)
    victim.num_placeholder_tokens = 0  # the token the step produced is a committed one
    sched.running.remove(victim)
    assert sched.preempt(victim)  # back to waiting, to recompute its context
    assert victim.num_tokens > victim.num_prompt_tokens
    engine = _engine(sched)
    _wait(engine)
    new = _new_seq()
    sched.add(new)
    sched.waiting.remove(new)
    sched.waiting.appendleft(new)  # as the worst case, in front of it

    assert not _drained(engine), "the preempted request still has to finish"
    _, active = sched.schedule()

    assert victim.id in active and new.id not in active
    assert list(sched.waiting) == [new], "the held request keeps its place"


def test_an_abort_of_a_waiting_request_during_the_pause_finishes_it_through_the_queue():
    sched, _ = _running(1)
    sched.running.clear()
    engine = _engine(sched)
    _wait(engine)
    kept, aborted = _new_seq(), _new_seq()
    sched.add(kept)
    sched.add(aborted)
    handler = EngineUtilityHandler(None, queue.Queue(), label="test", scheduler=sched)
    handler.engine = engine

    handler._handle_abort_request({"req_id": aborted.id})

    assert aborted not in sched.waiting and kept in sched.waiting
    assert not _drained(engine), "the finished request is still to be reported"
    assert sched.take_rejected() == [
        aborted
    ]  # answered as a rejected waiting request is
    assert list(sched.waiting) == [kept] and _drained(engine)


def test_a_wait_waits_for_pending_kv_transfers_too():
    sched, _ = _running(1)
    sched.running.clear()
    engine = _engine(sched)
    engine.has_pending_kv_work = lambda: True
    _wait(engine)

    assert not _drained(engine)
    engine.has_pending_kv_work = lambda: False
    assert _drained(engine)


def test_a_resume_reopens_only_the_pause_it_belongs_to():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "A"})

    refused = _run(engine, RESUME_GENERATION_CMD, {"pause_id": "B"})
    assert "another caller" in refused["error"] and engine._generation_paused

    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "A"})
    assert not engine._generation_paused

    _wait(engine, "A")
    assert engine.scheduler._admission_closed
    refused = _run(engine, RESUME_GENERATION_CMD, {"pause_id": "B"})
    assert "another caller" in refused["error"] and engine.scheduler._admission_closed
    assert "error" not in _run(
        engine, RESUME_GENERATION_CMD
    )  # no id: whatever holds it
    assert not engine.scheduler._admission_closed and engine._pause_id is None


def test_one_hold_state_a_second_caller_is_refused_in_either_mode():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _wait(engine, "A")
    for mode in ("keep", "wait"):
        refused = _run(engine, PAUSE_GENERATION_CMD, {"mode": mode, "pause_id": "B"})
        assert "another caller" in refused["error"]
    assert engine._pause_id == "A" and engine.scheduler._admission_closed
    assert not engine._generation_paused, "a second caller's keep did not hold it"


@pytest.mark.parametrize("hold", ["_is_rl_weights_offloaded", "_weight_sync_fenced"])
def test_a_resume_reopens_only_its_own_hold_the_others_keep_the_engine_held(hold):
    # pause(wait) -> a sleep (or a weight sync) -> resume_generation -> the wake. The
    # engine is held until every hold is gone, whichever order they are lifted in:
    # the pause id owns only the pause (the KV-pool release holds the same way).
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _wait(engine)

    setattr(engine, hold, True)  # the sleep / sync that follows the pause
    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    assert not engine.scheduler._admission_closed
    assert engine._is_engine_held(), "resuming generation must not wake the sleep"
    setattr(engine, hold, False)  # the wake
    assert not engine._is_engine_held()


def test_a_wait_is_refused_while_asleep_a_keep_is_not():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    engine._is_rl_weights_offloaded = True  # asleep

    assert (
        "held already" in _run(engine, PAUSE_GENERATION_CMD, {"mode": "wait"})["error"]
    )
    assert "error" not in _run(engine, PAUSE_GENERATION_CMD, {"mode": "keep"})
    assert engine._generation_paused and engine._is_rl_weights_offloaded


def test_a_wait_is_refused_where_the_engine_is_held_already():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    engine._weight_sync_fenced = True

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "wait"})

    assert "held already" in reply["error"]
    assert not engine.scheduler._admission_closed


@pytest.mark.parametrize("cls", ["prefill", "decode", "pp"])
def test_a_wait_is_refused_by_the_engines_that_cannot_wait(cls):
    klass = {
        "prefill": engine_core.PrefillEngineCore,
        "decode": engine_core.DecodeEngineCore,
        "pp": PPEngineCoreProc,
    }[cls]
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), klass)
    engine.is_head = True

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "wait"})

    assert "cannot pause with mode='wait'" in reply["error"]
    assert not engine._generation_paused and not engine.scheduler._admission_closed


# ── the manager ────────────────────────────────────────────────────────────


def _manager(sent, fail=(), drained=None):
    """A manager whose engines answer ``drained`` (a list of per-poll replies, one entry per
    engine; none: every engine is drained at once)."""
    from atom.model_engine.engine_core_mgr import CoreManager

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    polls = iter(drained or [])

    def sync(cmd, timeout=300.0, **kwargs):
        sent.append((cmd, kwargs))
        if cmd in fail:
            raise RuntimeError("engine 0: another caller holds it")
        if cmd == PAUSE_DRAINED_CMD:
            return [{"cmd": cmd, "drained": d} for d in next(polls, [True])]
        return [{"cmd": cmd}]

    mgr.broadcast_utility_command_sync = sync
    return mgr


def test_the_manager_pause_returns_the_id_its_resume_must_carry():
    sent = []
    mgr = _manager(sent)

    pause_id = mgr.pause_generation("wait", timeout=20.0)
    mgr.resume_generation(pause_id)

    assert [c for c, _ in sent] == [
        PAUSE_GENERATION_CMD,
        PAUSE_DRAINED_CMD,
        RESUME_GENERATION_CMD,
    ]
    assert sent[0][1] == {"mode": "wait", "pause_id": pause_id}
    assert sent[2][1] == {"pause_id": pause_id}


def test_the_manager_polls_every_engine_until_all_are_drained():
    sent = []
    # uneven DP load: engine 1 drains first, engine 0 still has running requests
    mgr = _manager(sent, drained=[[False, False], [False, True], [True, True]])

    pause_id = mgr.pause_generation("wait", timeout=20.0)

    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD] + [PAUSE_DRAINED_CMD] * 3
    assert RESUME_GENERATION_CMD not in [
        c for c, _ in sent
    ], "held until the caller resumes"
    assert sent[0][1] == {"mode": "wait", "pause_id": pause_id}


def test_a_keep_pause_does_not_poll():
    sent = []
    _manager(sent).pause_generation("keep")
    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD]


def test_a_wait_that_times_out_reopens_admission_and_raises():
    sent = []
    mgr = _manager(sent, drained=[[False]] * 1000)

    with pytest.raises(TimeoutError, match="did not finish in time"):
        mgr.pause_generation("wait", timeout=0.2)

    pause_id = sent[0][1]["pause_id"]
    assert sent[-1] == (RESUME_GENERATION_CMD, {"pause_id": pause_id})


def test_a_timed_out_wait_leaves_the_engines_serving_again():
    sched, _ = _running(1)
    engine = _engine(sched)
    _wait(engine, "p1")
    new = _new_seq()
    sched.add(new)
    _, active = sched.schedule()
    assert new.id not in active and sched._admission_closed

    _run(
        engine, RESUME_GENERATION_CMD, {"pause_id": "p1"}
    )  # what the manager sends on a timeout

    assert not sched._admission_closed and engine._pause_id is None
    _, active = sched.schedule()
    assert new.id in active, "the held request runs"


def test_a_refused_pause_reopens_only_what_it_closed_and_raises():
    sent = []
    mgr = _manager(sent, fail=(PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD))

    with pytest.raises(RuntimeError, match="another caller"):
        mgr.pause_generation("wait")

    pause_id = sent[0][1]["pause_id"]
    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[1][1] == {"pause_id": pause_id}  # its own id, never a bare resume


def test_a_weight_sync_session_can_wait_for_the_running_requests_first(monkeypatch):
    from contextlib import contextmanager

    events = []

    @contextmanager
    def weight_sync_session():
        events.append(("sync",))
        yield

    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        pause_generation=lambda mode: events.append(("pause", mode)) or "pid",
        resume_generation=lambda pid: events.append(("resume", pid)),
        weight_sync_session=weight_sync_session,
    )
    monkeypatch.setattr(
        "atom.rollout.async_engine._abort_weight_sync",
        lambda *a, **k: events.append(("abort",)),
    )

    with engine.weight_sync_session(pause_mode="wait"):
        events.append(("buckets",))

    assert events == [("pause", "wait"), ("sync",), ("buckets",), ("resume", "pid")]
    events.clear()
    with engine.weight_sync_session():
        pass
    assert events == [("sync",)]
    events.clear()
    with pytest.raises(KeyError), engine.weight_sync_session(pause_mode="keep"):
        raise KeyError("sender failed")
    assert events == [("pause", "keep"), ("sync",), ("abort",), ("resume", "pid")]
