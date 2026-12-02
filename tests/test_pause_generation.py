# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pausing generation around a weight update, and resuming after it.

A pause only stops scheduling; what runs waits. The weight update that follows
preempts it (see test_kv_change.py), and after the resume it recomputes its
context on the new weights.
"""

import queue
import threading
import time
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
    engine._pause_wait = None
    engine._held_reqs = []
    engine._dp_group_idle = True
    engine._ingested_seqs = 0
    engine._wake_event = threading.Event()
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine.label = "test"
    engine._apply_prefix_credit_updates = lambda credits: None
    engine.has_pending_kv_work = lambda: False
    return engine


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
        return False, True, held, None  # everyone agrees to stop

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
        _finish_held_requests=lambda: None,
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


# ── mode="wait": the running requests finish, new ones are held ─────────────


def _finished(sched, state):
    sched.is_finished = lambda: state["idle"]
    return state


def _waiting_engine(n=2):
    sched, seqs = _running(n)
    engine = _engine(sched)
    state = _finished(sched, {"idle": False})
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=sched)
    return engine, handler, out, seqs, state


def _pause(engine, handler, out, **args):
    pending = queue.Queue()
    pending.put_nowait((PAUSE_GENERATION_CMD, args))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)


def _arrive(engine, *seqs):
    engine.input_queue.put(list(seqs))
    engine.pull_and_process_input_queue()


def _replies(engine):
    out = []
    while not engine.output_queue.empty():
        out.append(engine.output_queue.get_nowait())
    return out


def _new_seq():
    return Sequence([1, 2, 3, 4, 5], 4, SamplingParams(max_tokens=8))


def test_a_wait_answers_when_the_scheduler_is_idle_and_holds_the_new_requests():
    engine, handler, out, _, state = _waiting_engine()

    _pause(engine, handler, out, mode="wait", request_id="rid", pause_id="p1")

    assert out.empty(), "the engine answers from its loop, once it is idle"
    assert not engine._generation_paused and engine._pause_wait is not None
    assert engine._pause_id == "p1"
    new = _new_seq()
    _arrive(engine, new)
    assert engine._held_reqs == [new] and new not in engine.scheduler.waiting
    assert _replies(engine) == [], "a request is still running"

    state["idle"] = True
    engine._service_pause_wait(time.monotonic())

    assert engine._generation_paused and engine._pause_wait is None
    assert list(engine.scheduler.waiting)[-1] is new, "queued, so counted as waiting"
    ((kind, reply),) = _replies(engine)
    assert kind == "UTILITY_RESPONSE" and reply["request_id"] == "rid"
    assert reply["cmd"] == PAUSE_GENERATION_CMD and reply["held_requests"] == 1
    assert "error" not in reply


def test_a_wait_waits_for_pending_kv_transfers_too():
    engine, handler, out, _, state = _waiting_engine()
    state["idle"] = True
    engine.has_pending_kv_work = lambda: True
    _pause(engine, handler, out, mode="wait", request_id="rid")

    engine._service_pause_wait(time.monotonic())

    assert not engine._generation_paused and _replies(engine) == []


def test_a_wait_that_times_out_fails_and_leaves_the_engine_running():
    engine, handler, out, _, _ = _waiting_engine()
    _pause(
        engine, handler, out, mode="wait", request_id="rid", pause_id="p1", timeout=0
    )
    new = _new_seq()
    _arrive(engine, new)

    engine._service_pause_wait(time.monotonic() + 1)

    ((_, reply),) = _replies(engine)
    assert "did not finish in time" in reply["error"] and reply["request_id"] == "rid"
    assert not engine._generation_paused and engine._pause_wait is None
    assert engine._pause_id is None and engine._held_reqs == []
    assert new in engine.scheduler.waiting, "the held request reaches the scheduler"


def test_resume_releases_the_held_requests_and_ends_a_wait_in_progress():
    engine, handler, out, _, _ = _waiting_engine()
    _pause(engine, handler, out, mode="wait", request_id="rid", pause_id="p1")
    new = _new_seq()
    _arrive(engine, new)

    reply = _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    assert reply == {"cmd": RESUME_GENERATION_CMD}
    assert engine._pause_wait is None and engine._held_reqs == []
    assert new in engine.scheduler.waiting
    ((_, wait_reply),) = _replies(engine)
    assert (
        "resumed before" in wait_reply["error"]
    ), "the waiting caller is not left hanging"


def test_a_resume_reopens_only_the_pause_it_belongs_to():
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "A"})

    refused = _run(engine, RESUME_GENERATION_CMD, {"pause_id": "B"})
    assert "another caller" in refused["error"] and engine._generation_paused

    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "A"})
    assert not engine._generation_paused

    _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "A"})
    assert "error" not in _run(
        engine, RESUME_GENERATION_CMD
    )  # no id: whatever holds it
    assert not engine._generation_paused and engine._pause_id is None


def test_one_hold_state_a_second_caller_is_refused_in_either_mode():
    engine, handler, out, _, state = _waiting_engine()
    _pause(engine, handler, out, mode="wait", request_id="r1", pause_id="A")
    # a pause while a wait is in progress, of any mode
    for mode in ("keep", "wait"):
        refused = _run(engine, PAUSE_GENERATION_CMD, {"mode": mode, "pause_id": "B"})
        assert "another caller" in refused["error"]
    assert engine._pause_id == "A" and engine._pause_wait is not None
    state["idle"] = True
    engine._service_pause_wait(time.monotonic())
    _replies(engine)
    # a wait while held, and a keep by another caller
    for mode in ("wait", "keep"):
        refused = _run(engine, PAUSE_GENERATION_CMD, {"mode": mode, "pause_id": "B"})
        assert "error" in refused
    assert engine._generation_paused and engine._pause_id == "A"


@pytest.mark.parametrize("hold", ["_is_rl_weights_offloaded", "_weight_sync_fenced"])
def test_a_resume_reopens_only_its_own_hold_the_others_keep_the_engine_held(hold):
    # pause(wait) -> a sleep (or a weight sync) -> resume_generation -> the wake. The
    # engine is held until every hold is gone, whichever order they are lifted in:
    # the pause id owns only the pause (the KV-pool release holds the same way).
    engine, handler, out, _, state = _waiting_engine()
    _pause(engine, handler, out, mode="wait", request_id="rid", pause_id="p1")
    state["idle"] = True
    engine._service_pause_wait(time.monotonic())
    assert engine._generation_paused and engine._is_engine_held()
    _replies(engine)

    setattr(engine, hold, True)  # the sleep / sync that follows the pause
    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    assert not engine._generation_paused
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

    assert "held already" in reply["error"] and engine._pause_wait is None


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
    assert not engine._generation_paused and engine._pause_wait is None


def test_aborting_a_held_request_finishes_it_at_once():
    engine, handler, out, _, _ = _waiting_engine()
    _pause(engine, handler, out, mode="wait", request_id="rid")
    kept, aborted = _new_seq(), _new_seq()
    _arrive(engine, kept, aborted)
    handler.engine = engine

    handler._handle_abort_request({"req_id": aborted.id})

    assert engine._held_reqs == [kept]
    (finished,) = _replies(engine)
    assert finished == [aborted]
    assert aborted.status.name == "ABORTED"


def test_the_requests_still_held_are_finished_when_the_engine_stops():
    engine, handler, out, _, _ = _waiting_engine()
    _pause(engine, handler, out, mode="wait", request_id="rid")
    held = [_new_seq(), _new_seq()]
    _arrive(engine, *held)

    engine._finish_held_requests()

    assert engine._held_reqs == []
    (finished,) = _replies(engine)
    assert finished == held and all(s.status.name == "ABORTED" for s in held)


def test_both_busy_loops_finish_the_held_requests_before_they_exit():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(engine_core))
    for cls_name in ("EngineCore", "DPEngineCoreProc"):
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        loop = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "busy_loop"
        )
        calls = {}
        for node in ast.walk(loop):
            if isinstance(node, ast.Call):
                calls.setdefault(ast.unparse(node.func), node.lineno)
        assert (
            calls["self._finish_held_requests"] < calls["self._drain_kv_work_at_exit"]
        ), cls_name


# ── the manager ────────────────────────────────────────────────────────────


def _manager(sent, fail=()):
    from atom.model_engine.engine_core_mgr import CoreManager

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"

    def sync(cmd, timeout=300.0, **kwargs):
        sent.append((cmd, kwargs))
        if cmd in fail:
            raise RuntimeError("engine 0: another caller holds it")
        return [{"cmd": cmd}]

    mgr.broadcast_utility_command_sync = sync
    return mgr


def test_the_manager_pause_returns_the_id_its_resume_must_carry():
    sent = []
    mgr = _manager(sent)

    pause_id = mgr.pause_generation("wait", timeout=20.0)
    mgr.resume_generation(pause_id)

    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[0][1] == {"mode": "wait", "pause_id": pause_id}
    assert sent[1][1] == {"pause_id": pause_id}


def test_a_refused_pause_reopens_only_what_it_closed_and_raises():
    sent = []
    mgr = _manager(sent, fail=(PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD))

    with pytest.raises(RuntimeError, match="another caller"):
        mgr.pause_generation("wait")

    pause_id = sent[0][1]["pause_id"]
    assert [c for c, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[1][1] == {"pause_id": pause_id}  # its own id, never a bare resume


def test_paused_resumes_after_the_body_even_when_it_raises():
    sent = []
    mgr = _manager(sent)
    with mgr.paused():
        pass
    with pytest.raises(KeyError), mgr.paused("keep"):
        raise KeyError("body")
    assert [c for c, _ in sent] == [
        PAUSE_GENERATION_CMD,
        RESUME_GENERATION_CMD,
        PAUSE_GENERATION_CMD,
        RESUME_GENERATION_CMD,
    ]


def test_a_weight_sync_session_can_wait_for_the_running_requests_first():
    from contextlib import contextmanager

    events = []

    @contextmanager
    def paused(mode):
        events.append(("pause", mode))
        try:
            yield "pid"
        finally:
            events.append(("resume",))

    @contextmanager
    def weight_sync_session():
        events.append(("sync",))
        yield

    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        paused=paused, weight_sync_session=weight_sync_session
    )

    with engine.weight_sync_session(pause_mode="wait"):
        events.append(("buckets",))

    assert events == [("pause", "wait"), ("sync",), ("buckets",), ("resume",)]
    events.clear()
    with engine.weight_sync_session():
        pass
    assert events == [("sync",)]
