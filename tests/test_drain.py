# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``CoreManager.drained``: the running requests finish, new ones are held until the scope ends.

The engine half (admission closed in the scheduler, the drain query, the refusals) runs on a real ``Scheduler`` through
the utility handler; the manager half (close, poll, reopen on exit / exception / timeout, one drain at a time) on a
manager whose engines answer from a script.
"""

import queue
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_mixed_kv_owners import receive, scheduler

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.engine_utility import DRAIN_CMD, EngineUtilityHandler
from atom.model_engine.scheduler import (
    PrefillLimits,
    PrefillScheduler,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence, SequenceStatus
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
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._generation_paused = False
    engine.output_queue = queue.Queue()
    engine.label = "test"
    engine.has_pending_kv_work = lambda: False
    return engine


def _command(engine, **args):
    """What the manager sends: ``DRAIN_CMD`` through the engine's utility handler; the reply (or its error)."""
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=engine.scheduler)
    handler.engine = engine
    reply = handler._handle_drain(args)
    assert out.get_nowait() == ("UTILITY_RESPONSE", reply)
    return reply


def _close(engine):
    reply = _command(engine, action="close")
    assert "error" not in reply, reply
    return reply


def _drained(engine):
    return _command(engine)["drained"]


def _new_seq():
    return Sequence([1, 2, 3, 4, 5], 4, SamplingParams(max_tokens=8))


# ── the engine half: admission closes, what has started finishes ──────────────────


def test_a_drain_closes_admission_a_new_request_queues_and_starts_after_it_ends():
    sched, _ = _running(2)
    engine = _engine(sched)

    assert _close(engine)["drained"] is False, "two requests are running"
    assert (
        sched._admission_closed and not engine._generation_paused
    )  # no hold of the engine
    new = _new_seq()
    sched.add(new)  # an ordinary arrival: the waiting queue, nothing beside it
    _, active = sched.schedule()
    assert new.id not in active and new in sched.waiting
    sched.running.clear()  # the running requests have finished
    assert _drained(engine), "a request that has not started is not work"
    assert not sched.schedule()[1] and not sched.has_forward_work()
    assert new in sched.waiting

    assert "error" not in _command(engine, action="open")
    assert not sched._admission_closed
    _, active = sched.schedule()
    assert new.id in active


def test_a_preempted_request_that_has_produced_tokens_finishes_during_the_drain():
    sched, (victim,) = _running(1)
    victim.num_placeholder_tokens = 0  # the token the step produced is a committed one
    sched.running.remove(victim)
    assert sched.preempt(victim)  # back to waiting, to recompute its context
    assert victim.num_tokens > victim.num_prompt_tokens
    engine = _engine(sched)
    new = _new_seq()
    sched.add(new)
    sched.waiting.remove(new)
    sched.waiting.appendleft(new)  # as the worst case, in front of it

    assert (
        _close(engine)["drained"] is False
    ), "the preempted request still has to finish"
    _, active = sched.schedule()

    assert victim.id in active and new.id not in active
    assert list(sched.waiting) == [new], "the held request keeps its place"


def test_an_abort_of_a_waiting_request_during_the_drain_finishes_it_through_the_queue():
    sched, _ = _running(1)
    sched.running.clear()
    engine = _engine(sched)
    _close(engine)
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


def test_a_drain_waits_for_pending_kv_transfers_too():
    sched, _ = _running(1)
    sched.running.clear()
    engine = _engine(sched)
    engine.has_pending_kv_work = lambda: True

    assert _close(engine)["drained"] is False
    engine.has_pending_kv_work = lambda: False
    assert _drained(engine)


@pytest.mark.parametrize(
    "flag", ["_generation_paused", "_is_rl_weights_offloaded", "_weight_sync_fenced"]
)
def test_an_engine_that_is_held_refuses_and_keeps_admission_open(flag):
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    setattr(
        engine, flag, True
    )  # keep-paused, weights offloaded, a weight sync in progress

    reply = _command(engine, action="close")

    assert (
        "cannot drain: the engine is held" in reply["error"]
        and not engine.scheduler._admission_closed
    )


@pytest.mark.parametrize("cls", ["prefill", "decode", "pp"])
def test_the_engines_that_cannot_drain_refuse(cls):
    klass = {
        "prefill": engine_core.PrefillEngineCore,
        "decode": engine_core.DecodeEngineCore,
        "pp": PPEngineCoreProc,
    }[cls]
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    if (
        cls == "prefill"
    ):  # the real class, built bare: it needs the decode side's shared memory
        sched = PrefillScheduler.__new__(PrefillScheduler)
        sched.waiting, sched.running = [], []
    engine = _engine(sched, klass)

    reply = _command(engine, action="close")

    assert "cannot drain" in reply["error"]
    assert not getattr(sched, "_admission_closed", False)
    # the manager reopens every engine it asked, the refusing ones included: that must be harmless
    assert "error" not in _command(engine, action="open")


# ── a remote-KV receive (P/D connector) ───────────────────────────────────────────


@pytest.mark.parametrize("mixed", [True, False])
def test_a_drain_lets_a_receive_in_flight_land_then_holds_it_until_it_ends(mixed):
    sched = scheduler(mixed, pages=100)
    seq = receive(
        sched, ready=False
    )  # admitted: blocks allocated, the transfer in flight
    engine = _engine(sched)

    assert (
        _close(engine)["drained"] is False
    ), "the transfer writes into the request's blocks"
    sched.finished_recving_kv_req_ids.append(str(seq.id))  # the receive landed
    assert _drained(engine), "it has produced no token: held like any waiting request"

    # neither path that starts a landed receive starts it during the drain
    limits = sched._promote_mixed_remote_decodes(PrefillLimits(32, 0, 0))
    assert limits.num_decodes == 0 and not sched.running
    _, active = sched.schedule()
    assert seq.id not in active and not sched.running and list(sched.waiting) == [seq]
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not sched.has_forward_work() and _drained(engine)

    _command(engine, action="open")

    _, active = sched.schedule()
    assert seq.id in active and list(sched.running) == [seq]


def test_a_failed_receive_is_held_too():
    sched = scheduler(True, pages=100)
    seq = receive(sched, ready=False)
    sched.failed_recving_kv_req_ids.append(str(seq.id))
    engine = _engine(sched)
    _close(engine)

    assert _drained(engine), "nothing in flight: the request has produced no token"
    _, active = sched.schedule()
    assert seq.id not in active and not sched.running and list(sched.waiting) == [seq]


# ── the manager: close, poll, reopen ──────────────────────────────────────────────


def _manager(sent, *, polls=(), refuse=None):
    """A manager whose engines answer from a script: ``polls`` is the ``drained`` of each engine per poll (the first
    entry answers the close), ``refuse`` an error the close raises."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._draining = False
    script = iter(polls)

    def sync(cmd, timeout=300.0, **kwargs):
        sent.append((cmd, kwargs.get("action")))
        if kwargs.get("action") == "close" and refuse:
            raise RuntimeError(refuse)
        return [{"cmd": cmd, "drained": d} for d in next(script, [True])]

    mgr.broadcast_utility_command_sync = sync
    return mgr


def test_the_body_runs_once_every_engine_is_drained_and_admission_reopens_after_it():
    sent = []
    mgr = _manager(sent, polls=[[False, True], [True, False], [True, True]])

    with mgr.drained(10.0):
        assert sent == [(DRAIN_CMD, "close"), (DRAIN_CMD, None), (DRAIN_CMD, None)]
        assert mgr._draining
        sent.append("body")

    assert sent[-2:] == ["body", (DRAIN_CMD, "open")] and not mgr._draining


def test_a_timeout_reopens_admission_and_raises():
    sent = []
    mgr = _manager(sent, polls=[[False]] * 1000)

    with pytest.raises(TimeoutError, match="did not finish"), mgr.drained(0.2):
        pytest.fail("the body must not run")

    assert sent[0] == (DRAIN_CMD, "close") and sent[-1] == (DRAIN_CMD, "open")
    assert not mgr._draining


def test_an_exception_in_the_scope_reopens_admission_and_propagates():
    sent = []
    mgr = _manager(sent)

    with pytest.raises(KeyError), mgr.drained():
        raise KeyError("the body failed")

    assert sent[-1] == (DRAIN_CMD, "open") and not mgr._draining
    with mgr.drained():  # the next drain is not blocked
        pass


def test_an_engine_that_refuses_reopens_the_others_and_raises():
    sent = []
    mgr = _manager(sent, refuse="pipeline parallelism cannot drain")

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained():
        pytest.fail("the body must not run")

    assert sent == [(DRAIN_CMD, "close"), (DRAIN_CMD, "open")] and not mgr._draining


def test_a_nested_drain_is_refused_and_does_not_end_the_outer_one():
    sent = []
    mgr = _manager(sent)

    with mgr.drained():
        with pytest.raises(RuntimeError, match="already active"), mgr.drained():
            pytest.fail("the body must not run")
        assert (
            mgr._draining and (DRAIN_CMD, "open") not in sent
        ), "the outer drain is untouched"

    assert sent[-1] == (DRAIN_CMD, "open")


def test_a_concurrent_drain_from_another_thread_is_refused():
    mgr = _manager([])
    inside, release, outcome = threading.Event(), threading.Event(), []

    def holder():
        with mgr.drained():
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    assert inside.wait(5)
    try:
        with mgr.drained():
            outcome.append("entered")
    except RuntimeError as exc:
        outcome.append(str(exc))
    finally:
        release.set()
        thread.join(5)

    assert outcome == ["mgr: a drain is already active"]


# ── weight_sync_session(drain_timeout=...) ────────────────────────────────────────


def test_a_weight_sync_session_can_drain_first(monkeypatch):
    events = []

    @contextmanager
    def drained(timeout):
        events.append(("drain", timeout))
        try:
            yield
        finally:
            events.append(("reopen",))

    @contextmanager
    def weight_sync_session():
        events.append(("sync",))
        yield

    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        drained=drained, weight_sync_session=weight_sync_session
    )
    monkeypatch.setattr(
        "atom.rollout.async_engine._abort_weight_sync",
        lambda *a, **k: events.append(("abort",)),
    )

    with engine.weight_sync_session(drain_timeout=30.0):
        events.append(("buckets",))
    assert events == [("drain", 30.0), ("sync",), ("buckets",), ("reopen",)]

    events.clear()
    with engine.weight_sync_session():
        pass
    assert events == [("sync",)]

    events.clear()
    with pytest.raises(KeyError), engine.weight_sync_session(drain_timeout=5.0):
        raise KeyError("sender failed")
    assert events == [("drain", 5.0), ("sync",), ("abort",), ("reopen",)]
