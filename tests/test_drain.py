# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``CoreManager.drained``: the running requests finish, new ones are held until the scope ends.

The engine half (admission closed in the scheduler, the drain query, the refusals) runs on a real ``Scheduler`` through
the utility handler; the manager half (close, poll, reopen on exit / exception / timeout, one drain at a time) on a
manager whose engines answer from a script.
"""

import pickle
import queue
import threading
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_mixed_kv_owners import (
    _finish_step,
    decode,
    partial,
    receive,
    resume,
    scheduler,
)

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
from atom.model_engine.engine_core_mgr import CoreManager, RpcResponseRouter
from atom.model_engine.engine_utility import (
    PAUSE_GENERATION_CMD,
    RESUME_GENERATION_CMD,
    EngineUtilityHandler,
)
from atom.model_engine.scheduler import (
    PrefillLimits,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence, SequenceStatus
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


def _handler(engine):
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=engine.scheduler)
    handler.engine = engine
    return handler, out


def _pause(engine, **args):
    """What the manager sends: ``pause_generation`` through the engine's utility handler; the reply (or its error)."""
    handler, out = _handler(engine)
    reply = handler._handle_pause_generation(args)
    assert out.get_nowait() == ("UTILITY_RESPONSE", reply)
    return reply


def _resume(engine, **args):
    handler, out = _handler(engine)
    reply = handler._handle_resume_generation(args)
    assert out.get_nowait() == ("UTILITY_RESPONSE", reply)
    return reply


def _close(engine):
    reply = _pause(engine, mode="drain")
    assert "error" not in reply and "refused" not in reply, reply
    return reply


def _drained(engine):
    return _pause(engine, mode="drain")[
        "drained"
    ]  # idempotent: asking is sending it again


def _new_seq():
    return Sequence([1, 2, 3, 4, 5], 4, SamplingParams(max_tokens=8))


# ── the engine half: admission closes, what has started finishes ──────────────────


def test_an_engine_with_no_requests_is_drained_at_once():
    """Case B (already empty): nothing to wait for, so it counts as drained on the first send; the group does not wait on it."""
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))

    assert _pause(engine, mode="drain") == {
        "cmd": PAUSE_GENERATION_CMD,
        "drained": True,
    }
    assert (
        engine.scheduler.admission_closed
    ), "admission is closed all the same: the engine is part of the drain"


def test_a_drain_closes_admission_a_new_request_queues_and_starts_after_it_ends():
    sched, _ = _running(2)
    engine = _engine(sched)

    assert _close(engine)["drained"] is False, "two requests are running"
    assert (
        sched.admission_closed and not engine._generation_paused
    )  # no hold of the engine
    new = _new_seq()
    sched.add(new)  # an ordinary arrival: the waiting queue, nothing beside it
    _, active = sched.schedule()
    assert new.id not in active and new in sched.waiting
    sched.running.clear()  # the running requests have finished
    assert _drained(engine), "a request that has not started is not work"
    assert not sched.schedule()[1] and not sched.has_forward_work()
    assert new in sched.waiting

    assert "error" not in _resume(engine, mode="drain")
    assert not sched.admission_closed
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

    reply = _pause(engine, mode="drain")

    # a refusal is a reply (not an error) so the manager learns which engines took the drain
    assert (
        "cannot drain: the engine is held" in reply["refused"] and "error" not in reply
    )
    assert not engine.scheduler.admission_closed and getattr(
        engine, flag
    ), "the hold is untouched"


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

    _resume(engine, mode="drain")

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


@pytest.mark.parametrize("waiter_newer", [True, False])
def test_page_pressure_does_not_start_a_held_receive_it_takes_the_running_candidate(
    waiter_newer,
):
    """Under pressure the mixed scheduler reclaims the newest settled waiter before a running prompt; a landed receive
    held by a drain is not one: it is neither resolved (which starts its first decode) nor preempted.
    """
    sched = scheduler(pages=4, width=1)
    older = decode(sched)
    held = receive(sched)  # landed: the pages it holds are the pressure
    prompt = partial(sched)
    older.arrive_time = 1.0
    held.arrive_time = 3.0 if waiter_newer else 2.0
    prompt.arrive_time = 2.0 if waiter_newer else 3.0
    sched.max_num_seqs = 2
    assert sched.block_manager.kv.num_free == 0
    held_pages = list(held.block_table)
    engine = _engine(sched)
    _close(engine)

    batch, _ = sched.schedule()

    assert older.id in batch.req_ids and held.id not in batch.req_ids
    assert (
        held.status == SequenceStatus.WAITING_FOR_REMOTE_KVS and held in sched.waiting
    )
    assert list(held.block_table) == held_pages and held not in sched.running
    assert not prompt.block_table, "the running candidate gave its pages up instead"
    assert sched.total_preemptions == 1


def test_the_drain_is_idempotent_and_a_resume_reopens_admission():
    sched, _ = _running(1)
    engine = _engine(sched)

    assert _pause(engine, mode="drain") == {
        "cmd": PAUSE_GENERATION_CMD,
        "drained": False,
    }
    assert _pause(engine, mode="drain") == {
        "cmd": PAUSE_GENERATION_CMD,
        "drained": False,
    }
    sched.running.clear()
    assert _pause(engine, mode="drain")["drained"] is True and sched.admission_closed

    assert (
        _resume(engine, mode="drain") == {"cmd": RESUME_GENERATION_CMD}
        and not sched.admission_closed
    )


def test_keep_is_what_it_was_it_holds_the_engine_and_leaves_admission_alone():
    sched, _ = _running(1)
    engine = _engine(sched)
    engine.pause_generation = lambda deadline: setattr(
        engine, "_generation_paused", True
    )

    assert _pause(engine) == {
        "cmd": PAUSE_GENERATION_CMD
    }  # the default mode, and no ``drained`` in the reply
    assert engine._generation_paused and not sched.admission_closed
    assert _pause(engine, mode="keep") == {"cmd": PAUSE_GENERATION_CMD}
    assert "unsupported pause mode" in _pause(engine, mode="abort")["error"]

    engine.resume_generation = lambda: setattr(engine, "_generation_paused", False)
    assert (
        _resume(engine) == {"cmd": RESUME_GENERATION_CMD}
        and not engine._generation_paused
    )


# ── the manager: close, poll, reopen ──────────────────────────────────────────────

DRAIN = (
    PAUSE_GENERATION_CMD,
    "drain",
)  # what the manager sends, and sends again to ask


RESUME_ALL = (RESUME_GENERATION_CMD, None)  # no ``_ranks``: every engine


def resume_of(*ranks):
    """A resume the manager sent to these engines (``_ranks``)."""
    return (RESUME_GENERATION_CMD, list(ranks))


def _resumes(sent):
    return [e for e in sent if isinstance(e, tuple) and e[0] == RESUME_GENERATION_CMD]


def _manager(sent, *, polls=(), refused=(), engines=None, no_reply=False):
    """A manager whose engines answer from a script: ``polls`` is the ``drained`` of each engine per poll (the first
    entry answers the first send), ``refused`` the engines that refuse the drain (as a keep-paused one does), ``no_reply``
    a transport that fails. A resume is recorded with its ``_ranks``."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._drain_lock, mgr.pp_size, mgr._pd = threading.Lock(), 1, False
    engines = engines or (len(polls[0]) if polls else 2)
    script = iter(polls)

    def sync(cmd, timeout=300.0, _ranks=None, **kwargs):
        if cmd == RESUME_GENERATION_CMD:
            assert kwargs.get("mode") == "drain"
            sent.append((cmd, None if _ranks is None else list(_ranks)))
            return [{"cmd": cmd}]
        sent.append((cmd, kwargs.get("mode")))
        if no_reply:
            raise TimeoutError("no reply to utility command 'pause_generation'")
        drained = next(script, [True] * engines)
        return [
            (
                {"cmd": cmd, "refused": "cannot drain: the engine is held"}
                if i in refused
                else {"cmd": cmd, "drained": drained[i]}
            )
            for i in range(engines)
        ]

    mgr._broadcast_and_wait = sync
    return mgr


def test_the_body_runs_once_every_engine_is_drained_and_the_resume_follows_it():
    sent = []
    mgr = _manager(sent, polls=[[False, True], [True, False], [True, True]])

    with mgr.drained(10.0):
        assert sent == [DRAIN, DRAIN, DRAIN]
        assert mgr._drain_lock.locked()
        sent.append("body")

    assert sent[-2:] == ["body", RESUME_ALL] and not mgr._drain_lock.locked()


def test_a_timeout_reopens_every_engine_and_raises():
    sent = []
    mgr = _manager(sent, polls=[[False, False]] * 1000)

    with pytest.raises(TimeoutError, match="did not finish"), mgr.drained(0.2):
        pytest.fail("the body must not run")

    assert sent[0] == DRAIN and sent[-1] == RESUME_ALL and not mgr._drain_lock.locked()


def test_an_exception_in_the_scope_resumes_and_propagates():
    sent = []
    mgr = _manager(sent)

    with pytest.raises(KeyError), mgr.drained():
        raise KeyError("the body failed")

    assert sent[-1] == RESUME_ALL and not mgr._drain_lock.locked()
    with mgr.drained():  # the next drain is not blocked
        pass


def test_a_keep_paused_group_refuses_the_drain_one_send_and_no_resume():
    sent = []
    mgr = _manager(sent, refused=(0, 1))

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained():
        pytest.fail("the body must not run")

    assert sent == [
        DRAIN
    ], "every engine refused: nothing to resume, someone else's pause stays"
    assert not mgr._drain_lock.locked()


def test_a_partial_refusal_resumes_only_the_engines_that_accepted():
    sent = []
    mgr = _manager(sent, refused=(1,), engines=3)

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained():
        pytest.fail("the body must not run")

    assert sent == [
        DRAIN,
        resume_of(0, 2),
    ]  # only the accepted engines reopen; engine 1 is sent nothing


def test_a_drain_whose_first_send_failed_resumes_every_engine():
    sent = []
    mgr = _manager(sent, no_reply=True)

    with pytest.raises(TimeoutError, match="no reply"), mgr.drained():
        pytest.fail("the body must not run")

    assert sent == [
        DRAIN,
        (RESUME_GENERATION_CMD, None),
    ], "which engines closed is unknown"


def test_a_pipeline_parallel_or_p_d_deployment_refuses_before_any_command():
    from atom.model_engine.engine_core_mgr import DisaggCoreManager

    for attr in ("pp", "pd", "rapidserve"):
        sent = []
        mgr = _manager(sent)
        if attr == "pp":
            mgr.pp_size = 4
        elif attr == "pd":
            mgr._pd = True
        else:
            mgr.__class__ = DisaggCoreManager

        with pytest.raises(RuntimeError, match="neither P/D nor PP"), mgr.drained():
            pytest.fail("the body must not run")

        assert (
            sent == [] and not mgr._drain_lock.locked()
        ), attr  # not one command was sent


def test_a_nested_drain_is_refused_and_does_not_end_the_outer_one():
    sent = []
    mgr = _manager(sent)

    with mgr.drained():
        with pytest.raises(RuntimeError, match="already active"), mgr.drained():
            pytest.fail("the body must not run")
        assert mgr._drain_lock.locked() and not _resumes(
            sent
        ), "the outer drain is untouched"

    assert _resumes(sent) == [RESUME_ALL]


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


# ── a group of real engines behind the manager: a keep pause survives a refused drain ──────────────────────────


def _group(engines):
    """A manager whose commands reach real engines' handlers (``_ranks`` honoured), as ``_broadcast_and_wait`` does."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._drain_lock, mgr.pp_size, mgr._pd = threading.Lock(), 1, False
    mgr.sent = []

    def sync(cmd, timeout=300.0, _ranks=None, **kwargs):
        ranks = range(len(engines)) if _ranks is None else _ranks
        mgr.sent.append((cmd, list(ranks)))
        handler = (
            "_handle_pause_generation"
            if cmd == PAUSE_GENERATION_CMD
            else "_handle_resume_generation"
        )
        return [getattr(_handler(engines[r])[0], handler)(kwargs) for r in ranks]

    mgr._broadcast_and_wait = sync
    return mgr


def test_a_refused_drain_leaves_a_keep_pause_in_force_and_resumes_nothing():
    engines = [_engine(_running(1)[0]), _engine(_running(1)[0])]
    for engine in engines:
        engine.pause_generation = lambda deadline, e=engine: setattr(
            e, "_generation_paused", True
        )
        _pause(engine)  # someone else's keep pause, on the whole group
    mgr = _group(engines)

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained():
        pytest.fail("the body must not run")

    assert all(e._generation_paused for e in engines), "the keep pause survives"
    assert [c for c, _ in mgr.sent] == [PAUSE_GENERATION_CMD], "no resume was sent"
    assert not any(e.scheduler.admission_closed for e in engines)


def test_a_partly_refused_drain_reopens_only_the_engines_that_took_it():
    kept, free = _engine(_running(1)[0]), _engine(_running(1)[0])
    kept.pause_generation = lambda deadline: setattr(kept, "_generation_paused", True)
    _pause(kept)
    mgr = _group([kept, free])

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained():
        pytest.fail("the body must not run")

    assert kept._generation_paused, "the keep pause of the refusing engine survives"
    assert (
        not free.scheduler.admission_closed
    ), "the engine that took the drain is reopened"
    assert mgr.sent[-1] == (RESUME_GENERATION_CMD, [1])


def _wired(engine_count=3):
    """A manager whose real `_broadcast_and_wait` and `broadcast_utility_command` run: only
    the control socket is faked, and every engine answers at once that it drained."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr.control_sockets = [0] * engine_count
    mgr._rpc_router = RpcResponseRouter()
    mgr._drain_lock, mgr.pp_size, mgr._pd = threading.Lock(), 1, False
    mgr._weight_sync_dispatch_token = object()
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr.sent = []

    def send_control(rank, payload, copy=False):
        _, body = pickle.loads(payload)
        mgr.sent.append((body["cmd"], body.get("mode"), rank))
        reply = {"cmd": body["cmd"], "drained": True}
        mgr._rpc_router.route(body["request_id"], (rank, reply))

    mgr._send_control = send_control
    return mgr


def test_the_drain_sends_its_pause_and_resume_through_the_real_broadcast():
    """`drained()` is the one sender `mode="drain"` is not refused for (the dispatch
    token of its round trips), and its commands reach every engine."""
    mgr = _wired()

    with mgr.drained(5.0):
        assert mgr.sent == [(PAUSE_GENERATION_CMD, "drain", r) for r in range(3)]

    assert mgr.sent[3:] == [(RESUME_GENERATION_CMD, "drain", r) for r in range(3)]
    assert not mgr._drain_lock.locked()


def test_only_the_drain_names_the_engines_a_command_goes_to():
    """``_broadcast_and_wait`` honours ``_ranks`` (the resume of a drain goes to the engines
    that took it only); the public entry sends to every engine."""
    mgr = _wired()

    assert len(mgr._broadcast_and_wait(RESUME_GENERATION_CMD, 5.0, _ranks=[0, 2])) == 2
    assert [rank for _, _, rank in mgr.sent] == [0, 2]
    assert len(mgr.broadcast_utility_command_sync(RESUME_GENERATION_CMD)) == 3
    with pytest.raises(ValueError, match="every engine"):
        mgr.broadcast_utility_command_sync(RESUME_GENERATION_CMD, _ranks=[0])


def test_a_resume_that_fails_is_what_is_raised_and_the_lock_is_released():
    sent = []
    mgr = _manager(sent, polls=[[True, True]])
    answer = mgr._broadcast_and_wait

    def no_resume(cmd, timeout=300.0, _ranks=None, **kwargs):
        if cmd == RESUME_GENERATION_CMD:
            raise TimeoutError("no reply from DP rank 1")
        return answer(cmd, timeout, _ranks=_ranks, **kwargs)

    mgr._broadcast_and_wait = no_resume

    with pytest.raises(TimeoutError, match="no reply from DP rank 1"), mgr.drained(5.0):
        sent.append("body")

    assert "body" in sent and not mgr._drain_lock.locked(), "the next drain can start"


def test_a_group_with_an_idle_engine_drains_when_the_busy_one_finishes():
    """Cases A and B together (an uneven group): the idle engine is drained at once, the group waits for the busy one,
    then the body runs and one resume reopens both."""
    busy, idle = _engine(_running(2)[0]), _engine(
        Scheduler(MockConfig(num_kvcache_blocks=64))
    )
    mgr = _group([busy, idle])
    threading.Timer(
        0.2, busy.scheduler.running.clear
    ).start()  # its requests finish a moment later

    with mgr.drained(5.0):
        assert busy.scheduler.admission_closed and idle.scheduler.admission_closed
        assert busy.scheduler.is_finished() and idle.scheduler.is_finished()

    assert not busy.scheduler.admission_closed and not idle.scheduler.admission_closed
    assert mgr.sent[-1] == (RESUME_GENERATION_CMD, [0, 1])  # one group resume


def test_held_back_requests_do_not_report_prefill_demand_to_the_delayer():
    """During a drain, held-back arrivals must not report prefill demand to `prefill_delayer`
    (under DP>1 that fired vacuous group prefill ticks and starved running decode peers); a
    preempted request that has already produced tokens still counts as prefillable."""
    from atom.model_engine.prefill_delayer import PrefillDecision

    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    held = Sequence([1, 2, 3, 4, 5], 4, SamplingParams(max_tokens=40))
    sched.add(held)
    sched.admission_closed = True

    assert sched._is_admittable_prefill(held) is False
    assert list(sched._waiting_prefills()) == []
    assert sched._can_admit_head_prefill(sched._prefill_limits()) is False
    assert sched._waiting_new_token_count() == 0
    assert sched._oldest_waiting_prefill_age_ms() == 0.0

    seen = []

    class _Delayer:
        max_queue_ms = 10.0

        def protects_decode(self, n):
            return False

        def should_allow_prefill(self, **kw):
            seen.append(kw)
            return PrefillDecision(allow=False, prefillable_ranks=0)

    sched.prefill_delayer = _Delayer()
    sched._schedule()
    assert len(seen) == 1
    assert seen[0]["prefillable"] is False
    assert seen[0]["pending_tokens"] == 0
    assert seen[0]["waiting_requests"] == 0
    assert seen[0]["admittable_requests"] == 0
    assert seen[0]["queued_requests"] == 0  # the when-queued interval's queue

    # A preempted request that has already generated tokens is NOT held back and must still
    # be reported as prefillable so it finishes during the drain.
    preempted = Sequence([6, 7, 8, 9, 10], 4, SamplingParams(max_tokens=40))
    preempted.append_token(99)
    sched.waiting.append(preempted)
    assert sched._is_admittable_prefill(preempted) is True
    assert sched._can_admit_head_prefill(sched._prefill_limits()) is True
    assert sched._waiting_new_token_count() > 0


def test_drain_and_keep_resume_modes_do_not_cancel_each_other():
    """Plain ``resume_generation()`` (``mode="keep"``) must not clear a drain's
    ``admission_closed``, and ``resume_generation(mode="drain")`` must not clear a
    ``keep`` pause."""
    sched, _ = _running(1)
    engine = _engine(sched)
    engine.pause_generation = lambda deadline: setattr(
        engine, "_generation_paused", True
    )
    engine.resume_generation = lambda: setattr(engine, "_generation_paused", False)

    # Active drain + plain keep resume -> admission stays closed.
    _pause(engine, mode="drain")
    assert sched.admission_closed
    assert _resume(engine) == {"cmd": RESUME_GENERATION_CMD}
    assert sched.admission_closed, "keep resume must not reopen a drain"

    # Active drain refuses every command in DRAIN_EXCLUSIVE_UTILITY_CMDS via the
    # single engine-side dispatch gate (covering both sync and async senders).
    from atom.model_engine.engine_utility import DRAIN_EXCLUSIVE_UTILITY_CMDS

    handler, out = _handler(engine)
    engine._has_pending_utility = True
    q = queue.Queue()
    for cmd in sorted(DRAIN_EXCLUSIVE_UTILITY_CMDS):
        q.put((cmd, {"request_id": f"async-{cmd}"}))
    handler.process_queue(q, engine)
    replies = []
    while not out.empty():
        replies.append(out.get_nowait()[1])
    assert len(replies) == len(DRAIN_EXCLUSIVE_UTILITY_CMDS)
    assert all("a drain is active" in r["error"] for r in replies)

    # Pre-existing keep pause + drain resume -> keep pause survives, admission reopens.
    engine._generation_paused = True
    assert engine._generation_paused and sched.admission_closed
    assert _resume(engine, mode="drain") == {"cmd": RESUME_GENERATION_CMD}
    assert not sched.admission_closed and engine._generation_paused

    # Unsupported resume mode -> error reply.
    assert "unsupported resume mode" in _resume(engine, mode="abort")["error"]


def test_a_refusal_on_a_later_poll_still_reopens_every_engine_that_accepted_earlier():
    """If engines accept drain on poll 1 (`admission_closed=True`) and then all refuse
    on poll 2 (e.g. a keep pause arrived mid-drain), `drained()` still sends
    `resume_generation(mode="drain")` to every engine that closed admission, without
    clearing the keep pause."""
    e0, e1 = _engine(_running(1)[0]), _engine(_running(1)[0])
    for e in (e0, e1):
        e.resume_generation = lambda e=e: setattr(e, "_generation_paused", False)
    mgr = _group([e0, e1])
    polls = 0
    real_sync = mgr._broadcast_and_wait

    def sync(cmd, timeout=300.0, _ranks=None, **kwargs):
        nonlocal polls
        if cmd == PAUSE_GENERATION_CMD:
            polls += 1
            if polls == 2:
                e0._generation_paused = True
                e1._generation_paused = True
        return real_sync(cmd, timeout=timeout, _ranks=_ranks, **kwargs)

    mgr._broadcast_and_wait = sync

    with pytest.raises(RuntimeError, match="cannot drain"), mgr.drained(5.0):
        pytest.fail("must not enter body")

    assert not e0.scheduler.admission_closed and not e1.scheduler.admission_closed
    assert e0._generation_paused and e1._generation_paused, "keep pause survives"


def test_concurrent_drains_are_serialized_by_the_drain_lock():
    """Two threads racing into `drained()` simultaneously via a barrier: strictly one
    succeeds and the other raises RuntimeError('a drain is already active')."""
    sent = []
    mgr = _manager(sent, polls=[[True, True]])
    barrier = threading.Barrier(2)
    inside = threading.Event()
    release = threading.Event()
    outcomes = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        try:
            with mgr.drained(5.0):
                inside.set()
                release.wait(5.0)
                with lock:
                    outcomes.append("ok")
        except RuntimeError as exc:
            with lock:
                outcomes.append(str(exc))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    assert inside.wait(5.0)
    # Give the losing thread time to hit the lock before releasing.
    deadline = threading.Event()
    deadline.wait(0.05)
    release.set()
    for t in threads:
        t.join(5.0)

    assert sorted(outcomes) == ["mgr: a drain is already active", "ok"]


def test_direct_pause_or_resume_mode_drain_outside_drained_is_refused():
    """Public callers (including `AsyncLLMEngine.pause_generation(mode='drain')`) cannot
    bypass `CoreManager.drained()` and close admission without waiting or resuming."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._drain_lock = threading.Lock()
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr._weight_sync_dispatch_token = object()

    with pytest.raises(ValueError, match="CoreManager.drained"):
        mgr.broadcast_utility_command_sync(PAUSE_GENERATION_CMD, mode="drain")
    with pytest.raises(ValueError, match="CoreManager.drained"):
        mgr.broadcast_utility_command_sync(RESUME_GENERATION_CMD, mode="drain")
    with pytest.raises(ValueError, match="CoreManager.drained"):
        mgr.broadcast_utility_command(PAUSE_GENERATION_CMD, mode="drain")
    with pytest.raises(ValueError, match="CoreManager.drained"):
        mgr.broadcast_utility_command(RESUME_GENERATION_CMD, mode="drain")


def test_early_load_skips_held_back_waiting_requests_during_drain():
    """While `admission_closed` is set, `_early_load_candidate` does not start tier
    loads for held-back waiting requests (and does not mark them settled so they still
    load normally once admission reopens)."""
    from atom.model_engine.scheduler import EarlyLoadState

    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    seq = Sequence([1, 2, 3, 4], 4, SamplingParams(max_tokens=8))
    sched.add(seq)
    state = EarlyLoadState()

    sched.admission_closed = True
    assert sched._early_load_candidate(seq, state) is False
    assert seq.id not in state.settled


def test_conflicting_control_commands_are_refused_while_a_drain_is_active():
    """While `CoreManager.drained()` holds `_drain_lock`, every command in
    `DRAIN_EXCLUSIVE_UTILITY_CMDS` is refused."""
    from atom.model_engine.engine_utility import DRAIN_EXCLUSIVE_UTILITY_CMDS

    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._weight_sync_context = SimpleNamespace(active=False)
    mgr._drain_lock = threading.Lock()
    mgr._drain_lock.acquire()
    try:
        for cmd in sorted(DRAIN_EXCLUSIVE_UTILITY_CMDS):
            with pytest.raises(RuntimeError, match="a drain is active"):
                mgr.broadcast_utility_command_sync(cmd)
    finally:
        mgr._drain_lock.release()


def test_near_deadline_poll_floors_rpc_timeout_and_reports_drain_timeout():
    """A poll near the drain deadline still gives the RPC >= 1.0 s to answer, so an
    alive engine reports `TimeoutError('... the running requests did not finish')`
    rather than a transport 'no reply' error."""
    timeouts = []
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr._drain_lock, mgr.pp_size, mgr._pd = threading.Lock(), 1, False

    def sync(cmd, timeout=300.0, _ranks=None, **kwargs):
        if cmd == PAUSE_GENERATION_CMD:
            timeouts.append(timeout)
            return [{"cmd": cmd, "drained": False}] * 2
        return [{"cmd": cmd}] * 2

    mgr._broadcast_and_wait = sync

    with (
        pytest.raises(TimeoutError, match="the running requests did not finish"),
        mgr.drained(timeout=0.02),
    ):
        pytest.fail("must not enter body")

    assert timeouts and all(t >= 1.0 for t in timeouts)


# ── the poll through the engine's dispatch, and page pressure on a held owner ──────────────────────────────────────


def test_the_drain_polls_a_busy_engine_again_through_its_dispatch_until_it_has_drained():
    """The manager asks again by sending ``pause_generation(mode="drain")`` again: with
    admission already closed, the engine's dispatch still lets that one command in."""
    sched, _ = _running(1)
    engine = _engine(sched)
    handler, out = _handler(engine)

    def poll(n):
        pending = queue.Queue()
        pending.put_nowait(
            (PAUSE_GENERATION_CMD, {"mode": "drain", "request_id": f"poll-{n}"})
        )
        engine._has_pending_utility = True
        handler.process_queue(pending, engine)
        kind, reply = out.get_nowait()
        assert kind == "UTILITY_RESPONSE" and out.empty()
        return reply

    first = poll(1)
    assert first["drained"] is False and sched.admission_closed

    second = poll(2)
    assert "error" not in second, "the repeat of the drain's own command is not refused"
    assert second["drained"] is False

    sched.running.clear()  # the running request finishes
    assert poll(3)["drained"] is True


def test_a_held_settled_owner_is_reclaimed_under_page_pressure_and_starts_after_the_drain():
    """Offload, a full pool: the running decode the drain waits for needs a page. The
    held waiter whose tier load has landed gives its pages back (it is not started), so
    the decode is not the victim; it starts once the drain ends."""
    sched = scheduler(pages=5, offload=True)
    older = decode(sched)
    first = resume(sched, length=32, cached=16)
    second = resume(sched, length=32, cached=16)
    first_pages = list(first.block_table)
    engine = _engine(sched)
    _close(engine)
    assert sched._held_back(first) and sched._held_back(second)

    batch, _ = sched.schedule()

    assert batch.req_ids == [older.id] and older in sched.running, "not the victim"
    assert second in sched.waiting and not second.block_table, "reclaimed, not started"
    assert first in sched.waiting and list(first.block_table) == first_pages
    assert sched.total_preemptions == 1

    sched.running.remove(older)  # the request the drain waited for finishes
    sched.block_manager.deallocate(older)
    assert _resume(engine, mode="drain") == {"cmd": RESUME_GENERATION_CMD}
    for _ in range(8):
        batch, scheduled = sched.schedule()
        if second.id in scheduled:
            break
        _finish_step(sched, batch, scheduled, 1)
    else:
        pytest.fail("the reclaimed request never started after the drain")
