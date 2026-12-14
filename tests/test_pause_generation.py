# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pausing generation around a weight update, and resuming after it.

A pause only stops scheduling; what runs waits. The weight update that follows
preempts it (see test_kv_change.py), and after the resume it recomputes its
context on the new weights.

Also a weight cache daemon's stop of the weights an engine maps
(`weights_stopped` / `weights_in_use`: what it ends, asks and undoes), and an
`LLMEngine`'s weight cache session from its start to its close.
"""

import queue
import threading
from collections import deque
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine import llm_engine
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_METHODS,
    UTILITY_MANAGED_RUNNER_METHODS,
    RpcResult,
)
from atom.model_engine.engine_utility import (
    PAUSE_GENERATION_CMD,
    RESUME_GENERATION_CMD,
    WEIGHTS_IN_USE_CMD,
    WEIGHTS_STOPPED_CMD,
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
    engine._release_attention_requests = False
    return engine


def _run(engine, cmd, args=None, runners=None):
    out = queue.Queue()
    handler = EngineUtilityHandler(
        runners, out, label="test", scheduler=engine.scheduler
    )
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


def test_stopped_weights_hold_the_engine_until_they_are_in_use_again():
    # A weight cache daemon's `stop` and `load`, for the engine that maps its
    # weights.
    sched, seqs = _running(2)
    engine = _engine(sched)
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append((method, payload.args))
        return [RpcResult(payload.request_id, 0)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, runners)

    assert "error" not in reply and engine._generation_paused
    # Every rank let what it had sent to its device finish, and was asked
    # whether it could go on with other values.
    assert asked == [("await_forwards", ()), ("other_weights_refusal", ())]
    # Unchanged, what was running goes on where it was...
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": False})
    assert not engine._generation_paused and list(sched.running) == seqs
    # ...and on other values it recomputes its context, once the runners
    # have started again from them.
    _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)
    assert asked[-1][0] == "weights_changed" and not engine._generation_paused
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 2
    assert sorted(active) == sorted(seq.id for seq in seqs)


def test_other_weights_have_the_runners_start_again_from_them():
    sched, _ = _running(1)
    engine = _engine(sched)
    asked, args = [], {"changed": True}
    runners = _answering_runners(asked)
    _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    # A rank that could not: the engine is not resumed (its launch is told).
    failing = _answering_runners(asked, error="no EP group")
    reply = _run(engine, WEIGHTS_IN_USE_CMD, args, failing)
    assert "no EP group" in reply["error"] and engine._generation_paused
    reply = _run(engine, WEIGHTS_IN_USE_CMD, args, runners)
    assert asked[-2:] == ["weights_changed"] * 2
    assert "error" not in reply and not engine._generation_paused


def _answering_runners(asked=None, **answer):
    """Runners whose rank answers every utility RPC (``answer``: its value or
    its error); ``asked``: where the methods they are asked are noted."""

    def utility_rpc(method, payload, timeout):
        if asked is not None:
            asked.append(method)
        return [RpcResult(payload.request_id, 0, **answer)]

    return SimpleNamespace(utility_rpc=utility_rpc)


def test_a_stop_ends_every_request_the_engine_has_and_later_ones_wait():
    sched, seqs = _running(2)
    seqs[0].cache_seed = 7  # a multimodal request: the workers keep its media
    queued = Sequence([20, 21, 22], 4, SamplingParams(max_tokens=40))
    sched.add(queued)
    engine, released = _engine(sched), []
    engine.output_queue = queue.Queue()
    engine.runner_mgr = SimpleNamespace(
        call_func=lambda name, *ids: released.append((name, *ids))
    )
    why = "server_abort: other weights are loaded"

    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"abort": why}, _answering_runners())

    # Two ran and one waited; each is answered now, while the engine is held.
    assert reply["aborted"] == (2, 1) and engine._generation_paused
    ended = engine.output_queue.get_nowait()
    assert {seq.id for seq in ended} == {seq.id for seq in (*seqs, queued)}
    assert all(seq.leave_reason == why for seq in ended)
    assert not sched.running and not sched.waiting
    # What an ended request held on the workers is given back.
    assert released == [("release_requests", [], [seqs[0].id], [])]
    # One that comes during the stop waits, and runs on the weights after it.
    later = Sequence([30, 31, 32], 4, SamplingParams(max_tokens=40))
    sched.add(later)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, _answering_runners())
    _, active = sched.schedule()
    assert list(active) == [later.id]


def test_a_stop_of_weights_that_are_gone_ends_later_requests_as_they_come():
    sched, seqs = _running(1)
    engine = _engine(sched)
    engine.label, engine._ingested_seqs = "test", 0
    engine.input_queue, engine.output_queue = queue.Queue(), queue.Queue()
    engine.runner_mgr = SimpleNamespace(call_func=lambda name, *ids: None)
    why = "server_abort: the weights are gone"
    stop = {"abort": why, "closed": True}

    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners())

    assert reply["aborted"] == (1, 0)
    assert engine.output_queue.get_nowait() == seqs
    # No resume will come: one that arrives is answered at once, the same way.
    later = Sequence([30, 31, 32], 4, SamplingParams(max_tokens=40))
    engine.input_queue.put_nowait([later])
    assert engine.pull_and_process_input_queue() is False
    assert engine.output_queue.get_nowait() == [later]
    assert later.leave_reason == why and not sched.waiting


def test_a_stop_without_a_reason_ends_no_request():
    # A launch asking, as it starts to serve, whether it could take others.
    sched, seqs = _running(2)
    engine = _engine(sched)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, _answering_runners())
    assert "aborted" not in reply and list(sched.running) == seqs


@pytest.mark.parametrize(
    "said",
    [{"value": "mono kernels"}, {"error": "rank gone"}],
    ids=["a rank says why", "a rank cannot say"],
)
def test_a_rewrite_is_refused_unless_every_rank_says_it_takes_other_weights(said):
    sched, seqs = _running(1)
    engine = _engine(sched)
    asked = []

    def utility_rpc(method, payload, timeout):
        asked.append(method)
        answer = said if method == "other_weights_refusal" else {}
        return [RpcResult(payload.request_id, rank, **answer) for rank in range(4)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True}, runners)
    if "value" in said:
        assert reply["error"] == "mono kernels"  # not once per TP rank
    else:  # a rank that cannot say whether it takes them refuses them
        assert "rank gone" in reply["error"]
    # A stop rewrites nothing: they are not asked, and it is not refused.
    del asked[:]
    assert "error" not in _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    assert asked == ["await_forwards"] and list(sched.running) == seqs


@pytest.mark.parametrize("what", ["rewrite", "undo", "abort"])
def test_ranks_that_cannot_say_their_forwards_ran_are_asked_nothing_more(what):
    # They may still read the weights: nothing is asked of them, undone on
    # them (EPLB would move experts under a forward) or ended.
    sched, seqs = _running(2)
    engine, asked = _engine(sched), []
    stop = {what: "server_abort: x" if what == "abort" else True}
    runners = _answering_runners(asked, error="rank gone")

    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, runners)

    assert "rank gone" in reply["error"] and asked == ["await_forwards"]
    assert "aborted" not in reply and list(sched.running) == seqs
    assert engine._generation_paused  # held: its launch is told, and resumes it


def test_what_a_stop_runs_on_the_workers_is_the_engines_alone_to_run():
    # Valid on a held engine only (two are collective on the EP group): none
    # is open to the public collective_rpc.
    engine = _engine(_running(1)[0])
    asked = []
    runners = _answering_runners(asked)
    _run(engine, WEIGHTS_STOPPED_CMD, {"rewrite": True, "undo": True}, runners)
    _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)

    assert set(asked) == {
        "await_forwards",
        "other_weights_refusal",
        "undo_weight_changes",
        "weights_changed",
    }
    assert set(asked) <= UTILITY_MANAGED_RUNNER_METHODS
    assert not set(asked) & COLLECTIVE_RPC_METHODS


class Tier:
    """A scheduler's KV connector, of any kind: told only by its name."""

    def drop_cached_kv(self):
        pytest.fail("dropped what it keeps")


@pytest.mark.parametrize("stop", [{"rewrite": True}, {"abort": "server_abort: x"}])
def test_an_engine_with_a_kv_connector_takes_no_stop_of_its_weights(stop):
    # Its connector exchanges KV with a node a stop does not reach, or keeps
    # it in an offload tier: refused before it pauses, asks or ends anything.
    sched, seqs = _running(2)
    engine = _engine(sched)
    sched.kv_connector = Tier()
    asked = []

    reply = _run(engine, WEIGHTS_STOPPED_CMD, stop, _answering_runners(asked))

    assert "(Tier) exchanges or keeps KV" in reply["error"]
    assert not asked and "aborted" not in reply
    assert not engine._generation_paused and list(sched.running) == seqs
    # Held for a restore's undo, which ends and rewrites nothing: not refused.
    held = _run(engine, WEIGHTS_STOPPED_CMD, {"undo": True}, _answering_runners())
    assert "error" not in held and engine._generation_paused
    # An engine without one takes a stop.
    sched.kv_connector = None
    assert engine.weights_stop_refusal() is None


def test_a_launch_tells_its_engines_why_and_logs_how_many_requests_ended(monkeypatch):
    sent, logged = [], []

    def tell(cmd, **kw):
        sent.append((cmd, kw))
        return [{"aborted": (2, 1)}, {"aborted": (0, 3)}]  # two DP engines

    session = llm_engine.weight_session
    monkeypatch.setattr(session.logger, "warning", logged.append)
    session._stop(tell, False, "other weights are loaded")

    reason = "server_abort: other weights are loaded"
    told = {"rewrite": False, "abort": reason, "undo": False, "closed": False}
    assert sent == [(WEIGHTS_STOPPED_CMD, told)]
    assert "ended 6 request(s) (2 running, 4 waiting)" in logged[0]
    assert logged[0].endswith("new ones wait")
    # Only asked whether it could stop: no request ends, nothing to say.
    session._stop(tell, True)
    assert sent[-1][1] == {**told, "rewrite": True, "abort": None}
    assert len(logged) == 1
    # The weights are gone for good: later requests end the same way.
    session._stop(tell, False, "other weights are loaded", closed=True)
    assert sent[-1][1] == {**told, "closed": True}
    assert logged[1].endswith("new ones end as these")


def test_a_restore_has_the_runners_undo_what_they_did_and_ends_no_request():
    sched, seqs = _running(2)
    engine = _engine(sched)
    asked = []
    runners = _answering_runners(asked, value=["EPLB: back"])
    reply = _run(engine, WEIGHTS_STOPPED_CMD, {"undo": True}, runners)
    # Once nothing runs on the weights; held until they are in use again.
    assert asked == ["await_forwards", "undo_weight_changes"]
    assert reply["result"] == ["EPLB: back"] and engine._generation_paused
    assert list(sched.running) == seqs
    # A launch gets what its engines undid (they all say the same).
    tell = lambda cmd, **kw: [reply, reply]
    undone = llm_engine.weight_session._stop(tell, False, undo=True)
    assert undone == ["EPLB: back"]


def test_a_dp_engine_syncs_its_state_while_its_runners_work_with_other_engines():
    # What the runners of every engine do together starts on a peer only once
    # that peer's state sync, which waits for this engine's, has returned.
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), DPEngineCoreProc)
    synced, twice = [], threading.Event()

    def sync(*flags, **_):
        synced.append(flags)
        if len(synced) == 2:
            twice.set()

    engine._sync_dp_state = sync

    def utility_rpc(method, payload, timeout):
        if method == "weights_changed":
            assert twice.wait(60), "the engine does not sync"
        return [RpcResult(payload.request_id, 0)]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, WEIGHTS_IN_USE_CMD, {"changed": True}, runners)
    # As a held rank does: no work of its own, not shutting down, held.
    assert "error" not in reply and synced[0] == (False, False, True)


def test_a_dp_engine_moves_the_weights_together_with_the_other_engines():
    # DP attention: each DP engine's runner moves its GPU's part of the arena
    # over the DP group, which a peer joins only after the state sync this
    # engine's held rounds take part in.
    from atom.model_engine.engine_utility import PARALLEL_SWITCH_CMD

    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)), DPEngineCoreProc)
    engine.dp_group = object()
    engine._generation_paused = True
    synced, twice = [], threading.Event()

    def sync(*flags, **_):
        synced.append(flags)
        if len(synced) == 2:
            twice.set()

    engine._sync_dp_state = sync

    def utility_rpc(method, payload, timeout):
        assert method == "parallel_switch_to" and payload.args == ("guest", True)
        assert twice.wait(60), "the engine does not sync"
        return [RpcResult(payload.request_id, 0, value={"seconds": 1.5})]

    runners = SimpleNamespace(utility_rpc=utility_rpc)
    reply = _run(engine, PARALLEL_SWITCH_CMD, {"to": "guest", "check": True}, runners)
    assert reply["result"] == {"seconds": 1.5} and synced[0] == (False, False, True)


@pytest.fixture
def launch(monkeypatch):
    """`LLMEngine` built with its engines and its weight cache session stood
    in: (order of what it did, what its session was told)."""
    session = llm_engine.weight_session
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        kv_cache_block_size=4,
        enable_rapidserve=False,
    )
    order, served = [], []

    class Core:
        def __init__(self, config):
            order.append("engines")

        def broadcast_utility_command_sync(self, cmd, **kw):
            pytest.fail("the session is stood in: it tells the engines nothing")

        def close(self):
            order.append("engines closed")

    prepared = lambda model, tokenizer=None, **kw: (config, "tokenizer")
    monkeypatch.setattr(llm_engine, "prepare_config", prepared)
    monkeypatch.setattr(
        llm_engine, "InputOutputProcessor", lambda *a: SimpleNamespace()
    )
    monkeypatch.setattr(llm_engine, "CoreManager", Core)
    monkeypatch.setattr(llm_engine, "WorkerGrammarPreflight", lambda *a: None)
    serve = lambda *told: served.append(told) or True  # the session stays its own
    monkeypatch.setattr(session, "serve_notices", serve)
    monkeypatch.setattr(session, "close_session", lambda: order.append("closed"))
    return SimpleNamespace(order=order, served=served, session=session)


@pytest.mark.parametrize("preload", ["1", "0", "daemon"])
def test_an_engine_finds_its_daemon_first_and_hears_it_once_it_serves(
    monkeypatch, launch, preload
):
    opened = lambda config, model, kwargs: (
        launch.order.append(("session", model, kwargs)) or True
    )
    warned = []
    monkeypatch.setattr(launch.session, "open_session", opened)
    monkeypatch.setattr(llm_engine.logger, "warning", warned.append)
    monkeypatch.setenv("ATOM_PRELOAD", preload)

    engine = llm_engine.LLMEngine("m", max_num_seqs=3)

    if preload != "1":
        assert launch.order == ["engines"] and not launch.served
        # `daemon` is the API server's to read: said, not silent.
        said = any("ATOM_PRELOAD=daemon" in line for line in warned)
        assert said == (preload == "daemon")
        engine.close()
        assert launch.order == ["engines", "engines closed"]
        return
    # Its ranks map the weights of the daemon the session finds or starts.
    assert launch.order == [("session", "m", {"max_num_seqs": 3}), "engines"]
    # Its session tells its engines what the daemon asks of them.
    assert launch.served == [(engine.core_mgr.broadcast_utility_command_sync,)]
    # Closed, it is none of its daemon's servers any more.
    engine.close()
    assert launch.order[-2:] == ["closed", "engines closed"]


@pytest.mark.parametrize("refused_by", ["open_session", "serve_notices"])
def test_an_engine_without_a_session_leaves_anothers_alone(
    monkeypatch, launch, refused_by
):
    # The second engine of a process goes without the cache (`open_session`),
    # or the first one's session closed as it came up (`serve_notices`: its
    # ranks loaded from disk, or its daemon did not take its main process):
    # the session is the other engine's to serve and to close.
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    second_opens = refused_by != "open_session"
    opened = iter([True, second_opens])
    monkeypatch.setattr(launch.session, "open_session", lambda *a: next(opened))
    if second_opens:
        served = iter([False, True])
        monkeypatch.setattr(launch.session, "serve_notices", lambda *a: next(served))

    first = llm_engine.LLMEngine("m")
    second = llm_engine.LLMEngine("m")

    without, with_it = (first, second) if second_opens else (second, first)
    if not second_opens:  # served by the engine that has it
        tell = first.core_mgr.broadcast_utility_command_sync
        assert launch.served == [(tell,)]
    without.close()
    assert "closed" not in launch.order
    with_it.close()
    assert launch.order.count("closed") == 1


def test_an_engine_closed_again_leaves_the_next_engines_session(monkeypatch, launch):
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    monkeypatch.setattr(launch.session, "open_session", lambda *a: True)
    first = llm_engine.LLMEngine("m")
    first.close()
    second = llm_engine.LLMEngine("m")  # the process's session is this one's now
    first.close()
    assert launch.order.count("closed") == 1
    second.close()
    assert launch.order.count("closed") == 2


def test_an_engine_that_does_not_come_up_gives_its_session_back(monkeypatch, launch):
    # Else the next engine of the process would be told another one has it.
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    monkeypatch.setattr(launch.session, "open_session", lambda *a: True)

    def dies(*told):
        raise RuntimeError("a rank died")

    monkeypatch.setattr(launch.session, "serve_notices", dies)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    # And the engines it had started are closed, not left beside the next.
    assert launch.order == ["engines", "closed", "engines closed"]
    del launch.order[:]
    monkeypatch.setattr(llm_engine, "CoreManager", dies)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    assert launch.order == ["closed"]
    # One that went without the cache has no session to give back.
    del launch.order[:]
    monkeypatch.setattr(launch.session, "open_session", lambda *a: False)
    with pytest.raises(RuntimeError, match="a rank died"):
        llm_engine.LLMEngine("m")
    assert launch.order == []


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
        return False, True, held, False  # everyone agrees to stop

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


# ── the API ────────────────────────────────────────────────────────────────


def test_async_llm_engine_pauses_and_resumes_every_engine():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr = SimpleNamespace(
        broadcast_utility_command_sync=lambda cmd, **kw: sent.append((cmd, kw))
    )

    engine.pause_generation()
    engine.resume_generation()

    assert [cmd for cmd, _ in sent] == [PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD]
    assert sent[0][1]["mode"] == "keep"


def test_a_parallel_switch_moves_the_weights_only_while_stopped():
    from atom.model_engine.engine_utility import PARALLEL_SWITCH_CMD

    sched, _ = _running(1)
    engine = _engine(sched)
    asked = []
    runners = _answering_runners(asked, value=0.5)
    reply = _run(engine, PARALLEL_SWITCH_CMD, {"to": "guest"}, runners)
    assert "stop this server first" in reply["error"] and asked == []
    reply = _run(engine, PARALLEL_SWITCH_CMD, {"to": "nowhere"}, runners)
    assert "error" in reply and asked == []
    _run(engine, WEIGHTS_STOPPED_CMD, {}, runners)
    reply = _run(engine, PARALLEL_SWITCH_CMD, {"to": "guest"}, runners)
    assert reply["result"] == 0.5 and asked[-1] == "parallel_switch_to"
    assert set(asked) <= UTILITY_MANAGED_RUNNER_METHODS
