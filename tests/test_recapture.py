# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`LLMEngine.recapture`: drain, record the CUDA graphs again in place, let the held
requests run. The runner's method, the engine's utility command, the DP vote, the
degraded state and the engine class that drives it."""

import contextlib
import datetime
import queue
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine.engine_core import (
        DecodeEngineCore,
        DPEngineCoreProc,
        EngineCore,
        PrefillEngineCore,
    )
    from atom.model_engine.llm_engine import LLMEngine
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.model_engine import cudagraph_lifecycle
from atom.model_engine.collective_rpc import (
    UTILITY_MANAGED_RUNNER_METHODS,
    RpcResult,
)
from atom.model_engine.engine_utility import (
    DEFAULT_CAPTURE_TIMEOUT_S,
    RECAPTURE_CMD,
    EngineUtilityHandler,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams


@pytest.fixture(scope="module")
def model_runner():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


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
    assert list(sched.running) == seqs
    return sched, seqs


def _idle():
    """A drained engine's scheduler: nothing running (what `recapture` runs on)."""
    return Scheduler(MockConfig(num_kvcache_blocks=64))


def _engine(scheduler):
    engine = EngineCore.__new__(EngineCore)
    engine.label = "test"
    engine.scheduler = scheduler
    engine.kv_transfer_enabled = False
    engine._next_idle_kv_drain = 0.0
    engine._has_pending_utility = True
    engine._is_rl_weights_offloaded = False
    engine._kv_pool_released = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False
    engine._generation_paused = False
    engine._pause_id = None
    engine.has_pending_kv_work = lambda: False
    return engine


class _Runners:
    """The runner side of one engine: what `utility_rpc` is asked, and its replies."""

    def __init__(self, *values, errors=(), stuck=(), not_ready=None):
        self.values, self.errors, self.asked = values, dict(errors), []
        self.stuck, self.not_ready = set(stuck), not_ready
        self.degraded_with = None
        self.timeouts = {}

    def utility_rpc(self, method, payload, timeout):
        self.asked.append(method)
        self.timeouts[method] = timeout
        if method == "degrade_graphs":
            self.degraded_with = payload.args[0]
            return [RpcResult(payload.request_id, r, value=None) for r in range(2)]
        if method == "recapture_preflight":
            return [
                RpcResult(
                    payload.request_id,
                    rank,
                    value={
                        "ok": self.not_ready is None or rank != self.not_ready[0],
                        "reason": None if self.not_ready is None else self.not_ready[1],
                    },
                )
                for rank in range(len(self.values))
            ]
        return [
            RpcResult(
                payload.request_id,
                rank,
                value=value,
                error=(
                    f"timed out waiting for {method!r} on TP rank {rank}"
                    if rank in self.stuck
                    else self.errors.get(rank)
                ),
                timed_out=rank in self.stuck,
            )
            for rank, value in enumerate(self.values)
        ]


def _rank(graphs="captured", graph_error=None, capture=2.7, restart_required=False):
    return {
        "graphs": graphs,
        "graph_error": graph_error,
        "capture_s": capture,
        "restart_required": restart_required,
    }


def _handler(engine, runners):
    handler = EngineUtilityHandler(
        runners, queue.Queue(), label="test", scheduler=engine.scheduler
    )
    handler.engine = engine
    return handler


def _recapture(engine, runners, **args):
    out = queue.Queue()
    handler = EngineUtilityHandler(
        runners, out, label="test", scheduler=engine.scheduler
    )
    pending = queue.Queue()
    pending.put_nowait((RECAPTURE_CMD, args))
    handler.process_queue(pending, engine)
    sent = []
    while not out.empty():
        sent.append(out.get_nowait())
    replies = [reply for kind, reply in sent if kind == "UTILITY_RESPONSE"]
    assert len(replies) == 1, "one answer"
    return replies[0]


# -- the command ---------------------------------------------------------------------


def test_the_runner_methods_are_the_engines_alone():
    assert {
        "recapture_graphs",
        "recapture_preflight",
        "degrade_graphs",
    } <= UTILITY_MANAGED_RUNNER_METHODS


def test_an_engine_whose_ranks_all_recorded_their_graphs_reports_the_slowest():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(capture=2.7), _rank(capture=3.1))

    reply = _recapture(engine, runners)

    assert runners.asked == ["recapture_preflight", "recapture_graphs"]
    assert reply == {
        "cmd": RECAPTURE_CMD,
        "result": {
            "status": "ok",
            "graphs": "captured",
            "capture_s": 3.1,
            "error": None,
            "restart_required": False,
        },
    }
    assert not engine._kv_pool_released, "the pool was never released"


def test_the_prefix_index_is_dropped_after_a_capture_and_not_after_a_refusal(
    monkeypatch,
):
    # The capture may have zeroed the KV pool the index says is cached.
    sched = _idle()
    cleared = []
    monkeypatch.setattr(sched.block_manager, "clear_cache", lambda: cleared.append(1))

    _recapture(_engine(sched), _Runners(_rank(), _rank()))
    assert cleared == [1]

    handler = _handler(_engine(sched), _Runners(_rank(), _rank()))
    handler.engine._recapture_refusal = lambda: "pipeline parallelism cannot recapture"
    handler._handle_recapture({})
    assert cleared == [1], "nothing ran: nothing to forget"


def test_the_capture_has_a_watchdog_of_its_own():
    sched = _idle()
    runners = _Runners(_rank(), _rank())

    _recapture(_engine(sched), runners, capture_timeout=45)

    assert runners.timeouts["recapture_graphs"] == 45
    # Without one in the request, the default.
    runners = _Runners(_rank(), _rank())
    _recapture(_engine(_idle()), runners)
    assert runners.timeouts["recapture_graphs"] == DEFAULT_CAPTURE_TIMEOUT_S


def test_a_rank_whose_graphs_could_not_be_recorded_degrades_the_whole_engine():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(
        _rank(), _rank(graphs="failed", graph_error="RuntimeError('oom')")
    )

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "degraded" and result["graphs"] == "failed"
    assert "oom" in result["error"]
    # The rank whose capture worked drops its graphs too: the engine runs alike.
    assert runners.asked == [
        "recapture_preflight",
        "recapture_graphs",
        "degrade_graphs",
    ]
    assert "oom" in runners.degraded_with


def test_the_engines_vote_before_the_capture_and_after_it_whatever_happened_here():
    votes = []
    for runners in (
        _Runners(_rank(), _rank()),
        _Runners(_rank(), _rank(graph_error="oom", graphs="failed")),
        _Runners(None, None, errors={0: "boom", 1: "boom"}),
        _Runners(_rank(), _rank(), stuck={1}),
    ):
        sched = _idle()
        engine = _engine(sched)
        engine.vote_across_dp = lambda level, timeout, votes=votes: (
            votes.append(level) or level
        )

        _recapture(engine, runners)

    # ready (1), then 2 ok / 1 failed / 1 failed / 0 wedged
    assert votes == [1, 2, 1, 1, 1, 1, 1, 0], "a peer waits for every vote"


def test_a_peer_that_failed_makes_this_engine_degrade_with_it():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(), _rank())
    engine.vote_across_dp = lambda level, timeout: 1 if level == 2 else level

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "degraded" and result["graphs"] == "failed"
    assert "peer engine" in result["error"]
    assert runners.asked[-1] == "degrade_graphs"
    assert runners.degraded_with == result["error"]


def test_a_runner_that_raised_is_reported_and_the_others_are_degraded_too():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(), None, errors={1: "TP rank 1 exploded"})

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "failed" and "exploded" in result["error"]
    assert runners.asked[-1] == "degrade_graphs"


def test_the_engine_remembers_it_is_degraded_for_the_metrics_and_clears_it_on_success():
    sched = _idle()
    engine = _engine(sched)
    handler = _handler(
        engine, _Runners(_rank(), _rank(graph_error="oom", graphs="failed"))
    )

    handler._handle_recapture({})
    assert "oom" in handler.graphs_failed
    assert handler.collect_metrics()["graphs_degraded"] == 1

    handler.runner_mgr = _Runners(_rank(), _rank())
    handler._handle_recapture({})
    assert handler.graphs_failed is None
    assert handler.collect_metrics()["graphs_degraded"] == 0


# -- preflight: fail before any collective ---------------------------------------------


def test_a_rank_that_is_not_ready_stops_the_recapture_before_anything_is_dropped():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(), _rank(), not_ready=(1, "0.10 GiB free"))

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "refused" and "0.10 GiB free" in result["error"]
    assert result["graphs"] == "unchanged"
    assert runners.asked == ["recapture_preflight"], "no capture, no drop, no degrade"
    assert engine._kv_pool_released is False


def test_a_peer_engine_that_is_not_ready_stops_this_one_too():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(), _rank())
    engine.vote_across_dp = lambda level, timeout: 0  # a peer's preflight failed

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "refused" and "peer engine" in result["error"]
    assert runners.asked == ["recapture_preflight"]


def test_the_preflight_is_voted_on_a_cpu_group_before_the_capture_starts():
    sched = _idle()
    engine = _engine(sched)
    order = []
    runners = _Runners(_rank(), _rank())
    real = runners.utility_rpc
    runners.utility_rpc = lambda m, p, timeout: order.append(("rpc", m)) or real(
        m, p, timeout
    )
    engine.vote_across_dp = (
        lambda level, timeout: order.append(("vote", level)) or level
    )

    _recapture(engine, runners)

    assert order == [
        ("rpc", "recapture_preflight"),
        ("vote", 1),
        ("rpc", "recapture_graphs"),
        ("vote", 2),
    ]


# -- the watchdog: a capture that never ends -------------------------------------------


def test_a_rank_that_does_not_answer_in_time_wedges_the_engine_and_says_so_at_once():
    sched = _idle()
    engine = _engine(sched)
    out = queue.Queue()
    handler = EngineUtilityHandler(
        _Runners(_rank(), _rank(), stuck={1}), out, label="test", scheduler=sched
    )
    handler.engine = engine

    reply = handler._handle_recapture({"capture_timeout": 5})

    result = reply["result"]
    assert result["status"] == "wedged" and result["restart_required"] is True
    assert "timed out" in result["error"]
    assert handler.wedged == result["error"]
    # Not left to the next metrics interval: /health reads it now.
    kinds = [out.get_nowait()[0] for _ in range(out.qsize())]
    assert kinds == ["UTILITY_RESPONSE", "METRICS"]
    assert handler.collect_metrics()["wedged"] == 1
    assert handler.runner_mgr.asked == [
        "recapture_preflight",
        "recapture_graphs",
    ], "no degrade of runners that may be stuck"


def test_a_peer_that_wedged_wedges_this_engine_too():
    sched = _idle()
    engine = _engine(sched)
    runners = _Runners(_rank(), _rank())
    engine.vote_across_dp = lambda level, timeout: 0 if level == 2 else level

    handler = _handler(engine, runners)
    result = handler._handle_recapture({})["result"]

    assert result["status"] == "wedged" and "peer engine is wedged" in result["error"]
    assert handler.wedged is not None


def test_a_wedged_engine_refuses_every_later_recapture():
    sched = _idle()
    engine = _engine(sched)
    handler = _handler(engine, _Runners(_rank(), _rank()))
    handler.wedged = "engine 0: timed out"

    reply = handler._handle_recapture({})

    assert "restart required" in reply["error"]
    assert handler.runner_mgr.asked == []


def test_dp_engines_vote_the_minimum_and_a_peer_that_never_votes_counts_as_zero(
    monkeypatch,
):
    engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
    engine.label, engine.dp_group = "t", object()
    seen = []
    peer = {"level": 2, "answers": True}

    class _Work:
        def __init__(self, tensor):
            self.tensor = tensor

        def wait(self, timeout):
            seen.append(("wait", timeout))
            if not peer["answers"]:
                raise RuntimeError("timed out")
            self.tensor.fill_(min(int(self.tensor.item()), peer["level"]))
            return True

    def all_reduce(tensor, op, group, async_op):
        seen.append((op, group, async_op))
        return _Work(tensor)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert engine.vote_across_dp(2, 60.0) == 2
    peer["level"] = 1
    assert engine.vote_across_dp(2, 60.0) == 1, "a peer failed"
    assert engine.vote_across_dp(0, 60.0) == 0, "this engine is wedged"
    assert seen[0] == (torch.distributed.ReduceOp.MIN, engine.dp_group, True)
    assert seen[1] == ("wait", datetime.timedelta(seconds=60.0))
    peer["answers"] = False
    assert engine.vote_across_dp(2, 60.0) == 0, "a peer that never voted is stuck"


def test_a_lone_engine_votes_for_itself():
    engine = EngineCore.__new__(EngineCore)

    assert [engine.vote_across_dp(level, 1.0) for level in (0, 1, 2)] == [0, 1, 2]


@pytest.mark.parametrize(
    "cls, words",
    [
        (PPEngineCoreProc, "pipeline parallelism"),
        (PrefillEngineCore, "prefill instance"),
        (DecodeEngineCore, "decode instance"),
    ],
)
def test_an_engine_that_cannot_refuses_before_anything_is_dropped(cls, words):
    refusal = cls._recapture_refusal(cls.__new__(cls))
    assert words in refusal and refusal.endswith("cannot recapture")
    assert EngineCore._recapture_refusal(EngineCore.__new__(EngineCore)) is None

    handler = EngineUtilityHandler(_Runners(), queue.Queue(), label="t")
    handler.engine = SimpleNamespace(_recapture_refusal=lambda: refusal)
    reply = handler._handle_recapture({})

    assert reply["error"] == f"refused: {refusal}"
    assert reply["refused_before_writing"] is True
    assert handler.runner_mgr.asked == []


# -- the runner ----------------------------------------------------------------------


class _Buckets:
    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()

    def release_graphs(self):
        dropped = len(self._keys)
        self._keys.clear()
        return dropped


def _runner(model_runner, monkeypatch, *, enforce_eager=False, fail=None):
    """What `ModelRunner.recapture_graphs` reads, and what a capture does to it."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = SimpleNamespace(
        rank_name="r0",
        label="r0",
        enforce_eager=enforce_eager,
        graphs_failed=None,
        _recapture_blocked=None,
        req_graph=_Buckets(1, 2),
        drafter=None,
        fail=fail,
        captures=0,
    )
    runner._recapture_report = types.MethodType(
        model_runner.ModelRunner._recapture_report, runner
    )

    def capture():
        if runner.fail is not None:
            raise runner.fail
        runner.captures += 1
        runner.req_graph = _Buckets(1, 2)

    runner.capture_cudagraph = capture
    return runner


def test_the_runner_drops_its_graphs_and_records_them_again(model_runner, monkeypatch):
    runner = _runner(model_runner, monkeypatch)
    old = runner.req_graph

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "captured" and report["graph_error"] is None
    assert runner.captures == 1 and runner.req_graph is not old
    assert not list(old.keys()), "the old recordings were dropped"
    assert report["capture_s"] >= 0


def test_a_runner_started_eager_has_no_graphs_to_record(model_runner, monkeypatch):
    runner = _runner(model_runner, monkeypatch, enforce_eager=True)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "eager" and runner.captures == 0


def test_a_failed_capture_degrades_the_runner_and_a_later_call_records_them_again(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture faulted"))

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "failed" and "capture faulted" in report["graph_error"]
    assert runner.graphs_failed is not None and runner.enforce_eager is False
    assert runner.req_graph is None, "no recording is left to replay"
    assert cudagraph_lifecycle.graphs_are_off(runner)

    # The next trigger records them again, with nothing released to prompt it.
    runner.fail = None
    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "captured" and report["graph_error"] is None
    assert runner.graphs_failed is None and not cudagraph_lifecycle.graphs_are_off(
        runner
    )


def test_a_runner_degrades_with_its_peers_but_keeps_its_own_reason(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch)

    model_runner.ModelRunner.degrade_graphs(runner, "a peer engine failed")
    assert runner.graphs_failed == "a peer engine failed" and runner.req_graph is None

    model_runner.ModelRunner.degrade_graphs(runner, "another")
    assert runner.graphs_failed == "a peer engine failed"


# -- the engine class ------------------------------------------------------------------


class _Mgr:
    """CoreManager as `recapture` drives it, recording the order."""

    def __init__(self, replies=None, fail=None):
        self.log = []
        self.replies = replies if replies is not None else [_ok(0), _ok(1)]
        self.fail = fail

    @contextlib.contextmanager
    def drained(self, timeout=300.0):
        self.log.append(("drain", timeout))
        try:
            yield
        finally:
            self.log.append(("reopen",))

    def broadcast_utility_command_sync(self, cmd, timeout=300.0, **kwargs):
        self.log.append((cmd, kwargs))
        if self.fail:
            raise self.fail
        return self.replies


def _ok(i, **extra):
    result = {
        "status": "ok",
        "graphs": "captured",
        "capture_s": 2.5 + i,
        "error": None,
    }
    return {"cmd": RECAPTURE_CMD, "result": {**result, **extra}}


def _llm(mgr):
    engine = LLMEngine.__new__(LLMEngine)
    engine.core_mgr = mgr
    engine.recapture_wedged = None
    engine.recapture_blocked = None
    return engine


def test_recapture_drains_runs_the_command_in_one_dp_round_and_lifts_its_hold():
    mgr = _Mgr()

    report = _llm(mgr).recapture(drain=True, timeout=30)

    assert mgr.log == [
        ("drain", 30),
        (RECAPTURE_CMD, {"dp_sync": True, "capture_timeout": 120.0}),
        ("reopen",),
    ]
    assert report["recaptured"] is True and report["drained"] is True
    assert [e["engine"] for e in report["engines"]] == [0, 1]
    assert report["phases"]["capture_s"] == 3.5
    assert report["phases"]["total_s"] >= report["phases"]["drain_s"] >= 0


def test_without_drain_nothing_is_held():
    mgr = _Mgr()

    _llm(mgr).recapture(drain=False)

    assert [entry[0] for entry in mgr.log] == [RECAPTURE_CMD]


def test_a_refusal_lifts_the_hold_and_raises():
    mgr = _Mgr(fail=RuntimeError("pipeline parallelism cannot recapture"))

    with pytest.raises(RuntimeError, match="cannot recapture"):
        _llm(mgr).recapture()

    assert mgr.log[-1] == ("reopen",)


def test_engines_that_do_not_answer_after_their_watchdogs_are_wedged_and_the_hold_stays():
    mgr = _Mgr(fail=TimeoutError("no reply"))
    engine = _llm(mgr)

    report = engine.recapture()

    assert report["restart_required"] is True and report["recaptured"] is False
    assert engine.recapture_wedged and ("reopen",) not in mgr.log


def test_an_engine_that_is_not_ok_makes_the_report_say_so_and_the_hold_is_lifted():
    failed = {"cmd": RECAPTURE_CMD, "result": {"status": "failed", "error": "boom"}}
    degraded = _ok(1, status="degraded", graphs="failed", error="capture failed")
    mgr = _Mgr(replies=[_ok(0), degraded, failed])

    report = _llm(mgr).recapture()

    assert report["recaptured"] is False
    assert [e["status"] for e in report["engines"]] == ["ok", "degraded", "failed"]
    assert report["engines"][2]["engine"] == 2
    assert report["phases"]["capture_s"] == 3.5, "a failed engine has no time"
    assert mgr.log[-1] == ("reopen",)


def test_a_drain_that_is_refused_runs_no_command():
    class _Refusing(_Mgr):
        @contextlib.contextmanager
        def drained(self, timeout=300.0):
            raise RuntimeError("the engine is held already")
            yield

    mgr = _Refusing()

    with pytest.raises(RuntimeError, match="held already"):
        _llm(mgr).recapture()

    assert mgr.log == []


def test_a_failed_recapture_that_leaves_the_all_reduce_buffers_unequal_cannot_be_retried(
    model_runner, monkeypatch
):
    mismatch = RuntimeError(
        "custom allreduce: ranks recorded different numbers of CUDA graph buffers "
        "during capture (per rank: [2, 2, 1, 2])"
    )
    runner = _runner(model_runner, monkeypatch, fail=mismatch)

    first = model_runner.ModelRunner.recapture_graphs(runner)

    assert first["graphs"] == "failed" and first["restart_required"] is True
    assert runner._recapture_blocked is not None and runner.enforce_eager is False

    # Another attempt can only fail the same way: it is not made.
    runner.fail, before = None, runner.captures
    again = model_runner.ModelRunner.recapture_graphs(runner)

    assert runner.captures == before and again["restart_required"] is True
    assert "different numbers of CUDA graph buffers" in again["graph_error"]


def test_an_engine_whose_runner_cannot_capture_again_refuses_every_later_recapture():
    sched = _idle()
    engine = _engine(sched)
    blocked = _rank(
        graphs="failed",
        graph_error="RuntimeError('custom allreduce: ranks recorded different numbers')",
        restart_required=True,
    )
    runners = _Runners(blocked, blocked)

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "degraded" and result["restart_required"] is True

    again = _Runners(_rank(), _rank())
    out = queue.Queue()
    handler = EngineUtilityHandler(again, out, label="t", scheduler=sched)
    handler.engine, handler.capture_blocked = engine, "unequal buffers"
    reply = handler._handle_recapture({})

    assert "restart" in reply["error"] and reply["refused_before_writing"] is True
    assert again.asked == [], "no runner was asked"


def test_the_engine_class_reports_the_restart_the_blocked_runner_needs_and_refuses_the_next_call():
    blocked = _ok(
        0, status="degraded", graphs="failed", error="unequal", restart_required=True
    )
    mgr = _Mgr(replies=[blocked, blocked])
    engine = _llm(mgr)

    report = engine.recapture()

    assert report["recaptured"] is False and report["restart_required"] is True
    assert report["wedged"] is False, "the engines serve (eagerly): the hold is lifted"
    assert mgr.log[-1] == ("reopen",)
    mgr.log.clear()
    with pytest.raises(RuntimeError, match="restarted"):
        engine.recapture()
    assert mgr.log == [], "nothing was sent"


def test_an_engine_with_requests_in_flight_refuses_and_so_does_the_group():
    busy, _ = _running(2)
    engine = _engine(busy)
    runners = _Runners(_rank(), _rank())
    votes = []
    engine.vote_across_dp = lambda level, timeout: votes.append(level) or level

    reply = _recapture(engine, runners)

    assert reply["result"]["status"] == "refused"
    assert (
        "in flight" in reply["result"]["error"] and "drain" in reply["result"]["error"]
    )
    assert runners.asked == ["recapture_preflight"], "nothing was captured or dropped"
    assert votes == [0], "the refusal is voted, so a peer does not wait in the capture"
