# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`LLMEngine.recapture`: drain, record the CUDA graphs again in place, let the held
requests run. The runner's method, the engine's utility command, the DP vote, the
degraded state and the engine class that drives it."""

import queue
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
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
    RECAPTURE_CMD,
    EngineUtilityHandler,
    kv_change,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams


@pytest.fixture(scope="module")
def model_runner():
    with atom_without_aiter() as load:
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

    def __init__(self, *values, errors=()):
        self.values, self.errors, self.asked = values, dict(errors), []
        self.degraded_with = None

    def utility_rpc(self, method, payload, timeout):
        self.asked.append(method)
        if method == "degrade_graphs":
            self.degraded_with = payload.args[0]
            return [RpcResult(payload.request_id, r, value=None) for r in range(2)]
        return [
            RpcResult(
                payload.request_id, rank, value=value, error=self.errors.get(rank)
            )
            for rank, value in enumerate(self.values)
        ]


def _rank(graphs="captured", graph_error=None, capture=2.7):
    return {"graphs": graphs, "graph_error": graph_error, "capture_s": capture}


def _handler(engine, runners):
    handler = EngineUtilityHandler(
        runners, queue.Queue(), label="test", scheduler=engine.scheduler
    )
    handler.engine = engine
    return handler


def _recapture(engine, runners):
    out = queue.Queue()
    handler = EngineUtilityHandler(
        runners, out, label="test", scheduler=engine.scheduler
    )
    pending = queue.Queue()
    pending.put_nowait((RECAPTURE_CMD, {}))
    handler.process_queue(pending, engine)
    kind, reply = out.get_nowait()
    assert kind == "UTILITY_RESPONSE" and out.empty(), "one answer"
    return reply


# -- the command ---------------------------------------------------------------------


def test_the_command_is_a_kv_change_and_the_runner_methods_are_the_engines_alone():
    assert kv_change(RECAPTURE_CMD, {}) == "kv"
    assert {"recapture_graphs", "degrade_graphs", "graph_status"} <= (
        UTILITY_MANAGED_RUNNER_METHODS
    )


def test_an_engine_whose_ranks_all_recorded_their_graphs_reports_the_slowest():
    sched, _ = _running(2)
    engine = _engine(sched)
    runners = _Runners(_rank(capture=2.7), _rank(capture=3.1))

    reply = _recapture(engine, runners)

    assert runners.asked == ["recapture_graphs"]
    assert reply == {
        "cmd": RECAPTURE_CMD,
        "result": {
            "status": "ok",
            "graphs": "captured",
            "capture_s": 3.1,
            "error": None,
        },
    }
    assert not sched.running, "what was running was preempted, as for any KV change"
    assert not engine._kv_pool_released, "the pool was never released"


def test_a_rank_whose_graphs_could_not_be_recorded_degrades_the_whole_engine():
    sched, _ = _running(1)
    engine = _engine(sched)
    runners = _Runners(
        _rank(), _rank(graphs="failed", graph_error="RuntimeError('oom')")
    )

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "degraded" and result["graphs"] == "failed"
    assert "oom" in result["error"]
    # The rank whose capture worked drops its graphs too: the engine runs alike.
    assert runners.asked == ["recapture_graphs", "degrade_graphs"]
    assert "oom" in runners.degraded_with


def test_the_engines_vote_once_whatever_happened_here():
    votes = []
    for runners in (
        _Runners(_rank(), _rank()),
        _Runners(_rank(), _rank(graph_error="oom", graphs="failed")),
        _Runners(None, None, errors={0: "boom", 1: "boom"}),
    ):
        sched, _ = _running(1)
        engine = _engine(sched)
        engine.agree_across_dp = lambda ok, votes=votes: votes.append(ok) or ok

        _recapture(engine, runners)

    assert votes == [True, False, False], "a peer waits for every engine's vote"


def test_a_peer_that_failed_makes_this_engine_degrade_with_it():
    sched, _ = _running(1)
    engine = _engine(sched)
    runners = _Runners(_rank(), _rank())
    engine.agree_across_dp = lambda ok: False  # another DP engine could not record

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "degraded" and result["graphs"] == "failed"
    assert "peer engine" in result["error"]
    assert runners.asked == ["recapture_graphs", "degrade_graphs"]
    assert runners.degraded_with == result["error"]


def test_a_runner_that_raised_is_reported_and_the_others_are_degraded_too():
    sched, _ = _running(1)
    engine = _engine(sched)
    runners = _Runners(_rank(), None, errors={1: "TP rank 1 exploded"})

    result = _recapture(engine, runners)["result"]

    assert result["status"] == "failed" and "exploded" in result["error"]
    assert runners.asked == ["recapture_graphs", "degrade_graphs"]


def test_the_engine_remembers_it_is_degraded_for_the_metrics_and_clears_it_on_success():
    sched, _ = _running(1)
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


def test_dp_engines_agree_on_the_minimum_of_their_verdicts(monkeypatch):
    engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
    engine.label, engine.dp_group = "t", object()
    seen = []
    verdict = {"peer": 1}

    def all_reduce(tensor, op, group):
        seen.append((op, group))
        tensor.fill_(min(int(tensor.item()), verdict["peer"]))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert engine.agree_across_dp(True) is True
    verdict["peer"] = 0
    assert engine.agree_across_dp(True) is False, "a peer failed"
    verdict["peer"] = 1
    assert engine.agree_across_dp(False) is False, "this engine failed"
    assert seen[0] == (torch.distributed.ReduceOp.MIN, engine.dp_group)

    def broken(tensor, op, group):
        raise RuntimeError("peer gone")

    monkeypatch.setattr(torch.distributed, "all_reduce", broken)
    assert engine.agree_across_dp(True) is False


def test_a_lone_engine_agrees_with_itself():
    engine = EngineCore.__new__(EngineCore)

    assert engine.agree_across_dp(True) is True
    assert engine.agree_across_dp(False) is False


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


def _runner(monkeypatch, *, enforce_eager=False, fail=None):
    """What `ModelRunner.recapture_graphs` reads, and what a capture does to it."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = SimpleNamespace(
        rank_name="r0",
        label="r0",
        enforce_eager=enforce_eager,
        graphs_failed=None,
        req_graph=_Buckets(1, 2),
        drafter=None,
        fail=fail,
        captures=0,
    )

    def capture():
        if runner.fail is not None:
            raise runner.fail
        runner.captures += 1
        runner.req_graph = _Buckets(1, 2)

    runner.capture_cudagraph = capture
    return runner


def test_the_runner_drops_its_graphs_and_records_them_again(model_runner, monkeypatch):
    runner = _runner(monkeypatch)
    old = runner.req_graph

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "captured" and report["graph_error"] is None
    assert runner.captures == 1 and runner.req_graph is not old
    assert not list(old.keys()), "the old recordings were dropped"
    assert report["capture_s"] >= 0


def test_a_runner_started_eager_has_no_graphs_to_record(model_runner, monkeypatch):
    runner = _runner(monkeypatch, enforce_eager=True)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["graphs"] == "eager" and runner.captures == 0


def test_a_failed_capture_degrades_the_runner_and_a_later_call_records_them_again(
    model_runner, monkeypatch
):
    runner = _runner(monkeypatch, fail=RuntimeError("capture faulted"))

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
    runner = _runner(monkeypatch)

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

    def pause_generation(self, mode, timeout):
        self.log.append(("pause", mode, timeout))
        return "p1"

    def resume_generation(self, pause_id, timeout=300.0):
        self.log.append(("resume", pause_id))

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
    return engine


def test_recapture_drains_runs_the_command_in_one_dp_round_and_lifts_its_hold():
    mgr = _Mgr()

    report = _llm(mgr).recapture(drain=True, timeout=30)

    assert mgr.log == [
        ("pause", "wait", 30),
        (RECAPTURE_CMD, {"dp_sync": True}),
        ("resume", "p1"),
    ]
    assert report["recaptured"] is True and report["drained"] is True
    assert [e["engine"] for e in report["engines"]] == [0, 1]
    assert report["phases"]["capture_s"] == 3.5
    assert report["phases"]["total_s"] >= report["phases"]["drain_s"] >= 0


def test_without_drain_nothing_is_held():
    mgr = _Mgr()

    _llm(mgr).recapture(drain=False)

    assert [entry[0] for entry in mgr.log] == [RECAPTURE_CMD]


@pytest.mark.parametrize(
    "fail",
    [RuntimeError("pipeline parallelism cannot recapture"), TimeoutError("no reply")],
)
def test_a_refusal_or_a_missed_deadline_lifts_the_hold_and_raises(fail):
    mgr = _Mgr(fail=fail)

    with pytest.raises(type(fail)):
        _llm(mgr).recapture()

    assert mgr.log[-1] == ("resume", "p1")


def test_an_engine_that_is_not_ok_makes_the_report_say_so_and_the_hold_is_lifted():
    failed = {"cmd": RECAPTURE_CMD, "result": {"status": "failed", "error": "boom"}}
    degraded = _ok(1, status="degraded", graphs="failed", error="capture failed")
    mgr = _Mgr(replies=[_ok(0), degraded, failed])

    report = _llm(mgr).recapture()

    assert report["recaptured"] is False
    assert [e["status"] for e in report["engines"]] == ["ok", "degraded", "failed"]
    assert report["engines"][2]["engine"] == 2
    assert report["phases"]["capture_s"] == 3.5, "a failed engine has no time"
    assert mgr.log[-1] == ("resume", "p1")


def test_a_drain_that_is_refused_runs_no_command():
    class _Refusing(_Mgr):
        def pause_generation(self, mode, timeout):
            raise RuntimeError("the engine is held already")

    mgr = _Refusing()

    with pytest.raises(RuntimeError, match="held already"):
        _llm(mgr).recapture()

    assert mgr.log == []
