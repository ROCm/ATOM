# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`LLMEngine.recapture`: drain, record the CUDA graphs again in place, let the held
requests run. The runner's method, the engine's utility command, the engine's state and
the engine class that drives it."""

import contextlib
import queue
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.llm_engine import LLMEngine
from atom.model_engine.collective_rpc import UTILITY_MANAGED_RUNNER_METHODS, RpcResult
from atom.model_engine.engine_utility import (
    DEFAULT_CAPTURE_TIMEOUT_S,
    RECAPTURE_CMD,
    EngineUtilityHandler,
)
from atom.model_engine.scheduler import Scheduler


@pytest.fixture(scope="module")
def model_runner():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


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
    engine.has_pending_kv_work = lambda: False
    return engine


class _Runners:
    """The runner side of one engine: what `utility_rpc` is asked, and its replies."""

    def __init__(self, *values, stuck=()):
        self.values, self.stuck, self.asked, self.payloads = values, set(stuck), [], []
        self.timeouts = {}

    def utility_rpc(self, method, payload, timeout):
        self.asked.append(method)
        self.payloads.append(payload)
        self.timeouts[method] = timeout
        return [
            RpcResult(
                payload.request_id,
                rank,
                value=None if rank in self.stuck else value,
                error=(
                    f"timed out waiting for {method!r} on TP rank {rank}"
                    if rank in self.stuck
                    else None
                ),
                timed_out=rank in self.stuck,
            )
            for rank, value in enumerate(self.values)
        ]


def _rank(status="ok", error=None, capture=2.7, graphs=None):
    return {
        "status": status,
        "graphs": graphs or ("captured" if status == "ok" else "failed"),
        "capture_s": capture,
        "error": error,
    }


def _handler(engine, runners, out=None):
    handler = EngineUtilityHandler(
        runners, out or queue.Queue(), label="test", scheduler=engine.scheduler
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


def test_the_runner_method_is_the_engines_alone():
    assert "recapture_graphs" in UTILITY_MANAGED_RUNNER_METHODS


def test_an_engine_whose_ranks_all_recorded_their_graphs_reports_the_slowest():
    engine = _engine(_idle())
    runners = _Runners(_rank(capture=2.7), _rank(capture=3.1))

    reply = _recapture(engine, runners)

    assert runners.asked == ["recapture_graphs"], "the votes are the runners' own"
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


def test_the_capture_has_one_timeout_that_is_the_watchdog():
    runners = _Runners(_rank(), _rank())

    _recapture(_engine(_idle()), runners, capture_timeout=45)

    assert runners.timeouts["recapture_graphs"] == 45
    # Without one in the request, the default.
    runners = _Runners(_rank(), _rank())
    _recapture(_engine(_idle()), runners)
    assert runners.timeouts["recapture_graphs"] == DEFAULT_CAPTURE_TIMEOUT_S


def test_the_prefix_index_is_dropped_after_a_capture_and_not_after_a_refusal(
    monkeypatch,
):
    # The capture may have zeroed the KV pool the index says is cached.
    sched = _idle()
    cleared = []
    monkeypatch.setattr(sched.block_manager, "clear_cache", lambda: cleared.append(1))

    _recapture(_engine(sched), _Runners(_rank(), _rank()))
    assert cleared == [1]

    reply = _recapture(
        _engine(sched), _Runners(_rank(), _rank("refused", "0.10 GiB free"))
    )
    assert "refused: 0.10 GiB free" in reply["error"]
    assert cleared == [1], "nothing ran: nothing to forget"


def test_a_rank_that_cannot_capture_refuses_before_anything_is_dropped():
    engine = _engine(_idle())
    handler = _handler(engine, _Runners(_rank(), _rank("refused", "0.10 GiB free")))

    reply = handler._handle_recapture({})

    assert reply["error"] == "refused: 0.10 GiB free"
    assert reply["refused_before_writing"] is True
    assert handler.graphs_fault is None, "nothing changed"


def test_a_rank_whose_graphs_could_not_be_recorded_fails_the_whole_engine():
    # The ranks voted: the one whose capture worked dropped its graphs too.
    engine = _engine(_idle())
    runners = _Runners(
        _rank("failed", "a peer rank failed during the capture"),
        _rank("failed", "RuntimeError('oom')"),
    )
    handler = _handler(engine, runners)

    result = handler._handle_recapture({})["result"]

    assert result["status"] == "failed" and result["graphs"] == "failed"
    assert "oom" in result["error"] and "peer rank failed" in result["error"]
    assert result["restart_required"] is False
    assert handler.graphs_fault[0] == "failed"
    assert handler.collect_metrics()["graphs_fault"] == "failed"


def test_the_engine_remembers_it_serves_eagerly_and_clears_it_on_success():
    engine = _engine(_idle())
    handler = _handler(engine, _Runners(_rank("failed", "oom")))

    handler._handle_recapture({})
    assert "oom" in handler.graphs_fault[1]

    # A later recapture is tried again: a failed capture is not a reason to restart.
    handler.runner_mgr = _Runners(_rank())
    handler._handle_recapture({})
    assert handler.graphs_fault is None
    assert handler.collect_metrics()["graphs_fault"] == ""


# -- the watchdog: a capture that never ends -------------------------------------------


def test_a_rank_that_does_not_answer_in_time_wedges_the_engine_and_says_so_at_once():
    out = queue.Queue()
    handler = _handler(_engine(_idle()), _Runners(_rank(), _rank(), stuck={1}), out)

    result = handler._handle_recapture({"capture_timeout": 5})["result"]

    assert result["status"] == "wedged" and result["restart_required"] is True
    assert "timed out" in result["error"]
    assert handler.graphs_fault == ("wedged", result["error"])
    # Not left to the next metrics interval: /health reads it now.
    kinds = [out.get_nowait()[0] for _ in range(out.qsize())]
    assert kinds == ["UTILITY_RESPONSE", "METRICS"]
    assert handler.collect_metrics()["graphs_fault"] == "wedged"


def test_a_rank_whose_vote_timed_out_wedges_the_engine():
    handler = _handler(_engine(_idle()), _Runners(_rank("wedged", "vote"), _rank()))

    result = handler._handle_recapture({})["result"]

    assert result["status"] == "wedged" and handler.graphs_fault[0] == "wedged"


def test_an_engine_that_needs_a_restart_refuses_every_later_recapture():
    for fault in (("wedged", "engine 0: timed out"), ("blocked", "unequal buffers")):
        runners = _Runners(_rank(), _rank())
        handler = _handler(_engine(_idle()), runners)
        handler.graphs_fault = fault

        reply = handler._handle_recapture({})

        assert "restart required" in reply["error"] and fault[1] in reply["error"]
        assert runners.asked == [], "no runner was asked"


def test_a_failure_that_leaves_the_all_reduce_buffers_unequal_cannot_be_retried():
    mismatch = (
        "RuntimeError('custom allreduce: ranks recorded different numbers of CUDA "
        "graph buffers during capture (per rank: [2, 2, 1, 2])')"
    )
    handler = _handler(_engine(_idle()), _Runners(_rank("failed", mismatch), _rank()))

    result = handler._handle_recapture({})["result"]

    assert result["status"] == "failed" and result["restart_required"] is True
    assert handler.graphs_fault[0] == "blocked"
    # The engine serves eagerly: the next call is refused, not attempted.
    handler.runner_mgr = _Runners(_rank())
    assert "restart required" in handler._handle_recapture({})["error"]
    assert handler.runner_mgr.asked == []


# -- the runner ----------------------------------------------------------------------


class _Buckets:
    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()


class _World:
    """The ranks of a recapture, from one of them: ``agree`` is every `group_agree` of
    this rank (what it passed), ``peers_ok`` what the others pass."""

    def __init__(self, peers_ok=True):
        self.peers_ok, self.agree = peers_ok, []
        self.group = object()

    def group_agree(self, ok, group):
        assert group is self.group, "the votes are on the world's CPU group"
        self.agree.append(ok)
        return ok and self.peers_ok


def _runner(
    model_runner,
    monkeypatch,
    *,
    enforce_eager=False,
    fail=None,
    not_ready=None,
    world=None,
):
    """What `ModelRunner.recapture_graphs` reads, and what a capture does to it. Without
    ``world`` it is the only rank: nobody to vote with."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    group = None if world is None else world.group
    monkeypatch.setattr(
        model_runner,
        "get_world_group",
        lambda: SimpleNamespace(world_size=1 if world is None else 2, cpu_group=group),
    )
    if world is not None:
        monkeypatch.setattr(model_runner, "group_agree", world.group_agree)
    runner = SimpleNamespace(
        rank_name="r0",
        enforce_eager=enforce_eager,
        graphs_failed=None,
        capture_failure=None,
        capture_group=None,
        req_graph=_Buckets(1, 2),
        fail=fail,
        not_ready=not_ready,
        captures=0,
        released=0,
        groups_seen=[],
    )
    release = SimpleNamespace(
        release_cudagraphs=lambda r: setattr(r, "released", r.released + 1)
    )
    monkeypatch.setitem(sys.modules, "atom.rollout.memory_manager", release)

    def check():
        if runner.not_ready is not None:
            raise RuntimeError(runner.not_ready)

    def capture():
        runner.groups_seen.append(runner.capture_group)
        if runner.fail is not None:
            raise runner.fail
        runner.captures += 1
        runner.req_graph = _Buckets(1, 2)

    runner._check_can_recapture = check
    runner.capture_cudagraph = capture
    return runner


def test_the_runner_drops_its_graphs_and_records_them_again(model_runner, monkeypatch):
    runner = _runner(model_runner, monkeypatch)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "ok" and report["graphs"] == "captured"
    assert report["error"] is None and report["capture_s"] >= 0
    assert runner.captures == 1 and runner.released == 1


def test_the_ranks_vote_on_the_world_group_during_a_recapture_only(
    model_runner, monkeypatch
):
    world = _World()
    runner = _runner(model_runner, monkeypatch, world=world)

    model_runner.ModelRunner.recapture_graphs(runner)

    assert runner.groups_seen == [world.group], "the capture finds the group to vote on"
    assert runner.capture_group is None, "and the boot capture's path is back after it"
    assert world.agree == [True], "the first vote is the preflight"


def test_a_runner_started_eager_has_no_graphs_to_record(model_runner, monkeypatch):
    runner = _runner(model_runner, monkeypatch, enforce_eager=True)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "ok" and report["graphs"] == "eager"
    assert runner.captures == 0 and runner.released == 0


def test_a_rank_that_cannot_capture_is_refused_with_its_graphs_untouched(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch, not_ready="0.10 GiB free")

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "refused" and "0.10 GiB free" in report["error"]
    assert report["graphs"] == "unchanged"
    assert runner.captures == 0 and runner.released == 0
    assert runner.graphs_failed is None and runner.req_graph is not None


def test_a_peer_that_cannot_capture_refuses_this_rank_too(model_runner, monkeypatch):
    world = _World(peers_ok=False)
    runner = _runner(model_runner, monkeypatch, world=world)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "refused" and "a peer rank" in report["error"]
    assert (
        runner.captures == 0 and runner.released == 0 and runner.graphs_failed is None
    )


def test_a_failed_capture_degrades_the_runner_and_a_later_call_records_them_again(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture faulted"))

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and report["graphs"] == "failed"
    assert "capture faulted" in report["error"]
    assert runner.graphs_failed == report["error"] and runner.enforce_eager is False
    assert runner.released == 2, "dropped, and again: no half-recorded set is left"
    assert runner.req_graph is None, "no recording is left to replay"
    assert model_runner.ModelRunner.graphs_off.fget(runner)

    # The next trigger records them again: the eager state is lifted.
    runner.fail = None
    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "ok" and report["graphs"] == "captured"
    assert runner.graphs_failed is None
    assert not model_runner.ModelRunner.graphs_off.fget(runner)


def test_a_rank_keeps_its_exception_for_the_vote_only_while_a_recapture_votes(
    model_runner,
):
    runner = SimpleNamespace(capture_group=object(), capture_failure=None)
    note = model_runner.ModelRunner.note_capture_failure
    boom = RuntimeError("boom")

    try:
        raise boom
    except RuntimeError as exc:
        note(runner, exc)
    assert runner.capture_failure is boom, "kept, to be told at the next vote"

    runner.capture_group = None  # the boot capture
    with pytest.raises(RuntimeError, match="boom") as raised:
        try:
            raise boom
        except RuntimeError as exc:
            note(runner, exc)
    assert raised.value is boom, "the exception propagates as it always did"


def _prefill_runner(model_runner, monkeypatch, *, group, fail_build=None, agree=None):
    """What `_record_prefill_req_graphs` reads: one request bucket, whose step is built
    and run by the fakes below."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    if agree is not None:
        monkeypatch.setattr(model_runner, "group_agree", agree)
    runner = SimpleNamespace(
        rank=1,
        capture_group=group,
        capture_failure=None,
        attn_metadata_builder=SimpleNamespace(
            prefill_req_graph_sizes=[2], build_for_req_graph_capture=object()
        ),
        config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1)),
        running_tokens_per_dp_rank=SimpleNamespace(fill=lambda n: None),
        ran=[],
    )

    def build(builder, *args):
        if fail_build is not None:
            raise fail_build
        return None, SimpleNamespace(scheduled_tokens=3)

    runner._build_capture = build
    runner._run_capture_prefill = lambda a, c, mode: runner.ran.append(mode)
    runner.note_capture_failure = types.MethodType(
        model_runner.ModelRunner.note_capture_failure, runner
    )
    return runner


def test_the_boot_capture_votes_nowhere_and_raises_what_it_always_raised(
    model_runner, monkeypatch
):
    def no_vote(*a, **k):
        raise AssertionError("the boot capture runs no collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", no_vote)
    runner = _prefill_runner(
        model_runner, monkeypatch, group=None, agree=no_vote, fail_build=KeyError("x")
    )

    with pytest.raises(KeyError, match="x"):
        model_runner.ModelRunner._record_prefill_req_graphs(runner)
    assert runner.ran == [] and runner.capture_failure is None

    runner = _prefill_runner(model_runner, monkeypatch, group=None, agree=no_vote)
    model_runner.ModelRunner._record_prefill_req_graphs(runner)
    assert runner.ran == [None, "record_req"], "the same steps, in the same order"


def test_a_recapture_stops_every_rank_at_the_vote_before_a_warmup(
    model_runner, monkeypatch
):
    world = _World()
    runner = _prefill_runner(
        model_runner,
        monkeypatch,
        group=world.group,
        agree=world.group_agree,
        fail_build=KeyError("x"),
    )

    model_runner.ModelRunner._record_prefill_req_graphs(runner)  # not raised

    assert runner.ran == [] and isinstance(runner.capture_failure, KeyError)
    assert world.agree == [False], "told to the others at the vote before the warmup"

    world = _World(peers_ok=False)  # the failure is a peer's
    runner = _prefill_runner(
        model_runner, monkeypatch, group=world.group, agree=world.group_agree
    )

    model_runner.ModelRunner._record_prefill_req_graphs(runner)

    assert runner.ran == [], "this rank stops with its peers, nothing run"
    assert world.agree == [True] and runner.capture_failure is None


def _drafter(model_runner, group):
    runner = SimpleNamespace(
        rank=1, capture_sizes=[1], capture_group=group, capture_failure=None
    )
    runner.note_capture_failure = types.MethodType(
        model_runner.ModelRunner.note_capture_failure, runner
    )
    warmed = []
    pass_ = SimpleNamespace(warmup=warmed.append)
    return SimpleNamespace(runner=runner, draft_graphs=[pass_]), warmed


def _no_context(bs):
    raise KeyError("no context")


def test_the_draft_warmup_votes_only_during_a_recapture(model_runner, monkeypatch):
    drafter = pytest.importorskip(
        "atom.spec_decode.drafter", exc_type=ImportError, reason="needs aiter"
    )

    def no_vote(*a, **k):
        raise AssertionError("the boot capture runs no collective")

    monkeypatch.setattr(drafter, "group_agree", no_vote)
    boot, warmed = _drafter(model_runner, None)
    with pytest.raises(KeyError, match="no context"):
        drafter.Drafter._warmup_draft_graphs(boot, _no_context, None)
    assert warmed == [] and boot.runner.capture_failure is None

    world = _World()
    monkeypatch.setattr(drafter, "group_agree", world.group_agree)
    recapture, warmed = _drafter(model_runner, world.group)
    drafter.Drafter._warmup_draft_graphs(recapture, _no_context, None)  # not raised
    assert warmed == [] and isinstance(recapture.runner.capture_failure, KeyError)
    assert world.agree == [
        False
    ], "told to the others before the warmup runs collectives"


# -- the engine class ------------------------------------------------------------------


class _Mgr:
    """CoreManager as `recapture` drives it, recording the order."""

    def __init__(self, replies=None, fail=None, faults=()):
        self.log = []
        self.replies = replies if replies is not None else [_ok(0), _ok(1)]
        self.fail = fail
        self.latest_metrics = {
            i: {"enabled": True, "graphs_fault": f} for i, f in enumerate(faults)
        }

    @contextlib.contextmanager
    def drained(self, timeout=300.0):
        self.log.append(("drain", timeout))
        try:
            yield
        finally:
            self.log.append(("reopen",))

    def broadcast_utility_command_sync(self, cmd, timeout=300.0, **kwargs):
        self.log.append((cmd, timeout, kwargs))
        if self.fail:
            raise self.fail
        return self.replies


def _ok(i, **extra):
    result = {
        "status": "ok",
        "graphs": "captured",
        "capture_s": 2.5 + i,
        "error": None,
        "restart_required": False,
    }
    return {"cmd": RECAPTURE_CMD, "result": {**result, **extra}}


def _llm(mgr):
    engine = LLMEngine.__new__(LLMEngine)
    engine.core_mgr = mgr
    return engine


def test_recapture_drains_runs_the_command_in_one_dp_round_and_lifts_its_hold():
    mgr = _Mgr()

    report = _llm(mgr).recapture(timeout=30, capture_timeout=50)

    assert mgr.log == [
        ("drain", 30),
        (RECAPTURE_CMD, 100, {"dp_sync": True, "capture_timeout": 50}),
        ("reopen",),
    ], "the command may take twice the capture's watchdog: the rest is derived"
    assert report["recaptured"] is True and report["restart_required"] is False
    assert [e["engine"] for e in report["engines"]] == [0, 1]
    assert report["phases"]["capture_s"] == 3.5
    assert report["phases"]["total_s"] >= report["phases"]["drain_s"] >= 0


def test_a_refusal_lifts_the_hold_and_raises():
    mgr = _Mgr(fail=RuntimeError("0.10 GiB free"))

    with pytest.raises(RuntimeError, match="0.10 GiB free"):
        _llm(mgr).recapture()

    assert mgr.log[-1] == ("reopen",)


def test_a_drain_that_is_refused_runs_no_command():
    class _Refusing(_Mgr):
        @contextlib.contextmanager
        def drained(self, timeout=300.0):
            raise RuntimeError("cannot drain: the engine is a pipeline stage")
            yield

    mgr = _Refusing()

    with pytest.raises(RuntimeError, match="pipeline stage"):
        _llm(mgr).recapture()

    assert mgr.log == []


def test_engines_that_do_not_answer_after_their_watchdogs_leave_the_hold_in_place():
    mgr = _Mgr(fail=TimeoutError("no reply"))

    with pytest.raises(RuntimeError, match="restart required"):
        _llm(mgr).recapture()

    assert ("reopen",) not in mgr.log


def test_a_wedged_engine_keeps_the_hold_and_the_report_says_restart():
    wedged = _ok(
        1, status="wedged", graphs="failed", error="stuck", restart_required=True
    )
    mgr = _Mgr(replies=[_ok(0), wedged])

    engine = _llm(mgr)  # keeps the scope it holds open

    report = engine.recapture()

    assert report["recaptured"] is False and report["restart_required"] is True
    assert ("reopen",) not in mgr.log, "the engines are stuck: admission stays closed"


def test_an_engine_that_is_not_ok_makes_the_report_say_so_and_the_hold_is_lifted():
    failed = _ok(1, status="failed", graphs="failed", error="capture failed")
    mgr = _Mgr(replies=[_ok(0), failed])

    report = _llm(mgr).recapture()

    assert report["recaptured"] is False and report["restart_required"] is False
    assert [e["status"] for e in report["engines"]] == ["ok", "failed"]
    assert mgr.log[-1] == ("reopen",)


@pytest.mark.parametrize("fault", ["wedged", "blocked"])
def test_an_engine_that_needs_a_restart_refuses_the_next_call_before_sending_anything(
    fault,
):
    mgr = _Mgr(faults=["", fault])

    with pytest.raises(RuntimeError, match="restart required"):
        _llm(mgr).recapture()

    assert mgr.log == [], "no drain, no command: nothing is left held"


def test_an_engine_that_serves_eagerly_is_tried_again():
    mgr = _Mgr(faults=["failed", "failed"])

    assert _llm(mgr).recapture()["recaptured"] is True
