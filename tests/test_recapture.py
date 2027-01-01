# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`LLMEngine.recapture`: drain, record the CUDA graphs again in place, let the held
requests run. The runner's method, the engine's utility command, the engine's state and
the engine class that drives it."""

import contextlib
import queue
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine import recapture as recapture_mod
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.llm_engine import LLMEngine
from atom.model_engine.collective_rpc import UTILITY_MANAGED_RUNNER_METHODS, RpcResult
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.recapture import DEFAULT_CAPTURE_TIMEOUT_S, RECAPTURE_CMD
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils.h2d import PublicationOwner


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
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False
    engine._generation_paused = False
    engine.dp_group = None
    engine.has_pending_kv_work = lambda: False
    return engine


class _Runners:
    """The runner side of one engine: what `utility_rpc` is asked, and its replies."""

    def __init__(self, *values, stuck=(), errors=None):
        """*stuck*: ranks that give no answer; *errors*: ranks that answer with an error."""
        self.values, self.stuck, self.asked, self.payloads = values, set(stuck), [], []
        self.errors, self.timeouts = errors or {}, {}

    def utility_rpc(self, method, payload, timeout):
        self.asked.append(method)
        self.payloads.append(payload)
        self.timeouts[method] = timeout
        blocked = (
            payload.args[0] if method == "recapture_graphs" and payload.args else None
        )
        results = []
        for rank, value in enumerate(self.values):
            if blocked:  # the ranks vote the engine's reason: every rank refuses
                value = _rank("refused", blocked)
            if rank in self.stuck:
                results.append(
                    RpcResult(
                        payload.request_id,
                        rank,
                        error=f"timed out waiting for {method!r} on TP rank {rank}",
                        unanswered=True,
                    )
                )
            elif rank in self.errors:
                results.append(
                    RpcResult(payload.request_id, rank, error=self.errors[rank])
                )
            else:
                results.append(RpcResult(payload.request_id, rank, value=value))
        return results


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


def test_the_ranks_watchdog_is_what_is_left_of_the_commands_timeout():
    # As for every command: what its sender gave the engine (`timeout`, `deadline`).
    runners = _Runners(_rank(), _rank())

    _recapture(_engine(_idle()), runners, timeout=45)

    assert runners.timeouts["recapture_graphs"] == 45
    # Without one in the command, the default.
    runners = _Runners(_rank(), _rank())
    _recapture(_engine(_idle()), runners)
    assert runners.timeouts["recapture_graphs"] == DEFAULT_CAPTURE_TIMEOUT_S


def test_ranks_the_call_was_never_sent_to_changed_nothing():
    # No time left for the call (`refused_before_writing`): not a failed capture.
    class _NeverSent:
        def utility_rpc(self, method, payload, timeout):
            return [
                RpcResult(
                    payload.request_id,
                    rank,
                    error="no time left to send it",
                    refused_before_writing=True,
                )
                for rank in range(2)
            ]

    engine = _engine(_idle())
    dropped = []
    engine.scheduler.block_manager.clear_cache = lambda: dropped.append(1)

    reply = _recapture(engine, _NeverSent())

    assert reply["result"]["status"] == "refused"
    assert (
        "no time left" in reply["result"]["error"] and dropped == []
    ), "the index is kept"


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
    assert reply["result"]["status"] == "refused"
    assert "0.10 GiB free" in reply["result"]["error"]
    assert cleared == [1], "nothing ran: nothing to forget"


def test_a_rank_that_cannot_capture_refuses_before_anything_is_dropped():
    engine = _engine(_idle())
    handler = _handler(engine, _Runners(_rank(), _rank("refused", "0.10 GiB free")))

    reply = handler._handle_recapture({})

    assert reply["result"]["status"] == "refused"
    assert reply["result"]["error"] == "0.10 GiB free"
    assert reply["result"]["graphs"] == "unchanged"
    assert reply["result"]["restart_required"] is False
    assert handler._recapture.fault is None, "nothing changed"


def test_the_kv_transfers_in_flight_end_before_the_capture_writes():
    """A DP rank may have started a save after it answered `drained`."""
    engine, runners, rounds = _engine(_idle()), _Runners(_rank()), [2]

    def advance(dispatch_new):
        assert not dispatch_new and not runners.asked
        rounds[0] -= 1

    engine.has_pending_kv_work = lambda: rounds[0] > 0
    engine._advance_idle_kv_transfer = advance
    handler = _handler(engine, runners)
    assert handler._handle_recapture({})["result"]["status"] == "ok"
    assert rounds == [0] and runners.asked == ["recapture_graphs"]
    # One that never reports back: the engine votes no, and nothing is written.
    runners.asked.clear()
    rounds[0] = 1 << 30
    result = handler._handle_recapture({"deadline": time.time() + 1})["result"]
    assert result["status"] == "refused" and "still in flight" in result["error"]
    assert 0 < runners.timeouts["recapture_graphs"] <= 0.5  # the wait came out of it
    # Its peers are in the capture's first vote meanwhile: time is left to vote no.
    waits = []
    engine.finish_kv_transfers = lambda by: waits.append(by - time.monotonic())
    for args in ({}, {"timeout": 10}):
        handler._handle_recapture(args)
    assert 29 < waits[0] <= 30 and 4 < waits[1] <= 5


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
    assert handler._recapture.fault[0] == "failed"
    assert handler.collect_metrics()["graphs_fault"] == "failed"


def test_the_engine_remembers_it_serves_eagerly_and_clears_it_on_success():
    engine = _engine(_idle())
    handler = _handler(engine, _Runners(_rank("failed", "oom")))

    handler._handle_recapture({})
    assert "oom" in handler._recapture.fault[1]

    # A later recapture is tried again: a failed capture is not a reason to restart.
    handler.runner_mgr = _Runners(_rank())
    handler._handle_recapture({})
    assert handler._recapture.fault is None
    assert handler.collect_metrics()["graphs_fault"] == ""


# -- the watchdog: a capture that never ends -------------------------------------------


def test_a_rank_that_does_not_answer_in_time_wedges_the_engine_and_says_so_at_once():
    out = queue.Queue()
    handler = _handler(_engine(_idle()), _Runners(_rank(), _rank(), stuck={1}), out)

    result = handler._handle_recapture({"timeout": 5})["result"]

    assert result["status"] == "wedged" and result["restart_required"] is True
    assert "timed out" in result["error"]
    assert handler._recapture.fault == ("wedged", result["error"])
    # Not left to the next metrics interval: /health reads it now.
    kinds = [out.get_nowait()[0] for _ in range(out.qsize())]
    assert kinds == ["UTILITY_RESPONSE", "METRICS"]
    assert handler.collect_metrics()["graphs_fault"] == "wedged"


def test_an_unverified_rpc_error_reply_wedges_the_engine():
    # A non-ok RpcResult (escaping cleanup or undecodable reply) does not prove the
    # rank completed cleanup safely, so the engine must require a restart.
    handler = _handler(
        _engine(_idle()), _Runners(_rank(), None, errors={1: "TP rank 1 exploded"})
    )

    result = handler._handle_recapture({})["result"]

    assert result["status"] == "wedged" and "exploded" in result["error"]
    assert result["restart_required"] is True
    assert handler._recapture.fault[0] == "wedged"


def test_a_runner_rpc_that_raised_got_no_answer_and_wedges_the_engine():
    class _Broken:
        def utility_rpc(self, *a, **k):
            raise OSError("the pipe is gone")

    handler = _handler(_engine(_idle()), _Broken())

    result = handler._handle_recapture({})["result"]

    assert result["status"] == "wedged" and "pipe" in result["error"]


def test_an_engine_that_needs_a_restart_has_every_rank_refuse_the_next_recapture():
    fault = ("wedged", "engine 0: timed out")
    runners = _Runners(_rank(), _rank())
    handler = _handler(_engine(_idle()), runners)
    handler._recapture.fault = fault

    reply = handler._handle_recapture({})

    assert reply["result"]["status"] == "refused"
    assert (
        "restart required" in reply["result"]["error"]
        and fault[1] in reply["result"]["error"]
    )
    # Not refused here alone: the ranks vote it with the others (a peer waits for them).
    assert runners.asked == ["recapture_graphs"]
    assert runners.payloads[0].args == (f"restart required: {fault[1]}",)


def test_direct_recapture_without_drain_or_dp_sync_refuses_before_dropping():
    sched = _idle()
    sched.running = [object()]
    runners = _Runners(_rank(), _rank())
    reply = _recapture(_engine(sched), runners)
    assert reply["result"]["status"] == "refused"
    assert "not drained" in reply["result"]["error"]

    eng = _engine(_idle())
    eng.dp_group = object()
    runners2 = _Runners(_rank(), _rank())
    reply2 = _recapture(eng, runners2)
    assert reply2["result"]["status"] == "refused"
    assert "dp_sync=True" in reply2["result"]["error"]
    assert runners2.asked == [], "unsynced DP must refuse locally before any runner RPC"


def test_the_kv_held_waiting_requests_own_is_given_back_before_the_ranks_capture():
    sched = _idle()
    released = []
    sched.release_held_kv = lambda: released.append(1) or 1
    runners = _Runners(_rank(), _rank())

    _recapture(_engine(sched), runners)

    assert released == [1] and runners.payloads[0].args == (None,)


def test_a_request_whose_blocks_cannot_be_given_back_refuses_the_capture_on_every_rank():
    sched = _idle()

    def pinned():
        raise RuntimeError("cannot release the KV of 1 waiting request(s)")

    sched.release_held_kv = pinned
    runners = _Runners(_rank(), _rank())

    reply = _recapture(_engine(sched), runners)

    assert reply["result"]["status"] == "refused"
    assert "cannot release the KV" in reply["result"]["error"]
    assert runners.payloads[0].args[0].startswith("cannot release the KV")
    assert runners.asked == ["recapture_graphs"], "the ranks vote the refusal"


def test_whatever_keeps_the_engine_from_capturing_is_told_to_its_ranks_not_answered():
    # Not only a RuntimeError: an engine that answered here would leave the ranks of
    # the other engines waiting for its ranks in their first vote.
    sched = _idle()

    def broken():
        raise AssertionError("the selected waiting KV owner became pinned")

    sched.release_held_kv = broken
    runners = _Runners(_rank(), _rank())

    reply = _recapture(_engine(sched), runners)

    assert reply["result"]["status"] == "refused"
    assert "became pinned" in reply["result"]["error"]
    assert runners.asked == ["recapture_graphs"], "the ranks vote the refusal"
    assert "became pinned" in runners.payloads[0].args[0]


def test_a_failed_recapture_is_always_retryable_even_when_error_is_none():
    handler = _handler(_engine(_idle()), _Runners(_rank("failed", None)))
    result = handler._handle_recapture({})["result"]
    assert result["status"] == "failed" and result["restart_required"] is False
    assert handler._recapture.fault == ("failed", None)
    handler.runner_mgr = _Runners(_rank("ok"))
    assert handler._handle_recapture({})["result"]["status"] == "ok"
    assert handler._recapture.fault is None


# -- the runner ----------------------------------------------------------------------


class _Buckets:
    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()


class _World:
    """The ranks of a recapture, from one of them: ``agree`` is every `group_agree` of
    this rank (what it passed), ``peers_ok`` what the others pass."""

    def __init__(self, peers_ok=True, peers_eager=None):
        """*peers_eager*: whether the others run eager (None: as this rank does)."""
        self.peers_ok, self.peers_eager, self.agree = peers_ok, peers_eager, []
        self.group = object()
        self.max_each = []

    def group_agree(self, ok, group):
        assert group is self.group, "the votes are on the world's CPU group"
        self.agree.append(ok)
        return ok and self.peers_ok

    def group_max_each(self, values, group):
        assert group is self.group
        self.max_each.append(tuple(values))
        if self.peers_eager is None:
            return tuple(values)
        eager, graphs = values
        return (
            max(eager, int(self.peers_eager)),
            max(graphs, int(not self.peers_eager)),
        )


class _FakeRunner:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _OwnerState(SimpleNamespace):
    """An H2D publication owner reduced to its state; whether it can begin
    again is the owner's own answer."""

    can_begin = PublicationOwner.can_begin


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
    monkeypatch.setattr(recapture_mod, "reset_forward_context", lambda: None)
    monkeypatch.setattr(model_runner, "reset_forward_context", lambda: None)
    group = None if world is None else world.group
    ps = sys.modules.get("aiter.dist.parallel_state")
    if ps is None:
        ps = types.ModuleType("aiter.dist.parallel_state")
        monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps)
    monkeypatch.setattr(
        ps,
        "get_world_group",
        lambda: SimpleNamespace(world_size=1 if world is None else 2, cpu_group=group),
        raising=False,
    )
    if world is not None:
        monkeypatch.setattr(recapture_mod, "group_agree", world.group_agree)
        monkeypatch.setattr(recapture_mod, "group_max_each", world.group_max_each)
    runner = _FakeRunner(
        rank_name="r0",
        enforce_eager=enforce_eager,
        graphs_off=enforce_eager,
        kv_cache=object(),
        h2d_owner=_OwnerState(_state="sealed"),
        sp_mega_moe=None,
        req_graph=_Buckets(1, 2),
        # what a failed capture is cleaned up with
        capture_sizes=[1],
        capture_sizes_np=np.asarray([1, 2], dtype=np.int32),
        primed_cache_bytes=0,
        capped=[],
        attn_metadata_builder=SimpleNamespace(
            reset_cache_after_capture=lambda: None,
            recapture_block_reason=lambda: None,
        ),
        fail=fail,
        not_ready=not_ready,
        captures=0,
        profiled=[],
        released=0,
        groups_seen=[],
    )
    runner._recapture = recapture_mod.RunnerRecapture()
    runner._recapture.ca_configured = True
    runner._recapture.owns_shared_kv_pool = True
    runner._cap_torch_allocator = lambda primed=0: runner.capped.append(primed)

    def release_cudagraphs(r):
        r.released += 1
        r._graphs_released_for_sleep = (
            True  # the sleep path's marker, as main's sets it
        )

    release = SimpleNamespace(release_cudagraphs=release_cudagraphs)
    monkeypatch.setitem(sys.modules, "atom.rollout.memory_manager", release)
    dcp_ops = SimpleNamespace(reset_dcp_mailbox_launches=lambda: None)
    monkeypatch.setitem(sys.modules, "atom.model_ops.dcp_ops", dcp_ops)

    def check(_r):
        if runner.not_ready is not None:
            raise RuntimeError(runner.not_ready)

    def capture(profile=True):
        runner.profiled.append(profile)
        runner.groups_seen.append(runner._recapture.voter.group)
        if runner.fail is not None:
            raise runner.fail
        runner.captures += 1
        runner.req_graph = _Buckets(1, 2)

    runner._recapture.check_can_recapture = check
    runner.capture_cudagraph = capture
    runner.capture_vote = types.MethodType(
        model_runner.ModelRunner.capture_vote, runner
    )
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
    assert (
        runner._recapture.voter.group is None
    ), "and the boot capture's path is back after it"
    assert world.agree == [True, True], "the preflight, then the vote after the drop"
    assert runner.profiled == [False], "a recapture is not capture-profiled"


def test_the_capture_profiler_is_for_the_capture_at_start_up(model_runner, tmp_path):
    runner = SimpleNamespace(profiler_dir=str(tmp_path), mark_trace=True, label="r0")
    model_runner.ModelRunner.start_capture_profiler(runner)
    assert runner._capture_profile_enabled is True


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
    assert runner._recapture.graphs_failed is None and runner.req_graph is not None


def test_a_peer_that_cannot_capture_refuses_this_rank_too(model_runner, monkeypatch):
    world = _World(peers_ok=False)
    runner = _runner(model_runner, monkeypatch, world=world)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "refused" and "a peer rank" in report["error"]
    assert (
        runner.captures == 0
        and runner.released == 0
        and runner._recapture.graphs_failed is None
    )


def test_a_failed_capture_degrades_the_runner_and_a_later_call_records_them_again(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture faulted"))

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and report["graphs"] == "failed"
    assert "capture faulted" in report["error"]
    assert (
        runner._recapture.graphs_failed == report["error"]
        and runner.enforce_eager is False
    )
    assert runner.released == 2, "dropped, and again: no half-recorded set is left"
    assert runner.req_graph is None, "no recording is left to replay"
    assert runner.graphs_off

    # The next trigger records them again: the eager state is lifted.
    runner.fail = None
    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "ok" and report["graphs"] == "captured"
    assert runner._recapture.graphs_failed is None
    assert not runner.graphs_off


def test_enforce_eager_setter_syncs_graphs_off_for_wake_fallback(model_runner):
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    runner._recapture = recapture_mod.RunnerRecapture()
    runner.enforce_eager = False
    assert runner.graphs_off is False
    # Simulates RL wake fallback (`memory_manager.py`): setting `enforce_eager = True`
    # keeps `graphs_off` synced without touching `graphs_failed`.
    runner.enforce_eager = True
    assert runner.graphs_off is True and runner._recapture.graphs_failed is None
    # Failed recapture keeps `enforce_eager` separate from `graphs_failed`.
    runner.enforce_eager = False
    runner._recapture.graphs_failed = "RuntimeError('oom')"
    runner.graphs_off = True
    assert runner.enforce_eager is False and runner.graphs_off is True


def test_ranks_that_disagree_on_having_graphs_all_refuse_an_eager_one_too(
    model_runner, monkeypatch
):
    for eager in (False, True):
        world = _World(peers_eager=not eager)
        runner = _runner(model_runner, monkeypatch, enforce_eager=eager, world=world)

        report = model_runner.ModelRunner.recapture_graphs(runner)

        assert report["status"] == "refused" and "eager and others" in report["error"]
        assert runner.captures == 0 and runner.released == 0
        assert world.agree == [
            False
        ], "an eager rank takes part: its peers vote with it"


def test_ranks_that_all_run_eager_record_nothing_and_say_so(model_runner, monkeypatch):
    world = _World(peers_eager=True)
    runner = _runner(model_runner, monkeypatch, enforce_eager=True, world=world)

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "ok" and report["graphs"] == "eager"
    assert world.max_each == [(1, 0)] and world.agree == [True]
    assert runner.captures == 0


def test_a_reason_the_engine_gives_refuses_the_capture_on_this_rank(
    model_runner, monkeypatch
):
    runner = _runner(model_runner, monkeypatch)

    report = model_runner.ModelRunner.recapture_graphs(runner, "restart required: x")

    assert report["status"] == "refused" and "restart required: x" in report["error"]
    assert runner.captures == 0 and runner.released == 0


def test_the_sleep_paths_marker_is_left_as_it_was_found(model_runner, monkeypatch):
    for before in ("absent", False, True):
        for fail in (None, RuntimeError("capture faulted")):
            runner = _runner(model_runner, monkeypatch, fail=fail)
            if before != "absent":
                runner._graphs_released_for_sleep = before

            model_runner.ModelRunner.recapture_graphs(runner)

            assert runner.released >= 1
            # Absent and False read the same to the wake (its `getattr` default).
            expected = False if before == "absent" else before
            assert runner._graphs_released_for_sleep is expected


def test_host_code_that_raises_between_two_votes_is_told_at_the_next_one(
    model_runner, monkeypatch
):
    world = _World()
    runner = _runner(model_runner, monkeypatch, world=world)

    def raises_in_host_code(profile=True):  # between two of the capture's votes
        raise KeyError("sizes")

    runner.capture_cudagraph = raises_in_host_code

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and "sizes" in report["error"]
    assert world.agree == [True, True, False], (
        "the preflight, the vote after the drop, then this rank's no at the vote its "
        "peers call next"
    )
    assert (
        runner._recapture.voter.group is None
        and runner._recapture.voter.failure is None
    )


def test_a_rank_that_cannot_drop_its_graphs_says_so_before_the_capture(
    model_runner, monkeypatch
):
    world = _World()
    runner = _runner(model_runner, monkeypatch, world=world)

    calls = []

    def release_fails_once(r):  # the drop fails; the failure cleanup's release does not
        calls.append(r)
        if len(calls) == 1:
            raise RuntimeError("release failed")

    monkeypatch.setattr(
        sys.modules["atom.rollout.memory_manager"],
        "release_cudagraphs",
        release_fails_once,
    )

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and "release failed" in report["error"]
    assert world.agree == [True, False], "the preflight, then no at the vote after it"
    assert runner.captures == 0, "no capture (its `warmup_exchange` first) ran"


def test_a_peers_failure_raises_at_the_same_vote_and_is_not_told_again(
    model_runner, monkeypatch
):
    world = _World()
    runner = _runner(model_runner, monkeypatch, world=world)

    def a_peer_failed(profile=True):
        world.peers_ok = False
        runner.capture_vote()

    runner.capture_cudagraph = a_peer_failed

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and "a peer rank failed" in report["error"]
    assert world.agree == [True, True, True], "yes at each vote, and none after it"


def test_a_failed_capture_leaves_the_runner_as_a_capture_that_ended_would(
    model_runner, monkeypatch
):
    # Every rank left the capture at the same vote: what the capture does on its way
    # out, it did not do.
    log = []
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture faulted"))
    runner.capture_sizes = [4, 2, 1]  # a capture sorts them largest first
    runner.sp_mega_moe = SimpleNamespace(
        after_warmup=lambda stage: log.append("after_warmup")
    )
    runner.attn_metadata_builder = SimpleNamespace(
        reset_cache_after_capture=lambda: log.append("reset_cache")
    )
    monkeypatch.setattr(
        recapture_mod, "reset_forward_context", lambda: log.append("reset_context")
    )

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed" and runner._recapture.graphs_failed
    # The ranks' collective first, then this rank's own.
    assert log == ["after_warmup", "reset_context", "reset_cache"]
    assert runner.capture_sizes == [1, 2, 4] and runner.req_graph is None


class _StopAfterInit(Exception):
    pass


def test_custom_all_reduce_recapture_is_configured_once_before_first_capture_when_enabled(
    model_runner, monkeypatch
):
    calls = []
    ps = types.ModuleType("aiter.dist.parallel_state")
    ps.set_custom_all_reduce_recapture = lambda: calls.append(
        "set_custom_all_reduce_recapture"
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps)
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.dcp_ops",
        SimpleNamespace(reset_dcp_mailbox_launches=lambda: None),
    )
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")

    def _stop(*_a, **_k):
        raise _StopAfterInit("after-init")

    monkeypatch.setattr("atom.distributed.indexer_cp.warmup_exchange", _stop)
    runner = _FakeRunner(
        device="cpu",
        config=SimpleNamespace(max_num_seqs=4),
        capture_vote=lambda: None,
    )
    runner._recapture = recapture_mod.RunnerRecapture()

    with pytest.raises(_StopAfterInit, match="after-init"):
        model_runner.ModelRunner.capture_cudagraph(runner)
    assert calls == ["set_custom_all_reduce_recapture"]
    assert runner._recapture.ca_configured is True

    # Second capture does not re-configure custom all-reduce.
    with pytest.raises(_StopAfterInit, match="after-init"):
        model_runner.ModelRunner.capture_cudagraph(runner)
    assert calls == ["set_custom_all_reduce_recapture"]


def test_boot_capture_leaves_custom_all_reduce_default_and_recapture_refuses_when_flag_off(
    model_runner, monkeypatch
):
    calls = []
    ps = types.ModuleType("aiter.dist.parallel_state")
    ps.set_custom_all_reduce_recapture = lambda: calls.append(
        "set_custom_all_reduce_recapture"
    )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps)
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.dcp_ops",
        SimpleNamespace(reset_dcp_mailbox_launches=lambda: None),
    )
    monkeypatch.delenv("ATOM_ENABLE_RECAPTURE", raising=False)

    def _stop(*_a, **_k):
        raise _StopAfterInit("after-init")

    monkeypatch.setattr("atom.distributed.indexer_cp.warmup_exchange", _stop)
    boot_runner = _FakeRunner(
        device="cpu",
        config=SimpleNamespace(max_num_seqs=4),
        capture_vote=lambda: None,
    )
    boot_runner._recapture = recapture_mod.RunnerRecapture()
    with pytest.raises(_StopAfterInit, match="after-init"):
        model_runner.ModelRunner.capture_cudagraph(boot_runner)
    assert calls == [] and boot_runner._recapture.ca_configured is False

    # LLMEngine.recapture refuses when ATOM_ENABLE_RECAPTURE is off (no late switch).
    mgr = _Mgr()
    with pytest.raises(RuntimeError, match="ATOM_ENABLE_RECAPTURE is off"):
        _llm(mgr).recapture()
    assert mgr.log == []


def test_a_failure_is_told_before_it_leaves_the_block_and_only_in_a_recapture(
    model_runner, monkeypatch
):
    def no_vote(*a, **k):
        raise AssertionError("the boot capture runs no collective")

    monkeypatch.setattr(recapture_mod, "group_agree", no_vote)
    boot = recapture_mod.CaptureVoter(None)
    with pytest.raises(KeyError, match="x"), boot.failure_told():
        raise KeyError("x")
    assert boot.failure is None, "it propagates as it always did"

    world = _World()
    monkeypatch.setattr(recapture_mod, "group_agree", world.group_agree)
    voter = recapture_mod.CaptureVoter(world.group)
    left = []
    with pytest.raises(KeyError, match="x"):
        try:
            with voter.failure_told():
                raise KeyError("x")
        finally:
            left.append(list(world.agree))
    assert left == [[False]], "its no is cast before the block is left"
    assert isinstance(voter.failure, KeyError)

    # Through two blocks (the capture's, then `recapture_graphs`'): told once.
    with pytest.raises(KeyError, match="y"), voter.failure_told(), voter.failure_told():
        raise KeyError("y")
    assert world.agree == [False, False]


def _prefill_runner(model_runner, monkeypatch, *, group, fail_build=None, agree=None):
    """What `_record_prefill_req_graphs` reads: one request bucket, whose step is built
    and run by the fakes below."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    if agree is not None:
        monkeypatch.setattr(recapture_mod, "group_agree", agree)
    runner = _FakeRunner(
        rank=1,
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

    runner._recapture = recapture_mod.RunnerRecapture()
    runner._recapture.voter = recapture_mod.CaptureVoter(group)
    runner._build_capture = build
    runner._run_capture_prefill = lambda a, c, mode: runner.ran.append(mode)
    runner.capture_vote = types.MethodType(
        model_runner.ModelRunner.capture_vote, runner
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
    assert runner.ran == []

    runner = _prefill_runner(model_runner, monkeypatch, group=None, agree=no_vote)
    model_runner.ModelRunner._record_prefill_req_graphs(runner)
    assert runner.ran == [None, "record_req"], "the same steps, in the same order"


def test_a_recapture_votes_before_every_pass_that_runs_collectives(
    model_runner, monkeypatch
):
    world = _World()
    runner = _prefill_runner(
        model_runner, monkeypatch, group=world.group, agree=world.group_agree
    )

    model_runner.ModelRunner._record_prefill_req_graphs(runner)

    assert runner.ran == [None, "record_req"] and world.agree == [True, True]

    world = _World(peers_ok=False)  # a peer failed: every rank stops at this vote
    runner = _prefill_runner(
        model_runner, monkeypatch, group=world.group, agree=world.group_agree
    )
    with pytest.raises(RuntimeError, match="a peer rank failed"):
        model_runner.ModelRunner._record_prefill_req_graphs(runner)
    assert runner.ran == [], "no pass ran"
    assert world.agree == [True]

    # A step that cannot be built raises before the vote (the capture's block tells it).
    world = _World()
    runner = _prefill_runner(
        model_runner,
        monkeypatch,
        group=world.group,
        agree=world.group_agree,
        fail_build=KeyError("x"),
    )
    with pytest.raises(KeyError, match="x"):
        model_runner.ModelRunner._record_prefill_req_graphs(runner)
    assert runner.ran == [] and world.agree == []

    # The token graphs: the same, a vote before each of a bucket's two passes.
    world = _World()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    runner = _prefill_runner(
        model_runner, monkeypatch, group=world.group, agree=world.group_agree
    )
    runner.prefill_token_buckets = lambda: [64, 32]
    runner.attn_metadata_builder.build_for_token_graph_capture = object()

    model_runner.ModelRunner._record_tr_graphs(runner)

    assert runner.ran == [None, "record"] * 2 and world.agree == [True] * 4


def _drafter(
    model_runner,
    drafter,
    monkeypatch,
    group,
    *,
    capture_sizes=(1,),
    passes=1,
    fail_publish=None,
):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(drafter, "set_forward_context", lambda **kw: None)
    monkeypatch.setattr(drafter, "get_forward_context", lambda: None)
    runner = _FakeRunner(
        rank=1,
        capture_sizes=list(capture_sizes),
        running_tokens_per_dp_rank=SimpleNamespace(fill=lambda n: None),
        forward_vars={"batch_info": SimpleNamespace(gpu=[0, 0, 0])},
    )
    runner._recapture = recapture_mod.RunnerRecapture()
    runner._recapture.voter = recapture_mod.CaptureVoter(group)
    runner.capture_vote = types.MethodType(
        model_runner.ModelRunner.capture_vote, runner
    )
    warmed = []
    draft_graphs = [
        SimpleNamespace(
            warmup=lambda bs, i=i: warmed.append((i, bs)),
            will_capture=False,
            name=f"d._p{i}",
        )
        for i in range(passes)
    ]

    def publish(*a, **k):
        if fail_publish is not None:
            raise fail_publish

    it = SimpleNamespace(
        runner=runner,
        draft_graphs=draft_graphs,
        config=None,
        draft_tokens_per_seq=1,
        _publish_draft_shape=publish,
    )
    return it, warmed


def _context(bs):
    return None, SimpleNamespace()


def test_the_draft_warmup_votes_only_during_a_recapture(model_runner, monkeypatch):
    with atom_under_stubs() as load:
        drafter = load("atom.spec_decode.drafter")

    def no_vote(*a, **k):
        raise AssertionError("the boot capture runs no collective")

    monkeypatch.setattr(recapture_mod, "group_agree", no_vote)
    boot, warmed = _drafter(
        model_runner, drafter, monkeypatch, None, capture_sizes=(2, 1), passes=2
    )
    drafter.Drafter._warmup_draft_graphs(boot, _context, None)
    assert warmed == [(0, 1), (0, 2), (1, 1), (1, 2)]

    world = _World()
    monkeypatch.setattr(recapture_mod, "group_agree", world.group_agree)
    recapture, warmed = _drafter(
        model_runner, drafter, monkeypatch, world.group, capture_sizes=(2, 1), passes=2
    )
    drafter.Drafter._warmup_draft_graphs(recapture, _context, None)
    assert warmed == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert world.agree == [True] * 4, "a vote right before every pass's collectives"

    # A rank-local setup failure in `_publish_draft_shape` raises BEFORE the vote:
    # it must never vote yes before failing (the outer `failure_told` votes no).
    world = _World()
    monkeypatch.setattr(recapture_mod, "group_agree", world.group_agree)
    recapture, warmed = _drafter(
        model_runner,
        drafter,
        monkeypatch,
        world.group,
        fail_publish=RuntimeError("shape publish failed"),
    )
    with pytest.raises(RuntimeError, match="shape publish failed"):
        drafter.Drafter._warmup_draft_graphs(recapture, _context, None)
    assert warmed == [] and world.agree == [], "failed setup never votes yes"

    world = _World(peers_ok=False)
    monkeypatch.setattr(recapture_mod, "group_agree", world.group_agree)
    recapture, warmed = _drafter(model_runner, drafter, monkeypatch, world.group)
    with pytest.raises(RuntimeError, match="a peer rank failed"):
        drafter.Drafter._warmup_draft_graphs(recapture, _context, None)
    assert warmed == [], "a peer failed: no rank warms the pass"


# -- the KV the held requests own -------------------------------------------------------


def _held_owner(sched, first_token=7):
    """A waiting request the drain holds that owns KV blocks (a tier load landed)."""
    seq = Sequence(list(range(first_token, first_token + 40)), 16)
    assert sched.block_manager.allocate(seq)
    assert seq.block_table
    sched.waiting.append(seq)
    sched.admission_closed = True
    return seq


def test_a_held_request_that_owns_kv_gives_it_back_and_recomputes_after_the_drain():
    sched = _idle()
    owner = _held_owner(sched)
    free_before = (
        sched.block_manager.kv.num_free
        if hasattr(sched.block_manager.kv, "num_free")
        else None
    )
    assert sched.is_finished(), "a drained engine: the request is held"

    assert sched.release_held_kv() == 1

    assert not owner.block_table and owner.num_cached_tokens == 0
    assert list(sched.waiting) == [
        owner
    ], "still queued, to be admitted after the drain"
    assert owner.status == SequenceStatus.WAITING
    assert sched.is_finished(), "and still held"
    if free_before is not None:
        assert sched.block_manager.kv.num_free > free_before
    assert sched.release_held_kv() == 0, "nothing is left to give back"


def test_requests_that_own_no_kv_are_left_alone():
    sched = _idle()
    fresh = Sequence(list(range(30, 70)), 16)
    sched.waiting.append(fresh)
    sched.admission_closed = True

    assert sched.release_held_kv() == 0 and list(sched.waiting) == [fresh]


def test_a_tier_load_that_landed_is_settled_and_its_blocks_are_given_back():
    sched = _idle()
    owner = _held_owner(sched)
    owner.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    # the load landed; no pass has seen it
    sched.finished_recving_kv_req_ids.append(owner.id)

    assert sched.release_held_kv() == 1

    assert not owner.block_table and owner.status == SequenceStatus.WAITING


def test_kv_that_is_in_use_is_not_given_back_and_nothing_is_released(monkeypatch):
    sched = _idle()
    first, second = _held_owner(sched, 7), _held_owner(sched, 100)
    second.status = SequenceStatus.WAITING_FOR_REMOTE_KVS  # a load into its blocks

    with pytest.raises(RuntimeError, match="cannot release the KV of 1"):
        sched.release_held_kv()
    assert first.block_table and second.block_table

    second.status = SequenceStatus.WAITING
    monkeypatch.setattr(sched, "_connector_should_defer_free", lambda seq: True)
    with pytest.raises(RuntimeError, match="cannot release the KV of 2"):
        sched.release_held_kv()
    assert first.block_table and second.block_table


# -- the engine class ------------------------------------------------------------------


class _Mgr:
    """CoreManager as `recapture` drives it, recording the order."""

    def __init__(self, replies=None, fail=None, faults=()):
        self.log = []
        self.control_sockets = None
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
    engine.config = SimpleNamespace(enable_dwdp=False)
    engine._recapture = recapture_mod.EngineRecapture()
    engine.data_parallel_size = 2
    return engine


def test_recapture_drains_runs_the_command_in_one_dp_round_and_lifts_its_hold(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr()

    report = _llm(mgr).recapture(timeout=30, capture_timeout=50)

    assert mgr.log == [
        ("drain", 30),
        (RECAPTURE_CMD, 50, {"dp_sync": True}),
        ("reopen",),
    ], "the capture's timeout is the command's: the engines derive theirs from it"
    assert report["recaptured"] is True and report["restart_required"] is False
    assert [e["engine"] for e in report["engines"]] == [0, 1]
    assert report["phases"]["capture_s"] == 3.5
    assert report["phases"]["total_s"] >= report["phases"]["drain_s"] >= 0


def test_a_refusal_lifts_the_hold_and_raises(monkeypatch):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr(fail=RuntimeError("0.10 GiB free"))

    with pytest.raises(RuntimeError, match="0.10 GiB free"):
        _llm(mgr).recapture()

    assert mgr.log[-1] == ("reopen",)


def test_a_drain_that_is_refused_runs_no_command(monkeypatch):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")

    class _Refusing(_Mgr):
        @contextlib.contextmanager
        def drained(self, timeout=300.0):
            raise RuntimeError("cannot drain: the engine is a pipeline stage")
            yield

    mgr = _Refusing()

    with pytest.raises(RuntimeError, match="pipeline stage"):
        _llm(mgr).recapture()

    assert mgr.log == []


def test_engines_that_do_not_answer_after_their_watchdogs_leave_the_hold_in_place(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr(fail=TimeoutError("no reply"))
    engine = _llm(mgr)

    report = engine.recapture()

    assert report["recaptured"] is False and report["restart_required"] is True
    assert [e["status"] for e in report["engines"]] == ["wedged", "wedged"]
    assert all(e["restart_required"] for e in report["engines"])
    assert ("reopen",) not in mgr.log
    # Engines that never answered push nothing: the front end says it for them, to
    # /health and to the metrics, one for each engine the hold is kept on.
    assert engine._recapture.faults(engine) == ["wedged", "wedged"]
    with pytest.raises(RuntimeError, match="restart required"):
        engine.recapture()
    assert [entry[0] for entry in mgr.log].count("drain") == 1, "nothing was sent again"


def test_a_wedged_engine_keeps_the_hold_and_the_report_says_restart(monkeypatch):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    wedged = _ok(
        1, status="wedged", graphs="failed", error="stuck", restart_required=True
    )
    mgr = _Mgr(replies=[_ok(0), wedged])

    engine = _llm(mgr)  # keeps the scope it holds open

    report = engine.recapture()

    assert report["recaptured"] is False and report["restart_required"] is True
    assert ("reopen",) not in mgr.log, "the engines are stuck: admission stays closed"


def test_an_engine_that_is_not_ok_makes_the_report_say_so_and_the_hold_is_lifted(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    failed = _ok(1, status="failed", graphs="failed", error="capture failed")
    mgr = _Mgr(replies=[_ok(0), failed])

    report = _llm(mgr).recapture()

    assert report["recaptured"] is False and report["restart_required"] is False
    assert [e["status"] for e in report["engines"]] == ["ok", "failed"]
    assert mgr.log[-1] == ("reopen",)


def test_an_engine_that_needs_a_restart_refuses_the_next_call_before_sending_anything(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr(faults=["", "wedged"])

    with pytest.raises(RuntimeError, match="restart required"):
        _llm(mgr).recapture()

    assert mgr.log == [], "no drain, no command: nothing is left held"


def test_an_engine_that_serves_eagerly_is_tried_again(monkeypatch):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr(faults=["failed", "failed"])

    assert _llm(mgr).recapture()["recaptured"] is True


# -- what the front end shows ----------------------------------------------------------


def test_the_metrics_count_the_engines_that_serve_eagerly_and_not_the_wedged_ones(
    monkeypatch,
):
    from atom.entrypoints.openai.metrics_setup import create_metrics_exporter

    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")

    snapshots = {}
    faults = (None, ("failed", "x"), ("failed", "y"), ("wedged", "z"))
    for i, fault in enumerate(faults):
        handler = _handler(_engine(_idle()), _Runners())
        handler._recapture.fault = fault
        snapshots[i] = handler.collect_metrics()  # what an engine pushes
    mgr = _Mgr()
    mgr.latest_metrics, mgr.get_dp_router_statistics = snapshots, dict
    engine = _llm(mgr)

    stats = engine.get_metrics_statistics()

    assert (
        stats["graphs_degraded_engines"] == 2
    ), "the two failed engines, not the wedged one"
    exporter, _, _ = create_metrics_exporter()
    exporter.update(stats)
    assert "atom:cudagraph_degraded_engines 2.0" in exporter.render().decode()

    # The hold was kept: every engine is held, none serves, whatever each one pushed.
    engine._recapture.wedged_scope = object()
    assert engine.get_metrics_statistics()["graphs_degraded_engines"] == 0


# -- the runner's preflight and its capture steps --------------------------------------


def test_a_rank_says_why_it_cannot_capture_before_anything_is_dropped(
    model_runner, monkeypatch
):
    gib = 1 << 30

    state = recapture_mod.RunnerRecapture()
    state.ca_configured = True
    state.graph_pool_bytes = 4 * gib
    state.pool_resident = True
    state.owns_shared_kv_pool = True
    runner = SimpleNamespace(
        kv_cache=object(),
        h2d_owner=_OwnerState(_state="sealed"),
        attn_metadata_builder=SimpleNamespace(recapture_block_reason=lambda: None),
    )
    # The old pool (4) goes back first: 2 free + 4 covers the 5 a new one may take.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2 * gib, 100 * gib))
    state.check_can_recapture(runner)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (gib // 2, 100 * gib))
    with pytest.raises(RuntimeError, match="0.50 GiB free"):
        state.check_can_recapture(runner)

    # Builder-owned KV pools (e.g. DeepSeek-V4.1) keep runner.kv_cache=None when resident.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (80 * gib, 100 * gib))
    state.owns_shared_kv_pool = False
    runner.kv_cache = None
    state.check_can_recapture(runner)

    # Shared-pool KV-only sleep (kv_cache=None) and unconfigured custom AR both refuse.
    state.owns_shared_kv_pool = True
    with pytest.raises(RuntimeError, match="KV cache is not bound"):
        state.check_can_recapture(runner)
    runner.kv_cache = object()
    state.ca_configured = False
    with pytest.raises(RuntimeError, match="custom all-reduce was not configured"):
        state.check_can_recapture(runner)


def test_a_capture_step_that_cannot_be_built_is_sealed_and_keeps_the_owner(
    model_runner,
):
    log = []
    owner = SimpleNamespace(
        begin=lambda: log.append("begin"),
        finish=lambda: log.append("finish"),
        fail=lambda: log.append("fail"),
    )
    runner = SimpleNamespace(h2d_owner=owner)

    def build():
        raise KeyError("no step")

    with pytest.raises(KeyError, match="no step"):
        model_runner.ModelRunner._build_capture(runner, build)
    assert log == ["begin", "finish"], "the owner stays usable for the next step"

    def finish_fails():
        log.append("finish")
        raise RuntimeError("its copies could not be covered")

    owner.finish = finish_fails
    log.clear()
    with pytest.raises(KeyError, match="no step"):
        model_runner.ModelRunner._build_capture(runner, build)
    assert log == ["begin", "finish", "fail"], "then it is failed, as on main"


def test_the_capture_block_tells_a_failure_before_graph_capture_is_left():
    """Where the capture's `with` puts `self._recapture.voter.failure_told()`: inside
    `graph_capture()` (whose exit is a collective every rank must reach together) and
    outside the profiler, so that a profiler that fails to start or to write a trace
    is told too."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "atom/model_engine/model_runner.py"
    cls = next(
        n
        for n in ast.parse(src.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "ModelRunner"
    )
    fn = next(n for n in cls.body if getattr(n, "name", "") == "capture_cudagraph")
    block = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.With)
        and any(ast.unparse(item.context_expr) == "graph_capture()" for item in n.items)
    )
    assert [ast.unparse(item.context_expr) for item in block.items] == [
        "pause_gc()",
        "graph_capture()",
        "self._recapture.voter.failure_told()",
        "self.capture_profiler",
    ]
    warmup_calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "warmup_exchange"
    ]
    assert len(warmup_calls) == 1
    assert [ast.unparse(arg) for arg in warmup_calls[0].args][2] == "self.capture_vote"


# -- F2: TR_HYBRID _skip_token_bucket votes before group_min ---------------------------


def test_tr_hybrid_skip_token_bucket_votes_before_group_min_on_mem_get_info_fault(
    model_runner, monkeypatch
):
    """2-rank TR_HYBRID fault: when mem_get_info() raises on one rank, its healthy
    peer stops at capture_vote() before calling group_min (both yield 'failed')."""
    world_group = object()
    dp_group = object()
    lock = threading.Lock()
    round_state = threading.local()
    agree_rounds: dict[int, tuple[list[bool], threading.Barrier]] = {}
    max_rounds: dict[int, tuple[list[tuple[int, int]], threading.Barrier]] = {}
    group_min_calls: list[int] = []

    def two_rank_agree(ok, group):
        assert group is world_group
        rnd = getattr(round_state, "agree", 0)
        round_state.agree = rnd + 1
        with lock:
            votes, bar = agree_rounds.setdefault(
                rnd, ([], threading.Barrier(2, timeout=5.0))
            )
            votes.append(bool(ok))
        bar.wait()
        return all(votes)

    def two_rank_max_each(values, group):
        assert group is world_group
        rnd = getattr(round_state, "max_each", 0)
        round_state.max_each = rnd + 1
        with lock:
            vals, bar = max_rounds.setdefault(
                rnd, ([], threading.Barrier(2, timeout=5.0))
            )
            vals.append(tuple(values))
        bar.wait()
        return tuple(max(col) for col in zip(*vals, strict=True))

    def fake_group_min(val, group):
        group_min_calls.append(val)
        return val

    world = SimpleNamespace(
        group=world_group,
        group_agree=two_rank_agree,
        group_max_each=two_rank_max_each,
    )
    runners = [_runner(model_runner, monkeypatch, world=world) for _ in range(2)]
    monkeypatch.setattr(
        model_runner,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=dp_group),
    )
    monkeypatch.setattr(
        model_runner,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=1, cpu_group=None),
    )
    monkeypatch.setattr(recapture_mod, "group_min", fake_group_min)

    def mem_get_info():
        if threading.current_thread().name == "rank-1":
            raise RuntimeError("CUDA mem_get_info fault")
        return (80 << 30, 100 << 30)

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)

    for rank, r in enumerate(runners):
        r.rank = rank
        r.rank_name = f"r{rank}"
        r.config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=2),
            hf_config=SimpleNamespace(hidden_size=1024),
        )
        r._skip_token_bucket = types.MethodType(
            model_runner.ModelRunner._skip_token_bucket, r
        )

        def capture(profile=False, runner=r):
            with runner._recapture.voter.failure_told():
                runner._skip_token_bucket(16)

        r.capture_cudagraph = capture

    reports: list[dict | None] = [None, None]
    errors: list[BaseException | None] = [None, None]

    def run_rank(idx: int) -> None:
        try:
            reports[idx] = model_runner.ModelRunner.recapture_graphs(runners[idx])
        except (RuntimeError, AssertionError) as exc:
            errors[idx] = exc

    threads = [
        threading.Thread(target=run_rank, args=(i,), name=f"rank-{i}") for i in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), f"{t.name} wedged"

    assert errors == [None, None]
    assert (
        group_min_calls == []
    ), "healthy peer must stop at capture_vote before group_min"
    assert [r["status"] for r in reports] == ["failed", "failed"]
    assert "a peer rank failed" in reports[0]["error"]
    assert "CUDA mem_get_info fault" in reports[1]["error"]


# -- F3: H2D sealing on blank_cache_write_targets + pre-drop live V4 Mono refusal ------


def test_blank_cache_write_targets_failure_seals_h2d_owner(model_runner, monkeypatch):
    from atom.utils.h2d import PublicationOwner

    indexer_cp = types.ModuleType("atom.distributed.indexer_cp")
    indexer_cp.warmup_exchange = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "atom.distributed.indexer_cp", indexer_cp)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)

    def make_runner(owner):
        def failing_blank():
            raise RuntimeError("blank failed")

        r = SimpleNamespace(
            rank=0,
            _recapture=recapture_mod.RunnerRecapture(),
            device=torch.device("cpu"),
            sp_mega_moe=None,
            _tr_hybrid_active=lambda: False,
            config=SimpleNamespace(
                capture_sizes=[1],
                max_num_seqs=1,
                max_num_batched_tokens=1,
                enable_tbo_decode=False,
                enforce_eager=False,
            ),
            forward_vars={
                "input_ids": SimpleNamespace(gpu=None),
                "positions": SimpleNamespace(gpu=None),
                "outputs": None,
            },
            start_capture_profiler=lambda *a: None,
            capture_vote=lambda: None,
            warmup_kv_cache=lambda: False,
            _dspark_capture_q_buckets=lambda q: [q],
            h2d_owner=owner,
            attn_metadata_builder=SimpleNamespace(
                blank_cache_write_targets=failing_blank
            ),
        )
        r.prepare_capture_blank_targets = types.MethodType(
            model_runner.ModelRunner.prepare_capture_blank_targets, r
        )
        return r

    # Real PublicationOwner: must be sealed after blank failure so next begin() works.
    real_owner = PublicationOwner("cpu")
    with pytest.raises(RuntimeError, match="blank failed"):
        model_runner.ModelRunner.capture_cudagraph(
            make_runner(real_owner), profile=False
        )
    assert real_owner._state == "sealed"
    real_owner.begin()
    real_owner.finish()

    # If finish() itself raises while sealing, fall back to fail() and propagate blank error.
    log = []

    def finish_fails():
        log.append("finish")
        raise RuntimeError("finish failed")

    mock_owner = SimpleNamespace(
        begin=lambda: log.append("begin"),
        finish=finish_fails,
        fail=lambda: log.append("fail"),
    )
    with pytest.raises(RuntimeError, match="blank failed"):
        model_runner.ModelRunner.capture_cudagraph(
            make_runner(mock_owner), profile=False
        )
    assert log == ["begin", "finish", "fail"]


def test_live_v4_mono_session_refuses_recapture_before_dropping_graphs(
    model_runner, monkeypatch
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    gib = 1 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (80 * gib, 100 * gib))
    runner = _runner(model_runner, monkeypatch)
    runner._recapture.check_can_recapture = types.MethodType(
        recapture_mod.RunnerRecapture.check_can_recapture, runner._recapture
    )
    from atom.models.deepseek_v4.mono.metadata import MonoMetadataBuilder

    native_builder = SimpleNamespace(
        reset_cache_after_capture=lambda: None,
        recapture_block_reason=lambda: None,
    )
    mono_builder = MonoMetadataBuilder(native_builder)
    mono = SimpleNamespace(live_started=True)
    mono_builder._mono_session = mono
    runner.attn_metadata_builder = mono_builder

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "refused"
    assert "V4 Mono" in report["error"]
    assert report["graphs"] == "unchanged"
    assert runner.released == 0 and runner.captures == 0
    assert runner.req_graph is not None

    # Even before the first live request, an active V4 Mono session owns private
    # draft graphs that release_cudagraphs does not retire, so recapture refuses.
    mono.live_started = False
    refused_idle = model_runner.ModelRunner.recapture_graphs(runner)
    assert refused_idle["status"] == "refused" and runner.captures == 0


def test_failed_recapture_resets_capture_sizes_np_and_mixed_refusal_wedge_keeps_hold(
    model_runner, monkeypatch
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture boom"))
    runner.capture_sizes_np = np.asarray([1, 2, 4, 8], dtype=np.int32)
    report = model_runner.ModelRunner.recapture_graphs(runner)
    assert report["status"] == "failed"
    assert runner.capture_sizes_np.tolist() == [0]

    # A poisoned H2D owner AFTER a dropped capture (not pre-poisoned before
    # preflight) must release graphs and surface as wedged (restart required).
    runner2 = _runner(model_runner, monkeypatch)

    def poison_during_capture(profile=False):
        runner2.h2d_owner._state = "failed"
        raise RuntimeError("h2d boom")

    runner2.capture_cudagraph = poison_during_capture
    report2 = model_runner.ModelRunner.recapture_graphs(runner2)
    assert runner2.released >= 1 and report2["status"] == "wedged"

    # Mixed DP outcome (one engine refused, peer wedged) keeps the drain hold and
    # returns restart_required=True instead of raising RuntimeError and lifting the hold.
    refused_reply = {
        "cmd": RECAPTURE_CMD,
        "result": {
            "status": "refused",
            "graphs": "unchanged",
            "capture_s": 0.0,
            "error": "0.10 GiB free",
            "restart_required": False,
        },
    }
    wedged_reply = _ok(
        1,
        status="wedged",
        graphs="failed",
        error="timed out",
        restart_required=True,
    )
    mgr = _Mgr(replies=[refused_reply, wedged_reply])
    eng = _llm(mgr)
    rep = eng.recapture()
    assert rep["recaptured"] is False and rep["restart_required"] is True
    assert eng._recapture.wedged_scope is not None
    assert ("reopen",) not in mgr.log

    # Pure refusal across all DP engines raises RuntimeError and lifts the hold.
    mgr_ref = _Mgr(replies=[refused_reply, refused_reply])
    with pytest.raises(RuntimeError, match="0.10 GiB free"):
        _llm(mgr_ref).recapture()
    assert mgr_ref.log[-1] == ("reopen",)


def test_token_graph_release_graphs_retires_pool_bookkeeping(monkeypatch):
    from atom.utils import region_graph

    retired = []
    monkeypatch.setattr(region_graph, "_retire_pool", lambda pool: retired.append(pool))
    tg = region_graph.TokenGraph()
    import weakref

    for i in range(3):
        pool = ("pool", i)
        tg._pools[pool] = weakref.finalize(tg, region_graph._retire_pool, pool)
    tg.release_graphs()
    assert tg._pools == {}
    assert retired == [("pool", 0), ("pool", 1), ("pool", 2)]


# -- F4: Post-vote DP timeout skew must still dispatch to runners ----------------------


def test_dp_sync_recapture_dispatches_to_runners_despite_zero_ms_clock_skew():
    """Two DP engines that already committed in _sync_dp_state must both dispatch
    recapture_graphs to their runners even if wall-clock skew leaves 0 ms on one."""

    class _DeadlineAwareRunners(_Runners):
        def utility_rpc(self, method, payload, timeout):
            if timeout <= 0:
                self.asked.append(method)
                self.payloads.append(payload)
                self.timeouts[method] = timeout
                return [
                    RpcResult(
                        payload.request_id,
                        rank,
                        error="the deadline had passed before it was sent",
                        refused_before_writing=True,
                    )
                    for rank in range(len(self.values))
                ]
            return super().utility_rpc(method, payload, timeout)

    runners_0 = _DeadlineAwareRunners(_rank(), _rank())
    runners_1 = _DeadlineAwareRunners(_rank(), _rank())
    eng_0 = _engine(_idle())
    eng_0.dp_group = object()
    eng_1 = _engine(_idle())
    eng_1.dp_group = object()

    reply_0 = _recapture(eng_0, runners_0, dp_sync=True, deadline=time.time() + 10.0)
    reply_1 = _recapture(eng_1, runners_1, dp_sync=True, deadline=time.time() - 0.001)

    assert reply_0["result"]["status"] == "ok"
    assert reply_1["result"]["status"] == "ok"
    assert runners_1.timeouts["recapture_graphs"] >= 1.0
    assert runners_1.asked == ["recapture_graphs"]

    # Single-engine (no dp_group, never took a DP vote) expired dp_sync=True still
    # refuses before writing rather than clamping to 1.0 s.
    runners_single = _DeadlineAwareRunners(_rank(), _rank())
    refused_single = _recapture(
        _engine(_idle()), runners_single, dp_sync=True, deadline=time.time() - 0.001
    )
    assert refused_single["result"]["status"] == "refused"
    assert runners_single.timeouts["recapture_graphs"] == 0.0

    # Non-dp_sync expired deadline still refuses before writing as before.
    runners_non_dp = _DeadlineAwareRunners(_rank(), _rank())
    refused = _recapture(_engine(_idle()), runners_non_dp, deadline=time.time() - 0.001)
    assert refused["result"]["status"] == "refused"
    assert runners_non_dp.timeouts["recapture_graphs"] == 0.0


# -- F5: DP Attention engine count in LLMEngine ----------------------------------------


def test_dp_attention_engine_count_covers_all_engines_in_graph_faults_and_timeout(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    from atom.model_engine import llm_engine as llm_engine_mod
    from atom.model_engine.engine_core_mgr import layout_engines

    config = SimpleNamespace(
        enable_dp_attention=True,
        enable_rapidserve=False,
        fake_eplb=False,
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        kv_cache_block_size=16,
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            is_multinode_dp=False,
        ),
    )

    class _FakeCoreManager(_Mgr):
        def __init__(self, cfg):
            assignments = layout_engines(cfg)
            super().__init__(fail=TimeoutError("no reply"))
            self.control_sockets = [object() for _ in assignments]
            self.structured_request_prepare = None

    monkeypatch.setattr(
        llm_engine_mod,
        "InputOutputProcessor",
        lambda *a, **k: SimpleNamespace(structured_admission=None),
    )
    monkeypatch.setattr(llm_engine_mod, "CoreManager", _FakeCoreManager)
    monkeypatch.setattr(
        llm_engine_mod,
        "WorkerGrammarPreflight",
        lambda *a, **k: SimpleNamespace(close=lambda: None),
    )

    engine = LLMEngine.__new__(LLMEngine)
    engine.tokenizer = None
    engine.config = SimpleNamespace(enable_dwdp=False)
    engine._weight_session = False
    engine._recapture = recapture_mod.EngineRecapture()
    engine._start(config, {})

    assert engine.data_parallel_size == 4
    assert len(engine.core_mgr.control_sockets) == 4

    report = engine.recapture()
    assert report["recaptured"] is False and report["restart_required"] is True
    assert [e["engine"] for e in report["engines"]] == [0, 1, 2, 3]
    assert [e["status"] for e in report["engines"]] == ["wedged"] * 4
    assert engine._recapture.faults(engine) == ["wedged"] * 4

    # Even if data_parallel_size were stale, control_sockets still governs the count.
    engine.data_parallel_size = 1
    assert engine._recapture.faults(engine) == ["wedged"] * 4


def test_failed_recapture_reapplies_torch_allocator_cap(model_runner, monkeypatch):
    runner = _runner(model_runner, monkeypatch, fail=RuntimeError("capture boom"))
    runner.primed_cache_bytes = 5 << 20
    order = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
    runner._cap_torch_allocator = lambda primed=0: order.append(("cap", primed))

    report = model_runner.ModelRunner.recapture_graphs(runner)

    assert report["status"] == "failed"
    assert order[-2:] == ["empty_cache", ("cap", 5 << 20)]


def test_tr_hybrid_skip_token_bucket_agrees_across_tp_ranks_during_recapture(
    model_runner, monkeypatch
):
    """When TP rank 0 has plenty of free VRAM and TP rank 1 is short during a
    recapture, both ranks must agree to skip so their capture_vote() sequences
    stay paired."""
    barrier = threading.Barrier(2)
    votes: list[tuple[int, ...]] = [(), ()]

    def shared_group_max_each(values, group):
        idx = int(threading.current_thread().name.split("-")[1])
        votes[idx] = tuple(values)
        barrier.wait(timeout=5.0)
        return tuple(max(a, b) for a, b in zip(votes[0], votes[1]))

    monkeypatch.setattr(recapture_mod, "group_agree", lambda ok, group: True)
    monkeypatch.setattr(recapture_mod, "group_max_each", shared_group_max_each)
    monkeypatch.setattr(
        model_runner, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        model_runner, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        model_runner, "get_pcp_group", lambda: SimpleNamespace(world_size=1)
    )
    free_by_rank = {0: 80 << 30, 1: 1 << 30}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (
            free_by_rank[int(threading.current_thread().name.split("-")[1])],
            100 << 30,
        ),
    )

    runners = []
    for idx in range(2):
        r = _FakeRunner(
            rank=idx,
            config=SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=1),
                hf_config=SimpleNamespace(hidden_size=6144),
            ),
        )
        r._recapture = recapture_mod.RunnerRecapture()
        r._recapture.voter = recapture_mod.CaptureVoter("world_cpu")
        r.capture_vote = lambda: None
        runners.append(r)

    skipped: list[bool | None] = [None, None]

    def run_rank(idx: int) -> None:
        skipped[idx] = model_runner.ModelRunner._skip_token_bucket(runners[idx], 1024)

    threads = [
        threading.Thread(target=run_rank, args=(i,), name=f"rank-{i}") for i in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert skipped == [True, True], "both TP ranks must skip when either rank is short"


def test_post_drop_broken_agreement_and_dwdp_refusal_and_preflight_poisoned_h2d(
    model_runner, monkeypatch
):
    # 1. Broken agreement collective after drop must report wedged and never re-vote.
    agree_calls = []

    def failing_agree(ok, group):
        agree_calls.append(ok)
        if len(agree_calls) == 2:
            raise RuntimeError("gloo transport broken")
        return True

    world = SimpleNamespace(
        group="world",
        group_agree=failing_agree,
        group_max_each=lambda vals, g: tuple(vals),
    )
    runner = _runner(model_runner, monkeypatch, world=world)
    report = model_runner.ModelRunner.recapture_graphs(runner)
    assert report["status"] == "wedged"
    assert len(agree_calls) == 2, "must not call group_agree again after it breaks"

    # 2. Poisoned H2D owner ("failed" and "active") at preflight reports wedged,
    # even on an enforce_eager runner (must not bypass via all-eager shortcut).
    for poisoned_state in ("failed", "active"):
        for eager in (False, True):
            runner_h2d = _runner(
                model_runner, monkeypatch, enforce_eager=eager, world=_World()
            )
            runner_h2d.h2d_owner = _OwnerState(_state=poisoned_state)
            runner_h2d._recapture.check_can_recapture = types.MethodType(
                recapture_mod.RunnerRecapture.check_can_recapture, runner_h2d._recapture
            )
            rep_h2d = model_runner.ModelRunner.recapture_graphs(runner_h2d)
            assert rep_h2d["status"] == "wedged", (poisoned_state, eager)

    # 3. DWDP deployment refuses recapture before draining.
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr = _Mgr()
    eng = _llm(mgr)
    eng.config = SimpleNamespace(enable_dwdp=True)
    with pytest.raises(RuntimeError, match="DWDP"):
        eng.recapture()
    assert mgr.log == []


def test_unlisted_exceptions_vote_reset_and_do_not_crash_utility_or_preflight(
    model_runner, monkeypatch
):
    """Any Exception subclass (e.g. MonoUnsupported, Triton OutOfResources, ZMQError)
    must still vote 'no', run reset_failed_capture, or map to refused/wedged."""

    class _Unlisted(Exception):
        pass

    # (a) Capture raises _Unlisted on rank 0: peer gets 'no' vote and both degrade to 'failed'.
    lock = threading.Lock()
    round_state = threading.local()
    agree_rounds: dict[int, tuple[list[bool], threading.Barrier]] = {}
    max_rounds: dict[int, tuple[list[tuple[int, ...]], threading.Barrier]] = {}

    def sync_agree(ok, group):
        step = getattr(round_state, "a", 0)
        round_state.a = step + 1
        with lock:
            if step not in agree_rounds:
                agree_rounds[step] = ([], threading.Barrier(2, timeout=5.0))
            votes, bar = agree_rounds[step]
            votes.append(bool(ok))
        bar.wait()
        return all(votes)

    def sync_max_each(values, group):
        step = getattr(round_state, "m", 0)
        round_state.m = step + 1
        with lock:
            if step not in max_rounds:
                max_rounds[step] = ([], threading.Barrier(2, timeout=5.0))
            rows, bar = max_rounds[step]
            rows.append(tuple(values))
        bar.wait()
        return tuple(max(col) for col in zip(*rows))

    world = SimpleNamespace(
        group="world", group_agree=sync_agree, group_max_each=sync_max_each
    )
    r0 = _runner(model_runner, monkeypatch, world=world)
    r1 = _runner(model_runner, monkeypatch, world=world)

    def boom_capture(profile=False):
        raise _Unlisted("mono unsupported")

    def healthy_capture(profile=False):
        r1.capture_vote()

    r0.capture_cudagraph = boom_capture
    r1.capture_cudagraph = healthy_capture

    out: list[dict | None] = [None, None]
    threads = [
        threading.Thread(
            target=lambda i=i, r=r: out.__setitem__(
                i, model_runner.ModelRunner.recapture_graphs(r)
            )
        )
        for i, r in enumerate((r0, r1))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert all(not t.is_alive() for t in threads), "peer rank hung without 'no' vote"
    assert out[0]["status"] == "failed" and out[1]["status"] == "failed"
    assert r0.graphs_off is True and r0.capped == [r0.primed_cache_bytes]
    assert r1.graphs_off is True and r1.capped == [r1.primed_cache_bytes]

    # (b) Preflight raises _Unlisted: rank still reaches _agree and returns 'refused' (not wedged).
    r_pre = _runner(model_runner, monkeypatch, world=_World())
    r_pre._recapture.check_can_recapture = lambda _r: (_ for _ in ()).throw(
        _Unlisted("preflight custom error")
    )
    rep_pre = model_runner.ModelRunner.recapture_graphs(r_pre)
    assert rep_pre["status"] == "refused" and "_Unlisted" in rep_pre["error"]

    # (c) Utility release_held_kv raising _Unlisted forwards blocked reason and returns refused.
    eng_kv = _engine(_idle())
    eng_kv.scheduler.release_held_kv = lambda: (_ for _ in ()).throw(
        _Unlisted("kv release boom")
    )
    kv_runners = _Runners(_rank("ok"))
    h_kv = _handler(eng_kv, kv_runners)
    reply_kv = h_kv._handle_recapture({"args": {}})
    assert reply_kv["result"]["status"] == "refused"
    assert kv_runners.payloads and kv_runners.payloads[0].args[0] == "kv release boom"

    # (d) Utility utility_rpc raising _Unlisted (e.g. ZMQError) returns wedged instead of crashing.
    class _FailingMgr:
        def utility_rpc(self, method, payload, timeout):
            raise _Unlisted("zmq transport error")

    h_rpc = _handler(_engine(_idle()), _FailingMgr())
    reply_rpc = h_rpc._handle_recapture({"args": {}})
    assert reply_rpc["result"]["status"] == "wedged"
    assert reply_rpc["result"]["restart_required"] is True

    # (e) BaseException (KeyboardInterrupt) in preflight and capture casts 'no'
    # vote and propagates (not swallowed); BaseException in collective propagates too.
    pre_world = _World()
    r_kb_pre = _runner(model_runner, monkeypatch, world=pre_world)
    r_kb_pre._recapture.check_can_recapture = lambda _r: (_ for _ in ()).throw(
        KeyboardInterrupt("ctrl-c preflight")
    )
    with pytest.raises(KeyboardInterrupt, match="ctrl-c preflight"):
        model_runner.ModelRunner.recapture_graphs(r_kb_pre)
    assert pre_world.agree == [False]

    cap_world = _World()
    r_kb_cap = _runner(model_runner, monkeypatch, world=cap_world)
    r_kb_cap.capture_cudagraph = lambda profile=False: (_ for _ in ()).throw(
        KeyboardInterrupt("ctrl-c capture")
    )
    with pytest.raises(KeyboardInterrupt, match="ctrl-c capture"):
        model_runner.ModelRunner.recapture_graphs(r_kb_cap)
    assert cap_world.agree == [True, True, False]

    # KeyboardInterrupt inside agreement collective propagates (not swallowed into wedged).
    kb_coll_world = SimpleNamespace(
        group="world",
        group_agree=lambda ok, g: (_ for _ in ()).throw(
            KeyboardInterrupt("ctrl-c gloo")
        ),
        group_max_each=lambda vals, g: tuple(vals),
    )
    r_kb_coll = _runner(model_runner, monkeypatch, world=kb_coll_world)
    with pytest.raises(KeyboardInterrupt, match="ctrl-c gloo"):
        model_runner.ModelRunner.recapture_graphs(r_kb_coll)

    # KeyboardInterrupt when the 'no'-vote collective itself breaks must STILL
    # propagate KeyboardInterrupt (not be replaced by _AgreementBroken -> wedged).
    kb_broken_calls = []

    def agree_breaks_on_false(ok, g):
        kb_broken_calls.append(ok)
        if not ok:
            raise RuntimeError("gloo broken during interrupt")
        return True

    kb_broken_world = SimpleNamespace(
        group="world",
        group_agree=agree_breaks_on_false,
        group_max_each=lambda vals, g: tuple(vals),
    )
    r_kb_br = _runner(model_runner, monkeypatch, world=kb_broken_world)
    r_kb_br.capture_cudagraph = lambda profile=False: (_ for _ in ()).throw(
        KeyboardInterrupt("ctrl-c with broken collective")
    )
    with pytest.raises(KeyboardInterrupt, match="ctrl-c with broken collective"):
        model_runner.ModelRunner.recapture_graphs(r_kb_br)
    assert kb_broken_calls == [True, True, False]

    # Non-TimeoutError transport failure keeps drain hold and reports wedged (not 409).
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    mgr_err = _Mgr(fail=OSError("zmq router socket closed"))
    eng_err = _llm(mgr_err)
    rep_err = eng_err.recapture()
    assert rep_err["recaptured"] is False and rep_err["restart_required"] is True
    assert all(e["status"] == "wedged" for e in rep_err["engines"])
    assert eng_err._recapture.wedged_scope is not None
    assert ("reopen",) not in mgr_err.log

    # Mixed failed + refused must NOT downgrade dropped graphs to 409 refusal.
    mixed_fail_ref = _Mgr(
        replies=[
            _ok(0, status="failed", graphs="failed", error="oom"),
            {
                "cmd": RECAPTURE_CMD,
                "result": {
                    "status": "refused",
                    "graphs": "unchanged",
                    "capture_s": 0.0,
                    "error": "low vram",
                    "restart_required": False,
                },
            },
        ]
    )
    rep_mfr = _llm(mixed_fail_ref).recapture()
    assert rep_mfr["recaptured"] is False and rep_mfr["restart_required"] is False
    assert [e["status"] for e in rep_mfr["engines"]] == ["failed", "refused"]

    # Utility aggregation also prioritizes failed over refused when a rank dropped graphs,
    # and preserves graphs='unchanged' (without clearing prefixes) on a preflight wedge.
    h_mix = _handler(
        _engine(_idle()),
        _Runners(
            _rank("failed", error="oom"),
            _rank("refused", error="low", graphs="unchanged"),
        ),
    )
    rep_umix = h_mix._handle_recapture({"args": {}})
    assert rep_umix["result"]["status"] == "failed"

    preflight_wedge_prefixes = []
    h_pw = _handler(
        _engine(_idle()),
        _Runners(_rank("wedged", error="h2d failed", graphs="unchanged")),
    )
    h_pw._forget_cached_prefixes = lambda: preflight_wedge_prefixes.append("cleared")
    rep_pw = h_pw._handle_recapture({"args": {}})
    assert rep_pw["result"]["status"] == "wedged"
    assert rep_pw["result"]["graphs"] == "unchanged"
    assert preflight_wedge_prefixes == []

    # Broken group_min inside _skip_token_bucket marks agreement_broken=True so
    # failure_told() never issues a mismatched group_agree(False) against peers.
    min_agree_calls = []
    min_world = SimpleNamespace(
        group="world",
        group_agree=lambda ok, g: (min_agree_calls.append(ok), True)[1],
        group_max_each=lambda vals, g: tuple(vals),
    )
    r_min = _runner(model_runner, monkeypatch, world=min_world)
    monkeypatch.setattr(
        model_runner,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group="dp"),
    )
    monkeypatch.setattr(
        model_runner,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=1, cpu_group=None),
    )
    monkeypatch.setattr(
        recapture_mod,
        "group_min",
        lambda val, g: (_ for _ in ()).throw(RuntimeError("dp min broken")),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (40 << 30, 80 << 30))
    r_min.rank = 0
    r_min.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2),
        hf_config=SimpleNamespace(hidden_size=6144),
    )
    r_min.capture_cudagraph = (
        lambda profile=False: model_runner.ModelRunner._skip_token_bucket(r_min, 1024)
    )
    rep_min = model_runner.ModelRunner.recapture_graphs(r_min)
    assert rep_min["status"] == "wedged"
    # Votes: preflight agree (True), post-drop vote (True), _skip_token_bucket vote (True);
    # NO mismatched False vote after group_min broke!
    assert min_agree_calls == [True, True, True]

    # Post-capture prefix-invalidation error in UtilityRecapture.handle() must
    # return a structured 'wedged' reply (never escape as a bare RuntimeError -> 409).
    h_pf = _handler(_engine(_idle()), _Runners(_rank("ok")))
    h_pf._forget_cached_prefixes = lambda: (_ for _ in ()).throw(
        RuntimeError("prefix index corrupted")
    )
    rep_pf = h_pf._handle_recapture({"args": {}})
    assert rep_pf["result"]["status"] == "wedged"
    assert rep_pf["result"]["restart_required"] is True
    assert "prefix index corrupted" in rep_pf["result"]["error"]

    # 2-rank indexer_cp.warmup_exchange fault: if rank 0 fails allocating its probe
    # tensor, rank 1 stops at before_collective (= capture_vote) before all_to_all_single.
    from atom.distributed import indexer_cp

    icp_lock = threading.Lock()
    icp_state = threading.local()
    icp_agree: dict[int, tuple[list[bool], threading.Barrier]] = {}
    icp_max: dict[int, tuple[list[tuple[int, ...]], threading.Barrier]] = {}
    all_to_all_calls: list[int] = []

    def icp_sync_agree(ok, group):
        step = getattr(icp_state, "a", 0)
        icp_state.a = step + 1
        with icp_lock:
            if step not in icp_agree:
                icp_agree[step] = ([], threading.Barrier(2, timeout=5.0))
            votes, bar = icp_agree[step]
            votes.append(bool(ok))
        bar.wait()
        return all(votes)

    def icp_sync_max(values, group):
        step = getattr(icp_state, "m", 0)
        icp_state.m = step + 1
        with icp_lock:
            if step not in icp_max:
                icp_max[step] = ([], threading.Barrier(2, timeout=5.0))
            rows, bar = icp_max[step]
            rows.append(tuple(values))
        bar.wait()
        return tuple(max(col) for col in zip(*rows))

    icp_world = SimpleNamespace(
        group="world", group_agree=icp_sync_agree, group_max_each=icp_sync_max
    )
    ri0 = _runner(model_runner, monkeypatch, world=icp_world)
    ri1 = _runner(model_runner, monkeypatch, world=icp_world)
    monkeypatch.setattr(indexer_cp, "indexer_cp_enabled", lambda: True)
    monkeypatch.setattr(indexer_cp, "get_indexer_cp_world_size", lambda: 2)
    monkeypatch.setattr(
        indexer_cp,
        "get_indexer_cp_group",
        lambda: SimpleNamespace(device_group="icp_dev"),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_to_all_single",
        lambda *a, **k: all_to_all_calls.append(1),
    )

    real_zeros = torch.zeros

    def rank0_oom_zeros(shape, **kwargs):
        if getattr(icp_state, "rank", None) == 0:
            raise RuntimeError("probe OOM on rank 0")
        return real_zeros(shape, **kwargs)

    monkeypatch.setattr(torch, "zeros", rank0_oom_zeros)
    ri0.capture_cudagraph = lambda profile=False: indexer_cp.warmup_exchange(
        "cpu", 8, ri0.capture_vote
    )
    ri1.capture_cudagraph = lambda profile=False: indexer_cp.warmup_exchange(
        "cpu", 8, ri1.capture_vote
    )
    icp_out: list[dict | None] = [None, None]

    def run_icp(i, r):
        icp_state.rank = i
        icp_out[i] = model_runner.ModelRunner.recapture_graphs(r)

    icp_threads = [
        threading.Thread(target=run_icp, args=(i, r)) for i, r in enumerate((ri0, ri1))
    ]
    for t in icp_threads:
        t.start()
    for t in icp_threads:
        t.join(timeout=5)
    assert all(not t.is_alive() for t in icp_threads)
    assert icp_out[0]["status"] == "failed" and icp_out[1]["status"] == "failed"
    assert all_to_all_calls == [], "neither rank may enter all_to_all_single"

    # Preflight KeyboardInterrupt when _agree(False) itself fails still propagates KeyboardInterrupt.
    pre_kb_calls = []

    def pre_kb_agree(ok, g):
        pre_kb_calls.append(ok)
        raise RuntimeError("preflight gloo broken")

    pre_kb_world = SimpleNamespace(
        group="world",
        group_agree=pre_kb_agree,
        group_max_each=lambda vals, g: tuple(vals),
    )
    r_pre_kb = _runner(model_runner, monkeypatch, world=pre_kb_world)
    r_pre_kb._recapture.check_can_recapture = lambda _r: (_ for _ in ()).throw(
        KeyboardInterrupt("ctrl-c preflight broken agree")
    )
    with pytest.raises(KeyboardInterrupt, match="ctrl-c preflight broken agree"):
        model_runner.ModelRunner.recapture_graphs(r_pre_kb)
    assert pre_kb_calls == [False]

    # KeyboardInterrupt inside each collective (_agree, _max_each, _min) marks
    # agreement_broken=True so failure_told() never invokes a second collective.
    for coll_name in ("_agree", "_max_each", "_min"):
        coll_calls = []
        monkeypatch.setattr(
            recapture_mod,
            "group_agree",
            lambda ok, g, c=coll_calls: (
                c.append(("agree", ok)),
                (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")),
            )[1],
        )
        monkeypatch.setattr(
            recapture_mod,
            "group_max_each",
            lambda vals, g, c=coll_calls: (
                c.append(("max_each", vals)),
                (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")),
            )[1],
        )
        monkeypatch.setattr(
            recapture_mod,
            "group_min",
            lambda val, g, c=coll_calls: (
                c.append(("min", val)),
                (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")),
            )[1],
        )
        v = recapture_mod.CaptureVoter("world")
        with pytest.raises(KeyboardInterrupt, match="ctrl-c"), v.failure_told():
            if coll_name == "_agree":
                v._agree(True)
            elif coll_name == "_max_each":
                v._max_each((0,))
            else:
                v._min(10, "dp")
        assert v.agreement_broken is True
        assert len(coll_calls) == 1, f"{coll_name} must not re-vote after interrupt"

    # Unlisted Exception inside _agree / _max_each converts to _AgreementBroken -> wedged.
    unlisted_coll_world = SimpleNamespace(
        group="world",
        group_agree=lambda ok, g: (_ for _ in ()).throw(_Unlisted("custom transport")),
        group_max_each=lambda vals, g: tuple(vals),
    )
    r_unl_coll = _runner(model_runner, monkeypatch, world=unlisted_coll_world)
    rep_unl_coll = model_runner.ModelRunner.recapture_graphs(r_unl_coll)
    assert rep_unl_coll["status"] == "wedged"


def test_pool_resident_not_double_counted_after_failed_recapture_and_wake_restores_graphs(
    model_runner, monkeypatch
):
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    gib = 1 << 30
    runner = _runner(model_runner, monkeypatch)
    runner._recapture.graph_pool_bytes = 4 * gib
    runner._recapture.pool_resident = True
    runner._recapture.check_can_recapture = types.MethodType(
        recapture_mod.RunnerRecapture.check_can_recapture, runner._recapture
    )

    # First recapture fails after dropping graphs -> pool_resident becomes False.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 * gib, 80 * gib))
    runner.capture_cudagraph = lambda profile=False: (_ for _ in ()).throw(
        RuntimeError("capture oom")
    )
    rep1 = model_runner.ModelRunner.recapture_graphs(runner)
    assert rep1["status"] == "failed"
    assert runner._recapture.pool_resident is False
    assert runner.graphs_off is True

    # Retry preflight with 4.5 GiB free (< 5 GiB needed): because pool_resident is
    # False, the dropped 4 GiB pool must NOT be counted as reclaimable -> refused!
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: (4 * gib + gib // 2, 80 * gib)
    )
    rep2 = model_runner.ModelRunner.recapture_graphs(runner)
    assert rep2["status"] == "refused" and "needed" in rep2["error"]

    # Rollout sleep/wake (or any successful capture) clears graphs_failed,
    # restores graphs_off = enforce_eager (False), records pool bytes, and sets pool_resident.
    runner._recapture.mark_capture_succeeded(runner, 6 * gib)
    assert runner._recapture.graphs_failed is None
    assert runner.graphs_off is False
    assert runner._recapture.pool_resident is True
    assert runner._recapture.graph_pool_bytes == 6 * gib

    # Engine-level degraded fault & Prometheus gauge:
    # - failed recapture sets graphs_fault='failed' and degraded_engines=1;
    # - resume where runners still report graphs_failed=True preserves fault='failed';
    # - resume where every rank captured (graphs_failed=False) clears fault & gauge.
    from atom.entrypoints.openai.metrics_setup import create_metrics_exporter

    h = _handler(_engine(_idle()), _Runners(_rank("failed", error="oom")))
    h._handle_recapture({"args": {}})
    assert h.collect_metrics()["graphs_fault"] == "failed"

    def _gauge():
        mgr = _Mgr()
        mgr.latest_metrics = {0: h.collect_metrics()}
        mgr.get_dp_router_statistics = dict
        eng = _llm(mgr)
        stats = eng.get_metrics_statistics()
        exp, _, _ = create_metrics_exporter()
        exp.update(stats)
        return stats["graphs_degraded_engines"], exp.render().decode()

    count_fail, text_fail = _gauge()
    assert count_fail == 1 and "atom:cudagraph_degraded_engines 1.0" in text_fail

    pushed: list[int] = []
    h.push_metrics = lambda: pushed.append(1)

    # Resume without recapture: runners still report graphs_failed=True -> fault stays.
    h.runner_mgr = _Runners({"graphs_failed": True}, {"graphs_failed": True})
    res_w = h._handle_resume_memory({"tags": ["weights"]})
    assert res_w == {"cmd": "resume_memory", "result": True}
    assert h.collect_metrics()["graphs_fault"] == "failed"
    assert pushed == [] and _gauge()[0] == 1

    # Partial wake (one rank failed wake capture -> graphs_failed=True): fault stays.
    h.runner_mgr = _Runners({"graphs_failed": False}, {"graphs_failed": True})
    res_part = h._handle_resume_memory({"tags": ["weights", "kv_cache"]})
    assert res_part == {"cmd": "resume_memory", "result": True}
    assert h.collect_metrics()["graphs_fault"] == "failed"
    assert pushed == [] and _gauge()[0] == 1

    # Resume RPC error on one rank: returns TP-rank error, keeps fault='failed', does not push metrics.
    h.runner_mgr = _Runners(
        {"graphs_failed": False},
        {"graphs_failed": False},
        errors={1: "wake boom"},
    )
    res_err = h._handle_resume_memory({"tags": ["weights", "kv_cache"]})
    assert "error" in res_err and "TP rank 1: wake boom" in res_err["error"]
    assert "result" not in res_err
    assert h.collect_metrics()["graphs_fault"] == "failed"
    assert pushed == []

    # Full wake where every rank recaptured (graphs_failed=False) -> clears fault,
    # pushes metrics once, and drops gauge back to 0.
    h.runner_mgr = _Runners({"graphs_failed": False}, {"graphs_failed": False})
    res_kv = h._handle_resume_memory({"tags": ["weights", "kv_cache"]})
    assert res_kv == {"cmd": "resume_memory", "result": True}
    assert h.collect_metrics()["graphs_fault"] == ""
    assert pushed == [1]
    count_ok, text_ok = _gauge()
    assert count_ok == 0 and "atom:cudagraph_degraded_engines 0.0" in text_ok

    # A wake must NOT clear a terminal "wedged" fault.
    h_wedged = _handler(_engine(_idle()), _Runners(_rank("wedged", error="timeout")))
    h_wedged._handle_recapture({"args": {}})
    wedged_pushed: list[int] = []
    h_wedged.push_metrics = lambda: wedged_pushed.append(1)
    h_wedged.runner_mgr = _Runners({"graphs_failed": False}, {"graphs_failed": False})
    h_wedged._handle_resume_memory({"tags": ["weights", "kv_cache"]})
    assert h_wedged.collect_metrics()["graphs_fault"] == "wedged"
    assert wedged_pushed == []


def test_rlhf_model_runner_resume_memory_reports_graphs_failed(monkeypatch):
    """Plain ModelRunner carries no resume_memory; RLHFModelRunner.resume_memory
    delegates to MemoryManagerMixin.resume_memory and reports graphs_failed."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load_mod:
        mr_mod = load_mod("atom.model_engine.model_runner")
        mm_mod = load_mod("atom.rollout.memory_manager")
        ext_mod = load_mod("atom.rollout.model_runner_ext")

        assert not hasattr(mr_mod.ModelRunner, "resume_memory")

        recorded: list[list[str] | None] = []
        monkeypatch.setattr(
            mm_mod.MemoryManagerMixin,
            "resume_memory",
            lambda self, tags=None: (recorded.append(tags), True)[1],
        )

        runner = ext_mod.RLHFModelRunner.__new__(ext_mod.RLHFModelRunner)
        runner._recapture = recapture_mod.RunnerRecapture()

        runner._recapture.graphs_failed = "RuntimeError('oom')"
        assert runner.resume_memory(["weights"]) == {"graphs_failed": True}

        runner._recapture.graphs_failed = None
        assert runner.resume_memory(["weights", "kv_cache"]) == {"graphs_failed": False}
        assert recorded == [["weights"], ["weights", "kv_cache"]]


def test_voter_agreement_broken_prevents_revote_on_subsequent_error(monkeypatch):
    calls = []
    monkeypatch.setattr(
        recapture_mod, "group_agree", lambda ok, g: (calls.append(ok), True)[1]
    )
    monkeypatch.setattr(
        recapture_mod,
        "group_max_each",
        lambda vals, g: (_ for _ in ()).throw(RuntimeError("gloo down")),
    )
    voter = recapture_mod.CaptureVoter("world")
    with pytest.raises(recapture_mod._AgreementBroken):
        voter._max_each((0,))
    assert voter.agreement_broken is True
    with pytest.raises(RuntimeError, match="local"), voter.failure_told():
        raise RuntimeError("local")
    assert calls == [], "must not re-vote once agreement_broken is set"
