# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A command that zeroes or frees the KV pool, or commits new
weights, first preempts what is running and afterwards drops the prefix-cache
index. Refused, it runs nothing and leaves what was running as it was.
"""

import contextlib
import pickle
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.model_engine.collective_rpc import (
    DISCARD_WEIGHT_SYNC_CMD,
    RpcResponseRouter,
    RpcResult,
    WeightReloadRefused,
)
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.engine_utility import (
    RECEIVE_WEIGHTS_RDMA_CMD,
    WEIGHT_UPDATE_UTILITY_CMDS,
    EngineUtilityHandler,
    ask_what_runners_cannot_take,
    kv_change,
)
from atom.model_engine.scheduler import (
    DecodeScheduler,
    PrefillScheduler,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence
from atom.rollout.async_engine import AsyncLLMEngine
from atom.sampling_params import SamplingParams


def _running(n, scheduler_cls=Scheduler):
    """A scheduler with *n* sequences past their prefill, decoding."""
    sched = scheduler_cls(MockConfig(num_kvcache_blocks=64))
    seqs = [
        Sequence([10 + i, 11, 12, 13, 14], 4, SamplingParams(max_tokens=40))
        for i in range(n)
    ]
    for seq in seqs:
        sched.add(seq)
    if n:
        batch, active = sched.schedule()
        sched.postprocess(
            list(active.values()),
            ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True),
            batch=batch,
        )
    assert list(sched.running) == seqs
    return sched, seqs


def _engine(scheduler, cls=EngineCore):
    engine = cls.__new__(cls)
    engine.label = "test"
    engine.scheduler = scheduler
    engine.kv_transfer_enabled = False
    engine._next_idle_kv_drain = 0.0
    engine._has_pending_utility = True
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False
    engine._generation_paused = False
    return engine


def _run(engine, cmd, args=None):
    """Drain one command through process_queue; return (reply, commands run).

    Only the runner side is stood in for: what reaches
    ``_execute_utility_command`` is recorded and answered.
    """
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=engine.scheduler)
    ran = []

    def execute(cmd, args):
        ran.append(cmd)
        reply = {"cmd": cmd}
        handler.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    handler._execute_utility_command = execute
    pending = queue.Queue()
    pending.put_nowait((cmd, {} if args is None else args))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    kind, reply = out.get_nowait()
    assert kind == "UTILITY_RESPONSE"
    return reply, ran


def _count_index_drops(monkeypatch, sched):
    drops = []
    monkeypatch.setattr(sched.block_manager, "clear_cache", lambda: drops.append(1))
    return drops


# ── what counts as a KV change ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "cmd, args, change",
    [
        ("update_weights", {"sync_id": None}, "weights"),
        ("update_weights", {"sync_id": None, "scope": "draft"}, "weights"),
        ("update_weights_shm", {"sync_id": None, "is_last": True}, "weights"),
        (
            "update_weights_shm",
            {"sync_id": None, "is_last": True, "scope": "draft"},
            "weights",
        ),
        ("update_weights_ipc", {"sync_id": None}, "weights"),
        ("update_weights_ipc", {"sync_id": None, "scope": "draft"}, "weights"),
        ("update_weights_shm", {"sync_id": None, "is_last": False}, None),
        (
            "update_weights_shm",
            {"sync_id": None, "is_last": False, "scope": "draft"},
            None,
        ),
        ("clear_kv_cache", {}, "kv"),
        ("release_memory", {"tags": ["weights", "kv_cache"]}, "kv"),
        ("release_memory", {}, "kv"),  # no tags: both, as the runner reads it
        ("resume_memory", {"tags": ["kv_cache"]}, None),
        ("release_memory", {"tags": ["weights"]}, None),
        ("start_profile", {}, None),
    ],
)
def test_what_changes_the_kv_pool(cmd, args, change):
    assert kv_change(cmd, args) == change


# ── a KV change preempts first, then drops the index ───────────────────────


@pytest.mark.parametrize(
    "cmd, args",
    [("update_weights", {"sync_id": None}), ("clear_kv_cache", {})],
)
def test_a_kv_change_preempts_what_runs_and_drops_the_index(monkeypatch, cmd, args):
    sched, seqs = _running(3)
    drops = _count_index_drops(monkeypatch, sched)

    reply, ran = _run(_engine(sched), cmd, args)

    assert "error" not in reply and ran == [cmd]
    assert not sched.running
    assert list(sched.waiting)[:3] == seqs, "they resume in the order they ran"
    assert drops == [1]


def test_preempted_sequences_recompute_their_context_when_scheduled_again():
    sched, seqs = _running(2)
    _run(_engine(sched), "update_weights", {"sync_id": None})

    batch, active = sched.schedule()

    assert batch.total_seqs_num_prefill == 2
    assert sorted(active) == sorted(seq.id for seq in seqs)
    for i, seq in enumerate(seqs):
        assert list(seq.token_ids) == [10 + i, 11, 12, 13, 14]


def test_a_non_last_bucket_leaves_what_runs(monkeypatch):
    sched, seqs = _running(2)
    drops = _count_index_drops(monkeypatch, sched)

    _run(_engine(sched), "update_weights_shm", {"sync_id": None, "is_last": False})

    assert list(sched.running) == seqs
    assert drops == []


# ── refused, nothing runs and nothing moves ────────────────────────────────


def _assert_refused(monkeypatch, sched, seqs, engine, match, cmd="update_weights"):
    drops = _count_index_drops(monkeypatch, sched)

    reply, ran = _run(engine, cmd, {"sync_id": None, "timeout": 0.05})

    assert match in reply["error"] and reply["error"].startswith("refused")
    assert ran == [], "a refused change runs nothing"
    assert list(sched.running) == seqs, "and preempts none"
    assert drops == []


def test_refused_while_a_connector_holds_a_running_sequence(monkeypatch):
    sched, seqs = _running(3)
    monkeypatch.setattr(sched, "_is_preemptable", lambda seq: seq is not seqs[1])

    _assert_refused(monkeypatch, sched, seqs, _engine(sched), "a connector holds")


def test_a_refused_direct_update_leaves_the_engine_serving(monkeypatch):
    sched, _ = _running(2)
    monkeypatch.setattr(sched, "_is_preemptable", lambda seq: False)
    engine = _engine(sched)

    reply, ran = _run(engine, "update_weights", {"sync_id": None})

    assert reply["error"].startswith("refused") and ran == []
    assert not engine._weight_sync_fenced, "it wrote nothing, so nothing to fence"


def test_a_refused_last_bucket_fails_its_sync(monkeypatch):
    sched, seqs = _running(2)
    engine = _engine(sched)
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, label="test", scheduler=sched)
    handler._execute_utility_command = lambda cmd, args: {"cmd": cmd}
    pending = queue.Queue()
    pending.put_nowait(("update_weights_shm", {"sync_id": "s1", "is_last": False}))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)
    monkeypatch.setattr(sched, "_is_preemptable", lambda seq: False)

    pending.put_nowait(("update_weights_shm", {"sync_id": "s1", "is_last": True}))
    engine._has_pending_utility = True
    handler.process_queue(pending, engine)

    assert "refused" in out.get_nowait()[1]["error"]
    assert handler._weight_sync_failure, "its first bucket was written"
    assert engine._weight_sync_fenced and list(sched.running) == seqs


def test_refused_while_a_token_is_in_the_pipeline(monkeypatch):
    sched, seqs = _running(2)
    # The pipeline's in-flight token (PP is undeferred; a deferred hold is
    # landed by `flush_owed_output` before the preemption instead).
    sched.is_deferred_out = False
    sched._inflight_token_block.add(seqs[0].id)

    _assert_refused(monkeypatch, sched, seqs, _engine(sched), "in the pipeline")


def test_kv_work_started_by_landing_owed_output_is_drained_first():
    """Landing a held request's owed output can hand it off and so start a
    KV send; the change waits for that send like any other, before the
    preemption, instead of only for what was in flight before the flush."""
    sched, seqs = _running(2)
    held = seqs[0]
    sched._inflight_token_block.add(held.id)
    engine = _engine(sched)
    events, pending = [], []

    def flush(name, wait_out):
        events.append(name)
        return ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True)

    def land(seqs_, out, batch):
        # The held request lands and hands off: its send is now in flight.
        sched._inflight_token_block.discard(held.id)
        sched.running.remove(held)
        events.append("landed")
        pending.extend([True, True, True])

    def has_pending():
        events.append("poll")
        return pending.pop(0) if pending else False

    engine.runner_mgr = SimpleNamespace(call_func=flush)
    engine._postprocess = land
    engine.has_pending_kv_work = has_pending
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: events.append(
        "advance"
    )
    engine.prepare_kv_change(weights=False, deadline=time.monotonic() + 5)

    landed = events.index("landed")
    assert events.count("advance") == 2 and events.index("advance") > landed
    assert events[-1] == "poll" and not sched.running


def test_the_wait_completes_the_last_checkpoint_copies():
    """No `schedule()` runs while the change waits: a save held for a store
    the last forward began (ATOM_SCHED_SAVE_PENDING_CKPT) is pending until
    that copy completes, so the wait completes it before each drain."""
    sched, _ = _running(0)
    engine = _engine(sched)
    events, landed = [], []

    def complete():
        events.append("complete")
        landed.append(True)

    sched.block_manager.complete_previous_checkpoint_batch = complete
    engine.has_pending_kv_work = lambda: not landed
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: events.append(
        "advance"
    )
    engine.prepare_kv_change(weights=False, deadline=time.monotonic() + 5)
    assert events == ["complete", "advance"]


def test_refused_while_remote_kv_is_parked(monkeypatch):
    sched, seqs = _running(2)
    sched._num_parked_remote_kv = 1

    _assert_refused(monkeypatch, sched, seqs, _engine(sched), "wait for remote KV")


def test_refused_while_kv_transfers_stay_in_flight(monkeypatch):
    sched, seqs = _running(2)
    engine = _engine(sched)
    polled = []
    engine.has_pending_kv_work = lambda: True
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: polled.append(
        dispatch_new
    )

    _assert_refused(monkeypatch, sched, seqs, engine, "still in flight")
    assert polled and not any(polled), "reported back, nothing new started"


def test_waits_for_kv_transfers_to_report_back(monkeypatch):
    sched, _ = _running(2)
    engine = _engine(sched)
    pending = [True, True, False]
    engine.has_pending_kv_work = lambda: pending.pop(0)
    engine._advance_idle_kv_transfer = lambda dispatch_new=True: None

    _, ran = _run(engine, "clear_kv_cache", {"timeout": 5})

    assert ran == ["clear_kv_cache"] and not sched.running


@pytest.mark.parametrize("scheduler_cls", [DecodeScheduler, PrefillScheduler])
def test_a_disaggregated_engine_refuses_with_requests_in_flight(
    monkeypatch, scheduler_cls
):
    # A decode engine's prompts were prefilled by the prefill engine: preempted,
    # a request would wait for a PrefillDone that is not coming again.
    sched = scheduler_cls(MockConfig(num_kvcache_blocks=64))
    sched.add(Sequence([1, 2, 3, 4], 4, SamplingParams(max_tokens=8)))

    reply, ran = _run(_engine(sched), "clear_kv_cache", {"timeout": 0.05})

    assert "cannot recompute" in reply["error"] and ran == []


@pytest.mark.parametrize("scheduler_cls", [DecodeScheduler, PrefillScheduler])
def test_a_disaggregated_engine_with_nothing_in_flight_changes(scheduler_cls):
    sched = scheduler_cls(MockConfig(num_kvcache_blocks=64))

    _, ran = _run(_engine(sched), "clear_kv_cache")

    assert ran == ["clear_kv_cache"]


# ── an offload tier must drop what it keeps ────────────────────────────────


def test_an_offload_tier_cannot_drop_its_store_until_it_says_so():
    assert not KVConnectorSchedulerBase.drop_cached_kv(SimpleNamespace(is_offload=True))
    assert KVConnectorSchedulerBase.drop_cached_kv(SimpleNamespace(is_offload=False))


def test_a_weight_change_is_refused_with_an_offload_tier_a_kv_change_is_not():
    sched = Scheduler(MockConfig(num_kvcache_blocks=64))
    sched.kv_connector = SimpleNamespace(drop_cached_kv=lambda: False)

    reply, ran = _run(_engine(sched), "update_weights", {"sync_id": None})
    assert "cannot drop KV computed with the old weights" in reply["error"]
    assert ran == []

    reply, ran = _run(_engine(sched), "clear_kv_cache")
    assert ran == ["clear_kv_cache"], "the weights stay, so its KV does too"


# ── through CoreManager: a refusal fences only what wrote ──────────────────


class _Runners:
    """The TP ranks of one engine, each applying whatever it is sent, and
    reporting *unavailable* when asked what it supports.

    With *unasked* the engine was not told at startup. Of its *ranks*, those in
    *refusing* refuse every update before writing, with *refusal*, as a
    runner whose model a reload cannot rewrite does; unless *marked* is
    false, when only their error's text says so.
    """

    def __init__(
        self,
        unavailable=None,
        unasked=False,
        refusal=None,
        refusing=(),
        ranks=1,
        marked=True,
        features=(),
    ):
        self.unavailable = unavailable or {}
        self.unasked = unasked
        self.refusal = refusal
        self.refusing = set(refusing)
        self.ranks = ranks
        self.marked = marked
        self.features = features
        self.calls = []

    def utility_rpc(self, method, payload, timeout=300.0):
        if method == "get_worker_capabilities":
            assert not self.unasked, "asked on a sync's path, not at startup"
            return [
                RpcResult(
                    payload.request_id,
                    rank,
                    value={"features": self.features, "unavailable": self.unavailable},
                )
                for rank in range(self.ranks)
            ]
        self.calls.append((method, payload))
        if method not in WEIGHT_UPDATE_UTILITY_CMDS:
            return [
                RpcResult(payload.request_id, r, value=1) for r in range(self.ranks)
            ]
        refused = WeightReloadRefused(self.refusal)
        error = f"{type(refused).__name__}: {refused}"

        def reply(rank):
            if rank in self.refusing:
                marked = {"refused_before_writing": True} if self.marked else {}
                return RpcResult(payload.request_id, rank, error=error, **marked)
            return RpcResult(payload.request_id, rank, value=1)

        return [reply(rank) for rank in range(self.ranks)]


def _manager(engine_count):
    mgr = object.__new__(CoreManager)
    mgr.label = "test-mgr"
    mgr.control_sockets = [object() for _ in range(engine_count)]
    mgr.pp_size = 1
    mgr._rpc_router = RpcResponseRouter()
    mgr._drain_lock = threading.Lock()
    mgr._group_command_lock = threading.Lock()
    mgr._engine_failed = threading.Event()
    mgr._callbacks_lock = threading.Lock()
    mgr._closed = mgr.keep_finished_outputs = False
    mgr._seq_id_to_callback, mgr._flush_stream_batch_fn = {}, None
    mgr._weight_sync_lock = threading.RLock()
    mgr._weight_sync_context = threading.local()
    mgr._weight_sync_dispatch_token = object()
    mgr._rpc_ranks_per_engine = 1
    mgr._weight_syncs_unavailable = {}
    mgr.max_pool_tokens = None
    mgr._dp_session_affinity_enabled = False
    return mgr


def _wired(schedulers, runners=None):
    """A CoreManager whose DP engines are real utility handlers over
    *schedulers*, each control message delivered and answered in order."""
    mgr = _manager(len(schedulers))
    engines = [_engine(sched) for sched in schedulers]
    runners = runners or [_Runners() for _ in schedulers]
    for engine, runner in zip(engines, runners):
        engine.runner_mgr = runner
        engine.output_queue = queue.Queue()
        engine._init_utility_handler(
            {} if runner.unasked else ask_what_runners_cannot_take(runner, engine.label)
        )

    def send(dp_rank, payload, copy=False):
        _, body = pickle.loads(payload)
        body = dict(body)
        pending = queue.Queue()
        pending.put_nowait((body.pop("cmd"), body))
        engine = engines[dp_rank]
        engine._has_pending_utility = True
        engine.utility_handler.process_queue(pending, engine)
        while not engine.output_queue.empty():
            kind, reply = engine.output_queue.get_nowait()
            if kind == "UTILITY_RESPONSE":
                mgr._route_utility_response(dp_rank, reply)

    mgr._send_control = send
    return mgr, engines


def _update(mgr):
    mgr.broadcast_utility_command_sync("update_weights", named_tensors=[], timeout=5)


def test_kv_sleep_holds_reprefill_until_kv_wakes():
    sched, seqs = _running(1)
    mgr, (engine,) = _wired([sched])
    send = mgr.broadcast_utility_command_sync
    send("release_memory", tags=["kv_cache"])
    assert engine._is_engine_held() and list(sched.waiting) == seqs
    assert not engine._weight_sync_fenced

    send("pause_generation")
    send("resume_generation")
    send("resume_memory", tags=["weights"])
    _update(mgr)
    assert engine._is_engine_held()

    send("resume_memory", tags=["kv_cache"])
    assert not engine._is_engine_held()
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 1 and list(active.values()) == seqs


def test_kv_wake_does_not_resume_weights_a_fence_or_a_pause():
    mgr, (engine,) = _wired([_running(0)[0]])
    send = mgr.broadcast_utility_command_sync
    send("release_memory")  # both
    send("resume_memory", tags=["kv_cache"])
    assert engine._is_rl_weights_offloaded and engine._weight_sync_fenced
    _update(mgr)
    assert engine._is_rl_weights_offloaded and engine._is_engine_held()
    send("pause_generation")
    send("resume_memory")
    assert engine._is_engine_held()
    send("resume_generation")
    assert not engine._is_engine_held()


def test_partial_kv_release_and_failed_wake_hold_until_every_rank_resumes(monkeypatch):
    runner = _Runners(ranks=2)
    mgr, (engine,) = _wired([_running(1)[0]], [runner])
    send = mgr.broadcast_utility_command_sync
    with monkeypatch.context() as patch:
        patch.setattr(
            runner,
            "utility_rpc",
            lambda method, payload, timeout: [
                RpcResult(payload.request_id, 0, value=True),
                RpcResult(payload.request_id, 1, error="failed"),
            ],
        )
        for cmd in ("release_memory", "resume_memory"):
            with pytest.raises(RuntimeError, match="TP rank 1"):
                send(cmd, tags=["kv_cache"])
            assert engine._is_engine_held()
    send("resume_memory")
    assert not engine._is_engine_held()


def test_a_shared_cache_prefill_engine_releases_kv():
    # An unrestricted runner can release even without scheduler.config.
    runner = _Runners()
    mgr, (engine,) = _wired([_running(0, PrefillScheduler)[0]], [runner])
    mgr.broadcast_utility_command_sync("release_memory", tags=["kv_cache"])
    assert [cmd for cmd, _ in runner.calls] == ["release_memory"]
    assert engine._is_engine_held()


@pytest.mark.parametrize("scheduler_cls", [Scheduler, PrefillScheduler])
def test_a_kv_release_the_runners_rule_out_is_refused_without_preemption(scheduler_cls):
    sched, seqs = _running(1 if scheduler_cls is Scheduler else 0, scheduler_cls)
    runner = _Runners({"kv_release": "DeepSeek-V4.1's arena"})
    rollout = AsyncLLMEngine.__new__(AsyncLLMEngine)
    rollout.core_mgr, (engine,) = _wired([sched], [runner])

    for level in (1, 2):
        with pytest.raises(
            RuntimeError, match="cannot release KV memory: DeepSeek-V4.1"
        ):
            rollout.sleep(level=level)
    assert not runner.calls  # No earlier clear, nor a later weight release.
    assert list(sched.running) == seqs and not engine._is_engine_held()
    rollout.core_mgr.broadcast_utility_command_sync("release_memory", tags=["weights"])
    assert [cmd for cmd, _ in runner.calls] == ["release_memory"]


def test_prefill_refuses_weight_release_during_a_sync_without_scheduler_config():
    scheduler, _ = _running(0, PrefillScheduler)
    runner = _Runners()
    mgr, (engine,) = _wired([scheduler], [runner])
    with mgr.weight_sync_session():
        _bucket(mgr, is_last=False)
        with pytest.raises(RuntimeError, match="during a weight sync"):
            mgr.broadcast_utility_command_sync("release_memory", tags=["weights"])
        _bucket(mgr, is_last=True)
    assert all(cmd != "release_memory" for cmd, _ in runner.calls)
    assert not engine._is_engine_held()


def test_resident_sleep_can_keep_weights_the_runners_cannot_reload():
    runner = _Runners({"weight_reload": "unreloadable weights"}, features=())
    rollout = AsyncLLMEngine.__new__(AsyncLLMEngine)
    sched, seqs = _running(1)
    rollout.core_mgr, (engine,) = _wired([sched], [runner])
    rollout.core_mgr._record_ready_payload(engine._ready_payload())
    rollout.sleep(level=2)
    assert [cmd for cmd, _ in runner.calls] == ["release_memory"]
    assert set(runner.calls[0][1].args[0]) == {"kv_cache", "weights"}
    rollout.wake_up()
    assert not engine._is_engine_held()
    assert list(sched.schedule()[1].values()) == seqs


@pytest.mark.parametrize("discard", [False, True])
def test_missing_release_reply_fences_only_a_possible_discard(monkeypatch, discard):
    sched, seqs = _running(1)
    features = ("weight_reload", "weight_release") if discard else ("weight_reload",)
    runner = _Runners(features=features)
    mgr, (engine,) = _wired([sched], [runner])

    def late(method, payload, timeout):
        assert method == "release_memory"
        return [RpcResult(payload.request_id, 0, error="late release")]

    with monkeypatch.context() as patch:
        patch.setattr(runner, "utility_rpc", late)
        with pytest.raises(RuntimeError, match="late release"):
            mgr.broadcast_utility_command_sync("release_memory")
    assert engine._is_engine_held() and list(sched.waiting) == seqs
    mgr.broadcast_utility_command_sync("resume_memory")
    assert engine._is_engine_held() == engine._rl_weights_inconsistent == discard
    if discard:
        _update(mgr)
    assert not engine._is_engine_held()
    assert list(sched.schedule()[1].values()) == seqs


@pytest.mark.parametrize("scheduler_cls", [Scheduler, PrefillScheduler])
def test_weight_release_refusal_precedes_preemption(scheduler_cls):
    sched, seqs = _running(1 if scheduler_cls is Scheduler else 0, scheduler_cls)
    reason = "unreloadable weights"
    runner = _Runners({"weight_reload": reason, "weight_release": reason})
    rollout = AsyncLLMEngine.__new__(AsyncLLMEngine)
    rollout.core_mgr, (engine,) = _wired([sched], [runner])
    # Bypass the frontend pre-check. Each engine must still refuse locally.
    for tags in (["weights"], ["kv_cache", "weights"], None):
        with pytest.raises(RuntimeError, match="cannot reload"):
            rollout.core_mgr.broadcast_utility_command_sync(
                "release_memory", **({} if tags is None else {"tags": tags})
            )
    assert not runner.calls
    assert list(sched.running) == seqs and not engine._is_engine_held()
    assert not engine._weight_sync_fenced

    rollout.sleep(level=1)
    assert [cmd for cmd, _ in runner.calls] == ["release_memory"]


def test_a_refused_update_fences_no_engine(monkeypatch):
    """CoreManager answers the refusal with DISCARD on every engine. None of
    them wrote, so all of them keep serving the weights they hold."""
    schedulers = [_running(2)[0], _running(2)[0]]
    for sched in schedulers:
        monkeypatch.setattr(sched, "_is_preemptable", lambda seq: False)
    mgr, engines = _wired(schedulers)

    with pytest.raises(RuntimeError, match="refused"):
        _update(mgr)

    assert not any(e._weight_sync_fenced or e._rl_weights_inconsistent for e in engines)


def test_a_peer_that_wrote_stays_fenced_until_the_next_sync(monkeypatch):
    refusing, writing = _running(2)[0], _running(2)[0]
    monkeypatch.setattr(refusing, "_is_preemptable", lambda seq: False)
    mgr, (refused, wrote) = _wired([refusing, writing])

    with pytest.raises(RuntimeError, match="refused"):
        _update(mgr)

    assert not refused._weight_sync_fenced
    assert wrote._weight_sync_fenced and wrote._rl_weights_inconsistent

    monkeypatch.setattr(refusing, "_is_preemptable", lambda seq: True)
    _update(mgr)

    assert not any(e._weight_sync_fenced for e in (refused, wrote))


def test_a_sync_the_runners_cannot_reload_is_refused_before_it_writes():
    """The engine asks its runners first, so a model they cannot rewrite in
    place is refused with nothing preempted or written, and no engine is
    fenced for it."""
    reason = "the model attends through MLA"
    schedulers = [_running(2)[0], _running(2)[0]]
    runners = [_Runners({"weight_reload": reason}) for _ in schedulers]
    mgr, engines = _wired(schedulers, runners)

    with pytest.raises(RuntimeError, match=reason):
        _update(mgr)

    assert not any(e._weight_sync_fenced or e._rl_weights_inconsistent for e in engines)
    assert all(len(sched.running) == 2 for sched in schedulers)
    assert [cmd for r in runners for cmd, _ in r.calls] == [DISCARD_WEIGHT_SYNC_CMD] * 2


def test_a_later_stage_can_veto_a_reload_or_sleep_before_the_head_runs():
    reason = "1 parameter(s) are held in a format a full-precision write cannot produce"
    schedulers = [_running(2)[0], _running(2)[0]]
    runners = [
        _Runners(features=("weight_reload", "weight_release")),
        _Runners({"weight_reload": reason, "weight_release": reason}),
    ]
    mgr, engines = _wired(schedulers, runners)
    mgr.pp_size = 2
    for engine in engines:
        mgr._record_ready_payload(engine._ready_payload())

    with pytest.raises(RuntimeError, match="refused before any engine ran it"):
        _update(mgr)

    rollout = AsyncLLMEngine.__new__(AsyncLLMEngine)
    rollout.core_mgr = mgr
    with pytest.raises(RuntimeError, match="before releasing anything"):
        rollout.sleep(level=2)

    assert [runner.calls for runner in runners] == [[], []]
    assert not any(e._is_engine_held() or e._rl_weights_inconsistent for e in engines)


def test_checkpoint_ipc_uses_its_own_capability_at_both_gates():
    runner = _Runners({"weight_reload": "cannot requantize gate.tid2eid"})
    mgr, (engine,) = _wired([_running(0)[0]], [runner])
    mgr._record_ready_payload({"weight_syncs_unavailable": runner.unavailable})
    with mgr.weight_sync_session():
        for last in (False, True):
            mgr.broadcast_utility_command_sync(
                "update_weights_ipc", is_checkpoint_format=True, is_last=last, timeout=5
            )
        # A full-precision update asks for the full-precision reload, which
        # the runners' report refuses: CoreManager refuses it before sending.
        with pytest.raises(RuntimeError, match="gate.tid2eid"):
            mgr.broadcast_utility_command_sync("update_weights_ipc", timeout=5)
    assert [method for method, _ in runner.calls] == ["update_weights_from_ipc"] * 2
    assert all(payload.kwargs["is_checkpoint_format"] for _, payload in runner.calls)
    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)


@pytest.mark.parametrize("ready", [True, False])
def test_checkpoint_refusal_before_writing_at_manager_or_engine(ready):
    runner = _Runners({"checkpoint_format_weight_update": "unsupported layout"})
    mgr, (engine,) = _wired([_running(2)[0]], [runner])
    if ready:
        mgr._record_ready_payload({"weight_syncs_unavailable": runner.unavailable})
    with pytest.raises(RuntimeError, match="unsupported layout"):
        mgr.broadcast_utility_command_sync(
            "update_weights_ipc", is_checkpoint_format=True, timeout=5
        )
    assert [cmd for cmd, _ in runner.calls] == (
        [] if ready else [DISCARD_WEIGHT_SYNC_CMD]
    )
    assert len(engine.scheduler.running) == 2
    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)


@pytest.mark.parametrize("cmd", ["update_weights", "update_weights_shm"])
def test_a_checkpoint_format_flag_on_another_update_is_not_read(cmd):
    """Only an IPC bucket carries the checkpoint's own tensors: a direct or
    SHM update with the flag is checked, and sent, as a full-precision one."""
    runner = _Runners({"checkpoint_format_weight_update": "pipeline_parallel_size=2"})
    mgr, (engine,) = _wired([_running(0)[0]], [runner])
    mgr._record_ready_payload({"weight_syncs_unavailable": runner.unavailable})
    mgr.broadcast_utility_command_sync(cmd, is_checkpoint_format=True, timeout=5)
    ((_, payload),) = runner.calls
    assert "is_checkpoint_format" not in payload.kwargs
    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)


def test_an_engine_says_what_a_prefix_resume_needs_when_ready():
    """DP routing's process builds no BlockManager: the engine sends it."""
    core = object.__new__(EngineCore)
    block_manager = SimpleNamespace(max_pool_tokens=64, prefix_resume="resume")
    core.scheduler = SimpleNamespace(block_manager=block_manager)
    core.utility_handler = EngineUtilityHandler(None, None)

    assert core._ready_payload() == {
        "max_pool_tokens": 64,
        "prefix_resume": "resume",
    }


def test_a_refusal_the_engines_were_not_told_of_fences_no_engine():
    """Not told at startup, each engine sent the update and its runners
    refused it before writing. DISCARD found every fence up and kept it, for
    good: the refusal is the model's, and so is every later one."""
    reason = "the model attends through MLA"
    schedulers = [_running(2)[0], _running(2)[0]]
    runners = [_Runners(unasked=True, refusal=reason, refusing={0}) for _ in schedulers]
    mgr, engines = _wired(schedulers, runners)

    for _ in range(2):
        with pytest.raises(RuntimeError, match=reason):
            _update(mgr)
        assert not any(
            e._weight_sync_fenced or e._rl_weights_inconsistent for e in engines
        )


def test_a_stream_refused_by_runners_the_engine_did_not_ask_fences_nothing():
    reason = "the model attends through MLA"
    runner = _Runners(unasked=True, refusal=reason, refusing={0})
    mgr, (engine,) = _wired([_running(2)[0]], [runner])

    with pytest.raises(RuntimeError, match=reason):
        mgr.broadcast_utility_command_sync(
            RECEIVE_WEIGHTS_RDMA_CMD, timeout=5, group_name="g", version=3
        )

    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)


def test_an_engine_one_of_whose_ranks_wrote_stays_fenced():
    """Rank 1 wrote what rank 0 refused, so the weights are not whole."""
    runner = _Runners(unasked=True, refusal="rank 0 only", refusing={0}, ranks=2)
    mgr, (engine,) = _wired([_running(2)[0]], [runner])

    with pytest.raises(RuntimeError, match="rank 0 only"):
        _update(mgr)

    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent


def test_an_error_that_only_reads_like_a_refusal_keeps_the_fence():
    """Read off the text, any error that began with the refusal's name took
    the fence down, whatever had been written."""
    runner = _Runners(unasked=True, refusal="MLA", refusing={0}, marked=False)
    mgr, (engine,) = _wired([_running(2)[0]], [runner])

    with pytest.raises(RuntimeError, match="MLA"):
        _update(mgr)

    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent


def test_a_weight_stream_the_runners_cannot_take_is_drained_and_fences_nothing():
    """The trainer broadcasts regardless, so the runners still take the
    stream in, told to discard it; the engine keeps serving what it holds."""
    reason = "pipeline_parallel_size=2"
    runner = _Runners({"rdma_weight_receive": reason})
    mgr, (engine,) = _wired([_running(2)[0]], [runner])

    with pytest.raises(RuntimeError, match=reason):
        mgr.broadcast_utility_command_sync(
            RECEIVE_WEIGHTS_RDMA_CMD, timeout=5, group_name="g", version=3
        )

    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)
    assert len(engine.scheduler.running) == 2
    (drain, drained), (discard, _) = runner.calls
    assert (drain, drained.kwargs) == (
        RECEIVE_WEIGHTS_RDMA_CMD,
        {"refusal": reason, "committed_version": None},
    )
    assert discard == DISCARD_WEIGHT_SYNC_CMD


# ── a pipeline: the head and a later stage running its own loop ────────────


class _Wire:
    """The PP transport between a head and its one later stage, in memory."""

    def __init__(self):
        self.metadata = queue.Queue()
        self.completions = queue.Queue()

    def send_metadata(self, batch):
        self.metadata.put(batch)

    def recv_metadata(self, timeout_ms):
        try:
            return self.metadata.get(timeout=timeout_ms / 1000)
        except queue.Empty:
            return None

    def send_completion(self, req_ids, fwd_out=None):
        self.completions.put((list(req_ids), fwd_out))

    def recv_completion(self, timeout_ms):
        try:
            return self.completions.get(timeout=timeout_ms / 1000)
        except queue.Empty:
            return None


class _StageRunners(_Runners):
    """A later stage's TP ranks, which also run the forwards they are sent."""

    def call_func(self, name, *args, wait_out=False):
        return None


class _Replies:
    """A later stage's output queue: its replies go straight to *mgr*."""

    def __init__(self, mgr, engine_index):
        self.mgr, self.engine_index = mgr, engine_index

    def put_nowait(self, item):
        # The output loop exits as soon as it sends SHUTDOWN.
        if item[0] == "UTILITY_RESPONSE" and not self.mgr._engine_failed.is_set():
            self.mgr._route_utility_response(self.engine_index, item[1])


def _middle_chunk(req_id):
    """A prefill chunk in flight whose acknowledgement the head waits for."""
    return SimpleNamespace(
        req_ids=[req_id],
        connector_meta_output=None,
        pp_completion_ack=True,
        total_seqs_num_decode=0,
        total_seqs_num_prefill=1,
        is_final_chunk=[False],
        produces_output=lambda: False,
    )


def _launch(head, wire, req_id):
    """What `_pp_head_step` leaves behind for one batch it sent down."""
    batch = _middle_chunk(req_id)
    wire.send_metadata(batch)
    head._in_flight.append((batch, {}, False))


def _bucket(mgr, *, is_last):
    mgr.broadcast_utility_command_sync(
        "update_weights_shm", shm_name="s", bucket_meta={}, is_last=is_last, timeout=5
    )


def _stage_settled(mgr):
    """Stage 1 replies before it records a command's effect. It runs commands
    in order, so its reply to a later one means the earlier one is recorded."""
    mgr._broadcast_and_wait("is_sleeping", 5, _ranks=[1])


@contextlib.contextmanager
def _pipeline(sched, *, stage_runs=True):
    """A PP=2 engine under a real CoreManager: the head's commands are run in
    the caller's thread; stage 1 runs `_downstream_busy_loop` on its own,
    fenced or held as its real utility handler leaves it."""
    mgr = _manager(2)
    mgr.pp_size = 2
    wire = _Wire()
    head = _engine(sched, PPEngineCoreProc)
    stage = _engine(_running(0)[0], PPEngineCoreProc)
    for engine, is_head in ((head, True), (stage, False)):
        engine.is_head, engine.is_last = is_head, not is_head
        engine.pp_size = engine.pp_max_inflight = 2
        engine._stages_push_load_terminals = False
        engine.pp_transport = wire
        engine._pp_kv_aggregator = None
        engine._has_pending_utility = False
    head._in_flight = deque()
    head._pending_prefix_hash = deque()
    head._defer_prefix_hash = sched.block_manager.enable_prefix_caching
    head.runner_mgr = _StageRunners()
    head.output_queue = queue.Queue()
    head._poll_kv_transfer_progress = lambda: None
    head._poll_dynamic_chunking_calibration = lambda: None
    head._advance_idle_kv_transfer = lambda dispatch_new=True: None
    head.utility_handler = EngineUtilityHandler(
        _Runners(), head.output_queue, scheduler=sched
    )
    stage.runner_mgr = _StageRunners()
    stage.utility_handler = EngineUtilityHandler(
        stage.runner_mgr, _Replies(mgr, 1), label="stage1", scheduler=stage.scheduler
    )
    stage.utility_handler.push_metrics = lambda **_: None
    stage.utility_queue = queue.Queue()
    stage.received = []
    stop = threading.Event()
    stage.pull_and_process_input_queue = stop.is_set

    def send(engine_index, payload, copy=False):
        _, body = pickle.loads(payload)
        body = dict(body)
        cmd = body.pop("cmd")
        if engine_index == 1:
            stage.received.append(cmd)
            stage.utility_queue.put_nowait((cmd, body))
            stage._has_pending_utility = True
            return
        pending = queue.Queue()
        pending.put_nowait((cmd, body))
        head._has_pending_utility = True
        head.utility_handler.process_queue(pending, head)
        while not head.output_queue.empty():
            kind, reply = head.output_queue.get_nowait()
            if kind == "UTILITY_RESPONSE":
                mgr._route_utility_response(0, reply)

    mgr._send_control = send
    errors = []

    def run_stage():
        try:
            stage._downstream_busy_loop()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            errors.append(exc)

    thread = threading.Thread(target=run_stage, daemon=True)
    stage.run = thread.start
    if stage_runs:
        stage.run()
    try:
        yield mgr, head, stage, wire
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=5)
    if errors:
        raise errors[0]


def _prefilling():
    """A PP head's scheduler with one prompt that takes several chunks."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=64,
            max_model_len=256,
            max_num_batched_tokens=16,
            pipeline_parallel_size=2,
            enable_prefix_caching=True,
        )
    )
    sched.add(Sequence(list(range(10, 110)), 4, SamplingParams(max_tokens=4)))
    return sched


def test_the_pp_head_waits_for_middle_chunks_the_last_stage_has_not_run():
    """A middle chunk has no output, so only its ack shows the head that the
    last stage has run it. Retired on sending, the chunks left the head's
    pipeline looking empty while stage 1 had yet to run them."""
    sched = _prefilling()
    with _pipeline(sched, stage_runs=False) as (mgr, head, stage, wire):
        head._pp_head_step()
        assert wire.metadata.qsize() == 2

        with pytest.raises(RuntimeError, match="2 batch"):
            head._drain_pipeline(time.monotonic() + 0.2)

        stage.run()
        send = mgr.broadcast_utility_command_sync
        send("release_memory", tags=["kv_cache"], timeout=5)
        assert not head._in_flight and wire.metadata.empty()
        send("resume_memory", tags=["kv_cache"], timeout=5)

        # The same sequence now owns a new block table. Filing its two old
        # chunks here would give a follower 32 cached tokens after only 16.
        batch, seqs = sched.schedule()
        head._flush_pending_prefix_hashes()
        sched.register_prefill_hashes(batch, seqs.values())
        follower = Sequence(list(range(10, 50)), 4, SamplingParams(max_tokens=4))
        assert sched.block_manager.can_allocate(follower) == 4


def test_a_later_stage_fenced_by_a_sync_forwards_nothing():
    """Why the head must empty the pipeline before stage 1 hears of a sync:
    once fenced, stage 1 forwards nothing, and what the head sent stays."""
    with (
        _pipeline(_running(2)[0]) as (mgr, head, stage, wire),
        mgr.weight_sync_session(),
    ):
        _bucket(mgr, is_last=False)
        assert stage._weight_sync_fenced
        _launch(head, wire, req_id=7)

        with pytest.raises(RuntimeError, match="still in the pipeline"):
            head._drain_pipeline(time.monotonic() + 0.3)
        assert wire.metadata.qsize() == 1


def test_a_pp_sync_empties_the_pipeline_before_the_later_stage_fences():
    sched, _ = _running(2)
    with _pipeline(sched) as (mgr, head, stage, wire):
        _launch(head, wire, req_id=7)
        _launch(head, wire, req_id=8)
        with mgr.weight_sync_session():
            _bucket(mgr, is_last=False)
            assert not head._in_flight
            assert stage._weight_sync_fenced
            with pytest.raises(RuntimeError, match="during a weight sync"):
                mgr.broadcast_utility_command_sync("release_memory")
            _bucket(mgr, is_last=True)

    assert not (head._weight_sync_fenced or stage._weight_sync_fenced)
    assert not sched.running
    assert stage.received == [
        "update_weights_shm",
        "update_weights_shm",
        "finish_weight_sync",
    ]


def test_pp_sleep_drains_the_pipeline_and_wake_reaches_all_stages_together():
    sched, _ = _running(2)
    with _pipeline(sched) as (mgr, head, stage, wire):
        send = mgr.broadcast_utility_command_sync
        _launch(head, wire, req_id=7)
        send("resume_memory", timeout=5)
        assert "resume_memory" not in stage.received and head._in_flight

        send("release_memory", timeout=5)
        assert not head._in_flight and not sched.running
        assert mgr._utility_phases("resume_memory", {}) == [range(2)]
        send("resume_memory", tags=["kv_cache"], timeout=5)
        assert head._is_rl_weights_offloaded
        send("resume_memory", tags=["weights"], timeout=5)
    assert stage.received.count("resume_memory") == 2
    for engine in (head, stage):
        assert not engine._is_rl_kv_offloaded and not engine._is_rl_weights_offloaded


def test_pp_head_waits_for_downstream_wake_reply_before_restarting(monkeypatch):
    sched, seqs = _running(1)
    with _pipeline(sched) as (mgr, head, stage, _):
        send = mgr.broadcast_utility_command_sync
        send("release_memory", tags=["kv_cache"], timeout=5)

        def late_reply(method, payload, timeout):
            assert timeout > 0  # TP dispatch must still enqueue the vote.
            return [RpcResult(payload.request_id, 0, error="late reply")]

        with monkeypatch.context() as patch:
            # The command arrives after the coordinator's wall-clock deadline.
            patch.setattr(
                "atom.model_engine.engine_utility.time",
                SimpleNamespace(time=lambda: float("inf"), monotonic=time.monotonic),
            )
            patch.setattr(stage.runner_mgr, "utility_rpc", late_reply)
            with pytest.raises(RuntimeError, match="late reply"):
                send("resume_memory", tags=["kv_cache"], timeout=5)
        # The head has a pending wake. A stale confirmation cannot finish it.
        with pytest.raises(RuntimeError, match="no matching pipeline wake"):
            mgr._broadcast_and_wait("finish_pp_wake", 5, _ranks=[0], wake_id="stale")
        assert head._is_engine_held() and stage._is_engine_held()
        send("resume_memory", tags=["kv_cache"], timeout=5)
    assert not head._is_engine_held() and not stage._is_engine_held()
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 1 and list(active.values()) == seqs


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_partial_pipeline_wake_send_stops_the_engine(monkeypatch, error):
    with _pipeline(_running(1)[0]) as (mgr, head, stage, _):
        call = mgr.broadcast_utility_command_sync
        call("release_memory", tags=["kv_cache"])
        send = mgr._send_control
        stopped, ended = [], []
        reached = []
        failure = error("stage unreachable")
        mgr._register_callbacks([SimpleNamespace(id=7, stream_callback=ended.append)])

        def fail_after_head(rank, payload, copy=False):
            _, args = pickle.loads(payload)
            if args["cmd"] == "resume_memory":
                if rank == 1:
                    raise failure
                reached.append(rank)
            send(rank, payload, copy=copy)

        monkeypatch.setattr(mgr, "_send_control", fail_after_head)
        monkeypatch.setattr(mgr, "close", lambda: stopped.append(True))
        with pytest.raises(error) as caught:
            call("resume_memory", tags=["kv_cache"])
        assert caught.value is failure and stopped == [True] and reached == [0]
        assert [output.request_id for output in ended] == [7]
        assert head._is_engine_held() and stage._is_engine_held()
        with pytest.raises(RuntimeError, match="restart the engine"):
            call("resume_memory", tags=["kv_cache"])
        assert "resume_memory" not in stage.received


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_pipeline_wake_fails_if_a_stage_cannot_dispatch_to_workers(monkeypatch, error):
    failure = error("worker queue unavailable")
    stopped = []

    def fail(method, payload, timeout):
        assert method == "resume_memory"
        raise failure

    # The stage itself receives the command, but its workers never vote.
    with pytest.raises(error) as caught, _pipeline(_running(1)[0]) as pipeline:
        mgr, head, stage, _ = pipeline
        send = mgr.broadcast_utility_command_sync
        send("release_memory", tags=["kv_cache"], timeout=5)
        monkeypatch.setattr(stage.runner_mgr, "utility_rpc", fail)
        monkeypatch.setattr(stage, "_send_engine_dead", mgr._engine_failed.set)
        monkeypatch.setattr(mgr, "close", lambda: stopped.append(True))
        with pytest.raises(RuntimeError, match="restart the engine"):
            send("resume_memory", timeout=5)
        assert stopped == [True] and head._is_engine_held() and stage._is_engine_held()
        with pytest.raises(RuntimeError, match="restart the engine"):
            send("resume_memory", timeout=5)
        assert stage.received.count("resume_memory") == 1
    assert caught.value is failure


def test_pp_sleep_and_wake_wait_for_the_previous_confirmation(monkeypatch):
    sched, _ = _running(1)
    with _pipeline(sched) as (mgr, head, stage, _):
        send = mgr.broadcast_utility_command_sync
        rollout = AsyncLLMEngine.__new__(AsyncLLMEngine)
        rollout.core_mgr = mgr
        rollout.config = sched.config
        rollout.sleep(level=2)
        assert stage.received == ["release_memory"]
        broadcast = mgr._broadcast_and_wait
        reached_finish, allow_finish = threading.Event(), threading.Event()

        def delay_finish(cmd, *args, **kwargs):
            if cmd == "finish_pp_wake" and not reached_finish.is_set():
                reached_finish.set()
                assert allow_finish.wait(timeout=5)
            return broadcast(cmd, *args, **kwargs)

        monkeypatch.setattr(mgr, "_broadcast_and_wait", delay_finish)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(send, "resume_memory", tags=["kv_cache"], timeout=5)
            try:
                assert reached_finish.wait(timeout=5)
                sent = list(stage.received)
                for cmd in ("release_memory", "resume_memory"):
                    with pytest.raises(
                        RuntimeError, match="previous pipeline sleep or wake"
                    ):
                        send(cmd, tags=["weights"], timeout=0.1)
                assert stage.received == sent
                assert head._is_rl_kv_offloaded
                second = pool.submit(send, "resume_memory", tags=["weights"], timeout=5)
            finally:
                allow_finish.set()
            first.result(timeout=5)
            second.result(timeout=5)
        _stage_settled(mgr)
        for engine in (head, stage):
            assert not engine._is_rl_kv_offloaded
            assert not engine._is_rl_weights_offloaded
            assert engine._is_engine_held()
        # A complete weight sync lifts the remaining fence after level-2 sleep.
        _bucket(mgr, is_last=True)
        _stage_settled(mgr)
        for engine in (head, stage):
            assert not engine._is_engine_held()
        assert sched.schedule()[0].total_seqs_num_prefill == 1


def test_pp_wake_cannot_report_success_for_a_stage_still_asleep():
    with _pipeline(_running(0)[0]) as (mgr, _, _, _):
        mgr._broadcast_and_wait("release_memory", 5, _ranks=[1], tags=["kv_cache"])
        with pytest.raises(RuntimeError, match="later stage is asleep"):
            mgr.broadcast_utility_command_sync("resume_memory", timeout=5)


def test_an_interrupt_while_dispatching_outside_a_pipeline_wake_propagates(monkeypatch):
    runner = _Runners()
    mgr, _ = _wired([_running(1)[0]], [runner])
    failure = KeyboardInterrupt("interrupted while dispatching")

    def fail(method, payload, timeout):
        raise failure

    monkeypatch.setattr(runner, "utility_rpc", fail)
    with pytest.raises(KeyboardInterrupt) as caught:
        mgr.broadcast_utility_command_sync("release_memory", tags=["kv_cache"])
    assert caught.value is failure


def test_a_command_reports_a_failed_worker_without_waiting_for_a_reply():
    mgr = _manager(1)
    mgr._send_control = lambda *_args, **_kwargs: mgr._engine_failed.set()
    with pytest.raises(RuntimeError, match="stopped during 'is_sleeping'"):
        mgr.broadcast_utility_command_sync("is_sleeping", timeout=5)
    with pytest.raises(RuntimeError, match="^an engine process stopped"):  # not sent
        mgr.broadcast_utility_command_sync("is_sleeping", timeout=5)


def test_a_command_the_pp_head_refuses_reaches_no_later_stage():
    """Stage 1 forwards nothing here, so the head cannot empty its pipeline
    and refuses. Stage 1 never hears of the update and writes nothing."""
    sched, seqs = _running(2)
    with _pipeline(sched, stage_runs=False) as (mgr, head, stage, wire):
        _launch(head, wire, req_id=7)

        with pytest.raises(RuntimeError, match="still in the pipeline"):
            mgr.broadcast_utility_command_sync(
                "update_weights", named_tensors=[], timeout=1
            )

        assert stage.received == ["discard_failed_weight_sync"]
        assert list(sched.running) == seqs
        assert not any(
            e._weight_sync_fenced or e._rl_weights_inconsistent for e in (head, stage)
        )


@pytest.mark.parametrize(
    "cmd,args",
    [("pause_generation", {"mode": "keep"}), ("release_memory", {"tags": ["weights"]})],
)
def test_a_hold_the_pp_head_refuses_reaches_no_later_stage(cmd, args):
    """A held later stage cannot forward the batch the head already sent."""
    sched, _ = _running(2)
    with _pipeline(sched, stage_runs=False) as (mgr, head, stage, wire):
        _launch(head, wire, req_id=7)

        with pytest.raises(RuntimeError, match="still in the pipeline"):
            mgr.broadcast_utility_command_sync(cmd, timeout=1, **args)

        assert stage.received == []
        assert not head._is_engine_held() and not stage._is_engine_held()


def test_a_command_that_leaves_weights_and_kv_alone_reaches_every_stage():
    """It went to the head first like a weight update, so one the head
    failed never reached the later stages, as a profile start would not."""
    sched, _ = _running(2)
    with _pipeline(sched) as (mgr, _head, stage, _wire):
        with pytest.raises(RuntimeError, match="unknown utility command"):
            mgr.broadcast_utility_command_sync("no_such_command", timeout=5)

        assert stage.received == ["no_such_command"]


def test_the_held_check_does_not_sleep(monkeypatch):
    """A predicate that slept blocked every extra caller for a tick."""
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    engine = _engine(_running(0)[0])
    engine._weight_sync_fenced = True

    assert engine._is_engine_held()
    assert slept == []
