# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# ruff: noqa: F811

"""Tier loads started while a forward runs (`ATOM_OFFLOAD_MIDFORWARD_LOAD`).

A tier lookup that answers wakes the engine thread out of its wait for the
forward (`AsyncIOProcManager.wake`); the pass it runs
(`OffloadLoadWait._midforward_pass`) takes the arrived requests, starts their
tier loads and sends those alone (`build_load_meta`) to the workers' side
channel (`side_channel.WorkerSideChannel`).
"""

import logging
import queue
import signal
import threading
import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
from aiter_stub import atom_without_aiter, stubbed_aiter
from test_mooncake_store_offload import (  # noqa: F401 (fixtures)
    BLOCK,
    MooncakeStoreOffloadScheduler,
    _arm_load,
    _await_store_lookup,
    _config,
    _hashes,
    _seq,
    _store_chunks,
    aiter_arch,
    cluster,
    make_worker,
    scheduler_clock,
    store_engine,
)
from test_offload_load_event_wait import (  # noqa: F401 (fixtures)
    _engine,
    _fire,
    _no_doorbell,
    _stats,
    _step,
    engine_core,
    sim,
)

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorMetadata,
    MultiConnectorScheduler,
)
from atom.kv_transfer.offload import load_wait, side_channel
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.kv_transfer.offload.side_channel import (
    EngineSideChannel,
    NoSideChannel,
    WorkerSideChannel,
)
from atom.model_engine.sequence import Sequence, SequenceStatus, get_exit_sequence
from atom.sampling_params import SamplingParams
from atom.utils import get_open_zmq_ipc_path, init_exit_handler

with stubbed_aiter():
    from atom.model_engine import async_proc
    from atom.model_engine.async_proc import AsyncIOProc, AsyncIOProcManager

PRODUCER = SimpleNamespace(
    kv_transfer_config={"kv_role": "kv_producer"}, pipeline_parallel_size=1
)


@pytest.fixture(autouse=True)
def _no_lookup_callback(monkeypatch):
    monkeypatch.setattr(async_lookup, "on_answer", None)


# -- the engine's pass ---------------------------------------------------------


def _midforward_engine(module, sched, sim, arrivals=(), *, on=True, **mgr_kwargs):
    """The load-wait harness, with a forward during which `arrivals` reach the
    input queue and a lookup answers (one pass), a side channel that ships as
    the RPC does, and the engine loop's own input pull."""
    engine, mgr = _engine(module, sched, sim, **mgr_kwargs)
    (hook,) = engine.step_hooks
    arrivals = list(arrivals)
    engine._ingested_seqs, engine._ends_new = 0, None
    engine._apply_prefix_credit_updates = lambda updates: None
    engine.pull_and_process_input_queue = (
        lambda: module.EngineCore.pull_and_process_input_queue(engine)
    )
    rpc = mgr.call_func

    def call_func(name, *args, **kwargs):
        if name in ("forward", "dummy_execution"):
            if arrivals:
                engine.input_queue.put_nowait(arrivals.pop(0))
            if mgr.while_forward is not None:
                mgr.while_forward()
        if name == "dummy_execution":  # an idle DP rank, beside its peers' forward
            mgr.calls.append(name)
            sim.advance(mgr.forward_s)
            return "fwd"
        return rpc(name, *args, **kwargs)

    def send(meta):
        rpc("process_kvconnector_output", meta)
        mgr.calls[-1] = "side"

    mgr.call_func, mgr.wake, mgr.while_forward = call_func, Mock(), None
    mgr.side_channel = SimpleNamespace(sockets=("rank 0",), send=send)
    mgr.reply_arrived = lambda: False
    sched.kv_connector.build_load_meta = sched.kv_connector.build_connector_meta
    if on:
        assert hook.start_loads_during_forwards(PRODUCER)
    return engine, mgr, hook


def _loop_step(module, engine):
    """One round of a producer's engine loop: what a forward prefilled is
    handed off."""
    engine.pull_and_process_input_queue()
    _step(module, engine)
    engine.scheduler.running.clear()


@pytest.mark.parametrize("on", [False, True])
def test_an_arrival_during_a_forward_prefills_a_step_earlier(
    engine_core, sim, monkeypatch, seq_factory, on
):
    sched, _, (first,) = _fire(monkeypatch, seq_factory)
    late = seq_factory(list(range(100, 116)))
    # `late`'s load takes a forward to land.
    engine, mgr, _ = _midforward_engine(
        engine_core,
        sched,
        sim,
        [[late]],
        on=on,
        delay={first.id: 0, late.id: None},
        forward_s=0.02,
    )

    _loop_step(engine_core, engine)
    _loop_step(engine_core, engine)

    if on:
        # Started beside the first forward, landed by its end.
        assert mgr.calls.index("side") < mgr.calls.index("forward")
        assert mgr.forwards == [[first.id], [late.id]]
        assert _stats(engine).midforward == 1
    else:
        # Taken in and started at the second step, after that forward.
        assert "side" not in mgr.calls
        assert mgr.forwards == [[first.id]]


def test_a_load_still_in_flight_joins_the_next_steps_hold(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr, hook = _midforward_engine(engine_core, sched, sim, delay=0.05)
    hook._midforward_pass()  # as during a forward that ends before the load
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    t0 = sim.now
    _step(engine_core, engine)

    assert mgr.forwards == [[seq.id]]
    assert sim.now - t0 == pytest.approx(0.05)  # held until the load landed
    stats = _stats(engine)
    assert (stats.loads, stats.waits, stats.landed, stats.timed_out) == (0, 1, 1, 0)


def _rpcs(mgr):
    return [call for call in mgr.calls if call != "poll"]


def _dp_step(module, engine):
    """One round of an idle-capable DP rank's loop: the step, and a dummy
    forward beside its peers' when the step ran none."""
    engine.pull_and_process_input_queue()
    if not _step(module, engine):
        module.DPEngineCoreProc._execute_dummy_batch(engine)
    engine.scheduler.running.clear()


def test_a_load_started_beside_a_dp_dummy_forward_is_held_for_once(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sched.waiting.remove(seq)  # an idle rank: the request is yet to arrive
    # Its load outlasts two of the group's steps.
    engine, mgr, hook = _midforward_engine(
        engine_core, sched, sim, [[seq]], dp=2, delay=0.07, forward_s=0.03
    )

    _dp_step(engine_core, engine)  # idle: a dummy forward, the request arrives
    assert _rpcs(mgr) == ["side", "dummy_execution"]
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert hook._midforward == [seq]

    # Held for within the step's bound, then one more dummy: the load lands.
    _dp_step(engine_core, engine)
    stats = _stats(engine)
    assert hook._midforward == [] and (stats.waits, stats.timed_out) == (1, 1)
    assert mgr.forwards == []

    _dp_step(engine_core, engine)  # not held for again
    assert mgr.forwards == [[seq.id]] and _rpcs(mgr).count("side") == 1
    assert (stats.waits, stats.midforward, stats.passes, stats.loads) == (1, 1, 3, 0)


def test_a_pass_that_ends_after_the_forwards_reply_is_counted(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, mgr, hook = _midforward_engine(engine_core, sched, sim)
    hook._midforward_pass()
    mgr.reply_arrived = lambda: True
    hook._midforward_pass()  # nothing left to start: counted all the same
    stats = _stats(engine)
    assert (stats.midforward, stats.passes, stats.late) == (1, 2, 1)


def test_a_minute_with_only_midforward_loads_is_logged(
    engine_core, sim, monkeypatch, seq_factory, caplog
):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _, hook = _midforward_engine(engine_core, sched, sim)
    hook._midforward_pass()
    stats = _stats(engine)
    assert (stats.steps, stats.fresh) == (0, 0)
    sim.advance(stats.LOG_INTERVAL_S)
    with caplog.at_level(logging.INFO, logger="atom"):
        stats.maybe_log("test")
    [line] = [r.getMessage() for r in caplog.records]
    assert "midfwd=1 midfwd_passes=1 midfwd_late=0" in line
    assert stats.passes == 0  # a new minute


def test_a_pass_is_no_tick_and_sends_nothing_when_nothing_parked(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sched.kv_connector.not_ready_ids = {seq.id}  # its lookup has not answered
    _, mgr, hook = _midforward_engine(engine_core, sched, sim)
    early_load = sched._early_load
    tick = early_load.tick

    hook._midforward_pass()

    assert mgr.calls == [] and seq.status == SequenceStatus.WAITING
    sched.kv_connector.not_ready_ids = set()
    hook._midforward_pass()
    assert mgr.calls == ["side"]
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert early_load.tick == tick
    assert early_load.take_tick_pass()  # the next tick still runs its own pass


def test_a_pass_runs_beside_a_batch_that_completes_its_prefill(
    engine_core, monkeypatch, seq_factory
):
    # On a producer such a request is handed off, not decoded; ahead of
    # `schedule()` the same `running` stops the pass.
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sched.running.append(SimpleNamespace(is_partial_prefill=False))
    assert load_wait.prestart_tier_loads(sched) == []
    assert load_wait.prestart_tier_loads(sched, during_forward=True) == [seq]


def test_the_exit_request_a_pass_takes_is_left_for_the_loop(
    engine_core, sim, monkeypatch, seq_factory
):
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _, hook = _midforward_engine(engine_core, sched, sim)
    engine.input_queue.put_nowait([get_exit_sequence()])

    hook._midforward_pass()

    assert engine.pull_and_process_input_queue() is True


WHY_OFF = {
    "not a producer": "not a P/D producer",
    "pp": "pipeline parallelism",
    "no side channel": "no side channel",
    "state tier": "state offload tier",
}


@pytest.mark.parametrize("what", ["ok", *WHY_OFF])
def test_it_is_installed_only_where_it_can_act(engine_core, monkeypatch, caplog, what):
    config = SimpleNamespace(
        kv_transfer_config={
            "kv_role": "kv_both" if what == "not a producer" else "kv_producer"
        },
        pipeline_parallel_size=2 if what == "pp" else 1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dwdp=False,
    )
    mgr = SimpleNamespace(
        side_channel=(
            NoSideChannel()
            if what == "no side channel"
            else SimpleNamespace(sockets=("rank 0",))
        ),
        while_forward=None,
        wake=Mock(),
    )
    state_offload = object() if what == "state tier" else None
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            block_manager=SimpleNamespace(state_offload=state_offload)
        ),
        runner_mgr=mgr,
        label="EngineCore",
        _wake_event=threading.Event(),
    )
    monkeypatch.setattr(load_wait.progress_doorbell, "enabled", lambda config: True)
    monkeypatch.setattr(load_wait.envs, "ATOM_OFFLOAD_MIDFORWARD_LOAD", False)
    with caplog.at_level(logging.INFO, logger="atom"):
        load_wait.load_wait_hook(engine, config)
        assert mgr.while_forward is None and async_lookup.on_answer is None  # off
        assert not caplog.records

        monkeypatch.setattr(load_wait.envs, "ATOM_OFFLOAD_MIDFORWARD_LOAD", True)
        hook = load_wait.load_wait_hook(engine, config)
    warnings = [r.getMessage() for r in caplog.records]
    if what == "ok":
        assert mgr.while_forward == hook._midforward_pass
        assert async_lookup.on_answer is mgr.wake
        assert not warnings
    else:
        assert mgr.while_forward is None and async_lookup.on_answer is None
        # The operator who set it is told why nothing changed.
        [warning] = warnings
        assert "ATOM_OFFLOAD_MIDFORWARD_LOAD is set but stays off" in warning
        assert WHY_OFF[what] in warning


def test_set_without_a_load_wait_it_says_so(monkeypatch, caplog):
    engine = SimpleNamespace(label="EngineCore")
    monkeypatch.setattr(load_wait.progress_doorbell, "enabled", lambda config: False)
    monkeypatch.setattr(load_wait.envs, "ATOM_OFFLOAD_MIDFORWARD_LOAD", True)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert load_wait.load_wait_hook(engine, PRODUCER) is None
    [warning] = [r.getMessage() for r in caplog.records]
    assert "stays off: no offload load wait" in warning


# -- what a pass sends ---------------------------------------------------------


def test_load_meta_carries_the_queued_load_once_and_no_save(cluster, scheduler_clock):
    scheduler = MooncakeStoreOffloadScheduler(_config())
    try:
        loading, saving = _seq(60, 50), _seq(61, 30)
        _arm_load(scheduler, loading, hbm=16, lmc=40)
        scheduler.update_state_after_alloc(saving)
        saving.num_cached_tokens = 16

        [load] = scheduler.build_load_meta().requests

        assert load.load_spec is not None and load.save_spec is None
        assert str(load.req_id) == "60" and not scheduler._reqs_need_recv
        # The step's own build: the save, and not the load again.
        [save] = scheduler.build_connector_meta().requests
        assert save.save_spec is not None and str(save.req_id) == "61"
    finally:
        scheduler.close()


def test_a_pass_sends_the_real_store_load_and_leaves_the_save_to_the_step(
    cluster, scheduler_clock, store_engine, make_worker
):
    """`_midforward_pass` over the engine's scheduler and the Store connector
    themselves: the early load parks the arrival, `build_load_meta` carries
    its load without the running request's save, a worker loads it, and the
    next step prefills it from the loaded prefix and sends the save."""
    sched, offload = store_engine.engine, store_engine.offload
    sched.config.offload_min_load_tokens = 0
    running = Sequence(list(range(500, 541)), BLOCK, sampling_params=SamplingParams())
    sched.add(running)
    _await_store_lookup(offload, running)
    sched.schedule()  # its forward is the one the pass runs beside
    assert running.status == SequenceStatus.RUNNING
    running.num_cached_tokens = 40  # computed by that forward: a save is due

    _store_chunks(cluster, _hashes(16), range(2))
    late = Sequence(list(range(17)), BLOCK, sampling_params=SamplingParams())
    sent = []
    engine = SimpleNamespace(
        scheduler=sched,
        runner_mgr=SimpleNamespace(
            side_channel=SimpleNamespace(send=sent.append),
            reply_arrived=lambda: False,
        ),
        input_queue=queue.Queue(),
        pull_and_process_input_queue=lambda: sched.add(late),
        label="test",
        _wake_event=threading.Event(),
    )
    hook = load_wait.OffloadLoadWait(engine, 1, hold=True)
    _await_store_lookup(offload, late)

    hook._midforward_pass()

    assert late.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    [meta] = sent
    [load] = meta.requests
    assert str(load.req_id) == str(late.id) and load.save_spec is None
    assert load.load_spec.lmcache_cached_tokens == 16
    assert hook.state.midforward == 1

    worker, _ = make_worker(namespace=offload._namespace)
    worker._do_load_req(load)
    sched._update_from_kv_xfer_finished(worker.get_finished())
    batch, _ = sched.schedule()
    assert late.status == SequenceStatus.RUNNING
    assert 16 in batch.num_cached_tokens
    # The step's own metadata: the save, and not the load again.
    [save] = batch.connector_meta_output.requests
    assert str(save.req_id) == str(running.id) and save.load_spec is None
    assert save.save_spec is not None


def test_multi_load_meta_builds_the_offload_tier_alone():
    tier_meta = SimpleNamespace(requests=["load"])
    pd = SimpleNamespace(
        is_offload=False,
        build_connector_meta=Mock(side_effect=AssertionError("P/D meta built")),
    )
    tier = SimpleNamespace(is_offload=True, build_load_meta=lambda: tier_meta)
    multi = object.__new__(MultiConnectorScheduler)
    multi._connectors = [pd, tier]

    meta = multi.build_load_meta()

    assert isinstance(meta, MultiConnectorMetadata)
    assert meta.metas == [None, tier_meta]


def test_a_lookup_answer_calls_back_once_it_can_be_read(monkeypatch):
    release = threading.Event()
    backend = SimpleNamespace(
        lookup=lambda seq, lookup_id=None: release.wait(5) and 32, close=lambda: None
    )
    lookup = async_lookup.AsyncStoreLookup(backend)
    answered = threading.Event()
    monkeypatch.setattr(async_lookup, "on_answer", answered.set)
    try:
        assert lookup.submit(SimpleNamespace(id=7), "7")
        assert not answered.wait(0.05)  # not before the answer
        release.set()
        assert answered.wait(5)
        assert lookup.answered("7")
    finally:
        lookup.close()


# -- runner manager and workers ------------------------------------------------


def _manager():
    mgr = object.__new__(AsyncIOProcManager)
    mgr.label = "test"
    mgr._block_table_encoder = SimpleNamespace(encode_rpc=lambda name, args: args)
    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda msg: None)
    mgr.outputs_queue = queue.Queue()
    return mgr


def test_a_wake_runs_a_pass_while_a_forward_is_awaited_and_only_then():
    mgr = _manager()
    mgr.wake()
    assert mgr.outputs_queue.empty()  # nothing to run: nothing queued
    passes = []

    def while_forward():
        passes.append(len(passes))
        if len(passes) == 1:
            mgr.wake()  # a lookup answered during this pass
            mgr.wake()  # and another: one more pass serves both
            assert not mgr.reply_arrived()  # a queued wake is no reply
        else:
            mgr.outputs_queue.put_nowait("fwd")
            assert mgr.reply_arrived()

    mgr.while_forward = while_forward
    mgr.wake()
    assert mgr.call_func("forward", "batch", wait_out=True) == "fwd"
    assert passes == [0, 1]
    # Another RPC's reply is not a forward's: the wake is dropped.
    mgr.wake()
    mgr.outputs_queue.put_nowait("out")
    assert mgr.call_func("get_stats", wait_out=True) == "out"
    assert passes == [0, 1]
    mgr.wake()
    mgr.outputs_queue.put_nowait(SystemExit())
    with pytest.raises(SystemExit):
        mgr.call_func("dummy_execution", wait_out=True)
    assert passes == [0, 1, 2]


def _worker(**methods):
    """A worker past its constructor, whose runner has `methods`."""
    worker = object.__new__(AsyncIOProc)
    worker.label, worker.still_running, worker.all_ranks_barrier = "rank 1", True, None
    worker.runners = [SimpleNamespace(still_running=True, **methods)]
    return worker


@pytest.fixture
def connect():
    """`connect(worker)` opens its side channel; returns the engine's end and the
    thread of the worker's."""
    ctx, opened = zmq.Context(), []

    def connect(worker):
        addr, before = get_open_zmq_ipc_path(), set(threading.enumerate())
        engine = EngineSideChannel(ctx, [addr])
        opened.append((worker, engine))
        worker.side_channel = WorkerSideChannel(worker, addr)
        (receiver,) = set(threading.enumerate()) - before
        return engine, receiver

    yield connect
    for worker, engine in opened:
        worker.still_running = False
        engine.close()
    ctx.term()


@pytest.fixture
def waits(monkeypatch):
    """Set by a load that waits for a forward; one that does not never sleeps."""
    waits = threading.Event()

    def sleep(seconds):
        waits.set()
        time.sleep(seconds)

    monkeypatch.setattr(side_channel, "time", SimpleNamespace(sleep=sleep))
    return waits


class _WatchedLock:
    """Tells when a thread comes to take `lock`."""

    def __init__(self, lock):
        self.lock, self.wanted = lock, threading.Event()

    def __enter__(self):
        self.wanted.set()
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()


@pytest.mark.parametrize("fail", [False, True])
def test_the_side_channel_runs_kv_meta_off_the_rpc_thread(connect, fail):
    seen = queue.Queue()

    def process_kvconnector_output(meta):
        locked = worker.side_channel._lock.locked()
        seen.put((meta, threading.current_thread(), locked))
        if fail:
            raise ValueError("submit failed")

    worker = _worker(process_kvconnector_output=process_kvconnector_output)
    engine, receiver = connect(worker)
    engine.send({"load": 1})
    assert seen.get(timeout=5) == ({"load": 1}, receiver, True)
    # The RPC loop's own call takes the same lock; after a failure of the
    # side channel it raises instead.
    worker.get_func = Mock(
        side_effect=[("process_kvconnector_output", ["meta"]), ("exit", [])]
    )
    if fail:
        receiver.join(timeout=5)
        with pytest.raises(RuntimeError, match="beside a forward") as err:
            worker.busy_loop()
        assert isinstance(err.value.__cause__, ValueError)
    else:
        worker.busy_loop()
        assert seen.get(timeout=5) == ("meta", threading.main_thread(), True)


def test_a_rank_counts_every_forward_it_runs(connect):
    """A forward is counted before its reply leaves, and no other call is."""
    calls, counted = ("freeze_gc_heap", "dummy_execution", "forward"), []
    worker = _worker(**dict.fromkeys(calls, lambda: "reply"))
    connect(worker)
    worker.primary_output = SimpleNamespace(
        send=lambda _reply: counted.append(worker.side_channel._num_forwards)
    )
    worker.kv_output = None
    worker.get_func = Mock(side_effect=[(call, []) for call in (*calls, "exit")])
    worker.busy_loop()
    assert counted == [0, 1, 2]


@pytest.mark.parametrize(
    "stop, sent", [("process", "before"), ("exit RPC", "before"), ("exit RPC", "after")]
)
def test_no_load_starts_once_the_worker_stops(connect, waits, stop, sent):
    done = []
    worker = _worker(process_kvconnector_output=done.append)
    engine, receiver = connect(worker)
    if sent == "before":
        engine.after_reply("forward")  # which this rank never runs
        engine.send("load")
        assert waits.wait(5)
    if stop == "process":
        worker.still_running = False
    else:
        worker.side_channel.before_rpc("exit")
    if sent == "after":
        engine.send("load")
    receiver.join(timeout=5)
    assert not receiver.is_alive() and done == []


def test_a_load_waiting_for_the_lock_is_dropped_at_shutdown(connect):
    done = []
    worker = _worker(process_kvconnector_output=done.append)
    engine, receiver = connect(worker)
    lock = worker.side_channel._lock = _WatchedLock(worker.side_channel._lock)
    with lock.lock:  # as the RPC loop holds it
        engine.send("load")
        assert lock.wanted.wait(5)
        worker.still_running = False
    receiver.join(timeout=5)
    assert not receiver.is_alive() and done == []


def test_the_exit_rpc_waits_for_a_running_load(connect):
    order, started, release = [], threading.Event(), threading.Event()

    def load(meta):
        started.set()
        release.wait(5)
        order.append(meta)

    worker = _worker(process_kvconnector_output=load, exit=lambda: order.append("exit"))
    worker.get_func = Mock(return_value=("exit", []))
    engine, receiver = connect(worker)
    lock = worker.side_channel._lock = _WatchedLock(worker.side_channel._lock)
    engine.send("load")
    assert started.wait(5)
    engine.send("a queued load")
    lock.wanted.clear()
    loop = threading.Thread(target=worker.busy_loop, daemon=True)
    loop.start()
    assert lock.wanted.wait(5)  # the exit request, behind the running load
    assert worker.side_channel._closed and order == []  # so no next load can start
    release.set()
    loop.join(timeout=5)
    receiver.join(timeout=5)
    assert order == ["load", "exit"]


def test_a_load_is_not_run_on_a_runner_that_sigterm_closed(connect, waits, monkeypatch):
    """SIGTERM calls the runner's `exit` alone; the forward it lands in still returns."""
    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")

    for name in ("get_kvconnector", "close_eplb_manager", "destroy_dist_env"):
        monkeypatch.setattr(mr, name, lambda: None)
    monkeypatch.setattr(mr.torch.cuda, "empty_cache", lambda: None)
    done = []
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    class Runner:
        label, exit = "rank 1", mr.ModelRunner.exit
        vision_embeddings, structured_compile_executor = {}, None
        process_kvconnector_output = staticmethod(done.append)

        def forward(self):
            assert signal.getsignal(signal.SIGTERM) != handlers[signal.SIGTERM]
            signal.raise_signal(signal.SIGTERM)

    worker = _worker()
    worker.runners = [Runner()]
    # The loop ends on the second request, without the exit RPC.
    worker.get_func = Mock(side_effect=[("forward", []), EOFError])
    try:
        init_exit_handler(worker.runners[0])
        engine, receiver = connect(worker)
        engine.after_reply("forward")
        engine.send("load")
        assert waits.wait(5)
        with pytest.raises(EOFError):
            worker.busy_loop()
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    receiver.join(timeout=5)
    assert not receiver.is_alive() and done == []


# -- a manager and its workers together ----------------------------------------


@pytest.fixture
def start_engine(monkeypatch):
    """`start_engine(runner)`: a manager and its two workers, each from its own
    constructor. A worker is a thread here, without what sets its process up, and
    only the side channel has sockets."""
    rpcs, replies, sides = (queue.Queue(), queue.Queue()), queue.Queue(), []

    def started(side):
        side.still_running = True
        sides.append(side)

    context = Mock(Process=partial(threading.Thread, daemon=True))
    stubs = {
        "MessageQueue": Mock(
            return_value=Mock(enqueue=lambda msg: [rpc.put(msg) for rpc in rpcs]),
            create_from_handle=lambda _, rank: Mock(dequeue=rpcs[rank].get),
        ),
        "PushSender": lambda _addr: Mock(send=replies.put),
        "cap_worker_threads": Mock(),
        "get_mp_context": lambda: context,
        "init_exit_handler": started,
        "local_device_index": Mock(),
        "numa_bind_to_node": Mock(),
        "quick_reduce_int4": Mock(),
        "set_process_title": Mock(),
        "setup_model_runner_process": Mock(),
        "shutdown_all_processes": Mock(),
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(async_proc, name, stub)
    for name in ("output", "kv_output", "rpc_output"):
        monkeypatch.setattr(AsyncIOProcManager, f"process_{name}_sockets", Mock())
    monkeypatch.setattr(AsyncIOProcManager, "monitor_procs", Mock())
    monkeypatch.setattr("atom.utils.enable_orphan_reaping", Mock())
    monkeypatch.setattr("atexit.register", Mock())
    monkeypatch.setenv("ATOM_OFFLOAD_MIDFORWARD_LOAD", "1")

    def start(runner):
        monkeypatch.setattr(async_proc, "resolve_obj_by_qualname", lambda _: runner)
        config = Mock(enable_dwdp=False, parallel_config=None)
        AsyncIOProcManager(Mock(), 2, "Runner", config).outputs_queue = replies
        return sides

    yield start
    mgr, *workers = sides
    mgr.call_func("exit")
    mgr.exit()
    for worker in workers:
        worker.still_running = False
    mgr.zmq_ctx.destroy(linger=0)


def test_a_rank_ends_the_forward_that_rank_0_has_replied_for_first(start_engine, waits):
    """Rank 0 replies for its TP group. A load sent then may go into a block or a slot
    that the forward uses, and on a rank that still launches it nothing says so yet."""
    ran, go_on = (queue.Queue(), queue.Queue()), threading.Event()

    def runner(rank, _config):
        def forward():
            assert rank == 0 or go_on.wait(5)
            ran[rank].put("forward")
            return "reply"

        return SimpleNamespace(
            still_running=True,
            get_num_blocks=lambda: "reply",
            dummy_execution=lambda: "reply",
            forward=forward,
            process_kvconnector_output=ran[rank].put,
        )

    mgr = start_engine(runner)[0]
    for rpc in ("get_num_blocks", "dummy_execution", "forward"):  # two forwards
        mgr.call_func(rpc, wait_out=True)
    mgr.side_channel.send("load")
    assert [ran[0].get(timeout=5) for _ in range(2)] == ["forward", "load"]
    assert waits.wait(5) and ran[1].empty()
    go_on.set()
    assert [ran[1].get(timeout=5) for _ in range(2)] == ["forward", "load"]
    mgr.call_func("exit")
    mgr.exit()
    assert all(sock.closed for sock in mgr.side_channel.sockets)


def test_a_load_sent_while_a_forward_is_awaited_does_not_wait_for_it(start_engine):
    def runner(_rank, _config):
        loaded = threading.Event()
        return SimpleNamespace(
            still_running=True,
            forward=lambda: loaded.wait(5),
            process_kvconnector_output=lambda _meta: loaded.set(),
        )

    mgr = start_engine(runner)[0]
    mgr.while_forward = lambda: mgr.side_channel.send("load")
    mgr.wake()  # runs the pass before the reply is read
    assert mgr.call_func("forward", wait_out=True)


def test_without_the_switch_there_is_no_side_channel(start_engine, monkeypatch):
    monkeypatch.delenv("ATOM_OFFLOAD_MIDFORWARD_LOAD")
    sides = start_engine(lambda *_: SimpleNamespace(forward=lambda: "reply"))
    assert sides[0].call_func("forward", wait_out=True) == "reply"
    assert {type(side.side_channel) for side in sides} == {NoSideChannel}
