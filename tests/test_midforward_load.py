# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# ruff: noqa: F811

"""Tier loads started while a forward runs (`ATOM_OFFLOAD_MIDFORWARD_LOAD`).

A tier lookup that answers wakes the engine thread out of its wait for the
forward (`AsyncIOProcManager.wake`); the pass it runs
(`OffloadLoadWait._midforward_pass`) takes the arrived requests, starts their
tier loads and sends those alone (`build_load_meta`) to the workers' side
channel (`AsyncIOProc.recv_side_kv`).
"""

import logging
import pickle
import queue
import signal
import threading
import time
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
from atom.kv_transfer.offload import load_wait
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.model_engine.sequence import Sequence, SequenceStatus, get_exit_sequence
from atom.sampling_params import SamplingParams
from atom.utils import get_open_zmq_ipc_path, init_exit_handler, make_zmq_socket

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

    def send_side_kv(meta):
        rpc("process_kvconnector_output", meta)
        mgr.calls[-1] = "side"

    mgr.call_func, mgr.send_side_kv, mgr.wake = call_func, send_side_kv, Mock()
    mgr.side_kv_sockets, mgr.while_forward = ("rank 0",), None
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
        side_kv_sockets=() if what == "no side channel" else ("rank 0",),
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
            send_side_kv=sent.append, reply_arrived=lambda: False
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


def _runner(**methods):
    """A runner stand-in, with the flag the receiver reads."""
    return SimpleNamespace(still_running=True, **methods)


@pytest.mark.parametrize("fail", [False, True])
def test_the_side_channel_runs_kv_meta_off_the_rpc_thread(fail):
    proc = object.__new__(AsyncIOProc)
    proc.label, proc.still_running = "test-worker", True
    proc._kv_meta_lock = threading.Lock()
    seen = queue.Queue()

    def process_kvconnector_output(meta):
        seen.put((meta, threading.current_thread().name, proc._kv_meta_lock.locked()))
        if fail:
            raise ValueError("submit failed")

    proc.runners = [_runner(process_kvconnector_output=process_kvconnector_output)]
    addr = get_open_zmq_ipc_path()
    thread = threading.Thread(target=proc.recv_side_kv, args=(addr,), name="side-kv")
    thread.start()
    mgr = _manager()
    ctx = zmq.Context()
    mgr.side_kv_sockets = (make_zmq_socket(ctx, addr, zmq.PUSH, bind=True, linger=0),)
    try:
        mgr.send_side_kv({"load": 1})
        assert seen.get(timeout=5) == ({"load": 1}, "side-kv", True)
        # The RPC loop's own call takes the same lock; after a failure of the
        # side channel it raises instead.
        proc.all_ranks_barrier = None
        proc.get_func = Mock(
            side_effect=[("process_kvconnector_output", ["meta"]), ("exit", [])]
        )
        if fail:
            thread.join(timeout=5)
            with pytest.raises(RuntimeError, match="beside a forward") as err:
                proc.busy_loop()
            assert isinstance(err.value.__cause__, ValueError)
        else:
            proc.busy_loop()
            assert seen.get(timeout=5) == ("meta", "MainThread", True)
    finally:
        proc.still_running = False
        thread.join(timeout=5)
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


class _WatchedProc(AsyncIOProc):
    """Tells when its side channel thread waits for the rank to get further."""

    def __init__(self, label):
        self.label, self.all_ranks_barrier = label, None
        self.receiver, self.waiting, self.looks = None, threading.Event(), 0
        self._side_kv, self.still_running = True, True

    @property
    def _num_forwards(self):
        if threading.current_thread() is self.receiver:
            self.looks += 1
            if self.looks == 2:  # a load that takes no wait reads it once
                self.waiting.set()
        return self.__dict__.get("forwards", 0)

    @_num_forwards.setter
    def _num_forwards(self, value):
        self.__dict__["forwards"] = value


def _side_channel(proc):
    """``proc``'s receiver thread, and a manager that sends to it."""
    addr = get_open_zmq_ipc_path()
    # daemon: a receiver that fails to leave must fail the test, not hang the run
    proc.receiver = threading.Thread(
        target=proc.recv_side_kv, args=(addr,), daemon=True
    )
    mgr, ctx = _manager(), zmq.Context()
    mgr.side_kv_sockets = (make_zmq_socket(ctx, addr, zmq.PUSH, bind=True, linger=0),)
    return mgr, ctx


def test_a_rank_ends_the_forward_that_rank_0_has_replied_for_first():
    """Rank 0 replies for its TP group. A load sent then may go into a block or a slot
    that the forward uses, and on a rank that still launches it nothing says so yet."""
    done, inside, go_on = [], threading.Event(), threading.Event()

    def forward(_batch):
        inside.set()
        assert go_on.wait(5)
        done.append("forward")

    proc = _WatchedProc("rank 1")
    proc.runners = [_runner(forward=forward, process_kvconnector_output=done.append)]
    calls = iter([("forward", ["batch"]), ("exit", [])])

    def get_func():
        call = next(calls)
        if call[0] == "exit":  # told to exit only once the load has run
            deadline = time.monotonic() + 5
            while len(done) < 2 and time.monotonic() < deadline:
                time.sleep(0.001)
        return call

    proc.get_func = get_func
    mgr, ctx = _side_channel(proc)
    loop = threading.Thread(target=proc.busy_loop)
    try:
        proc.receiver.start()
        loop.start()
        assert inside.wait(5)
        mgr.outputs_queue.put_nowait("rank 0's reply")
        mgr.call_func("forward", "batch", wait_out=True)
        mgr.send_side_kv("load")
        assert proc.waiting.wait(5)
        assert done == []
        go_on.set()
        deadline = time.monotonic() + 5
        while len(done) < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert done == ["forward", "load"]
    finally:
        go_on.set()
        proc.still_running = False
        loop.join(timeout=5)
        proc.receiver.join(timeout=5)
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_a_receiver_waiting_for_a_forward_leaves_at_shutdown():
    done = []
    proc = _WatchedProc("rank 1")
    proc.runners = [_runner(process_kvconnector_output=done.append)]
    mgr, ctx = _side_channel(proc)
    mgr.outputs_queue.put_nowait("rank 0's reply")
    mgr.call_func("forward", "batch", wait_out=True)  # replied for, never run here
    try:
        proc.receiver.start()
        mgr.send_side_kv("load")
        assert proc.waiting.wait(5)
        proc.still_running = False
        proc.receiver.join(timeout=5)
        assert not proc.receiver.is_alive() and done == []
    finally:
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


class _WatchedLock:
    """Tells when a thread comes to take it."""

    def __init__(self):
        self.lock, self.wanted = threading.Lock(), threading.Event()

    def __enter__(self):
        self.wanted.set()
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()


def test_a_load_waiting_for_the_lock_is_dropped_at_shutdown():
    done = []
    proc = _WatchedProc("rank 1")
    proc.runners = [_runner(process_kvconnector_output=done.append)]
    proc._kv_meta_lock = lock = _WatchedLock()
    mgr, ctx = _side_channel(proc)
    try:
        with lock.lock:  # as the RPC loop holds it
            proc.receiver.start()
            mgr.send_side_kv("load")
            assert lock.wanted.wait(5)
            proc.still_running = False
        proc.receiver.join(timeout=5)
        assert not proc.receiver.is_alive() and done == []
    finally:
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_a_load_sent_while_a_forward_is_awaited_does_not_wait_for_it():
    mgr, sent = _manager(), []
    mgr.side_kv_sockets = (SimpleNamespace(send=sent.append),)
    for func_name in ("get_num_blocks", "dummy_execution", "forward"):
        mgr.outputs_queue.put_nowait("an earlier reply")
        mgr.call_func(func_name, "batch", wait_out=True)
    mgr.while_forward = lambda: mgr.send_side_kv("load")
    mgr.wake()  # runs the pass before the third reply is read
    mgr.outputs_queue.put_nowait("third reply")
    mgr.call_func("forward", "batch", wait_out=True)
    assert [pickle.loads(payload) for payload in sent] == [(2, "load")]


def test_a_rank_counts_every_forward_it_runs():
    """A forward is counted before its reply leaves, and no other call is."""
    proc, counted = object.__new__(AsyncIOProc), []
    proc.label, proc.all_ranks_barrier = "rank 0", None
    proc._side_kv = True
    proc.primary_output = SimpleNamespace(
        send=lambda _reply: counted.append(proc._num_forwards)
    )
    proc.kv_output = None
    calls = ("freeze_gc_heap", "dummy_execution", "forward")
    proc.runners = [SimpleNamespace(**dict.fromkeys(calls, lambda: "reply"))]
    proc.get_func = Mock(side_effect=[(call, []) for call in (*calls, "exit")])
    proc.busy_loop()
    assert counted == [0, 1, 2]


@pytest.mark.parametrize("side_kv_addr", [None, "ipc://side"])
def test_a_worker_built_with_a_side_channel_counts_and_reads_it(
    monkeypatch, side_kv_addr
):
    """Counter, lock and receiver follow the constructor's `side_kv_addr`."""
    for name in (
        "MessageQueue",
        "PushSender",
        "cap_worker_threads",
        "init_exit_handler",
        "local_device_index",
        "maybe_attach_gc_debug_callback",
        "numa_bind_to_node",
        "quick_reduce_int4",
        "fly_ar_pull_default",
        "resolve_obj_by_qualname",
        "set_process_title",
        "setup_model_runner_process",
        "tune_gc",
    ):
        monkeypatch.setattr(async_proc, name, Mock())
    monkeypatch.setattr("atom.utils.enable_orphan_reaping", Mock())
    monkeypatch.setattr("atexit.register", Mock())
    monkeypatch.setattr(async_proc.threading, "Thread", thread := Mock())
    monkeypatch.setattr(AsyncIOProc, "busy_loop", Mock())
    config = SimpleNamespace(master_addr="", port=0, mono_poll_sleep_units=None)
    proc = AsyncIOProc(
        "rank 0",
        None,
        0,
        "Runner",
        0,
        None,
        None,
        config,
        rpc_output_addr="",
        side_kv_addr=side_kv_addr,
    )
    assert proc._side_kv is bool(side_kv_addr)
    assert isinstance(proc._kv_meta_lock, type(threading.Lock())) is bool(side_kv_addr)
    assert [c.kwargs["target"] for c in thread.call_args_list] == (
        [proc.recv_side_kv] if side_kv_addr else []
    )


def test_a_load_is_not_run_once_the_exit_rpc_closes_the_runners():
    done = []
    proc = _WatchedProc("rank 1")
    proc.runners = [
        _runner(
            process_kvconnector_output=done.append, exit=lambda: done.append("exit")
        )
    ]
    proc.get_func = Mock(return_value=("exit", []))
    mgr, ctx = _side_channel(proc)
    mgr.outputs_queue.put_nowait("rank 0's reply")
    mgr.call_func("forward", "batch", wait_out=True)  # replied for, never run here
    try:
        proc.receiver.start()
        mgr.send_side_kv("load")
        assert proc.waiting.wait(5)
        proc.busy_loop()
        proc.receiver.join(timeout=5)
        assert not proc.receiver.is_alive() and done == ["exit"]
    finally:
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_the_exit_rpc_waits_for_a_running_load():
    order, started, release = [], threading.Event(), threading.Event()

    def load(meta):
        started.set()
        release.wait(5)
        order.append(meta)

    proc = _WatchedProc("rank 1")
    proc.runners = [
        _runner(process_kvconnector_output=load, exit=lambda: order.append("exit"))
    ]
    proc._kv_meta_lock = lock = _WatchedLock()
    proc.get_func = Mock(return_value=("exit", []))
    mgr, ctx = _side_channel(proc)
    loop = threading.Thread(target=proc.busy_loop, daemon=True)
    try:
        proc.receiver.start()
        mgr.send_side_kv("load")
        assert started.wait(5)
        mgr.send_side_kv("a queued load")
        lock.wanted.clear()
        loop.start()
        assert lock.wanted.wait(5)  # the exit request, behind the running load
        assert proc._side_kv_closed and order == []  # so no next load can start
        release.set()
        loop.join(timeout=5)
        proc.receiver.join(timeout=5)
        assert order == ["load", "exit"]
    finally:
        release.set()
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_a_load_that_arrives_after_the_exit_rpc_is_dropped():
    done = []
    proc = _WatchedProc("rank 1")
    proc.runners = [_runner(process_kvconnector_output=done.append, exit=lambda: None)]
    proc.get_func = Mock(return_value=("exit", []))
    mgr, ctx = _side_channel(proc)
    try:
        proc.receiver.start()
        proc.busy_loop()
        mgr.send_side_kv("load")
        proc.receiver.join(timeout=5)
        assert not proc.receiver.is_alive() and done == []
    finally:
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_a_load_is_not_run_on_a_runner_that_sigterm_closed(monkeypatch):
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

        def forward(self, _batch):
            assert signal.getsignal(signal.SIGTERM) != handlers[signal.SIGTERM]
            signal.raise_signal(signal.SIGTERM)

        def process_kvconnector_output(self, meta):
            done.append(meta)

    proc = _WatchedProc("rank 1")
    proc.runners = [Runner()]
    # The loop ends on the second request, without the exit RPC.
    proc.get_func = Mock(side_effect=[("forward", ["batch"]), EOFError])
    mgr, ctx = _side_channel(proc)
    mgr.outputs_queue.put_nowait("rank 0's reply")
    mgr.call_func("forward", "batch", wait_out=True)
    try:
        init_exit_handler(proc.runners[0])
        proc.receiver.start()
        mgr.send_side_kv("load")
        assert proc.waiting.wait(5)
        with pytest.raises(EOFError):
            proc.busy_loop()
        proc.receiver.join(timeout=5)
        assert not proc.receiver.is_alive() and done == []
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        proc.still_running = False
        mgr.side_kv_sockets[0].close(linger=0)
        ctx.term()


def test_without_a_side_channel_no_forward_is_counted():
    mgr = _manager()
    mgr.outputs_queue.put_nowait("reply")
    mgr.call_func("forward", "batch", wait_out=True)
    proc = object.__new__(AsyncIOProc)
    proc.label, proc.all_ranks_barrier = "rank 1", None
    proc.runners = [SimpleNamespace(forward=lambda: None)]
    proc.get_func = Mock(side_effect=[("forward", []), ("exit", [])])
    proc.busy_loop()
    assert (mgr._num_forwards, proc._num_forwards) == (0, 0)
