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

import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
from aiter_stub import stubbed_aiter
from test_mooncake_store_offload import (  # noqa: F401 (fixtures)
    MooncakeStoreOffloadScheduler,
    _arm_load,
    _config,
    _seq,
    aiter_arch,
    cluster,
    scheduler_clock,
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
from atom.model_engine.sequence import SequenceStatus, get_exit_sequence
from atom.utils import get_open_zmq_ipc_path, make_zmq_socket

with stubbed_aiter():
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
        if name == "forward":
            if arrivals:
                engine.input_queue.put_nowait(arrivals)
            if mgr.while_forward is not None:
                mgr.while_forward()
        return rpc(name, *args, **kwargs)

    def send_side_kv(meta):
        rpc("process_kvconnector_output", meta)
        mgr.calls[-1] = "side"

    mgr.call_func, mgr.send_side_kv, mgr.wake = call_func, send_side_kv, Mock()
    mgr.side_kv_sockets, mgr.while_forward = ("rank 0",), None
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
        [late],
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


@pytest.mark.parametrize(
    "what", ["ok", "not a producer", "pp", "no side channel", "state tier"]
)
def test_it_is_installed_only_where_it_can_act(engine_core, monkeypatch, what):
    config = SimpleNamespace(
        kv_transfer_config={
            "kv_role": "kv_both" if what == "not a producer" else "kv_producer"
        },
        pipeline_parallel_size=2 if what == "pp" else 1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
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
        _wake_event=threading.Event(),
    )
    monkeypatch.setattr(load_wait.progress_doorbell, "enabled", lambda config: True)
    monkeypatch.setattr(load_wait.envs, "ATOM_OFFLOAD_MIDFORWARD_LOAD", False)
    load_wait.load_wait_hook(engine, config)
    assert mgr.while_forward is None and async_lookup.on_answer is None  # off

    monkeypatch.setattr(load_wait.envs, "ATOM_OFFLOAD_MIDFORWARD_LOAD", True)
    hook = load_wait.load_wait_hook(engine, config)
    if what == "ok":
        assert mgr.while_forward == hook._midforward_pass
        assert async_lookup.on_answer is mgr.wake
    else:
        assert mgr.while_forward is None and async_lookup.on_answer is None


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
        else:
            mgr.outputs_queue.put_nowait("fwd")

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


@pytest.mark.parametrize("fail", [False, True])
def test_the_side_channel_runs_kv_meta_off_the_rpc_thread(fail):
    proc = object.__new__(AsyncIOProc)
    proc.label = "test-worker"
    proc._kv_meta_lock = threading.Lock()
    seen = queue.Queue()

    def process_kvconnector_output(meta):
        seen.put((meta, threading.current_thread().name, proc._kv_meta_lock.locked()))
        if fail:
            raise ValueError("submit failed")

    proc.runners = [
        SimpleNamespace(process_kvconnector_output=process_kvconnector_output)
    ]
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
