# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A PP head's offload loads sent to the later stages ahead of their batch
(`pp_load_fanout`), on CPU: a stage starts them during a forward, each once,
only where no batch in flight touches what they write; everything else keeps
its place behind the forwards, and a failed load still reaches the head."""

import pickle
import shutil
import tempfile
import threading
import time
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import test_mooncake_store_offload as offload
import torch
import zmq
from aiter_stub import atom_without_aiter, stubbed_aiter
from prometheus_client import CollectorRegistry

from atom.distributed.pp_transport import PPKVStatusPusher, PPStageTransport
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorMetadata,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    LoadOperationId,
    SaveOperationId,
)
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    SaveSpec,
)
from atom.kv_transfer.offload.pp_load_fanout import (
    LOAD_OUTCOMES,
    Footprint,
    PPLoadFanout,
    PPLoadReceiver,
    load_fanout_addr,
    load_id,
    loads_only,
    offload_metas,
)
from atom.model_engine.page_unit_checkpoint import (
    CheckpointRestoreOp,
    CheckpointStoreOp,
)
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, new_block_table
from atom.model_engine.state_runtime import StateMaintenanceOps
from tests.conftest import MockConfig

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

_CPU = torch.device("cpu")

# The real Store worker on CPU fakes, for the failure report.
aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker


def _load(rid, blocks, *, lmc=16):
    return LMCacheReqMeta(
        req_id=rid,
        token_ids=[],
        block_ids=list(blocks),
        load_spec=LoadSpec(hbm_cached_tokens=0, lmcache_cached_tokens=lmc),
        load_operation=LoadOperationId(rid, 0),
    )


def _save(rid):
    return LMCacheReqMeta(
        req_id=rid,
        token_ids=[],
        block_ids=[1],
        save_spec=SaveSpec(skip_leading_tokens=0),
        save_operation=SaveOperationId(rid, 0),
    )


def _step_meta():
    """One step of a producer with an offload store beside its P/D transfer:
    two loads (7 with its state leg), a save, a state-only load, a store, a
    touch, two unpins and a P/D send."""
    off = LMCacheOffloadMetadata()
    off.requests = [_load(7, [10, 11]), _save(5), _load(8, [12, 13])]
    off.state_loads = [(7, 0xABC, 3), (9, 0xDEF, 4)]
    off.state_stores = [("store-op", (40, 41))]
    off.state_touches = ["touch"]
    off.lookup_requests_in_step = ["7", "6"]
    pd = ConnectorMetadata()
    pd.reqs_to_send = {5: 1.0}
    return MultiConnectorMetadata([pd, off])


def _work(meta):
    """What a connector is asked to do with `meta`, in order."""
    out = []
    for off in offload_metas(meta):
        out += [("load", r.req_id) for r in off.requests if r.load_spec]
        out += [("save", r.req_id) for r in off.requests if r.save_spec]
        out += [("state_load", rid) for rid, _h, _slot in off.state_loads]
        out += [("state_store", op) for op, _units in off.state_stores]
        out += [("touch", touch) for touch in off.state_touches]
        out += [("unpin", sid) for sid in off.lookup_requests_in_step]
    for sub in getattr(meta, "metas", ()):
        if sub is not None and not isinstance(sub, LMCacheOffloadMetadata):
            out += [("send", rid) for rid in sub.reqs_to_send]
    return out


def _until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class _Connector:
    """A stage's connector: what each `start_load_kv` was handed."""

    def __init__(self):
        self.starts = []

    def start_load_kv(self, meta):
        self.starts.append(_work(meta))


@pytest.fixture
def addrs():
    # Short: an ipc path is at most ~107 bytes.
    root = tempfile.mkdtemp(prefix="plf")
    yield [f"ipc://{root}/meta{i}" for i in range(2)] + [f"ipc://{root}/kv"]
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class _Pipeline:
    """A PP head and its stage 1, whose runner takes one call at a time.

    The head's transport sends each batch to the stage's engine core, and the
    loads in it ahead to the stage's runner. The runner is armed as the
    stage's engine loop arms it (`start_pp_load_fanout`); its thread runs a
    forward, then the next batch's connector dispatch, as the worker does.
    """

    def __init__(self, addrs, runner_module, monkeypatch):
        meta_addrs, self._ctx = addrs[:2], zmq.Context()
        self.head = PPStageTransport(0, 2, meta_addrs, addrs[2], ctx=self._ctx)
        self.head.load_fanout = PPLoadFanout(meta_addrs, list)
        self.stage = PPStageTransport(1, 2, meta_addrs, addrs[2], ctx=self._ctx)
        self.connector = _Connector()
        monkeypatch.setattr(runner_module, "get_kvconnector", lambda: self.connector)
        mr = runner_module.ModelRunner
        pc = SimpleNamespace(pp_meta_addrs=meta_addrs, pipeline_parallel_rank=1)
        self.runner = SimpleNamespace(
            config=SimpleNamespace(parallel_config=pc),
            device=_CPU,
            pp_stage_metrics=None,
            async_proc_aggregation=lambda: KVConnectorOutput(),
        )
        self.runner.process_kvconnector_output = types.MethodType(
            mr.process_kvconnector_output, self.runner
        )
        assert mr.start_pp_load_fanout(self.runner) is True
        self.in_forward = threading.Event()
        self.end_forward = threading.Event()
        self.dispatched = threading.Event()

    def run_forward_then_next_batch(self):
        def worker():
            self.in_forward.set()
            self.end_forward.wait(10)
            batch = self.stage.recv_metadata(timeout_ms=5000)
            self.runner.process_kvconnector_output(batch.connector_meta_output)
            self.dispatched.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        assert self.in_forward.wait(5)
        return thread

    def send(self, meta):
        self.head.send_metadata(SimpleNamespace(req_ids=[], connector_meta_output=meta))

    def close(self):
        self.end_forward.set()
        self.runner._pp_load_fanout.close()
        self.head.close()
        self.stage.close()
        self._ctx.term()


# --- a stage starts a load sent ahead during a forward, once ---------------


def test_a_stage_starts_a_load_sent_ahead_while_its_runner_runs_a_forward(
    addrs, runner_module, monkeypatch
):
    pipe = _Pipeline(addrs, runner_module, monkeypatch)
    try:
        thread = pipe.run_forward_then_next_batch()
        pipe.send(_step_meta())
        # The runner's thread is still in its forward when the loads start.
        assert _until(lambda: pipe.connector.starts)
        assert not pipe.dispatched.is_set()
        assert pipe.connector.starts == [[("load", 7), ("load", 8), ("state_load", 7)]]
        pipe.end_forward.set()
        assert pipe.dispatched.wait(5)
        thread.join(5)
        # The batch's own copy starts everything else, and neither load again.
        assert pipe.connector.starts[1:] == [
            [
                ("save", 5),
                ("state_load", 9),
                ("state_store", "store-op"),
                ("touch", "touch"),
                ("unpin", "6"),
                ("send", 5),
            ]
        ]
    finally:
        pipe.close()


def test_a_load_whose_batch_reaches_the_runner_first_is_not_started_again():
    connector = _Connector()
    receiver = PPLoadReceiver("inproc://plf-receiver", connector.start_load_kv, _CPU)
    head = PPLoadFanout([], list)
    head._socks = [zmq.Context.instance().socket(zmq.PUSH)]
    try:
        # The batch, marked as the head marks it, is dispatched first ...
        meta = _step_meta()
        [off] = offload_metas(meta)
        off.fanned_out_loads = frozenset({LoadOperationId(7, 0), LoadOperationId(8, 0)})
        receiver.skipping_started(connector.start_load_kv)(meta)
        assert connector.starts == [_work(_step_meta())]
        # ... and the copy sent ahead, taken after, starts nothing.
        head._socks[0].connect("inproc://plf-receiver")
        head.publish(SimpleNamespace(req_ids=[], connector_meta_output=_step_meta()))
        assert _until(lambda: not receiver._seen)
        time.sleep(0.1)
        assert connector.starts == [_work(_step_meta())]
    finally:
        receiver.close()
        head.close()


def test_a_load_goes_ahead_to_every_stage_or_to_none():
    """A stage whose queue is full gets no copy, so none does: the one that
    did would leave the full stage's batch copy in its `_seen` for good."""
    ctx = zmq.Context.instance()
    full = ctx.socket(zmq.PULL)  # read by no one
    full.setsockopt(zmq.RCVHWM, 1)
    full.bind("inproc://plf-full")
    stuck = ctx.socket(zmq.PUSH)
    stuck.setsockopt(zmq.SNDHWM, 1)
    stuck.connect("inproc://plf-full")
    while stuck.poll(0, zmq.POLLOUT):
        stuck.send(b"x", zmq.NOBLOCK)
    stages = [_Connector(), _Connector()]
    receivers = [
        PPLoadReceiver(f"inproc://plf-stage{i}", c.start_load_kv, _CPU)
        for i, c in enumerate(stages)
    ]
    head = PPLoadFanout([], list)
    head._socks = [ctx.socket(zmq.PUSH), stuck]
    head._socks[0].connect("inproc://plf-stage0")
    try:
        meta = _step_meta()
        head.publish(SimpleNamespace(req_ids=[], connector_meta_output=meta))
        [off] = offload_metas(meta)
        assert off.fanned_out_loads == frozenset()
        time.sleep(0.2)
        assert stages[0].starts == []  # the writable stage got nothing either
        for receiver, connector in zip(receivers, stages):
            receiver.skipping_started(connector.start_load_kv)(meta)
            assert connector.starts == [_work(_step_meta())]
            assert receiver._seen == set()
    finally:
        for receiver in receivers:
            receiver.close()
        head.close()
        full.close(linger=0)


# --- the head sends ahead only what no batch in flight touches -------------


def _pp_scheduler():
    return Scheduler(
        MockConfig(
            pipeline_parallel_size=2,
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=4096,
            kv_cache_block_size=16,
            num_kvcache_blocks=256,
        )
    )


def _sent_ahead(head, meta, sock):
    head.publish(SimpleNamespace(req_ids=[], connector_meta_output=meta))
    got = []
    while sock.poll(200):
        got.append(_work(pickle.loads(sock.recv())))
    return got


@pytest.fixture
def stage_sock():
    sock = zmq.Context.instance().socket(zmq.PULL)
    sock.bind("inproc://plf-stage")
    yield sock
    sock.close(linger=0)


def _head_to(in_flight):
    head = PPLoadFanout([], lambda: list(in_flight))
    sock = zmq.Context.instance().socket(zmq.PUSH)
    sock.connect("inproc://plf-stage")
    head._socks = [sock]
    return head


def test_a_load_into_blocks_a_batch_in_flight_held_waits_for_its_batch(stage_sock):
    """The abort a later chunk outlives: the scheduler frees a request's blocks
    while its next chunk still runs on later stages, and hands them to a load."""
    sched = _pp_scheduler()
    seq = Sequence(token_ids=list(range(200)), block_size=16)
    sched.add(seq)
    in_flight = deque()
    head = _head_to(in_flight)
    try:
        for _ in range(2):  # the prompt's first two chunks, both in flight
            batch, _seqs = sched.schedule()
            head.publish(batch)
            in_flight.append(batch)
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(9, [400, 401])]
        # Untouched, a batch in flight holds nothing back.
        assert _sent_ahead(head, meta, stage_sock) == [[("load", 9)]]
        freed = list(seq.block_table)
        sched.block_manager.deallocate(seq)  # what postprocess does on an abort
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(10, freed[:2])]
        assert _sent_ahead(head, meta, stage_sock) == []
        assert meta.fanned_out_loads == frozenset()  # the batch carries it as before
        in_flight.popleft()
        assert _sent_ahead(head, meta, stage_sock) == []  # the second chunk still runs
        in_flight.popleft()
        assert _sent_ahead(head, meta, stage_sock) == [[("load", 10)]]
        assert meta.fanned_out_loads == {LoadOperationId(10, 0)}
    finally:
        head.close()


def _batch(*, slots=(), units=(), rows=()):
    return SimpleNamespace(
        req_ids=[1],
        connector_meta_output=None,
        block_tables=[new_block_table(row) for row in rows],
        state_slots=[list(slots)],
        state_fork_srcs=[-1],
        state_save_all=[[]],
        state_maintenance_ops=StateMaintenanceOps(block_copies=tuple(units)),
    )


def test_a_load_whose_state_slot_or_units_a_batch_in_flight_uses_waits(stage_sock):
    in_flight = [_batch(slots=(3, 5), units=[(20, 21)], rows=[[1, 2]])]
    head = _head_to(in_flight)
    try:
        head.publish(in_flight[0])
        meta = LMCacheOffloadMetadata()
        # 7's state leg writes slot 3; 8 writes block 21; 11 neither.
        meta.requests = [_load(7, [30]), _load(8, [21]), _load(11, [31])]
        meta.state_loads = [(7, 0xABC, 3), (11, 0xDEF, 4)]
        assert _sent_ahead(head, meta, stage_sock) == [
            [("load", 11), ("state_load", 11)]
        ]
        assert meta.fanned_out_loads == {LoadOperationId(11, 0)}
    finally:
        head.close()


def _store(slot, units=(), *, scratch=-1, step=-1):
    return CheckpointStoreOp(
        slot, tuple(units), 0, "page", scratch_slot=scratch, step_slot=step
    )


def _restore(slot, units=()):
    return CheckpointRestoreOp(slot, tuple(units), 0, "page")


# Each way a batch in flight can touch load 7's state slot 3 or its block 21.
_TOUCHES = {
    "state_slots": {"state_slots": [[3]]},
    "state_fork_srcs": {"state_fork_srcs": [3]},
    "state_save_all": {"state_save_all": [[(3, 0)]]},
    "relocations": {"ops": StateMaintenanceOps(relocations=((9, 3),))},
    "checkpoint_store_slot": {
        "ops": StateMaintenanceOps(checkpoint_stores=(_store(3),))
    },
    "checkpoint_store_scratch": {
        "ops": StateMaintenanceOps(checkpoint_stores=(_store(9, scratch=3),))
    },
    "checkpoint_store_step_slot": {
        "ops": StateMaintenanceOps(checkpoint_stores=(_store(9, step=3),))
    },
    "checkpoint_store_units": {
        "ops": StateMaintenanceOps(checkpoint_stores=(_store(9, [21]),))
    },
    "checkpoint_restore_slot": {
        "ops": StateMaintenanceOps(checkpoint_restores=(_restore(3),))
    },
    "checkpoint_restore_units": {
        "ops": StateMaintenanceOps(checkpoint_restores=(_restore(9, [21]),))
    },
    "block_copies": {"ops": StateMaintenanceOps(block_copies=((20, 21),))},
    "post_forward_store_slot": {
        "ops": StateMaintenanceOps(post_forward_stores=(_store(3),))
    },
    "post_forward_store_units": {
        "ops": StateMaintenanceOps(post_forward_stores=(_store(9, [21]),))
    },
}


@pytest.mark.parametrize("touch", sorted(_TOUCHES))
def test_a_load_a_batch_in_flight_touches_waits_until_it_retires(stage_sock, touch):
    """The batch's table is unchanged, so only its state work holds the load:
    sent once the batch retires."""
    fields = dict(_TOUCHES[touch])
    batch = _batch(rows=[[1, 2]])
    batch.state_maintenance_ops = fields.pop("ops", StateMaintenanceOps())
    vars(batch).update(fields)
    in_flight = [batch]
    head = _head_to(in_flight)
    try:
        head.publish(batch)
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(7, [21])]
        meta.state_loads = [(7, 0xABC, 3)]
        assert _sent_ahead(head, meta, stage_sock) == []
        assert meta.fanned_out_loads == frozenset()
        in_flight.clear()
        assert _sent_ahead(head, meta, stage_sock) == [[("load", 7), ("state_load", 7)]]
    finally:
        head.close()


def test_a_load_sent_ahead_keeps_the_schedulers_state_dispatch_stamp(stage_sock):
    """The state tier's read window counts from the scheduler's stamp, on the
    copy sent ahead and on what the receiving stage starts from it."""
    head = _head_to([])
    try:
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(7, [30])]
        meta.state_loads = [(7, 0xABC, 3)]
        meta.state_dispatched_at, meta.state_dispatch_clock = 12.5, "clock-a"
        head.publish(SimpleNamespace(req_ids=[], connector_meta_output=meta))
        assert stage_sock.poll(1000)
        sent = pickle.loads(stage_sock.recv())
        started = loads_only(sent, {LoadOperationId(7, 0)})
        for out in (sent, started):
            assert (out.state_dispatched_at, out.state_dispatch_clock) == (
                12.5,
                "clock-a",
            )
    finally:
        head.close()


def test_a_footprint_reads_a_scheduled_batch():
    sched = _pp_scheduler()
    sched.add(Sequence(token_ids=list(range(40)), block_size=16))
    batch, _seqs = sched.schedule()
    footprint = Footprint.of(batch)
    assert [list(row) for row, _version in footprint.rows] == [
        list(batch.block_tables[0])
    ]
    assert not footprint.released()


# --- what stays behind the forwards, and failures ---------------------------


def test_the_head_sends_nothing_but_load_starts_ahead(stage_sock):
    head = _head_to([])
    try:
        meta = _step_meta()
        assert _sent_ahead(head, meta, stage_sock) == [
            [("load", 7), ("load", 8), ("state_load", 7)]
        ]
        # The batch still carries every load, and names the ones sent ahead.
        assert _work(meta) == _work(_step_meta())
        [off] = offload_metas(meta)
        assert off.fanned_out_loads == {LoadOperationId(7, 0), LoadOperationId(8, 0)}
    finally:
        head.close()


def _unstored_load(rid):
    req = offload._load_req(rid, hbm=0, lmc=16, block_ids=[4, 5, 6, 7])
    req.chunk_hashes = offload._hashes(16, offset=1000)
    return req


def test_a_failed_load_sent_ahead_reaches_the_head_before_its_batch(make_worker, addrs):
    worker, _gpu = make_worker()
    worker._do_save_req(offload._save_req(42, 16))  # 42's prompt is in the Store
    ctx = zmq.Context()
    head = PPStageTransport(
        0, 2, addrs[:2], "inproc://tok", kv_status_addr=addrs[2], ctx=ctx
    )
    worker._load_terminal_pusher = PPKVStatusPusher(1, addrs[2])
    head.load_fanout = PPLoadFanout(addrs[:2], list)
    receiver = PPLoadReceiver(load_fanout_addr(addrs[1]), worker.start_load_kv, _CPU)
    meta = LMCacheOffloadMetadata()
    meta.requests = [
        offload._load_req(42, hbm=0, lmc=16, block_ids=[0, 1, 2, 3]),
        _unstored_load(43),
    ]
    try:
        worker.get_finished()  # the save's reports
        head.send_metadata(SimpleNamespace(req_ids=[], connector_meta_output=meta))
        got = []
        assert _until(
            lambda: got.extend(head.recv_kv_status(timeout_ms=10)) or len(got) >= 2
        )
        loaded = {i for _rank, out in got for i in out.finished_loading}
        failed = {i for _rank, out in got for i in out.failed_loading}
        assert {rank for rank, _out in got} == {1}
        assert (loaded, failed) == ({LoadOperationId(42, 0)}, {LoadOperationId(43, 0)})
        # The batch's copy, dispatched after, starts neither again.
        receiver.skipping_started(worker.start_load_kv)(meta)
        time.sleep(0.3)
        assert head.recv_kv_status(timeout_ms=100) == []
        assert worker.get_finished().is_empty()
    finally:
        receiver.close()
        worker._load_terminal_pusher.close()
        head.close()
        ctx.term()


# --- where the fan-out is armed ----------------------------------------------


@pytest.mark.parametrize("pushes", [True, False])
def test_a_later_stage_arms_its_runner_before_its_first_batch(pushes):
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.is_last = False
    proc.kv_transfer_enabled = True
    proc._pp_load_fanout = pushes
    proc.scheduler = MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = MagicMock()
    proc.utility_queue = MagicMock()
    proc._is_engine_held = lambda: False
    ticks = iter(range(3))
    proc.pull_and_process_input_queue = lambda: next(ticks) >= 2
    events = []
    proc.pp_transport = MagicMock()
    proc.pp_transport.recv_metadata.side_effect = lambda timeout_ms: events.append(
        "recv"
    )
    proc.runner_mgr = SimpleNamespace(
        call_func=lambda name, *a, wait_out=False: events.append(name),
        call_func_with_aggregation=lambda name: None,
    )
    proc._downstream_busy_loop()
    armed = ["start_pp_load_fanout"] if pushes else []
    assert events[: len(armed) + 1] == [*armed, "recv"]


@pytest.mark.parametrize(("pushes", "switch"), [(True, "1"), (False, "1"), (True, "0")])
def test_the_head_sends_loads_ahead_where_stages_push(pushes, switch, monkeypatch):
    monkeypatch.setenv("ATOM_PP_STORE_LOAD_FANOUT", switch)

    def engine_core_init(self, config, input_address, output_address):
        self.label = "pp-head"
        self.runner_mgr = SimpleNamespace()
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False)
        )

    globals_ = PPEngineCoreProc.__init__.__globals__
    monkeypatch.setitem(globals_, "PPStageTransport", MagicMock())
    monkeypatch.setitem(globals_, "pp_ipc_enabled", lambda config: False)
    monkeypatch.setitem(globals_, "stages_push_load_terminals", lambda c: pushes)
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        enable_rapidserve=False,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=0,
            data_parallel_rank=0,
            pp_meta_addrs=[],
            pp_token_addr="",
        ),
    )
    head = PPEngineCoreProc(config, "in", "out")
    armed = pushes and switch == "1"
    assert isinstance(head.pp_transport.load_fanout, PPLoadFanout) is armed
    if armed:
        batch = SimpleNamespace()
        head._in_flight.append((batch, {}, False))
        assert head.pp_transport.load_fanout._in_flight() == [batch]


def _fanout_counts(registry):
    labels = {"dp_rank": "0", "engine_role": "default"}

    def count(name, outcome):
        return registry.get_sample_value(name, {**labels, "outcome": outcome})

    return (
        {o: count("atom:pp_load_fanout_loads_total", o) for o in LOAD_OUTCOMES},
        {o: count("atom:pp_load_fanout_batches_total", o) for o in ("sent", "held")},
    )


def test_the_head_counts_each_load_it_sends_ahead_or_holds_and_why(stage_sock):
    registry = CollectorRegistry()
    in_flight = []
    head = PPLoadFanout([], lambda: list(in_flight), registry=registry)
    sock = zmq.Context.instance().socket(zmq.PUSH)
    sock.connect("inproc://plf-stage")
    head._socks = [sock]
    ctx = zmq.Context.instance()
    full = ctx.socket(zmq.PULL)  # read by no one
    full.setsockopt(zmq.RCVHWM, 1)
    full.bind("inproc://plf-count-full")
    stuck = ctx.socket(zmq.PUSH)
    stuck.setsockopt(zmq.SNDHWM, 1)
    stuck.connect("inproc://plf-count-full")
    while stuck.poll(0, zmq.POLLOUT):
        stuck.send(b"x", zmq.NOBLOCK)
    try:
        _sent_ahead(head, LMCacheOffloadMetadata(), stage_sock)  # no load: no count
        _sent_ahead(head, _step_meta(), stage_sock)  # loads 7 and 8 go ahead
        # A batch in flight writes state slot 3: 7's state leg waits, 11 goes.
        batch = _batch(slots=(3,), rows=[[1, 2]])
        in_flight.append(batch)
        head.publish(batch)
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(7, [30]), _load(11, [31])]
        meta.state_loads = [(7, 0xABC, 3)]
        _sent_ahead(head, meta, stage_sock)
        # Its table lost a block: no load goes ahead while it runs.
        batch.block_tables[0].pop()
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(12, [32]), _load(13, [33]), _save(14)]
        assert _sent_ahead(head, meta, stage_sock) == []
        # Retired; a stage's queue is full.
        in_flight.clear()
        head._socks = [stuck]
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(15, [34]), _load(16, [35])]
        head.publish(SimpleNamespace(req_ids=[], connector_meta_output=meta))
        assert _fanout_counts(registry) == (
            {"sent": 3, "released": 2, "socket_full": 2, "state_busy": 1},
            {"sent": 2, "held": 2},
        )
    finally:
        head.close()
        sock.close(linger=0)
        full.close(linger=0)


def test_the_load_id_is_the_one_a_load_reports_under():
    assert load_id(_load(7, [1])) == LoadOperationId(7, 0)


# --- the receiver's failures and shutdown ------------------------------------


class _BlockedStart:
    """A `start_load_kv` that blocks until released, then raises or returns."""

    def __init__(self, fail):
        self.entered, self.release, self.fail = (
            threading.Event(),
            threading.Event(),
            fail,
        )

    def __call__(self, meta):
        self.entered.set()
        self.release.wait(10)
        if self.fail:
            raise ValueError("start failed")


def _receiver_with_load_in_start(addr, fail):
    start = _BlockedStart(fail)
    receiver = PPLoadReceiver(addr, start, _CPU)
    sock = zmq.Context.instance().socket(zmq.PUSH)
    sock.connect(addr)
    meta = LMCacheOffloadMetadata()
    meta.requests = [_load(7, [30])]
    sock.send(pickle.dumps(meta))
    assert start.entered.wait(5)
    return receiver, start, sock


def _batch_naming_load_7():
    meta = LMCacheOffloadMetadata()
    meta.requests = [_load(7, [30])]
    meta.fanned_out_loads = frozenset({LoadOperationId(7, 0)})
    return meta


@pytest.mark.parametrize("call", ["dispatch", "status_poll"])
def test_a_load_start_that_fails_while_the_batch_waits_fails_the_runner(call):
    """The batch's dispatch (or the status poll) queued behind a start that then
    raises sees the failure, not a load marked started and skipped."""
    receiver, start, sock = _receiver_with_load_in_start("inproc://plf-fail", True)
    connector = _Connector()
    if call == "dispatch":
        run = lambda: receiver.skipping_started(connector.start_load_kv)(
            _batch_naming_load_7()
        )
    else:
        run = receiver.locked(lambda: KVConnectorOutput())
    errors = []

    def runner():
        try:
            run()
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=runner, daemon=True)
    try:
        thread.start()
        time.sleep(0.1)
        assert thread.is_alive(), "the runner waits on the receiver's lock"
        start.release.set()
        thread.join(5)
        assert [type(e.__cause__) for e in errors] == [ValueError]
        assert connector.starts == []
    finally:
        start.release.set()
        receiver.close()
        sock.close(linger=0)


def test_closing_the_receiver_under_a_load_start_fails_rather_than_returning():
    receiver, start, sock = _receiver_with_load_in_start("inproc://plf-close", False)
    try:
        with pytest.raises(RuntimeError, match="still runs"):
            receiver.close(timeout=0.2)
    finally:
        start.release.set()
        receiver.close()
        sock.close(linger=0)


def test_the_receiver_thread_takes_the_stage_device_before_it_starts_a_load(
    monkeypatch,
):
    """A load start records events on the current stream: on the receiver's
    thread that must be the stage's GPU, not device 0."""
    calls = []
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda d: calls.append((threading.current_thread().name, d)),
    )
    stage_gpu = torch.device("cuda", 1)
    receiver = PPLoadReceiver(
        "inproc://plf-device", lambda meta: calls.append("start"), stage_gpu
    )
    sock = zmq.Context.instance().socket(zmq.PUSH)
    sock.connect("inproc://plf-device")
    try:
        meta = LMCacheOffloadMetadata()
        meta.requests = [_load(7, [30])]
        sock.send(pickle.dumps(meta))
        assert _until(lambda: "start" in calls)
        assert calls == [("pp-load-fanout", stage_gpu), "start"]
    finally:
        receiver.close()
        sock.close(linger=0)


@pytest.mark.parametrize("receiver_close_fails", [False, True])
def test_runner_exit_ends_the_receiver_before_it_closes_the_connector(
    addrs, runner_module, monkeypatch, receiver_close_fails
):
    """`ModelRunner.exit` stops the receiver's thread before the connector it
    starts loads on is closed, and leaves the connector open if it cannot."""
    events = []

    class _ClosingConnector(_Connector):
        def close(self):
            events.append(("connector_close", receiver._thread.is_alive()))

    connector = _ClosingConnector()
    monkeypatch.setattr(runner_module, "get_kvconnector", lambda: connector)
    monkeypatch.setattr(runner_module, "destroy_dist_env", lambda: None)
    monkeypatch.setattr(runner_module.torch.cuda, "empty_cache", lambda: None)
    mr = runner_module.ModelRunner
    pc = SimpleNamespace(pp_meta_addrs=addrs[:2], pipeline_parallel_rank=1)
    runner = SimpleNamespace(
        config=SimpleNamespace(parallel_config=pc),
        device=_CPU,
        process_kvconnector_output=lambda meta: None,
        async_proc_aggregation=lambda: KVConnectorOutput(),
        still_running=True,
        vision_embeddings=SimpleNamespace(clear=lambda: None),
        structured_compile_executor=None,
        req_graph=object(),
    )
    assert mr.start_pp_load_fanout(runner) is True
    receiver = runner._pp_load_fanout
    if receiver_close_fails:

        def failing_close():
            raise RuntimeError("receiver still starting a load")

        receiver.close = failing_close
    try:
        if receiver_close_fails:
            with pytest.raises(RuntimeError, match="still starting"):
                mr.exit(runner)
            assert events == []
        else:
            mr.exit(runner)
            assert events == [("connector_close", False)]
    finally:
        type(receiver).close(receiver)
