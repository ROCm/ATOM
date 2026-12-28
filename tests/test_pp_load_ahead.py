# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_PP_LOAD_AHEAD` (`atom/model_engine/pp_load_ahead.py`): when the stages of
a pipeline start a step's tier loads. The later stages run the real stage loop
over real sockets; their runners are fakes whose forward waits for the stage
before to launch the same pass, as a hidden-state receive does."""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq
from aiter_stub import stubbed_aiter
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorMetadata,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    LoadOperationId,
)
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    NativeStateTransfer,
    SaveSpec,
)
from atom.model_engine.page_unit_checkpoint import (
    CheckpointRestoreOp,
    CheckpointStoreOp,
)
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateMaintenanceOps

with stubbed_aiter():
    from atom.distributed.pp_transport import (
        PPKVStatusPusher,
        PPStageTransport,
        stages_load_ahead,
    )
    from atom.kv_transfer.disaggregation.pp_kv_aggregator import PPKVAggregator
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
    from atom.model_engine.pp_load_ahead import (
        LoadAhead,
        _InUse,
        _touched_by,
        take_loads,
    )

STAGES, BLOCK = 4, 4
LAUNCH_S = 0.03  # what the slow pass takes to launch on a stage


def _batch(req_id=None, blocks=(), slots=(), meta=None, **ops):
    """A pass of request `req_id` over `blocks` and state `slots`; without one,
    a step of connector metadata alone."""
    seqs = {}
    if req_id is not None:
        seq = Sequence(list(range(BLOCK * max(1, len(blocks)))), block_size=BLOCK)
        seq.id = req_id
        seq.block_table = list(blocks)
        if slots:
            seq.has_per_req_cache = True
            seq.state_slot, seq.state_slots = slots[0], tuple(slots)
        seqs[req_id] = seq
    return ScheduledBatch(
        seqs=seqs,
        num_scheduled_tokens=[1] * len(seqs),
        total_tokens_num=len(seqs),
        connector_meta_output=meta,
        state_maintenance_ops=StateMaintenanceOps(**ops) if ops else None,
    )


def _load(req_id, blocks, slot=None, hbm=0, save=False):
    """`(request meta, state load or None)`: a load of `blocks` past `hbm` tokens
    and, with `slot`, of the state image into it."""
    req = LMCacheReqMeta(
        req_id,
        token_ids=[],
        block_ids=list(blocks),
        load_spec=LoadSpec(hbm, BLOCK * len(blocks), can_load=True),
        save_spec=SaveSpec(0) if save else None,
        load_operation=LoadOperationId(req_id, 0),
    )
    return req, None if slot is None else (req_id, 0xABC, slot)


def _meta(*loads, saves=(), stores=(), touches=()):
    meta = LMCacheOffloadMetadata()
    meta.requests = [req for req, _state in loads] + [
        LMCacheReqMeta(r, token_ids=[], block_ids=[], save_spec=SaveSpec(0))
        for r in saves
    ]
    meta.state_loads = [state for _req, state in loads if state is not None]
    meta.state_stores, meta.state_touches = list(stores), list(touches)
    meta.state_dispatched_at, meta.state_dispatch_clock = 12.5, "boot"
    return meta


# --- the order of loads and passes on four stages -----------------------------


class Stage:
    """A later stage: its engine loop on a thread, and the runner it talks to."""

    def __init__(self, rank, addrs, launched, log, load_ahead, ctx):
        self.rank, self.launched, self.log = rank, launched, log
        self.pusher = PPKVStatusPusher(rank, addrs["status"])
        self.transport = PPStageTransport(
            rank,
            STAGES,
            addrs["meta"],
            addrs["token"],
            kv_status_addr=addrs["status"],
            ctx=ctx,
        )
        self.stop = threading.Event()
        proc = self.proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
        proc.pp_rank, proc.is_last = rank, rank == STAGES - 1
        proc.pp_last_async_out, proc.kv_transfer_enabled = False, True
        proc._is_rl_weights_offloaded, proc._load_ahead = False, load_ahead
        proc._is_engine_held = lambda: False
        proc.pull_and_process_input_queue = self.stop.is_set
        proc.utility_handler, proc.utility_queue = MagicMock(), MagicMock()
        proc.scheduler = SimpleNamespace(
            kv_connector=None,
            block_manager=SimpleNamespace(block_size=BLOCK),
            close_kv_connector=lambda: None,
        )
        proc.pp_transport, proc.runner_mgr = self.transport, self
        self.thread = ThreadPoolExecutor(1, thread_name_prefix=f"stage{rank}")

    def start(self):
        self.loop = self.thread.submit(self.proc._downstream_busy_loop)

    # The runner: a load starts as its metadata comes and reports to the head
    # from its own thread; a forward launches behind the stage before.
    def _start_loads(self, meta):
        for sub in getattr(meta, "metas", [meta]):
            for req in getattr(sub, "requests", ()):
                if req.load_spec is not None:
                    self.log.append(("load", self.rank, req.req_id, time.monotonic()))
                    self.pusher.try_send(
                        KVConnectorOutput(finished_loading={req.load_operation})
                    )

    send_side_kv = _start_loads

    def call_func(self, name, *args, wait_out=False):
        if name == "process_kvconnector_output":
            self._start_loads(args[0])
        elif name == "forward":
            [req_id] = args[0].req_ids
            assert self.launched[self.rank - 1, req_id].wait(WAIT_S)
            time.sleep(LAUNCH_S)
            self.log.append(("launch", self.rank, req_id, time.monotonic()))
            self.launched[self.rank, req_id].set()

    def call_func_with_aggregation(self, name):
        return KVConnectorOutput()


class Pipeline:
    """The head's transport and quorum, and the later stages; stage 0 launches a
    pass when the test says so (`launch`)."""

    def __init__(self, tmp_path, load_ahead):
        self.ctx, self.log = zmq.Context(), []
        self.launched = {
            key: threading.Event() for key in itertools.product(range(STAGES), range(9))
        }
        addrs = {
            "meta": [f"ipc://{tmp_path}/meta{r}" for r in range(STAGES)],
            "token": f"ipc://{tmp_path}/token",
            "status": f"ipc://{tmp_path}/status",
        }
        self.head = PPStageTransport(
            0,
            STAGES,
            addrs["meta"],
            addrs["token"],
            kv_status_addr=addrs["status"],
            ctx=self.ctx,
        )
        self.stages = [
            Stage(r, addrs, self.launched, self.log, load_ahead, self.ctx)
            for r in range(1, STAGES)
        ]
        self.quorum, self.loaded = PPKVAggregator(STAGES), []
        for stage in self.stages:
            stage.start()

    def send(self, batch):
        """What the head does at a step: its own loads, then the metadata."""
        self.head.send_metadata(batch)
        for sub in getattr(batch.connector_meta_output, "metas", ()):
            for req in getattr(sub, "requests", ()):
                if req.load_spec is not None:
                    self._count(
                        0, KVConnectorOutput(finished_loading={req.load_operation})
                    )

    def _count(self, rank, output):
        self.loaded += self.quorum.ingest(rank, output).finished_loading

    def head_has(self, *operations):
        for rank, output in self.head.recv_kv_status():
            self._count(rank, output)
        return set(self.loaded) >= set(operations)

    def launch(self, req_id):
        self.launched[0, req_id].set()

    def events(self, kind, req_id):
        """`{stage: when}` of the `kind` events of `req_id`, one a stage."""
        found = [
            (e[1], e[3]) for e in list(self.log) if e[0] == kind and e[2] == req_id
        ]
        assert len(dict(found)) == len(found), "twice on one stage"
        return dict(found)

    def close(self):
        for launched in self.launched.values():
            launched.set()
        for stage in self.stages:
            stage.stop.set()
        for stage in self.stages:
            wait([stage.loop], WAIT_S)
            stage.thread.shutdown(wait=False)
            stage.pusher.close()
            stage.transport.close()
        self.head.close()
        self.ctx.term()


@pytest.fixture
def pipeline(tmp_path):
    built = []

    def build(load_ahead):
        built.append(Pipeline(tmp_path, load_ahead))
        return built[-1]

    yield build
    for p in built:
        p.close()
        # Ended, and by nothing but the stop.
        assert [stage.loop.exception(0) for stage in p.stages] == [None] * (STAGES - 1)


LATER = set(range(1, STAGES))


def _step_with_loads():
    """The pass of request 2 with the loads of 7 and 8, as P/D and tier carry it."""
    tier = _meta(_load(7, range(20, 24), slot=5), _load(8, range(24, 28)), saves=[1])
    return _batch(2, blocks=[10], slots=[1], meta=MultiConnectorMetadata([None, tier]))


OPS = [LoadOperationId(7, 0), LoadOperationId(8, 0)]


def test_in_order_the_loads_walk_down_the_stages_behind_the_pass_ahead(pipeline):
    """The measured stall: request 1's pass is slow to launch, and each stage
    starts the loads only once it has launched it."""
    p = pipeline(load_ahead=False)
    p.send(_batch(1, blocks=[1, 2], slots=[0]))
    p.send(_step_with_loads())
    time.sleep(0.2)
    assert not p.events("load", 7) and not p.head_has(OPS[0])
    p.launch(2)
    began = time.monotonic()
    p.launch(1)
    wait_until(lambda: p.head_has(*OPS), "every stage's load reports")
    launches, loads = p.events("launch", 1), p.events("load", 7)
    for stage in LATER:
        assert loads[stage] > launches[stage]
        assert loads[stage] - began >= stage * LAUNCH_S  # one launch later a stage


def test_ahead_every_stage_loads_while_the_pass_is_still_on_the_first(pipeline):
    p = pipeline(load_ahead=True)
    p.send(_batch(1, blocks=[1, 2], slots=[0]))
    p.send(_step_with_loads())
    # The head has its quorum, so it can schedule 7 and 8, and no later stage
    # has launched anything yet.
    wait_until(lambda: p.head_has(*OPS), "every stage's load reports")
    assert set(p.events("load", 7)) == set(p.events("load", 8)) == LATER
    assert not p.events("launch", 1)
    p.launch(1)
    p.launch(2)
    wait_until(lambda: len(p.events("launch", 2)) == len(LATER), "both passes")
    first, second = p.events("launch", 1), p.events("launch", 2)
    assert all(first[stage] < second[stage] for stage in LATER)  # passes in order
    assert set(p.events("load", 7)) == LATER and sorted(p.loaded, key=str) == OPS


def test_ahead_a_load_into_memory_the_queued_pass_uses_keeps_its_place(pipeline):
    """Request 1 was aborted: the head gave block 21 to request 7 while 1's pass
    is still queued on the stages. 8's load, over other blocks, goes ahead."""
    p = pipeline(load_ahead=True)
    p.send(_batch(1, blocks=[1, 21], slots=[0]))
    p.send(_step_with_loads())
    wait_until(lambda: p.head_has(OPS[1]), "request 8's load reports")
    time.sleep(0.05)
    assert not p.events("load", 7)
    p.launch(1)
    p.launch(2)
    wait_until(lambda: p.head_has(*OPS), "request 7's load reports")
    launches, loads = p.events("launch", 1), p.events("load", 7)
    assert all(loads[stage] > launches[stage] for stage in LATER)


def test_ahead_a_pass_the_stage_has_launched_no_longer_counts(pipeline):
    """Block 21 was request 1's; 1's pass is launched on every stage by the time
    7 loads into it, so only the pass still queued (3's) could hold it back."""
    p = pipeline(load_ahead=True)
    p.send(_batch(1, blocks=[1, 21], slots=[0]))
    p.launch(1)
    wait_until(lambda: len(p.events("launch", 1)) == len(LATER), "request 1's pass")
    p.send(_batch(3, blocks=[3], slots=[2]))
    p.send(_step_with_loads())
    wait_until(lambda: p.head_has(*OPS), "every stage's load reports")
    assert not p.events("launch", 3)


# --- which loads may go ahead --------------------------------------------------


def _split(meta, *ahead):
    """`take_loads` behind the batches `ahead`: ids of the KV loads and the state
    loads that go, and of those that stay."""

    def ids(m):
        if m is None:
            return [], []
        requests = [r.req_id for r in m.requests if r.load_spec is not None]
        return requests, [state[0] for state in m.state_loads]

    early = take_loads(meta, _InUse([_touched_by(b) for b in ahead]), BLOCK)
    return ids(early), ids(meta)


def _store(src=6, units=(30, 31), scratch=-1, step=-1):
    return CheckpointStoreOp(
        src, units, 1, "l", step=-1, scratch_slot=scratch, step_slot=step
    )


@pytest.mark.parametrize(
    "ahead",
    [
        _batch(1, blocks=[1, 21]),
        _batch(1, slots=[5]),
        _batch(1, slots=[0, 5]),
        _batch(1, relocations=((0, 5),)),
        _batch(1, relocations=((5, 0),)),
        _batch(1, block_copies=((9, 23),)),
        _batch(1, checkpoint_stores=(_store(units=(30, 22)),)),
        _batch(1, checkpoint_stores=(_store(src=5),)),
        _batch(1, checkpoint_stores=(_store(scratch=5),)),
        _batch(1, checkpoint_stores=(_store(step=5),)),
        _batch(1, checkpoint_restores=(CheckpointRestoreOp(5, (30,), 1, "l"),)),
        _batch(1, checkpoint_restores=(CheckpointRestoreOp(6, (20,), 1, "l"),)),
    ],
    ids=lambda batch: None,
)
def test_both_legs_stay_when_a_batch_ahead_uses_either_target(ahead):
    meta = _meta(_load(7, range(20, 24), slot=5))
    assert _split(meta, _batch(2, blocks=[3]), ahead) == (([], []), ([7], [7]))


@pytest.mark.parametrize("what", ["fork source", "mid-prompt checkpoint"])
def test_a_state_slot_a_forward_reads_or_writes_aside_counts(what):
    batch = _batch(1, slots=[0])
    if what == "fork source":
        batch.state_fork_srcs = [5]
    else:
        batch.state_save_all = [[(5, 128)]]
    meta = _meta(_load(7, range(20, 24), slot=5))
    assert _split(meta, batch) == (([], []), ([7], [7]))


def test_what_a_load_only_reads_or_a_pad_slot_is_no_conflict():
    # Blocks below the HBM prefix are shared with running requests; -1 is no slot.
    meta = _meta(_load(7, range(20, 24), slot=5, hbm=2 * BLOCK))
    ahead = _batch(1, blocks=[20, 21], slots=[-1], checkpoint_stores=(_store(),))
    assert _split(meta, ahead) == (([7], [7]), ([], []))


def test_only_the_loads_leave_and_the_rest_keeps_its_place():
    tier = _meta(
        _load(7, range(20, 24), slot=5, save=True),
        _load(8, range(24, 28)),
        saves=[3],
        stores=["store"],
        touches=["touch"],
    )
    tier.state_loads.append((9, 0xDEF, 4))  # KV resident: the state alone
    tier.state_drops = [1]
    send = ConnectorMetadata()
    meta = MultiConnectorMetadata([send, tier])
    early = take_loads(meta, _InUse([]), BLOCK)
    assert early.metas[0] is None and meta.metas[0] is send
    [_, ahead] = early.metas
    assert [(r.req_id, r.save_spec) for r in ahead.requests] == [(7, None), (8, None)]
    assert [state[0] for state in ahead.state_loads] == [7, 9]
    # The deadline of a state load counts from the head's dispatch, here too.
    assert (ahead.state_dispatched_at, ahead.state_dispatch_clock) == (12.5, "boot")
    assert not (ahead.state_stores or ahead.state_touches or ahead.state_drops)
    # Request 7's save stays, without the load; so do 3's and the state work.
    assert [(r.req_id, r.load_spec) for r in tier.requests] == [(7, None), (3, None)]
    assert tier.requests[0].save_spec is not None and tier.state_loads == []
    assert (tier.state_stores, tier.state_touches) == (["store"], ["touch"])
    assert tier.state_drops == [1]
    assert take_loads(meta, _InUse([]), BLOCK) is None  # each load leaves once


def test_a_load_that_writes_state_named_elsewhere_keeps_its_place():
    req, _ = _load(7, range(20, 24))
    req.native_state = NativeStateTransfer((3,), 4, 5, destination_slot=1)
    assert _split(_meta((req, None))) == (([], []), ([7], []))


# --- the reader ----------------------------------------------------------------


class _Feed:
    """A transport that yields `batches`, then nothing."""

    def __init__(self, *batches):
        self.batches = list(batches)

    def recv_metadata(self, timeout_ms=None):
        if self.batches:
            return self.batches.pop(0)
        time.sleep(0.001)
        return None


def _drain(reader, n):
    got = []
    wait_until(
        lambda: len(got) == n or got.append(reader.recv_metadata(100)) or len(got) == n,
        "the batches",
    )
    return got


def test_a_batch_is_in_front_until_it_is_launched():
    feed, sent = _Feed(_batch(1, blocks=[21])), []
    reader = LoadAhead(feed, sent.append, BLOCK, rank=1)
    try:
        _drain(reader, 1)
        feed.batches.append(_batch(meta=_meta(_load(7, range(20, 24)))))
        [held_back] = _drain(reader, 1)
        assert not sent and len(held_back.connector_meta_output.requests) == 1
        reader.launched()
        reader.launched()
        feed.batches.append(_batch(meta=_meta(_load(8, range(20, 24)))))
        [split] = _drain(reader, 1)
        assert [r.req_id for r in sent[0].requests] == [8]
        assert split.connector_meta_output.requests == []
    finally:
        reader.close()
    assert not reader._thread.is_alive()


def test_an_engine_that_runs_nothing_starts_no_load():
    sent = []
    reader = LoadAhead(
        _Feed(_batch(meta=_meta(_load(7, [20])))), sent.append, BLOCK, 1, lambda: True
    )
    try:
        [batch] = _drain(reader, 1)
    finally:
        reader.close()
    assert not sent and len(batch.connector_meta_output.requests) == 1


def test_a_failed_send_ends_the_stage_loop():
    """A runner that takes nothing off its side channel is broken: the load
    would never report, so the engine must not run on."""

    def refuse(meta):
        raise zmq.Again

    reader = LoadAhead(_Feed(_batch(meta=_meta(_load(7, [20])))), refuse, BLOCK, 1)
    try:
        with pytest.raises(RuntimeError, match="metadata reader failed"):
            reader.recv_metadata(timeout_ms=int(WAIT_S * 1000))
    finally:
        reader.close()


def test_the_log_says_what_the_order_would_have_cost(monkeypatch, caplog):
    monkeypatch.setenv("OFFLOAD_PROFILE", "1")
    feed = _Feed(
        _batch(1, blocks=[21]),
        _batch(meta=_meta(_load(7, range(20, 24)), _load(8, [30]))),
    )
    reader = LoadAhead(feed, lambda meta: None, BLOCK, rank=2)
    try:
        with caplog.at_level("INFO", logger="atom"):
            _drain(reader, 2)
    finally:
        reader.close()
    [line] = [r.getMessage() for r in caplog.records if "PP-LOAD-AHEAD" in r.message]
    assert "rank=2 loads=1 in_order=1 passes_ahead=1" in line


# --- where it is on ------------------------------------------------------------


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("value", [None, "0", "1"])
def test_it_needs_the_switch_and_stages_that_push(monkeypatch, value, tp):
    monkeypatch.delenv("ATOM_PP_LOAD_AHEAD", raising=False)
    if value is not None:
        monkeypatch.setenv("ATOM_PP_LOAD_AHEAD", value)
    config = SimpleNamespace(
        pipeline_parallel_size=4,
        tensor_parallel_size=tp,
        kv_transfer_config={"kv_connector": "mooncake_store", "kv_role": "kv_both"},
    )
    assert stages_load_ahead(config) is (value == "1" and tp == 1)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("on", [True, False])
def test_only_a_later_stage_reads_ahead(monkeypatch, rank, on):
    monkeypatch.setenv("ATOM_PP_LOAD_AHEAD", "1" if on else "0")
    monkeypatch.setenv("ATOM_PP_IPC", "0")

    def engine_core_init(self, config, input_address, output_address):
        self.label = "stage"
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False)
        )

    # The class's own module and base: modules imported under the stub are dropped.
    monkeypatch.setitem(
        PPEngineCoreProc.__init__.__globals__, "PPStageTransport", MagicMock()
    )
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=1,
        kv_transfer_config={"kv_connector": "mooncake_store", "kv_role": "kv_both"},
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=rank, pp_meta_addrs=[], pp_token_addr=""
        ),
    )
    assert PPEngineCoreProc(config, "in", "out")._load_ahead is (on and rank == 1)
