# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_STATE_TIER_DROP_RETRY_S`: superseded state images leave a Store that leases
what a lookup finds and removes nothing leased. On CPU.

First a worker's half and the lookups' alone. Then `Pipeline`: the real scheduler,
block manager and both connector halves over eight stages with a Store pool each, while
random conversations go through them. Every thread is stepped by hand in a random
order, so stages lag behind each other as they do behind queued passes, and a seed
gives the same run each time."""

from __future__ import annotations

import queue
import random
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as store_tests
import test_mooncake_store_state_tier as tier_tests
import torch
from aiter_stub import stubbed_aiter
from test_mooncake_store_offload import (
    BLOCK,
    CHUNK,
    CHUNK_BYTES,
    METADATA,
    SLOT,
    FakeGPUConnector,
    FakeStore,
    _config,
    _extra,
    _seq,
)
from test_mooncake_store_state_tier import (
    CpuStaged,
    _bind_state,
    _k3_config,
    _state_meta,
)
from test_state_checkpoint import paged_copy_config
from wait_helpers import WAIT_S

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.kv_transfer.offload import _offload_common as offload_common
from atom.kv_transfer.offload.dense import connector as dense_connector
from atom.kv_transfer.offload.hybrid.kimi_k3 import connector as k3_connector
from atom.kv_transfer.offload.hybrid.kimi_k3 import state_tier as k3_tier
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import scheduler as store_scheduler
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.kv_transfer.offload.mooncake_store import taint as taint_mod
from atom.kv_transfer.offload.mooncake_store.pool import TransferSlotPool
from atom.model_engine import block_manager, page_unit_checkpoint, state_offload
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine.engine_core import StreamOutputs
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

# Fixtures of those modules, under names pytest finds them by here.
aiter_arch = store_tests.aiter_arch
unleased_cluster = store_tests.cluster
k3_worker = tier_tests.k3_worker

LEASE_S = 10.0  # Mooncake's default read lease
RETRY_S = 11.0
STAGES = 8


class LeasedStore(FakeStore):
    """`FakeStore` with the master's read leases: a lookup, a get and a put of a key
    the Store holds lease it, and an unforced remove of a leased key is refused."""

    def _lease(self, keys):
        until = self.cluster.clock.now + LEASE_S
        self.cluster.leases.update(
            ((self.setup_args[6], key), until) for key in keys if key in self.objects
        )

    def batch_is_exist(self, keys):
        self._lease(keys)
        return super().batch_is_exist(keys)

    def batch_get_into(self, keys, ptrs, sizes):
        self._lease(keys)
        return super().batch_get_into(keys, ptrs, sizes)

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        self._lease(keys)
        return super().batch_put_from(keys, ptrs, sizes, config)

    def batch_remove(self, keys, force=False):
        assert not force
        codes, now = [], self.cluster.clock.now
        for key in keys:
            leased = self.cluster.leases.get((self.setup_args[6], key), 0.0) > now
            if leased and key in self.objects:
                self.calls.append(("batch_remove", [key], force))
                codes.append(store_client.OBJECT_HAS_LEASE)
            else:
                codes += super().batch_remove([key], force)
        return codes


@pytest.fixture
def clock(monkeypatch):
    """`time.monotonic`, advanced by hand."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    for module in (state_offload, block_manager, page_unit_checkpoint, k3_tier):
        monkeypatch.setattr(module, "monotonic", lambda: clock.now)
    return clock


@pytest.fixture
def cluster(unleased_cluster, monkeypatch, clock):
    cluster = unleased_cluster
    cluster.clock, cluster.leases = clock, {}

    def new_store():
        cluster.stores.append(LeasedStore(cluster))
        return cluster.stores[-1]

    monkeypatch.setattr(store_client, "_new_distributed_store", new_store)
    return cluster


def _switch(monkeypatch, delay_s=15.0, retry_s=RETRY_S):
    monkeypatch.setenv("ATOM_STATE_TIER_DROP_SUPERSEDED_S", str(delay_s))
    monkeypatch.setenv("ATOM_STATE_TIER_DROP_RETRY_S", str(retry_s))


# --- a worker ------------------------------------------------------------------


def _step(worker, removes=(), stores=()):
    """A step's removals and stores on the worker, and its poll."""
    worker._remove_states(
        SimpleNamespace(state_removes=list(removes), state_stores=list(stores))
    )
    worker._send_removes()
    _idle(worker)


def _idle(worker):
    """Until the store thread has nothing left, the batch a batch sent included."""
    for _ in range(2):
        worker._state_tier._store_executor.submit(int).result(timeout=WAIT_S)


def _asked(store):
    return [call[1] for call in store.calls if call[0] == "batch_remove"]


def _counts(worker):
    return (
        worker.state_images_removed,
        worker.state_image_removes_refused,
        worker.state_image_removes_retried,
        worker.state_image_removes_given_up,
    )


def test_a_refused_part_is_asked_for_again_after_the_lease(
    k3_worker, monkeypatch, clock
):
    _switch(monkeypatch)
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1]) and codec.put(2, [2, 3])
    codec.touch(1)  # a lease; a put grants none
    _step(worker, removes=[1, 2])
    assert codec.key(1) in store.objects and codec.key(2) not in store.objects
    assert _counts(worker) == (1, 1, 0, 0)
    clock.now += RETRY_S - 0.5
    _step(worker)
    assert len(_asked(store)) == 2, "nothing is asked before the lease has run out"
    clock.now += 0.5
    worker.get_finished()  # the poll of a stage without a further step
    _idle(worker)
    assert codec.key(1) not in store.objects
    assert _counts(worker) == (2, 1, 1, 0)
    clock.now += 10 * RETRY_S
    _step(worker)
    assert len(_asked(store)) == 3 and not worker._removing


def test_a_part_that_stays_leased_is_given_up(k3_worker, monkeypatch, clock):
    """Another engine's lookups may lease it for good."""
    _switch(monkeypatch)
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    codec.touch(1)
    _step(worker, removes=[1])
    for _ in range(10):
        codec.touch(1)
        clock.now += RETRY_S
        codec.touch(1)
        _step(worker)
    assert len(_asked(store)) == store_k3._REMOVE_ASKS
    assert _counts(worker) == (0, 4, 3, 1)
    assert not worker._removing and not worker._remove_again


def test_a_part_that_is_gone_or_got_no_answer(k3_worker, monkeypatch, clock):
    _switch(monkeypatch)
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    _step(worker, removes=[7])  # evicted before
    assert not worker._removing
    assert codec.put(1, [0, 1])
    store.raise_on = "batch_remove"
    _step(worker, removes=[1])
    store.raise_on = None
    clock.now += RETRY_S
    _step(worker)
    assert codec.key(1) not in store.objects and not worker._removing


def test_a_store_of_the_image_ends_its_removal(k3_worker, monkeypatch, clock):
    _switch(monkeypatch)
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    codec.touch(1)
    _step(worker, removes=[1])
    assert worker._removing == {1: [1]}
    _step(worker, stores=[(StateStoreOperationId(1, 1), [0, 1])])
    clock.now += 10 * RETRY_S
    _step(worker)
    assert len(_asked(store)) == 1 and codec.key(1) in store.objects
    # And one whose answer is still out when the store comes.
    codec.touch(1)
    gate = threading.Event()
    worker._state_tier._store_executor.submit(gate.wait, WAIT_S)
    worker._remove_states(SimpleNamespace(state_removes=[1], state_stores=[]))
    op = StateStoreOperationId(1, 2)
    worker._remove_states(
        SimpleNamespace(state_removes=[], state_stores=[(op, [0, 1])])
    )
    gate.set()
    _idle(worker)
    clock.now += RETRY_S
    _step(worker)
    assert len(_asked(store)) == 2 and codec.key(1) in store.objects


def test_an_answer_is_of_the_removal_it_was_asked_for(k3_worker, monkeypatch, clock):
    """The Store takes so long that the image is stored again and moved past again
    before the first removal is answered. That answer says nothing of the second
    removal: refused, it has to be asked for again too."""
    _switch(monkeypatch)
    worker, _backend, store = k3_worker()
    codec, thread = worker._state_tier.codec, worker._state_tier._store_executor
    assert codec.put(1, [0, 1])
    gate = threading.Event()
    thread.submit(gate.wait, WAIT_S)
    worker._remove_states(SimpleNamespace(state_removes=[1], state_stores=[]))
    op = StateStoreOperationId(1, 1)
    worker._remove_states(
        SimpleNamespace(state_removes=[], state_stores=[(op, [0, 1])])
    )
    thread.submit(codec.put, 1, [0, 1])
    thread.submit(codec.touch, 1)
    worker._remove_states(SimpleNamespace(state_removes=[1], state_stores=[]))
    gate.set()
    _idle(worker)
    assert codec.key(1) in store.objects and _counts(worker) == (1, 1, 0, 0)
    clock.now += RETRY_S
    _step(worker)
    assert codec.key(1) not in store.objects and not worker._removing


def test_a_due_time_is_of_the_removal_that_was_refused(k3_worker, monkeypatch, clock):
    """An image stored again and moved past again sooner than a retry is due."""
    _switch(monkeypatch, delay_s=1.0)
    worker, _backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.put(1, [0, 1])
    codec.touch(1)
    _step(worker, removes=[1])
    _step(worker, stores=[(StateStoreOperationId(1, 1), [0, 1])])
    clock.now += RETRY_S / 2
    codec.touch(1)
    _step(worker, removes=[1])
    clock.now += RETRY_S / 2
    _step(worker)
    assert len(_asked(store)) == 2, "nothing is asked before the lease has run out"
    clock.now += RETRY_S / 2
    _step(worker)
    assert len(_asked(store)) == 3 and codec.key(1) not in store.objects


def test_a_store_runs_behind_the_removals_asked_before_it(k3_worker, monkeypatch):
    """The other way round a removal on its way could take the image just stored:
    a put of a new object leaves no lease on it."""
    _switch(monkeypatch)
    monkeypatch.setattr(
        k3_connector, "record_save_fence", lambda: SimpleNamespace(synchronize=int)
    )
    worker, _backend, store = k3_worker()
    tier, gate = worker._state_tier, threading.Event()
    tier._store_executor.submit(gate.wait, WAIT_S)
    meta = _state_meta(time.monotonic())
    meta.state_removes = [1]
    worker.start_load_kv(meta)
    op = StateStoreOperationId(1, 1)
    worker.start_load_kv(_state_meta(time.monotonic(), stores=[(op, [0, 1])]))
    gate.set()
    tier.drain()
    _idle(worker)
    order = [c[0] for c in store.calls if c[0] in ("batch_remove", "put")]
    assert order == ["batch_remove", "put"]
    assert tier.codec.key(1) in store.objects
    assert tier.take_store_reports() == ({op}, set())


def test_the_retries_are_on_the_stats_line(k3_worker, monkeypatch, caplog):
    _switch(monkeypatch)
    worker, _backend, _store = k3_worker()
    pool = SimpleNamespace(quarantined=lambda kind: 0, close=lambda: None)
    monkeypatch.setattr(worker, "_pool", pool, raising=False)
    monkeypatch.setattr(worker, "_rank", 3, raising=False)
    worker.state_image_removes_retried, worker.state_image_removes_given_up = 5, 2
    worker._next_stats_log_at = 0.0
    with caplog.at_level("INFO", logger="atom"):
        worker._maybe_log_store_stats()
    assert "removes_retried=5 state_image_removes_given_up=2" in caplog.text


# --- the lookups ---------------------------------------------------------------


@pytest.mark.parametrize("retry_s", [-1.0, RETRY_S])
def test_a_superseded_image_leaves_the_lookups(cluster, monkeypatch, retry_s):
    _switch(monkeypatch, delay_s=0.0, retry_s=retry_s)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config())
    try:
        index = _bind_state(scheduler)
        assert index.superseded is None  # the block manager's to attach
        rule = state_offload.SupersededImages(0.0, retire=retry_s >= 0)
        index.superseded = rule
        scheduler.bind_block_manager(scheduler._block_manager)
        probe = scheduler._lookup_client.backend.image_probe
        seq = _seq(1, 60, num_tokens=60, cache_seed=-1)
        old, new = chained_block_hashes(seq.token_ids, BLOCK, 0, 8, -1)[3::4]
        for h in (old, new):
            index.note_stored(h)
        rule.ended(old, -1), rule.resumed(old), rule.ended(new, old)
        assert old in probe.keys(seq)[0]
        rule.resumed(new)
        hashes, _keys = probe.keys(seq)
        assert new in hashes and (old in hashes) == (retry_s < 0)
        assert index.could_serve(old), "the index offers it until it is removed"
        index.publish_drops(scheduler)
        meta = scheduler.build_connector_meta()
        # The workers' queue that asks again, or the call that is made once.
        sent = (meta.state_removes, meta.state_drops)
        assert sent == (([], [old]) if retry_s < 0 else ([old], []))
        # An earlier lookup of a request that was still waiting had found both.
        backend = scheduler._lookup_client.backend
        backend._keep_found_images("1", [old, new])
        monkeypatch.setattr(
            store_scheduler.MooncakeStoreOffloadScheduler,
            "get_num_new_matched_tokens",
            lambda self, seq: (0, False),
        )
        scheduler.get_num_new_matched_tokens(seq)
        assert index.could_serve(new) and index.could_serve(old) == (retry_s < 0)
    finally:
        scheduler.close()


# --- eight stages ----------------------------------------------------------------

UNIT = 8
SPEC = PagedStateCheckpointSpec(UNIT, 3 * UNIT, "kda:removal", image_bytes=3 * UNIT)
RUNTIME = StateRuntime(StateTransfer.copy(SPEC.layout_id), checkpoint_spec=SPEC)
MASTERS = [f"10.0.0.1:26{n}51" for n in range(STAGES)]


class Thread:
    """An executor of one thread whose tasks run when `step` is called."""

    def __init__(self, at_once: bool) -> None:
        self.tasks: deque = deque()
        self.at_once = at_once
        self._max_workers = 1

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.tasks.append((future, fn, args, kwargs))
        if self.at_once:
            self.step()
        return future

    def step(self):
        future, fn, args, kwargs = self.tasks.popleft()
        if future.set_running_or_notify_cancel():
            future.set_result(fn(*args, **kwargs))  # what it raises fails the test

    def shutdown(self, wait=True):
        while self.tasks:
            self.step()


class Backend:
    """A stage's PAGE units and state slots."""

    def __init__(self, blocks, slots) -> None:
        self.units = torch.zeros((blocks, UNIT), dtype=torch.uint8)
        self.slots = torch.zeros((slots, 3, UNIT), dtype=torch.uint8)
        runtime = SimpleNamespace(checkpoint_spec=SPEC)
        self.model_runner = SimpleNamespace(state_runtime=runtime)

    def page_unit_views(self, unit_ids):
        return [self.units[u] for u in unit_ids]

    def state_entry_views(self, slot):
        return list(self.slots[slot])


class Pipeline:
    """A pipeline head and its stages, stepped in a random order.

    ``stall``: how likely a later stage's turn makes it stand still for up to 40 s.
    """

    def __init__(self, monkeypatch, cluster, seed, *, blocks, stall) -> None:
        self.rng = random.Random(seed)
        self.clock, self.cluster, self.stall = cluster.clock, cluster, stall
        self.threads: list[Thread] = []
        monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
        for module in (k3_tier, offload_common):
            monkeypatch.setattr(module, "ThreadPoolExecutor", self._thread)
        for module in (async_lookup, store_scheduler, store_k3):
            monkeypatch.setattr(module, "DaemonExecutor", self._thread)
        for module in (k3_connector, dense_connector):
            monkeypatch.setattr(
                module, "record_save_fence", lambda: SimpleNamespace(synchronize=int)
            )
        monkeypatch.setattr(store_k3, "StagedTransfer", CpuStaged)
        monkeypatch.setitem(
            sys.modules,
            "aiter.dist.parallel_state",
            SimpleNamespace(
                get_tp_group=lambda: SimpleNamespace(world_size=1, rank_in_group=0)
            ),
        )
        self.offload = store_k3.MooncakeStoreStateScheduler(self._config())
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *_: self.offload
        )
        slots = 8
        self.scheduler = Scheduler(
            paged_copy_config(
                pipeline_parallel_size=STAGES,
                num_kvcache_blocks=blocks,
                max_model_len=4096,
                max_num_batched_tokens=32,
                max_num_seqs=slots,
                pool_entries={"state": slots},
                state_checkpoint_interval_tokens=32,
                offload_min_load_tokens=0,
                hf_config=self._config().hf_config,
                kv_transfer_config=self._config().kv_transfer_config,
            ),
            state_runtime=RUNTIME,
        )
        self.bm = self.scheduler.block_manager
        self.index = self.bm.state_offload
        self.workers = [self._worker(rank, blocks, slots) for rank in range(STAGES)]
        # What the head has sent a stage, and what the stages have sent the head.
        self.sent = [deque() for _ in range(STAGES)]
        self.status, self.outputs = [], deque()
        self.stalled = [0.0] * STAGES
        self.head = object.__new__(PPEngineCoreProc)
        vars(self.head).update(
            pp_size=STAGES,
            pp_max_inflight=2 * STAGES,
            _stages_push_load_terminals=False,
            scheduler=self.scheduler,
            kv_transfer_enabled=True,
            _in_flight=deque(),
            _defer_prefix_hash=True,
            _pending_prefix_hash=deque(),
            _pp_kv_aggregator=None,
            _next_idle_kv_drain=0.0,
            _dynamic_chunking_enabled=False,
            output_queue=queue.Queue(),
            runner_mgr=SimpleNamespace(
                call_func=self._call_first_stage,
                call_func_with_aggregation=lambda _: self.workers[0].get_finished(),
            ),
            pp_transport=SimpleNamespace(
                send_metadata=lambda batch: [q.append(batch) for q in self.sent[1:]],
                recv_completion=lambda **_: (
                    self.outputs.popleft() if self.outputs else None
                ),
                recv_kv_status=self._take_status,
            ),
        )
        self.head.stream_output_queue = StreamOutputs(self.head.output_queue)

    def _thread(self, *args, thread_name_prefix="", **_):
        # The scheduler waits for its lookups of the pools inside a lookup.
        name = args[0] if args else thread_name_prefix
        thread = Thread(at_once=name.startswith("mooncake-store-lookup"))
        self.threads.append(thread)
        return thread

    @staticmethod
    def _config():
        pools = {
            f"rdma{n}": {"master": master, "metadata": METADATA}
            for n, master in enumerate(MASTERS)
        }
        extra = _extra(master=None, metadata=None, protocol="rdma", pools=pools)
        model = SimpleNamespace(
            num_hidden_layers=STAGES,
            model_type="kimi_linear",
            architectures=["KimiLinearForCausalLM"],
            sliding_window=0,
        )
        return _config(
            pp=STAGES, extra=extra, hf_config=model, offload_min_load_tokens=0
        )

    def _worker(self, rank, blocks, slots):
        config = self._config()
        config.parallel_config = SimpleNamespace(
            pipeline_parallel_rank=rank, data_parallel_size=1, data_parallel_rank=0
        )
        worker = store_k3.MooncakeStoreStateConnector(config)
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTERS[rank],
            protocol="rdma",
            rdma_devices=f"rdma{rank}",
        )
        worker._client = client
        worker._taint_marker = taint_mod.TaintMarker(client)
        worker._gpu_connector = FakeGPUConnector(worker._source_group_safe)
        worker._pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=CHUNK_BYTES,
            save_bytes=16 * SLOT,
            load_bytes=16 * SLOT,
            client=client,
        )
        worker._namespace = self.offload._namespace
        worker._rank, worker._world = rank, STAGES
        worker._chunk_bytes = CHUNK_BYTES
        worker._codec = SimpleNamespace(device=torch.device("cpu"))
        backend = Backend(blocks, slots)
        worker._build_state_tier(SimpleNamespace(state_backend=backend))
        return worker

    # -- the pipeline
    def _call_first_stage(self, name, *args, **_):
        if name == "process_kvconnector_output":
            self.workers[0].start_load_kv(args[0])

    def _take_status(self, timeout_ms):
        status, self.status = self.status, []
        return status

    def _later_stage(self, rank):
        """What `_downstream_busy_loop` does with the next batch, or without one."""
        batch = self.sent[rank].popleft() if self.sent[rank] else None
        if batch is not None and batch.connector_meta_output is not None:
            self.workers[rank].start_load_kv(batch.connector_meta_output)
        self.status.append((rank, self.workers[rank].get_finished()))
        if batch is None or rank < STAGES - 1 or not batch.req_ids:
            return
        ids = list(batch.req_ids)
        if batch.produces_output():
            tokens = [(7,)] * len(ids)
            output = ScheduledBatchOutput(ids, tokens, None, None, None)
            self.outputs.append((ids, output))
        elif batch.pp_completion_ack:
            self.outputs.append((ids, None))

    def add(self, tokens):
        seq = Sequence(
            list(tokens),
            BLOCK,
            sampling_params=SamplingParams(max_tokens=1),
            has_per_req_cache=True,
        )
        self.scheduler.add(seq)
        self.offload.offer_lookups([seq])
        return seq

    def step(self):
        """One thread's next task, or one stage's next turn."""
        rng, now = self.rng, self.clock.now + self.rng.random() * 0.02
        self.clock.now = now
        waiting = [thread for thread in self.threads if thread.tasks]
        if waiting and rng.random() < 0.45:
            return rng.choice(waiting).step()
        rank = rng.randrange(STAGES)
        if rank == 0:
            return self.head._pp_head_step()
        if self.stalled[rank] > now:
            return None
        if rng.random() < self.stall:
            self.stalled[rank] = now + rng.uniform(1.0, 40.0)
            return None
        return self._later_stage(rank)

    def busy(self):
        return bool(
            not self.scheduler.is_finished()
            or self.head._in_flight
            or self.head.has_pending_kv_work()
            or any(thread.tasks for thread in self.threads)
            or any(self.sent)
        )

    def settle(self, seconds=0.0):
        """Run until nothing is left to do, `seconds` later at the earliest."""
        end = self.clock.now + seconds
        while self.busy() or self.clock.now < end:
            if not self.busy():
                self.clock.now += 0.5
            self.step()

    # -- what is where
    def stages_with(self, h):
        """The stages whose pool holds their part of image `h`."""
        world, namespace = STAGES, self.offload._namespace
        prefixes = [
            store_k3.state_key_prefixes(namespace, rank, world, SPEC.layout_id)[0]
            for rank in range(STAGES)
        ]
        return [
            rank
            for rank, prefix in enumerate(prefixes)
            if store_k3._image_key(prefix, h) in self.cluster.objects[MASTERS[rank]]
        ]

    def removals_of(self, h):
        """The stages that may still take their part of `h` out of the Store."""
        stages = [r for r, worker in enumerate(self.workers) if h in worker._removing]
        for rank, sent in enumerate(self.sent):
            metas = [batch.connector_meta_output for batch in sent]
            if any(meta is not None and h in meta.state_removes for meta in metas):
                stages.append(rank)
        return stages


class Rule:
    """Which images are dead, from what the engine tells its own rule: a turn has
    resumed from what the next turn left, no other request had resumed from it, and
    since then none resumed from it, ended at it or stored it."""

    def __init__(self, pipeline) -> None:
        self.dead: set[int] = set()
        self.landed: set[int] = set()
        self._uses, self._ends, self._before = Counter(), set(), {}
        rule, index, bm = pipeline.index.superseded, pipeline.index, pipeline.bm
        resumed, ended, take_due = rule.resumed, rule.ended, rule.take_due
        note_stored, take_stores = index.note_stored, bm.take_state_stores

        def on_resumed(h):
            self._uses[h] += 1
            self.dead.discard(h)
            before = self._before.pop(h, None)
            if before is not None and self._uses[before] <= 1:
                self.dead.add(before)
            return resumed(h)

        def on_ended(h, start):
            self._ends.add(h)
            self.dead.discard(h)
            if start != h and start in self._ends:
                self._before[h] = start
            return ended(h, start)

        def on_take_due():  # the rule forgets what it hands out
            due = take_due()
            for h in due:
                self._uses.pop(h, None), self._before.pop(h, None)
                self._ends.discard(h)
            return due

        def on_take_stores(limit):
            stores = take_stores(limit)
            self.dead.difference_update(op.prefix_hash for op, _units in stores)
            return stores

        def on_note_stored(h, *, found=False):
            note_stored(h, found=found)
            if not found and h in index.hashes:
                self.landed.add(h)

        rule.resumed, rule.ended, rule.take_due = on_resumed, on_ended, on_take_due
        index.note_stored, bm.take_state_stores = on_note_stored, on_take_stores


def _converse(pipeline, seed, *, turns, think_s, branches, repeats):
    """Conversations whose prompts grow turn by turn: now and then one renders the
    end of its last prompt anew, sends the same prompt again, or branches off an old
    turn. A turn follows the one before within ``think_s`` seconds."""
    rng, clock = random.Random(-1 - seed), pipeline.clock
    fresh = iter(range(1_000_000, 1 << 30))

    def some(low, high):
        return [next(fresh) for _ in range(rng.randint(low, high))]

    def talk(tokens, within_s):
        at = clock.now + rng.random() * within_s
        return SimpleNamespace(tokens=tokens, past=[], seq=None, at=at)

    talks = [talk(some(24, 120), 5.0) for _ in range(4)]
    sent = 0
    while sent < turns or any(t.seq is not None for t in talks):
        for t in list(talks):
            if t.seq is None:
                if t.at <= clock.now and sent < turns:
                    t.seq, sent = pipeline.add(t.tokens), sent + 1
            elif t.seq.status == SequenceStatus.FINISHED:
                t.past.append(t.tokens)
                t.seq, t.at = None, clock.now + rng.random() * think_s
                pick = rng.random()
                if pick < 0.08:
                    t.tokens = t.tokens[: -rng.randint(1, CHUNK)]
                if pick < 1 - repeats:
                    t.tokens = t.tokens + some(8, 72)
                if len(t.tokens) > 480:
                    talks[talks.index(t)] = talk(some(24, 120), think_s)
                elif rng.random() < branches:
                    tokens = rng.choice(t.past) + some(8, 72)
                    talks.append(talk(tokens, 3 * think_s))
        if not pipeline.busy():
            clock.now += 0.1
        pipeline.step()


# (KV blocks in HBM, delay, seconds a turn follows within, branches, repeats, stalls)
PLAYS = [
    (160, 15.0, 14.0, 0.08, 0.05, 0.0),  # turns that follow within the lease
    (160, 15.0, 20.0, 0.2, 0.1, 0.002),  # stages that lag behind for longer than it
    (400, 2.0, 8.0, 0.35, 0.2, 0.001),  # removals asked too early; old turns again
]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    ("blocks", "delay_s", "think_s", "branches", "repeats", "stall"), PLAYS
)
def test_dead_images_go_and_no_other(
    monkeypatch, cluster, seed, blocks, delay_s, think_s, branches, repeats, stall
):
    """Whenever the engine offers a load, all eight stages hold their part of the
    image and none is about to remove it. In the end no stage holds any part of a dead
    image, and every other image that ever landed is whole and on offer."""
    _switch(monkeypatch, delay_s=delay_s)
    pipeline = Pipeline(monkeypatch, cluster, seed, blocks=blocks, stall=stall)
    index, rule = pipeline.index, Rule(pipeline)
    request_load, offered = index.request_load, []

    def on_request_load(req_id, h):
        if not request_load(req_id, h):
            return False
        offered.append(h)
        assert len(pipeline.stages_with(h)) == STAGES, "a stage has lost its part"
        assert not pipeline.removals_of(h), "a stage may yet lose its part"
        return True

    index.request_load = on_request_load
    _converse(
        pipeline,
        seed,
        turns=60,
        think_s=think_s,
        branches=branches,
        repeats=repeats,
    )
    pipeline.settle(delay_s + store_k3._REMOVE_ASKS * RETRY_S + 5.0)
    assert offered and not index.loads_failed and not index.touch_misses
    for h in rule.landed - rule.dead:
        assert len(pipeline.stages_with(h)) == STAGES and index.could_serve(h)
    assert rule.dead and not any(map(pipeline.stages_with, rule.dead))
    assert not sum(w.state_image_removes_given_up for w in pipeline.workers)


def test_without_the_retries_dead_images_stay(monkeypatch, cluster):
    """The first conversations above as they went before: most dead images outlive
    the one time their removal is asked for."""
    _switch(monkeypatch, retry_s=-1.0)
    pipeline = Pipeline(monkeypatch, cluster, 0, blocks=160, stall=0.0)
    rule = Rule(pipeline)
    _converse(pipeline, 0, turns=60, think_s=14.0, branches=0.08, repeats=0.05)
    pipeline.settle(60.0)
    kept = [h for h in rule.dead if pipeline.stages_with(h)]
    assert len(kept) > len(rule.dead) / 2
