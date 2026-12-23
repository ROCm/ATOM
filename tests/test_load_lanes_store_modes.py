# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The load-lane bound (`ATOM_MAX_PARKED_LOADS`) over the Mooncake Store's
load modes, joint loads and uncapped saves.

The bound counts the requests holding a lane of the tier's load executor
(`ChunkedOffloadSchedulerBase.load_lanes`): `OFFLOAD_LOAD_WORKERS` threads a
PP stage, each request held from the allocation that arms its load until the
terminal its workers report. These tests tie that count to the Store worker
(`KVStoreOffloadConnector`, CPU fakes over a lazy device) in each load mode:
fenced, `ATOM_STORE_LOAD_PIPELINE` 1 and 2, and `ATOM_STORE_DEFER_UNPACK`. A
load runs whole on one thread whatever the mode, so the loads admitted past
the threads wait in the executor's queue; where a load reports once its
unpacks are queued (mode 2, deferred), the windows still queued keep pool
slots, which the thread's next load may wait for, but no lane. A joint load (a
state tier's KV leg and its image) reports once both legs landed. Saves,
however many of a request `ATOM_STORE_UNCAPPED_SAVES` keeps in flight, hold no
lane.
"""

import random
import threading
import time

import pytest
import test_kv_store_load_windows as windows
import test_mooncake_store_offload as offload
import test_mooncake_store_state_tier as state_tier
from test_dense_offload_connector import _arm_load, _load_seq

from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)
from atom.model_engine.sequence import OffloadJointRecord

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_in_place_worker = offload.make_in_place_worker
k3_worker = state_tier.k3_worker
# No load flag from the environment but the test's own (`_in_mode`); and a
# deadline for a load that would wait forever.
plain_flags_and_a_deadline = windows.plain_flags_and_a_deadline

CHUNK = offload.CHUNK
MODES = windows.MODES
# Modes whose load reports once its last unpack is queued on the device.
REPORTED_AT_ENQUEUE = ("reported_at_enqueue", "deferred")
# The flag that asks for each mode, as an operator sets it for every process.
MODE_FLAGS = {
    "fenced": {},
    "pipelined": {"ATOM_STORE_LOAD_PIPELINE": "1"},
    "reported_at_enqueue": {"ATOM_STORE_LOAD_PIPELINE": "2"},
    "deferred": {"ATOM_STORE_DEFER_UNPACK": "1"},
}


def _in_mode(monkeypatch, mode, load_workers):
    """The environment of an engine whose Store loads run in `mode` on
    `load_workers` threads a stage: the scheduler and the workers read it
    alike."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", str(load_workers))
    for name, value in MODE_FLAGS[mode].items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def store_scheduler(cluster):
    built = []

    def build(cls=MooncakeStoreOffloadScheduler, *, pp=1, role="kv_both"):
        if cls is MooncakeStoreStateScheduler:
            config = state_tier._k3_config(role, pp=pp)
        else:
            config = offload._config(role, pp=pp)
        scheduler = cls(config)
        built.append(scheduler)
        return scheduler

    yield build
    for scheduler in built:
        scheduler.close()


def _prompt(cluster, index, chunk_bytes, *, chunks=3):
    """A request of `chunks` whole chunks, with random bytes for each in the
    Store under the workers' namespace, and its own KV blocks."""
    blocks = list(range(1000 * index, 1000 * index + chunks * CHUNK // offload.BLOCK))
    seq = offload._seq(
        f"lane{index}", chunks * CHUNK, offset=10000 * index, block_table=blocks
    )
    rng = random.Random(index)
    hashes = prompt_chunk_hashes(seq, CHUNK)
    objects = cluster.objects.setdefault(offload.MASTER, {})
    chunks_bytes = {}
    for chunk in range(chunks):
        chunks_bytes[chunk] = rng.randbytes(chunk_bytes)
        objects[offload._key(hashes, chunk)] = chunks_bytes[chunk]
    return seq, chunks_bytes


def _lane_seq(req_id, num_prompt_tokens):
    """A request for the scheduler alone, with no joint boundary (a state
    tier's KV leg reads it at dispatch)."""
    seq = _load_seq(req_id, num_prompt_tokens=num_prompt_tokens)
    seq.offload_joint = OffloadJointRecord()
    return seq


def _terminals(worker, operations, timeout=15.0):
    """Poll `worker` until every one of `operations` reported; the reports."""
    done, failed = set(), set()
    deadline = time.monotonic() + timeout
    while not operations <= done | failed:
        assert time.monotonic() < deadline, "a load never reported"
        out = worker.get_finished()
        done |= out.finished_loading
        failed |= out.failed_loading
        time.sleep(0.002)
    return done, failed


def _settle(worker, mode):
    """Return the slots of the windows the device ran (after `device.run`)."""
    if mode == "deferred":
        worker._reap_deferred()
    for queue in worker._all_pending_unpacks:
        worker._settle_unpacks(worker._pool, 0, queue)


def _free_load_slots(worker):
    return len(worker._pool._free["load"])


@pytest.mark.parametrize("mode", MODES)
def test_l_admitted_loads_hold_l_lanes_while_the_threads_run_width_of_them(
    cluster, make_in_place_worker, store_scheduler, monkeypatch, mode
):
    """The bound a producer derives, 2 x width x depth (one stage here): the
    stage's two load threads run two loads at once, in every mode, the others
    wait in the executor's queue, and each holds its lane from its admission
    to the terminal its worker reports."""
    _in_mode(monkeypatch, mode, load_workers=2)
    worker, _gpu, codec, device = windows._worker(
        make_in_place_worker, monkeypatch, mode, padded=False, load_slots=24
    )
    device.auto = True  # each event poll runs the device a step
    scheduler = store_scheduler()
    lanes = scheduler.load_lanes()
    assert (lanes.width, lanes.depth) == (worker.load_workers, 1) == (2, 1)
    limit = 2 * lanes.width * lanes.depth
    scheduler.bind_parked_load_limit(limit)
    prompts = [_prompt(cluster, i + 1, worker._chunk_bytes) for i in range(limit)]
    for seq, _bytes in prompts:
        _arm_load(scheduler, seq, hbm=0, lmcache=seq.num_prompt_tokens)
    assert scheduler.load_lanes().in_flight == limit

    release = threading.Event()
    lock = threading.Lock()
    running, entered, peak = set(), [], [0]
    load = worker._do_load_req

    def counted(req):
        with lock:
            running.add(req.req_id)
            entered.append(req.req_id)
            peak[0] = max(peak[0], len(running))
        try:
            assert release.wait(10)
            load(req)
        finally:
            with lock:
                running.discard(req.req_id)

    monkeypatch.setattr(worker, "_do_load_req", counted)
    meta = scheduler.build_connector_meta()
    requests = {request.req_id: request for request in meta.requests}
    assert len(requests) == limit
    worker.start_load_kv(meta)
    try:
        deadline = time.monotonic() + 10
        while len(entered) < lanes.width:
            assert time.monotonic() < deadline, "the load threads never started"
            time.sleep(0.002)
        time.sleep(0.1)
        # Two run; two wait for a thread, their blocks allocated: the lanes.
        assert len(entered) == lanes.width
        assert scheduler.load_lanes().in_flight == limit
    finally:
        release.set()
    done, failed = _terminals(
        worker, {request.load_operation for request in requests.values()}
    )
    assert not failed and peak == [lanes.width]
    assert scheduler.load_lanes().in_flight == limit  # until the reports arrive
    for operation in done:
        assert scheduler.load_finished(operation)
    assert scheduler.load_lanes().in_flight == 0
    device.auto = False
    device.run()
    _settle(worker, mode)
    assert _free_load_slots(worker) == worker._pool.capacity("load")
    for seq, chunks_bytes in prompts:
        windows._assert_loaded(codec, requests[seq.id], chunks_bytes)
    assert device.reused == []


@pytest.mark.parametrize("mode", MODES)
def test_a_lane_frees_at_its_terminal_while_queued_windows_keep_their_slots(
    cluster, make_in_place_worker, store_scheduler, monkeypatch, mode
):
    """One load thread, two loads of a window each, the device run only when
    a host wait asks. Fenced and mode 1 return a load's slots before its
    report; mode 2 and the deferred unpack report while its window is still
    queued: the scheduler frees the lane, the thread goes on to the next load,
    and only the window's slots wait, for the device. Nothing reads the blocks
    before then: what the report lets run is enqueued after the unpack."""
    _in_mode(monkeypatch, mode, load_workers=1)
    worker, _gpu, codec, device = windows._worker(
        make_in_place_worker, monkeypatch, mode, padded=False, load_slots=16
    )
    scheduler = store_scheduler(pp=2)
    assert scheduler.load_lanes().width == worker.load_workers == 1
    scheduler.bind_parked_load_limit(2)
    prompts = [_prompt(cluster, i + 1, worker._chunk_bytes) for i in range(2)]
    for seq, _bytes in prompts:
        _arm_load(scheduler, seq, hbm=0, lmcache=seq.num_prompt_tokens)
    meta = scheduler.build_connector_meta()
    requests = {request.req_id: request for request in meta.requests}
    worker.start_load_kv(meta)
    done, failed = _terminals(
        worker, {request.load_operation for request in requests.values()}
    )
    assert not failed
    for operation in done:
        assert scheduler.load_finished(operation)
    assert scheduler.load_lanes().in_flight == 0

    held = worker._pool.capacity("load") - _free_load_slots(worker)
    if mode in REPORTED_AT_ENQUEUE:
        assert held == 2 * 3  # both loads' windows, still queued
        assert not codec.kv  # the device has run no unpack yet
    else:
        assert held == 0
    device.run()
    _settle(worker, mode)
    assert _free_load_slots(worker) == worker._pool.capacity("load")
    for seq, chunks_bytes in prompts:
        windows._assert_loaded(codec, requests[seq.id], chunks_bytes)
    assert device.reused == []


@pytest.mark.parametrize("uncapped", [False, True])
@pytest.mark.parametrize(
    "cls", [MooncakeStoreOffloadScheduler, MooncakeStoreStateScheduler]
)
def test_saves_in_flight_hold_no_lane(store_scheduler, monkeypatch, cls, uncapped):
    """A request saving batch by batch keeps one save in flight, or with
    ATOM_STORE_UNCAPPED_SAVES one a batch (with no count cap beside a state
    tier); none of them holds a lane, and a load's terminal frees its lane
    whatever saves are still in flight. The lanes' shape is the load threads
    and the stages, whatever the save switch."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    monkeypatch.delenv("OFFLOAD_MAX_PENDING_SAVES", raising=False)
    if uncapped:
        monkeypatch.setenv("ATOM_STORE_UNCAPPED_SAVES", "1")
    else:
        monkeypatch.delenv("ATOM_STORE_UNCAPPED_SAVES", raising=False)
    scheduler = store_scheduler(cls, pp=2)
    assert scheduler._overlapping_saves is uncapped
    if cls is MooncakeStoreStateScheduler:
        # Lifted for the KV saves only; the image stores keep their bound.
        assert (scheduler._max_pending_saves is None) is uncapped
        assert scheduler.max_pending_saves >= 1
    scheduler.bind_parked_load_limit(8)
    saving = offload._seq(95, 48)  # six chunks over three batches
    scheduler.update_state_after_alloc(saving)
    loading = _lane_seq(96, 16)
    _arm_load(scheduler, loading, lmcache=16)

    for end in (16, 32, 48):
        saving.num_cached_tokens = end
        scheduler.build_connector_meta()
        lanes = scheduler.load_lanes()
        assert (lanes.width, lanes.depth, lanes.in_flight) == (2, 2, 1)
    saves = scheduler._saves_in_flight(str(saving.id))
    assert len(saves) == (3 if uncapped else 1)
    statistics = scheduler.get_statistics()
    assert statistics["load_lanes_in_flight"] == 1
    assert statistics["load_lanes_limit"] == 8
    assert statistics["saves_pending"] == len(saves)
    assert statistics["loads_pending"] == 1

    operation = scheduler._active_load_operations[str(loading.id)][1]
    assert scheduler.load_finished(operation)
    assert scheduler.load_lanes().in_flight == 0
    assert scheduler._saves_in_flight(str(saving.id)) == saves


def test_a_joint_load_holds_its_lane_until_its_state_image_lands(
    cluster, k3_worker, store_scheduler, monkeypatch
):
    """On a state tier a load can be joint: its KV leg and its image. The
    worker's joint park keeps the KV leg's terminal until the image landed
    too, and the lane frees only at that terminal: a joint load holds its lane
    across both legs (the image's own thread, one a stage, holds none)."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    scheduler = store_scheduler(MooncakeStoreStateScheduler, pp=2)
    scheduler.bind_parked_load_limit(8)
    seq = _lane_seq("joint1", 2 * CHUNK)
    _arm_load(scheduler, seq, lmcache=2 * CHUNK)
    assert scheduler.enqueue_state_loads([(seq.id, 0xABC, 3)])
    meta = scheduler.build_connector_meta()
    [load] = meta.requests
    assert meta.state_loads == [(seq.id, 0xABC, 3)]
    assert scheduler.load_lanes().in_flight == 1

    worker, _backend, _store = k3_worker()
    pusher = state_tier._pushing_loader(cluster, worker, load)
    codec = worker._state_tier.codec
    assert codec.put(0xABC, [5, 2])
    gate = threading.Event()
    get = codec.get

    def held_get(image, slot, deadline=None):
        assert gate.wait(30)
        return get(image, slot, deadline=deadline)

    codec.get = held_get
    worker.start_load_kv(meta)
    try:
        # The KV leg landed; its terminal waits in the park for the image.
        state_tier._wait_kv_terminal(worker, pusher, load.load_operation)
        done, failed = state_tier._poll(worker, 10)
        assert load.load_operation not in done | failed and pusher.sent == []
        assert scheduler.load_lanes().in_flight == 1
    finally:
        gate.set()
    worker._state_tier.drain()
    done, failed = state_tier._poll(worker, 40)
    assert load.load_operation in done and not failed
    assert scheduler.load_finished(load.load_operation)
    assert scheduler.load_lanes().in_flight == 0
