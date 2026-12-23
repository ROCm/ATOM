# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Store load windows in each load mode: fenced (the default),
``ATOM_STORE_LOAD_PIPELINE`` 1 and 2, and ``ATOM_STORE_DEFER_UNPACK``. On the
real worker, pool and Store client (CPU fakes) over a lazy device: a launch
reads its slots only when the device gets to it, so a slot handed to the next
get before the unpack that reads it ran loads another chunk's bytes, which the
tests catch at the get and in the KV. A window whose slots are scattered is
unpacked in place a run of slots at a time, and a pipelined load waits for the
stream only when the load region has no slots for its next window
(the P/D fork's intent on this tree)."""

import random
import signal
import threading
from collections import deque

import pytest
import test_mooncake_store_offload as offload
import torch

from atom.kv_transfer.offload import atom_lmcache_staging as staging
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.mooncake_store.pool import TransferSlotPool
from atom.utils import host_wait

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_in_place_worker = offload.make_in_place_worker
_synthetic_stream_operation_completion = offload._synthetic_stream_operation_completion

MODES = ["fenced", "pipelined", "reported_at_enqueue", "deferred"]
PIPELINE = {"pipelined": 1, "reported_at_enqueue": 2}


def _hung(*_):
    raise TimeoutError("the test hung")


@pytest.fixture(autouse=True)
def plain_flags_and_a_deadline(monkeypatch):
    """Serial saves, no load flag from the environment (each test sets its
    mode on the worker), and a deadline for a load that would wait forever."""
    for name in (
        "ATOM_STORE_SAVE_BATCH_CHUNKS",
        "ATOM_STORE_LOAD_PIPELINE",
        "ATOM_STORE_DEFER_UNPACK",
        "ATOM_STORE_SIDE_STREAM_COPY",
        "OFFLOAD_LOAD_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)
    previous = signal.signal(signal.SIGALRM, _hung)
    signal.alarm(20)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


# --- a lazy device ---------------------------------------------------------


class _Device:
    """One in-order stream's work, run only as far as a host wait (or, with
    ``auto``, each event poll) lets the device get. ``log`` is the host side,
    in order: launches, event records, stream fences and event waits."""

    def __init__(self) -> None:
        self.ops: deque = deque()
        self.log: list[tuple] = []
        self.auto = False
        self.lock = threading.RLock()
        # Gets into a slot a queued unpack still read (`_guard_gets`).
        self.reused: list[tuple[int, int]] = []

    def launch(self, buf, copy) -> None:
        low = buf.data_ptr()
        with self.lock:
            self.ops.append(("launch", (low, low + buf.numel()), copy))
            self.log.append(("launch", low))

    def record(self, event) -> None:
        with self.lock:
            event.done = False
            self.ops.append(("record", None, event))
            self.log.append(("record", event))

    def step(self) -> None:
        with self.lock:
            kind, _reads, payload = self.ops.popleft()
            if kind == "launch":
                payload()
            else:
                payload.done = True

    def run(self) -> None:
        with self.lock:
            while self.ops:
                self.step()

    def run_until(self, event) -> None:
        with self.lock:
            while not event.done:
                self.step()

    def unread(self, low: int, high: int) -> list:
        """The queued launches that still read ``[low, high)``."""
        with self.lock:
            return [
                reads
                for kind, reads, _ in self.ops
                if kind == "launch" and reads[0] < high and low < reads[1]
            ]


class _Stream:
    def __init__(self, device: _Device) -> None:
        self.device = device
        self.waited: list = []

    def wait_event(self, event) -> None:
        self.waited.append(event)

    def synchronize(self) -> None:
        self.device.log.append(("fence",))
        self.device.run()


class _Event:
    """``torch.cuda.Event`` on the lazy device."""

    def __init__(self, device: _Device) -> None:
        self.device, self.done = device, False

    def record(self, stream) -> None:
        stream.device.record(self)

    def query(self) -> bool:
        device = self.device
        with device.lock:
            if device.auto and not self.done and device.ops:
                device.step()
            return self.done

    def synchronize(self) -> None:
        self.device.log.append(("wait", self))
        self.device.run_until(self)

    def elapsed_time(self, _other) -> float:
        return 0.0


class _Lazy:
    """The fake codec's copies as the device runs them: a launch is queued
    on its stream's device and reads its slots only once the device gets
    there, as a kernel does."""

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        copy = super().chunk_major_device_buffer_to_gpu_prepared
        stream.device.launch(buf, lambda: copy(buf, owner, index, stream=stream))

    def chunk_major_strided_buffer_to_gpu_prepared(
        self, buf, owner, index, *, stream, items_per_chunk, chunk_stride_bytes
    ):
        copy = super().chunk_major_strided_buffer_to_gpu_prepared
        stream.device.launch(
            buf,
            lambda: copy(
                buf,
                owner,
                index,
                stream=stream,
                items_per_chunk=items_per_chunk,
                chunk_stride_bytes=chunk_stride_bytes,
            ),
        )


class _LazyInPlaceCodec(_Lazy, offload.FakeInPlaceCodec):
    block_bytes = offload.PAGE_BLOCK_BYTES


class _LazyStridedCodec(_Lazy, offload.FakeStridedCodec):
    pass


def _worker(make_in_place_worker, monkeypatch, mode, *, padded, load_slots=16):
    """An in-place worker in ``mode`` over a lazy device; padded: 3072-byte
    chunks in 4096-byte slots, restored where they lie."""
    device = _Device()
    stream = _Stream(device)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: _Event(device))
    codec = _LazyStridedCodec() if padded else _LazyInPlaceCodec()
    chunk_bytes = 2 * codec.block_bytes
    worker, gpu, codec, _stream = make_in_place_worker(
        load_slots=load_slots, chunk_bytes=chunk_bytes, codec=codec
    )
    worker._chunk_bytes = chunk_bytes
    monkeypatch.setattr(worker, "_in_place_stream", lambda: stream)
    worker._load_pipeline = PIPELINE.get(mode, 0)
    if mode == "deferred":
        worker._defer_unpack = True
        worker._model_stream = stream
    _guard_gets(worker, device)
    return worker, gpu, codec, device


def _guard_gets(worker, device) -> None:
    """Note, and fail, a get into a slot an unpack still queued on the device
    reads: the slot went back to the pool before that unpack ran."""
    store = worker._client._store
    get = store.batch_get_into

    def guarded(names, ptrs, sizes):
        for ptr, size in zip(ptrs, sizes, strict=True):
            if device.unread(ptr, ptr + size):
                device.reused.append((ptr, size))
                raise AssertionError(
                    "a slot was handed to a get before the unpack reading it ran"
                )
        return get(names, ptrs, sizes)

    store.batch_get_into = guarded


def _store_chunks(cluster, request, chunks, chunk_bytes, seed=0):
    """Random bytes for each chunk of ``request`` in ``chunks``, put in the Store."""
    rng = random.Random(seed)
    objects = {}
    for index in chunks:
        objects[index] = bytes(rng.randrange(256) for _ in range(chunk_bytes))
        key = offload._key(request.chunk_hashes, index)
        cluster.objects[offload.MASTER][key] = objects[index]
    return objects


def _hold_load_slots(pool, indices):
    """Lease load slots ``indices``, as other loads' windows would hold them."""
    every = pool.acquire("load", pool.capacity("load"))
    pool.release([slot for slot in every if slot.index not in indices])
    return [slot for slot in every if slot.index in indices]


def _assert_loaded(codec, request, objects):
    width = codec.block_bytes
    per_chunk = offload.CHUNK // offload.BLOCK
    for chunk, data in objects.items():
        for item in range(per_chunk):
            block = request.block_ids[per_chunk * chunk + item]
            assert (
                codec.kv[block] == data[item * width : (item + 1) * width]
            ), f"chunk {chunk} block {block} holds other bytes"


def _queued(worker, mode):
    """The windows whose slots still wait for their event, oldest first."""
    if mode == "deferred":
        return [entry.slots for entry in worker._deferred]
    return [slots for slots, _event, _owner in worker._pending_unpacks()]


def _free(pool):
    return sorted(slot.index for slot in pool._free["load"])


# --- the pool ----------------------------------------------------------------


def test_the_pool_cuts_slots_into_runs_in_order(cluster):
    pool = TransferSlotPool(
        device="cpu",
        chunk_bytes=offload.PAGE_CHUNK_BYTES,
        save_bytes=offload.PAGE_CHUNK_BYTES,
        load_bytes=8 * offload.PAGE_CHUNK_BYTES,
        client=offload._client(),
    )
    slots = pool._slots["load"]
    pick = [slots[i] for i in (0, 2, 3, 4, 6, 7, 5)]
    runs = pool.runs(pick)
    assert [[slot.index for slot in run] for run in runs] == [
        [0],
        [2, 3, 4],
        [6, 7],
        [5],
    ]
    assert all(pool.strided_view(run) is not None for run in runs)
    assert pool.runs([]) == []
    # A save slot never continues a load run, whatever its address.
    assert len(pool.runs([pool._slots["save"][0], slots[0]])) == 2
    pool.close()


# --- one window, a run at a time ---------------------------------------------------


@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
@pytest.mark.parametrize("mode", MODES)
def test_scattered_slots_are_unpacked_in_place_a_run_at_a_time(
    cluster, make_in_place_worker, monkeypatch, mode, padded
):
    worker, gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=padded
    )
    pool = worker._pool
    # Four-chunk windows; other loads hold slots 1, 4, 6, 9, 10 and 13, so the
    # first window gets slots 0, 2-3, 5 and the second 7-8, 11-12.
    held = _hold_load_slots(pool, {1, 4, 6, 9, 10, 13})
    load = offload._load_req(43, hbm=8, lmc=72, block_ids=list(range(100, 118)))
    objects = _store_chunks(cluster, load, range(1, 9), worker._chunk_bytes)
    worker._do_load_req(load)

    # Never the staging copy: one block-id upload a window, one group a run.
    # Fenced, the first window's slots are free again for the second.
    assert gpu.calls == []
    second = (
        [[[110, 111]], [[112, 113], [114, 115]], [[116, 117]]]
        if mode == "fenced"
        else [[[110, 111], [112, 113]], [[114, 115], [116, 117]]]
    )
    assert [call[1] for call in codec.calls if call[0] == "prepare"] == [
        [[[102, 103]], [[104, 105], [106, 107]], [[108, 109]]],
        second,
    ]
    # A launch a run, then the window's one fence or event, after its last run.
    ends = "fence" if mode == "fenced" else "record"
    window = ["launch"] * 3 + [ends] + ["launch"] * len(second) + [ends]
    host = [entry[0] for entry in device.log]
    if mode == "pipelined":  # reported once both events are waited for
        assert host == window + ["wait", "wait"]
    else:
        assert host == window
    assert worker.get_finished().finished_loading == {load.load_operation}
    if mode in ("fenced", "pipelined"):
        assert _queued(worker, mode) == [] and not device.ops
    else:
        # Reported before the device ran them: each window's slots wait for
        # its own event, and only that event returns them.
        queued = _queued(worker, mode)
        assert [[slot.index for slot in slots] for slots in queued] == [
            [0, 2, 3, 5],
            [7, 8, 11, 12],
        ]
        assert _free(pool) == [14, 15]
        events = [entry[1] for entry in device.log if entry[0] == "record"]
        events[1].done = True  # the later window's event alone
        if mode == "deferred":  # any order: the later window's slots return
            worker._reap_deferred()
            assert _free(pool) == [7, 8, 11, 12, 14, 15]
        else:  # oldest first: an earlier unfinished window holds both back
            worker._settle_unpacks(pool, len(worker._pending_unpacks()))
            assert _free(pool) == [14, 15]
        device.run()
        if mode == "deferred":
            worker._reap_deferred()
        else:
            worker._settle_unpacks(pool, 0)
    device.run()
    assert _free(pool) == [i for i in range(16) if i not in (1, 4, 6, 9, 10, 13)]
    _assert_loaded(codec, load, objects)
    pool.release(held)


def test_padded_slots_stage_where_the_codec_restores_none_in_place(
    cluster, make_in_place_worker, monkeypatch
):
    # The dense codec's fake: no strided restore, so padded slots stage,
    # fenced, one run or not; nothing is unpacked in place.
    codec = offload.FakeInPlaceCodec()
    worker, gpu, codec, _stream = make_in_place_worker(
        load_slots=8, chunk_bytes=3072, codec=codec
    )
    worker._chunk_bytes = 3072
    assert not worker._unpacks_runs_in_place(worker._pool)
    load = offload._load_req(45, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    _store_chunks(cluster, load, range(1, 5), 3072)
    worker._do_load_req(load)
    assert gpu.calls == [("to", [8, 16]), ("to", [24, 32])]
    assert codec.calls == []
    assert worker.get_finished().finished_loading == {load.load_operation}
    assert len(worker._pool._free["load"]) == 8


@pytest.mark.parametrize("mode", MODES)
def test_one_run_takes_one_launch_as_before(
    cluster, make_in_place_worker, monkeypatch, mode
):
    """A window whose slots are one run: one group, one launch, one fence or
    event, the run's own buffer -- what the one-run path did before."""
    worker, gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=True
    )
    load = offload._load_req(46, hbm=8, lmc=40, block_ids=list(range(100, 110)))
    objects = _store_chunks(cluster, load, range(1, 5), worker._chunk_bytes)
    worker._do_load_req(load)
    assert gpu.calls == []
    assert [call[1] for call in codec.calls if call[0] == "prepare"] == [
        [[[102, 103], [104, 105], [106, 107], [108, 109]]]
    ]
    launches = [entry[1] for entry in device.log if entry[0] == "launch"]
    assert launches == [worker._pool._slots["load"][0].ptr]
    device.run()
    _assert_loaded(codec, load, objects)
    assert [c for c in codec.calls if c[0] == "strided"] == [
        ("strided", 2, worker._pool.slot_stride)
    ]


# --- slot-return order under random fragmentation ------------------------------------


@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
@pytest.mark.parametrize("mode", MODES)
def test_no_slot_is_reused_before_the_unpack_reading_it_ran(
    cluster, make_in_place_worker, monkeypatch, mode, padded
):
    """Random free-slot patterns, several loads in a row on a device that
    gets ahead only as the worker polls or waits: every get goes into slots
    no queued unpack still reads (`_guard_gets`), and every block ends up
    with its chunk's bytes."""
    rng = random.Random(11)
    scattered = 0
    for trial in range(12):
        worker, gpu, codec, device = _worker(
            make_in_place_worker, monkeypatch, mode, padded=padded, load_slots=12
        )
        device.auto = True
        pool = worker._pool
        window = pool.window("load", worker.load_workers)
        held = _hold_load_slots(
            pool, set(rng.sample(range(12), rng.randrange(12 - window + 1)))
        )
        loads = []
        for n in range(3):
            chunks = rng.randrange(2, 14)
            # Blocks of its own: every load's bytes must be found in them.
            blocks = rng.sample(range(1000 * n, 1000 * (n + 1)), 2 * chunks)
            load = offload._load_req(
                100 * trial + n, hbm=8, lmc=8 * chunks, block_ids=blocks
            )
            objects = _store_chunks(
                cluster, load, range(1, chunks), worker._chunk_bytes, seed=trial
            )
            worker._do_load_req(load)
            assert device.reused == [], "a slot was reused before its unpack ran"
            assert worker.get_finished().finished_loading == {load.load_operation}
            loads.append((load, objects))
        assert gpu.calls == []
        scattered += sum(
            1 for call in codec.calls if call[0] == "prepare" and len(call[1]) > 1
        )
        device.run()
        for load, objects in loads:
            _assert_loaded(codec, load, objects)
        if mode == "deferred":
            worker._reap_deferred()
        else:
            worker._settle_unpacks(pool, 0)
        pool.release(held)
        assert len(pool._free["load"]) == 12
    assert scattered > 10  # most trials met scattered windows


# --- the pipeline waits for the stream only when out of slots ------------------------


def _five_windows(cluster, make_in_place_worker, monkeypatch, mode):
    """One load of five two-chunk windows in an eight-slot region shared by
    two load threads: a thread's share is two windows."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    worker, _gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=False, load_slots=8
    )
    assert worker.load_workers == 2
    assert worker._pool.window("load", 2) == 2
    assert worker._queued_unpack_limit(worker._pool) == 1
    load = offload._load_req(47, hbm=8, lmc=88, block_ids=list(range(100, 122)))
    objects = _store_chunks(cluster, load, range(1, 11), worker._chunk_bytes)
    return worker, codec, device, load, objects


def test_a_pipelined_load_waits_for_the_stream_only_when_out_of_slots(
    cluster, make_in_place_worker, monkeypatch
):
    worker, codec, device, load, objects = _five_windows(
        cluster, make_in_place_worker, monkeypatch, "pipelined"
    )
    worker._do_load_req(load)
    host = [entry[0] for entry in device.log]
    # Four windows fill the region, queued with no wait; the fifth waits for
    # the oldest alone; the report waits for the rest.
    assert (
        host
        == ["launch", "record"] * 4 + ["wait"] + ["launch", "record"] + ["wait"] * 4
    )
    records = [entry[1] for entry in device.log if entry[0] == "record"]
    waits = [entry[1] for entry in device.log if entry[0] == "wait"]
    assert waits == records  # oldest first
    assert worker.get_finished().finished_loading == {load.load_operation}
    assert len(worker._pool._free["load"]) == 8
    _assert_loaded(codec, load, objects)


def test_a_load_reported_at_enqueue_keeps_to_its_share(
    cluster, make_in_place_worker, monkeypatch
):
    """Mode 2's queued slots outlive the load and only its thread returns
    them: it keeps to its share (one queued window here) as before."""
    worker, codec, device, load, objects = _five_windows(
        cluster, make_in_place_worker, monkeypatch, "reported_at_enqueue"
    )
    worker._do_load_req(load)
    host = [entry[0] for entry in device.log]
    assert host == ["launch", "record"] * 2 + (["wait", "launch", "record"] * 3)
    assert worker.get_finished().finished_loading == {load.load_operation}
    assert len(_queued(worker, "reported_at_enqueue")) == 2
    device.run()
    _assert_loaded(codec, load, objects)


def test_two_pipelined_load_threads_never_wait_on_each_other_for_good(
    cluster, make_in_place_worker, monkeypatch
):
    """Two threads, each free to fill the region: one that finds no slots
    and holds none waits on the pool, and the other's waits on its own
    unpacks return slots to it."""
    worker, _codec, device, _load, _objects = _five_windows(
        cluster, make_in_place_worker, monkeypatch, "pipelined"
    )
    device.auto = True
    loads = []
    for req_id in (61, 62, 63, 64):
        load = offload._load_req(req_id, hbm=8, lmc=88, block_ids=list(range(200, 222)))
        _store_chunks(cluster, load, range(1, 11), worker._chunk_bytes, seed=req_id)
        loads.append(load)
    errors = []

    def run(mine):
        try:
            for load in mine:
                worker._do_load_req(load)
        except BaseException as exc:  # noqa: BLE001  # reported below
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(loads[i::2],), daemon=True) for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads), "the loads deadlocked"
    assert errors == []
    assert worker.get_finished().finished_loading == {
        load.load_operation for load in loads
    }
    assert len(worker._pool._free["load"]) == 8


@pytest.mark.parametrize("mode", ["pipelined", "reported_at_enqueue"])
def test_a_pipelined_load_never_waits_on_the_pool_while_its_unpacks_hold_slots(
    cluster, make_in_place_worker, monkeypatch, mode
):
    """Other holders (another thread's windows, quarantine) left the region
    short of the thread's share: before, a load that kept its share queued
    then waited on the pool for slots only its own queued unpacks held, and
    never woke. Now it waits for its oldest unpack instead."""
    worker, _gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=False, load_slots=12
    )
    pool = worker._pool
    assert pool.window("load", worker.load_workers) == 3
    assert worker._queued_unpack_limit(pool) == 3
    held = _hold_load_slots(pool, {9, 10, 11})
    load = offload._load_req(48, hbm=8, lmc=104, block_ids=list(range(100, 126)))
    objects = _store_chunks(cluster, load, range(1, 13), worker._chunk_bytes)
    worker._do_load_req(load)
    host = [entry[0] for entry in device.log]
    # Three windows fill what is free; the fourth waits for the first.
    assert host[:7] == ["launch", "record"] * 3 + ["wait"]
    assert worker.get_finished().finished_loading == {load.load_operation}
    device.run()
    _assert_loaded(codec, load, objects)
    pool.release(held)


def _unique_load(req_id, chunks, blocks):
    """A load of ``chunks`` chunks into ``blocks``, under chunk hashes no other
    load of the test shares."""
    load = offload._load_req(req_id, hbm=8, lmc=8 * chunks, block_ids=blocks)
    load.chunk_hashes = offload._hashes(8 * chunks, offset=100000 * req_id)
    return load


def _an_idle_thread_holds_its_share(cluster, make_in_place_worker, monkeypatch):
    """Mode 2, two load threads, 8 slots (window 2, share 4): thread B's load
    leaves its share queued (two windows), then B idles. Every free slot is
    quarantined, as raising gets do: what A needs is B's queued unpacks'."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    worker, _gpu, codec, device = _worker(
        make_in_place_worker,
        monkeypatch,
        "reported_at_enqueue",
        padded=False,
        load_slots=8,
    )
    pool = worker._pool
    assert pool.window("load", 2) == 2 and worker._queued_unpack_limit(pool) == 1
    load_b = _unique_load(7001, 9, list(range(100, 118)))
    objects_b = _store_chunks(cluster, load_b, range(1, 9), worker._chunk_bytes)
    thread_b = threading.Thread(target=worker._do_load_req, args=(load_b,), daemon=True)
    thread_b.start()
    thread_b.join(5)
    held_by_b = [slots for queue in worker._all_pending_unpacks for slots, *_ in queue]
    assert sum(map(len, held_by_b)) == 4
    free = pool.try_acquire("load", len(pool._free["load"]))
    pool.quarantine(free, reason="two raising gets")
    assert pool.usable("load") == 4 and not pool._free["load"]
    load_a = _unique_load(7002, 3, list(range(200, 206)))
    objects_a = _store_chunks(cluster, load_a, range(1, 3), worker._chunk_bytes)
    return worker, codec, device, (load_a, objects_a), (load_b, objects_b)


def test_a_load_short_of_slots_returns_an_idle_threads_unpacks_that_ran(
    cluster, make_in_place_worker, monkeypatch
):
    """Before, A parked on the pool for good: only B's next load (or close)
    returned B's queued slots, though their unpacks had run."""
    worker, codec, device, (load_a, objects_a), (load_b, objects_b) = (
        _an_idle_thread_holds_its_share(cluster, make_in_place_worker, monkeypatch)
    )
    device.run()  # B's unpacks ran: nothing reads their slots any more
    thread_a = threading.Thread(target=worker._do_load_req, args=(load_a,), daemon=True)
    thread_a.start()
    thread_a.join(5)
    assert not thread_a.is_alive(), "A waited for slots only B's next load returns"
    assert worker.get_finished().finished_loading == {
        load_a.load_operation,
        load_b.load_operation,
    }
    device.run()
    _assert_loaded(codec, load_a, objects_a)
    _assert_loaded(codec, load_b, objects_b)
    assert device.reused == []


def test_a_load_short_of_slots_waits_for_an_idle_threads_unpacks_to_run(
    cluster, make_in_place_worker, monkeypatch
):
    """B's queued unpacks have not run yet: A waits for the device, without
    taking a slot they still read, and goes on once they ran."""
    worker, codec, device, (load_a, objects_a), (load_b, objects_b) = (
        _an_idle_thread_holds_its_share(cluster, make_in_place_worker, monkeypatch)
    )
    thread_a = threading.Thread(target=worker._do_load_req, args=(load_a,), daemon=True)
    thread_a.start()
    thread_a.join(0.2)
    assert thread_a.is_alive()  # nothing ran: no slot to take
    device.run()
    thread_a.join(5)
    assert not thread_a.is_alive()
    assert worker.get_finished().finished_loading == {
        load_a.load_operation,
        load_b.load_operation,
    }
    device.run()
    _assert_loaded(codec, load_a, objects_a)
    _assert_loaded(codec, load_b, objects_b)
    assert device.reused == []


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mode", ["pipelined", "reported_at_enqueue", "deferred"])
def test_two_load_threads_with_gets_that_raise_never_hang(
    cluster, make_in_place_worker, monkeypatch, mode, seed
):
    """Two threads of loads with their own chunks and blocks; some gets raise
    and quarantine their window's slots, shrinking the region under queued
    unpacks. Every load ends in one terminal, none hangs, every slot comes
    back or stays quarantined, and the loads that succeed hold their bytes."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    rng = random.Random(seed)
    lock = threading.Lock()
    worker, _gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=False, load_slots=24
    )
    device.auto = True
    get = worker._get_chunks

    def flaky(client, keys, slots):
        with lock:
            roll = rng.random()
        if roll < 0.08:
            raise RuntimeError("a get raised")
        return get(client, keys, slots)

    monkeypatch.setattr(worker, "_get_chunks", flaky)
    loads = []
    for n in range(14):
        chunks = rng.randrange(2, 20)
        blocks = rng.sample(range(10000 * n, 10000 * (n + 1)), 2 * chunks)
        load = _unique_load(1 + n + 100 * seed, chunks, blocks)
        objects = _store_chunks(
            cluster, load, range(1, chunks), worker._chunk_bytes, seed=n
        )
        loads.append((load, objects))

    def run(mine):
        for load, _objects in mine:
            worker._guard("load", worker._do_load_req, load)

    threads = [
        threading.Thread(target=run, args=(loads[i::2],), daemon=True) for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
    assert not any(thread.is_alive() for thread in threads), "a load hung"
    assert device.reused == []
    out = worker.get_finished()
    ops = {load.load_operation for load, _objects in loads}
    assert out.finished_loading | out.failed_loading == ops
    assert not out.finished_loading & out.failed_loading
    device.auto = False
    device.run()
    for load, objects in loads:
        if load.load_operation in out.finished_loading:
            _assert_loaded(codec, load, objects)
    if mode == "deferred":
        worker._reap_deferred()
    for queue in worker._all_pending_unpacks:
        worker._settle_unpacks(worker._pool, 0, queue)
    pool = worker._pool
    assert len(pool._free["load"]) + pool.quarantined("load") == 24


# --- the old staging copy as the reference -----------------------------------------


class _StagedStridedCodec(offload.FakeStridedCodec):
    """The strided fake reading a staging buffer, whose chunks lie back to back."""

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        per_chunk = offload.CHUNK // offload.BLOCK
        self.chunk_major_strided_buffer_to_gpu_prepared(
            buf,
            owner,
            index,
            stream=stream,
            items_per_chunk=per_chunk,
            chunk_stride_bytes=per_chunk * self.block_bytes,
        )


def _staging_copy(padded):
    """The path a scattered window took before: the block GPU connector's
    staging copy (`batched_to_gpu`), here on CPU into a codec of its own, two
    chunks a staging group."""
    codec = _StagedStridedCodec() if padded else offload.FakeInPlaceCodec()
    codec.bytes_per_block = getattr(codec, "block_bytes", offload.PAGE_BLOCK_BYTES)
    chunk_bytes = codec.bytes_per_block * offload.CHUNK // offload.BLOCK
    connector = BlockGPUConnector(
        codec,
        offload.BLOCK,
        chunk_size=offload.CHUNK,
        max_staging_bytes=2 * chunk_bytes,
    )
    connector._assert_fused_chunk_major_available = lambda: None  # the fake's copy
    return codec, connector


@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
def test_a_run_at_a_time_unpacks_the_bytes_the_staging_copy_would(
    cluster, make_in_place_worker, monkeypatch, padded
):
    """Random free-slot patterns and loads. As each window is unpacked, the
    staging copy the old code made of a scattered window (`batched_to_gpu`,
    same slots and ranges) runs too, into a codec of its own: both leave the
    same bytes in the same blocks."""
    fence = staging.fence_submitted_work  # the staging copy's stream: none on CPU
    monkeypatch.setattr(
        staging, "fence_submitted_work", lambda s: None if s is None else fence(s)
    )
    rng = random.Random(7)
    scattered = 0
    for trial in range(30):
        worker, gpu, codec, _device = _worker(
            make_in_place_worker, monkeypatch, "fenced", padded=padded, load_slots=24
        )
        pool = worker._pool
        window = pool.window("load", worker.load_workers)
        held = _hold_load_slots(
            pool, set(rng.sample(range(24), rng.randrange(24 - window + 1)))
        )
        chunks = rng.randrange(2, 20)
        blocks = rng.sample(range(1000), 2 * chunks)
        load = offload._load_req(50 + trial, hbm=8, lmc=8 * chunks, block_ids=blocks)
        _store_chunks(cluster, load, range(1, chunks), worker._chunk_bytes, seed=trial)
        reference, staged = _staging_copy(padded)
        unpack_runs = worker._unpack_runs

        def staged_too(
            pool, slots, window, staged=staged, blocks=blocks, unpack_runs=unpack_runs
        ):
            staged.batched_to_gpu(
                slots,
                [index * offload.CHUNK for index in window],
                [(index + 1) * offload.CHUNK for index in window],
                block_ids=blocks,
            )
            return unpack_runs(pool, slots, window)

        monkeypatch.setattr(worker, "_unpack_runs", staged_too)
        worker._do_load_req(load)
        assert worker.get_finished().finished_loading == {load.load_operation}
        assert gpu.calls == []
        scattered += sum(
            1 for call in codec.calls if call[0] == "prepare" and len(call[1]) > 1
        )
        assert len(reference.kv) == 2 * (chunks - 1)
        assert codec.kv == reference.kv  # byte for byte, and no other block
        pool.release(held)
    assert scattered > 15  # most trials met scattered windows


# --- a run whose launch raises ------------------------------------------------------


@pytest.mark.parametrize("fence_fails", [False, True], ids=["fenced", "unfenced"])
@pytest.mark.parametrize("mode", ["pipelined", "deferred"])
def test_a_run_whose_unpack_raises_fails_the_load_and_settles_its_window(
    cluster, make_in_place_worker, monkeypatch, mode, fence_fails
):
    """The second window's second run raises at its launch: the first
    window's queued unpack is waited for (pipelined), the device fence then
    covers the run that did launch before the window's slots come back, and
    a fence that fails leaves them quarantined."""
    worker, _gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, mode, padded=False
    )
    pool = worker._pool
    held = _hold_load_slots(pool, {1, 4, 6, 9, 10, 13})
    load = offload._load_req(44, hbm=8, lmc=72, block_ids=list(range(100, 118)))
    _store_chunks(cluster, load, range(1, 9), worker._chunk_bytes)
    unpack = codec.chunk_major_device_buffer_to_gpu_prepared

    def second_window_second_run_fails(buf, owner, index, *, stream):
        if owner.groups[0][0][0] == 110 and index == 1:
            raise RuntimeError("unpack failed")
        unpack(buf, owner, index, stream=stream)

    def device_fence(_device):
        device.log.append(("device fence",))
        if fence_fails:
            raise RuntimeError("fence failed")
        device.run()

    monkeypatch.setattr(
        codec,
        "chunk_major_device_buffer_to_gpu_prepared",
        second_window_second_run_fails,
    )
    monkeypatch.setattr(store_worker_mod, "_synchronize", device_fence)
    worker._guard("load", worker._do_load_req, load)

    host = [entry[0] for entry in device.log]
    if mode == "pipelined":
        assert host == ["launch"] * 3 + ["record", "launch", "wait", "device fence"]
    else:  # nothing of the failed window was deferred
        assert host == ["launch"] * 3 + ["record", "launch", "device fence"]
    output = worker.get_finished()
    assert output.failed_loading == {load.load_operation}
    assert output.finished_loading == set()
    assert not worker._pending_unpacks()
    if fence_fails:  # unconfirmed: the failed window's slots never return
        assert pool.quarantined("load") == 4
    else:
        assert pool.quarantined("load") == 0
    device.run()
    if mode == "deferred":
        worker._reap_deferred()
        assert not worker._deferred
    expected = [i for i in range(16) if i not in (1, 4, 6, 9, 10, 13)]
    if fence_fails:
        expected = [i for i in expected if i not in (7, 8, 11, 12)]
    assert _free(pool) == expected
    pool.release(held)


# --- host waits (ATOM_HOST_WAIT_POLL_US) ---------------------------------------------


@pytest.fixture
def host_sleeps(monkeypatch):
    """The sleeps a polled host wait took between its queries."""
    slept = []
    monkeypatch.setattr(host_wait.time, "sleep", slept.append)
    return slept


@pytest.mark.parametrize("poll_us", [0, 500])
def test_a_pipelined_loads_stream_waits_are_host_waits(
    cluster, make_in_place_worker, monkeypatch, host_sleeps, poll_us
):
    """The queued unpacks' waits (`_settle_unpacks`: out of slots, and before
    the report) are host waits like the fenced unpack's: the `synchronize()`
    they were by default, and under ATOM_HOST_WAIT_POLL_US queries that sleep
    in between, never a `synchronize()` (the P/D fork's load waits through
    its `wait_event`)."""
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", str(poll_us))
    worker, codec, device, load, objects = _five_windows(
        cluster, make_in_place_worker, monkeypatch, "pipelined"
    )
    device.auto = True  # each query lets the device run one more step
    worker._do_load_req(load)
    synchronized = [entry for entry in device.log if entry[0] == "wait"]
    if poll_us:
        assert synchronized == []
        assert host_sleeps and set(host_sleeps) == {poll_us / 1e6}
    else:
        assert synchronized and host_sleeps == []
    assert worker.get_finished().finished_loading == {load.load_operation}
    assert len(worker._pool._free["load"]) == 8
    _assert_loaded(codec, load, objects)


@pytest.mark.parametrize("poll_us", [0, 500])
def test_a_deferred_windows_host_waits_poll_under_the_knob(
    cluster, make_in_place_worker, monkeypatch, host_sleeps, poll_us
):
    """The deferred unpack's host waits -- a fenced copy waiting for the
    deferred windows that write its blocks (`_wait_deferred_writers`), and
    close settling every deferred window (`_drain_deferred`) -- synchronize by
    default and poll under ATOM_HOST_WAIT_POLL_US."""
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", str(poll_us))
    worker, _gpu, codec, device = _worker(
        make_in_place_worker, monkeypatch, "deferred", padded=False
    )
    pool = worker._pool
    load = offload._load_req(49, hbm=8, lmc=72, block_ids=list(range(100, 118)))
    objects = _store_chunks(cluster, load, range(1, 9), worker._chunk_bytes)
    worker._do_load_req(load)
    assert worker.get_finished().finished_loading == {load.load_operation}
    first, second = worker._deferred  # two four-chunk windows, neither ran
    device.auto = True
    worker._wait_deferred_writers(first.blocks)
    assert first.event.done and not second.event.done
    worker._drain_deferred()
    assert not worker._deferred and second.event.done
    synchronized = [entry for entry in device.log if entry[0] == "wait"]
    if poll_us:
        assert synchronized == []
        assert host_sleeps and set(host_sleeps) == {poll_us / 1e6}
    else:
        assert len(synchronized) == 3 and host_sleeps == []
    assert len(pool._free["load"]) == 16
    _assert_loaded(codec, load, objects)
