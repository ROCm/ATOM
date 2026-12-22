# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Store load windows in each load mode: fenced (the default),
``ATOM_STORE_LOAD_PIPELINE`` 1 and 2, and ``ATOM_STORE_DEFER_UNPACK``. On the
real worker, pool and Store client (CPU fakes) over a lazy device: a launch
reads its slots only when the device gets to it, so a slot handed to the next
get before the unpack that reads it ran loads another chunk's bytes, which the
tests catch at the get and in the KV. A pipelined load waits for the stream
only when the load region has no slots for its next window
(the P/D fork's intent on this tree)."""

import random
import signal
import threading
from collections import deque

import pytest
import test_mooncake_store_offload as offload
import torch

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
