# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-store worker's saves packed behind their forward, against a fake GPU
stream (ATOM_STORE_SAVE_BEHIND_FORWARD).

The stream is a queue the test runs up to a point of its choosing, so what a
copy waits for -- the forward that computed its chunks, or every forward
queued after it -- is visible as an order of ops, not a timing.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload

from atom.kv_transfer.offload import atom_lmcache_staging as staging
from atom.kv_transfer.offload.dense import connector as dense_connector_mod
from atom.kv_transfer.offload.kv_store import keys as store_keys
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_in_place_worker = offload.make_in_place_worker
_synthetic_stream_operation_completion = offload._synthetic_stream_operation_completion


def _hung(*_):
    raise TimeoutError("the test hung")


@pytest.fixture(autouse=True)
def behind_the_forward_and_a_deadline(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_SAVE_BATCH_CHUNKS", raising=False)
    monkeypatch.delenv("ATOM_STORE_STRIDED_PACK", raising=False)
    monkeypatch.setenv("ATOM_STORE_SAVE_BEHIND_FORWARD", "1")
    previous = signal.signal(signal.SIGALRM, _hung)
    signal.alarm(30)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


class _Device:
    """One GPU stream's queue: its ops run only as far as the test says."""

    def __init__(self) -> None:
        self.ops: list[str] = []
        self.ran = 0
        self.waited: list = []
        # Whether a host wait runs the stream up to what it waits for.
        self.autorun = False
        self._cond = threading.Condition()

    def enqueue(self, op: str) -> None:
        with self._cond:
            self.ops.append(op)

    def event(self) -> _Event:
        with self._cond:
            return _Event(self, len(self.ops))

    def run_through(self, op: str) -> None:
        with self._cond:
            self.ran = max(self.ran, self.ops.index(op) + 1)
            self._cond.notify_all()

    def run_all(self) -> None:
        with self._cond:
            self.ran = len(self.ops)
            self._cond.notify_all()

    def wait_until(self, position: int, timeout: float = 5.0) -> None:
        with self._cond:
            if self.autorun:
                self.ran = max(self.ran, position)
            if not self._cond.wait_for(lambda: self.ran >= position, timeout):
                raise TimeoutError("the stream never got there")

    # The stream API the worker uses.
    def wait_event(self, event) -> None:
        self.waited.append(event)

    def synchronize(self) -> None:
        self.wait_until(len(self.ops))


class _Event:
    """An event recorded at a point of a `_Device`'s queue."""

    def __init__(self, device: _Device, position: int) -> None:
        self.device, self.position = device, position

    def query(self) -> bool:
        return self.device.ran >= self.position

    def synchronize(self) -> None:
        self.device.wait_until(self.position)

    def elapsed_time(self, end: _Event) -> float:
        # One op of the stream between two events stands for a millisecond.
        return float(end.position - self.position)


class _HeldExecutor:
    """A save executor whose jobs run only when the test runs them."""

    def __init__(self) -> None:
        self.jobs: list = []

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.jobs.append((future, fn, args, kwargs))
        return future

    def run(self) -> None:
        jobs, self.jobs = self.jobs, []
        for future, fn, args, kwargs in jobs:
            future.set_result(fn(*args, **kwargs))

    def shutdown(self, wait: bool = True) -> None:
        for future, *_ in self.jobs:
            future.cancel()
        self.jobs = []


def _forward_worker(make_in_place_worker, monkeypatch, *, codec=None, **sizes):
    """An in-place worker whose copies, fences and events go through a `_Device`."""
    worker, _gpu, codec, _stream = make_in_place_worker(codec=codec, **sizes)
    device = _Device()
    monkeypatch.setattr(worker, "_in_place_stream", lambda: device)
    monkeypatch.setattr(worker, "_record_event", lambda _stream: device.event())
    monkeypatch.setattr(dense_connector_mod, "record_save_fence", device.event)
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    for name, kind in (
        ("gpu_to_chunk_major_device_buffer_prepared", "pack"),
        ("chunk_major_device_buffer_to_gpu_prepared", "unpack"),
        ("gpu_to_chunk_major_strided_buffer_prepared", "pack"),
        ("chunk_major_strided_buffer_to_gpu_prepared", "unpack"),
    ):
        copy = getattr(codec, name, None)
        if copy is None:
            continue

        def logged(buf, owner, index, *, _copy=copy, _kind=kind, **kwargs):
            blocks = [b for chunk in owner.groups[index] for b in chunk]
            device.enqueue(f"{_kind} {blocks[0]}-{blocks[-1]}")
            _copy(buf, owner, index, **kwargs)

        monkeypatch.setattr(codec, name, logged)
    return worker, device, codec


def _meta(*requests):
    meta = LMCacheOffloadMetadata()
    for request in requests:
        meta.add_request(request)
    return meta


def _collect(worker, until, timeout=5.0):
    """Poll `get_finished` until ``until(merged)`` holds; the merged output."""
    merged = SimpleNamespace(saving=set(), loading=set(), failed=set(), channels=set())
    deadline = time.monotonic() + timeout
    while True:
        output = worker.get_finished()
        merged.saving |= output.finished_saving
        merged.loading |= output.finished_loading
        merged.failed |= output.failed_loading
        merged.channels |= output.connector_completions
        if until(merged) or time.monotonic() > deadline:
            return merged
        time.sleep(0.005)


def _stored(cluster, request, chunks):
    objects = cluster.objects.get(offload.MASTER, {})
    return [offload._key(request.chunk_hashes, i) in objects for i in chunks]


def _leased(worker, region):
    return sum(slot.leased for slot in worker._pool._slots[region])


def _terminal_counts(worker, monkeypatch) -> Counter:
    """How many terminals the worker reports, per save operation."""
    counts: Counter = Counter()
    file = worker._file_save_reports

    def counted(*, finished_saving=(), completions=()):
        counts.update(finished_saving)
        file(finished_saving=finished_saving, completions=completions)

    monkeypatch.setattr(worker, "_file_save_reports", counted)
    return counts


def _no_host_fence(stream):
    raise AssertionError("a save fenced the host on its stream")


def _profile_lines(caplog):
    return [r.getMessage() for r in caplog.records if "SAVE-PROF" in r.getMessage()]


# --- the fork's save-side tests ----------------------------------------------


def test_a_save_is_packed_between_its_forward_and_the_next(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._save_executor = held = _HeldExecutor()
    device.enqueue("forward 0")
    request = offload._save_req(70, 16)  # chunks 0-1, blocks 0-3
    worker.start_load_kv(_meta(request))
    device.enqueue("forward 1")

    # Enqueued while its metadata was taken, right behind the forward that
    # computed it, not by a save thread behind the forwards queued since.
    assert device.ops == ["forward 0", "pack 0-3", "forward 1"]
    assert held.jobs == []
    device.run_through("pack 0-3")
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {request.save_operation}
    assert offload._store(request.save_operation) in merged.channels
    assert device.ran == 2  # stored with forward 1 still queued
    assert _stored(cluster, request, range(2)) == [True, True]
    assert _leased(worker, "save") == 0


def test_a_save_behind_its_forward_never_fences_the_host(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    monkeypatch.setattr(staging, "fence_submitted_work", _no_host_fence)
    request = offload._save_req(71, 16)
    worker.start_load_kv(_meta(request))
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert offload._store(request.save_operation) in merged.channels
    assert _stored(cluster, request, range(2)) == [True, True]


def test_its_chunks_are_source_safe_only_once_its_pack_ran(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(72, 24)  # chunks 0-2
    operation = request.save_operation
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(request))

    # The forward and the pack have not run: nothing is safe, nothing stored,
    # and the slots the pack writes stay leased.
    early = _collect(worker, lambda m: False, timeout=0.3)
    assert early.saving == set() and early.channels == set()
    assert _leased(worker, "save") == 3
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.channels >= {offload._safe(operation, i) for i in range(3)}
    assert offload._store(operation) in merged.channels
    assert _leased(worker, "save") == 0


def test_a_put_failure_after_the_pack_ends_quiescent(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(73, 16)
    operation = request.save_operation
    store = cluster.store_of(offload.MASTER)
    store.put_codes[offload._key(request.chunk_hashes, 1)] = (
        offload.store_client.NO_AVAILABLE_HANDLE
    )
    worker.start_load_kv(_meta(request))
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    # Every chunk was read once its pack ran: all safe, the source quiescent,
    # so the scheduler may retry at once; the slots are back.
    assert merged.channels == {
        offload._store(operation, False),
        offload._quiescent(operation),
        *(offload._safe(operation, i) for i in range(2)),
    }
    assert _leased(worker, "save") == 0


def test_padded_slots_are_packed_in_place_behind_the_forward(
    cluster, make_in_place_worker, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_STRIDED_PACK", "1")
    chunk_bytes = 2 * offload.FakeStridedCodec.block_bytes  # 3072 in a 4096 slot
    worker, device, codec = _forward_worker(
        make_in_place_worker,
        monkeypatch,
        codec=offload.FakeStridedPackCodec(),
        save_slots=16,
        chunk_bytes=chunk_bytes,
    )
    worker._chunk_bytes = chunk_bytes
    request = offload._save_req(74, 16)
    worker.start_load_kv(_meta(request))
    assert device.ops == ["pack 0-3"]
    device.run_all()
    _collect(worker, lambda m: m.saving)
    assert ("strided_pack", 2, offload.SLOT) in codec.calls
    assert worker._gpu_connector.calls == []  # never through the staging copy
    objects = cluster.objects[offload.MASTER]
    for index in range(2):
        expected = offload.strided_pattern(2 * index) + offload.strided_pattern(
            2 * index + 1
        )
        assert objects[offload._key(request.chunk_hashes, index)] == expected


def test_no_save_packs_more_than_a_window_behind_its_forward(
    cluster, make_in_place_worker, monkeypatch
):
    # A first save from floor 0 over an HBM hit of three windows.
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._save_executor = held = _HeldExecutor()
    monkeypatch.setattr(staging, "fence_submitted_work", _no_host_fence)
    terminals = _terminal_counts(worker, monkeypatch)
    window = worker._pool.window("save", worker.save_workers)
    assert window == 4
    request = offload._save_req(100, (3 * window + 2) * offload.CHUNK)
    operation = request.save_operation
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(request))
    device.enqueue("forward 1")

    # A window at a time, highest first, each one launch right behind the
    # forward; nothing goes to the save thread.
    assert device.ops == [
        "forward 0",
        "pack 20-27",
        "pack 12-19",
        "pack 4-11",
        "pack 0-3",
        "forward 1",
    ]
    assert held.jobs == []
    # One terminal, once its last piece is put.
    device.run_through("pack 4-11")
    early = _collect(worker, lambda m: False, timeout=0.3)
    assert early.saving == set()
    device.run_through("pack 0-3")
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {operation}
    assert early.channels | merged.channels >= {
        offload._store(operation),
        *(offload._safe(operation, index) for index in range(14)),
    }
    assert terminals == {operation: 1}
    assert device.ran == 5  # stored with forward 1 still queued
    assert _stored(cluster, request, range(14)) == [True] * 14
    assert _leased(worker, "save") == 0


def test_a_fitting_save_is_packed_behind_its_forward_after_an_over_window_save(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._save_executor = held = _HeldExecutor()
    big = offload._save_req(101, 5 * offload.CHUNK)  # a window and a chunk
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(big))
    others = []
    for step in (1, 2, 3):
        device.enqueue(f"forward {step}")
        blocks = list(range(40 * step, 40 * step + 4))
        request = offload._save_req(
            101 + step, 2 * offload.CHUNK, offset=100 * step, block_ids=blocks
        )
        others.append(request)
        worker.start_load_kv(_meta(request))

    # None of them waits for the over-window save, or for a save thread.
    assert device.ops == [
        *("forward 0", "pack 2-9", "pack 0-1"),
        *("forward 1", "pack 40-43"),
        *("forward 2", "pack 80-83"),
        *("forward 3", "pack 120-123"),
    ]
    assert held.jobs == []
    device.run_all()
    merged = _collect(worker, lambda m: len(m.saving) == 4)
    assert merged.saving == {r.save_operation for r in (big, *others)}
    assert _leased(worker, "save") == 0


def test_a_piece_short_of_slots_waits_in_order_for_the_next_poll(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._save_executor = held = _HeldExecutor()
    terminals = _terminal_counts(worker, monkeypatch)
    taken = worker._pool.acquire("save", 14)  # another holder leaves two free
    first = offload._save_req(110, 6 * offload.CHUNK)  # blocks 0-11
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(first))
    # Its highest chunks take the free run; the rest waits for slots.
    assert device.ops == ["forward 0", "pack 8-11"]
    device.enqueue("forward 1")
    second = offload._save_req(
        111, 2 * offload.CHUNK, offset=100, block_ids=list(range(40, 44))
    )
    worker.start_load_kv(_meta(second))
    assert device.ops == ["forward 0", "pack 8-11", "forward 1"]  # behind it
    worker._pool.release(taken)

    # The step's next poll packs both, in order, still behind the forwards
    # that computed them.
    worker.get_finished()
    assert device.ops == [
        *("forward 0", "pack 8-11", "forward 1"),
        *("pack 0-7", "pack 40-43"),
    ]
    assert held.jobs == []
    device.run_all()
    merged = _collect(worker, lambda m: len(m.saving) == 2)
    assert merged.saving == {first.save_operation, second.save_operation}
    assert terminals == {first.save_operation: 1, second.save_operation: 1}
    assert _stored(cluster, first, range(6)) == [True] * 6
    assert _stored(cluster, second, range(2)) == [True] * 2
    assert _leased(worker, "save") == 0


def test_a_waiting_piece_past_its_source_read_deadline_is_never_read(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)
    taken = worker._pool.acquire("save", 14)
    request = offload._save_req(120, 6 * offload.CHUNK)
    operation = request.save_operation
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(request))
    assert device.ops == ["forward 0", "pack 8-11"]
    # By the time slots free up, the scheduler may reclaim its source.
    request._kv_store_dispatched_at -= worker._source_read_window_s
    worker._pool.release(taken)
    worker.get_finished()
    assert device.ops == ["forward 0", "pack 8-11"]  # the rest is never read

    # Its terminal waits for the piece it packed.
    early = _collect(worker, lambda m: False, timeout=0.3)
    assert early.saving == set() and early.channels == set()
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    # Failed and quiescent, every chunk source-safe: a retry may go at once.
    assert merged.channels == {
        offload._store(operation, False),
        offload._quiescent(operation),
        *(offload._safe(operation, index) for index in range(6)),
    }
    assert terminals == {operation: 1}
    assert _stored(cluster, request, range(6)) == [False] * 6
    assert _leased(worker, "save") == 0


def test_a_failed_piece_ends_the_save_in_one_terminal_after_the_last(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)
    request = offload._save_req(130, 6 * offload.CHUNK)  # pieces 2-5 and 0-1
    operation = request.save_operation
    store = cluster.store_of(offload.MASTER)
    store.put_codes[offload._key(request.chunk_hashes, 3)] = (
        offload.store_client.NO_AVAILABLE_HANDLE
    )
    worker.start_load_kv(_meta(request))
    assert device.ops == ["pack 4-11", "pack 0-3"]
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.channels == {
        offload._store(operation, False),
        offload._quiescent(operation),
        *(offload._safe(operation, index) for index in range(6)),
    }
    assert terminals == {operation: 1}
    # Nothing more is put once a piece failed.
    assert _stored(cluster, request, range(2)) == [False, False]
    assert _leased(worker, "save") == 0


def test_slots_taken_as_the_put_thread_fails_the_save_go_back(
    cluster, make_in_place_worker, monkeypatch
):
    """The put thread can fail a save (`_settle_piece`, `_put_piece`) between
    the forward thread's look at `save.failure` and its next piece's
    `acquire_run`: the slots that piece took have nothing enqueued on them and
    go back, or each such race would lease a window of slots for good."""
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=8
    )
    terminals = _terminal_counts(worker, monkeypatch)
    pool = worker._pool
    window = pool.window("save", worker.save_workers)  # 2 of 8 slots
    request = offload._save_req(9001, 3 * window * offload.CHUNK)  # 3 pieces
    acquire = pool.acquire_run
    taken = []

    def acquire_as_the_put_thread_fails_the_save(region, n):
        slots = acquire(region, n)
        taken.append(len(slots or ()))
        if len(taken) == 2:
            worker._waiting_saves[0].fail("put_failed", "injected")
        return slots

    monkeypatch.setattr(pool, "acquire_run", acquire_as_the_put_thread_fails_the_save)
    worker.start_load_kv(_meta(request))
    assert taken == [2, 2] and device.ops == ["pack 8-11"]
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {request.save_operation}
    assert terminals == {request.save_operation: 1}
    assert offload._store(request.save_operation, False) in merged.channels
    assert _leased(worker, "save") == 0


def test_pack_gpu_ms_is_the_packs_gpu_time_not_the_host_lead(
    cluster, make_in_place_worker, monkeypatch, caplog
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(140, 2 * offload.CHUNK)
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(request))
    time.sleep(0.3)  # the host runs ahead of the stream
    with caplog.at_level(logging.INFO, logger="atom"):
        device.run_all()
        _collect(worker, lambda m: m.saving)
    [line] = _profile_lines(caplog)
    for field in (
        "path=behind_forward ",
        "pack_gpu_ms=1.00 ",
        "pieces=1 ",
        "windows=1 ",
        "in_place_segments=1 ",
        "producer_fenced=1 ",
        "status=ok ",
        "slot_wait_ms=0.",
    ):
        assert field in line, field


def test_a_split_save_is_summarised_by_its_pieces(
    cluster, make_in_place_worker, monkeypatch, caplog
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(141, 9 * offload.CHUNK)  # pieces of 4, 4, 1
    worker.start_load_kv(_meta(request))
    with caplog.at_level(logging.INFO, logger="atom"):
        device.run_all()
        _collect(worker, lambda m: m.saving)
    [line] = _profile_lines(caplog)
    for field in (
        "path=behind_forward ",
        "chunks=9 ",
        "put_chunks=9 ",
        "pieces=3 ",
        "segments=3 ",
        "pack_gpu_ms=3.00 ",
    ):
        assert field in line, field


def test_a_preempted_request_s_waiting_save_reads_nothing_more(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)
    taken = worker._pool.acquire("save", 14)
    request = offload._save_req(160, 6 * offload.CHUNK)
    operation = request.save_operation
    device.enqueue("forward 0")
    worker.start_load_kv(_meta(request))
    device.run_all()
    # Fenced before its blocks are handed on: what it read is waited for,
    # and the rest is never read.
    worker.wait_for_requests([request.req_id])
    assert terminals == {operation: 1}
    worker._pool.release(taken)
    worker.get_finished()
    assert device.ops == ["forward 0", "pack 8-11"]
    assert _leased(worker, "save") == 0


def test_close_leaves_a_waiting_save_unread(cluster, make_in_place_worker, monkeypatch):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)
    taken = worker._pool.acquire("save", 14)
    request = offload._save_req(161, 6 * offload.CHUNK)
    worker.start_load_kv(_meta(request))
    device.run_all()
    worker._pool.release(taken)
    worker.close()
    assert device.ops == ["pack 8-11"]
    assert terminals == {request.save_operation: 1}


# --- this port: the flag, our geometry and our failure paths -------------------


def test_off_saves_take_the_save_thread_as_before(
    cluster, make_in_place_worker, monkeypatch
):
    monkeypatch.delenv("ATOM_STORE_SAVE_BEHIND_FORWARD")
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._save_executor = held = _HeldExecutor()
    device.enqueue("forward 0")
    request = offload._save_req(170, 16)
    worker.start_load_kv(_meta(request))
    device.enqueue("forward 1")
    assert not worker._packs_behind_forward()
    # Nothing packed at its metadata: the save thread packs it, behind both.
    assert device.ops == ["forward 0", "forward 1"]
    assert len(held.jobs) == 1
    device.autorun = True  # the save thread's host fence runs the stream
    held.run()
    assert device.ops == ["forward 0", "forward 1", "pack 0-3"]
    assert worker.get_finished().finished_saving == {request.save_operation}


def test_padded_slots_without_the_strided_pack_take_the_save_thread(
    cluster, make_in_place_worker, monkeypatch, caplog
):
    chunk_bytes = 2 * offload.FakeStridedCodec.block_bytes
    worker, _device, _codec = _forward_worker(
        make_in_place_worker,
        monkeypatch,
        codec=offload.FakeStridedPackCodec(),
        save_slots=16,
        chunk_bytes=chunk_bytes,
    )
    assert not worker._packs_behind_forward()
    assert "ATOM_STORE_STRIDED_PACK=1" in worker._why_not_behind_forward(worker._pool)
    monkeypatch.setattr(worker, "_strided_pack_on", True)
    assert worker._packs_behind_forward()


def test_the_save_pipeline_keeps_saves_on_the_save_thread(
    cluster, make_in_place_worker, monkeypatch
):
    monkeypatch.setenv("ATOM_STORE_SAVE_BATCH_CHUNKS", "8")
    worker, _device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    assert worker._sender is not None
    assert not worker._packs_behind_forward()
    assert "ATOM_STORE_SAVE_BATCH_CHUNKS" in worker._why_not_behind_forward(
        worker._pool
    )


def test_one_block_chunks_in_padded_slots_pack_one_strided_launch_a_window(
    cluster, make_in_place_worker, monkeypatch
):
    """M3.1-Flash's geometry: a 128-token chunk is one block, padded in its
    slot. A window of chunks is one launch at the slot stride, one item a chunk."""
    monkeypatch.setenv("ATOM_STORE_STRIDED_PACK", "1")
    codec = offload.FakeStridedPackCodec()
    worker, device, codec = _forward_worker(
        make_in_place_worker,
        monkeypatch,
        codec=codec,
        save_slots=16,
        chunk_bytes=offload.FakeStridedCodec.block_bytes,
    )
    worker._chunk_bytes = offload.FakeStridedCodec.block_bytes
    worker.chunk_size = worker.virtual_block_size  # one block a chunk
    request = offload._save_req(171, 6 * offload.BLOCK, block_ids=list(range(6)))
    # The digests of BLOCK-token chunks, as the scheduler sends at this size.
    request.chunk_hashes = store_keys.chunk_hash_chain(
        list(range(6 * offload.BLOCK)), offload.BLOCK
    )
    worker.start_load_kv(_meta(request))
    window = worker._pool.window("save", worker.save_workers)
    assert window == 4
    assert device.ops == ["pack 2-5", "pack 0-1"]
    assert [c for c in codec.calls if c[0] == "strided_pack"] == [
        ("strided_pack", 1, offload.SLOT)
    ] * 2
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {request.save_operation}
    objects = cluster.objects[offload.MASTER]
    for index in range(6):
        [key] = store_keys.chunk_keys(
            offload.NAMESPACE, 0, 1, request.chunk_hashes, index, index + 1
        )
        assert objects[key] == offload.strided_pattern(index)


def test_chunks_the_store_holds_are_packed_but_not_put(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    first = offload._save_req(172, 3 * offload.CHUNK)
    worker.start_load_kv(_meta(first))
    device.run_all()
    _collect(worker, lambda m: m.saving)
    puts = [c for c in worker._client._store.calls if c[0] == "put"]
    again = offload._save_req(173, 4 * offload.CHUNK)  # the same prefix, one more
    worker.start_load_kv(_meta(again))
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {again.save_operation}
    new_puts = [c for c in worker._client._store.calls if c[0] == "put"][len(puts) :]
    # Only chunk 3 was missing: it is the one put.
    assert sum(len(call[1]) for call in new_puts) == 1
    assert _leased(worker, "save") == 0


def test_a_pack_that_cannot_be_enqueued_ends_quiescent_after_a_fence(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)
    codec.fail = True
    synced = []
    monkeypatch.setattr(
        offload.store_worker_mod, "_synchronize", lambda dev: synced.append(dev)
    )
    request = offload._save_req(174, 6 * offload.CHUNK)  # pieces 2-5 and 0-1
    operation = request.save_operation
    worker.start_load_kv(_meta(request))
    # The first piece's pack raised: the rest is never read.
    assert device.ops == ["pack 4-11"]
    merged = _collect(worker, lambda m: m.saving)
    assert synced  # unread only once the device was fenced
    assert merged.channels == {
        offload._store(operation, False),
        offload._quiescent(operation),
        *(offload._safe(operation, index) for index in range(6)),
    }
    assert terminals == {operation: 1}
    assert _leased(worker, "save") == 0


def test_a_pack_whose_event_cannot_be_waited_on_claims_nothing(
    cluster, make_in_place_worker, monkeypatch
):
    worker, _device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)

    def broken(_done):
        raise RuntimeError("hipErrorLaunchFailure")

    monkeypatch.setattr(worker, "_wait_for_pack", broken)
    monkeypatch.setattr(offload.store_worker_mod, "_synchronize", lambda dev: None)
    request = offload._save_req(175, 2 * offload.CHUNK)
    operation = request.save_operation
    worker.start_load_kv(_meta(request))
    merged = _collect(worker, lambda m: m.saving)
    # Failed, but no quiescent claim and no chunk safe: the source may still
    # be read, so the scheduler retries only past its stall reclaim.
    assert merged.channels == {offload._store(operation, False)}
    assert terminals == {operation: 1}
    assert _stored(cluster, request, range(2)) == [False, False]
    assert _leased(worker, "save") == 0  # the device was idle


def test_a_save_without_early_release_reports_its_terminal_alone(
    cluster, make_in_place_worker, monkeypatch
):
    """Our P: the M3.1-Flash Store worker is the state tier's, no early release."""
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._early_release = False
    request = offload._save_req(176, 6 * offload.CHUNK)
    worker.start_load_kv(_meta(request))
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    assert merged.saving == {request.save_operation}
    assert merged.channels == set()
    assert _stored(cluster, request, range(6)) == [True] * 6


def test_the_put_thread_pushes_the_terminal_to_the_pp_head(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    worker._terminal_pusher = pusher = offload._Pusher()
    request = offload._save_req(177, 6 * offload.CHUNK)  # pieces 2-5 and 0-1
    operation = request.save_operation
    worker.start_load_kv(_meta(request))
    device.run_all()
    deadline = time.monotonic() + 5
    while not any(o.finished_saving for o in pusher.sent):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    worker._put_executor.submit(lambda: None).result()  # the put thread is idle
    # A message a piece (its chunks), and the terminal; nothing for the poll.
    assert [o.finished_saving for o in pusher.sent] == [set(), set(), {operation}]
    assert [len(o.connector_completions) for o in pusher.sent] == [4, 2, 2]
    output = worker.get_finished()
    assert output.finished_saving == set() and not output.connector_completions


def test_a_save_with_nothing_left_to_save_ends_at_once(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(178, 16, skip=16)
    worker.start_load_kv(_meta(request))
    assert device.ops == []
    assert worker.get_finished().finished_saving == {request.save_operation}


def test_a_save_past_its_deadline_at_dispatch_reads_nothing(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    request = offload._save_req(179, 2 * offload.CHUNK)
    operation = request.save_operation
    monkeypatch.setattr(
        worker, "_source_read_deadline", lambda _req: time.monotonic() - 1
    )
    worker.start_load_kv(_meta(request))
    assert device.ops == []
    merged = _collect(worker, lambda m: m.saving)
    assert merged.channels == {
        offload._store(operation, False),
        offload._quiescent(operation),
        *(offload._safe(operation, index) for index in range(2)),
    }
    assert _leased(worker, "save") == 0


def test_the_last_job_drops_the_step_fence_on_the_put_thread(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    saves = []
    real = offload.store_worker_mod._SaveInPieces

    def recorded(*args, **kwargs):
        save = real(*args, **kwargs)
        saves.append(save)
        return save

    monkeypatch.setattr(offload.store_worker_mod, "_SaveInPieces", recorded)
    request = offload._save_req(180, 2 * offload.CHUNK)
    worker.start_load_kv(_meta(request))
    [save] = saves
    assert save.fence is not None  # held while its pack may still run
    device.run_all()
    _collect(worker, lambda m: m.saving)
    assert save.fence is None


def test_the_put_thread_waits_through_the_host_wait_where_there_is_one(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    waited = []

    def host_wait(done):
        waited.append(done)
        done.synchronize()

    monkeypatch.setattr(offload.store_worker_mod, "_wait_event", host_wait)
    request = offload._save_req(181, 2 * offload.CHUNK)
    worker.start_load_kv(_meta(request))
    device.run_all()
    _collect(worker, lambda m: m.saving)
    assert len(waited) == 1


def test_a_report_that_raises_still_returns_the_pieces_slots(
    cluster, make_in_place_worker, monkeypatch
):
    worker, device, _codec = _forward_worker(
        make_in_place_worker, monkeypatch, save_slots=16
    )
    terminals = _terminal_counts(worker, monkeypatch)

    def broken(_operation, _indices):
        raise RuntimeError("a report could not be filed")

    monkeypatch.setattr(worker, "_chunks_source_safe", broken)
    request = offload._save_req(182, 2 * offload.CHUNK)
    operation = request.save_operation
    worker.start_load_kv(_meta(request))
    device.run_all()
    merged = _collect(worker, lambda m: m.saving)
    # One failed terminal with no quiescent claim; no slot is lost.
    assert merged.saving == {operation}
    assert offload._store(operation, False) in merged.channels
    assert offload._quiescent(operation) not in merged.channels
    assert terminals == {operation: 1}
    assert _leased(worker, "save") == 0
