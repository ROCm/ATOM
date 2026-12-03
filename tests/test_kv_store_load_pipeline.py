# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-store load path's pipeline and streams, on CPU
(`KVStoreOffloadConnector._do_load_req`, `TierCopyStream`).

A load thread gets window after window and enqueues each window's unpack on
its copy stream, after the load's dispatch fence; the copy reaper frees a
window's slots and reports the load only once the unpacks are done. Here the
device is a fake: streams log what is enqueued on them, the dispatch fence is
a gate the test opens, and the reaper is the real one, waiting on marks that
complete only once the gate is open. The store is the UMBP fake of
``test_umbp_store_offload``.

Also: one load thread takes half the load region per window (two windows a
thread), not a quarter, and every PP stage's load region holds the same
number of chunks whatever the stage's chunk size, so a request needs the
same windows on every stage.
"""

from __future__ import annotations

import ast
import inspect
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from kv_store_test_support import (
    BLOCK,
    CHUNK,
    FakeGPUConnector,
    all_slots_free,
    install_fake_aiter,
    use_one_rank,
)
from kv_store_test_support import chunk_hashes as _hashes
from kv_store_test_support import load_req as _load_req
from kv_store_test_support import save_req as _save_req
from test_umbp_store_offload import ADDRESS, NAMESPACE, FakeServer, _config, _extra
from test_umbp_store_offload import _key as _store_key

from atom.config import KVCacheTensor
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload import tier_copy_stream as tier_copy_stream_mod
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.tier_copy_stream import CopyReaper, TierCopyStream
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.state import UMBPStateCodec
from atom.kv_transfer.offload.umbp_store.worker import (
    TransferSlotPool,
    UMBPStoreOffloadConnector,
)

# A chunk that fills its slot exactly, so a window of slots is one buffer.
PAGE_BLOCK_BYTES = 2048
PAGE_CHUNK_BYTES = PAGE_BLOCK_BYTES * CHUNK // BLOCK  # 4096: no padding
GATE_TIMEOUT_S = 10.0


def _page_pattern(block: int) -> bytes:
    return bytes((block * 11 + i) % 253 for i in range(PAGE_BLOCK_BYTES))


# --- the fake device ------------------------------------------------------------

_CURRENT = threading.local()


def _current_stream_name() -> str:
    """The calling thread's current stream, as `FakeCopies.stream` sets it
    (`torch.cuda.set_stream` on a device)."""
    stream = getattr(_CURRENT, "stream", None)
    return "default" if stream is None else stream.name


class FakeFence:
    """An event on the forward stream that has passed once ``gate`` is set."""

    def __init__(self, name: str, gate: threading.Event | None = None) -> None:
        self.name = name
        self.gate = gate

    def query(self) -> bool:
        return self.gate is None or self.gate.is_set()


class FakeStream:
    """A device stream that logs every operation enqueued on it, and the
    thread that enqueued it."""

    def __init__(self, name: str, log: list) -> None:
        self.name = name
        self.log = log
        self.cuda_stream = 0  # looks like a device stream

    def _note(self, *op) -> None:
        self.log.append((self.name, threading.current_thread().name, *op))

    def wait_event(self, event) -> None:
        self._note("wait_event", getattr(event, "name", event))

    def record(self, what: str) -> None:
        self._note("record", what)

    def synchronize(self) -> None:
        self._note("synchronize")


class FakeMark:
    """The end of the work enqueued on ``stream`` so far: done once the
    test's gate is open (the dispatch fence has passed and the copy ran)."""

    def __init__(self, stream: FakeStream, gate: threading.Event, tag) -> None:
        self.stream = stream
        self.gate = gate
        self.tag = tag

    def synchronize(self) -> None:
        if not self.gate.wait(GATE_TIMEOUT_S):
            raise TimeoutError("the test never opened the fence")
        self.stream.log.append((self.stream.name, "reaper", "done", self.tag))


class FakeCopies:
    """`TierCopyStream` over `FakeStream`s, with the real `CopyReaper`."""

    def __init__(self, forward: FakeStream, *, dedicated: bool = True) -> None:
        self.dedicated = dedicated
        self.mode = "copy" if dedicated else "forward"
        self.forward = forward
        self.log = forward.log
        self.gate = threading.Event()
        self.reaper = CopyReaper("test")
        self._tls = threading.local()
        self.marks = 0

    def forward_stream(self) -> FakeStream:
        return self.forward

    def dispatch_fence(self) -> FakeFence:
        self.forward.record("dispatch-fence")
        return FakeFence("dispatch-fence", self.gate)

    def stream(self) -> FakeStream:
        if not self.dedicated:
            return self.forward
        stream = getattr(self._tls, "stream", None)
        if stream is None:
            stream = FakeStream(f"copy:{threading.current_thread().name}", self.log)
            self._tls.stream = stream
        _CURRENT.stream = stream
        return stream

    @staticmethod
    def order_after(stream, fence) -> None:
        if stream is not None and fence is not None:
            stream.wait_event(fence)

    def complete_after(self, stream, on_done) -> None:
        if stream is None:
            self.reaper.submit(None, on_done)
            return
        self.marks += 1
        stream.log.append((stream.name, threading.current_thread().name, "mark"))
        self.reaper.submit(FakeMark(stream, self.gate, self.marks), on_done)

    def close(self) -> None:
        self.gate.set()
        self.reaper.close()


class FakeInPlaceCodec:
    """The dense codec's prepared API over host bytes, logging the stream it
    is handed and the calling thread's current stream."""

    has_fused_chunk_major_staging = True
    supports_strided_restore = False

    def __init__(self, log: list) -> None:
        self.device = torch.device("cpu")
        self.kv: dict[int, bytes] = {}
        self.log = log

    def _note(self, op, stream, blocks=()) -> None:
        self.log.append(
            (
                "codec",
                threading.current_thread().name,
                op,
                stream.name,
                _current_stream_name(),
                tuple(blocks),
            )
        )

    def prepare_block_id_groups(self, groups, *, device, stream):
        self._note("prepare", stream)
        return SimpleNamespace(groups=groups, stream=stream)

    def chunk_major_device_buffer_to_gpu_prepared(self, buf, owner, index, *, stream):
        assert stream is owner.stream
        blocks = [block for chunk in owner.groups[index] for block in chunk]
        self._note("unpack", stream, blocks)
        data = buf.numpy().tobytes()
        for position, block in enumerate(blocks):
            start = position * PAGE_BLOCK_BYTES
            self.kv[block] = data[start : start + PAGE_BLOCK_BYTES]

    def gpu_to_chunk_major_device_buffer_prepared(self, buf, owner, index, *, stream):
        assert stream is owner.stream
        blocks = [block for chunk in owner.groups[index] for block in chunk]
        self._note("pack", stream, blocks)
        data = b"".join(self.kv.get(b, _page_pattern(b)) for b in blocks)
        buf[: len(data)].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))


# --- fixtures -------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _process(monkeypatch):
    install_fake_aiter(monkeypatch)
    use_one_rank(monkeypatch)
    monkeypatch.setattr(taint, "_TAINTED", {})
    monkeypatch.setattr(umbp_client, "_RETAINED_CLIENTS", [])
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    # A host stand-in stream is fenced by synchronizing it.
    monkeypatch.setattr(
        atom_lmcache_staging, "fence_submitted_work", lambda s: s.synchronize()
    )
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "1")


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


@pytest.fixture
def pipeline(server):
    """A UMBP worker over a host pool whose copies go to `FakeCopies`."""
    built = []

    def build(*, load_slots, load_workers=1, dedicated=True):
        log: list = []
        forward = FakeStream("forward", log)
        worker = UMBPStoreOffloadConnector(_config(extra=_extra()))
        worker.load_workers = load_workers
        client = umbp_client.UMBPStoreClient(address=ADDRESS)
        pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=PAGE_CHUNK_BYTES,
            save_bytes=8 * PAGE_CHUNK_BYTES,
            load_bytes=load_slots * PAGE_CHUNK_BYTES,
            client=client,
        )
        gpu = FakeGPUConnector(worker._source_group_safe)
        gpu.gpu_staging_chunk_bytes = PAGE_CHUNK_BYTES
        worker._gpu_connector, worker._client, worker._pool = gpu, client, pool
        worker._codec = FakeInPlaceCodec(log)
        worker._in_place = True
        worker._namespace = NAMESPACE
        worker._rank, worker._world = 0, 1
        worker._chunk_bytes = PAGE_CHUNK_BYTES
        worker._forward_stream = forward
        copies = FakeCopies(forward, dedicated=dedicated)
        worker._copy_streams = copies
        built.append(worker)
        return SimpleNamespace(
            worker=worker, log=log, forward=forward, copies=copies, server=server
        )

    yield build
    for worker in built:
        worker._copy_streams.gate.set()
        worker.close()


def _meta(requests):
    meta = LMCacheOffloadMetadata()
    meta.requests = list(requests)
    return meta


def _stored(server, req_id, chunks, *, missing=()):
    """Put request ``req_id``'s first ``chunks`` chunks on the server, as a
    save would, but for the ``missing`` ones."""
    hashes = _hashes(chunks * CHUNK, offset=1000 * req_id)
    for index in range(chunks):
        if index in missing:
            continue
        data = b"".join(_page_pattern(2 * index + i) for i in range(2))
        server.at()[_store_key(hashes, index)] = data
    return hashes


def _load(req_id, chunks, *, first_block=100):
    request = _load_req(
        req_id,
        hbm=0,
        lmc=chunks * CHUNK,
        block_ids=list(range(first_block, first_block + 2 * chunks)),
    )
    request.chunk_hashes = _hashes(chunks * CHUNK, offset=1000 * req_id)
    return request


def _gets(server):
    return [c for client in server.clients for c in client.calls if c[0] == "get"]


def _wait_for(predicate, timeout=GATE_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting")
        time.sleep(0.005)


def _finished(worker, steps=50):
    done, failed = set(), set()
    for _ in range(steps):
        out = worker.get_finished()
        done |= out.finished_loading
        failed |= out.failed_loading
        if done or failed:
            break
        time.sleep(0.01)
    return done, failed


# --- the pipeline ---------------------------------------------------------------


def test_a_load_thread_gets_the_next_jobs_while_the_fence_holds_their_unpacks(
    pipeline,
):
    # Windows of one chunk: a quarter of 8 slots per thread at four threads.
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    a, b = _load(1, 3, first_block=100), _load(2, 3, first_block=200)
    _stored(server, 1, 3)
    _stored(server, 2, 3)
    # Dispatched as `start_load_kv` does: one fence for the step.
    worker._fence_load_dispatch([a, b])
    worker._do_load_req(a)
    worker._do_load_req(b)

    # The fence has not passed, yet every get of both loads ran and every
    # unpack is enqueued: the thread was held by none of them.
    assert len(_gets(server)) == 6
    unpacks = [e for e in p.log if e[0] == "codec" and e[2] == "unpack"]
    assert len(unpacks) == 6
    assert not [e for e in p.log if e[2:3] == ("done",)]
    # Nothing reported, and the windows' slots are still out.
    assert worker.get_finished().finished_loading == set()
    assert worker._pool.usable("load") - len(worker._pool._free["load"]) == 6

    p.copies.gate.set()
    done, failed = _finished(worker)
    _wait_for(lambda: all_slots_free(worker._pool, "load"))
    done |= worker.get_finished().finished_loading
    assert done == {a.load_operation, b.load_operation} and not failed
    for chunk in range(3):
        for half in range(2):
            assert worker._codec.kv[100 + 2 * chunk + half] == _page_pattern(
                2 * chunk + half
            )
            assert worker._codec.kv[200 + 2 * chunk + half] == _page_pattern(
                2 * chunk + half
            )


def test_a_load_reports_only_after_its_unpacks_are_done(pipeline):
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    request = _load(3, 2)
    _stored(server, 3, 2)
    worker._fence_load_dispatch([request])
    reported = []
    record = worker._finish_load_job

    def finishing(job):
        reported.append(
            [e for e in p.log if e[2:3] == ("done",)]  # unpacks done by then
        )
        record(job)

    worker._finish_load_job = finishing
    worker._do_load_req(request)
    assert reported == []  # the fence holds both unpacks
    p.copies.gate.set()
    _wait_for(lambda: reported)
    [done_before] = reported
    assert len(done_before) == 2
    assert worker.get_finished().finished_loading == {request.load_operation}


def test_get_i_plus_1_runs_before_unpack_i_is_done_and_slots_wait_for_it(pipeline):
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    request = _load(4, 3)
    _stored(server, 4, 3)
    worker._fence_load_dispatch([request])
    released = []
    release = worker._pool.release

    def releasing(slots):
        released.append(
            (
                [slot.index for slot in slots],
                len([e for e in p.log if e[2:3] == ("done",)]),
            )
        )
        release(slots)

    worker._pool.release = releasing
    worker._do_load_req(request)
    # Each window's get ran after the window before it was enqueued and
    # before its unpack was done: nothing is done until the gate opens.
    assert len(_gets(server)) == 3
    marks = [i for i, e in enumerate(p.log) if e[2:3] == ("mark",)]
    unpacks = [i for i, e in enumerate(p.log) if e[0] == "codec" and e[2] == "unpack"]
    assert len(marks) == len(unpacks) == 3
    assert not [e for e in p.log if e[2:3] == ("done",)]
    assert released == []  # no slot back before its unpack
    p.copies.gate.set()
    _wait_for(lambda: len(released) == 3)
    # The k-th window's slots came back once at least k unpacks were done.
    assert [done for _slots, done in released] == [1, 2, 3]
    _wait_for(lambda: all_slots_free(worker._pool, "load"))


def test_the_copy_stream_waits_for_the_dispatch_fence_before_its_first_unpack(
    pipeline,
):
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    request = _load(5, 2)
    _stored(server, 5, 2)
    meta = _meta([request])
    # The real dispatch: the fence on the forward stream, then the job.
    worker.start_load_kv(meta)
    _wait_for(lambda: len(_gets(server)) == 2)
    loader = [e for e in p.log if e[0].startswith("copy:")]
    assert loader, "nothing went to a copy stream"
    first_wait = next(i for i, e in enumerate(loader) if e[2] == "wait_event")
    assert loader[first_wait][3] == "dispatch-fence"
    unpacks = [
        i
        for i, e in enumerate(p.log)
        if e[0] == "codec" and e[2] in ("prepare", "unpack")
    ]
    fence_wait = p.log.index(loader[first_wait])
    assert all(i > fence_wait for i in unpacks)
    p.copies.gate.set()
    worker.wait_for_requests([request.req_id])
    assert worker.get_finished().finished_loading == {request.load_operation}


def test_steps_dispatch_and_poll_on_while_a_fence_holds_their_loads(
    pipeline, monkeypatch
):
    """What the early tier load stands on: a load whose dispatch fence has not
    passed holds no step. Step after step, the next dispatch
    (`start_load_kv`) and the head's poll (`get_finished`) return at once with
    nothing landed, and the only thread that waits for a copy is the reaper."""
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    requests = [_load(20 + i, 2, first_block=100 + 10 * i) for i in range(3)]
    for i in range(3):
        _stored(server, 20 + i, 2)
    waiters = []
    synchronize = FakeMark.synchronize

    def watched(mark):
        waiters.append(threading.current_thread().name)
        synchronize(mark)

    monkeypatch.setattr(FakeMark, "synchronize", watched)
    started = time.monotonic()
    for request in requests:  # a load per step
        worker.start_load_kv(_meta([request]))
        for _ in range(5):
            assert worker.get_finished().finished_loading == set()
    _wait_for(lambda: len(_gets(server)) == 6)
    for _ in range(5):
        assert worker.get_finished().finished_loading == set()
    # A wait on the closed gate would have taken GATE_TIMEOUT_S, then raised.
    assert time.monotonic() - started < GATE_TIMEOUT_S
    assert threading.current_thread().name not in waiters

    p.copies.gate.set()
    done: set = set()
    _wait_for(
        lambda: done.update(worker.get_finished().finished_loading)
        or len(done) == len(requests)
    )
    assert done == {request.load_operation for request in requests}
    assert threading.current_thread().name not in waiters


def test_a_load_thread_never_touches_the_forward_stream(pipeline):
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    requests = [_load(10 + i, 2, first_block=100 + 10 * i) for i in range(3)]
    for i in range(3):
        _stored(server, 10 + i, 2)
    worker.start_load_kv(_meta(requests))
    _wait_for(lambda: len(_gets(server)) == 6)
    p.copies.gate.set()
    worker.wait_for_requests([r.req_id for r in requests])
    main = threading.current_thread().name
    # On the forward stream: the dispatch fence, recorded by the dispatching
    # thread, and nothing else from anyone.
    on_forward = [e for e in p.log if e[0] == "forward"]
    assert on_forward == [("forward", main, "record", "dispatch-fence")]
    # Every codec call of a load thread was handed its copy stream, with that
    # stream as the thread's current stream.
    codec = [e for e in p.log if e[0] == "codec"]
    assert codec
    for _tag, thread, _op, handed, current, _blocks in codec:
        assert thread != main
        assert handed == f"copy:{thread}" == current


def test_a_failed_get_reports_after_its_earlier_unpacks_and_not_as_done(pipeline):
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    request = _load(6, 3)
    _stored(server, 6, 3, missing={2})
    worker._fence_load_dispatch([request])
    worker._do_load_req(request)
    # Windows 0 and 1 are on the device; window 2's get failed, its slot is
    # back; the failure waits for the two unpacks.
    assert len(_gets(server)) == 3
    assert worker._pool.usable("load") - len(worker._pool._free["load"]) == 2
    out = worker.get_finished()
    assert out.failed_loading == set() and out.finished_loading == set()
    p.copies.gate.set()
    done, failed = _finished(worker)
    assert failed == {request.load_operation} and not done
    _wait_for(lambda: all_slots_free(worker._pool, "load"))
    assert worker.take_load_error_blocks() == set(range(100, 106))


def test_a_thread_out_of_slots_waits_holding_none(pipeline):
    # Two windows of two chunks: the region holds one load's first two.
    p = pipeline(load_slots=4, load_workers=1)
    worker, server = p.worker, p.server
    request = _load(7, 6)
    _stored(server, 7, 6)
    worker._fence_load_dispatch([request])
    thread = threading.Thread(target=worker._do_load_req, args=(request,))
    thread.start()
    _wait_for(lambda: len(_gets(server)) == 2)
    time.sleep(0.05)
    # Blocked for slots: both windows it enqueued are the reaper's.
    assert thread.is_alive() and len(_gets(server)) == 2
    assert worker._pool._free["load"] == type(worker._pool._free["load"])()
    p.copies.gate.set()
    thread.join(GATE_TIMEOUT_S)
    assert not thread.is_alive()
    done, _ = _finished(worker)
    assert done == {request.load_operation}
    assert len(_gets(server)) == 3


def test_with_copy_streams_off_unpacks_go_to_the_forward_stream_still_pipelined(
    pipeline, monkeypatch
):
    monkeypatch.setenv("ATOM_UMBP_COPY_STREAM", "0")
    assert UMBPStoreOffloadConnector._tier_copy_streams() is False
    monkeypatch.setenv("ATOM_UMBP_COPY_STREAM", "1")
    assert UMBPStoreOffloadConnector._tier_copy_streams() is True
    p = pipeline(load_slots=8, load_workers=4, dedicated=False)
    worker, server = p.worker, p.server
    request = _load(8, 3)
    _stored(server, 8, 3)
    worker._fence_load_dispatch([request])  # no fence: the stream orders them
    worker._do_load_req(request)
    assert len(_gets(server)) == 3  # all gets ran before any unpack was done
    unpacks = [e for e in p.log if e[0] == "codec" and e[2] == "unpack"]
    assert [e[3] for e in unpacks] == ["forward"] * 3
    assert not [e for e in p.log if e[0] == "forward" and e[2] == "wait_event"]
    p.copies.gate.set()
    done, _ = _finished(worker)
    assert done == {request.load_operation}


def test_a_save_on_a_copy_stream_packs_after_its_producer_fence(pipeline):
    p = pipeline(load_slots=8, load_workers=1)
    worker = p.worker
    request = _save_req(9, 16)
    producer = FakeFence("producer")
    worker._do_save_req(request, producer_event=producer)
    copy = [e for e in p.log if e[0].startswith("copy:")]
    packs = [i for i, e in enumerate(p.log) if e[0] == "codec" and e[2] == "pack"]
    assert packs
    waits = [p.log.index(e) for e in copy if e[2] == "wait_event"]
    # Every pack follows a wait for the producer on the stream it packs on.
    for i in packs:
        stream = p.log[i][3]
        assert any(
            j < i and p.log[j][0] == stream and p.log[j][3] == "producer" for j in waits
        )
    assert not [e for e in p.log if e[0] == "forward"]
    # Without a producer event a save stays on the forward's stream.
    p.log.clear()
    worker._do_save_req(_save_req(10, 16, offset=50))
    packs = [e for e in p.log if e[0] == "codec" and e[2] == "pack"]
    assert packs and {e[3] for e in packs} == {"forward"}


def test_the_profile_line_proves_the_overlap(pipeline, monkeypatch, caplog):
    monkeypatch.setenv("OFFLOAD_PROFILE", "1")
    p = pipeline(load_slots=8, load_workers=4)
    worker, server = p.worker, p.server
    request = _load(11, 3)
    _stored(server, 11, 3)
    worker._fence_load_dispatch([request])
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_load_req(request)
        p.copies.gate.set()
        # Both logged once the load completes, on the reaper's thread.
        _wait_for(lambda: "[OFFLOAD-STORE-STATS]" in caplog.text)
    [line] = [r.getMessage() for r in caplog.records if "LOAD-PROF" in r.getMessage()]
    for field in (
        "windows=3",
        "in_place_windows=3",
        "get_calls=3",
        "keys=3",
        "windows_overlapped=2",
        "load_stream=copy",
        "status=ok",
    ):
        assert field in line
    [stats] = [
        r.getMessage() for r in caplog.records if "STORE-STATS" in r.getMessage()
    ]
    assert "load_windows=3 load_windows_overlapped=2" in stats
    assert "load_stream=copy" in stats


# --- window sizing --------------------------------------------------------------


def test_one_load_thread_takes_half_the_region_not_a_quarter(pipeline):
    p = pipeline(load_slots=16, load_workers=1)
    pool = p.worker._pool
    assert pool.window("load", 1, windows_per_thread=2) == 8
    assert pool.window("load", 4, windows_per_thread=2) == 2
    request = _load(12, 8)
    _stored(p.server, 12, 8)
    p.copies.gate.set()
    p.worker._do_load_req(request)
    # One window, one get, for the whole 8-chunk load.
    assert [len(c[1]) for c in _gets(p.server)] == [8]


def _rows(widths, num_blocks):
    """MLA-like token-major KV rows of the given byte widths."""
    return {
        f"layer_{i}": KVCacheTensor(
            layer_num=i,
            k_cache=torch.zeros((num_blocks * BLOCK, 1, width), dtype=torch.uint8),
            index_cache=None,
        )
        for i, width in enumerate(widths)
    }


def test_every_pp_stage_needs_the_same_windows_for_a_request(server, monkeypatch):
    """Kimi-K3 at PP8: 221,184-byte chunks on stages 0-6, 589,824 on stage 7
    (the DSpark rows). The same load_pool_mib gives stage 7 2.67x fewer
    slots; agreed over the PP group, every stage gets stage 7's count."""
    widths = {0: [9216] * 3, 7: [9216] * 8}  # 27,648 and 73,728 B a token
    assert 8 * sum(widths[0]) == 221_184 and 8 * sum(widths[7]) == 589_824
    exchanged: list = []
    barrier = threading.Barrier(2, timeout=GATE_TIMEOUT_S)

    def all_gather_object(out, value, group=None):
        exchanged.append(value)
        barrier.wait()
        out[:] = list(exchanged)

    monkeypatch.setattr(
        store_worker_mod.torch.distributed, "is_initialized", lambda: True
    )
    monkeypatch.setattr(
        store_worker_mod.torch.distributed, "all_gather_object", all_gather_object
    )
    monkeypatch.setattr(
        store_worker_mod,
        "_pp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=None),
        raising=False,
    )
    workers, errors = {}, []

    def register(stage):
        try:
            config = _config(
                pp=8,
                extra=_extra(save_pool_mib=1, load_pool_mib=8),
                parallel_config=SimpleNamespace(
                    pipeline_parallel_rank=stage,
                    tensor_parallel_size_local=None,
                    tensor_parallel_rank=0,
                ),
            )
            worker = UMBPStoreOffloadConnector(config)
            workers[stage] = worker
            worker.register_kv_caches(_rows(widths[stage], 4), num_blocks=4)
        except BaseException as exc:  # noqa: BLE001  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=register, args=(s,)) for s in (0, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(GATE_TIMEOUT_S * 2)
    try:
        assert not errors, errors
        pools = {stage: w._pool for stage, w in workers.items()}
        assert pools[0].chunk_bytes == 221_184 and pools[7].chunk_bytes == 589_824
        # 8 MiB holds 14 of stage 7's chunks (37 of stage 0's): both hold 14.
        assert pools[0].capacity("load") == pools[7].capacity("load") == 14
        # Stage 0 allocates only what 14 of its chunks take.
        assert pools[0].nbytes < pools[7].nbytes
        windows = {
            stage: len(
                store_worker_mod._head_first_windows(
                    0,
                    13,
                    pool.window(
                        "load",
                        workers[stage].load_workers,
                        windows_per_thread=store_worker_mod._LOAD_WINDOWS_PER_THREAD,
                    ),
                )
            )
            for stage, pool in pools.items()
        }
        assert windows[0] == windows[7] == 2  # windows of 7 chunks
    finally:
        for worker in workers.values():
            worker.close()


def test_a_stage_that_fails_before_the_agreement_does_not_hang_the_others(
    monkeypatch,
):
    seen = []

    def all_gather_object(out, value, group=None):
        seen.append(value)
        out[:] = [value, 100]

    monkeypatch.setattr(
        store_worker_mod.torch.distributed, "is_initialized", lambda: True
    )
    monkeypatch.setattr(
        store_worker_mod.torch.distributed, "all_gather_object", all_gather_object
    )
    monkeypatch.setattr(
        store_worker_mod,
        "_pp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=None),
        raising=False,
    )
    config = SimpleNamespace(pipeline_parallel_size=2)
    assert store_worker_mod._fewest_across_stages(config, 40, "load region") == 40
    with pytest.raises(RuntimeError, match=r"PP stage\(s\) \[0\]"):
        store_worker_mod._fewest_across_stages(config, None, "load region")
    assert seen == [40, None]


# --- streams --------------------------------------------------------------------


def test_a_copy_stream_is_its_threads_current_stream(monkeypatch):
    made, current = [], {}

    class Stream:
        def __init__(self, device=None):
            made.append(self)

    monkeypatch.setattr(tier_copy_stream_mod.torch.cuda, "Stream", Stream)
    monkeypatch.setattr(
        tier_copy_stream_mod.torch.cuda,
        "set_stream",
        lambda stream: current.__setitem__(threading.current_thread().name, stream),
    )
    copies = TierCopyStream("cuda:0", dedicated=True, forward_stream=lambda: "fwd")
    assert copies.mode == "copy"
    seen = {}

    def use():
        seen[threading.current_thread().name] = (copies.stream(), copies.stream())

    threads = [threading.Thread(target=use, name=f"t{i}") for i in range(2)]
    for thread in threads:
        thread.start()
        thread.join()
    assert len(made) == 2  # one stream a thread, made once
    for name, (first, again) in seen.items():
        assert first is again is current[name]
    forward = TierCopyStream("cuda:0", dedicated=False, forward_stream=lambda: "fwd")
    assert forward.mode == "forward" and forward.stream() == "fwd"
    assert TierCopyStream("cpu", dedicated=True, forward_stream=None).mode == "forward"


def _source_without_import(path: Path, name: str) -> str:
    """Function ``name``'s source in the module at ``path``, read without
    importing it: `triton_kv_staging` imports triton, which the CPU suite
    does not have."""
    text = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{name} not in {path}")


def test_the_load_path_uploads_nothing_pageable():
    """The prepared block ids go up pinned and non-blocking, and the image
    copies never take the `_build_meta` path (pageable uploads)."""
    staging = (
        Path(atom_lmcache_staging.__file__).parent / "dense" / "triton_kv_staging.py"
    )
    source = _source_without_import(staging, "prepare_chunk_major_groups")
    assert "pin_memory()" in source and "non_blocking=False" not in source
    for name in ("_gather", "_scatter", "_copy_segments"):
        code = inspect.getsource(getattr(UMBPStateCodec, name))
        assert "fused_unpack_chunk_major" not in code
        assert "fused_pack_chunk_major" not in code
        assert ".item()" not in code and "synchronize" not in code
