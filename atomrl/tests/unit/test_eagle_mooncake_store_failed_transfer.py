# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Buffers of Mooncake calls that failed with their transfer still under way."""

from __future__ import annotations

import contextlib
import ctypes
import types

import pytest
import torch
from atomrl.transfer import eagle_mooncake_store
from atomrl.transfer.eagle_mooncake_store import (
    AsyncPutManager,
    EagleMooncakeStore,
    GPUReceiveBuffer,
    GPUSendBuffer,
    HostBuffer,
    HostBufferPool,
)
from atomrl.transfer.mooncake_config import MooncakeConfig

TRANSFER_FAIL = -800
NO_AVAILABLE_HANDLE = -200
OBJECT_NOT_FOUND = -704
RAISES = None
HIDDEN = 4
LENGTH = 8
BUFFER_BYTES = 4096
# When the NIC gets to what a failed call left posted.
LATE_S = 59.0


class _Clock:
    """The ``time`` module, moved on by Store calls and sleeps alone. ``late``
    holds, per transfer left behind, when it runs and what it does."""

    def __init__(self):
        self.now = 1000.0
        self.late = []

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds
        for due, transfer in self.late:
            if due <= self.now:
                transfer()
        self.late = [entry for entry in self.late if entry[0] > self.now]


class _MooncakeStore:
    """``MooncakeDistributedStore`` over host memory. ``failures`` holds, per
    call, the code of every key and how long the call takes; past them it works."""

    def __init__(self, clock):
        self.clock = clock
        self.failures = []
        self.objects = {}
        self.puts = 0
        self.direct_gets = 0
        self.given = []  # the bytes each failed put was given
        self.sent = []  # the bytes its late read found

    def _fail(self, keys, transfers):
        code, seconds = self.failures.pop(0)
        self.clock.sleep(seconds)
        due = self.clock.now + LATE_S
        self.clock.late.extend((due, transfer) for transfer in transfers)
        if code is RAISES:
            raise RuntimeError("no answer")
        return [code] * len(keys)

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        self.puts += 1
        rows = [ctypes.string_at(p, n) for p, n in zip(ptrs, sizes)]
        if self.failures:
            self.given.extend(rows)
            return self._fail(
                keys,
                [
                    lambda p=p, n=n: self.sent.append(ctypes.string_at(p, n))
                    for p, n in zip(ptrs, sizes)
                ],
            )
        self.objects.update(zip(keys, rows))
        return [0] * len(keys)

    def batch_get_into(self, keys, ptrs, sizes):
        self.direct_gets += 1
        rows = [self.objects[key] for key in keys]
        writes = [
            lambda p=p, row=row: ctypes.memmove(p, row, len(row))
            for p, row in zip(ptrs, rows)
        ]
        if self.failures:
            return self._fail(keys, writes)
        for write in writes:
            write()
        return [len(row) for row in rows]

    def batch_get_buffer(self, keys):
        memory = [ctypes.create_string_buffer(self.objects[k]) for k in keys]
        return [
            types.SimpleNamespace(ptr=lambda m=m: ctypes.addressof(m)) for m in memory
        ]

    def batch_remove(self, keys, force=False):
        for key in keys:
            self.objects.pop(key, None)
        return [0] * len(keys)

    def close(self):
        pass


def _row(seed: int) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.full((LENGTH, HIDDEN), seed, dtype=torch.bfloat16),
        "input_ids": torch.arange(seed, seed + LENGTH, dtype=torch.int64),
    }


def _put(store, key, seed):
    store.put(key, **_row(seed))
    store.flush()


def _get(store, key):
    shapes = {"hidden_states": (LENGTH, HIDDEN), "input_ids": (LENGTH,)}
    return store.get(
        key, shapes, {"hidden_states": torch.bfloat16}, torch.device("cpu")
    )


def _assert_is_row(output, seed):
    assert torch.equal(output.hidden_states, _row(seed)["hidden_states"])
    assert torch.equal(output.input_ids, _row(seed)["input_ids"])


def _build(monkeypatch, *, gpu_direct: bool, protocol: str = "rdma"):
    """A store over `_MooncakeStore`, its buffers in plain host memory."""
    clock = _Clock()
    monkeypatch.setattr(eagle_mooncake_store, "time", clock)
    store = EagleMooncakeStore(MooncakeConfig(protocol=protocol))
    store._store = _MooncakeStore(clock)
    if gpu_direct:
        store._gpu_receive_buffer = GPUReceiveBuffer(BUFFER_BYTES, device="cpu")
        store._gpu_send_buffer = GPUSendBuffer(BUFFER_BYTES, device="cpu")
        store._gpu_receive_buffer.initialize()
        store._gpu_send_buffer.initialize()
        store._gpu_direct_available = True
    else:
        event = types.SimpleNamespace(record=lambda: None, synchronize=lambda: None)
        monkeypatch.setattr(torch.cuda, "Event", lambda: event)
        monkeypatch.setattr(torch.cuda, "stream", contextlib.nullcontext)
        store._copy_stream = types.SimpleNamespace(
            wait_event=lambda _event: None, device=torch.device("cpu")
        )
        buffer = HostBuffer.__new__(HostBuffer)
        buffer.size = BUFFER_BYTES
        buffer._tensor = torch.empty(BUFFER_BYTES, dtype=torch.uint8)
        buffer._ptr = buffer._tensor.data_ptr()
        store._host_buffer_pool = HostBufferPool(BUFFER_BYTES, pool_size=1)
        store._host_buffer_pool._buffers.append(buffer)
        store._async_put_manager = AsyncPutManager(store._store, protocol=protocol)
    # Mark it set up: there is no Mooncake to connect to here.
    store._initialized = True
    store._init_event.set()
    return store


@pytest.fixture(params=[True, False], ids=["gpu_direct", "host_pool"])
def gpu_direct(request):
    return request.param


@pytest.mark.parametrize(
    ("protocol", "failures", "error"),
    [
        ("rdma", [(TRANSFER_FAIL, 0.1)], None),
        ("tcp", [(TRANSFER_FAIL, 30.0)], None),
        ("rdma", [(RAISES, 0.1)], "no answer"),
        # An owner that is gone: the error of today, and the last attempt counts.
        ("rdma", [(TRANSFER_FAIL, 0.1)] * 3, r"failed after 3 attempts: .*code=-800"),
    ],
    ids=["rdma", "tcp_stall", "raises", "dead_owner"],
)
def test_a_late_read_of_a_failed_put_never_sends_another_row(
    monkeypatch, gpu_direct, protocol, failures, error
):
    store = _build(monkeypatch, gpu_direct=gpu_direct, protocol=protocol)
    mooncake = store._store
    mooncake.failures = list(failures)
    with (
        pytest.raises(RuntimeError, match=error) if error else contextlib.nullcontext()
    ):
        _put(store, "first", 1)
    assert mooncake.puts == len(failures) + (error is None)

    _put(store, "second", 2)
    mooncake.clock.sleep(LATE_S)
    assert mooncake.sent == mooncake.given != []
    _assert_is_row(_get(store, "second"), 2)
    if error is None:
        _assert_is_row(_get(store, "first"), 1)
    store.close()


@pytest.mark.parametrize(
    ("protocol", "code"), [("rdma", NO_AVAILABLE_HANDLE), ("tcp", TRANSFER_FAIL)]
)
def test_a_put_that_left_nothing_is_tried_again_as_soon_as_before(
    monkeypatch, gpu_direct, protocol, code
):
    store = _build(monkeypatch, gpu_direct=gpu_direct, protocol=protocol)
    clock = store._store.clock
    store._store.failures = [(code, 0.0)] * 2
    started = clock.now
    _put(store, "first", 1)
    assert clock.now - started == 0.5 + 1.0
    _assert_is_row(_get(store, "first"), 1)
    store.close()


def test_a_failed_warmup_holds_its_buffer_too(monkeypatch):
    store = _build(monkeypatch, gpu_direct=False)
    mooncake = store._store
    mooncake.failures = [(TRANSFER_FAIL, 0.1)]
    store.warmup_rdma()
    _put(store, "first", 1)
    mooncake.clock.sleep(LATE_S)
    assert mooncake.sent == mooncake.given != []
    store.close()


@pytest.mark.parametrize("code", [TRANSFER_FAIL, RAISES])
def test_a_late_write_of_a_failed_get_never_reaches_the_next_row(monkeypatch, code):
    store = _build(monkeypatch, gpu_direct=True)
    mooncake = store._store
    _put(store, "first", 1)
    _put(store, "second", 2)
    mooncake.failures = [(code, 0.1)]
    _assert_is_row(_get(store, "first"), 1)  # through host memory
    second = _get(store, "second")
    mooncake.clock.sleep(LATE_S)
    _assert_is_row(second, 2)
    assert mooncake.direct_gets == 1

    mooncake.clock.sleep(1.0)
    _assert_is_row(_get(store, "second"), 2)
    assert mooncake.direct_gets == 2
    store.close()


def test_a_get_that_left_nothing_keeps_the_gpu_buffer_in_use(monkeypatch):
    store = _build(monkeypatch, gpu_direct=True)
    _put(store, "first", 1)
    store._store.failures = [(OBJECT_NOT_FOUND, 0.1)]
    for _ in range(2):
        _assert_is_row(_get(store, "first"), 1)
    assert store._store.direct_gets == 2
    store.close()


def test_the_client_closes_before_its_buffers_are_freed(monkeypatch):
    store = _build(monkeypatch, gpu_direct=True)
    buffer = store._gpu_receive_buffer
    at_close = []
    monkeypatch.setattr(store._store, "close", lambda: at_close.append(buffer.ptr))
    store.close()
    assert at_close[0] != 0
    assert buffer.ptr == 0
