# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Buffers that a failed Mooncake transfer may still read or write are not used again."""

from __future__ import annotations

import contextlib
import ctypes
import types
from functools import partial

import pytest
import torch
from atomrl.transfer import eagle_mooncake_store
from atomrl.transfer.eagle_mooncake_store import (
    MAX_RETIRED_BUFFERS,
    AsyncPutManager,
    EagleMooncakeStore,
    GPUReceiveBuffer,
    GPUSendBuffer,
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


class _MooncakeStore:
    """``MooncakeDistributedStore`` over host memory. ``failures`` holds the code of
    every key of a call, call by call; past them it works. What a failed call left
    posted runs in ``run_late_transfers``."""

    def __init__(self):
        self.failures = []
        self.late = []
        self.registered = {}
        self.objects = {}
        self.put_configs = []
        self.direct_gets = 0
        self.given = []  # the bytes each failed put was given
        self.sent = []  # the bytes its late read found

    def register_buffer(self, ptr, size):
        self.registered[ptr] = size
        return 0

    def _check_registered(self, ptr, size):
        assert any(p <= ptr and ptr + size <= p + n for p, n in self.registered.items())

    def _fail(self, keys, transfers):
        self.late.extend(transfers)
        code = self.failures.pop(0)
        if code is RAISES:
            raise RuntimeError("no answer")
        return [code] * len(keys)

    def run_late_transfers(self):
        while self.late:
            self.late.pop(0)()

    def _send(self, ptr, size):
        self._check_registered(ptr, size)
        self.sent.append(ctypes.string_at(ptr, size))

    def _write(self, ptr, row):
        self._check_registered(ptr, len(row))
        ctypes.memmove(ptr, row, len(row))

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        self.put_configs.append(config)
        rows = [ctypes.string_at(p, n) for p, n in zip(ptrs, sizes)]
        for ptr, size in zip(ptrs, sizes):
            self._check_registered(ptr, size)
        if self.failures:
            self.given.extend(rows)
            return self._fail(
                keys, [partial(self._send, p, n) for p, n in zip(ptrs, sizes)]
            )
        self.objects.update(zip(keys, rows))
        return [0] * len(keys)

    def batch_get_into(self, keys, ptrs, sizes):
        self.direct_gets += 1
        rows = [self.objects[key] for key in keys]
        writes = [partial(self._write, p, row) for p, row in zip(ptrs, rows)]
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


def _put(store, seed):
    store.put(f"row{seed}", **_row(seed))
    store.flush()


def _get(store, seed):
    shapes = {"hidden_states": (LENGTH, HIDDEN), "input_ids": (LENGTH,)}
    return store.get(
        f"row{seed}", shapes, {"hidden_states": torch.bfloat16}, torch.device("cpu")
    )


def _assert_is_row(output, seed):
    assert torch.equal(output.hidden_states, _row(seed)["hidden_states"])
    assert torch.equal(output.input_ids, _row(seed)["input_ids"])


@pytest.fixture
def sleeps(monkeypatch):
    """What the store slept, in place of sleeping."""
    slept = []
    monkeypatch.setattr(eagle_mooncake_store.time, "sleep", slept.append)
    return slept


@pytest.fixture
def build(monkeypatch, sleeps):
    """Makes a store over `_MooncakeStore`, its buffers in plain host memory."""
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *args, pin_memory=False, **kw: empty(*args, **kw)
    )
    event = types.SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "stream", contextlib.nullcontext)
    stores = []

    def make(*, gpu_direct: bool, protocol: str = "rdma", replicate_config=None):
        store = EagleMooncakeStore(MooncakeConfig(protocol=protocol))
        store._store = _MooncakeStore()
        store._replicate_config = replicate_config
        if gpu_direct:
            buffers = [
                GPUReceiveBuffer(BUFFER_BYTES, device="cpu"),
                GPUSendBuffer(BUFFER_BYTES, device="cpu"),
            ]
            for buffer in buffers:
                buffer.initialize()
            store._gpu_receive_buffer, store._gpu_send_buffer = buffers
            store._gpu_direct_available = True
        else:
            store._copy_stream = types.SimpleNamespace(
                wait_event=lambda _event: None, device=torch.device("cpu")
            )
            store._host_buffer_pool = HostBufferPool(BUFFER_BYTES, pool_size=2)
            store._host_buffer_pool.initialize()
            buffers = store._host_buffer_pool._buffers
            store._async_put_manager = AsyncPutManager(
                store=store._store,
                failed_transfers=store._failed_transfers,
                replicate_config=replicate_config,
            )
        for buffer in buffers:
            assert store._register_buffer(buffer.ptr, buffer.size)
        # Mark it set up: there is no Mooncake to connect to here.
        store._initialized = True
        store._init_event.set()
        stores.append(store)
        return store

    yield make
    for store in stores:
        store.close()


@pytest.fixture(params=[True, False], ids=["gpu_direct", "host_pool"])
def gpu_direct(request):
    return request.param


@pytest.mark.parametrize(
    ("failures", "error", "delays"),
    [
        ([TRANSFER_FAIL], None, [0.5]),
        ([RAISES], "no answer", []),
        (
            [TRANSFER_FAIL] * 3,
            r"batch_put_from failed after 3 attempts: .*code=-800",
            [0.5, 1.0],
        ),
    ],
    ids=["once", "raises", "every_attempt"],
)
def test_a_late_read_of_a_failed_put_never_sends_another_row(
    build, sleeps, gpu_direct, failures, error, delays
):
    store = build(gpu_direct=gpu_direct)
    mooncake = store._store
    mooncake.failures = list(failures)
    if error is None:
        _put(store, 1)
        _assert_is_row(_get(store, 1), 1)
    else:
        with pytest.raises(RuntimeError, match=error):
            _put(store, 1)
    assert sleeps == delays

    for seed in range(2, 6):  # every buffer there is, twice
        _put(store, seed)
    mooncake.run_late_transfers()
    assert mooncake.sent == mooncake.given != []
    for seed in range(2, 6):
        _assert_is_row(_get(store, seed), seed)


@pytest.mark.parametrize(
    ("protocol", "code"),
    [("rdma", NO_AVAILABLE_HANDLE), ("tcp", TRANSFER_FAIL), ("tcp", RAISES)],
)
def test_a_put_that_left_nothing_keeps_its_buffer(build, gpu_direct, protocol, code):
    store = build(gpu_direct=gpu_direct, protocol=protocol)
    registered = dict(store._store.registered)
    store._store.failures = [code]
    with pytest.raises(RuntimeError) if code is RAISES else contextlib.nullcontext():
        _put(store, 1)
    for seed in range(2, 6):
        _put(store, seed)
        _assert_is_row(_get(store, seed), seed)
    assert store._store.registered == registered


def test_a_store_retires_only_so_many_send_buffers(build, gpu_direct):
    store = build(gpu_direct=gpu_direct)
    mooncake = store._store
    num_buffers = len(mooncake.registered)
    # The last buffers of all: they get no replacement.
    num_failures = MAX_RETIRED_BUFFERS + (1 if gpu_direct else 2)
    for seed in range(num_failures):
        mooncake.failures = [TRANSFER_FAIL]
        _put(store, seed)
    assert len(mooncake.registered) == num_buffers + MAX_RETIRED_BUFFERS

    for _ in range(2):
        with pytest.raises(RuntimeError, match="may still use this buffer"):
            _put(store, 99)
    mooncake.run_late_transfers()
    assert mooncake.sent == mooncake.given


def test_a_failed_warmup_retires_its_buffer(build):
    store = build(gpu_direct=False)
    mooncake = store._store
    mooncake.failures = [TRANSFER_FAIL]
    store.warmup_rdma()
    for seed in range(4):
        _put(store, seed)
    mooncake.run_late_transfers()
    assert mooncake.sent == mooncake.given != []


def test_every_attempt_of_a_put_gets_the_replicate_config(build, gpu_direct):
    config = object()
    store = build(gpu_direct=gpu_direct, replicate_config=config)
    store._store.failures = [TRANSFER_FAIL, NO_AVAILABLE_HANDLE]
    _put(store, 1)
    assert store._store.put_configs == [config] * 3


def test_a_tcp_put_that_outlasted_mooncakes_wait_retires_its_buffer(
    build, gpu_direct, monkeypatch
):
    """It fails with its socket still open."""
    monkeypatch.setattr(eagle_mooncake_store, "_MOONCAKE_WAIT_S", 0.0)
    store = build(gpu_direct=gpu_direct, protocol="tcp")
    mooncake = store._store
    mooncake.failures = [TRANSFER_FAIL]
    for seed in range(1, 6):
        _put(store, seed)
    mooncake.run_late_transfers()
    assert mooncake.sent == mooncake.given != []


@pytest.mark.parametrize("code", [TRANSFER_FAIL, RAISES])
def test_a_late_write_of_a_failed_get_never_reaches_the_next_row(build, code):
    store = build(gpu_direct=True)
    mooncake = store._store
    _put(store, 1)
    _put(store, 2)
    mooncake.failures = [code]
    _assert_is_row(_get(store, 1), 1)  # through host memory
    second = _get(store, 2)
    assert mooncake.direct_gets == 2
    mooncake.run_late_transfers()
    _assert_is_row(second, 2)


@pytest.mark.parametrize(
    ("protocol", "code"),
    [("rdma", OBJECT_NOT_FOUND), ("tcp", TRANSFER_FAIL), ("tcp", RAISES)],
)
def test_a_get_that_left_nothing_keeps_the_gpu_buffer(build, protocol, code):
    store = build(gpu_direct=True, protocol=protocol)
    registered = dict(store._store.registered)
    _put(store, 1)
    store._store.failures = [code]
    for _ in range(2):
        _assert_is_row(_get(store, 1), 1)
    assert store._store.direct_gets == 2
    assert store._store.registered == registered


def test_gets_stay_on_host_memory_once_enough_buffers_are_retired(build):
    store = build(gpu_direct=True)
    mooncake = store._store
    _put(store, 1)
    mooncake.failures = [TRANSFER_FAIL] * (MAX_RETIRED_BUFFERS + 1)
    for _ in range(MAX_RETIRED_BUFFERS + 3):
        _assert_is_row(_get(store, 1), 1)
    assert mooncake.direct_gets == MAX_RETIRED_BUFFERS + 1


def test_a_get_without_memory_for_a_new_buffer_uses_host_memory(build, monkeypatch):
    store = build(gpu_direct=True)
    mooncake = store._store
    _put(store, 1)
    mooncake.failures = [TRANSFER_FAIL]
    _get(store, 1)
    with monkeypatch.context() as patch:
        patch.setattr(mooncake, "register_buffer", lambda *_: -1)
        _assert_is_row(_get(store, 1), 1)
    assert mooncake.direct_gets == 1
    _assert_is_row(_get(store, 1), 1)
    assert mooncake.direct_gets == 2


def test_the_client_closes_before_its_buffers_are_freed(build, monkeypatch):
    store = build(gpu_direct=True)
    _put(store, 1)
    store._store.failures = [TRANSFER_FAIL]
    _get(store, 1)
    _get(store, 1)
    buffers = [store._gpu_receive_buffer, store._gpu_send_buffer]
    at_close = []
    monkeypatch.setattr(
        store._store,
        "close",
        lambda: at_close.extend(
            [len(store._retired_buffers), *(b.ptr for b in buffers)]
        ),
    )
    store.close()
    assert at_close[0] == 1 and all(at_close[1:])
    assert store._retired_buffers == [] and [b.ptr for b in buffers] == [0, 0]
