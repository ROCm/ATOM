# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Buffers that a failed Mooncake transfer may still read or write are not used again."""

from __future__ import annotations

import contextlib
import ctypes
import sys
import types
from functools import partial

import pytest
import torch
from atomrl.transfer import eagle_mooncake_store
from atomrl.transfer.eagle_mooncake_store import (
    MAX_RETIRED_BUFFERS,
    EagleMooncakeStore,
    GPUReceiveBuffer,
    GPUSendBuffer,
)
from atomrl.transfer.mooncake_config import MooncakeConfig

TRANSFER_FAIL = -800
NO_AVAILABLE_HANDLE = -200
OBJECT_NOT_FOUND = -704
INVALID_PARAMS = -600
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
        self.reads = []  # where each `batch_get_into` read to
        self.given = []  # the bytes each failed put was given
        self.sent = []  # the bytes its late read found

    def setup(self, **_settings):
        return 0

    def register_buffer(self, ptr, size):
        self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr):
        del self.registered[ptr]
        return 0

    def _check_registered(self, ptr, size):
        assert any(p <= ptr and ptr + size <= p + n for p, n in self.registered.items())

    def _fail(self, keys, transfers):
        self.late.extend(transfers)
        code = self.failures.pop(0)
        if code is RAISES:
            raise RuntimeError("no answer")
        return [code] * len(keys)

    @property
    def full_size_buffers(self):
        """All but the host receive buffers, which have the size of a row."""
        return {ptr for ptr, size in self.registered.items() if size == BUFFER_BYTES}

    @property
    def direct_gets(self):
        return sum(ptr in self.full_size_buffers for ptr in self.reads)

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

    def get_size(self, key):
        return len(self.objects[key]) if key in self.objects else OBJECT_NOT_FOUND

    def batch_get_into(self, keys, ptrs, sizes):
        self.reads.append(ptrs[0])
        results, writes = [], []
        for key, ptr, size in zip(keys, ptrs, sizes):
            row = self.objects.get(key)
            if row is None or len(row) > size:
                results.append(OBJECT_NOT_FOUND if row is None else INVALID_PARAMS)
                continue
            results.append(len(row))
            writes.append(partial(self._write, ptr, row))
        if self.failures:
            return self._fail(keys, writes)
        for write in writes:
            write()
        return results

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


def _row(seed: int, length: int = LENGTH) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.full((length, HIDDEN), seed, dtype=torch.bfloat16),
        "input_ids": torch.arange(seed, seed + length, dtype=torch.int64),
    }


def _put(store, seed, length=LENGTH):
    store.put(f"row{seed}", **_row(seed, length))
    store.flush()


def _get(store, seed, length=LENGTH):
    shapes = {"hidden_states": (length, HIDDEN), "input_ids": (length,)}
    return store.get(
        f"row{seed}", shapes, {"hidden_states": torch.bfloat16}, torch.device("cpu")
    )


def _assert_is_row(output, seed, length=LENGTH):
    assert torch.equal(output.hidden_states, _row(seed, length)["hidden_states"])
    assert torch.equal(output.input_ids, _row(seed, length)["input_ids"])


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
    binding = types.ModuleType("mooncake.store")
    binding.MooncakeDistributedStore = _MooncakeStore
    monkeypatch.setitem(sys.modules, "mooncake", types.ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", binding)
    stores = []

    def make(*, gpu_direct: bool, replicate_config=None):
        store = EagleMooncakeStore(
            MooncakeConfig(host_buffer_size=BUFFER_BYTES, async_put_pool_size=2)
        )
        monkeypatch.setattr(
            store,
            "_build_replicate_config",
            lambda: setattr(store, "_replicate_config", replicate_config),
        )
        store.setup()
        if gpu_direct:
            buffers = [
                GPUReceiveBuffer(BUFFER_BYTES, device="cpu"),
                GPUSendBuffer(BUFFER_BYTES, device="cpu"),
            ]
            for buffer in buffers:
                buffer.initialize()
            store._gpu_receive_buffer, store._gpu_send_buffer = buffers
            for buffer in buffers:
                assert store._register_buffer(buffer.ptr, buffer.size)
            store._gpu_direct_available = True
        else:
            store._copy_stream = types.SimpleNamespace(
                wait_event=lambda _event: None, device=torch.device("cpu")
            )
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
    build, sleeps, caplog, gpu_direct, failures, error, delays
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
    # The object that gets its owner memory next has no such protection.
    assert caplog.text.count("may read wrong") == len(failures)

    for seed in range(2, 6):  # every buffer there is, twice
        _put(store, seed)
    mooncake.run_late_transfers()
    assert mooncake.sent == mooncake.given != []
    for seed in range(2, 6):
        _assert_is_row(_get(store, seed), seed)


def test_a_put_that_left_nothing_keeps_its_buffer(build, caplog, gpu_direct):
    store = build(gpu_direct=gpu_direct)
    buffers = store._store.full_size_buffers
    store._store.failures = [NO_AVAILABLE_HANDLE]
    for seed in range(1, 6):
        _put(store, seed)
        _assert_is_row(_get(store, seed), seed)
    assert store._store.full_size_buffers == buffers
    assert "may read wrong" not in caplog.text


def test_puts_go_on_however_many_buffers_are_retired(build, gpu_direct):
    """Past the bound the buffer retired first is used again, so the ones of the
    latest failures still rest."""
    store = build(gpu_direct=gpu_direct)
    mooncake = store._store
    num_buffers = len(mooncake.full_size_buffers)
    num_failures = 3 * MAX_RETIRED_BUFFERS
    for seed in range(num_failures):
        mooncake.failures = [TRANSFER_FAIL]
        _put(store, seed)
        _assert_is_row(_get(store, seed), seed)
    assert len(mooncake.full_size_buffers) == num_buffers + MAX_RETIRED_BUFFERS

    # Puts that succeed stay in the buffer they were given, and rotate no further.
    for seed in range(2 * MAX_RETIRED_BUFFERS):
        _put(store, seed)
    mooncake.run_late_transfers()
    latest = MAX_RETIRED_BUFFERS * len(mooncake.given) // num_failures
    assert mooncake.sent[-latest:] == mooncake.given[-latest:]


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


def test_a_get_that_left_nothing_keeps_the_gpu_buffer(build):
    store = build(gpu_direct=True)
    buffers = store._store.full_size_buffers
    _put(store, 1)
    store._store.failures = [OBJECT_NOT_FOUND]
    for _ in range(2):
        _assert_is_row(_get(store, 1), 1)
    assert store._store.direct_gets == 2
    assert store._store.full_size_buffers == buffers


def test_a_new_gpu_buffer_waits_for_the_work_queued_on_its_memory(build, monkeypatch):
    waited_for = []
    monkeypatch.setattr(
        eagle_mooncake_store, "_wait_for_queued_work", waited_for.append
    )
    store = build(gpu_direct=True)
    store._store.failures = [TRANSFER_FAIL]
    _put(store, 1)
    _put(store, 2)
    store._store.failures = [TRANSFER_FAIL]
    for _ in range(2):
        _assert_is_row(_get(store, 1), 1)
    assert waited_for == [torch.device("cpu")] * 2


def test_gpu_direct_gets_go_on_however_many_buffers_are_retired(build):
    store = build(gpu_direct=True)
    mooncake = store._store
    num_buffers = len(mooncake.full_size_buffers)
    _put(store, 1)
    num_failures = 3 * MAX_RETIRED_BUFFERS
    for _ in range(num_failures):
        mooncake.failures = [TRANSFER_FAIL]
        _assert_is_row(_get(store, 1), 1)
    _assert_is_row(_get(store, 1), 1)
    assert mooncake.direct_gets == num_failures + 1
    assert len(mooncake.full_size_buffers) == num_buffers + MAX_RETIRED_BUFFERS


@pytest.fixture(params=["allocate", "register"])
def out_of_memory(request):
    """Makes a store unable to get another buffer, for a patch's lifetime."""

    def refuse(*_args):
        raise RuntimeError("out of memory")

    def apply(patch, store):
        if request.param == "allocate":
            patch.setattr(eagle_mooncake_store, "_new_like", refuse)
            patch.setattr(eagle_mooncake_store, "HostReceiveBuffer", refuse)
        else:
            patch.setattr(store._store, "register_buffer", lambda *_: -1)

    return apply


def test_a_put_without_memory_for_a_new_buffer_goes_on_in_the_same(
    build, gpu_direct, monkeypatch, out_of_memory
):
    store = build(gpu_direct=gpu_direct)
    buffers = store._store.full_size_buffers
    out_of_memory(monkeypatch, store)
    for seed in range(4):
        store._store.failures = [TRANSFER_FAIL]
        _put(store, seed)
        _assert_is_row(_get(store, seed), seed)
    assert store._store.full_size_buffers == buffers


def test_a_get_without_memory_for_a_new_buffer_uses_host_memory(
    build, monkeypatch, out_of_memory
):
    store = build(gpu_direct=True)
    mooncake = store._store
    _put(store, 1)
    mooncake.failures = [TRANSFER_FAIL]
    _get(store, 1)
    with monkeypatch.context() as patch:
        out_of_memory(patch, store)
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
            [len(store._retired_buffers[GPUReceiveBuffer]), *(b.ptr for b in buffers)]
        ),
    )
    store.close()
    assert at_close[0] == 1 and all(at_close[1:])
    assert not store._retired_buffers and [b.ptr for b in buffers] == [0, 0]
    assert not store._free_receive_buffers and not store._registered_buffers


def test_a_gpu_direct_put_waits_for_the_copies_into_its_buffer(build, monkeypatch):
    """The copies run when the stream does, and the NIC does not wait for it."""
    store = build(gpu_direct=True)
    store._gpu_send_buffer.device = torch.device("cuda")
    queued = []
    copy = GPUSendBuffer.copy_from_tensor

    def queue_copy(buffer, tensor, offset=0):
        queued.append(partial(copy, buffer, tensor, offset))
        return tensor.numel() * tensor.element_size()

    def run_queued():
        while queued:
            queued.pop(0)()

    monkeypatch.setattr(GPUSendBuffer, "copy_from_tensor", queue_copy)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _device: types.SimpleNamespace(synchronize=run_queued),
    )
    for seed in (1, 2):
        _put(store, seed)
        _assert_is_row(_get(store, seed), seed)


@pytest.fixture
def host_store(build):
    """A store that reads through host memory, as every trainer's does."""
    return build(gpu_direct=False)


def _after_next_read(monkeypatch, mooncake, action):
    """Runs ``action`` between the next read's end and the copy out of its buffer."""
    read = mooncake.batch_get_into

    def read_then_act(*args):
        monkeypatch.setattr(mooncake, "batch_get_into", read)
        results = read(*args)
        action()
        return results

    monkeypatch.setattr(mooncake, "batch_get_into", read_then_act)


@pytest.mark.parametrize("code", [TRANSFER_FAIL, RAISES])
@pytest.mark.parametrize("next_length", [LENGTH, 4 * LENGTH])
def test_a_late_write_of_a_failed_host_read_never_reaches_the_next_row(
    host_store, monkeypatch, code, next_length
):
    mooncake = host_store._store
    _put(host_store, 1)
    _put(host_store, 2, next_length)
    mooncake.failures = [code]
    if code is RAISES:
        with pytest.raises(RuntimeError, match="no answer"):
            _get(host_store, 1)
    else:
        _assert_is_row(_get(host_store, 1), 1)  # read again
    assert mooncake.late
    _after_next_read(monkeypatch, mooncake, mooncake.run_late_transfers)
    _assert_is_row(_get(host_store, 2, next_length), 2, next_length)
    assert not mooncake.late


def test_host_reads_go_on_however_many_buffers_are_retired(host_store):
    mooncake = host_store._store
    num_buffers = len(mooncake.registered)
    _put(host_store, 1)
    for _ in range(3 * MAX_RETIRED_BUFFERS):
        mooncake.failures = [TRANSFER_FAIL]
        _assert_is_row(_get(host_store, 1), 1)
    assert len(mooncake.registered) == num_buffers + MAX_RETIRED_BUFFERS + 1


def test_a_longer_row_past_the_bound_never_gets_a_retired_buffer_too_small_for_it(
    host_store,
):
    mooncake = host_store._store
    _put(host_store, 1)
    _put(host_store, 2, 4 * LENGTH)
    for _ in range(MAX_RETIRED_BUFFERS):
        mooncake.failures = [TRANSFER_FAIL]
        _assert_is_row(_get(host_store, 1), 1)
    mooncake.failures = [TRANSFER_FAIL]
    num_reads = len(mooncake.reads)
    _assert_is_row(_get(host_store, 2, 4 * LENGTH), 2, 4 * LENGTH)
    assert len(mooncake.reads) == num_reads + 1  # then through Mooncake's memory
    mooncake.run_late_transfers()


def test_a_row_put_while_the_reader_waits_is_read(host_store, monkeypatch, sleeps):
    def put_the_rest(seconds):
        sleeps.append(seconds)
        host_store._store.objects.update(ids)

    _put(host_store, 1)
    ids = {"row1_ids": host_store._store.objects.pop("row1_ids")}
    monkeypatch.setattr(eagle_mooncake_store.time, "sleep", put_the_rest)
    _assert_is_row(_get(host_store, 1), 1)
    assert sleeps == [host_store.config.get_retry_wait_seconds]
    assert len(host_store._store.reads) == 1  # none before all of it was there


def test_a_row_that_never_comes_is_given_up_after_the_limit(host_store, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(eagle_mooncake_store.time, "time", lambda: now[0])
    monkeypatch.setattr(
        eagle_mooncake_store.time, "sleep", lambda _s: now.__setitem__(0, now[0] + 25.0)
    )
    host_store.config.get_retry_max_wait_seconds = 60.0
    _put(host_store, 1)
    del host_store._store.objects["row1_ids"]
    with pytest.raises(
        RuntimeError, match=r"^Mooncake get timed out for: row1_ids \(75\.0s\)$"
    ):
        _get(host_store, 1)


@pytest.mark.parametrize("change", ["evicted", "longer"])
def test_an_object_that_changed_after_its_size_was_asked_is_asked_for_again(
    host_store, monkeypatch, sleeps, change
):
    mooncake = host_store._store
    _put(host_store, 1)
    ids = mooncake.objects["row1_ids"]
    get_size = mooncake.get_size

    def change_after(key):
        size = get_size(key)
        if key == "row1_ids" and not sleeps:
            if change == "evicted":
                del mooncake.objects[key]
            else:
                mooncake.objects[key] = ids * 9
        return size

    def put_back(seconds):
        sleeps.append(seconds)
        mooncake.objects["row1_ids"] = ids

    monkeypatch.setattr(mooncake, "get_size", change_after)
    monkeypatch.setattr(eagle_mooncake_store.time, "sleep", put_back)
    _assert_is_row(_get(host_store, 1), 1)
    assert len(sleeps) == 1 and len(mooncake.reads) == 2


@pytest.mark.parametrize("verify", [True, False])
def test_a_longer_object_is_refused_at_once_or_read_from_its_start(
    host_store, sleeps, verify
):
    host_store.verify_object_sizes = verify
    _put(host_store, 1, 2 * LENGTH)
    if verify:
        with pytest.raises(RuntimeError, match="row1_hs holds 128 bytes.* needs 64"):
            _get(host_store, 1)
    else:
        _assert_is_row(_get(host_store, 1), 1)
    assert sleeps == []


def test_a_shorter_object_is_not_read_past_the_buffer(host_store):
    _put(host_store, 1, 1)
    output = _get(host_store, 1, 100 * LENGTH)
    assert output.input_ids[0] == 1
    (buffer,) = host_store._free_receive_buffers
    assert buffer.size >= 100 * LENGTH * (2 * HIDDEN + 8)

    host_store.verify_object_sizes = True
    with pytest.raises(RuntimeError, match="row1_hs holds 8 bytes"):
        _get(host_store, 1)


def test_two_gets_at_once_do_not_share_a_buffer(host_store, monkeypatch):
    mooncake = host_store._store
    num_buffers = len(mooncake.registered)
    for seed in (1, 2):
        _put(host_store, seed)
    during = []
    for _ in range(2):
        _after_next_read(
            monkeypatch, mooncake, lambda: during.append(_get(host_store, 2))
        )
        _assert_is_row(_get(host_store, 1), 1)
        _assert_is_row(during.pop(), 2)
    assert len(mooncake.registered) == num_buffers + 2


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("other", ["failed", "too-small"])
def test_a_get_takes_the_free_buffer_it_can_use_as_it_is(host_store, other, order):
    mooncake = host_store._store
    _put(host_store, 1)
    good = host_store._take_receive_buffer(BUFFER_BYTES)
    bad = host_store._take_receive_buffer(1 if other == "too-small" else BUFFER_BYTES)
    if other == "failed":
        host_store._failed_transfers.buffer_ptrs.add(bad.ptr)
    host_store._free_receive_buffers = [good, bad][::order]
    registered = dict(mooncake.registered)
    _assert_is_row(_get(host_store, 1), 1)
    assert mooncake.reads == [good.ptr]
    assert mooncake.registered == registered


def test_a_receive_buffer_grows_with_the_rows(host_store):
    mooncake = host_store._store
    num_buffers = len(mooncake.registered)
    for seed, length in enumerate((1, 8, 64, 8)):
        _put(host_store, seed, length)
        _assert_is_row(_get(host_store, seed, length), seed, length)
        assert len(mooncake.registered) == num_buffers + 1
        # Its memory may come back with the next buffer, to be registered again.
        assert host_store._registered_buffers == mooncake.registered


def test_rows_that_get_longer_bit_by_bit_register_few_buffers(host_store, monkeypatch):
    mooncake = host_store._store
    lengths = range(8, 65)
    for length in lengths:
        _put(host_store, length, length)
    registrations = []
    register = mooncake.register_buffer
    monkeypatch.setattr(
        mooncake,
        "register_buffer",
        lambda *args: registrations.append(args) or register(*args),
    )
    for length in lengths:
        _assert_is_row(_get(host_store, length, length), length, length)
    assert len(registrations) <= 5  # the first, and one each time the size doubles


def test_a_receive_buffer_is_not_pinned_through_the_gpu_runtime(
    host_store, monkeypatch
):
    pinned = []
    empty = torch.empty
    _put(host_store, 1)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, pin_memory=False, **kw: pinned.append(pin_memory)
        or empty(*args, **kw),
    )
    host_store._store.failures = [TRANSFER_FAIL]
    _assert_is_row(_get(host_store, 1), 1)
    assert pinned == [False, False]


def test_a_get_without_memory_for_a_receive_buffer_uses_mooncakes(
    host_store, monkeypatch, caplog, out_of_memory
):
    mooncake = host_store._store
    _put(host_store, 1)
    with monkeypatch.context() as patch:
        out_of_memory(patch, host_store)
        for _ in range(2):
            _assert_is_row(_get(host_store, 1), 1)
    assert mooncake.reads == []
    assert caplog.text.count("the store has no buffer of its own for the read") == 1

    mooncake.failures = [RAISES]
    with pytest.raises(RuntimeError, match="no answer"):
        _get(host_store, 1)
    (failed,) = host_store._free_receive_buffers
    with monkeypatch.context() as patch:
        out_of_memory(patch, host_store)
        _assert_is_row(_get(host_store, 1), 1)
    assert len(mooncake.reads) == 1
    _assert_is_row(_get(host_store, 1), 1)
    # Its memory was held all along: the read that failed may still write it.
    assert list(host_store._retired_buffers[type(failed)]) == [failed]
