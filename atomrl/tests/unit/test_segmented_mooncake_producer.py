# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import threading

import pytest
from atomrl.transfer.eagle_mooncake_store import (
    SegmentedEagleMooncakeStore,
    build_teacher_store,
)
from atomrl.transfer.mooncake_config import MooncakeConfig


def _put_failure(key: str, *codes: int) -> str:
    """What the store raises once it gives up on a put, one code per key."""
    suffixes = ("_hs", "_ids", "_tgt", "_lhs")
    detail = ", ".join(
        f"{key}{suffix} (code={code})" for suffix, code in zip(suffixes, codes)
    )
    return f"batch_put_from failed after 3 attempts: {detail}"


class FakeStore:
    def __init__(
        self, config: MooncakeConfig, *, full: bool = False, codes: tuple = ()
    ):
        self.config = config
        self.full = full
        # Mooncake result codes every put fails with; none lets a put through.
        self.codes = codes
        self.setup_device = object()
        self.put_keys: list[str] = []
        self.flushes = 0
        self.removed: list[str] = []
        self.closed = False

    def setup(self, device=None):
        self.setup_device = device

    def put(self, key, *args, **kwargs):
        if self.full:
            # Mooncake's NO_AVAILABLE_HANDLE, for each object of the row.
            raise RuntimeError(_put_failure(key, -200, -200))
        if self.codes:
            raise RuntimeError(_put_failure(key, *self.codes))
        self.put_keys.append(key)
        return {"key": key}

    def flush(self):
        self.flushes += 1

    def get(self, key, *args, **kwargs):
        return {"key": key}

    def remove_eagle3_tensors(self, key, *args, **kwargs):
        self.removed.append(key)

    def close(self):
        self.closed = True


def _make_pool(
    monkeypatch, *, size: int = 3, full_indices=(), codes=None, sleep=lambda _: None
):
    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE", str(size))
    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE", "2GB")
    monkeypatch.setenv("MOONCAKE_LOCAL_BUFFER_SIZE", "1GB")
    monkeypatch.setenv("MOONCAKE_DEVICE_NAME", "ionic_0,ionic_1")
    created: list[FakeStore] = []

    def factory(config):
        index = len(created)
        store = FakeStore(
            config, full=index in full_indices, codes=(codes or {}).get(index, ())
        )
        created.append(store)
        return store

    config = MooncakeConfig(device_name="unused", host_buffer_size=4096)
    pool = SegmentedEagleMooncakeStore(
        config,
        _store_factory=factory,
        _sleep=sleep,
    )
    return pool, created


def test_teacher_store_is_a_producer_pool_over_the_dict_it_is_given(monkeypatch):
    """What ATOM's runner gets from the ``store_qualname`` a teacher worker
    passes: the pool, configured from the worker's dict."""
    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE", "3")

    store = build_teacher_store(
        {"local_hostname": "node-a", "metadata_server": "node-a:8080", "hidden_dim": 8}
    )

    assert type(store) is SegmentedEagleMooncakeStore
    assert store._pool_size == 3
    assert isinstance(store._base_config, MooncakeConfig)
    assert store._base_config.local_hostname == "node-a"
    assert store._base_config.metadata_server == "node-a:8080"
    assert store._base_config.hidden_dim == 8


def test_teacher_store_without_pool_settings_is_one_segment_of_the_config(
    monkeypatch,
):
    """A teacher on the trainer's node sets no pool: it keeps the one segment
    and the buffer its worker was given."""
    for name in (
        "ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE",
        "ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE",
        "MOONCAKE_LOCAL_BUFFER_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)

    store = build_teacher_store(
        {
            "global_segment_size": 16 * 1024**3,
            "local_buffer_size": 4 * 1024**3,
            "hidden_dim": 8,
        }
    )

    assert store._pool_size == 1
    assert store.config.global_segment_size == 16 * 1024**3
    assert store.config.local_buffer_size == 4 * 1024**3


def test_round_robin_distribution_and_store_configuration(monkeypatch):
    pool, stores = _make_pool(monkeypatch)

    for index in range(5):
        pool.put(f"key-{index}", object())

    assert [store.put_keys for store in stores] == [
        ["key-0", "key-3"],
        ["key-1", "key-4"],
        ["key-2"],
    ]
    assert [store.config.device_name for store in stores] == [
        "ionic_0",
        "ionic_1",
        "ionic_0",
    ]
    assert all(store.config.global_segment_size == 2 * 1024**3 for store in stores)
    assert all(store.config.local_buffer_size == 1024**3 for store in stores)
    assert all(store.config.async_put_pool_size == 1 for store in stores)


def test_full_store_fails_over_without_publishing_early(monkeypatch):
    pool, stores = _make_pool(monkeypatch, full_indices={0})

    result = pool.put("key", object())

    assert result == {"key": "key"}
    assert stores[0].put_keys == []
    assert stores[1].put_keys == ["key"]
    assert stores[1].flushes == 1


def test_get_remove_flush_and_close_cover_initialized_stores(monkeypatch):
    pool, stores = _make_pool(monkeypatch)
    pool.put("key-0", object())
    pool.put("key-1", object())

    assert pool.get("key-0") == {"key": "key-0"}
    pool.remove_eagle3_tensors("key-0")
    pool.flush()
    pool.close()
    pool.close()

    assert stores[0].removed == ["key-0"]
    assert [store.flushes for store in stores] == [2, 2]
    assert all(store.closed for store in stores)


def test_all_full_segments_use_bounded_backpressure(monkeypatch):
    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS", "0")
    pool, _ = _make_pool(monkeypatch, size=2, full_indices={0, 1})

    with pytest.raises(RuntimeError, match="remained full"):
        pool.put("key", object())


@pytest.mark.parametrize(
    "codes",
    [
        pytest.param((-900,), id="master unreachable"),
        pytest.param((-1, -1), id="internal error"),
        pytest.param((-200, -800), id="transfer failed beside a full segment"),
    ],
)
def test_a_put_that_failed_for_another_reason_is_raised_at_once(monkeypatch, codes):
    """Only a full segment is worth another segment, or waiting for room."""

    def no_waiting(_seconds):
        raise AssertionError("waited for room after a failure that is not capacity")

    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS", "10")
    pool, stores = _make_pool(monkeypatch, size=2, codes={0: codes}, sleep=no_waiting)

    with pytest.raises(RuntimeError, match=f"code={codes[0]}"):
        pool.put("key", object())

    # The second segment was never tried.
    assert len(stores) == 1


def test_a_row_partly_written_to_a_full_segment_fails_over(monkeypatch):
    """One object of the row fitted; the store reports only the one that did not."""
    pool, stores = _make_pool(monkeypatch, size=2, codes={0: (-200,)})

    assert pool.put("key", object()) == {"key": "key"}
    assert stores[1].put_keys == ["key"]


def test_a_put_waiting_for_room_does_not_hold_the_pool(monkeypatch):
    blocked: list[bool] = []

    def wait_for_room(_seconds):
        # What another thread of the producer meets while the put waits.
        other = threading.Thread(target=pool.flush)
        other.start()
        other.join(timeout=5)
        blocked.append(other.is_alive())
        for store in stores:
            store.full = False

    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS", "10")
    pool, stores = _make_pool(
        monkeypatch, size=2, full_indices={0, 1}, sleep=wait_for_room
    )

    assert pool.put("key", object()) == {"key": "key"}
    assert blocked == [False]


def test_closing_the_pool_ends_a_put_that_waits_for_room(monkeypatch):
    def close_from_another_thread(_seconds):
        closer = threading.Thread(target=pool.close)
        closer.start()
        closer.join(timeout=5)

    monkeypatch.setenv("ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS", "10")
    pool, stores = _make_pool(
        monkeypatch, size=2, full_indices={0, 1}, sleep=close_from_another_thread
    )

    with pytest.raises(RuntimeError, match="producer is closed"):
        pool.put("key", object())
    assert all(store.closed for store in stores)
