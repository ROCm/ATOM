# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's image lanes on a UMBP worker, on CPU: several image load
threads, one staging lane each, and a lane held only until the scatter out
of it is done -- not by the thread that enqueued it.

One K3 stage worker registers on the fake UMBP server of
``test_umbp_store_offload``, as in ``test_umbp_store_k3_worker``.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest
from kv_store_test_support import install_fake_aiter, use_one_rank
from test_kv_store_load_pipeline import FakeCopies, FakeStream
from test_umbp_store_k3_worker import _config, _fill_entry
from test_umbp_store_offload import FakeServer
from umbp_k3_test_support import K3StageMemory

from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload.dense import connector as dense_connector
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store import worker as umbp_worker_mod
from atom.kv_transfer.offload.umbp_store.config import (
    DEFAULT_STATE_LOAD_WORKERS,
    STATE_LANE_MIB,
    parse_umbp_store_config,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector

BLOCK = 4
TIMEOUT_S = 10.0


class _Fence:
    def record(self, _stream=None):
        pass

    def synchronize(self):
        pass


@pytest.fixture(autouse=True)
def _process(monkeypatch):
    install_fake_aiter(monkeypatch)
    use_one_rank(monkeypatch)
    monkeypatch.setattr(taint, "_TAINTED", {})
    monkeypatch.setattr(umbp_client, "_RETAINED_CLIENTS", [])
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    monkeypatch.setattr(dense_connector.torch.cuda, "Event", _Fence)
    monkeypatch.setattr(dense_connector.torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(atom_lmcache_staging, "fence_submitted_work", lambda s: None)


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


@pytest.fixture
def stage_worker(server):
    built = []

    def build(stage=1, *, memory=None, **settings):
        memory = memory or K3StageMemory(
            stage, block=BLOCK, kv_blocks=4, slots=8, entries=8
        )
        worker = UMBPStoreOffloadConnector(_config(stage, **settings))
        built.append(worker)
        worker.register_kv_caches(
            memory.kv_caches, memory.transfer_tensors, num_blocks=memory.kv_blocks
        )
        return worker, memory

    yield build
    for worker in built:
        copies = worker._copy_streams
        if isinstance(copies, FakeCopies):
            copies.gate.set()
        worker.close()


def _store_images(worker, memory, hashes):
    codec = worker._state_tier.codec
    for i, h in enumerate(hashes):
        _fill_entry(memory, i, seed=100 + i)
        assert codec.put(h, (i,), None, received_at=time.monotonic())


# --- workers and lanes ---------------------------------------------------------------


def test_image_load_workers_come_from_the_setting_then_the_env(monkeypatch):
    extra = {"umbp_store.address": "unix:///x.sock"}
    cfg = parse_umbp_store_config(extra)
    monkeypatch.delenv("ATOM_UMBP_STATE_LOAD_WORKERS", raising=False)
    assert UMBPStoreOffloadConnector._state_load_workers(cfg) == (
        DEFAULT_STATE_LOAD_WORKERS
    )
    monkeypatch.setenv("ATOM_UMBP_STATE_LOAD_WORKERS", "6")
    assert UMBPStoreOffloadConnector._state_load_workers(cfg) == 6
    cfg = parse_umbp_store_config({**extra, "umbp_store.state_load_workers": 2})
    assert UMBPStoreOffloadConnector._state_load_workers(cfg) == 2
    with pytest.raises(ValueError, match="state_load_workers"):
        parse_umbp_store_config({**extra, "umbp_store.state_load_workers": 0})


def test_the_kv_leg_runs_as_many_load_threads_as_the_image_leg(monkeypatch):
    config = _config(1, state_load_workers=3)
    monkeypatch.delenv("OFFLOAD_LOAD_WORKERS", raising=False)
    assert UMBPStoreOffloadConnector._load_worker_count(config) == 3
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "5")
    assert UMBPStoreOffloadConnector._load_worker_count(config) == 5


def test_one_lane_per_image_thread_unless_the_staging_is_set(monkeypatch):
    monkeypatch.delenv("ATOM_UMBP_STATE_LOAD_WORKERS", raising=False)
    config = _config(1, state_staging_mib=None, state_load_workers=2)
    # Two load threads and the store thread: three lanes of STATE_LANE_MIB.
    assert UMBPStoreOffloadConnector._transfer_extra_bytes(config) == (
        3 * STATE_LANE_MIB << 20
    )
    assert UMBPStoreOffloadConnector._transfer_extra_bytes(_config(1)) == 1 << 20


def test_the_tier_runs_its_image_threads_on_their_own_lanes(stage_worker, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        worker, _memory = stage_worker(1, state_load_workers=3)
    tier = worker._state_tier
    assert (tier.load_workers, tier.store_workers) == (3, 1)
    assert tier.codec._staging.capacity == 4
    [up] = [r.getMessage() for r in caplog.records if "state tier up" in r.getMessage()]
    assert "lanes=4" in up and "load_workers=3 store_workers=1" in up
    assert "image_stream=" in up


def test_too_little_staging_for_every_thread_takes_turns_with_a_warning(
    stage_worker, caplog
):
    big = K3StageMemory(
        1, block=BLOCK, kv_blocks=4, slots=2, entries=2, ssm=(2, 96, 96)
    )
    stride = -(-big.image_bytes // 4096) * 4096
    assert 2 * stride <= (1 << 20) < 5 * stride
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker, _ = stage_worker(1, memory=big, state_load_workers=4)
    lanes = worker._state_tier.codec._staging.capacity
    assert 2 <= lanes < 5
    assert "take turns at the lanes" in caplog.text


def test_concurrent_image_loads_each_hold_their_own_lane(stage_worker, server):
    worker, memory = stage_worker(1, state_load_workers=3)
    hashes = [0xA0, 0xA1, 0xA2]
    _store_images(worker, memory, hashes)
    codec = worker._state_tier.codec
    staging = codec._staging
    inside = threading.Barrier(3, timeout=TIMEOUT_S)
    held: list[set[int]] = []
    client = worker._client
    get = client.get

    def get_together(keys, ptrs, sizes):
        answer = get(keys, ptrs, sizes)
        if keys[0].startswith(codec.namespace):
            # Every lane leased while the three gets are inside at once.
            held.append({lane.index for lane in staging._lanes if lane.leased})
            inside.wait()
        return answer

    client.get = get_together
    tier = worker._state_tier
    for i, h in enumerate(hashes):
        tier.submit_load(f"r{i}", h, 4 + i)
    tier.drain()
    done, failed = tier.get_finished()
    assert done == {"r0", "r1", "r2"} and not failed
    assert max(len(lanes) for lanes in held) == 3
    for i in range(3):
        assert memory.read_slot(4 + i).equal(memory.read_entry(i))
    assert not staging.unsettled()


def test_an_image_lane_is_freed_only_once_its_scatter_is_done(
    stage_worker, server, monkeypatch
):
    worker, memory = stage_worker(1, state_load_workers=1)
    hashes = [0xB0, 0xB1]
    _store_images(worker, memory, hashes)
    codec = worker._state_tier.codec
    log: list = []
    forward = FakeStream("forward", log)
    copies = FakeCopies(forward)
    worker._copy_streams = copies
    codec._copies = copies
    scatter = codec._scatter

    def scatter_on_a_copy_stream(lane, segments, fence=None):
        scatter(lane, segments, None)  # the host copy itself
        stream = copies.stream()
        copies.order_after(stream, fence)
        return stream

    monkeypatch.setattr(codec, "_scatter", scatter_on_a_copy_stream)
    staging = codec._staging
    released = []
    release = staging.release

    def releasing(lane):
        released.append((lane.index, len([e for e in log if e[2:3] == ("done",)])))
        release(lane)

    monkeypatch.setattr(staging, "release", releasing)
    gets = []
    get = worker._client.get
    worker._client.get = lambda k, p, s: gets.append(k[0]) or get(k, p, s)

    meta = LMCacheOffloadMetadata()
    meta.state_loads = [("r0", hashes[0], 4), ("r1", hashes[1], 5)]
    worker._arm_joint_loads(meta)
    worker._start_state_loads(meta)
    tier = worker._state_tier
    # One load thread took both images while the fence held the first
    # scatter: both gets ran, both lanes are still out, nothing reported.
    deadline = time.monotonic() + TIMEOUT_S
    while len(gets) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(gets) == 2
    assert released == [] and sum(lane.leased for lane in staging._lanes) == 2
    assert tier.get_finished() == (set(), set())
    # The scatter waited for the step's fence, recorded on the forward stream.
    assert (
        "forward",
        threading.current_thread().name,
        "record",
        "dispatch-fence",
    ) in log
    waits = [e for e in log if e[0].startswith("copy:") and e[2] == "wait_event"]
    assert waits and {e[3] for e in waits} == {"dispatch-fence"}
    copies.gate.set()
    tier.drain()
    assert tier.get_finished() == ({"r0", "r1"}, set())
    # Each lane came back once its scatter was done.
    assert [done for _lane, done in released] == [1, 2]
    assert memory.read_slot(4).equal(memory.read_entry(0))


def test_the_state_stats_line_counts_every_loads_wait(
    stage_worker, monkeypatch, caplog
):
    worker, memory = stage_worker(1)
    _store_images(worker, memory, [0xC0])
    tier = worker._state_tier
    tier.submit_load("r0", 0xC0, 4)
    tier.drain()
    with caplog.at_level(logging.INFO, logger="atom"):
        monkeypatch.setattr(umbp_worker_mod, "_STATE_STATS_INTERVAL_S", 0.0)
        worker._next_state_stats_at = 0.0
        worker.get_finished()
    [line] = [r.getMessage() for r in caplog.records if "STATE-STATS" in r.getMessage()]
    assert "load_queue_waits=1" in line and "load_queue_wait_ms_max=" in line


def test_a_store_gathers_after_its_ready_fence(stage_worker, monkeypatch):
    worker, memory = stage_worker(1)
    order = []

    class ReadyFence:
        def synchronize(self):
            order.append("ready")

    codec = worker._state_tier.codec
    gather = codec._gather

    def gathering(lane, segments):
        order.append("gather")
        gather(lane, segments)

    monkeypatch.setattr(codec, "_gather", gathering)
    _fill_entry(memory, 0, seed=7)
    from atom.kv_transfer.disaggregation.types import StateStoreOperationId

    op = StateStoreOperationId(0xD0, 1)
    worker._state_tier.submit_store(
        op, (0,), ReadyFence(), received_at=time.monotonic()
    )
    worker._state_tier.drain()
    assert order == ["ready", "gather"]
    assert worker._state_tier.take_store_reports() == ({op}, set())


def test_staging_pool_lanes_follow_the_threads():
    import torch

    from atom.kv_transfer.offload.umbp_store.state import StateStagingPool

    view = torch.zeros(10 * 4096, dtype=torch.uint8)
    assert StateStagingPool(view, 4000, lanes=3).capacity == 3
    assert StateStagingPool(view, 4000).capacity == 10  # every lane that fits
    with pytest.raises(ValueError, match="at least"):
        StateStagingPool(torch.zeros(4096, dtype=torch.uint8), 4000, lanes=3)
