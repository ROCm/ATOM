# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's state leg on a UMBP worker, on CPU (`umbp_store/state.py`).

One worker of one K3 stage registers on a fake UMBP server
(`test_umbp_store_offload.FakeServer`): its transfer pool carries the state
staging lanes in the same registered region, its startup probe sends one KV
chunk and one state image through the server, and its state tier puts the
checkpoint store entry of an image, gets it back into an Active Slot, and
touches it -- byte for byte. And what UMBP makes the codec's business: a
store past its source read window reads nothing (first writer wins, so a
stale read would poison the key for good), a put that raised quarantines its
lane and stops every later load, an object of another size is a miss.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch
from kv_store_test_support import engine_config, install_fake_aiter, use_one_rank
from test_umbp_store_offload import ADDRESS, FakeServer
from umbp_k3_test_support import (
    LAYERS,
    PARTITION,
    K3StageMemory,
    image_bytes,
    random_bytes,
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
)
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload.dense import connector as dense_connector
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import (
    STATE_INDEX_CHANNEL,
    STATE_LOAD_DISPOSITION_CHANNEL,
    STATE_SOURCE_CHANNEL,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.config import store_namespace
from atom.kv_transfer.offload.umbp_store.state import (
    STATE_NAMESPACE_PREFIX,
    StateStagingPool,
    state_key,
    state_namespace,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector

BLOCK = 4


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
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, PARTITION)))
    monkeypatch.setattr(dense_connector.torch.cuda, "Event", _Fence)
    monkeypatch.setattr(dense_connector.torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(atom_lmcache_staging, "fence_submitted_work", lambda s: None)


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


def _config(stage=0, *, pp=8, **settings):
    extra = {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": BLOCK,
        "umbp_store.save_policy": "lazy",
        "umbp_store.save_pool_mib": 1,
        "umbp_store.load_pool_mib": 1,
        "umbp_store.state_staging_mib": 1,
        **{f"umbp_store.{k}": v for k, v in settings.items()},
    }
    config = engine_config(
        "umbp_store",
        extra,
        pp=pp,
        layers=LAYERS,
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=8 * BLOCK,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=stage,
            tensor_parallel_size_local=None,
            tensor_parallel_rank=0,
        ),
    )
    config.hf_config.model_type = "kimi_linear"
    return config


@pytest.fixture
def stage_worker(server):
    built = []

    def build(stage=1, *, memory=None, **settings):
        memory = memory or K3StageMemory(
            stage, block=BLOCK, kv_blocks=4, slots=4, entries=4
        )
        worker = UMBPStoreOffloadConnector(_config(stage, **settings))
        built.append(worker)
        worker.register_kv_caches(
            memory.kv_caches, memory.transfer_tensors, num_blocks=memory.kv_blocks
        )
        return worker, memory

    yield build
    for worker in built:
        worker.close()


def _fill_entry(memory, unit, seed):
    data = random_bytes(memory.image_bytes, seed)
    memory.write_entry(unit, data)
    return data


# --- keys --------------------------------------------------------------------


def test_a_state_key_names_the_stage_and_the_boundary_hash():
    namespace = state_namespace("atomumbp1-abc", "pp8-joint:0123")
    assert namespace.startswith(STATE_NAMESPACE_PREFIX)
    assert state_key(namespace, 3, 8, 0xABC) == f"{namespace}/w3of8/0000000000000abc"
    # An ATOM block hash spans the unsigned 64-bit range.
    assert state_key(namespace, 0, 8, -1).endswith("/ffffffffffffffff")
    assert state_namespace("atomumbp1-abc", "pp8-joint:4567") != namespace
    assert state_namespace("atomumbp1-def", "pp8-joint:0123") != namespace


def test_a_state_namespace_is_the_same_in_every_process():
    code = (
        "from atom.kv_transfer.offload.umbp_store.state import state_namespace;"
        "print(state_namespace('atomumbp1-abc', 'pp8-joint:0123'))"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seen = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": root},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert seen == {state_namespace("atomumbp1-abc", "pp8-joint:0123")}


def test_the_kv_namespace_follows_the_pp_split_and_the_state_one_the_layout(
    monkeypatch,
):
    kv = store_namespace(_config(), BLOCK)
    assert state_namespace(kv, "pp8-joint:a") != state_namespace(kv, "pp8-joint:b")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "11,12,12,12,12,12,12,10")
    moved = store_namespace(_config(), BLOCK)
    assert moved != kv
    assert state_namespace(moved, "pp8-joint:a") != state_namespace(kv, "pp8-joint:a")


# --- registration ---------------------------------------------------------------


def test_registration_carves_the_lanes_from_the_one_registered_region(
    stage_worker, server
):
    worker, memory = stage_worker(1)
    tier = worker._state_tier
    assert tier is not None
    codec = tier.codec
    pool = worker._pool
    [fake] = [c for c in server.clients if c.regions]
    assert [call[0] for call in fake.calls].count("register") == 1
    [(base, size)] = fake.regions.items()
    staging = codec._staging
    assert staging.capacity >= 2 and staging.image_bytes == memory.image_bytes
    for lane in staging._lanes:
        assert base <= lane.ptr and lane.ptr + memory.image_bytes <= base + size
        assert lane.ptr % 4096 == 0
    assert pool.extra_bytes == 1 << 20
    # The startup probes: one KV chunk and one state image.
    sizes = sorted(len(v) for v in server.at().values())
    assert sizes == sorted([worker._chunk_bytes, memory.image_bytes])
    # Stage 1's worker id under PP8, as its KV chunks have.
    kv_namespace = store_namespace(_config(1), BLOCK)
    assert codec.key(7) == state_key(
        state_namespace(kv_namespace, "pp8-joint:test"), 1, 8, 7
    )


def test_too_few_lanes_refuse_to_start(stage_worker):
    big = K3StageMemory(
        1, block=BLOCK, kv_blocks=4, slots=2, entries=2, ssm=(2, 128, 128)
    )
    assert big.image_bytes > (1 << 20) // 2
    with pytest.raises(ValueError, match="state_staging_mib to at least 2"):
        stage_worker(1, memory=big)
    worker, _ = stage_worker(1, memory=big, state_staging_mib=2)
    assert worker._state_tier.codec._staging.capacity >= 2


def test_only_kimi_k3_reserves_the_lanes():
    k3 = _config()
    dense = _config()
    dense.hf_config.model_type = "llama"
    reserve = UMBPStoreOffloadConnector.kv_budget_reserve_bytes
    assert reserve(k3) - reserve(dense) == 1 << 20
    assert UMBPStoreOffloadConnector._transfer_extra_bytes(dense) == 0


# --- the codec -------------------------------------------------------------------


def test_an_image_goes_out_and_comes_back_byte_for_byte(stage_worker, server):
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    data = _fill_entry(memory, 2, seed=11)
    released = []
    assert codec.put(
        0xBEEF, (2,), lambda: released.append(1), received_at=time.monotonic()
    )
    assert released == [1]
    stored = server.at()[codec.key(0xBEEF)]
    assert stored == data.numpy().tobytes()
    assert codec.get(0xBEEF, 3)
    assert torch.equal(memory.read_slot(3), data)
    assert codec.touch(0xBEEF) is TouchResult.REFRESHED
    assert codec.touch_many([0xBEEF, 0xF00D]) == {
        0xBEEF: TouchResult.REFRESHED,
        0xF00D: TouchResult.GONE,
    }
    assert codec.get(0xF00D, 3) is False  # never stored: a miss
    stats = codec.stats()
    assert (stats["stores_ok"], stats["loads_ok"], stats["loads_missed"]) == (1, 1, 1)


def test_an_object_of_another_size_is_a_miss(stage_worker, server):
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    server.at()[codec.key(5)] = bytes(memory.image_bytes - 2)
    memory.write_slot(0, random_bytes(memory.image_bytes, seed=3))
    before = memory.read_slot(0).clone()
    assert codec.get(5, 0) is False
    assert torch.equal(memory.read_slot(0), before)


def test_verify_checks_a_restore_against_the_stored_image(
    stage_worker, server, monkeypatch
):
    monkeypatch.setenv("ATOM_UMBP_STATE_VERIFY", "1")
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    assert codec._verify
    now = time.monotonic
    _fill_entry(memory, 2, seed=21)
    assert codec.put(0xA1, (2,), None, received_at=now())
    assert codec.get(0xA1, 1)
    # The server answers with other bytes of the image's size.
    _fill_entry(memory, 3, seed=22)
    assert codec.put(0xA2, (3,), None, received_at=now())
    key = codec.key(0xA2)
    server.at()[key] = bytes(reversed(server.at()[key]))
    assert codec.get(0xA2, 1)
    # An image this process never stored.
    other = random_bytes(memory.image_bytes, seed=23).numpy().tobytes()
    server.at()[codec.key(0xA3)] = other
    assert codec.get(0xA3, 1)
    # A second store of other bytes under a boundary already stored.
    _fill_entry(memory, 2, seed=24)
    assert codec.put(0xA1, (2,), None, received_at=now())
    stats = codec.stats()
    assert stats["verify_ok"] == 1
    assert stats["verify_server_mismatch"] == 1
    assert stats["verify_unknown"] == 1
    assert stats["verify_put_differs"] == 1
    assert "verify_slot_mismatch" not in stats


def test_a_store_past_its_read_window_reads_nothing(stage_worker, server):
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    _fill_entry(memory, 1, seed=5)
    reads = memory.backend.unit_reads
    late = time.monotonic() - worker._source_read_window_s - 1.0
    assert codec.put(9, (1,), None, received_at=late) is False
    assert memory.backend.unit_reads == reads, "the source was read"
    assert codec.key(9) not in server.at()
    assert codec.stats()["stores_past_read_window"] == 1
    # Through the tier: a failed store whose source is released at once.
    tier = worker._state_tier
    op = StateStoreOperationId(9, 1)
    tier.submit_store(op, (1,), _Fence(), received_at=late)
    tier.drain()
    assert tier.take_source_releases() == {op}
    assert tier.take_store_reports() == (set(), {op})


def test_a_put_that_raised_quarantines_its_lane_and_stops_every_load(
    stage_worker, server
):
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    _fill_entry(memory, 0, seed=1)
    assert codec.put(1, (0,), None, received_at=time.monotonic())
    server.raise_on = "put"
    with pytest.raises(RuntimeError, match="put blew up"):
        codec.put(2, (0,), None, received_at=time.monotonic())
    server.raise_on = None
    assert codec._staging.quarantined == 1
    assert taint.reason(ADDRESS) is not None
    assert worker._store_distrusted is not None
    gets = sum(1 for c in server.clients for call in c.calls if call[0] == "get")
    assert codec.get(1, 0) is False
    assert (
        sum(1 for c in server.clients for call in c.calls if call[0] == "get") == gets
    )
    # A touch answers gone: the index forgets before a request parks on it.
    assert codec.touch(1) is TouchResult.GONE
    stats = codec.stats()
    assert (stats["stores_ok"], stats["stores_failed"]) == (1, 1)
    assert stats["loads_refused"] == 1
    # The quarantined lane keeps the pool's memory past close.
    worker.close()
    assert len(pool_mod._UNSETTLED_ALLOCATIONS) == 1


def test_a_get_that_raised_quarantines_its_lane_only(stage_worker, server):
    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    _fill_entry(memory, 0, seed=1)
    assert codec.put(1, (0,), None, received_at=time.monotonic())
    server.raise_on = "get"
    with pytest.raises(RuntimeError, match="get blew up"):
        codec.get(1, 0)
    server.raise_on = None
    assert codec._staging.quarantined == 1 and taint.reason(ADDRESS) is None
    assert codec.get(1, 0)
    stats = codec.stats()
    assert (stats["loads_ok"], stats["loads_failed"]) == (1, 1)


def test_the_staging_pool_refuses_once_every_lane_is_quarantined():
    view = torch.zeros(3 * 4096, dtype=torch.uint8)
    staging = StateStagingPool(view, 4000)
    assert staging.capacity == 3
    lanes = [staging.acquire() for _ in range(3)]
    for lane in lanes:
        staging.quarantine(lane, "test")
    with pytest.raises(pool_mod.SlotPoolExhausted):
        staging.acquire()
    assert staging.unsettled()


# --- the worker's state face ----------------------------------------------------


def _drain(worker, steps=3):
    outs = []
    for _ in range(steps):
        worker._state_tier.drain()
        outs.append(worker.get_finished())
    return outs


def _completions(outs):
    return {c for out in outs for c in out.connector_completions}


def test_a_step_stores_and_loads_through_the_tier(stage_worker, server):
    worker, memory = stage_worker(1)
    data = _fill_entry(memory, 3, seed=21)
    op = StateStoreOperationId(77, 1)
    meta = LMCacheOffloadMetadata()
    meta.state_stores = [(op, (3,))]
    worker.start_load_kv(meta)
    completions = _completions(_drain(worker))
    assert ConnectorCompletion(STATE_SOURCE_CHANNEL, op, True) in completions
    assert ConnectorCompletion(STATE_INDEX_CHANNEL, op, True) in completions
    # A state-only load: KV resident, the image from the server.
    meta = LMCacheOffloadMetadata()
    meta.state_loads = [("r1", 77, 2)]
    worker.start_load_kv(meta)
    outs = _drain(worker)
    assert any("r1" in out.finished_loading for out in outs)
    assert ConnectorCompletion(STATE_LOAD_DISPOSITION_CHANNEL, "r1", True) in (
        _completions(outs)
    )
    assert torch.equal(memory.read_slot(2), data)


def test_without_a_tier_stores_fail_and_loads_wake_for_recompute(server):
    worker = UMBPStoreOffloadConnector(_config(1))
    try:
        assert worker._state_tier is None
        op = StateStoreOperationId(5, 1)
        meta = LMCacheOffloadMetadata()
        meta.state_stores = [(op, (0,))]
        meta.state_loads = [("r9", 5, 0)]
        worker._touch_states(meta)
        worker._arm_joint_loads(meta)
        worker._start_state_loads(meta)
        worker._start_state_stores(meta)
        out = worker.get_finished()
        assert ConnectorCompletion(STATE_INDEX_CHANNEL, op, False) in (
            out.connector_completions
        )
        assert ConnectorCompletion(STATE_SOURCE_CHANNEL, op, True) in (
            out.connector_completions
        )
        assert "r9" in out.failed_loading
    finally:
        worker.close()


def test_a_dense_worker_builds_no_state_tier(server):
    config = _config(0, pp=1)
    config.hf_config.model_type = "llama"
    memory = K3StageMemory(0, block=BLOCK, kv_blocks=4, slots=2, entries=2)
    plain = {
        name: kvt
        for name, kvt in memory.kv_caches.items()
        if not getattr(kvt, "per_request_state", False)
    }
    worker = UMBPStoreOffloadConnector(config)
    try:
        worker.register_kv_caches(plain, memory.transfer_tensors, num_blocks=4)
        assert worker._state_tier is None and worker._pool.extra_bytes == 0
    finally:
        worker.close()


def test_image_sizes_follow_the_stage(stage_worker):
    for stage, layers in ((0, 9), (7, 5)):
        _worker, memory = stage_worker(stage)
        assert memory.image_bytes == image_bytes(stage) == layers * (672 + 256)


def test_a_k3_worker_logs_its_image_traffic_once_a_minute(
    stage_worker, monkeypatch, caplog
):
    import logging

    from atom.kv_transfer.offload.umbp_store import worker as umbp_worker_mod

    worker, memory = stage_worker(1)
    codec = worker._state_tier.codec
    _fill_entry(memory, 0, seed=4)
    assert codec.put(3, (0,), None, received_at=time.monotonic())
    assert codec.get(3, 1) and not codec.get(4, 1)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker.get_finished()  # not due yet
        assert "[OFFLOAD-STATE-STATS]" not in caplog.text
        monkeypatch.setattr(umbp_worker_mod, "_STATE_STATS_INTERVAL_S", 0.0)
        worker._next_state_stats_at = 0.0
        worker.get_finished()
    [line] = [
        r.getMessage()
        for r in caplog.records
        if "OFFLOAD-STATE-STATS" in r.getMessage()
    ]
    for field in (
        "rank=1",
        "stores_ok=1",
        "loads_ok=1",
        "loads_missed=1",
        "lane_waits=0",
    ):
        assert field in line
