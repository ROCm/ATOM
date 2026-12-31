# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Exercise real LMCache objects and lifecycle with ordinary CPU backing.

Only the OS pinned-arena allocation is replaced; format dispatch, reference
counts, pinning, eviction, clear and close all run the installed LMCache code.
The native integration run separately checks the real pinned allocator.
"""

import time
import uuid
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lmcache", reason="real LMCache is required for lifecycle tests")

from lmcache.v1 import memory_management
from lmcache.v1.memory_management import MemoryFormat, TensorMemoryObj

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._lmcache_compat import import_inprocess
from atom.kv_transfer.offload._offload_common import build_offload_engine

LMCacheEngineBuilder = import_inprocess(
    "lmcache.v1.cache_engine",
    "lmcache.inprocess.v1.cache_engine",
    "LMCacheEngineBuilder",
)
LMCacheEngineConfig = import_inprocess(
    "lmcache.v1.config",
    "lmcache.inprocess.v1.config",
    "LMCacheEngineConfig",
)
LMCacheMetadata = import_inprocess(
    "lmcache.v1.metadata",
    "lmcache.inprocess.v1.metadata",
    "LMCacheMetadata",
)
LocalCPUBackend = import_inprocess(
    "lmcache.v1.storage_backend.local_cpu_backend",
    "lmcache.inprocess.v1.storage_backend.local_cpu_backend",
    "LocalCPUBackend",
)
try:
    PinMonitor = import_inprocess(
        "lmcache.v1.pin_monitor",
        "lmcache.inprocess.v1.pin_monitor",
        "PinMonitor",
    )
except ModuleNotFoundError:
    PinMonitor = None
from atom.kv_transfer.offload.hybrid.dsv4.codec import (
    DSV4CheckpointHeader,
    DSV4CheckpointKey,
    DSV4CheckpointStore,
    encode_checkpoint,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import StateByteCodec
from atom.kv_transfer.offload.metadata import ATOMRawBytesLMCacheMetadata

# v0.4.5 keeps the real allocator in memory_management; newer wheels split it.
MixedMemoryAllocator = getattr(memory_management, "MixedMemoryAllocator", None)
if MixedMemoryAllocator is None:
    from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator


@pytest.fixture
def cpu_backend(monkeypatch):
    arenas = []
    freed = []
    backends = []
    monitor_config = LMCacheEngineConfig.from_defaults(
        local_cpu=True, cache_policy="LRU"
    )
    monitor = PinMonitor.GetOrCreate(monitor_config) if PinMonitor is not None else None

    def allocate_arena(size, *args, **kwargs):
        arena = torch.empty(size, dtype=torch.uint8, device="cpu")
        arenas.append(arena)
        return arena

    def free_arena(arena, *args, **kwargs):
        freed.append(arena.data_ptr())

    monkeypatch.setattr(memory_management, "_allocate_cpu_memory", allocate_arena)
    monkeypatch.setattr(memory_management, "_free_cpu_memory", free_arena)

    def make(size=8192):
        allocator = MixedMemoryAllocator(size, align_bytes=64)
        config = LMCacheEngineConfig.from_defaults(local_cpu=True, cache_policy="LRU")
        backend = LocalCPUBackend(config, memory_allocator=allocator)
        backends.append(backend)
        return backend

    yield make
    for backend in backends:
        backend.close()
        assert not backend.hot_cache
        assert backend.memory_allocator.pin_allocator.num_active_allocations == 0
        assert backend.memory_allocator.pin_allocator.total_allocated_size == 0
    assert sorted(freed) == sorted(arena.data_ptr() for arena in arenas)
    if monitor is not None:
        assert monitor.get_monitored_count() == 0
        PinMonitor.DestroyInstance()


def _allocate_state(backend, nbytes=1272):
    codec = StateByteCodec.__new__(StateByteCodec)
    codec._storage = backend
    return codec._allocate(nbytes)


def _allocate_page(backend):
    metadata = ATOMRawBytesLMCacheMetadata(
        SimpleNamespace(chunk_size=8), atom_block_size=4, bytes_per_block=32
    )
    return backend.allocate(
        metadata.get_shapes(6),
        metadata.get_dtypes(),
        MemoryFormat.EC_TD,
        busy_loop=False,
    )


def _put(backend, key, obj):
    backend.submit_put_task(key, obj)
    obj.ref_count_down()  # producer reference, as StorageManager.batched_put does
    assert obj.get_ref_count() == 1


@pytest.mark.parametrize(
    "allocate", [_allocate_state, _allocate_page], ids=["state", "page"]
)
def test_raw_record_restore_pin_clear_and_close(cpu_backend, allocate):
    backend = cpu_backend()
    obj = allocate(backend)
    assert isinstance(obj, TensorMemoryObj)
    assert obj.get_memory_format() == MemoryFormat.EC_TD
    assert obj.get_shape() == torch.Size((1, obj.get_size()))
    assert obj.get_num_tokens() == 1  # one opaque record, not prefix token coverage
    payload = (
        torch.arange(obj.get_size(), dtype=torch.int64).remainder(251).to(torch.uint8)
    )
    obj.tensor.reshape(-1).copy_(payload)
    _put(backend, "record", obj)

    restored = backend.get_blocking("record")
    assert restored is obj
    assert restored.get_ref_count() == 2
    assert torch.equal(restored.tensor.reshape(-1), payload)
    assert backend.clear() == 0  # the reader still owns the object
    restored.ref_count_down()
    assert backend.pin("record")
    assert backend.clear() == 0
    assert backend.contains("record")
    assert backend.unpin("record")
    assert backend.clear() == 1
    assert not backend.hot_cache
    assert not obj.is_valid()
    assert backend.memory_allocator.pin_allocator.total_allocated_size == 0

    _put(backend, "close-record", allocate(backend))
    backend.close()  # exercise close with an actual evictable object present
    assert not backend.hot_cache
    assert backend.memory_allocator.pin_allocator.num_active_allocations == 0


def test_state_pressure_eviction_returns_memory_to_same_allocator(cpu_backend):
    backend = cpu_backend(size=2560)  # exactly two aligned 1272-byte records
    first = _allocate_state(backend)
    _put(backend, "first", first)
    second = _allocate_state(backend)
    _put(backend, "second", second)
    third = _allocate_state(backend)
    assert third is not None
    assert not backend.contains("first")
    assert not first.is_valid()
    assert backend.contains("second")
    _put(backend, "third", third)
    assert backend.clear() == 2
    assert backend.memory_allocator.pin_allocator.total_allocated_size == 0


def test_raw_record_batch_allocate_and_free(cpu_backend):
    backend = cpu_backend()
    objects = backend.batched_allocate(
        torch.Size((1, 1272)),
        torch.uint8,
        3,
        MemoryFormat.EC_TD,
        busy_loop=False,
    )
    assert objects is not None and len(objects) == 3
    assert all(obj.get_num_tokens() == 1 for obj in objects)
    backend.memory_allocator.batched_free(objects)
    assert all(not obj.is_valid() for obj in objects)
    assert backend.memory_allocator.pin_allocator.num_active_allocations == 0
    assert backend.memory_allocator.pin_allocator.total_allocated_size == 0


def test_previous_flat_kv_format_fails_before_clear_removes_the_object(cpu_backend):
    backend = cpu_backend()
    obj = backend.allocate(
        torch.Size((1272,)), torch.uint8, MemoryFormat.KV_2LTD, busy_loop=False
    )
    _put(backend, "old-contract", obj)
    with pytest.raises(IndexError):
        backend.clear()
    assert backend.contains("old-contract")
    assert obj.is_valid() and obj.get_ref_count() == 1
    assert backend.memory_allocator.pin_allocator.total_allocated_size > 0
    # Retire the deliberately invalid negative-control fixture after proving
    # the failure. Production clear/close are never bypassed for new records.
    assert backend.remove("old-contract")
    assert not obj.is_valid()


@pytest.mark.parametrize("disk", [False, True], ids=["localcpu", "disk-refill"])
def test_production_engine_state_and_raw_kv_share_valid_lifecycle(
    cpu_backend, monkeypatch, tmp_path, caplog, disk
):
    """Raw KV, K3 state and DSV4 sidecars share the real storage lifecycle."""
    instance_id = f"atom-raw-lifecycle-{uuid.uuid4().hex}"
    cfg = LMCacheEngineConfig.from_defaults(
        chunk_size=8,
        local_cpu=True,
        max_local_cpu_size=0.01,
        local_disk=str(tmp_path) if disk else None,
        max_local_disk_size=0.01 if disk else 0.0,
    )
    base = LMCacheMetadata(
        model_name=instance_id,
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.uint8,
        kv_shape=(1, 2, 8, 1, 1),
        chunk_size=8,
        engine_id=instance_id,
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *args: base)

    class CPUConnector:
        def __init__(self):
            self.expected = []
            self.restored = []

        def batched_from_gpu(self, objects, starts, ends, **kwargs):
            self.expected = []
            for i, obj in enumerate(objects):
                data = torch.arange(obj.get_size(), dtype=torch.int64).add(i * 7)
                data = data.remainder(251).to(torch.uint8)
                obj.tensor.reshape(-1).copy_(data)
                self.expected.append(data.clone())

        def batched_to_gpu(self, objects, starts, ends, **kwargs):
            self.restored = [obj.tensor.reshape(-1).clone() for obj in objects]

    connector = CPUConnector()
    engine, _, metadata = build_offload_engine(
        SimpleNamespace(pipeline_parallel_size=1),
        engine_id=instance_id,
        block_size=4,
        bytes_per_block=32,
        gpu_connector_factory=lambda cfg, meta: connector,
        world=1,
        rank=0,
        cfg=cfg,
    )
    try:
        assert engine.fmt == MemoryFormat.EC_TD
        assert metadata.get_shapes(8) == [torch.Size((1, 64))]
        manager = engine.storage_manager
        backend = manager.local_cpu_backend
        tokens = list(range(16))
        engine.store(tokens)

        state = torch.arange(1272, dtype=torch.int64).remainder(251).to(torch.uint8)
        target = torch.zeros_like(state)

        def pack(views, obj):
            obj.tensor.reshape(-1).copy_(views[0])

        staged = SimpleNamespace(
            pack=pack,
            pack_units=lambda backend, unit_ids, obj: pack(
                backend.page_unit_views(unit_ids), obj
            ),
            unpack=lambda obj, views: views[0].copy_(obj.tensor.reshape(-1)),
        )
        codec = StateByteCodec(
            SimpleNamespace(
                page_unit_views=lambda ids: [state],
                state_entry_views=lambda slot: [target],
            ),
            staged,
            state.numel(),
            model_name=instance_id,
            world_size=1,
            worker_id=0,
            layout_id="cpu-lifecycle-v1",
        )
        codec.bind_storage_manager(manager)
        assert codec.put(73, [0])

        fingerprint = bytes.fromhex("00112233445566778899aabbccddeeff")
        sidecar_key = DSV4CheckpointKey(
            boundary_block_hash=0x1234ABCD,
            fingerprint=fingerprint,
            tp_size=1,
            tp_rank=0,
        )
        sidecar = encode_checkpoint(
            DSV4CheckpointHeader(
                boundary_tokens=8,
                boundary_block_hash=sidecar_key.boundary_block_hash,
                payload_bytes=None,
                payload_crc32=None,
                fingerprint=fingerprint,
                tp_size=1,
                tp_rank=0,
            ),
            bytes(range(127)),
        )
        checkpoint_store = DSV4CheckpointStore(
            engine, model_name=instance_id, world_size=1, worker_id=0
        )
        assert checkpoint_store.put(sidecar_key, sidecar)
        assert len(backend.hot_cache) == 4
        assert all(obj.get_num_tokens() == 1 for obj in backend.hot_cache.values())
        if disk:
            disk_backend = manager.storage_backends["LocalDiskBackend"]
            deadline = time.monotonic() + 5
            while len(disk_backend.dict) < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(disk_backend.dict) == 4
            assert backend.clear() == 4
            assert not backend.hot_cache
            assert backend.memory_allocator.pin_allocator.total_allocated_size == 0

        assert bool(engine.retrieve(tokens).all())
        assert len(connector.restored) == len(connector.expected) == 2
        assert all(
            torch.equal(a, b)
            for a, b in zip(connector.restored, connector.expected, strict=True)
        )
        assert codec.get(73, 0)
        assert torch.equal(target, state)
        restored_sidecar = checkpoint_store.get(sidecar_key)
        assert torch.equal(
            restored_sidecar, torch.tensor(list(sidecar), dtype=torch.uint8)
        )
        # A borrowed sidecar keeps its reader reference until the context exits.
        # Clearing may evict the other records but cannot invalidate these bytes.
        with checkpoint_store.borrow(sidecar_key) as borrowed:
            assert torch.equal(borrowed, restored_sidecar)
            assert backend.clear() == 3
            assert torch.equal(borrowed, restored_sidecar)
        assert checkpoint_store.contains(sidecar_key)
        assert all(
            obj.get_memory_format() == MemoryFormat.EC_TD
            for obj in backend.hot_cache.values()
        )
        assert len(backend.hot_cache) == 1
        backend.close()
        assert not backend.hot_cache
        assert backend.memory_allocator.pin_allocator.num_active_allocations == 0
        assert backend.memory_allocator.pin_allocator.total_allocated_size == 0
    finally:
        LMCacheEngineBuilder.destroy(instance_id)
    assert not any(
        "Error closing backend" in record.getMessage() for record in caplog.records
    )
