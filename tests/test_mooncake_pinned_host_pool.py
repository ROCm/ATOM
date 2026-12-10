# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Mooncake Store over TCP keeps its transfer slots in registered pinned host
memory; RDMA keeps them in the GPU's HBM."""

from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload.kv_store import pool as store_pool
from atom.kv_transfer.offload.kv_store.worker import KVStoreOffloadConnector
from atom.kv_transfer.offload.mooncake_store.pool import (
    PinnedTCPTransferSlotPool,
    TransferSlotPool,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)

CHUNK = 96
SLOT = 4096


class _Client:
    def __init__(self):
        self.registered = []

    def register(self, ptr, size):
        self.registered.append((ptr, size))

    def unregister(self, ptr):
        self.registered.clear()


@pytest.fixture
def allocations(monkeypatch):
    """Record every pool allocation; the CPU build cannot pin pages, so the
    request is checked and ordinary host memory supplied."""
    seen = []
    empty = torch.empty

    def alloc(*args, **kwargs):
        seen.append((str(kwargs["device"]), kwargs.pop("pin_memory", False)))
        kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    monkeypatch.setattr(store_pool.torch, "empty", alloc)
    monkeypatch.setattr(store_pool.torch.cuda, "is_available", lambda: True)
    return seen


def _make(cls, save=60 * SLOT, load=60 * SLOT):
    client = _Client()
    pool = cls(
        device="cuda:0",
        chunk_bytes=CHUNK,
        save_bytes=save,
        load_bytes=load,
        client=client,
    )
    return pool, client


def test_tcp_pool_is_pinned_host_memory_fenced_on_the_gpu(allocations):
    pool, client = _make(PinnedTCPTransferSlotPool)
    try:
        assert allocations == [("cpu", True)]
        assert str(pool.device) == "cpu"
        assert str(pool.copy_device) == "cuda:0"
        assert client.registered == [(pool.base_ptr, pool.nbytes)]
    finally:
        pool.close()


def test_rdma_pool_stays_on_the_gpu(allocations):
    pool, _ = _make(TransferSlotPool)
    try:
        assert allocations == [("cuda:0", False)]
        assert str(pool.device) == str(pool.copy_device) == "cuda:0"
    finally:
        pool.close()


def test_tcp_pool_caps_a_region_below_the_configured_size(allocations, monkeypatch):
    # Small bounds stand in for the real ones (512 MiB per region), so the
    # settings below exceed them the way a production setting does.
    monkeypatch.setattr(PinnedTCPTransferSlotPool, "_WINDOW_BYTES", 4 * SLOT)
    monkeypatch.setattr(PinnedTCPTransferSlotPool, "_REGION_BYTES", 32 * SLOT)
    pool, _ = _make(PinnedTCPTransferSlotPool, save=60 * SLOT, load=60 * SLOT)
    plain, _ = _make(TransferSlotPool, save=60 * SLOT, load=60 * SLOT)
    try:
        assert pool.capacity("save") == pool.capacity("load") == 32
        # the same settings on the HBM pool are not capped
        assert plain.capacity("save") == plain.capacity("load") == 60
    finally:
        pool.close()
        plain.close()


def test_tcp_pool_caps_a_transfer_window(allocations, monkeypatch):
    monkeypatch.setattr(PinnedTCPTransferSlotPool, "_WINDOW_BYTES", 3 * SLOT)
    monkeypatch.setattr(PinnedTCPTransferSlotPool, "_REGION_BYTES", 120 * SLOT)
    args = {
        "device": "cuda:0",
        "chunk_bytes": SLOT,
        "save_bytes": 120 * SLOT,
        "load_bytes": 120 * SLOT,
    }
    pool = PinnedTCPTransferSlotPool(client=_Client(), **args)
    plain = TransferSlotPool(client=_Client(), **args)
    try:
        assert pool.window("save", 1) == 3  # 3 SLOT-sized chunks make a window
        assert plain.window("save", 1) == 30  # a quarter of the region
    finally:
        pool.close()
        plain.close()


def test_tcp_pool_keeps_one_slot_for_an_object_larger_than_a_window(allocations):
    chunk = 100 << 20
    client = _Client()
    pool = PinnedTCPTransferSlotPool(
        device="cuda:0",
        chunk_bytes=chunk,
        save_bytes=chunk,
        load_bytes=chunk,
        client=client,
    )
    try:
        assert pool.capacity("save") == pool.capacity("load") == 1
        assert pool.window("save", 1) == 1
    finally:
        pool.close()


@pytest.mark.parametrize(
    "protocol, pool_class, host",
    [("tcp", PinnedTCPTransferSlotPool, True), ("rdma", TransferSlotPool, False)],
)
def test_worker_picks_the_pool_by_protocol(protocol, pool_class, host):
    cfg = SimpleNamespace(protocol=protocol)
    chosen = MooncakeStoreOffloadConnector._pool_class_for(cfg)
    assert chosen is pool_class
    assert chosen.PINNED_HOST is host


def test_base_worker_uses_its_pool_class():
    assert (
        KVStoreOffloadConnector._pool_class_for(SimpleNamespace())
        is KVStoreOffloadConnector.POOL_CLASS
    )


def test_tcp_pool_without_a_gpu_runtime_uses_ordinary_host_memory(monkeypatch):
    monkeypatch.setattr(store_pool.torch.cuda, "is_available", lambda: False)
    client = _Client()
    pool = PinnedTCPTransferSlotPool(
        device="cuda:0",
        chunk_bytes=CHUNK,
        save_bytes=4 * SLOT,
        load_bytes=4 * SLOT,
        client=client,
    )
    try:
        assert str(pool.device) == "cpu"
        assert pool.capacity("save") == 4
    finally:
        pool.close()
