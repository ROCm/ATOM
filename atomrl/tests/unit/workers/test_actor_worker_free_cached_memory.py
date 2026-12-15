# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The actor's cache release waits until the driver has the memory free."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch
from atomrl.workers import actor_worker
from atomrl.workers.actor_worker import AtomActorWorker

GB = 1 << 30


def _fake_clock(monkeypatch, sleep, monotonic=time.monotonic):
    # The worker module's own `time`: patching time.sleep itself would also count
    # the sleeps of any thread another test left running.
    monkeypatch.setattr(
        actor_worker,
        "time",
        SimpleNamespace(
            sleep=sleep, monotonic=monotonic, perf_counter=time.perf_counter
        ),
    )


def _fake_cuda(monkeypatch, free_seq, reserved_seq):
    free, reserved, last = iter(free_seq), iter(reserved_seq), {}

    def mem_get_info():
        last["free"] = next(free, last.get("free"))
        return last["free"], 300 * GB

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: next(reserved))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _no_sysfs(monkeypatch):
    monkeypatch.setattr(
        AtomActorWorker, "_device_vram_used", staticmethod(lambda: None)
    )


def test_release_waits_until_the_driver_has_the_memory_back(monkeypatch):
    # 20 GB free, 170 GB released, and the driver -- clearing what was freed --
    # hands it back over three polls. ATOM woke inside that window before.
    _fake_cuda(
        monkeypatch, [20 * GB, 60 * GB, 120 * GB, 190 * GB], [270 * GB, 100 * GB]
    )
    _no_sysfs(monkeypatch)
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["reserved_before_bytes"] == 270 * GB
    assert stats["reserved_after_bytes"] == 100 * GB
    assert len(sleeps) == 2


def test_release_stops_waiting_after_the_timeout(monkeypatch):
    _fake_cuda(monkeypatch, [20 * GB, 30 * GB], [270 * GB, 100 * GB])
    _no_sysfs(monkeypatch)
    clock = iter(range(0, 1000, 10))
    _fake_clock(monkeypatch, lambda s: None, lambda: next(clock))

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["free_wait_s"] >= 30
    assert stats["free_wait_timed_out"]


def test_release_waits_for_the_devices_used_count_when_sysfs_has_it(monkeypatch):
    # mem_get_info reports the released memory free at once (it waited 0.0 s on
    # Qwen3-32B); the device's used count is what stays high while the driver
    # clears it.
    _fake_cuda(monkeypatch, [20 * GB], [270 * GB, 100 * GB])
    used = iter([280 * GB, 270 * GB, 200 * GB, 110 * GB])
    monkeypatch.setattr(
        AtomActorWorker, "_device_vram_used", staticmethod(lambda: next(used))
    )
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    object.__new__(AtomActorWorker).free_cached_memory()

    assert len(sleeps) == 2


def _used_counts(monkeypatch, values):
    used, last = iter(values), {}

    def device_vram_used():
        last["v"] = next(used, last.get("v"))
        return last["v"]

    monkeypatch.setattr(
        AtomActorWorker, "_device_vram_used", staticmethod(device_vram_used)
    )


def test_release_stops_waiting_once_the_rollouts_next_allocation_fits(monkeypatch):
    # Qwen3-32B gives back ~164 GiB, which the driver takes 5.1 s to clear;
    # ATOM's weights need about 50 GiB of it, free after the second poll here.
    _fake_cuda(monkeypatch, [10 * GB], [270 * GB, 100 * GB])
    _used_counts(monkeypatch, [290 * GB, 285 * GB, 260 * GB, 245 * GB, 130 * GB])
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    object.__new__(AtomActorWorker).free_cached_memory(need_free_bytes=50 * GB)

    assert len(sleeps) == 2


def test_drain_waits_until_the_driver_has_cleared_the_earlier_release(monkeypatch):
    # The first release returned with ~110 GiB still being cleared; ATOM's KV
    # wake needs all of it. The runtime already counts it free, the driver's
    # used count catches up as it clears; 0.3 GiB apart before any release.
    worker = object.__new__(AtomActorWorker)
    _fake_cuda(monkeypatch, [int(9.7 * GB)], [270 * GB, 100 * GB])
    _used_counts(monkeypatch, [290 * GB, 245 * GB])
    _fake_clock(monkeypatch, lambda s: None)
    worker.free_cached_memory(need_free_bytes=50 * GB)

    _fake_cuda(monkeypatch, [180 * GB], [110 * GB, 108 * GB])
    _used_counts(monkeypatch, [200 * GB, 200 * GB, 150 * GB, int(120.5 * GB), 120 * GB])
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    worker.free_cached_memory(drain=True)

    assert len(sleeps) == 2


def test_release_reads_the_selected_device_and_skips_redundant_poll(monkeypatch):
    from io import StringIO

    AtomActorWorker._vram_counter_path.cache_clear()
    worker = object.__new__(AtomActorWorker)
    props = SimpleNamespace(pci_domain_id=0x10, pci_bus_id=0xAB, pci_device_id=0x1B)
    calls = []
    paths = []

    def properties(device):
        calls.append(device)
        return props

    def read_counter(path):
        paths.append(path)
        return StringIO("107374182400\n")

    _fake_cuda(monkeypatch, [200 * GB], [100 * GB] * 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 27)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(actor_worker, "open", read_counter, raising=False)
    for _ in range(2):
        worker.free_cached_memory()
        assert worker._vram_count_offset == 0
    assert paths == ["/sys/bus/pci/devices/0010:ab:1b.0/mem_info_vram_used"] * 2
    assert calls == [27]


def test_release_falls_back_when_device_counter_is_missing(monkeypatch):
    worker = object.__new__(AtomActorWorker)
    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=0, pci_device_id=1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 28)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    paths = []

    def missing(path):
        paths.append(path)
        raise FileNotFoundError(path)

    _fake_cuda(monkeypatch, [20 * GB, 60 * GB, 190 * GB], [270 * GB, 100 * GB])
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)
    monkeypatch.setattr(actor_worker, "open", missing, raising=False)
    stats = worker.free_cached_memory()
    assert paths and paths[0] == "/sys/bus/pci/devices/0000:00:01.0/mem_info_vram_used"
    assert len(sleeps) == 1 and not stats["free_wait_timed_out"]


def test_release_drops_the_cached_rope_tables_first(monkeypatch):
    """Each cached RoPE table pins a whole freed segment; they go before the release."""
    import sys
    import types

    order = []
    mod = types.ModuleType(
        "megatron.core.models.common.embeddings.rotary_pos_embedding"
    )

    class RotaryEmbedding:
        def forward(self):
            return None

    RotaryEmbedding.forward.cache_clear = lambda: order.append("rope")
    mod.RotaryEmbedding = RotaryEmbedding
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    _fake_cuda(monkeypatch, [200 * GB], [100 * GB] * 8)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    _no_sysfs(monkeypatch)
    _fake_clock(monkeypatch, lambda s: None)

    from atomrl.engine.training.fsdp_engine import FSDP2Engine
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
    from atomrl.engine.training.megatron_engine import MegatronEngine
    from atomrl.engine.training.megatron_lumen_dsv4_engine import (
        MegatronLumenDSV4Engine,
    )

    worker = object.__new__(AtomActorWorker)
    worker._engine = object.__new__(FSDP2Engine)
    worker.free_cached_memory()
    assert order == ["empty"]

    for cls in (MegatronBaseEngine, MegatronEngine, MegatronLumenDSV4Engine):
        order.clear()
        worker._engine = object.__new__(cls)
        worker.free_cached_memory()
        assert order == ["rope", "empty"]


def test_drain_falls_back_to_runtime_when_sysfs_disappears(monkeypatch) -> None:
    _fake_cuda(monkeypatch, [20 * GB, 60 * GB, 190 * GB], [270 * GB, 100 * GB])
    _no_sysfs(monkeypatch)
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)
    actor = object.__new__(AtomActorWorker)
    actor._vram_count_offset = 0
    actor.free_cached_memory(drain=True)
    assert len(sleeps) == 1


def test_runtime_fallback_respects_the_next_wake_target(monkeypatch) -> None:
    _fake_cuda(monkeypatch, [20 * GB, 60 * GB, 190 * GB], [270 * GB, 100 * GB])
    _no_sysfs(monkeypatch)
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)
    object.__new__(AtomActorWorker).free_cached_memory(need_free_bytes=50 * GB)
    assert not sleeps
