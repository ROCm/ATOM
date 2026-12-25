"""An actor waits for its card to stop reclaiming freed memory before a colocated rollout wakes."""

import sys
from types import SimpleNamespace

import pytest
import torch

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.workers import actor_worker

GIB = 1 << 30


def _settle(monkeypatch, readings_gib, max_wait_s):
    clock = [0.0]
    readings = iter(readings_gib)
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: (next(readings) * GIB, 288 * GIB)
    )
    monkeypatch.setattr(actor_worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        actor_worker.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)
    )
    worker = object.__new__(actor_worker.AtomActorWorker)
    return worker.settle_device_memory(max_wait_s=max_wait_s), calls


def test_an_actor_waits_until_its_cards_free_memory_stops_rising(monkeypatch):
    stats, calls = _settle(
        monkeypatch, [100.0, 110.0, 117.0, 117.5, 200.0], max_wait_s=30.0
    )

    assert calls == ["synchronize", "empty_cache"]
    assert stats == {"waited_s": 3.0, "free_before_gib": 100.0, "free_after_gib": 117.5}


def test_an_actor_stops_waiting_at_the_limit(monkeypatch):
    stats, _ = _settle(monkeypatch, [100.0 + 5 * i for i in range(10)], max_wait_s=3.0)

    assert stats["waited_s"] == pytest.approx(3.0)
    assert stats["free_after_gib"] == 115.0
