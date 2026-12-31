# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-ready barrier never touches the default device group. Which group
`ModelRunner.allocate_kv_cache` hands it is pinned by
`test_allocate_kv_cache_takes_its_barrier_only_when_asked`."""

import sys
from types import SimpleNamespace

import pytest
import torch

from atom.distributed import group_agreement


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(
        group_agreement.dist,
        "barrier",
        lambda group=None: calls.append(("barrier", group)),
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: calls.append(("sync", None))
    )
    return calls


def test_syncs_the_device_then_waits_on_the_cpu_group(monkeypatch):
    calls = _record(monkeypatch)
    group_agreement.kv_ready_barrier("world_cpu")
    assert calls == [("sync", None), ("barrier", "world_cpu")]


def test_a_single_rank_does_not_wait(monkeypatch):
    calls = _record(monkeypatch)
    group_agreement.kv_ready_barrier(None)
    assert calls == []


@pytest.mark.parametrize(
    "initialized, world_size, expected",
    [(False, 2, None), (True, 1, None), (True, 2, "world_cpu")],
)
def test_the_world_cpu_group_is_none_for_a_single_rank(
    monkeypatch, initialized, world_size, expected
):
    monkeypatch.setattr(group_agreement.dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(group_agreement.dist, "get_world_size", lambda: world_size)
    world = SimpleNamespace(cpu_group="world_cpu")
    parallel_state = SimpleNamespace(get_world_group=lambda: world)
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", parallel_state)
    assert group_agreement.world_cpu_group() == expected
