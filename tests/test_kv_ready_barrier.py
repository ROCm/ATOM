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


@pytest.mark.parametrize(
    "group, expected",
    [("world_cpu", [("sync", None), ("barrier", "world_cpu")]), (None, [])],
)
def test_syncs_the_device_then_waits_on_the_cpu_group(monkeypatch, group, expected):
    calls = []
    monkeypatch.setattr(
        group_agreement.dist, "barrier", lambda group: calls.append(("barrier", group))
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append(("sync", None)))
    group_agreement.kv_ready_barrier(group)
    assert calls == expected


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
