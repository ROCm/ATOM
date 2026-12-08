# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM replicas start one by one, or all at once under ATOMRL_ATOM_PARALLEL_LAUNCH=1."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from atomrl.engine.inference.atom_ray_server import ATOMReplicaManager


@pytest.fixture
def manager(monkeypatch):
    waits: list[list[str]] = []
    fake_ray = ModuleType("ray")

    def get(refs):
        waits.append(list(refs) if isinstance(refs, list) else [refs])
        return refs

    fake_ray.get = get
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    mgr = object.__new__(ATOMReplicaManager)
    mgr.servers = [
        SimpleNamespace(launch=SimpleNamespace(remote=lambda i=i: f"launch-{i}"))
        for i in range(3)
    ]
    return mgr, waits


def test_replicas_launch_one_after_another_by_default(manager, monkeypatch):
    mgr, waits = manager
    monkeypatch.delenv("ATOMRL_ATOM_PARALLEL_LAUNCH", raising=False)
    mgr._launch_servers()
    assert waits == [["launch-0"], ["launch-1"], ["launch-2"]]


def test_replicas_launch_together_when_asked(manager, monkeypatch):
    mgr, waits = manager
    monkeypatch.setenv("ATOMRL_ATOM_PARALLEL_LAUNCH", "1")
    mgr._launch_servers()
    assert waits == [["launch-0", "launch-1", "launch-2"]]
