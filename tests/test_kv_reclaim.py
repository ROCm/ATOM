# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_KV_RECLAIM: the KV-ready barrier never touches the default device group."""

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


def test_off_keeps_the_default_group_barrier(monkeypatch):
    monkeypatch.delenv("ATOM_KV_RECLAIM", raising=False)
    calls = _record(monkeypatch)
    group_agreement.kv_ready_barrier("world_cpu")
    assert calls == [("barrier", None)]


def test_on_syncs_the_device_then_waits_on_the_cpu_group(monkeypatch):
    monkeypatch.setenv("ATOM_KV_RECLAIM", "1")
    calls = _record(monkeypatch)
    group_agreement.kv_ready_barrier("world_cpu")
    assert calls == [("sync", None), ("barrier", "world_cpu")]
