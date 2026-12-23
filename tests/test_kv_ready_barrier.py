# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-ready barrier never touches the default device group. Which group
`ModelRunner.allocate_kv_cache` hands it is pinned by
`test_allocate_kv_cache_takes_its_barrier_only_when_asked`."""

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
