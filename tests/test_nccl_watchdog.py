# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`drain_nccl_works`: legacy NCCL groups wait out their watchdog, no other does."""

from unittest.mock import MagicMock

import torch.distributed.distributed_c10d as c10d
from torch._C._distributed_c10d import Backend, ProcessGroup

from atom.distributed import nccl_watchdog


def _group(name):
    """A group whose cuda backend calls itself *name*.

    `spec` makes a method that the installed torch lacks raise here.
    """
    group = MagicMock(spec=ProcessGroup, name=name)
    # The group's own name is its registry key: "nccl" for nccl2 as well.
    group._get_backend_name.return_value = "nccl" if name == "nccl2" else name
    group._get_backend.return_value = MagicMock(spec=Backend)
    group._get_backend.return_value._get_backend_name.return_value = name
    if name != "nccl":
        group._wait_for_pending_works.side_effect = RuntimeError(
            f"waitForPendingWorks, but got {name} backend."
        )
    return group


def _groups(monkeypatch, names):
    groups = [_group(n) for n in names]
    pg_map = {g: (g._get_backend_name(), None) for g in groups}
    # `_World.pg_map` reads this module global.
    monkeypatch.setattr(c10d, "_pg_map", pg_map)
    monkeypatch.setattr(nccl_watchdog.torch.cuda, "synchronize", MagicMock())
    return groups


def test_every_nccl_group_waits_and_gloo_is_skipped(monkeypatch):
    groups = _groups(monkeypatch, ["nccl", "gloo", "nccl"])
    monkeypatch.setattr(nccl_watchdog.dist, "is_initialized", lambda: True)

    nccl_watchdog.drain_nccl_works()

    assert groups[0]._wait_for_pending_works.call_count == 1
    assert groups[1]._wait_for_pending_works.call_count == 0
    assert groups[2]._wait_for_pending_works.call_count == 1
    nccl_watchdog.torch.cuda.synchronize.assert_called_once()


def test_nccl2_registered_as_nccl_is_not_waited_on(monkeypatch):
    nccl2, legacy, gloo = _groups(monkeypatch, ["nccl2", "nccl", "gloo"])
    # A cpu-only gloo group has no cuda backend to ask.
    gloo._get_backend.side_effect = RuntimeError("no backend for cuda")
    monkeypatch.setattr(nccl_watchdog.dist, "is_initialized", lambda: True)

    nccl_watchdog.drain_nccl_works()

    assert nccl2._wait_for_pending_works.call_count == 0
    assert legacy._wait_for_pending_works.call_count == 1
    assert gloo._wait_for_pending_works.call_count == 0


def test_nothing_runs_without_a_process_group(monkeypatch):
    groups = _groups(monkeypatch, ["nccl"])
    monkeypatch.setattr(nccl_watchdog.dist, "is_initialized", lambda: False)

    nccl_watchdog.drain_nccl_works()

    assert groups[0]._wait_for_pending_works.call_count == 0
    nccl_watchdog.torch.cuda.synchronize.assert_not_called()
