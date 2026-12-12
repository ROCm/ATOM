# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DPEngineCoreProc._sync_dp_state`: the engine loop's five DP flags, each
MAX-reduced in its own slot of one all_reduce."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def sync_dp_state(monkeypatch):
    # The engine loop alone, not the aiter-backed worker RPC.
    async_proc = ModuleType("atom.model_engine.async_proc")
    async_proc.AsyncIOProcManager = object
    monkeypatch.setitem(sys.modules, "atom.model_engine.async_proc", async_proc)
    from atom.model_engine.engine_core import DPEngineCoreProc

    return DPEngineCoreProc._sync_dp_state


def _core(decoding=False):
    return SimpleNamespace(
        _shutting_down=False,
        dp_group=object(),
        label="dp0",
        scheduler=SimpleNamespace(has_running_decode=lambda: decoding),
    )


@pytest.mark.parametrize(
    "reduced",
    [
        (1, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, 1, 0, 0),
        (0, 0, 0, 1, 0),
        (0, 0, 0, 0, 1),
        (1, 1, 1, 1, 1),
        (0, 0, 0, 0, 0),
    ],
)
def test_each_flag_is_read_from_its_own_slot(monkeypatch, sync_dp_state, reduced):
    sent = []

    def all_reduce(tensor, op=None, group=None):
        sent.append(tensor.tolist())
        tensor.copy_(torch.tensor(reduced, dtype=tensor.dtype))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    core = _core(decoding=True)

    flags = sync_dp_state(core, True, False, True, local_hidden=False)

    # unfinished, shutdown, held, hidden, decoding
    assert sent == [[1, 0, 1, 0, 1]]
    assert flags == tuple(flag == 1 for flag in reduced[:3])
    assert all(type(flag) is bool for flag in flags)
    assert core._dp_group_hidden_work is (reduced[3] == 1)
    assert core.dp_group_decoding is (reduced[4] == 1)


def test_a_failed_all_reduce_shuts_the_loop_down(monkeypatch, sync_dp_state):
    def all_reduce(tensor, op=None, group=None):
        raise RuntimeError("peer lost")

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    core = _core(decoding=True)

    assert sync_dp_state(core, True, False, False, local_hidden=True) == (
        True,
        True,
        False,
    )
    assert core._shutting_down
    # The group's flags fall back to this rank's own.
    assert core._dp_group_hidden_work is True
    assert core.dp_group_decoding is True
