# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An IPC bucket is read to the end before the rank returns: the caller then overwrites it."""

import torch
from conftest import atom_config_double

from atom.rollout import weight_updater
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family


class _Runner(WeightUpdaterMixin):
    device = torch.device("cpu")
    label = "test"
    rank = 0
    world_size = 1
    config = atom_config_double()
    attn_family = Family.MHA

    def __init__(self, events):
        self._init_weight_updater()
        self.model = torch.nn.Module()
        self._ipc_buffer = torch.zeros(1, dtype=torch.uint8)
        self.events = events

    def _write_batch(self, path, named_tensors, **kwargs):
        list(named_tensors)
        self.events.append("write")
        return 0


def test_the_rank_waits_for_its_copies_before_returning(monkeypatch):
    """The next bucket is written as soon as every rank returns, so a rank still
    cloning out of the buffer could read it."""
    events = []
    monkeypatch.setattr(
        weight_updater, "_synchronize", lambda device: events.append("sync")
    )
    runner = _Runner(events)

    runner.update_weights_from_ipc(None, {}, is_last=False)

    assert events == ["write", "sync"]
