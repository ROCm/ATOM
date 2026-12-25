# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A weight-discarding sleep keeps the parameters no sync sends
(`Config.sleep_keep_params`): the frozen ones an RL trainer leaves out, such
as DeepSeek-V4.1's indexer and router gate under full-parameter training."""

from types import SimpleNamespace

import torch
from torch import nn

from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.weight_updater import WeightUpdaterMixin


class _Runner(MemoryManagerMixin, WeightUpdaterMixin):
    label = "test"
    device = torch.device("cpu")
    enforce_eager = True

    def __init__(self, keep):
        self._init_weight_updater()
        self._init_memory_manager()
        self.config = SimpleNamespace(
            sleep_keep_params=keep, sleep_keeps_memory_resident=False
        )
        self.model = nn.Module()
        self.model.indexer = nn.Linear(2, 2, bias=False)
        self.model.wq = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.model.indexer.weight.fill_(5.0)
            self.model.wq.weight.fill_(7.0)

    def _sync_target_model(self):
        return self.model


def test_the_kept_parameters_survive_a_discarding_sleep(monkeypatch):
    monkeypatch.setattr(memory_manager, "release_cudagraphs", lambda runner: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = _Runner(keep=("indexer.",))

    runner._release_weights()
    assert runner.model.wq.weight.numel() == 0
    assert runner.model.indexer.weight.eq(5.0).all()
    runner._resume_weights()

    assert runner.model.indexer.weight.eq(5.0).all()
    assert runner.model.wq.weight.shape == (2, 2)
    # A full sync owes only what the sleep discarded.
    assert set(runner._params_a_full_sync_rewrites()) == {"wq.weight"}


def test_every_sleep_reuses_the_host_buffers_reserved_once(monkeypatch):
    """Page-locking the kept parameters at every sleep took minutes on a
    host a trainer had pinned already: the buffers are reserved once."""
    monkeypatch.setattr(memory_manager, "release_cudagraphs", lambda runner: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = _Runner(keep=("indexer.",))
    runner._reserve_kept_host_memory()
    reserved = runner._kept_host
    address = reserved["indexer.weight"].data_ptr()

    for value in (5.0, 9.0):
        with torch.no_grad():
            runner.model.indexer.weight.fill_(value)
        runner._release_weights()
        assert runner.model.indexer.weight.data_ptr() == address
        runner._resume_weights()
        assert runner.model.indexer.weight.eq(value).all()

    assert runner._kept_host is reserved


def test_without_patterns_every_parameter_is_owed(monkeypatch):
    monkeypatch.setattr(memory_manager, "release_cudagraphs", lambda runner: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = _Runner(keep=())

    runner._release_weights()
    runner._resume_weights()

    assert set(runner._params_a_full_sync_rewrites()) == {"indexer.weight", "wq.weight"}
