# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The wake after a weight-discarding sleep can leave the discarded weights for
the sync to allocate, a batch at a time (`Config.allocate_weights_on_sync`):
memory a co-located trainer has just freed is handed out only once the driver
is done with it, and allocating every weight at the wake waited for all of it."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.weight_updater import WeightUpdaterMixin


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(2, 2, bias=False)
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(2, 3, bias=False)
        self.mlp.down = nn.Linear(3, 2, bias=False)


class _Runner(MemoryManagerMixin, WeightUpdaterMixin):
    label = "test"
    device = torch.device("cpu")
    enforce_eager = True

    def __init__(self, on_sync=True):
        self._init_weight_updater()
        self._init_memory_manager()
        self.attn_metadata_builder = SimpleNamespace(has_private_kv_pools=False)
        self.config = SimpleNamespace(
            sleep_keep_params=("indexer.",),
            sleep_keeps_memory_resident=False,
            allocate_weights_on_sync=on_sync,
        )
        self.model = nn.Module()
        self.model.indexer = nn.Linear(2, 2, bias=False)
        self.model.layers = nn.ModuleList([_Block(), _Block()])
        with torch.no_grad():
            self.model.indexer.weight.fill_(5.0)

    def _sync_target_model(self):
        return self.model

    def _reload_refusal(self):
        return None


SYNCED = (
    "layers.0.attn.weight",
    "layers.0.mlp.up.weight",
    "layers.0.mlp.down.weight",
    "layers.1.attn.weight",
    "layers.1.mlp.up.weight",
    "layers.1.mlp.down.weight",
)


def _weights(runner, names, value):
    shapes = dict(runner._weight_placeholders)
    shapes.update(
        {n: (p.shape, p.dtype) for n, p in runner.model.named_parameters() if p.numel()}
    )
    return [(name, torch.full(shapes[name][0], value)) for name in names]


@pytest.fixture(autouse=True)
def _no_device(monkeypatch):
    monkeypatch.setattr(memory_manager, "release_cudagraphs", lambda runner: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _slept_and_woken(runner):
    runner._release_weights()
    runner._resume_weights()
    return runner


def _allocated(runner):
    return {n for n, p in runner.model.named_parameters() if p.numel()}


def test_the_wake_leaves_the_discarded_weights_unallocated():
    runner = _slept_and_woken(_Runner())

    assert _allocated(runner) == {"indexer.weight"}
    assert runner.model.indexer.weight.eq(5.0).all()
    assert set(runner._weight_placeholders) == set(SYNCED)


def test_each_batch_allocates_what_it_writes():
    runner = _slept_and_woken(_Runner())
    weights = _weights(runner, SYNCED, 1.0)

    runner._write_batch("direct", weights[:1], complete=False, require_full=True)
    assert _allocated(runner) == {"indexer.weight", "layers.0.attn.weight"}

    runner._write_batch("direct", weights[1:], complete=True, require_full=True)
    assert not runner._weight_placeholders
    for name, param in runner.model.named_parameters():
        assert param.eq(5.0 if name == "indexer.weight" else 1.0).all(), name


def test_a_name_no_parameter_has_allocates_its_module_and_no_container():
    runner = _slept_and_woken(_Runner())

    runner.allocate_weight_placeholders(["layers.1.mlp.experts.3.w1.weight"])
    assert _allocated(runner) == {
        "indexer.weight",
        "layers.1.mlp.up.weight",
        "layers.1.mlp.down.weight",
    }
    assert runner.model.layers[1].mlp.up.weight.shape == (3, 2)

    runner.allocate_weight_placeholders(["layers.7.attn.q_proj.weight"])
    assert len(_allocated(runner)) == 3


def test_the_kept_weights_wait_in_host_memory_until_the_sync_completes():
    runner = _slept_and_woken(_Runner())
    host = runner._kept_host["indexer.weight"].data_ptr()
    assert runner.model.indexer.weight.data_ptr() == host

    runner.update_weights(_weights(runner, SYNCED, 1.0), require_full=True)

    assert runner.model.indexer.weight.data_ptr() != host
    assert runner.model.indexer.weight.eq(5.0).all()


def test_completing_the_sync_allocates_what_no_batch_wrote():
    runner = _slept_and_woken(_Runner())
    weights = _weights(runner, SYNCED[:3], 1.0)

    with pytest.raises(RuntimeError, match="layers.1.attn.weight"):
        runner._write_batch("direct", weights, complete=True, require_full=True)

    assert not runner._weight_placeholders
    assert runner.model.layers[1].mlp.down.weight.shape == (2, 3)


def test_a_sleep_before_any_sync_keeps_the_real_shapes():
    runner = _slept_and_woken(_Runner())
    runner._release_weights()
    runner._resume_weights()

    assert runner.update_weights(_weights(runner, SYNCED, 2.0), require_full=True) == 6
    assert runner.model.layers[0].mlp.up.weight.shape == (3, 2)
    assert runner.model.layers[1].attn.weight.eq(2.0).all()
    assert runner.model.indexer.weight.eq(5.0).all()


def test_waking_the_kv_cache_allocates_every_weight_left():
    runner = _slept_and_woken(_Runner())

    runner.resume_memory(["kv_cache"])

    assert not runner._weight_placeholders
    assert _allocated(runner) == {"indexer.weight", *SYNCED}


def test_off_by_default_the_wake_allocates_every_weight():
    runner = _slept_and_woken(_Runner(on_sync=False))

    assert _allocated(runner) == {"indexer.weight", *SYNCED}
    assert not runner._weight_placeholders
