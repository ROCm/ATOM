# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`Config.sleep_keeps_kv_cache`: a rollout sleep leaves the KV pool allocated
and the wake does not reallocate it, whatever the sleep does to the weights."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin


class _Builder:
    def __init__(self):
        self.pools = True
        self.released = 0
        self.cleared = 0

    @property
    def has_private_kv_pools(self):
        return self.pools

    def clear_private_kv_pools(self):
        self.cleared += 1

    def holds_kv_pools(self):
        return self.pools

    def release_kv_pools(self):
        self.pools = False
        self.released += 1


class _Runner(MemoryManagerMixin):
    label = "test"
    enforce_eager = True

    def __init__(self, keep):
        self._init_memory_manager()
        self.config = SimpleNamespace(
            sleep_keeps_kv_cache=keep,
            sleep_keeps_memory_resident=False,
            num_kvcache_blocks=7,
        )
        self.model = nn.Module()
        self.kv_cache = None
        self.attn_metadata_builder = _Builder()
        self.allocated = []

    def allocate_kv_cache(self, blocks, barrier=True):
        self.allocated.append(blocks)
        self.attn_metadata_builder.pools = True


@pytest.fixture(autouse=True)
def _no_device(monkeypatch):
    monkeypatch.setattr(memory_manager, "release_cudagraphs", lambda runner: None)
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda data: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 1))


def test_the_kept_pool_survives_the_sleep_and_the_wake():
    runner = _Runner(keep=True)

    runner._release_kv_cache()
    runner.resume_memory(["kv_cache"])

    assert runner.attn_metadata_builder.released == 0
    assert runner.attn_metadata_builder.cleared == 1
    assert runner.allocated == []


def test_off_by_default_the_pool_is_freed_and_reallocated():
    runner = _Runner(keep=False)

    runner._release_kv_cache()
    assert runner.attn_metadata_builder.released == 1
    runner.resume_memory(["kv_cache"])

    assert runner.allocated == [7]


@pytest.mark.parametrize("keep", [True, False])
def test_with_the_pool_kept_only_the_kv_wake_recaptures(keep):
    runner = _Runner(keep=keep)
    calls = []
    # Set by a sleep that released the graphs; the stub below never clears it.
    runner._graphs_released_for_sleep = True
    runner._recapture_cudagraphs_if_needed = lambda **kw: calls.append(1)
    runner._resume_weights = lambda: None
    runner.allocate_weight_placeholders = lambda: None

    runner.resume_memory(["weights"])
    assert len(calls) == (0 if keep else 1)
    runner.resume_memory(["kv_cache"])
    assert len(calls) == (1 if keep else 2)
    runner.resume_memory()
    assert len(calls) == (2 if keep else 3)


def test_a_capture_first_allocates_the_weights_a_sync_has_not():
    try:
        from atom.model_engine import model_runner
    except ImportError as e:  # pragma: no cover - environment, not the code
        from import_guard import skip_if_dependency_missing

        skip_if_dependency_missing(e, "the model runner imports AITER")

    class _Stop(Exception):
        pass

    calls = []

    def allocate_weight_placeholders():
        calls.append(1)
        raise _Stop

    with pytest.raises(_Stop):
        model_runner.ModelRunner.capture_cudagraph(
            SimpleNamespace(allocate_weight_placeholders=allocate_weight_placeholders)
        )
    assert calls == [1]
