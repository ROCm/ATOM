# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sleep and wake of a runner whose KV pool the attention builder owns.

DeepSeek-V4.1 allocates its arena in ``allocate_per_req_cache``; ``runner.kv_cache``
is never set. ``clear_kv_cache`` used to raise ``AttributeError`` and a release found
no pool to release, so sleep and wake did not work on that model.
"""

from types import SimpleNamespace

import pytest
import torch
from conftest import atom_config_double
from torch import nn

from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin, kv_pool_resident


class _Buckets:
    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()

    def release_graphs(self):
        dropped = len(self._keys)
        self._keys.clear()
        return dropped


class _Builder:
    """What the memory manager asks of an attention builder that owns a pool."""

    def __init__(self):
        self.cache = object()
        self.cleared = 0
        self.released = 0

    def holds_kv_pool(self):
        return self.cache is not None

    def clear_kv_pools(self):
        self.cleared += 1

    def release_kv_pools(self):
        self.released += 1
        self.cache = None


class _Runner(MemoryManagerMixin):
    """A runner with no ``kv_cache`` attribute at all, as DeepSeek-V4.1's is."""

    def __init__(self, *, keep_resident=False):
        self._init_memory_manager()
        self.device = torch.device("cpu")
        self.label = "test"
        self.enforce_eager = False
        self.config = atom_config_double(
            num_kvcache_blocks=7,
            enforce_eager=False,
            sleep_keeps_memory_resident=keep_resident,
        )
        self.model = SimpleNamespace(
            parameters=lambda: [SimpleNamespace(is_cuda=True)], modules=list
        )
        self.req_graph = _Buckets(1, 2)
        self.tokenID_processor = SimpleNamespace(clean=lambda: None)
        self.attn_metadata_builder = _Builder()
        self.allocated = []
        self.captures = 0

    def allocate_kv_cache(self, num_blocks):
        self.allocated.append(num_blocks)
        self.attn_metadata_builder.cache = object()

    def capture_cudagraph(self):
        self.captures += 1
        return 0.0, [1, 2], 0


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 << 30, 2 << 30))
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(
        memory_manager, "release_registered_graphs", lambda: 0, raising=False
    )


def test_the_builders_pool_counts_as_the_runners_pool():
    runner = _Runner()
    assert kv_pool_resident(runner)
    runner.attn_metadata_builder.cache = None
    assert not kv_pool_resident(runner)
    assert not kv_pool_resident(SimpleNamespace())  # no pool anywhere


def test_clear_kv_cache_clears_the_builders_pool_instead_of_raising():
    runner = _Runner()

    assert runner.clear_kv_cache() is True

    assert runner.attn_metadata_builder.cleared == 1


def test_release_frees_the_builders_pool_and_drops_the_graphs():
    runner = _Runner()

    runner.release_memory(["kv_cache"])

    assert runner.attn_metadata_builder.released == 1
    assert not kv_pool_resident(runner)
    assert runner._kv_cache_num_blocks == 7  # the size the pool slept at
    assert runner._graphs_released_for_sleep is True
    assert list(runner.req_graph.keys()) == []


def test_wake_reallocates_the_pool_at_the_size_it_slept_at_and_recaptures():
    runner = _Runner()
    runner.release_memory(["kv_cache"])

    runner.resume_memory(["kv_cache"])

    assert runner.allocated == [7]
    assert kv_pool_resident(runner)
    assert runner.captures == 1
    assert runner._graphs_released_for_sleep is False


def test_a_second_release_finds_nothing_to_release():
    runner = _Runner()
    runner.release_memory(["kv_cache"])

    runner.release_memory(["kv_cache"])

    assert runner.attn_metadata_builder.released == 1


def test_a_wake_does_not_recapture_while_no_pool_is_back():
    runner = _Runner()
    runner.release_memory(["kv_cache"])
    runner._kv_cache_num_blocks = None  # a wake with nothing to re-allocate from

    runner.resume_memory(["kv_cache"])

    assert runner.allocated == [] and runner.captures == 0


def test_a_runner_that_keeps_its_memory_resident_releases_and_resumes_nothing():
    runner = _Runner(keep_resident=True)

    runner.release_memory(["kv_cache"])
    runner.resume_memory(["kv_cache"])

    assert runner.attn_metadata_builder.released == 0
    assert runner.allocated == [] and runner.captures == 0


def test_weights_are_not_touched_by_a_kv_only_release_and_resume():
    runner = _Runner()
    weights = [torch.arange(4.0)]
    runner.model = nn.ParameterList([nn.Parameter(w) for w in weights])
    before = [p.data_ptr() for p in runner.model.parameters()]

    runner.release_memory(["kv_cache"])
    runner.resume_memory(["kv_cache"])

    assert [p.data_ptr() for p in runner.model.parameters()] == before
    assert runner._weights_discarded is False


def _builder(module, name):
    """A builder class, or a skip where the GPU stack it imports is not there."""
    pytest.importorskip("aiter", reason="the attention backends reach AITER")
    try:
        return getattr(__import__(module, fromlist=[name]), name)
    except Exception as exc:  # noqa: BLE001 - the GPU stack fails in many ways
        pytest.skip(f"{module} needs a GPU stack: {type(exc).__name__}")


class TestBuilders:
    def test_v41_holds_a_pool_while_its_cache_exists(self):
        cls = _builder(
            "atom.model_ops.attentions.deepseek_v41.backend",
            "DeepseekV41MetadataBuilder",
        )
        assert cls.holds_kv_pool(SimpleNamespace(cache=object()))
        assert not cls.holds_kv_pool(SimpleNamespace(cache=None))

    def test_v41_clears_every_allocation_of_its_cache(self):
        cls = _builder(
            "atom.model_ops.attentions.deepseek_v41.backend",
            "DeepseekV41MetadataBuilder",
        )
        planes = [torch.ones(4), torch.ones(2, 3)]

        cls.clear_kv_pools(SimpleNamespace(cache=SimpleNamespace(allocations=planes)))

        assert all(not p.any() for p in planes)
        cls.clear_kv_pools(SimpleNamespace(cache=None))  # nothing to clear

    def test_the_default_builder_owns_no_pool(self):
        cls = _builder("atom.model_ops.attentions.backends", "AttentionMetadataBuilder")
        assert cls.holds_kv_pool(SimpleNamespace()) is False
        cls.clear_kv_pools(SimpleNamespace())
