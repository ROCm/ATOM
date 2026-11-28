# SPDX-License-Identifier: MIT
"""A rollout weight sync's KV clear on DeepSeek-V4.1: the builder allocates its own pool (paged_pool_bytes() == 0), so
the runner never has `kv_cache`; the builder publishes a `clear_kv_cache` that zeroes exactly its pool's allocations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.attentions.deepseek_v41.helpers import geometry

pytest.importorskip("aiter", reason="the paged cache reaches AITER")

from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache  # noqa: E402


def _builder(cache, runner):
    from atom.model_ops.attentions.deepseek_v41.backend import DeepseekV41MetadataBuilder

    b = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    b.cache, b.model_runner = cache, runner
    return b


def _fill(cache, value):
    for buf in cache.allocations:
        buf.fill_(value)


def _region_views(cache):
    views = [v for _, v in cache.page_regions] + [v for _, v in cache.state_regions]
    views += [p for planes in cache.index_planes.values() for p in planes]
    return views


@pytest.mark.parametrize("dtype", ["bf16", "fp4", "fp8"])
def test_the_clear_zeroes_every_allocation_of_the_pool_and_nothing_else(small_config, dtype):
    geo = replace(geometry(small_config), window_size=32, kv_dtype=dtype)
    cache = PagedAttentionCache(geo, 8, 4, "cpu")
    _fill(cache, 0xAB)
    # the cache's own non-pool tensors (pointer tables, layer ids, probes) keep their contents
    others = {k: v.clone() for k, v in vars(cache).items()
              if isinstance(v, torch.Tensor) and all(v.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
                                                     for a in cache.allocations)}
    assert _builder(cache, SimpleNamespace()).clear_kv_cache() is True
    assert all(int(buf.count_nonzero()) == 0 for buf in cache.allocations)
    # every region a reader addresses lies in those allocations: all zero
    assert all(int(v.count_nonzero()) == 0 for v in _region_views(cache))
    for k, v in others.items():
        assert torch.equal(getattr(cache, k), v), k


def test_the_shared_runner_pool_is_cleared_too_when_there_is_one(small_config):
    cache = PagedAttentionCache(geometry(small_config), 8, 4, "cpu")
    shared = torch.ones(64, dtype=torch.uint8)
    _builder(cache, SimpleNamespace(kv_cache=shared)).clear_kv_cache()
    assert int(shared.count_nonzero()) == 0


@pytest.mark.parametrize("dtype", ["bf16", "fp4"])
def test_a_weight_sync_on_the_rlhf_runner_clears_the_v41_pool(small_config, dtype):
    """The runner publishes the builder's hooks as attributes (ModelRunner.allocate_kv_cache: setattr of what
    allocate_per_req_cache returns); the sync's KV clear then reaches the V4.1 pool instead of raising."""
    from atom.rollout.memory_manager import MemoryManagerMixin
    from atom.rollout.weight_updater import WeightUpdaterMixin

    class Runner(WeightUpdaterMixin, MemoryManagerMixin):
        device, label, rank, world_size = torch.device("cpu"), "test", 0, 1

    runner = Runner()
    runner.model = nn.Module()
    with pytest.raises(AttributeError, match="kv_cache"):   # (without the hook: the 11-27 TP4 failure)
        runner.update_weights([])
    cache = PagedAttentionCache(replace(geometry(small_config), window_size=32, kv_dtype=dtype), 8, 4, "cpu")
    for name, value in _builder(cache, runner)._runner_hooks().items():
        setattr(runner, name, value)
    _fill(cache, 0xAB)
    assert runner.update_weights([]) == 0
    assert all(int(buf.count_nonzero()) == 0 for buf in cache.allocations)
    _fill(cache, 0xCD)
    assert runner.update_weights([], clear_kv_cache=False) == 0
    assert all(int((buf != 0xCD).sum()) == 0 for buf in cache.allocations)   # (no clear asked: untouched)


def test_a_pool_made_in_inference_mode_clears_outside_it(small_config):
    with torch.inference_mode():
        cache = PagedAttentionCache(geometry(small_config), 8, 4, "cpu")
        _fill(cache, 0xAB)
    _builder(cache, SimpleNamespace()).clear_kv_cache()
    assert all(int(buf.count_nonzero()) == 0 for buf in cache.allocations)
