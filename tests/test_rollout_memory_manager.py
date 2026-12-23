# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KV sleep/wake ownership must include GLM-5.3's k-pool tail."""

from types import SimpleNamespace

import torch
from aiter_stub import atom_without_aiter
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin


class _Runner(MemoryManagerMixin, SimpleNamespace):
    pass


class _SparseImpl(nn.Module):
    """`SparseMHAPagedAttentionImpl`: holds `index_cache` and nothing else.

    The nesting is the whole point. MiniMax-M3's indexer slice is bound to the
    impl (`module.impl.index_cache`) while K/V go on the `Attention` around it,
    so a release that gates `index_cache` on a sibling `k_cache` never reaches
    the one module that has it.
    """

    def __init__(self):
        super().__init__()
        self.index_cache = torch.empty(1)


class _IndexerCache(nn.Module):
    """`DeepseekV32IndexerCache`: its slice lives in a one-element list."""

    def __init__(self):
        super().__init__()
        self.kv_cache = [torch.empty(1)]


class _Indexer(nn.Module):
    """The MLA indexer, whose `k_cache` is a *module*, not a view.

    Same name as the K view every attention module carries, and the release
    walk visits both. Blanking this one costs no memory and breaks waking:
    rebinding goes through `indexer.k_cache.kv_cache[0]`.
    """

    def __init__(self):
        super().__init__()
        self.k_cache = _IndexerCache()


class _CacheOwner(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_cache = torch.empty(1)
        self.v_cache = torch.empty(1)
        self.kv_cache = torch.empty(1)
        self.kpool_tail_cache = torch.empty(1)
        # Views of the same pool buffer as the caches above, handed over by
        # `build_kv_cache_tensor` on an fp8 / sparse model.
        self.k_scale = torch.empty(1)
        self.v_scale = torch.empty(1)
        self.impl = _SparseImpl()
        self.indexer = _Indexer()


class _ValueScaledAttention(nn.Module):
    """`MiMoV2Attention`: a `v_scale` that is not a dequant plane.

    It is the config's `attention_value_scale`, a float multiplied into V, and
    blanking it does not raise -- it silently stops scaling. The KV views live
    on the `Attention` this module contains, whose own `v_scale` IS the dequant
    plane. Same name one level apart, which is why the release reads the value
    rather than the name.
    """

    def __init__(self):
        super().__init__()
        self.v_scale = 0.5
        self.attn = _CacheOwner()


def test_release_kv_cache_drops_runner_and_module_tail_references(monkeypatch):
    def allocate_state(entries):
        # Both the DSpark tag view and its backing store must go.
        store = torch.empty(4)
        return {"dspark_ring_tag": store[:2], "dspark_ring_tag_store": store}

    owner = _CacheOwner()
    runner = _Runner(
        kv_cache=torch.empty(1),
        attn_metadata_builder=SimpleNamespace(
            allocate_per_req_cache=lambda entries: {"kpool_tail_cache": torch.empty(1)},
            release_kv_pools=lambda: None,
        ),
        state_builder=SimpleNamespace(
            allocate_per_req_cache=allocate_state, warmup_per_req_cache=lambda: None
        ),
        pool_plan=SimpleNamespace(entries={}),
        config=SimpleNamespace(num_kvcache_blocks=7),
        model=nn.Sequential(owner),
        label="test",
    )
    with atom_without_aiter() as load:
        model_runner = load("atom.model_engine.model_runner").ModelRunner
        model_runner._allocate_per_req_state(runner)
    tags = StorageWeakRef(runner.dspark_ring_tag.untyped_storage())
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    runner._release_kv_cache()

    assert runner.kv_cache is None
    assert runner._kv_cache_num_blocks == 7
    assert tags.expired()
    assert not hasattr(runner, "kpool_tail_cache")
    assert owner.k_cache is owner.v_cache is owner.kv_cache is None
    assert owner.kpool_tail_cache is None


def test_release_kv_cache_drops_every_view_of_the_one_pool(monkeypatch):
    """Scales and indexer slices too, or the pool is not freed at all.

    They used to be separate allocations, so a surviving `k_scale` leaked a
    scale tensor. They are regions of one buffer now, so any one of them left
    on a module pins the whole KV pool -- and the sleep path reports success.
    """
    outer = _ValueScaledAttention()
    owner = outer.attn
    runner = _Runner(
        kv_cache=torch.empty(1),
        attn_metadata_builder=SimpleNamespace(release_kv_pools=lambda: None),
        config=SimpleNamespace(num_kvcache_blocks=7),
        model=nn.Sequential(outer),
        label="test",
    )
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    runner._release_kv_cache()

    assert owner.k_scale is owner.v_scale is None
    # The impl's, which no sibling `k_cache` announces.
    assert owner.impl.index_cache is None
    # And the one a level up, which only shares the name, keeps its value.
    assert outer.v_scale == 0.5


def test_release_kv_cache_leaves_the_indexer_rebindable(monkeypatch):
    """Waking assigns `indexer.k_cache.kv_cache[0] = ...`, so that path has to
    survive the sleep. Two ways it did not, both freeing nothing extra and both
    failing only on the way back: the container replaced by `None`, and the
    `k_cache` *module* blanked because a K view elsewhere shares its name.
    """
    owner = _CacheOwner()
    indexer = owner.indexer.k_cache
    runner = _Runner(
        kv_cache=torch.empty(1),
        attn_metadata_builder=SimpleNamespace(release_kv_pools=lambda: None),
        config=SimpleNamespace(num_kvcache_blocks=7),
        model=nn.Sequential(owner),
        label="test",
    )
    indexer.kv_cache_scale = runner.kv_cache[:1]
    pool = StorageWeakRef(runner.kv_cache.untyped_storage())
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    runner._release_kv_cache()

    assert pool.expired()
    assert isinstance(owner.indexer.k_cache, _IndexerCache)
    assert isinstance(indexer.kv_cache, list)
    assert indexer.kv_cache[0].numel() == 0
    owner.indexer.k_cache.kv_cache[0] = torch.empty(1)  # what waking does


def test_release_kv_cache_unbinds_the_routed_experts_capture(monkeypatch):
    """Sleep frees the capture buffer with the KV cache: its MoE views go with
    the KV views, and the runner's reference with them."""
    from atom.model_ops.fused_moe.routed_experts_capturer import (
        ROUTES_VIEW_ATTR,
        RoutedExpertsCapturer,
    )

    capturer = RoutedExpertsCapturer(num_slots=4, num_layers=2, top_k=2, device="cpu")
    moe = nn.Module()
    moe.quant_method = SimpleNamespace(select_experts=lambda *a: None)
    capturer.bind(moe, 1)
    runner = _Runner(
        kv_cache=torch.empty(1),
        attn_metadata_builder=SimpleNamespace(release_kv_pools=lambda: None),
        config=SimpleNamespace(num_kvcache_blocks=7),
        model=nn.Sequential(moe),
        label="test",
        _routed_experts_capturer=capturer,
    )
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    runner._release_kv_cache()

    assert getattr(moe, ROUTES_VIEW_ATTR) is None
    assert runner._routed_experts_capturer is None


def test_wake_rebinds_a_new_routed_experts_capture(monkeypatch):
    """Wake's `allocate_kv_cache` binds a fresh capturer at the slept block
    count, and the MoE layer captures into it rather than the freed one.

    Runs the real ``ModelRunner._bind_routed_experts_layers``, imported
    without aiter where it is not installed (``atom_without_aiter``).
    """
    from aiter_stub import atom_without_aiter

    from atom.model_ops.fused_moe.routed_experts_capturer import (
        ROUTES_VIEW_ATTR,
        RoutedExpertsCapturer,
    )

    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")

    moe = nn.Module()
    moe.prefix = "model.layers.1.mlp.experts"
    moe.top_k = 2
    moe.quant_method = SimpleNamespace(select_experts=lambda *a: None)
    monkeypatch.setattr(mr, "fused_moe_modules", lambda model: [moe])
    runner = mr.ModelRunner.__new__(mr.ModelRunner)
    runner.kv_cache = torch.empty(1)
    runner.config = SimpleNamespace(
        num_kvcache_blocks=7,
        kv_transfer_config=None,
        sleep_keeps_memory_resident=False,
    )
    runner.attn_metadata_builder = SimpleNamespace(release_kv_pools=lambda: None)
    runner.model = nn.Sequential(moe)
    runner.label = "test"
    runner.rank = 0
    runner.block_size = 2
    runner.device = "cpu"
    runner._return_routed_experts = True
    runner._routed_experts_geo = (2, 2)
    runner._routed_experts_capturer = None
    runner.req_graph = None
    runner._get_models_with_kv = lambda: [runner.model]
    runner._drop_kv_cache = lambda: MemoryManagerMixin._drop_kv_cache(runner)
    allocated = []

    def allocate_kv_cache(num_blocks, barrier=True):
        allocated.append(num_blocks)
        mr.ModelRunner._bind_routed_experts_layers(runner, num_blocks)

    runner.allocate_kv_cache = allocate_kv_cache
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 1))

    runner.allocate_kv_cache(7)
    slept = runner._routed_experts_capturer
    assert isinstance(slept, RoutedExpertsCapturer)

    MemoryManagerMixin._release_kv_cache(runner)
    MemoryManagerMixin._resume_kv_cache(runner, runner._kv_cache_num_blocks)

    assert allocated == [7, 7]
    woken = runner._routed_experts_capturer
    assert isinstance(woken, RoutedExpertsCapturer) and woken is not slept
    assert woken.buffer.shape == slept.buffer.shape
    assert getattr(moe, ROUTES_VIEW_ATTR).data_ptr() == woken.buffer[:, 1].data_ptr()
