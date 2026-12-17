# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rollout contracts that need real model imports but no GPU."""

import os
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_deepseek_v4_transfer_regions import (
    _allocate_cpu_pools,
    _cpu_pool_builder,
    load_v4_builder_cls,
)
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.rollout import memory_manager
from atom.rollout.weight_updater import WeightUpdaterMixin
from tests.models.deepseek_v41.conftest import small_config  # noqa: F401


@pytest.fixture(autouse=True)
def _offline_arch(monkeypatch):
    # AITER's quant module probes the driver at import, ignoring ARCH.
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: os.environ["ARCH"])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_rollout_recognizes_layers_built_by_fused_moe(monkeypatch):
    from atom.model_ops.moe import FusedMoE

    # Keep the real lazy constructor, without allocating experts or setting up TP.
    monkeypatch.setattr(FusedMoE.__base__, "__init__", nn.Module.__init__)
    layer = FusedMoE()
    assert isinstance(layer, FusedMoE)
    assert issubclass(type(layer), FusedMoE)


def _module(cls, **attrs):
    """Build only the part of a real layer needed by the binding hooks."""
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    for name, value in attrs.items():
        setattr(module, name, value)
    return module


class _Runner(memory_manager.MemoryManagerMixin, WeightUpdaterMixin):
    def __init__(self, model, builder=None):
        self.model = model
        self.device = torch.device("cpu")
        self.enforce_eager = True
        self.label = "test"
        self.attn_family = SimpleNamespace(is_mla=False)
        if builder is None:
            self.config = SimpleNamespace(prefill_context_parallel_size=1)
            self.attn_metadata_builder = SimpleNamespace(has_private_kv_pools=False)
        else:
            self.attn_metadata_builder = builder
            self.config = builder.model_runner.config
            self.config.num_kvcache_blocks = builder.num_blocks
            self.pool_plan = builder.model_runner.pool_plan
            self.state_runtime = builder.model_runner.state_runtime
            builder.model_runner = self
        self._init_memory_manager()
        self._init_weight_updater()

    def allocate_kv_cache(self, blocks, barrier=True):
        _allocate_cpu_pools(self.attn_metadata_builder, blocks)
        for module in self.model.modules():
            self.attn_metadata_builder.build_kv_cache_tensor(module)


def test_sleep_drops_and_rebinds_v4_views(monkeypatch):
    from atom.models.deepseek_v4 import Compressor, DeepseekV4Attention, Indexer

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 2))
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _: None)
    prefix = "layers.2.attn"
    attn = _module(DeepseekV4Attention, layer_id=2)
    main = attn.compressor = _module(
        Compressor, prefix=f"{prefix}.compressor", compress_ratio=4
    )
    idx = attn.indexer = _module(Indexer, prefix=f"{prefix}.indexer")
    inner = idx.compressor = _module(
        Compressor, prefix=f"{idx.prefix}.compressor", compress_ratio=4
    )
    idx.register_buffer("kv_cache", None, persistent=False)
    for compressor in (main, inner):
        compressor.register_buffer("kv_state", None, persistent=False)
        compressor.register_buffer("score_state", None, persistent=False)

    builder = _cpu_pool_builder(load_v4_builder_cls())
    runner = _Runner(attn, builder)

    def check_bound():
        assert attn.unified_kv is attn.swa_plane is runner.v4_unified_kv[2]
        assert (
            attn.unified_kv_rope is attn.swa_plane_rope is runner.v4_unified_kv_rope[2]
        )
        assert main.kv_cache.data_ptr() == attn.unified_kv.data_ptr()
        assert main.kv_cache_rope.data_ptr() == attn.unified_kv_rope.data_ptr()
        assert main.kv_state.is_set_to(runner.v4_csa_main_kv_state[1])
        assert main.score_state.is_set_to(runner.v4_csa_main_score_state[1])
        assert inner.kv_state.is_set_to(runner.v4_csa_idx_kv_state[1])
        assert inner.score_state.is_set_to(runner.v4_csa_idx_score_state[1])
        assert idx.kv_cache.is_set_to(runner.v4_csa_idx_kv[1])
        assert idx.kv_scale.is_set_to(runner.v4_csa_idx_kv_scale[1])
        assert inner.kv_cache.is_set_to(idx.kv_cache)
        assert inner.cache_scale.is_set_to(idx.kv_scale)

    def storages():
        return [
            StorageWeakRef(t.untyped_storage())
            for t in (attn.unified_kv, idx.kv_cache, idx.kv_scale)
        ]

    runner.allocate_kv_cache(builder.num_blocks)
    check_bound()
    old = storages()
    runner.release_memory(["kv_cache"])
    assert all(storage.expired() for storage in old)

    # Fails after every view is published, as a descriptor allocation can.
    half_built = []

    def fail_after_publishing(blocks, barrier=True):
        _Runner.allocate_kv_cache(runner, blocks)
        half_built.extend(storages())
        raise torch.cuda.OutOfMemoryError("descriptor")

    runner.allocate_kv_cache = fail_after_publishing
    with pytest.raises(torch.cuda.OutOfMemoryError, match="descriptor"):
        runner.resume_memory(["kv_cache"])
    assert all(storage.expired() for storage in half_built)
    assert runner._kv_cache_num_blocks == builder.num_blocks
    del runner.allocate_kv_cache

    runner.resume_memory(["kv_cache"])
    check_bound()


@pytest.mark.parametrize("dtype", ["bf16", "fp4", "fp8"])
def test_v41_private_cache_resets_and_releases(small_config, dtype):  # noqa: F811
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from tests.attentions.deepseek_v41.helpers import geometry

    geo = replace(geometry(small_config), window_size=32, kv_dtype=dtype)
    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    builder.cache = PagedAttentionCache(geo, 8, 4, "cpu")
    builder.device = "cpu"
    assert builder.has_private_kv_pools
    original = [buf.clone() for buf in builder.cache.allocations]
    for buf in builder.cache.allocations:
        buf.fill_(7)
    builder.clear_private_kv_pools()
    for buf, expected in zip(builder.cache.allocations, original):
        assert torch.equal(buf, expected)

    cache = weakref.ref(builder.cache)
    builder.cache.pending = SimpleNamespace(cache=builder.cache)
    builder._unsettled = SimpleNamespace(metadata=SimpleNamespace(cache=builder.cache))
    builder.release_kv_pools()
    assert not builder.has_private_kv_pools
    assert cache() is None
    builder.release_kv_pools()


_G, _N, _K = 2, 128, 128


def _attention(scale):
    from atom.models.deepseek_v4 import DeepseekV4Attention

    attention = _module(
        DeepseekV4Attention,
        layer_id=0,
        n_local_groups=_G,
        o_lora_rank=_N,
        _is_gfx950=True,
        _is_gfx1250=False,
        _is_preshuffle=False,
        _wo_a_mxscale=False,
        wo_a=nn.Module(),
    )
    dtype = torch.bfloat16 if scale is None else torch.float8_e4m3fn
    attention.wo_a.weight = nn.Parameter(
        torch.full((_G * _N, _K), 2.0).to(dtype), requires_grad=False
    )
    if scale is not None:
        attention.wo_a.weight_scale = nn.Parameter(scale, requires_grad=False)
    attention.process_weights_after_loading()
    return attention


@pytest.mark.parametrize("native", [True, False], ids=["e8m0", "converted"])
def test_rebound_bmm_operands_track_in_place_writes(native):
    scale = torch.full((_G, 1), 127, dtype=torch.uint8) if native else torch.ones(_G, 1)
    attention = _attention(scale)
    assert attention._wo_a_mxscale
    runner = _Runner(attention)
    runner._release_weights()
    assert attention._wo_a_w_fp8 is None
    if native:
        assert attention._wo_a_w_scale is None
    runner._resume_weights()

    # Save both operands before the writes, as recapture does. Converted scales
    # stay fixed; native exponent bytes must track in-place scale updates.
    weight = attention._wo_a_w_fp8
    exponent = attention._wo_a_w_scale
    assert weight.data_ptr() == attention.wo_a.weight.data_ptr()
    if native:
        assert exponent.data_ptr() == attention.wo_a.weight_scale.data_ptr()
    updated = torch.full((_G * _N, _K), 4.0).to(torch.float8_e4m3fn)
    attention.wo_a.weight.copy_(updated)
    attention.wo_a.weight_scale.fill_(128 if native else 1.0)
    expected_weight = updated.view(_G, _N, _K).view(torch.uint8)
    torch.testing.assert_close(weight.view(torch.uint8), expected_weight)
    expected = torch.full((_G, 1, 1), 128 if native else 127, dtype=torch.uint8)
    torch.testing.assert_close(exponent, expected)


def test_updater_refuses_to_change_converted_scale():
    attention = _attention(torch.ones(_G, 1))
    runner = _Runner(attention)
    with pytest.raises(WeightReloadRefused, match=r"wo_a\.weight"):
        runner.update_weights([("wo_a.weight_scale", torch.full((_G, 1), 2.0))])
    assert torch.equal(attention.wo_a.weight_scale, torch.ones(_G, 1))


def test_bf16_resume_bypasses_mxscale():
    attention = _attention(None)
    runner = _Runner(attention)
    runner._release_weights()
    runner._resume_weights()
    assert not attention._wo_a_mxscale
    assert attention._wo_a_w_fp8 is None
