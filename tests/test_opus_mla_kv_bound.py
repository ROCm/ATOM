# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the MLA builder decides about the opus flat-row decode (``ATOM_OPUS_MLA``)
before the KV pool exists: the 4 GiB bound it checks against holds for the pool
sizing later builds, and a cache format the kernel cannot read builds nothing.

Runs against the AITER stand-ins, so the CPU job runs it too.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

FP8 = torch.float8_e4m3fn
MIB = 1 << 20


@pytest.fixture
def load():
    with atom_under_stubs() as load:
        yield load


@pytest.mark.parametrize("daemon_extra_mib", [0, 3])
def test_the_pool_sizing_builds_stays_within_the_bound(
    monkeypatch, load, daemon_extra_mib
):
    """A run the load-time bound accepts is not refused by ``check_kv``: the
    real ``get_num_blocks`` builds a pool whose layer is at most the bound.

    At load the model holds 20 MiB (21 reserved); warmup peaks at 21, and
    sizing then sees 22 reserved. 2 MiB are held outside torch, plus what a
    weight cache daemon holds beside the weights, which sizing leaves out."""
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    runner_module = load("atom.model_engine.model_runner")
    client = load("atom.model_loader.weight_cache.client")
    pool_module = load("atom.model_ops.attentions.mla_kv_pool")
    sub_pool_spec = load("atom.model_ops.attentions.pool_layout.sub_pool_spec")
    state_runtime = load("atom.model_engine.state_runtime")

    total, non_torch, extra = 40 * MIB, 2 * MIB, daemon_extra_mib * MIB
    memory = {"allocated": 20 * MIB, "reserved": 21 * MIB}
    stats = {"allocated_bytes.all.peak": 21 * MIB}

    def mem_get_info(device=None):
        return total - memory["reserved"] - non_torch - extra, total

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda device=None: memory["reserved"]
    )
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda device=None: memory["allocated"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda device=None: {
            **stats,
            "allocated_bytes.all.current": memory["allocated"],
        },
    )
    monkeypatch.setattr(client, "daemon_load_extra", lambda: extra)
    monkeypatch.setattr(runner_module, "daemon_load_extra", lambda: extra)
    monkeypatch.setattr(
        runner_module.KVConnectorFactory, "kv_budget_reserve_bytes", lambda config: 0
    )

    pool = pool_module.MlaKvPool(layers=4, block_size=16, entry_dim=576, kv_dtype=FP8)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(head_dim=128),
        enable_mixed_prefill_decode=False,
        enforce_eager=True,
        max_num_seqs=4,
        max_model_len=64,
        gpu_memory_utilization=0.9,
        pipeline_parallel_size=1,
        is_multinode_tp=False,
        enable_rapidserve=False,
        kv_transfer_config=None,
    )
    builder = SimpleNamespace(
        device="cpu",
        model_runner=SimpleNamespace(config=config),
        _declare_kv_pool=lambda: pool,
        invalidate_pool_rows=lambda: None,
        state_owner=None,
        state_transfer_slots=lambda: 0,
        state_transfer=lambda: state_runtime.DEFAULT_STATE_RUNTIME.transfer,
        checkpoint_image_bytes=lambda: 0,
        checkpoint_page_unit_bytes=lambda: 0,
        sub_pool_specs=lambda: [sub_pool_spec.page_pool(pool.entry_bytes)],
        keeps_request_state=lambda: False,
    )
    bound = aiter_mla.AiterMLAMetadataBuilder._kv_layer_bytes_bound(builder)

    memory["reserved"] = 22 * MIB
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = "cpu"
    runner.block_size = pool.block_size
    runner.pool_plan = sub_pool_spec.PoolPlan.empty()
    runner.state_runtime = state_runtime.DEFAULT_STATE_RUNTIME
    runner.config = config
    runner.attn_metadata_builder = builder
    runner._sub_pool_specs = builder.sub_pool_specs
    runner._estimate_cudagraph_overhead = lambda: 0
    blocks = runner.get_num_blocks()["num_kvcache_blocks"]

    assert blocks > 0
    pool.allocate(blocks, "cpu")
    kv = pool.layer("kv", 0)
    assert kv.numel() * kv.element_size() <= bound


def test_an_nvfp4_mla_cache_builds_no_decoder(monkeypatch, load, caplog):
    """``--kv-cache-dtype nvfp4`` on DeepSeek MLA leaves ``kv_cache_dtype``
    reading fp8, so the KV dtype check would pass; the page format is named."""
    config_module = load("atom.config")
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    opus_mla = load("atom.model_ops.opus_mla")

    config = SimpleNamespace(
        kv_cache_dtype="nvfp4",
        mla_kv_format=None,
        plugin_config=None,
        hf_config=SimpleNamespace(
            model_type="deepseek_v3", kv_lora_rank=512, index_topk=None
        ),
        gpu_memory_utilization=0.9,
    )
    config_module.Config._check_kv_cache_dtype(config)
    assert (config.kv_cache_dtype, config.mla_kv_format) == ("fp8", "nvfp4")

    def no_decoder(**kwargs):
        raise AssertionError("allocated a decoder")

    monkeypatch.setattr(opus_mla, "OpusMlaFlatDecode", no_decoder)
    monkeypatch.setenv("ATOM_OPUS_MLA", "1")
    monkeypatch.setenv("ATOM_USE_TRITON_MLA", "0")
    builder = SimpleNamespace(
        dtype_kv=FP8,
        block_size=1,
        is_sparse=False,
        kv_shuffled=False,
        dcp_world_size=1,
        persistent_num_heads=16,
        num_attention_heads=16,
        max_bs=64,
        device="cpu",
        model_runner=SimpleNamespace(config=config),
        _kv_layer_bytes_bound=lambda: 0,
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        assert aiter_mla.AiterMLAMetadataBuilder._build_opus_mla(builder, 6) is None
    assert "nvfp4 MLA KV cache" in caplog.text
