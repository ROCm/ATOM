# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the MLA builder decides about the opus flat-row decode (``ATOM_OPUS_MLA``):
the switch off builds nothing, the gate sees the query width and cache layout
the layer has, the 4 GiB bound it checks against holds for the pool sizing
later builds and reaches the gate, a cache format the kernel cannot read builds
nothing, a TBO-split bucket or a cache ``check_kv`` refuses keeps
``mla_decode_fwd``, and ``finish_decode`` and graph capture publish the plan
the layer runs.

Runs against the AITER stand-ins, so the CPU job runs it too.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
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
    layer_bytes = kv.numel() * kv.element_size()
    # and not so loose that it refuses a pool well under the kernel's limit
    assert layer_bytes <= bound <= 1.5 * layer_bytes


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


def _gate_builder(**fields):
    return SimpleNamespace(
        **{
            "dtype_kv": FP8,
            "block_size": 1,
            "is_sparse": False,
            "kv_shuffled": False,
            "dcp_world_size": 1,
            "persistent_num_heads": 16,
            "num_attention_heads": 16,
            "max_bs": 64,
            "device": "cpu",
            "model_runner": SimpleNamespace(config=SimpleNamespace(mla_kv_format=None)),
            "_kv_layer_bytes_bound": lambda: 5 << 30,
            **fields,
        }
    )


def _asked(monkeypatch, aiter_mla):
    asked = []
    monkeypatch.setattr(aiter_mla.opus_mla, "build", lambda **kw: asked.append(kw))
    return asked


def test_the_gate_checks_the_bound(monkeypatch, load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    asked = _asked(monkeypatch, aiter_mla)
    monkeypatch.setenv("ATOM_OPUS_MLA", "1")
    aiter_mla.AiterMLAMetadataBuilder._build_opus_mla(_gate_builder(), 6)
    assert asked[0]["kv_bytes"] == 5 << 30


@pytest.mark.parametrize("switch", [None, "0"])
def test_the_switch_off_builds_no_decoder(monkeypatch, load, switch):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    asked = _asked(monkeypatch, aiter_mla)
    if switch is None:
        monkeypatch.delenv("ATOM_OPUS_MLA", raising=False)
    else:
        monkeypatch.setenv("ATOM_OPUS_MLA", switch)
    assert aiter_mla.AiterMLAMetadataBuilder._build_opus_mla(_gate_builder(), 6) is None
    assert asked == []


@pytest.mark.parametrize(
    "dcp, persistent_heads, gathered",
    [(1, 16, True), (8, 128, True), (8, 16, False)],
    ids=["dcp1", "dcp8-gathered", "dcp8-own-heads"],
)
def test_the_gate_sees_the_query_width(
    monkeypatch, load, dcp, persistent_heads, gathered
):
    """Under DCP a target layer's query reaches the kernel at the group's
    gathered heads only where ``persistent_num_heads`` is that wide."""
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    asked = _asked(monkeypatch, aiter_mla)
    monkeypatch.setenv("ATOM_OPUS_MLA", "1")
    builder = _gate_builder(dcp_world_size=dcp, persistent_num_heads=persistent_heads)
    aiter_mla.AiterMLAMetadataBuilder._build_opus_mla(builder, 6)
    assert asked[0]["dcp_gathered"] is gathered
    assert asked[0]["num_heads"] == persistent_heads
    assert asked[0]["cp_world_size"] == dcp


def test_the_gate_sees_the_cache_layout(monkeypatch, load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    asked = _asked(monkeypatch, aiter_mla)
    monkeypatch.setenv("ATOM_OPUS_MLA", "1")
    monkeypatch.setenv("ATOM_USE_TRITON_MLA", "1")
    builder = _gate_builder(block_size=64, is_sparse=True, kv_shuffled=True)
    aiter_mla.AiterMLAMetadataBuilder._build_opus_mla(builder, 6)
    got = {k: asked[0][k] for k in ("page_size", "sparse", "kv_shuffled", "triton")}
    assert got == {"page_size": 64, "sparse": True, "kv_shuffled": True, "triton": True}


class _Opus:
    def __init__(self, kv_ok=True):
        self.kv_checked, self.kv_ok = False, kv_ok

    def takes(self, bs, max_q_len):
        return True

    def check_kv(self, kv):
        self.kv_checked = True
        return self.kv_ok


def _builder(opus):
    layer = torch.empty(8, 576, dtype=FP8)
    pool = SimpleNamespace(cache=layer, layer=lambda name, index: layer)
    return SimpleNamespace(opus_decode=opus, kv_pool=pool)


def test_a_split_bucket_keeps_mla_decode_fwd(load):
    """Each TBO micro-batch decodes on metadata of its own; the one plan
    buffer holds one plan a step."""
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    opus = _Opus()
    builder = _builder(opus)
    opus_for = aiter_mla.AiterMLAMetadataBuilder._opus_mla_for
    assert opus_for(builder, 4, 6, True) is None
    assert opus_for(builder, 4, 6, False) is opus


def test_a_cache_check_kv_refuses_turns_the_decode_off(load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    opus_for = aiter_mla.AiterMLAMetadataBuilder._opus_mla_for
    builder = _builder(_Opus(kv_ok=False))
    assert opus_for(builder, 4, 6, False) is None
    assert builder.opus_decode is None
    builder = _builder(_Opus())
    assert opus_for(builder, 4, 6, False) is builder.opus_decode is not None


class _Planner(_Opus):
    """Records the plans the builder publishes."""

    def __init__(self):
        super().__init__()
        self.asked, self.plans = [], []

    def takes(self, bs, max_q_len):
        self.asked.append((bs, max_q_len))
        return True

    def plan(self, kv_indptr, q_lens, max_q_len):
        self.plans.append((kv_indptr.tolist(), list(q_lens), max_q_len))
        return "step plan"

    def capture_plan(self, max_q_len):
        self.plans.append(("capture", max_q_len))
        return "capture plan"


def _publishing_builder(aiter_mla, utils, opus, bs=4, q_len=4):
    """A non-DCP dense MLA builder over host-only buffers, its persistent
    work plan and token tables stubbed out."""
    i32 = {"dtype": torch.int32, "device": "cpu", "pin_memory": False}
    tokens = bs * q_len
    var = {
        name: utils.CpuGpuBuffer(n, **i32)
        for name, n in {
            "slot_mapping": tokens,
            "positions": tokens,
            "context_lens": bs,
            "kv_last_page_lens": bs,
            "cu_seqlens_q": bs + 1,
            "kv_indptr": bs + 1,
            "kv_indices": 64,
        }.items()
    }
    var["block_tables"] = utils.CpuGpuBuffer(bs, 2, **i32)
    var["mtp_k"] = q_len - 1
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(forward_vars=var, block_size=1)
    builder.block_size, builder.block_ratio = 1, 1
    builder.dcp_world_size, builder.index_kpool = 1, 1
    builder.is_sparse = builder._publishes_dcp_local_lens = False
    builder.dtype_q = FP8
    builder.opus_decode, builder.kv_pool = opus, None
    for name in (
        "publish_capture_layout",
        "set_mla_persistent_worker_buffers",
        "_build_token_block_tables",
        "_attach_selection",
        "_decode_index_rows",
        "_mtp_index_rows",
    ):
        setattr(builder, name, lambda *a, **kw: {})
    return builder, var


def _finish(monkeypatch, aiter_mla, builder, var, ubatches=None):
    """``finish_decode`` of a step that schedules 3 of the bucket's 4 rows, at
    query lengths 4, 4 and 3."""
    parent = next(
        cls
        for cls in aiter_mla.AiterMLAMetadataBuilder.__mro__[1:]
        if "finish_decode" in vars(cls)
    )
    monkeypatch.setattr(parent, "finish_decode", lambda self, *args: None)
    monkeypatch.setattr(aiter_mla, "kv_indices_generate_triton", lambda *a: None)
    var["kv_indptr"].np[:] = [0, 10, 25, 31, 31]
    var["cu_seqlens_q"].np[:] = [0, 4, 8, 11, 11]
    batch = SimpleNamespace(
        total_seqs_num_decode=3,
        total_seqs_num_prefill=0,
        total_tokens_num_decode=11,
        total_tokens_num=11,
        num_scheduled_tokens=np.array([4, 4, 3], dtype=np.int32),
    )
    metadata = SimpleNamespace(
        block_tables=None,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=1,
        ubatches=ubatches,
        opus_plan=None,
    )
    builder.finish_decode(batch, metadata, 4, 16, 4)
    return metadata


def test_a_decode_step_publishes_its_plan_over_the_scheduled_requests(
    monkeypatch, load
):
    """The bucket is the graph's (4 rows); the plan covers the 3 scheduled
    requests, each at its own query length."""
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    utils = load("atom.utils")
    opus = _Planner()
    builder, var = _publishing_builder(aiter_mla, utils, opus)
    metadata = _finish(monkeypatch, aiter_mla, builder, var)
    assert opus.asked == [(4, 4)]
    assert opus.plans == [([0, 10, 25, 31], [4, 4, 3], 4)]
    assert metadata.opus_plan == "step plan"


def test_a_tbo_split_decode_step_publishes_no_plan(monkeypatch, load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    utils = load("atom.utils")
    opus = _Planner()
    builder, var = _publishing_builder(aiter_mla, utils, opus)
    metadata = _finish(monkeypatch, aiter_mla, builder, var, ubatches=["ub0"])
    assert opus.plans == [] and metadata.opus_plan is None


def test_a_capture_publishes_an_empty_plan(load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    utils = load("atom.utils")
    opus = _Planner()
    builder, _ = _publishing_builder(aiter_mla, utils, opus)
    metadata, _ = builder.build_for_cudagraph_capture(4)
    assert opus.asked == [(4, 4)]
    assert opus.plans == [("capture", 4)]
    assert metadata.opus_plan == "capture plan"


def test_a_capture_without_the_decode_publishes_no_plan(load):
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    utils = load("atom.utils")
    builder, _ = _publishing_builder(aiter_mla, utils, None)
    metadata, _ = builder.build_for_cudagraph_capture(4)
    assert metadata.opus_plan is None
