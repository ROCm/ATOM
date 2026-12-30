# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_SCORE_PLAN: which prefill steps have a plan of their index scores, from
which of the step's values, and that a layer hands it to aiter's scorer. Plain Python over
CPU tensors, aiter and triton stand-ins on a host without them; that the scores do not
change is tests/test_minimax_m3_score_plan_gpu.py's to show."""

import logging
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

AITER_OP = "aiter.ops.flydsl.index_score_prefill"
NEW, SEQ = np.array([40, 3000], np.int32), np.array([9000, 3100], np.int32)
HEADS, BLOCKS = 4, 20


@pytest.fixture(scope="module")
def m():
    """The modules under test, on a host without a usable AITER against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            backends=load("atom.model_ops.attentions.backends"),
            builder=load("atom.model_ops.attentions.aiter_attention"),
            index_topk=load("atom.model_ops.minimax_m3.index_topk"),
            mha=load("atom.model_ops.attention_mha"),
            score_plan=load("atom.model_ops.minimax_m3.score_plan"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
            token_layout=load("atom.model_ops.attentions.token_layout.prefill"),
        )


@pytest.fixture
def op(monkeypatch):
    """aiter's prefill index module: records the plans it is asked for and how its scorer
    is launched. The switch is on, everything it depends on at its default."""
    op = types.ModuleType(AITER_OP)
    op.plans, op.launches = [], []
    op.index_score_prefill_plan = lambda *a: op.plans.append(a) or "plan"
    op.index_score_prefill_nvfp4_supported = lambda *a: True
    op.index_score_prefill_nvfp4 = lambda *a, **kw: op.launches.append(kw)
    monkeypatch.setitem(sys.modules, AITER_OP, op)
    monkeypatch.setenv("ATOM_MINIMAX_M3_SCORE_PLAN", "1")
    monkeypatch.delenv("ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL", raising=False)
    monkeypatch.delenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", raising=False)
    return op


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO, logger="atom")
    return lambda: [r.message for r in caplog.records if "SCORE_PLAN" in r.message]


def test_armed_it_plans_from_the_steps_requests(m, op, log):
    plan = m.score_plan.score_planner("v4g_fp4", HEADS, "cuda")
    assert plan(NEW, SEQ) == "plan"
    ((new, seq, heads, device),) = op.plans
    assert new is NEW and seq is SEQ and (heads, device) == (HEADS, "cuda")
    (line,) = log()
    assert line.startswith("ATOM_MINIMAX_M3_SCORE_PLAN armed")


def test_a_step_of_the_triton_scorer_has_none(m, op, monkeypatch):
    """The bound is the one the FlyDSL scorer has, on the longest request."""
    plan = m.score_plan.score_planner("v4g_fp4", HEADS, "cuda")
    assert plan(np.array([2047] * 8), SEQ) is None and not op.plans
    assert plan(np.array([2048]), SEQ) == "plan"
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", "512")
    plan = m.score_plan.score_planner("v4g_fp4", HEADS, "cuda")
    assert plan(np.array([512]), SEQ) == "plan"


@pytest.mark.parametrize(
    "step_rows, knows_tiles, new, planned",
    [
        ("128", True, [16] * 8, [{"short_tiles": True}]),
        ("128", False, [16] * 8, [{}]),
        ("129", True, [16] * 8, []),
        ("0", True, [16] * 8, []),
        ("0", True, [2048], [{}]),  # the switch off: as before it, the tiles too
    ],
)
def test_short_requests_by_the_rows_of_the_step(
    m, op, monkeypatch, step_rows, knows_tiles, new, planned
):
    """ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS: the plan is made where the scorer runs, and an
    aiter that has workgroups of 128 rows is asked for them."""
    made = []

    def maker(new, seq, heads, device, *, short_tiles=False):
        made.append({"short_tiles": True} if short_tiles else {})
        return "plan"

    def older(new, seq, heads, device):
        made.append({})
        return "plan"

    op.index_score_prefill_plan = maker if knows_tiles else older
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", step_rows)
    plan = m.score_plan.score_planner("v4g_fp4", HEADS, "cuda")
    new = np.array(new)
    assert plan(new, new + 9000) == ("plan" if planned else None)
    assert made == planned


@pytest.mark.parametrize(
    "switches, index_cache, reason",
    [
        ({"ATOM_MINIMAX_M3_SCORE_PLAN": None}, "v4g_fp4", None),  # the default
        ({"ATOM_MINIMAX_M3_SCORE_PLAN": "0"}, "v4g_fp4", None),
        ({}, "fp8", "the index cache is fp8, not v4g_fp4"),
        ({"ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL": "0"}, "v4g_fp4", "PREFILL is off"),
        ({}, "v4g_fp4", "this aiter has no index_score_prefill_plan"),
    ],
)
def test_the_grid_stays_and_the_log_says_why(
    m, op, log, monkeypatch, switches, index_cache, reason
):
    for name, value in switches.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    if reason and "this aiter" in reason:
        del op.index_score_prefill_plan
    assert m.score_plan.score_planner(index_cache, HEADS, "cuda") is None
    assert [reason in line for line in log()] == ([True] if reason else [])


@pytest.mark.parametrize("registered", [False, True])
def test_plan_and_scorer_come_from_one_module(m, op, monkeypatch, registered):
    """An extension's where it has one (`ext_kernels`), else aiter's: here an aiter that
    makes no plans and whose scorer takes none."""
    ext_kernels = m.score_plan.ext_kernels
    for state in ("_MODULES", "_AITER", "_INSTALLED", "_AITER_SOURCE"):
        monkeypatch.setattr(ext_kernels, state, {})
    aiters = types.ModuleType(AITER_OP)
    aiters.index_score_prefill_nvfp4_supported = lambda *a: True
    aiters.index_score_prefill_nvfp4 = lambda *a: None
    monkeypatch.setitem(sys.modules, AITER_OP, aiters)
    monkeypatch.setitem(sys.modules, "ext_scorer", op)
    if registered:
        ext_kernels.register(AITER_OP, "ext_scorer")
    plan = m.score_plan.score_planner("v4g_fp4", HEADS, "cuda")
    assert (plan is not None) is registered
    scorer = m.index_topk._flydsl_prefill_scorer(*[torch.zeros(1)] * 9, 4096)
    assert scorer is (op if registered else aiters).index_score_prefill_nvfp4


def _runner(index_cache):
    """What the builder's constructor reads of a runner, for a MiniMax-M3 on one rank."""
    hf_config = SimpleNamespace(
        model_type="minimax_m3",
        num_attention_heads=8,
        num_key_value_heads=HEADS,
        sparse_attention_config={"sparse_block_size": 128, "sparse_index_dim": 128},
    )
    return SimpleNamespace(
        device="cpu",
        block_size=128,
        kv_cache_dtype="fp8",
        max_bs=4,
        max_num_batched_tokens=4096,
        forward_vars={},
        config=SimpleNamespace(
            hf_config=hf_config,
            index_cache_dtype=index_cache,
            kv_cache_dtype="fp8",
            max_model_len=8192,
            speculative_config=None,
            enable_tbo=False,
            enable_tbo_decode=False,
        ),
    )


@pytest.mark.parametrize("on", [True, False])
def test_the_builder_plans_each_prefill_batch(m, op, monkeypatch, on):
    """Its constructor asks for the planner, and a batch's plan is made from the batch's
    host lengths and goes into the metadata every layer reads."""
    aa = m.builder
    if not on:
        monkeypatch.setenv("ATOM_MINIMAX_M3_SCORE_PLAN", "0")

    class Buffer:  # as `CpuGpuBuffer`, which pins its memory
        def __init__(self, *size, dtype, device, **kw):
            self.cpu = self.gpu = torch.zeros(*size, dtype=dtype)
            self.np = self.cpu.numpy()

        def copy_to_gpu(self, n=None):
            return self.gpu

    for module in (aa, m.backends):
        monkeypatch.setattr(module, "CpuGpuBuffer", Buffer)
    monkeypatch.setattr(m.backends, "attn_head_shard_size", lambda: 1)
    monkeypatch.setattr(m.backends, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(m.backends, "get_dcp_rank", lambda: 0)
    monkeypatch.setattr(aa, "local_num_kv_heads", lambda heads: heads)
    monkeypatch.setattr(
        aa.AiterAttentionMetadataBuilder, "_index_cp_shard", lambda self: (1, 0)
    )
    monkeypatch.setattr(
        aa.aiter,
        "get_pa_metadata_info_v1",
        lambda *a: [(1, torch.int32)] * 6,
        raising=False,
    )
    builder = aa.AiterAttentionMetadataBuilder(model_runner=_runner("v4g_fp4"))
    # The metadata's own kernel, and its row indices on "cuda".
    arange = torch.arange
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, **kw: arange(*a, **kw))
    monkeypatch.setattr(
        m.sparse_attn, "build_n_valid_column_per_row", lambda *a, **kw: None
    )
    batch = m.token_layout.PrefillBatch(
        context_lens=SEQ, seqlens_q=NEW, block_tables=[[1], [2]]
    )
    lens = torch.zeros(3, dtype=torch.int32)
    md = SimpleNamespace(
        has_cached=False,
        block_tables=torch.zeros(2, 64, dtype=torch.int32),
        context_lens=lens,
        cu_seqlens_q=lens,
        slot_mapping=lens,
        max_seqlen_q=3000,
        max_seqlen_k=9000,
    )
    builder._finish_prefill_batch(batch, md)
    prefill = md.sparse_attention_metadata.prefill
    assert prefill.score_plan == ("plan" if on else None)
    assert [(a is NEW, b is SEQ, *rest) for a, b, *rest in op.plans] == (
        [(True, True, HEADS, "cpu")] if on else []
    )


@pytest.mark.parametrize("plan, launched", [("plan", {"plan": "plan"}), (None, {})])
def test_a_layer_hands_the_plan_to_the_scorer(m, op, monkeypatch, plan, launched):
    """From the step's metadata through the sparse layer's prefill. Without a plan aiter's
    scorer is called as an aiter without plans knows it."""

    class Selected(Exception):
        """The scores are written: the rest of the layer is not this test's."""

    def select(*args, **kwargs):
        raise Selected

    topk = m.index_topk
    monkeypatch.setenv("ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL", "0")
    monkeypatch.setattr(topk.triton, "cdiv", lambda a, b: -(-a // b))
    monkeypatch.setattr(topk, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(topk, "_compute_units", lambda device_index: 256)
    monkeypatch.setattr(topk, "_prefill_topk_block_size_k", lambda *a: 256)
    monkeypatch.setattr(topk, "_launch_select", select)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    rows = 2048
    impl = object.__new__(m.mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    monkeypatch.setattr(impl, "_prefill_score_reserve", lambda: None)
    impl.kv_cache_dtype, impl.index_cache_dtype = "fp8", "v4g_fp4"
    impl.kv_nvfp4 = False
    impl.num_kv_heads, impl.topk, impl.init_blocks, impl.local_blocks = HEADS, 16, 0, 1
    impl.scale, impl.layer_num, impl.sparse_layer_ordinal = 1.0, 0, 0
    impl.skip_index_topk, impl.indexer_cp_group = False, None
    impl.index_topk_cache_state = impl._index_q_cache_key_info = None
    impl._select_page_kwargs = {"emit_sparse_block_table": True, "pages_per_block": 1}
    impl._index_q = torch.zeros(rows, HEADS, 128, dtype=torch.bfloat16)
    impl.index_cache = torch.zeros(BLOCKS, 128, 64, dtype=torch.uint8)
    impl.index_scale = torch.zeros(BLOCKS, 128, 8, dtype=torch.uint8)

    def ints(*values):
        return torch.tensor(values, dtype=torch.int32)

    table, seq = torch.arange(BLOCKS, dtype=torch.int32)[None], BLOCKS * 128
    prefill = m.sparse_attn.MiniMaxM3SparsePrefillMetadata(
        qo_indptr=torch.arange(rows),
        cu_seqlens_q=ints(0, rows),
        seq_lens=ints(seq),
        context_lens=ints(seq - rows),
        block_table=table,
        max_query_len=rows,
        max_seq_len=seq,
        score_plan=plan,
    )
    md = m.sparse_attn.MiniMaxM3SparseMetadata(
        ints(seq), seq, torch.arange(rows), num_prefills=1, prefill=prefill
    )
    fwd_ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(sparse_attention_metadata=md)
    )
    with pytest.raises(Selected):
        impl._sparse_prefill(
            torch.zeros(rows, 1), None, None, None, None, None, None, fwd_ctx
        )
    assert op.launches == [launched]
