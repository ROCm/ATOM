# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 NVFP4 sparse paged attention past one FlyDSL plan's sequences.

A sparse row plans one sequence a (token, local KV head), and aiter's planner
keeps one LDS int32 a sequence: 81792 on gfx1250. DP x TP1 keeps all 4 KV heads
a rank, so a 32768-token prefill (131072 sequences) needs two plans. These run
on the CPU: the planner and the paged decode are stubs that record what they
were given, so the chunk slices, output offsets and plan refreshes are checked
without a GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import atom_without_aiter

# Bound by ``modules``: ATOM's modules, and aiter's as _flydsl_attention imports them.
ba = sparse_attn = sparse_attn_nvfp4 = flydsl_pa = pa_decode_gluon = None


@pytest.fixture(scope="module", autouse=True)
def modules():
    with atom_without_aiter() as load:
        globals().update(
            ba=load("atom.model_ops.base_attention"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
            sparse_attn_nvfp4=load("atom.model_ops.minimax_m3.sparse_attn_nvfp4"),
            flydsl_pa=load("aiter.ops.flydsl.pa_decode"),
            pa_decode_gluon=load("aiter.ops.triton.gluon.pa_decode_gluon"),
        )
        yield


GFX1250_PLAN = 81792


@pytest.fixture(autouse=True)
def tiny_plan_floor(monkeypatch):
    """Rows within 4096 sequences skip the cap lookup; the CPU cases use tiny caps."""
    monkeypatch.setattr(ba, "_FLYDSL_PLAN_MAX_BATCH", 1)


@pytest.mark.parametrize(
    "rows, kv_heads, want",
    [
        (32768, 4, [(0, 16384), (16384, 32768)]),  # DP4 x TP1 at 32K: 2 plans
        (20448, 4, [(0, 20448)]),  # the old ceiling: one plan
        (20449, 4, [(0, 10225), (10225, 20449)]),
        (32768, 1, [(0, 32768)]),  # TP4: one KV head a rank, unchanged
        (65536, 4, [(0, 16384), (16384, 32768), (32768, 49152), (49152, 65536)]),
    ],
)
def test_row_chunks(monkeypatch, rows, kv_heads, want):
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: GFX1250_PLAN)
    chunks = sparse_attn_nvfp4.row_chunks(rows, kv_heads)
    assert chunks == want
    assert all((end - start) * kv_heads <= GFX1250_PLAN for start, end in chunks)
    assert [s for s, _ in chunks[1:]] == [e for _, e in chunks[:-1]]


@pytest.fixture
def planner(monkeypatch):
    """The real `_flydsl_prepare_explicit_plan` over a stub planner: every
    plan records its split, its budget and the lengths it was last refreshed with."""
    calls = []

    def plan_pa_decode(
        lengths,
        num_kv_heads,
        *,
        plan=None,
        max_partitions=None,
        workgroup_budget=None,
        **_kw,
    ):
        if plan is None:
            plan = SimpleNamespace(
                max_partitions=max_partitions,
                workgroup_budget=workgroup_budget,
                capacity=lengths.numel(),
                num_kv_heads=num_kv_heads,
                reduce_info=torch.empty(lengths.numel(), 2),
            )
        plan.lengths = lengths.clone()
        calls.append(plan)
        return plan

    monkeypatch.setattr(flydsl_pa, "plan_pa_decode", plan_pa_decode)
    monkeypatch.setattr(ba, "_FLYDSL_RUNTIME_PLANS", {})
    monkeypatch.setattr(ba, "_FLYDSL_PLAN_SCRATCH", {})
    monkeypatch.setattr(
        ba.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(cuda_stream=0),
    )
    monkeypatch.setattr(ba.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        ba.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=256),
    )
    return calls


def _nvfp4_inputs(rows, kv_heads, group=2, head_dim=8, pages=6, topk=3):
    q = torch.randn(rows, kv_heads * group, head_dim, dtype=torch.bfloat16)
    kp = torch.zeros(pages, kv_heads, 4, head_dim // 2, dtype=torch.uint8)
    ks = torch.zeros(pages, kv_heads, 4, 1, dtype=torch.uint8)
    seqs = rows * kv_heads
    table = torch.arange(seqs * topk, dtype=torch.int32).view(seqs, topk)
    # Distinct lengths per sequence, so a plan refreshed for another chunk shows.
    ctx = torch.arange(1, seqs + 1, dtype=torch.int32)
    return q, kp, ks, table, ctx


def _record_pa_decode(monkeypatch):
    """pa_decode stub: out = q + ctx (per sequence); records each launch."""
    launches = []

    def pa_decode(out, q, k, v, ctx, table, scale, ql, *, work_plan, **kw):
        assert torch.equal(work_plan.lengths, ctx), "launched on a stale plan"
        assert ctx.numel() == q.shape[0] == table.shape[0] <= work_plan_cap[0]
        out.copy_(q + ctx.view(-1, 1, 1).to(q.dtype))
        launches.append((q.data_ptr(), q.shape[0], table, kw))

    work_plan_cap = [GFX1250_PLAN]
    monkeypatch.setattr(flydsl_pa, "pa_decode", pa_decode)
    monkeypatch.setattr(pa_decode_gluon, "get_recommended_splits", lambda *_a, **_k: 1)
    return launches, work_plan_cap


def _run_nvfp4(q, kp, ks, table, ctx, step_owner, cache_owner, **kw):
    return sparse_attn_nvfp4._flydsl_attention(
        q, kp, ks, kp, ks, table, ctx, 1.0, step_owner, cache_owner, **kw
    )


@pytest.mark.parametrize("rows, kv_heads, cap", [(10, 4, 16), (9, 4, 16), (7, 2, 4)])
def test_nvfp4_chunks_write_every_row_once(monkeypatch, planner, rows, kv_heads, cap):
    """Chunked rows land at their own offsets, each chunk on a plan of its own lengths,
    made once a step for every layer. Chunks of one size share the scratch."""
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: cap)
    launches, plan_cap = _record_pa_decode(monkeypatch)
    plan_cap[0] = cap
    q, kp, ks, table, ctx = _nvfp4_inputs(rows, kv_heads)
    group = q.shape[1] // kv_heads
    want = q.view(-1, group, q.shape[-1]) + ctx.view(-1, 1, 1).to(q.dtype)
    md = SimpleNamespace()
    for _layer in range(3):  # later layers of the step reuse the plans
        out = _run_nvfp4(q, kp, ks, table, ctx, md, md)
        assert torch.equal(out.view_as(want), want)
    chunks = sparse_attn_nvfp4.row_chunks(rows, kv_heads)
    assert len(chunks) > 1
    assert len(launches) == 3 * len(chunks)
    assert len(planner) == len(chunks)  # not one a layer and chunk
    sizes = {end - start for start, end in chunks}
    assert len(md._flydsl_plan_scratch) == len(sizes)
    seq_bytes = group * q.shape[-1] * q.element_size()
    for (ptr, n, tab, _), (start, end) in zip(launches, chunks * 3):
        assert ptr == q.data_ptr() + start * kv_heads * seq_bytes
        assert n == (end - start) * kv_heads
        assert torch.equal(tab, table[start * kv_heads : end * kv_heads])


def test_layers_with_lengths_of_their_own_refresh_every_chunk(monkeypatch, planner):
    """Without a step owner (no forced tail block) no layer may launch on another's."""
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: 16)
    _record_pa_decode(monkeypatch)
    q, kp, ks, table, ctx = _nvfp4_inputs(8, 4)
    md = SimpleNamespace()
    for layer in range(3):  # `_record_pa_decode` checks each launch's lengths
        _run_nvfp4(q, kp, ks, table, ctx + layer, None, md)
    assert len(planner) == 3 * 2 and len({id(plan) for plan in planner}) == 2


def test_nvfp4_one_plan_keeps_the_step_plan(monkeypatch, planner):
    """Within one plan (TP4 at 32K, TP1 at 20352) the call is unchanged: one
    launch on the whole tensors, the plan refreshed once a step."""
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: 64)
    launches, plan_cap = _record_pa_decode(monkeypatch)
    plan_cap[0] = 64
    q, kp, ks, table, ctx = _nvfp4_inputs(16, 4)
    md = SimpleNamespace()
    for _layer in range(3):
        _run_nvfp4(q, kp, ks, table, ctx, md, md)
    assert len(launches) == 3
    for ptr, n, tab, _ in launches:
        assert (ptr, n) == (q.data_ptr(), 64)
        assert tab.data_ptr() == table.data_ptr() and tab.shape == table.shape
    assert len(planner) == 1  # created once, never refreshed again this step


def test_nvfp4_chunked_quantized_output_slices(monkeypatch, planner):
    """A per-token FP8 output (one KV head) splits with its rows; a padded
    bucket's rows go to the last chunk only."""
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: 4)
    launches, plan_cap = _record_pa_decode(monkeypatch)
    plan_cap[0] = 4
    rows, pad = 7, 3
    q, kp, ks, table, ctx = _nvfp4_inputs(rows, 1)
    quant = torch.zeros(rows + pad, *q.shape[1:], dtype=torch.uint8)
    scale = torch.zeros(rows + pad, 1)
    md = SimpleNamespace()
    _run_nvfp4(
        q, kp, ks, table, ctx, md, md, quantized_output=quant, output_scale=scale
    )
    got = [
        (
            kw["quantized_output"].data_ptr(),
            kw["quantized_output"].shape[0],
            kw["output_scale"].shape[0],
            kw["quantized_pad_rows"],
        )
        for *_, kw in launches
    ]
    row_bytes = quant[0].numel()
    assert got == [
        (quant.data_ptr(), 4, 4, 0),
        (quant.data_ptr() + 4 * row_bytes, 3 + pad, 3 + pad, pad),
    ]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("rows, splits", [(64, 8), (128, 4), (240, 3), (600, 1)])
def test_an_fp8_output_is_planned_as_the_fp8_caches(
    monkeypatch, planner, rows, splits, mode
):
    """The same split and workgroup budget as `sparse_pa_fp8_per_row`, on 256 CUs; the
    BF16 output keeps aiter's default budget."""
    _record_pa_decode(monkeypatch)
    monkeypatch.setattr(ba, "_FLYDSL_PLAN_MAX_BATCH", 4096)
    monkeypatch.setattr(
        pa_decode_gluon,
        "get_recommended_splits",
        lambda n, _heads: min(8, -(-512 // n)),
    )
    step = SimpleNamespace()
    owners = {
        "plan_step_owner": step,
        "plan_cache_owner": step if mode == "prefill" else None,
    }
    quantized = {
        "quantized_output": torch.zeros(rows, 2, 8, dtype=torch.uint8),
        "output_scale": torch.zeros(rows, 1),
    }
    q, kp, ks, table, ctx = _nvfp4_inputs(rows, 1)
    for output in ({}, quantized):
        sparse_attn_nvfp4.nvfp4_sparse_attention(
            q, kp, ks, kp, ks, table, ctx, 1.0, **owners, **output
        )
    fp8 = torch.zeros(6, 1, 8, 16, 1, dtype=torch.uint8)  # [pages, 1, D / x, 16, x]
    sparse_attn.sparse_pa_fp8_per_row(
        q,
        fp8,
        fp8,
        table,
        ctx,
        1.0,
        torch.empty_like(q),
        None,
        None,
        **quantized,
        plan_step_owner=SimpleNamespace(),
        plan_cache_owner=SimpleNamespace(),
    )
    bf16_plan, fp8_plan, fp8_cache_plan = planner
    assert (bf16_plan.max_partitions, bf16_plan.workgroup_budget) == (splits, None)
    assert (fp8_plan.max_partitions, fp8_plan.workgroup_budget) == (splits, 6 * 256)
    assert (fp8_cache_plan.max_partitions, fp8_cache_plan.workgroup_budget) == (
        fp8_plan.max_partitions,
        fp8_plan.workgroup_budget,
    )
