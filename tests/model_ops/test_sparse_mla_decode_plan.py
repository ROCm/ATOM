# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sparse decode's builder/consumer contract; CPU stubs stop at GPU operations."""

from __future__ import annotations

import ast
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

WORK = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)
BUILD = {
    "_persistent_work_buffer_sizes",
    "_active_work_indptr",
    "_sparse_dcp_decode_plan",
    "set_mla_persistent_worker_buffers",
    "_set_mla_persistent_worker_buffers_sparse_mtp",
    "_with_fallback",
    "_sparse_dcp_fallback_set",
}
DECODE = {
    "_forward_decode",
    "_sparse_dcp_decode_work_buffers",
    "_rebuild_sparse_dcp_persistent_metadata",
}


def methods(path, names, namespace):
    tree = ast.parse((Path(__file__).parents[2] / path).read_text(encoding="utf-8"))
    nodes = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in nodes} == names
    exec(  # noqa: S102 -- real production bodies without importing GPU dependencies
        compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace
    )
    return {name: namespace[name] for name in names}


@pytest.fixture
def runtime():
    ns = {
        "torch": torch,
        "PERSISTENT_WORK_BUFFERS": WORK,
        "_MLA_SPLIT_BUDGET_AUTO": -1,
        "_mla_seg_meta_kwargs": dict,
        "envs": SimpleNamespace(ATOM_MLA_PAGE_SIZE=1),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    }
    ns["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        native=True, supported=True
    )
    ns["get_mla_decode_fwd_max_splits"] = lambda *a: 256
    ns["_decode_groups"] = lambda *a: ns["get_mla_decode_fwd_max_splits"](*a)
    # Production caches these per geometry; stubs change mid-test, so call through.
    methods("atom/model_ops/attentions/aiter_mla.py", {"_native_template_floor"}, ns)
    ns["_template_floor"] = lambda *a: ns["_native_template_floor"](*a)
    # Contract tests use small fake geometries; the measured floor has its own test.
    ns["sparse_dcp_decode_template_min_rows"] = lambda *a: 1
    ns["Builder"] = type(
        "Builder", (), methods("atom/model_ops/attentions/aiter_mla.py", BUILD, ns)
    )
    ns["Attention"] = type(
        "Attention", (), methods("atom/model_ops/attention_mla.py", DECODE, ns)
    )
    calls = []

    def sizes(rows, max_q, heads, dtype_q, dtype_kv, *, is_sparse, fast_mode):
        assert fast_mode is True and (is_sparse or max_q == 1)
        groups = ns["get_mla_decode_fwd_max_splits"](heads, max_q, dtype_q, dtype_kv)
        rows *= max_q if is_sparse else 1
        return [
            (2, torch.int64),
            (groups + 1, torch.int32),
            ((rows + groups, 8), torch.int32),
            (rows + 1, torch.int32),
            ((rows, 2), torch.int32),
            (rows + 2 * groups, torch.int32),
        ]

    def planner(qptr, kvptr, last, heads, _, causal, wmd, info, wi, ri, rfm, rpm, **kw):
        rows = qptr.numel() - 1
        groups = ns["get_mla_decode_fwd_max_splits"](
            heads, kw["max_seqlen_qo"], kw["dtype_q"], kw["dtype_kv"]
        )
        assert wi.numel() >= groups + 1, "planner work-indptr allocation is too small"
        calls.append((heads, kvptr.clone(), kw, info, (wmd, wi, info, ri, rfm, rpm)))
        info.zero_()
        info[:rows, 0] = torch.arange(rows)
        info[:rows, 1] = -1
        info[:rows, 2] = torch.arange(rows)
        info[:rows, 3] = torch.arange(1, rows + 1)
        info[:rows, 4] = kvptr[:-1] - kvptr[0]
        info[:rows, 5] = kvptr[1:] - kvptr[0]
        wi[: groups + 1].copy_(torch.arange(groups + 1).clamp_max(rows))
        for tensor in (wmd, ri, rfm, rpm):
            tensor.fill_(len(calls))

    def patch(info, wi, ptr, rows):
        count = int(wi[-1])
        ids = info[:count, 0].long()
        assert count <= rows and (ids < rows).all()
        info[:count, 4] = ptr[ids] - ptr[0]
        info[:count, 5] = ptr[ids + 1] - ptr[0]

    def launch(q, kv, out, qptr, ptr, indices, last, *a, **kw):
        info, wi = kw["work_info_set"], kw["work_indptr"]
        # Empty native rows leave out unwritten and may have finite garbage LSE.
        # Only the DCP merge, using owned counts, defines their contribution.
        lse = torch.full(q.shape[:2], 12345.0)
        for row, _, start, end, lo, hi, *_ in info[: int(wi[-1])].tolist():
            assert start == row and end == row + 1
            if hi > lo:
                keys = kv.float().flatten(0, 2)[indices[lo:hi].long()]
                scores = q[row].float() @ keys.T * kw["sm_scale"]
                out[row] = (scores.softmax(-1) @ keys[:, : out.shape[-1]]).to(out.dtype)
                lse[row] = scores.logsumexp(-1)
        return out, lse

    ns.update(
        get_mla_metadata_v1=planner,
        get_mla_metadata_info_v1=sizes,
        decode_update_mla_metadata_v1=planner,
        patch_work_kv_ranges=patch,
        mla_decode_fwd=launch,
        calls=calls,
    )
    return ns


def setup(
    ns,
    rows=16,
    max_q=1,
    dtype=torch.bfloat16,
    device="cpu",
    sizes=None,
    heads=64,
    allocation_q=1,
):
    builder = ns["Builder"].__new__(ns["Builder"])
    builder.__dict__.update(
        is_sparse=True,
        sparse_dcp_metadata_rebuild=True,
        block_size=1,
        persistent_num_heads=heads,
        max_bs=rows,
        padded_num_attention_heads=16,
        dtype_q=dtype,
        dtype_kv=dtype,
        index_topk_out=8,
        kv_shuffled=False,
    )
    if sizes is None:
        sizes = builder._persistent_work_buffer_sizes(allocation_q)
    var = {
        prefix + name: torch.empty(shape, dtype=dt, device=device)
        for prefix in ("", "sparse_mtp_", "sparse_dcp_fallback_")
        for name, (shape, dt) in zip(WORK, sizes)
    }
    # Like production, the fallback set may be longer than its active prefix.
    var["sparse_dcp_fallback_work_indptr"] = torch.empty(
        sizes[1][0] + 256, dtype=sizes[1][1], device=device
    )
    ptr = torch.arange(rows + 1, dtype=torch.int32, device=device)
    for name, value in {
        "cu_seqlens_q": ptr,
        "sparse_cu_seqlens_q": ptr,
        "kv_indptr": ptr * 16,
        "sparse_kv_indptr": ptr * 8,
        "kv_last_page_lens": torch.ones(rows, dtype=torch.int32, device=device),
        "sparse_kv_last_page_lens": torch.ones(rows, dtype=torch.int32, device=device),
    }.items():
        var[name] = SimpleNamespace(gpu=value)
    builder.model_runner = SimpleNamespace(forward_vars=var)
    # What __init__ does right after it publishes the buffers.
    builder.sparse_dcp_fallback = builder._sparse_dcp_fallback_set()
    md = SimpleNamespace(
        max_seqlen_q=max_q,
        causal=True,
        kv_indices=None,
        **{
            name: value.gpu
            for name, value in var.items()
            if isinstance(value, SimpleNamespace)
        },
    )
    result = (
        builder._set_mla_persistent_worker_buffers_sparse_mtp(rows)
        if max_q > 1
        else builder.set_mla_persistent_worker_buffers(rows, 1)
    )
    md.__dict__.update(result)
    layer = ns["Attention"].__new__(ns["Attention"])
    if isinstance(layer, torch.nn.Module):
        torch.nn.Module.__init__(layer)
    layer.__dict__.update(
        num_heads=heads,
        dcp_kernel_num_heads=heads,
        kv_lora_rank=512 if device == "cuda" else 4,
        dtype=torch.bfloat16,
        use_seg_mla=False,
        use_triton_mla=False,
        kv_shuffled=False,
        is_sparse_mla=True,
        dcp_world_size=8,
        sparse_dcp_metadata_rebuild=True,
        owns_sparse_indexer=True,
        _template_geometry_checked=False,
        scale=0.25,
        _q_scale=torch.ones(1, device=device),
        _k_scale=torch.ones(1, device=device),
    )
    layer._pad_decode_query_heads = lambda x: x
    layer._restore_decode_query_heads = lambda x, _: x
    layer.decode_is_persistent = lambda: True
    return builder, md, layer


def selection(md, rows, seed, device="cpu"):
    lengths = (torch.arange(rows, device=device) + seed) % 5
    lengths[0] = 0
    md.dcp_sparse_kv_indptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).int()
    md.sparse_kv_indices = (
        (torch.arange(rows * 8, device=device) * 7 + seed) % 97
    ).int()
    return lengths


def reference(q, kv, md, rank, scale):
    out = torch.zeros((*q.shape[:2], rank), device=q.device)
    lse = torch.full(q.shape[:2], -torch.inf, device=q.device)
    ptr = md.dcp_sparse_kv_indptr.tolist()
    for row, (lo, hi) in enumerate(pairwise(ptr)):
        if hi > lo:
            keys = kv.float()[md.sparse_kv_indices[lo:hi].long()].reshape(
                -1, q.shape[-1]
            )
            scores = torch.einsum("hd,kd->hk", q[row].float(), keys) * scale
            lse[row] = torch.logsumexp(scores, -1)
            out[row] = torch.einsum(
                "hk,kd->hd", torch.exp(scores - lse[row, :, None]), keys[:, :rank]
            )
    return out, lse


@pytest.mark.parametrize("max_q,rows", [(1, 16), (8, 128), (8, 256)])
def test_three_owners_and_shared_layers_reuse_one_builder_plan(runtime, max_q, rows):
    _, md, layer = setup(runtime, rows, max_q)
    call = runtime["calls"][0]
    assert call[0] == 64 and torch.equal(call[1], torch.arange(rows + 1))
    assert call[2]["kv_granularity"] == 8 and call[2]["max_split_per_batch"] == 1
    torch.manual_seed(7)
    q, kv = torch.randn(rows + 2, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    for owner in range(3):
        live = selection(md, rows, owner) > 0
        for owns in (True, False):
            layer.owns_sparse_indexer = owns
            out, lse = layer._forward_decode(q, kv, md, return_lse=True)
            expected, expected_lse = reference(q[:rows], kv, md, 4, layer.scale)
            torch.testing.assert_close(
                out[:rows][live], expected[live].bfloat16(), atol=0.016, rtol=0.01
            )
            torch.testing.assert_close(lse[:rows][live], expected_lse[live])
    assert len(runtime["calls"]) == 1


def test_empty_partials_are_masked_by_the_dcp_merge(runtime):
    _, md, layer = setup(runtime)
    counts = selection(md, 16, 1)
    out, lse = layer._forward_decode(
        torch.randn(16, 64, 8).bfloat16(),
        torch.randn(97, 1, 8).bfloat16(),
        md,
        return_lse=True,
    )
    empty = counts == 0
    assert empty.any() and (lse[empty] == 12345).all()
    ns = {
        "torch": torch,
        # Stop at the collective boundary; the real merge must mask first.
        "cp_lse_ag_out_rs": lambda out, lse, group, ctx: (out, lse),
    }
    merge = methods(
        "atom/model_ops/dcp_ops.py", {"mask_empty_dcp_lse", "dcp_lse_merge"}, ns
    )["dcp_lse_merge"]
    merged_out, masked_lse = merge(
        out, lse, object(), backend="ag_rs", owned_counts=counts
    )
    assert merged_out is out  # No assumed value for unwritten empty outputs.
    assert torch.isneginf(masked_lse[empty]).all()
    torch.testing.assert_close(masked_lse[~empty], lse[~empty])
    assert (lse[empty] == 12345).all()  # The raw kernel partial stays undefined.


@pytest.mark.parametrize("max_q", [1, 8])
def test_fewer_query_rows_rebuild_into_the_fallback_set(runtime, max_q):
    _, md, layer = setup(runtime, 16, max_q)
    selection(md, 16, 1)
    prefix = "sparse_mtp_" if max_q > 1 else ""
    saved = [getattr(md, prefix + name).clone() for name in WORK]
    # An unpadded drafter: fewer query rows than the template plans.
    q, kv = torch.randn(12, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    layer._forward_decode(q, kv, md, return_lse=True)
    assert len(runtime["calls"]) == 2
    fallback = md.sparse_dcp_decode_plan[4]
    assert runtime["calls"][-1][3] is fallback[2]
    assert fallback[1].numel() == 257  # the active q_len=1 prefix
    for name, value in zip(WORK, saved):
        torch.testing.assert_close(getattr(md, prefix + name), value)
    live = selection(md, 16, 3) > 0
    layer.owns_sparse_indexer = False
    q = torch.randn(16, 64, 8).bfloat16()
    out, lse = layer._forward_decode(q, kv, md, return_lse=True)
    expected, expected_lse = reference(q, kv, md, 4, layer.scale)
    torch.testing.assert_close(
        out[live], expected[live].bfloat16(), atol=0.016, rtol=0.01
    )
    torch.testing.assert_close(lse[live], expected_lse[live])
    assert len(runtime["calls"]) == 2


@pytest.mark.parametrize("change", ["heads", "q_dtype", "kv_dtype"])
def test_consumer_must_match_its_template_geometry(runtime, change):
    _, md, layer = setup(runtime, 16, 1)
    selection(md, 16, 1)
    q, kv = torch.randn(16, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    q, kv = {"heads": (q[:, :32], kv), "q_dtype": (q.float(), kv)}.get(
        change, (q, kv.float())
    )
    with pytest.raises(AssertionError, match="differs from its template"):
        layer._forward_decode(q, kv, md, return_lse=True)


@pytest.mark.parametrize(
    "rows,groups,capacity",
    [(0, 256, 257), (257, 304, 305), (65, 64, 65), (16, 512, 257)],
)
def test_unqualified_capacity_keeps_layer_rebuild(runtime, rows, groups, capacity):
    builder, _, _ = setup(runtime, max(1, rows))
    runtime["get_mla_decode_fwd_max_splits"] = lambda *a: groups
    assert builder._sparse_dcp_decode_plan(rows, 64, torch.empty(capacity)) is None


@pytest.mark.parametrize(
    "native,supported", [(False, True), (True, None), (True, False)]
)
def test_unqualified_builder_keeps_existing_geometry(runtime, native, supported):
    runtime["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        native=native, supported=supported
    )
    _, md, layer = setup(runtime)
    assert md.sparse_dcp_decode_plan is None
    assert runtime["calls"][0][2]["kv_granularity"] == 16
    for owner in range(3):
        selection(md, 16, owner)
        layer._forward_decode(
            torch.randn(16, 64, 8).bfloat16(),
            torch.randn(97, 1, 8).bfloat16(),
            md,
            return_lse=True,
        )
    assert len(runtime["calls"]) == 4
    assert all(call[3] is md.work_info_set for call in runtime["calls"])


def test_template_floor_covers_only_measured_gfx950_geometry(runtime):
    floor = methods(
        "atom/model_ops/attentions/aiter_mla.py",
        {"sparse_dcp_decode_template_min_rows"},
        {"torch": torch},
    )["sparse_dcp_decode_template_min_rows"]
    gfx950, gfx942 = SimpleNamespace(arch="gfx950"), SimpleNamespace(arch="gfx942")
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    for heads in (96, 128):
        assert floor(gfx950, heads, bf16, bf16) == 32
        assert floor(gfx950, heads, fp8, fp8) == 16
    for unqualified in (
        (gfx942, 96, bf16, bf16),
        (gfx950, 64, bf16, bf16),
        (gfx950, 64, fp8, fp8),
        (gfx950, 96, bf16, fp8),
        (gfx950, 128, torch.float8_e4m3fnuz, torch.float8_e4m3fnuz),
    ):
        assert floor(*unqualified) is None
    runtime["sparse_dcp_decode_template_min_rows"] = floor
    runtime["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        arch="gfx950", native=True, supported=True
    )
    builder, _, _ = setup(runtime, 256, heads=96)
    capacity = torch.empty(257)
    assert builder._sparse_dcp_decode_plan(31, 96, capacity) is None
    assert builder._sparse_dcp_decode_plan(32, 96, capacity) is not None
    assert builder._sparse_dcp_decode_plan(256, 96, capacity) is not None
    assert builder._sparse_dcp_decode_plan(256, 64, capacity) is None


def test_verify_template_floor_reads_the_captured_width(runtime):
    runtime["sparse_dcp_decode_template_min_rows"] = methods(
        "atom/model_ops/attentions/aiter_mla.py",
        {"sparse_dcp_decode_template_min_rows"},
        {"torch": torch},
    )["sparse_dcp_decode_template_min_rows"]
    runtime["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        arch="gfx950", native=True, supported=True
    )
    # A graph captured at 32 verify rows patches; a 24-row replay must too.
    builder, md, _ = setup(runtime, 32, 4, heads=96, allocation_q=4)
    assert md.sparse_dcp_decode_plan[0] == 32
    replay = builder._set_mla_persistent_worker_buffers_sparse_mtp(24, 32)
    assert replay["sparse_dcp_decode_plan"][0] == 24
    assert int(replay["sparse_mtp_work_indptr"][-1]) == 24
    eager = builder._set_mla_persistent_worker_buffers_sparse_mtp(24)
    assert eager["sparse_dcp_decode_plan"] is None
    # A graph captured past the 256-row cap rebuilds; its replay must not template.
    capacity = torch.empty(257)
    assert builder._sparse_dcp_decode_plan(243, 96, capacity, 288) is None
    assert builder._sparse_dcp_decode_plan(243, 96, capacity) is not None


def test_finish_decode_plans_verify_at_the_captured_width():
    tree = ast.parse(
        (
            Path(__file__).parents[2] / "atom/model_ops/attentions/aiter_mla.py"
        ).read_text()
    )
    body = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "finish_decode"
    ]
    base = ast.Name("Base", ast.Load())
    cls = ast.ClassDef("Builder", [base], [], body[:1], [], type_params=[])
    calls = []

    class Base:
        def finish_decode(self, *a):
            pass

    ns = {"Base": Base, "kv_indices_generate_triton": lambda *a: None}
    code = compile(ast.fix_missing_locations(ast.Module([cls], [])), "x", "exec")
    exec(code, ns)  # noqa: S102 -- the real finish_decode body under stand-ins
    builder = ns["Builder"]()
    builder.__dict__.update(
        is_sparse=True,
        block_ratio=1,
        _attach_selection=lambda md: None,
        set_mla_persistent_worker_buffers=lambda *a, **kw: {},
        _set_mla_persistent_worker_buffers_sparse_mtp=lambda *a: calls.append(a) or {},
        _build_token_block_tables=lambda *a: None,
        _decode_index_rows=lambda *a: None,
        _mtp_index_rows=lambda rows: None,
    )
    batch = SimpleNamespace(
        total_seqs_num_decode=3, total_tokens_num_decode=12, total_tokens_num=12
    )
    md = SimpleNamespace(
        block_tables=None, kv_indices=None, kv_indptr=None, max_seqlen_k=1
    )
    # Three requests verify 4 tokens each in a graph captured for 4 requests.
    builder.finish_decode(batch, md, 4, 16, 4)
    assert calls == [(12, 16)]


def test_non_dcp_plans_keep_their_whole_work_indptr(runtime):
    builder, _, _ = setup(runtime)
    builder.sparse_dcp_metadata_rebuild = False
    runtime["_decode_groups"] = lambda *a: pytest.fail("queried AITER groups")
    work_indptr = torch.empty(1000)
    assert builder._active_work_indptr(work_indptr, 64, 2) is work_indptr


def test_next_step_refreshes_rows_without_reusing_old_template(runtime):
    builder, _, _ = setup(runtime, 128, 8)
    next_step = builder._set_mla_persistent_worker_buffers_sparse_mtp(7)
    assert next_step["sparse_dcp_decode_plan"][0] == 7
    assert next_step["sparse_mtp_num_tokens"] == 7
    assert int(next_step["sparse_mtp_work_indptr"][-1]) == 7
    assert len(runtime["calls"]) == 2
    updated = builder.set_mla_persistent_worker_buffers(7, 1, only_update=True)
    assert updated["sparse_dcp_decode_plan"] is None
    assert runtime["calls"][-1][2]["kv_granularity"] == 16


@pytest.mark.parametrize("heads,allocation_q", [(16, 4), (64, 8)])
def test_spec_allocation_covers_both_occupancies_and_publishes_active_prefix(
    runtime, heads, allocation_q
):
    runtime["get_mla_decode_fwd_max_splits"] = lambda h, q, *_: (
        512 if h * q == 64 else 256
    )
    dtype = torch.float8_e4m3fn
    builder, md, layer = setup(
        runtime, heads=heads, allocation_q=allocation_q, dtype=dtype
    )
    backing = builder.model_runner.forward_vars["work_indptr"]
    assert backing.numel() == 513
    backing.fill_(-12345)
    md.__dict__.update(builder.set_mla_persistent_worker_buffers(16, 1))
    groups = runtime["get_mla_decode_fwd_max_splits"](heads, 1)
    assert md.sparse_dcp_decode_plan is not None
    assert md.work_indptr.numel() == groups + 1
    assert int(md.work_indptr[-1]) == 16
    assert torch.all(backing[groups + 1 :] == -12345)
    selection(md, 16, 2)
    layer._forward_decode(
        torch.randn(16, heads, 8).to(dtype),
        torch.randn(97, 1, 8).to(dtype),
        md,
        return_lse=True,
    )
    assert len(runtime["calls"]) == 2


@pytest.mark.parametrize("heads,actual_q", [(64, 1), (64, 8), (16, 4), (16, 8)])
def test_every_planner_publishes_active_workers(runtime, heads, actual_q):
    runtime["get_mla_decode_fwd_max_splits"] = lambda h, q, *_: (
        512 if h * q == 64 else 256
    )
    fp8 = torch.float8_e4m3fn
    builder, _, _ = setup(runtime, heads=heads, allocation_q=8, dtype=fp8)
    var = builder.model_runner.forward_vars
    # Every configured width must fit all buffers, including an interior peak.
    for q_len in range(1, 9):
        sizes = runtime["get_mla_metadata_info_v1"](
            16, q_len, heads, fp8, fp8, is_sparse=True, fast_mode=True
        )
        for name, (shape, dtype) in zip(WORK, sizes, strict=True):
            dims = shape if isinstance(shape, tuple) else (shape,)
            assert all(a >= b for a, b in zip(var[name].shape, dims, strict=True))
            assert var[name].dtype == dtype
    var["cu_seqlens_q"].gpu = torch.arange(17, dtype=torch.int32) * actual_q
    backing = var["work_indptr"]
    backing.fill_(-12345)
    result = builder.set_mla_persistent_worker_buffers(16, actual_q)
    groups = runtime["get_mla_decode_fwd_max_splits"](heads, actual_q)
    assert (
        result["work_indptr"].numel() == groups + 1
    ), "unwritten capacity launches workers"
    assert torch.all(backing[groups + 1 :] == -12345)
    for name, buffer in zip(WORK, runtime["calls"][-1][4], strict=True):
        assert buffer is result[name] and buffer.data_ptr() == var[name].data_ptr()
    assert (result["sparse_dcp_decode_plan"] is not None) == (actual_q == 1)

    def update(*args, **kwargs):
        # The incremental updater reads the terminal entry of the original plan.
        assert kwargs["max_seqlen_qo"] == actual_q
        assert args[8].numel() == groups + 1 and int(args[8][-1]) == 16

    runtime["decode_update_mla_metadata_v1"] = update
    updated = builder.set_mla_persistent_worker_buffers(16, actual_q, only_update=True)
    assert updated["work_indptr"].numel() == groups + 1


@pytest.mark.parametrize(
    "native,supported", [(False, True), (True, None), (True, False)]
)
def test_unqualified_mtp_still_publishes_active_workers(runtime, native, supported):
    runtime["get_mla_decode_fwd_max_splits"] = lambda h, q, *_: (
        512 if h * q == 64 else 256
    )
    runtime["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        native=native, supported=supported
    )
    builder, _, _ = setup(runtime, heads=16, allocation_q=4, max_q=8)
    backing = builder.model_runner.forward_vars["sparse_mtp_work_indptr"]
    backing.fill_(-12345)
    result = builder._set_mla_persistent_worker_buffers_sparse_mtp(16)
    assert result["sparse_dcp_decode_plan"] is None
    assert result["sparse_mtp_work_indptr"].numel() == 257
    assert torch.all(backing[257:] == -12345)


def test_decode_ubatch_publishes_the_plan(runtime):
    builder, _, _ = setup(runtime)
    var = builder.model_runner.forward_vars
    var.update({"ub0_" + name: value for name, value in tuple(var.items())})
    path = Path(__file__).parents[2] / "atom/model_ops/attentions/aiter_mla.py"
    method = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "finish_ubatch"
    )
    cls = ast.ClassDef(
        name="Child",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=[method],
        decorator_list=[],
    )
    ns = {"Parent": type("Parent", (), {"finish_ubatch": lambda *a: None})}
    exec(  # noqa: S102 -- actual caller, with only its parent boundary stubbed
        compile(
            ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
            str(path),
            "exec",
        ),
        ns,
    )
    child = ns["Child"]()
    child.model_runner = builder.model_runner
    child.set_mla_persistent_worker_buffers = builder.set_mla_persistent_worker_buffers
    child._decode_index_rows = lambda *a, **kw: None
    child._mtp_index_rows = lambda *a: None
    md = SimpleNamespace()
    child.finish_ubatch(0, SimpleNamespace(running_bs=16, running_tokens=16), md, 1)
    assert md.sparse_dcp_decode_plan is not None
    assert md.work_indptr.data_ptr() == var["ub0_work_indptr"].data_ptr()


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)
@pytest.mark.parametrize("max_q,rows", [(1, 32), (8, 128), (8, 256)])
@pytest.mark.parametrize("dtype_name", ["bf16", "fp8"])
@pytest.mark.parametrize("heads", [96, 128])
def test_native_decode_and_graph_against_direct_attention(
    heads, max_q, rows, dtype_name, monkeypatch
):
    from aiter import dtypes, get_mla_decode_shape_support, get_mla_metadata_info_v1

    from atom.model_ops import attention_mla
    from atom.model_ops.attentions import aiter_mla

    dtype = dtypes.fp8 if dtype_name == "fp8" else torch.bfloat16
    if dtype_name == "fp8" and rows == 256:
        # Main's split rebuild, the FP8 oracle, drops live rows at 256
        # (https://github.com/wuhuikx/LLM-Booster/issues/570).
        pytest.skip("no FP8 oracle at 256 rows")
    support = get_mla_decode_shape_support(
        heads, 1, dtype, dtype, persistent=True, return_lse=True, page_size=1
    )
    if support.arch != "gfx950":
        pytest.skip(f"decode templates are measured on gfx950 only: {support.arch}")
    sizes = get_mla_metadata_info_v1(rows, 1, heads, dtype, dtype, is_sparse=True)
    ns = {
        "Builder": aiter_mla.AiterMLAMetadataBuilder,
        "Attention": attention_mla.MLAAttention,
    }
    builds = []
    original = aiter_mla.get_mla_metadata_v1

    def build(*a, **kw):
        builds.append(1)
        return original(*a, **kw)

    monkeypatch.setattr(aiter_mla, "get_mla_metadata_v1", build)
    _, md, layer = setup(ns, rows, max_q, dtype, "cuda", sizes, heads=heads)
    prefix = "sparse_mtp_" if max_q > 1 else ""
    # Measured gfx950 geometry at or above its floor: the template must qualify.
    assert md.sparse_dcp_decode_plan is not None, support
    wi = getattr(md, prefix + "work_indptr")
    assert int(wi[-1]) == rows and int((wi[1:] - wi[:-1]).max()) == 1
    # Main's path on the same inputs: no template, so the owner layer rebuilds.
    main = SimpleNamespace(**vars(md))
    for name in WORK:
        setattr(main, prefix + name, torch.empty_like(getattr(md, prefix + name)))
    main.sparse_dcp_decode_plan = None
    rebuilds = []
    rebuild = attention_mla.get_mla_metadata_v1
    monkeypatch.setattr(
        attention_mla,
        "get_mla_metadata_v1",
        lambda *a, **kw: (rebuilds.append(1), rebuild(*a, **kw))[1],
    )
    torch.manual_seed(92)
    q = (torch.randn(rows + 2, heads, 576, device="cuda") / 4).to(dtype)
    kv = (torch.randn(97, 1, 576, device="cuda") / 4).to(dtype)
    layer.scale = 576**-0.5
    selection(md, rows, 0, "cuda")
    main.dcp_sparse_kv_indptr = md.dcp_sparse_kv_indptr
    main.sparse_kv_indices = md.sparse_kv_indices
    layer._forward_decode(q, kv, md, return_lse=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = layer._forward_decode(q, kv, md, return_lse=True)
    assert not rebuilds, "layer rebuilt native plan"
    for owner in range(3):
        next_md = SimpleNamespace()
        selection(next_md, rows, owner, "cuda")
        md.dcp_sparse_kv_indptr.copy_(next_md.dcp_sparse_kv_indptr)
        md.sparse_kv_indices.copy_(next_md.sparse_kv_indices)
        graph.replay()
        # Raw empty-rank partials may be NaN; the DCP merge uses owned counts
        # to drop them. Check every live row, including those following empties.
        live = md.dcp_sparse_kv_indptr.diff() > 0
        if dtype == torch.bfloat16:
            expected, expected_lse = reference(q[:rows], kv, md, 512, layer.scale)
        else:
            # FP8 kernels round P, so FP32 is no oracle; the template must
            # match main's per-layer rebuild on identical inputs instead.
            expected, expected_lse = layer._forward_decode(q, kv, main, return_lse=True)
            expected, expected_lse = expected[:rows], expected_lse[:rows]
        torch.testing.assert_close(
            out[:rows][live].float(), expected[live].float(), atol=0.015, rtol=0.03
        )
        torch.testing.assert_close(
            lse[:rows][live], expected_lse[live], atol=0.02, rtol=0.01
        )
    assert len(builds) == 1


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)
@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("heads", [96, 128])
def test_fp8_template_with_many_keys_per_row(heads, rows):
    """FP8 rows of 1-256 keys, so main's split rebuild has several items a row.

    Tolerance: q and kv are already FP8, and the FP32 reference uses those same
    values, so the kernel's remaining rounding is P = softmax weights cast to
    e4m3 before PV (the normalizer stays FP32). e4m3 keeps 3 mantissa bits, so
    a normal weight is off by at most 2**-4 of itself, and the output, a convex
    combination of value rows, by at most 2**-4 * max|v| per element. Weights
    below e4m3's smallest normal (2**-6) are off by up to 2**-10 absolute
    instead, which this bound does not cover: with many small weights the
    atol is an empirical bound, not a proof. LSE is formed from FP32 scores
    and keeps the BF16 tolerance.
    """
    from aiter import dtypes, get_mla_decode_shape_support, get_mla_metadata_info_v1

    from atom.model_ops import attention_mla
    from atom.model_ops.attentions import aiter_mla

    dtype = dtypes.fp8
    support = get_mla_decode_shape_support(
        heads, 1, dtype, dtype, persistent=True, return_lse=True, page_size=1
    )
    if support.arch != "gfx950":
        pytest.skip(f"decode templates are measured on gfx950 only: {support.arch}")
    sizes = get_mla_metadata_info_v1(rows, 1, heads, dtype, dtype, is_sparse=True)
    ns = {
        "Builder": aiter_mla.AiterMLAMetadataBuilder,
        "Attention": attention_mla.MLAAttention,
    }
    _, md, layer = setup(ns, rows, 1, dtype, "cuda", sizes, heads=heads)
    assert md.sparse_dcp_decode_plan is not None, support
    main = SimpleNamespace(**vars(md))
    for name in WORK:
        setattr(main, name, torch.empty_like(getattr(md, name)))
    main.sparse_dcp_decode_plan = None
    torch.manual_seed(93)
    q = (torch.randn(rows, heads, 576, device="cuda") / 4).to(dtype)
    kv = (torch.randn(4096, 1, 576, device="cuda") / 4).to(dtype)
    layer.scale = 576**-0.5
    lengths = (torch.arange(rows, device="cuda") * 37 + 19) % 256 + 1
    lengths[[0, 5, rows // 2]] = 0
    ptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).int()
    keys = torch.arange(int(ptr[-1]), device="cuda")
    owner = torch.repeat_interleave(torch.arange(rows, device="cuda"), lengths)
    md.dcp_sparse_kv_indptr = main.dcp_sparse_kv_indptr = ptr
    md.sparse_kv_indices = main.sparse_kv_indices = (
        (keys - ptr[owner]) * 17 + owner * 31
    ).int() % 4096
    out, lse = layer._forward_decode(q, kv, md, return_lse=True)
    live = lengths > 0
    expected, expected_lse = reference(q, kv, md, 512, layer.scale)
    atol = 2**-4 * float(kv.float()[..., :512].abs().max())
    torch.testing.assert_close(out[live].float(), expected[live], atol=atol, rtol=0)
    torch.testing.assert_close(lse[live], expected_lse[live], atol=0.02, rtol=0.01)
    if rows < 256:  # main's split rebuild drops live rows at 256 (LLM-Booster#570)
        ref, ref_lse = layer._forward_decode(q, kv, main, return_lse=True)
        assert int(main.work_indptr[-1]) > int(live.sum())  # rows really split
        torch.testing.assert_close(
            # Each side is within atol of FP32, so within 2 * atol of each other.
            out[live].float(),
            ref[live].float(),
            atol=2 * atol,
            rtol=0,
        )
        torch.testing.assert_close(lse[live], ref_lse[live], atol=0.02, rtol=0.01)
