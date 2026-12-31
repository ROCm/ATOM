# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sparse decode's builder/consumer contract; CPU stubs stop at GPU operations."""

from __future__ import annotations

import logging
import os
import types
from itertools import pairwise
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_under_stubs

from atom.utils import envs

# The real modules, under the stand-ins unless already imported (a GPU host may
# return its real ones); tests only rebind their functions or monkeypatch them.
with atom_under_stubs() as load:
    stub_aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    stub_attention_mla = load("atom.model_ops.attention_mla")
    stub_dcp_ops = load("atom.model_ops.dcp_ops")
    stub_head_groups = load("atom.model_ops.attentions.sparse_mla_head_groups")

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
    "_head_split_sizes",
    "_make_decode_head_split",
    "_bind_decode_head_split",
    "_sparse_mtp_work_buffer_sizes",
    "_sparse_mtp_num_heads",
}
DECODE = {
    "_forward_decode",
    "decode",
    "decode_latent",
    "_sparse_dcp_decode_work_buffers",
    "_rebuild_sparse_dcp_persistent_metadata",
}


def methods(owner, names, namespace):
    """The real functions ``names`` of a module or class, rebound to read their
    globals from ``namespace``: production bodies over CPU stand-ins."""
    found = {}
    for name in names:
        real = vars(owner)[name]
        found[name] = types.FunctionType(
            real.__code__, namespace, name, real.__defaults__, real.__closure__
        )
        found[name].__kwdefaults__ = real.__kwdefaults__
    namespace.update(found)
    return found


@pytest.fixture
def runtime():
    ns = {
        "torch": torch,
        "PERSISTENT_WORK_BUFFERS": WORK,
        "_MLA_SPLIT_BUDGET_AUTO": -1,
        "_mla_seg_meta_kwargs": dict,
        "envs": SimpleNamespace(
            ATOM_MLA_PAGE_SIZE=1,
            ATOM_MLA_DCP_DECODE_HEAD_SPLIT=False,
        ),
        "SPARSE_MTP_PLAN_REUSE": False,
        # The builder's template registry, one per test.
        "sparse_mtp_templates": stub_aiter_mla.TemplatePlans(),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    }
    ns["get_mla_decode_shape_support"] = lambda *a, **kw: SimpleNamespace(
        native=True, supported=True
    )
    ns["get_mla_decode_fwd_max_splits"] = lambda *a: 256
    ns["_decode_groups"] = lambda *a: ns["get_mla_decode_fwd_max_splits"](*a)
    # Production caches these per geometry; stubs change mid-test, so call through.
    methods(stub_aiter_mla, {"_native_template_floor"}, ns)
    ns["_template_floor"] = lambda *a: ns["_native_template_floor"](*a)
    # Contract tests use small fake geometries; the measured floor has its own test.
    ns["sparse_dcp_decode_template_min_rows"] = lambda *a: 1
    ns.update(
        SPLIT_HEADS=stub_head_groups.SPLIT_HEADS,
        DECODE_TEMPLATE_MAX_ROWS=stub_head_groups.DECODE_TEMPLATE_MAX_ROWS,
        head_group_rows=stub_head_groups.head_group_rows,
        _widest_work_buffers=stub_aiter_mla._widest_work_buffers,
        logger=stub_head_groups.logger,
    )
    split = vars(stub_head_groups.DecodeHeadSplit)
    split_methods = methods(
        stub_head_groups.DecodeHeadSplit,
        {"__init__", "work_buffer_sizes", "bind", "groups_for", "rows"},
        ns,
    )
    split_methods["for_template"] = classmethod(
        types.FunctionType(split["for_template"].__func__.__code__, ns)
    )
    ns["DecodeHeadSplit"] = type("DecodeHeadSplit", (), split_methods)
    ns["Builder"] = type(
        "Builder", (), methods(stub_aiter_mla.AiterMLAMetadataBuilder, BUILD, ns)
    )
    ns["Attention"] = type(
        "Attention", (), methods(stub_attention_mla.MLAAttention, DECODE, ns)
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

    def patch(info, wi, ptr, rows, groups=1):
        count = int(wi[-1])
        ids = info[:count, 0].long()
        assert count <= rows and (ids < rows).all()
        ids //= groups
        info[:count, 4] = ptr[ids] - ptr[0]
        info[:count, 5] = ptr[ids + 1] - ptr[0]

    launches = []

    def launch(q, kv, out, qptr, ptr, indices, last, *a, **kw):
        launches.append((q.shape, kw.get("has_partials", True)))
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
        launches=launches,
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
    head_split=False,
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
    # Like production (max_num_batched_tokens long), room for split rows too.
    units = torch.arange(max(rows + 2, 256) * 8 + 1, dtype=torch.int32, device=device)
    builder.max_num_batched_tokens = units.numel() - 1
    flag = {"ATOM_MLA_DCP_DECODE_HEAD_SPLIT": "1" if head_split else "0"}
    if "envs" in ns:  # the CPU stand-ins
        ns["envs"].ATOM_MLA_DCP_DECODE_HEAD_SPLIT = head_split
    with mock.patch.dict(os.environ, flag):  # the real builder (GPU tests)
        builder.decode_head_split = builder._make_decode_head_split()
    mtp_sizes = sizes
    if sizes is None:
        sizes = builder._persistent_work_buffer_sizes(allocation_q)
        mtp_sizes = builder._sparse_mtp_work_buffer_sizes(allocation_q)
    var = {
        prefix + name: torch.empty(shape, dtype=dt, device=device)
        for prefix, plan in (
            ("", sizes),
            ("sparse_mtp_", mtp_sizes),
            ("sparse_dcp_fallback_", sizes),
        )
        for name, (shape, dt) in zip(WORK, plan)
    }
    # Like production, the fallback set may be longer than its active prefix.
    var["sparse_dcp_fallback_work_indptr"] = torch.empty(
        sizes[1][0] + 256, dtype=sizes[1][1], device=device
    )
    ptr = torch.arange(rows + 1, dtype=torch.int32, device=device)
    for name, value in {
        "cu_seqlens_q": ptr,
        "sparse_cu_seqlens_q": units,
        "kv_indptr": ptr * 16,
        "sparse_kv_indptr": ptr * 8,
        "kv_last_page_lens": torch.ones(rows, dtype=torch.int32, device=device),
        "sparse_kv_last_page_lens": torch.ones_like(units[1:]),
    }.items():
        var[name] = SimpleNamespace(gpu=value)
    builder.model_runner = SimpleNamespace(forward_vars=var)
    # What __init__ does right after it publishes the buffers.
    builder._bind_decode_head_split()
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
    merge = methods(stub_dcp_ops, {"mask_empty_dcp_lse", "dcp_lse_merge"}, ns)[
        "dcp_lse_merge"
    ]
    merged_out, masked_lse = merge(
        out, lse, object(), backend="ag_rs", owned_counts=counts
    )
    assert merged_out is out  # No assumed value for unwritten empty outputs.
    assert torch.isneginf(masked_lse[empty]).all()
    torch.testing.assert_close(masked_lse[~empty], lse[~empty])
    assert (lse[empty] == 12345).all()  # The raw kernel partial stays undefined.


@pytest.mark.parametrize("rebuild", [True, False])
def test_sparse_mtp_buffers_and_plan_take_one_head_count(runtime, rebuild):
    """The sparse MTP verify buffers are sized for the heads its plan takes:
    both read `_sparse_mtp_num_heads`."""
    builder, _, _ = setup(runtime, 16, 8)
    builder.sparse_dcp_metadata_rebuild = rebuild
    expected = 64 if rebuild else 16
    assert builder._sparse_mtp_num_heads() == expected
    sized, sizes = [], runtime["get_mla_metadata_info_v1"]
    runtime["get_mla_metadata_info_v1"] = lambda *a, **kw: (
        sized.append(a[2]) or sizes(*a, **kw)
    )
    builder._sparse_mtp_num_heads = lambda: 32
    builder._sparse_mtp_work_buffer_sizes(8)
    runtime["calls"].clear()
    builder._set_mla_persistent_worker_buffers_sparse_mtp(16)
    assert sized == [32] and [call[0] for call in runtime["calls"]] == [32]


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


def template_floor(fp8_rows=16):
    """The real floor, its FP8 rows as ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8 reads."""
    namespace = {
        "torch": torch,
        "envs": SimpleNamespace(ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8=fp8_rows),
    }
    return methods(stub_aiter_mla, {"sparse_dcp_decode_template_min_rows"}, namespace)[
        "sparse_dcp_decode_template_min_rows"
    ]


@pytest.mark.parametrize("value, rows", [(None, 16), ("16", 16), ("1", 1)])
def test_fp8_template_floor_is_16_unless_the_switch_sets_it(monkeypatch, value, rows):
    from atom.utils import envs

    name = "ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert envs.ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8 == rows
    floor = template_floor(envs.ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8)
    fp8 = torch.float8_e4m3fn
    assert floor(SimpleNamespace(arch="gfx950"), 96, fp8, fp8) == rows


def test_fp8_template_floor_switch_refuses_zero(monkeypatch):
    from atom.utils import envs

    monkeypatch.setenv("ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8", "0")
    with pytest.raises(ValueError):
        _ = envs.ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8


def test_template_floor_covers_only_measured_gfx950_geometry(runtime):
    floor = template_floor()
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
    runtime["sparse_dcp_decode_template_min_rows"] = template_floor()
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


def mla_layer(is_sparse, is_persistent):
    """A `static_forward_context` entry whose ``impl`` is an MLA layer; only
    what the persistent-decode scan reads is set."""
    impl = object.__new__(stub_aiter_mla.MLAAttention)
    impl.__dict__.update(
        is_sparse_mla=is_sparse, decode_is_persistent=lambda: is_persistent
    )
    return SimpleNamespace(impl=impl)


SPARSE, DENSE = True, False
PERSISTENT, NOT_PERSISTENT = True, False

# Which MLA layers a model runs, and whether a sparse verify then has a reader
# for the dense plan.
DENSE_PLAN_READERS = pytest.mark.parametrize(
    "layers,reads_dense",
    [
        # Every MLA layer sparse, the MTP layer included (GLM-5.x): no reader.
        ([(SPARSE, PERSISTENT), (SPARSE, PERSISTENT)], False),
        ([(DENSE, PERSISTENT)], True),
        ([(DENSE, NOT_PERSISTENT)], False),
        ([(SPARSE, PERSISTENT), (DENSE, PERSISTENT)], True),
        ([(SPARSE, PERSISTENT), (DENSE, NOT_PERSISTENT)], False),
    ],
    ids=["all-sparse", "dense", "dense-not-persistent", "mixed", "mixed-no-reader"],
)


def layer_scan_runner(layers, **fields):
    """A model runner whose `static_forward_context` holds the MLA ``layers``
    (each ``(is_sparse, is_persistent)``) the real scan reads, beside a module
    with no attention and an attention that is not MLA. The latter answers as
    a dense layer on the persistent kernel would: only its type keeps it out."""
    not_mla = SimpleNamespace(is_sparse_mla=False, decode_is_persistent=lambda: True)
    forward_context = {
        "model.embed_tokens": SimpleNamespace(impl=None),
        "model.layers.0.linear_attn": SimpleNamespace(impl=not_mla),
    }
    for index, (is_sparse, is_persistent) in enumerate(layers, start=1):
        forward_context[f"model.layers.{index}.self_attn.attn"] = mla_layer(
            is_sparse, is_persistent
        )
    return SimpleNamespace(
        config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=forward_context)
        ),
        **fields,
    )


def verify_builder(layers, dense, sparse, forward_vars=None, **fields):
    """A sparse MTP builder over `layer_scan_runner` (``layers``, and the
    runner's ``forward_vars``) whose dense and sparse plan calls append their
    arguments to ``dense`` and ``sparse``; selection and index rows are no-ops.
    ``fields`` add what the caller's own path reads (a step's ``block_ratio``,
    a capture's DCP and capture fields)."""
    builder = object.__new__(stub_aiter_mla.AiterMLAMetadataBuilder)
    builder.__dict__.update(
        is_sparse=True,
        _attach_selection=lambda md: None,
        set_mla_persistent_worker_buffers=lambda *a, **kw: dense.append((a, kw)) or {},
        _set_mla_persistent_worker_buffers_sparse_mtp=lambda *a: sparse.append(a) or {},
        _build_token_block_tables=lambda *a: None,
        _decode_index_rows=lambda *a: None,
        _mtp_index_rows=lambda rows: None,
        **fields,
    )
    builder.model_runner = layer_scan_runner(layers, forward_vars=forward_vars)
    return builder


@DENSE_PLAN_READERS
def test_finish_decode_plans_verify_at_the_captured_width(
    monkeypatch, layers, reads_dense
):
    cls = stub_aiter_mla.AiterMLAMetadataBuilder
    # The real finish_decode, its parent and the KV-index kernel stubbed.
    monkeypatch.setattr(cls.__mro__[1], "finish_decode", lambda *a: None)
    monkeypatch.setattr(stub_aiter_mla, "kv_indices_generate_triton", lambda *a: None)
    sparse = []
    dense = []
    # Only a dense MLA layer on the persistent kernel reads the verify-width
    # dense plan; without one its buffers come unplanned.
    builder = verify_builder(
        layers, dense, sparse, block_ratio=1, _has_dense_mla_layer=True
    )
    batch = SimpleNamespace(
        total_seqs_num_decode=3,
        total_tokens_num_decode=12,
        total_tokens_num=12,
        is_dummy_run=False,
    )
    md = SimpleNamespace(
        block_tables=None, kv_indices=None, kv_indptr=None, max_seqlen_k=1
    )
    # Three requests verify 4 tokens each in a graph captured for 4 requests.
    builder.finish_decode(batch, md, 4, 16, 4)
    assert sparse == [(12, 16)]
    assert dense == [((4, 4), {"build": reads_dense})]


@DENSE_PLAN_READERS
def test_capture_plans_the_dense_verify_set_as_a_step_does(layers, reads_dense):
    bs, width = 4, 4
    num_tokens = bs * width
    var = {
        name: SimpleNamespace(gpu=torch.zeros(num_tokens + 1, dtype=torch.int32))
        for name in (
            "slot_mapping",
            "context_lens",
            "block_tables",
            "cu_seqlens_q",
            "kv_indptr",
            "kv_indices",
            "kv_last_page_lens",
            "sparse_kv_indptr",
            "sparse_cu_seqlens_q",
            "sparse_kv_last_page_lens",
            "batch_id_per_q_token",
        )
    }
    var["mtp_k"] = width - 1
    var["positions"] = SimpleNamespace(copy_to_gpu=lambda n: torch.zeros(n))
    sparse = []
    dense = []
    builder = verify_builder(
        layers,
        dense,
        sparse,
        forward_vars=var,
        dcp_world_size=1,
        _publishes_dcp_local_lens=False,
        _indexer_fp4=False,
        dtype_q=torch.bfloat16,
        kv_format=None,
        _check_metadata_writable=lambda *a: None,
        publish_capture_layout=lambda *a: None,
    )
    builder.build_for_cudagraph_capture(bs)
    # The graph's dense set is planned exactly where a verify step plans it.
    assert sparse == [(num_tokens,)]
    assert dense == [((bs, width), {"build": reads_dense})]


@pytest.mark.parametrize("max_q", [1, 4])
def test_unbuilt_plan_attaches_the_same_buffers_unplanned(runtime, max_q):
    builder, _, _ = setup(runtime, 16, max_q, allocation_q=4)
    num_planned = len(runtime["calls"])
    unbuilt = builder.set_mla_persistent_worker_buffers(16, max_q, build=False)
    assert len(runtime["calls"]) == num_planned
    built = builder.set_mla_persistent_worker_buffers(16, max_q)
    assert len(runtime["calls"]) == num_planned + 1
    assert unbuilt.keys() == built.keys()
    for name in WORK:
        assert unbuilt[name].data_ptr() == built[name].data_ptr()
        assert unbuilt[name].shape == built[name].shape
    # A single-token sparse DCP build returns its template; an unbuilt plan
    # has none to describe.
    assert (built["sparse_dcp_decode_plan"] is not None) == (max_q == 1)
    assert unbuilt["sparse_dcp_decode_plan"] is None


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


def test_decode_ubatch_publishes_the_plan(runtime, monkeypatch):
    builder, _, _ = setup(runtime)
    var = builder.model_runner.forward_vars
    # Separate ub0_ storage, so a plan written to the unprefixed buffers shows.
    var.update(
        {
            "ub0_" + name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in tuple(var.items())
        }
    )
    cls = stub_aiter_mla.AiterMLAMetadataBuilder
    # The real finish_ubatch, with only its parent boundary stubbed.
    monkeypatch.setattr(cls.__mro__[1], "finish_ubatch", lambda *a: None)
    child = object.__new__(cls)
    child.model_runner = builder.model_runner
    child.set_mla_persistent_worker_buffers = builder.set_mla_persistent_worker_buffers
    child._decode_index_rows = lambda *a, **kw: None
    child._mtp_index_rows = lambda *a: None
    md = SimpleNamespace()
    child.finish_ubatch(0, SimpleNamespace(running_bs=16, running_tokens=16), md, 1)
    assert md.sparse_dcp_decode_plan is not None
    assert md.work_indptr.data_ptr() == var["ub0_work_indptr"].data_ptr()


def _decode_all_owners(runtime, md, layer, rows, heads):
    """Three owner layers and their shared consumers on one plan, against the
    reference; the launches' (q shape, has_partials)."""
    torch.manual_seed(11)
    q, kv = torch.randn(rows, heads, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    runtime["launches"].clear()
    for owner in range(3):
        live = selection(md, rows, owner) > 0
        for owns in (True, False):
            layer.owns_sparse_indexer = owns
            out, lse = layer._forward_decode(q, kv, md, return_lse=True)
            expected, expected_lse = reference(q, kv, md, 4, layer.scale)
            torch.testing.assert_close(
                out[live], expected[live].bfloat16(), atol=0.016, rtol=0.01
            )
            torch.testing.assert_close(lse[live], expected_lse[live])
    return list(runtime["launches"])


def test_head_split_flag_default_off(monkeypatch):
    monkeypatch.delenv("ATOM_MLA_DCP_DECODE_HEAD_SPLIT", raising=False)
    assert envs.ATOM_MLA_DCP_DECODE_HEAD_SPLIT is False
    monkeypatch.setenv("ATOM_MLA_DCP_DECODE_HEAD_SPLIT", "1")
    assert envs.ATOM_MLA_DCP_DECODE_HEAD_SPLIT is True


@pytest.mark.parametrize("flag", [False, True])
def test_builder_makes_and_binds_the_split_only_under_its_flag(runtime, flag):
    builder, _, _ = setup(runtime, 16, head_split=flag)
    split = builder.decode_head_split
    if not flag:
        assert split is None
        return
    var = builder.model_runner.forward_vars
    assert (
        split.num_head_groups == 4
        and split.unit_qo_indptr is var["sparse_cu_seqlens_q"].gpu
    )
    assert split.unit_last_page_lens is var["sparse_kv_last_page_lens"].gpu
    # Off the rebuild (no whole-row template), the flag splits nothing.
    builder.sparse_dcp_metadata_rebuild = False
    assert builder._make_decode_head_split() is None


@pytest.mark.parametrize("max_q", [1, 8])
def test_head_split_plans_16_head_rows_once_and_decodes_whole_rows(runtime, max_q):
    # The 16-head kernel has its own workgroup count; the plan publishes it.
    runtime["get_mla_decode_fwd_max_splits"] = lambda h, *_: 512 if h == 16 else 256
    _, md, layer = setup(runtime, 16, max_q, head_split=True)
    heads, kvptr, kw = runtime["calls"][0][:3]
    # 64 heads a row: four rows of 16, each a unit row with its own workgroup.
    assert heads == 16 and torch.equal(kvptr, torch.arange(65))
    assert kw["max_split_per_batch"] == 1
    assert md.sparse_dcp_decode_plan[:2] == (16, 64)
    assert md.sparse_dcp_decode_plan[5].num_head_groups == 4
    prefix = "sparse_mtp_" if max_q > 1 else ""
    assert getattr(md, prefix + "work_indptr").numel() == 513
    launches = _decode_all_owners(runtime, md, layer, 16, 64)
    assert launches == [((64, 16, 8), False)] * 6
    assert len(runtime["calls"]) == 1


def test_head_split_is_off_by_default(runtime):
    _, md, layer = setup(runtime, 16)
    assert runtime["calls"][0][0] == 64 and md.sparse_dcp_decode_plan[5] is None
    launches = _decode_all_owners(runtime, md, layer, 16, 64)
    # The whole-row template has no split rows: no reduce launch.
    assert launches == [((16, 64, 8), False)] * 6


def test_head_split_replay_at_fewer_rows_than_captured(runtime):
    builder, md, layer = setup(runtime, 32, 4, head_split=True, allocation_q=4)
    # A graph captured at 32 verify rows replays 24: the split still holds.
    md.__dict__.update(builder._set_mla_persistent_worker_buffers_sparse_mtp(24, 32))
    assert (
        md.sparse_dcp_decode_plan[0] == 24
        and md.sparse_dcp_decode_plan[5].num_head_groups == 4
    )
    assert int(md.sparse_mtp_work_indptr[-1]) == 24 * 4
    torch.manual_seed(5)
    q, kv = torch.randn(32, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    live = selection(md, 32, 2)[:24] > 0
    runtime["launches"].clear()
    out, lse = layer._forward_decode(q, kv, md, return_lse=True)
    assert runtime["launches"] == [((128, 16, 8), False)]
    expected, expected_lse = reference(q, kv, md, 4, layer.scale)
    torch.testing.assert_close(
        out[:24][live], expected[:24][live].bfloat16(), atol=0.016, rtol=0.01
    )
    torch.testing.assert_close(lse[:24][live], expected_lse[:24][live])


def test_rebuilt_plans_keep_the_reduce(runtime):
    _, md, layer = setup(runtime, 16, head_split=True)
    selection(md, 16, 1)
    # An unpadded drafter rebuilds whole 64-head rows into the fallback set.
    q, kv = torch.randn(12, 64, 8).bfloat16(), torch.randn(97, 1, 8).bfloat16()
    layer._forward_decode(q, kv, md, return_lse=True)
    assert runtime["calls"][-1][0] == 64
    assert runtime["launches"] == [((12, 64, 8), True)]


@pytest.mark.parametrize(
    "rows,graph_rows,groups", [(64, None, 4), (65, None, 1), (40, 72, 1), (40, 64, 4)]
)
def test_head_split_fits_one_workgroup_a_row_at_the_captured_width(
    runtime, rows, graph_rows, groups
):
    builder, _, _ = setup(runtime, 128, head_split=True)
    capacity = torch.empty(257)
    plan = builder._sparse_dcp_decode_plan(rows, 64, capacity, graph_rows)
    assert plan[4] == groups


def test_head_split_keeps_the_template_row_bound_past_the_kernels_splits(runtime):
    # 512 max splits at 16 heads and a unit indptr wider than 400 rows: only
    # DECODE_TEMPLATE_MAX_ROWS keeps 100 rows of 64 heads from a 400-row split.
    runtime["get_mla_decode_fwd_max_splits"] = lambda h, *_: 512 if h == 16 else 256
    builder, _, _ = setup(runtime, 128, head_split=True)
    split = builder.decode_head_split
    assert split.unit_rows > 400 and split.groups_for(100) == 1
    plan = builder._sparse_dcp_decode_plan(100, 64, torch.empty(257))
    assert plan is not None and plan[4] == 1


@pytest.mark.parametrize("heads", [16, 40, 64])
def test_head_split_needs_whole_16_head_rows(runtime, heads):
    builder, _, _ = setup(runtime, 16, heads=heads, head_split=True)
    split = builder.decode_head_split
    assert (split and split.num_head_groups) == {64: 4}.get(heads)


def test_head_split_logs_each_planned_width_once(runtime, caplog):
    builder, _, _ = setup(runtime, 16, head_split=True)
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(2):
            builder._sparse_dcp_decode_plan(16, 64, torch.empty(257))
    assert [r.getMessage() for r in caplog.records] == [
        "MLA decode head split: 16 rows planned as 64 rows of 16 heads"
    ]


def test_head_split_needs_a_native_16_head_kernel(runtime):
    runtime["get_mla_decode_shape_support"] = lambda heads, *a, **kw: (
        SimpleNamespace(native=heads != 16, supported=True)
    )
    _, md, _ = setup(runtime, 16, head_split=True)
    assert md.sparse_dcp_decode_plan[5] is None and runtime["calls"][0][0] == 64


@pytest.mark.parametrize("max_q", [1, 4])
def test_work_buffers_hold_the_largest_head_split(runtime, max_q):
    builder, _, _ = setup(runtime, 32, max_q, head_split=True, allocation_q=max_q)
    var = builder.model_runner.forward_vars
    fp = torch.bfloat16
    for prefix, rows in (("", 32), ("sparse_mtp_", 32 * max_q)):
        if prefix and max_q == 1:
            continue
        split = runtime["get_mla_metadata_info_v1"](
            min(rows * 4, 256), 1, 16, fp, fp, is_sparse=True, fast_mode=True
        )
        for name, (shape, _) in zip(WORK, split, strict=True):
            dims = shape if isinstance(shape, tuple) else (shape,)
            held = var[prefix + name].shape
            assert all(a >= b for a, b in zip(held, dims, strict=True)), name
