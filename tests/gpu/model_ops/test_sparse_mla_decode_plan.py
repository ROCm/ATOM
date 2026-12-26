# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The native sparse DCP decode plan run on the GPU: its decode and graph
replay against direct attention, and its FP8 template on many keys a row.
The plan's host logic is checked on CPU in
tests/model_ops/test_sparse_mla_decode_plan.py, whose setup this reuses."""

from types import SimpleNamespace

import pytest
import torch
from aiter import dtypes, get_mla_decode_shape_support, get_mla_metadata_info_v1
from model_ops.test_sparse_mla_decode_plan import WORK, reference, selection, setup

from atom.model_ops import attention_mla
from atom.model_ops.attentions import aiter_mla

# decode templates are measured on gfx950 only
pytestmark = pytest.mark.arch("gfx950")


@pytest.mark.parametrize("max_q,rows", [(1, 32), (8, 128), (8, 256)])
@pytest.mark.parametrize("dtype_name", ["bf16", "fp8"])
@pytest.mark.parametrize("heads", [96, 128])
def test_native_decode_and_graph_against_direct_attention(
    heads, max_q, rows, dtype_name, monkeypatch
):
    dtype = dtypes.fp8 if dtype_name == "fp8" else torch.bfloat16
    if dtype_name == "fp8" and rows == 256:
        # Main's split rebuild, the FP8 oracle, drops live rows at 256
        # (https://github.com/wuhuikx/LLM-Booster/issues/570).
        pytest.skip("no FP8 oracle at 256 rows")
    support = get_mla_decode_shape_support(
        heads, 1, dtype, dtype, persistent=True, return_lse=True, page_size=1
    )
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
    dtype = dtypes.fp8
    support = get_mla_decode_shape_support(
        heads, 1, dtype, dtype, persistent=True, return_lse=True, page_size=1
    )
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


@pytest.mark.parametrize("max_q", [1, 8])
@pytest.mark.parametrize("dtype_name", ["bf16", "fp8"])
@pytest.mark.parametrize("heads", [96, 128])
def test_head_split_and_no_reduce_against_whole_rows(
    heads, max_q, dtype_name, monkeypatch
):
    """On identical inputs: the whole-row template without AITER's reduce is
    bit-identical to it with the reduce, and the head-split template
    (ATOM_MLA_DCP_DECODE_HEAD_SPLIT, 16-head rows) matches the whole rows,
    eager and in a replayed graph."""
    dtype = dtypes.fp8 if dtype_name == "fp8" else torch.bfloat16
    rows = 32  # at the BF16 floor; 32 x 8 groups still fit one wave at 128 heads
    ns = {
        "Builder": aiter_mla.AiterMLAMetadataBuilder,
        "Attention": attention_mla.MLAAttention,
        "DecodeHeadSplit": aiter_mla.DecodeHeadSplit,
    }
    _, whole, layer = setup(ns, rows, max_q, dtype, "cuda", heads=heads)
    _, split, _ = setup(ns, rows, max_q, dtype, "cuda", heads=heads, head_split=True)
    assert whole.sparse_dcp_decode_plan[5] is None
    assert split.sparse_dcp_decode_plan[5].num_head_groups == heads // 16
    prefix = "sparse_mtp_" if max_q > 1 else ""
    assert int(getattr(split, prefix + "work_indptr")[-1]) == rows * heads // 16
    torch.manual_seed(94)
    q = (torch.randn(rows + 2, heads, 576, device="cuda") / 4).to(dtype)
    kv = (torch.randn(97, 1, 576, device="cuda") / 4).to(dtype)
    layer.scale = 576**-0.5

    selection(whole, rows, 0, "cuda")
    split.dcp_sparse_kv_indptr = whole.dcp_sparse_kv_indptr
    split.sparse_kv_indices = whole.sparse_kv_indices

    def select(owner):
        # In place: a replayed graph reads the captured tensors.
        picked = SimpleNamespace()
        selection(picked, rows, owner, "cuda")
        whole.dcp_sparse_kv_indptr.copy_(picked.dcp_sparse_kv_indptr)
        whole.sparse_kv_indices.copy_(picked.sparse_kv_indices)
        return whole.dcp_sparse_kv_indptr.diff() > 0

    live = select(0)
    no_reduce = layer._forward_decode(q, kv, whole, return_lse=True)
    decode = attention_mla.mla_decode_fwd
    with monkeypatch.context() as m:
        m.setattr(
            attention_mla,
            "mla_decode_fwd",
            lambda *a, **kw: decode(*a, **{**kw, "has_partials": True}),
        )
        reduced = layer._forward_decode(q, kv, whole, return_lse=True)
    for a, b in zip(no_reduce, reduced, strict=True):
        assert torch.equal(a[:rows][live].float(), b[:rows][live].float())

    layer._forward_decode(q, kv, split, return_lse=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = layer._forward_decode(q, kv, split, return_lse=True)
    for owner in range(3):
        live = select(owner)
        graph.replay()
        expected, expected_lse = layer._forward_decode(q, kv, whole, return_lse=True)
        torch.testing.assert_close(
            out[:rows][live].float(),
            expected[:rows][live].float(),
            atol=0.015,
            rtol=0.03,
        )
        torch.testing.assert_close(
            lse[:rows][live], expected_lse[:rows][live], atol=0.02, rtol=0.01
        )
        if dtype == torch.bfloat16:
            ref, ref_lse = reference(q[:rows], kv, split, 512, layer.scale)
            torch.testing.assert_close(
                out[:rows][live].float(), ref[live], atol=0.015, rtol=0.03
            )
            torch.testing.assert_close(lse[:rows][live], ref_lse[live])
