# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP8 cache on the GPU: AITER sparse attention over the contiguous FP8
source planes against its dequantized reference, and the BF16-query
attention over the same planes against V4's."""

import functools

import pytest
import torch


@pytest.mark.arch("gfx950")  # mla_sparse_prefill_v41 is gfx950 only
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("planar", [False, True])
def test_v41_attention_matches_its_dequantized_reference(heads, planar):
    from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
        sparse_attn_v41_paged_2src,
        sparse_attn_v41_paged_2src_reference,
    )
    from atom.model_ops.attentions.deepseek_v41.packed_rows import pack_rows
    from atom.model_ops.blockscale import quantize_fp8

    torch.manual_seed(41)
    device, dim, tokens = "cuda", 512, 7

    def rows(n):
        values = quantize_fp8(torch.randn(n, dim, device=device).bfloat16())
        return tuple(v.contiguous() for v in values) if planar else pack_rows(*values)

    pool, extend = rows(4096), rows(tokens + 128)
    prefix_counts = [0, 1, 37, 512, 300, 64, 129]
    extend_counts = [128, 5, 0, 1, 128, 77, 33]
    prefix = torch.cat(
        [torch.randperm(4096, device=device)[:n] for n in prefix_counts]
    ).int()
    second = torch.cat(
        [torch.randperm(tokens + 128, device=device)[:n] for n in extend_counts]
    ).int()

    def indptr(counts):
        return torch.tensor([0, *counts], device=device).cumsum(0).int()

    query = quantize_fp8(torch.randn(tokens, heads, dim, device=device).bfloat16())
    sink = torch.randn(heads, device=device)
    args = (
        query,
        pool,
        prefix,
        indptr(prefix_counts),
        extend,
        second,
        indptr(extend_counts),
        sink,
        dim**-0.5,
    )
    actual = sparse_attn_v41_paged_2src(*args)
    expected = sparse_attn_v41_paged_2src_reference(*args)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "path",
    [
        "entry_split",
        "entry_whole",
        "in_kernel",
        "in_kernel_whole",
        "unique",
        "past_bound",
        "ring",
    ],
)
def test_v41_bf16_query_attention_matches_its_dequantized_reference(
    monkeypatch, heads, path
):
    """The BF16-query attention over MXFP8 planes (the path gfx942 takes)
    against V4's reference on the dequantized rows: the in-register kernel
    split and whole (the in-kernel sink, which graph capture reaches once a
    bucket fills the CUs), the prefill gather with its rows decoded once, the
    gather handing rows past the scratch bound and a decode-sized ring to the
    in-register kernel, and the BF16 entry, which takes the in-register
    kernel when V4 would split the keys and the gather otherwise. Eight heads
    is one TP8 rank of the 64-head Flash model."""
    from atom.model_ops.attentions.deepseek_v41 import fp8_attention
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src_reference

    torch.manual_seed(42)
    device, dim, tokens = "cuda", 512, 7

    def rows(n):
        values = quantize_fp8(torch.randn(n, dim, device=device).bfloat16())
        return tuple(v.contiguous() for v in values)

    # A source no larger than its selection is decoded whole (prefill); a
    # larger one is a ring (decode).
    extend_rows = 4096 if path == "ring" else tokens + 128
    pool, extend = rows(4096), rows(extend_rows)
    prefix_counts = [0, 1, 37, 512, 300, 64, 129]
    extend_counts = [128, 5, 0, 1, 128, 77, 33]
    prefix = torch.cat(
        [torch.randperm(4096, device=device)[:n] for n in prefix_counts]
    ).int()
    second = torch.cat(
        [torch.randperm(extend_rows, device=device)[:n] for n in extend_counts]
    ).int()

    def indptr(counts):
        return torch.tensor([0, *counts], device=device).cumsum(0).int()

    if path == "past_bound":
        # Fewer scratch rows than the step references.
        monkeypatch.setattr(fp8_attention, "_SCRATCH_ROWS", 256)
    query = torch.randn(tokens, heads, dim, device=device).bfloat16()
    sink = torch.randn(heads, device=device)
    args = (
        query,
        pool,
        prefix,
        indptr(prefix_counts),
        extend,
        second,
        indptr(extend_counts),
        sink,
        dim**-0.5,
    )
    taken = []
    for name in (
        "sparse_attn_v41_paged_2src_fp8kv",
        "sparse_attn_v41_paged_2src_gather",
    ):
        impl = getattr(fp8_attention, name)
        monkeypatch.setattr(
            fp8_attention,
            name,
            lambda *a, impl=impl, name=name, **kw: (
                taken.append(name) or impl(*a, **kw)
            ),
        )
    if path.startswith("entry"):
        # Seven tokens split on any real device; the split count is what the
        # entry's choice turns on.
        splits = 5 if path == "entry_split" else 1
        monkeypatch.setattr(fp8_attention, "_csa_num_splits", lambda *_: splits)
        attend = fp8_attention.sparse_attn_v41_paged_2src_bf16
    elif path == "in_kernel":
        attend = fp8_attention.sparse_attn_v41_paged_2src_fp8kv
    elif path == "in_kernel_whole":
        attend = functools.partial(
            fp8_attention.sparse_attn_v41_paged_2src_fp8kv, num_splits=1
        )
    else:
        attend = fp8_attention.sparse_attn_v41_paged_2src_gather
    actual = attend(*args)
    gather, in_kernel = (
        "sparse_attn_v41_paged_2src_gather",
        "sparse_attn_v41_paged_2src_fp8kv",
    )
    assert (
        taken
        == {
            "entry_split": [in_kernel],
            "entry_whole": [gather],
            "in_kernel": [in_kernel],
            "in_kernel_whole": [in_kernel],
            "unique": [gather],
            "past_bound": [gather, in_kernel],
            "ring": [gather, in_kernel],
        }[path]
    )
    expected = sparse_attn_v4_paged_2src_reference(
        query.float(),
        fp8_attention.dequantize_rows(*fp8_attention._split(pool, dim)),
        prefix,
        indptr(prefix_counts),
        fp8_attention.dequantize_rows(*fp8_attention._split(extend, dim)),
        second,
        indptr(extend_counts),
        sink,
        dim**-0.5,
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
