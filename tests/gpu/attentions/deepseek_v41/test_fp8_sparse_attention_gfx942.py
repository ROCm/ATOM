# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 HIP FP8-KV split-KV sparse attention (decode) on a gfx942 GPU,
against V4's reference on the dequantized rows and against the Triton path.
Its dispatch policy and fallbacks that need no GPU are in
tests/attentions/deepseek_v41/test_fp8_sparse_attention_gfx942.py.

The kernel is built with hipcc on first use: a host without hipcc, or a build
that fails, fails these tests."""

import importlib

import pytest
import torch

pytestmark = pytest.mark.arch("gfx942")

DIM = 512
POOL_ROWS = 4096


@pytest.fixture(scope="module")
def fp8_sparse_attention():
    return importlib.import_module(
        "atom.model_ops.attentions.deepseek_v41.fp8_sparse_attention"
    )


@pytest.fixture(scope="module")
def hip():
    return importlib.import_module(
        "atom.model_ops.attentions.deepseek_v41.fp8_sparse_attention_gfx942"
    )


@pytest.fixture
def kernel(hip):
    assert hip._kernel() is not None, "hipcc could not build the kernel"


@pytest.fixture
def launches(hip, monkeypatch):
    names = []
    launch = hip._launch

    def spy(name, *args, **kwargs):
        names.append(name)
        return launch(name, *args, **kwargs)

    monkeypatch.setattr(hip, "_launch", spy)
    return names


def _rows(n):
    from atom.model_ops.blockscale import quantize_fp8

    values = quantize_fp8(torch.randn(n, DIM, device="cuda").bfloat16())
    return tuple(v.contiguous() for v in values)


def _case(tokens, heads, extend_rows):
    """Per-token CSA and SWA lists: empty, single, around the 16-key tile,
    the full top-k, and -1 holes."""
    prefix_cycle = [0, 1, 15, 16, 17, 37, 512, 300]
    extend_cycle = [128, 5, 0, 1, 128, 77, 33]
    prefix_counts = [prefix_cycle[t % len(prefix_cycle)] for t in range(tokens)]
    extend_counts = [extend_cycle[t % len(extend_cycle)] for t in range(tokens)]

    def lists(counts, rows):
        idx = torch.cat([torch.randperm(rows, device="cuda")[:n] for n in counts]).int()
        if idx.numel() > 3:
            idx[:: max(1, idx.numel() // 7)] = -1
        ptr = torch.tensor([0, *counts], device="cuda").cumsum(0).int()
        return idx, ptr

    pool, extend = _rows(POOL_ROWS), _rows(extend_rows)
    prefix, prefix_ptr = lists(prefix_counts, POOL_ROWS)
    second, second_ptr = lists(extend_counts, extend_rows)
    query = torch.randn(tokens, heads, DIM, device="cuda").bfloat16()
    sink = torch.randn(heads, device="cuda")
    return query, pool, prefix, prefix_ptr, extend, second, second_ptr, sink


def _reference(query, pool, prefix, prefix_ptr, extend, second, second_ptr, sink):
    from atom.model_ops.attentions.deepseek_v41 import fp8_attention
    from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src_reference

    return sparse_attn_v4_paged_2src_reference(
        query.float(),
        fp8_attention.dequantize_rows(*fp8_attention._split(pool, DIM)),
        prefix,
        prefix_ptr,
        fp8_attention.dequantize_rows(*fp8_attention._split(extend, DIM)),
        second,
        second_ptr,
        sink,
        DIM**-0.5,
    )


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize(
    "tokens, num_splits", [(6, None), (8, 20), (80, 2), (64, None)]
)
def test_hip_matches_reference_and_triton(
    fp8_sparse_attention, hip, monkeypatch, kernel, launches, heads, tokens, num_splits
):
    """Split counts the policy picks at both ends of the token range, and a
    forced 20-way split that leaves splits without keys."""
    torch.manual_seed(7)
    case = _case(tokens, heads, tokens + 128)
    args = (*case, DIM**-0.5)
    actual = fp8_sparse_attention.sparse_attn_v41_paged_2src_fp8kv(
        *args, num_splits=num_splits
    )
    assert launches == [hip._SPLIT]
    expected = _reference(*case)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)

    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "0")
    triton_out = fp8_sparse_attention.sparse_attn_v41_paged_2src_fp8kv(*args)
    assert launches == [hip._SPLIT]
    torch.testing.assert_close(actual.float(), triton_out.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "tokens, through_gather", [(8, False), (80, False), (80, True)]
)
def test_bf16_entry_with_a_decode_ring_reaches_hip(
    kernel, launches, hip, monkeypatch, tokens, through_gather
):
    """The production entry `sparse_attn_v41_paged_2src_bf16` over a decode's
    SWA ring (more ring rows than selected entries). 80 tokens is the width
    where V4's policy takes one split on an 80-CU device, so there the call
    goes through the gather and falls from it to the split kernel, where HIP
    takes it; on a device with more CUs, and for 8 tokens, it calls the split
    kernel directly. `through_gather` forces the gather route on any device."""
    from atom.model_ops.attentions.deepseek_v41 import fp8_attention

    gathered = []
    if through_gather:
        gather = fp8_attention.sparse_attn_v41_paged_2src_gather

        def spy(*args, **kwargs):
            gathered.append(True)
            return gather(*args, **kwargs)

        monkeypatch.setattr(fp8_attention, "_in_kernel", lambda *args: False)
        monkeypatch.setattr(fp8_attention, "sparse_attn_v41_paged_2src_gather", spy)
    torch.manual_seed(17)
    case = _case(tokens, 16, 8192)
    _, _, _, _, extend, second, _, _ = case
    assert extend[0].shape[0] > second.numel()
    actual = fp8_attention.sparse_attn_v41_paged_2src_bf16(*case, DIM**-0.5)
    assert gathered == ([True] if through_gather else [])
    assert launches == [hip._SPLIT]
    expected = _reference(*case)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "tokens, heads, num_splits",
    [
        (5, 16, None),
        (80, 16, 1),
        (200, 16, None),
        (1024, 16, None),
        (64, 32, None),
    ],
)
def test_outside_split_decode_keeps_triton(
    fp8_sparse_attention, kernel, launches, tokens, heads, num_splits
):
    """Below the token threshold, one split (prefill widths, as a captured
    token-graph bucket sends them here), or more heads than the kernel."""
    torch.manual_seed(11)
    case = _case(tokens, heads, tokens + 128)
    actual = fp8_sparse_attention.sparse_attn_v41_paged_2src_fp8kv(
        *case, DIM**-0.5, num_splits=num_splits
    )
    assert launches == []
    expected = _reference(*case)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_graph_replay_matches_eager(fp8_sparse_attention, hip, kernel, launches):
    torch.manual_seed(13)
    case = _case(8, 16, 136)
    args = (*case, DIM**-0.5)
    eager = fp8_sparse_attention.sparse_attn_v41_paged_2src_fp8kv(*args)
    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fp8_sparse_attention.sparse_attn_v41_paged_2src_fp8kv(*args, out=out)
    graph.replay()
    torch.cuda.synchronize()
    assert launches == [hip._SPLIT, hip._SPLIT]
    torch.testing.assert_close(out, eager, atol=0, rtol=0)
