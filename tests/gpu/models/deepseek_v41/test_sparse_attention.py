# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unmodified V4 BF16 kernels with V4.1's dimensions and sparse inputs."""

import pytest
import torch

from atom.model_ops.v4_kernels import (
    sparse_attn_v4_paged_2src,
    sparse_attn_v4_paged_decode,
)
from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec
from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step


@pytest.mark.parametrize("length", [1, 2])
def test_v4_bf16_counts_sink_once_for_swa_and_global(small_config, length):
    """A row visible to both the window and the selection is attended once.

    With a zero query every score is equal, so the output is the mean of the
    attended values against one sink: 2 rows give 6*2/3 and 3 give 6*3/4. A
    row double-counted would move it.
    """
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    config = small_config
    config.head_dim = 512
    geo = V41PoolGeometry(
        1,
        ((0, 1),),
        32,
        config.sliding_window,
        512,
        32,
        layer_ratios=(1,),
        index_topk=1,
    )
    cache = PagedAttentionCache(geo, 8, 2, "cuda")
    cache.pages.view("main_0").fill_(6)
    spans = (
        PagedRequest(1, 0, 0, length, 0, (0, 1)),
        PagedRequest(2, 0, length, length, 1, (2, 3)),
    )
    step = begin_step(cache, spans)
    spec = LayerAttentionSpec(0, 1, AttentionMode.FULL, 0, 0)
    # Index row 0 for every query row: the same row its window already holds.
    step.selected[0] = torch.zeros(
        1, step.running_tokens, 1, device="cuda", dtype=torch.int32
    )
    q = torch.zeros(2 * length, 8, 512, dtype=torch.bfloat16, device="cuda")
    kv = torch.full((1, 2 * length, 512), 6.0, dtype=torch.bfloat16, device="cuda")
    sink = torch.zeros(8, device="cuda")
    prefix, pptr, second, sptr = cache.attention_indices(spec, step)
    if length == 1:
        cache.write_window(spec.layer_id, kv, step)
        source = cache.ring_view(spec.layer_id)
    else:
        source = kv.flatten(0, 1)
    output = sparse_attn_v4_paged_2src(
        q, cache.pool, prefix, pptr, source, second, sptr, sink, 512**-0.5
    )
    expected = torch.tensor(
        [4.0] if length == 1 else [4.0, 4.5], device="cuda", dtype=torch.bfloat16
    )
    expected = expected.repeat(2)[:, None, None].expand_as(output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("count", [192, 640])
def test_v4_bf16_sparse_attention_matches_independent_oracle(length, count):
    from tests.models.deepseek_v41.oracle_kernels import sparse_attn as oracle

    torch.manual_seed(512)
    batch, heads, dim = 2, 8, 512
    q = torch.randn(batch, length, heads, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(batch, count, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    selected = (
        torch.arange(count, device="cuda", dtype=torch.int32)
        .view(1, 1, -1)
        .expand(batch, length, -1)
        .contiguous()
    )
    expected = oracle(q, kv, sink, selected, dim**-0.5)
    bids = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
        length
    )
    prefix_count = count if length == 1 else count // 2
    prefix = (
        bids[:, None] * count
        + torch.arange(prefix_count, device="cuda", dtype=torch.int32)
    ).flatten()
    pptr = (
        torch.arange(batch * length + 1, device="cuda", dtype=torch.int32)
        * prefix_count
    )
    if length == 1:
        actual = sparse_attn_v4_paged_decode(
            q.flatten(0, 1), kv.flatten(0, 1), prefix, pptr, sink, dim**-0.5
        )
    else:
        extend = (
            bids[:, None] * count
            + torch.arange(prefix_count, count, device="cuda", dtype=torch.int32)
        ).flatten()
        eptr = torch.arange(batch * length + 1, device="cuda", dtype=torch.int32) * (
            count - prefix_count
        )
        actual = sparse_attn_v4_paged_2src(
            q.flatten(0, 1),
            kv.flatten(0, 1),
            prefix,
            pptr,
            kv.flatten(0, 1),
            extend,
            eptr,
            sink,
            dim**-0.5,
        )
    actual = actual.view_as(q)
    torch.testing.assert_close(actual, expected, rtol=1 / 64, atol=2**-10)
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 3e-3


@pytest.mark.parametrize("count", [192, 640])
def test_csa_split_kv_matches_the_unsplit_kernel(monkeypatch, count):
    """A few-token CSA step splits each row's keys over programs; the combine,
    sink included, gives the unsplit kernel's output."""
    from atom.model_ops.v4_kernels import paged_2src

    torch.manual_seed(7)
    batch, length, heads, dim = 2, 3, 8, 512
    q = torch.randn(batch * length, heads, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(batch * count, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    rows = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
        length
    )
    half = count // 2
    keys = torch.arange(count, device="cuda", dtype=torch.int32)
    prefix = (rows[:, None] * count + keys[:half]).flatten()
    extend = (rows[:, None] * count + keys[half:]).flatten()
    ptr = torch.arange(batch * length + 1, device="cuda", dtype=torch.int32)
    args = (
        q,
        kv,
        prefix,
        ptr * half,
        kv,
        extend,
        ptr * (count - half),
        sink,
        dim**-0.5,
    )

    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    chosen = []
    real = paged_2src._csa_num_splits
    monkeypatch.setattr(
        paged_2src,
        "_csa_num_splits",
        lambda *a: chosen.append(real(*a)) or chosen[-1],
    )
    split = paged_2src._sparse_attn_v4_paged_2src_triton(*args)
    assert chosen and chosen[-1] > 1
    monkeypatch.setattr(paged_2src, "_csa_num_splits", lambda *a: 1)
    whole = paged_2src._sparse_attn_v4_paged_2src_triton(*args)
    torch.testing.assert_close(split, whole, rtol=1 / 64, atol=2**-10)
    # A step with no tokens has no programs to split.
    assert real(0, 1, 640.0) == 1


def test_csa_rows_aiter_dispatch_boundaries(monkeypatch):
    """Which unsplit CSA calls go to aiter, and the fallback when aiter has no
    gfx942 two-source branch."""
    from atom.model_ops.v4_kernels import paged_2src

    calls = []

    def fake(*args, has_invalid, out):
        calls.append(has_invalid)
        return out

    monkeypatch.setattr(paged_2src, "pa_prefill_sparse", fake)
    monkeypatch.setattr(paged_2src, "_aiter_csa_rows_ok", None)
    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)

    def call(tokens=192, heads=16, dtype=torch.bfloat16, **change):
        q = change.get("q", torch.zeros(tokens, heads, 512, dtype=dtype))
        pool = change.get("pool", torch.zeros(4, 512, dtype=q.dtype))
        ids = change.get("ids", torch.zeros(1, dtype=torch.int32))
        ptr = change.get("ptr", torch.zeros(len(q) + 1, dtype=torch.int32))
        sink = change.get("sink", torch.zeros(q.shape[1]))
        out = torch.empty_like(q)
        args = (q, pool, ids, ptr, pool, ids, ptr, sink, 0.1, out)
        result = paged_2src._aiter_csa_rows(*args)
        assert result is None or result is out
        return result is not None

    assert call()
    assert calls == [True]
    for change in (
        {"tokens": 191},
        {"heads": 8},
        {"dtype": torch.float16},
        {"q": torch.zeros(192, 512, 16, dtype=torch.bfloat16).transpose(1, 2)},
        {"pool": torch.zeros(512, 4, dtype=torch.bfloat16).t()},
        {"ids": torch.zeros(1, 1, dtype=torch.int32)},
        {"ptr": torch.zeros(194, dtype=torch.int32)},
        {"sink": torch.zeros(17)},
    ):
        assert not call(**change), change
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 304)
    assert not call()
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx950")
    assert not call()
    assert calls == [True]

    def old_aiter(*args, **kwargs):
        calls.append("old")
        raise NotImplementedError("single-source kernel")

    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(paged_2src, "pa_prefill_sparse", old_aiter)
    monkeypatch.setattr(paged_2src, "_aiter_csa_rows_ok", None)
    assert not call()
    assert not call()
    assert calls == [True, "old"]


@pytest.mark.parametrize("tokens", [191, 192, 300])
def test_csa_rows_match_the_oracle_on_mi308x(monkeypatch, tokens):
    from atom.model_ops.v4_kernels import paged_2src
    from tests.models.deepseek_v41.oracle_kernels import sparse_attn as oracle

    if paged_2src.get_gfx_runtime() != "gfx942" or paged_2src._cu_count() != 80:
        pytest.skip("MI308X CSA routing")
    monkeypatch.setattr(paged_2src, "_aiter_csa_rows_ok", None)
    calls = []
    real = paged_2src.pa_prefill_sparse
    monkeypatch.setattr(
        paged_2src,
        "pa_prefill_sparse",
        lambda *a, **k: calls.append(k["has_invalid"]) or real(*a, **k),
    )
    torch.manual_seed(192)
    heads, dim, count, window = 16, 512, 640, 128
    q = torch.randn(tokens, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(tokens, count, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    keys = torch.arange(count, device="cuda", dtype=torch.int32)
    expected = oracle(
        q, kv, sink, keys.expand(tokens, 1, count).contiguous(), dim**-0.5
    )
    rows = torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None] * count
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    pool = kv.flatten(0, 1)
    actual = paged_2src._sparse_attn_v4_paged_2src_triton(
        q.flatten(0, 1),
        pool,
        (rows + keys[: count - window]).flatten(),
        ptr * (count - window),
        pool,
        (rows + keys[count - window :]).flatten(),
        ptr * window,
        sink,
        dim**-0.5,
    ).view_as(q)
    assert calls == ([True] if tokens >= 192 else [])
    torch.testing.assert_close(actual, expected, rtol=1 / 64, atol=2**-10)
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 3e-3
