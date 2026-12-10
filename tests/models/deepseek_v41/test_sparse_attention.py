# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unmodified V4 BF16 kernels with V4.1's dimensions and sparse inputs."""

import pytest
import torch
from conftest import require_gpu_stack

from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

require_gpu_stack("aiter", reason="the V4 kernels import the AITER runtime")

from atom.model_ops.v4_kernels import (
    sparse_attn_v4_paged_2src,
    sparse_attn_v4_paged_decode,
)
from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="ROCm GPU required"
)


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


@pytest.mark.parametrize(
    "tokens,prefix_count,extend_count",
    [
        (96, 512, 128),
        (191, 512, 128),
        (192, 512, 128),
        (1100, 512, 128),
        (1100, 100, 40),
    ],
)
def test_csa_unsplit_tile_on_gfx942_80cu_matches_the_generic_tile(
    monkeypatch, tokens, prefix_count, extend_count
):
    """Check the MI308X tile at small verify and large prefill widths."""
    from unittest.mock import MagicMock, Mock

    from atom.model_ops.attentions.deepseek_v41.packed_attention import (
        bf16_paged_attention,
    )
    from atom.model_ops.v4_kernels import paged_2src

    torch.manual_seed(13)
    heads, dim = 16, 512
    q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    pool = torch.randn(1 << 16, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    prefix = torch.randint(
        0, pool.shape[0], (tokens * prefix_count,), device="cuda", dtype=torch.int32
    )
    extend = torch.randint(
        0, tokens, (tokens * extend_count,), device="cuda", dtype=torch.int32
    )
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    args = (
        q,
        pool,
        prefix,
        ptr * prefix_count,
        kv,
        extend,
        ptr * extend_count,
        sink,
        dim**-0.5,
    )

    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx942")
    assert paged_2src._csa_num_splits(tokens, 1, prefix_count + extend_count) == 1
    monkeypatch.setattr(paged_2src, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(paged_2src.envs, "ATOM_FORCE_ATTN_TRITON", True)
    kernel = paged_2src._sparse_attn_v4_paged_2src_csa_kernel
    launch = Mock(wraps=kernel[(tokens, 1)])
    spy = MagicMock()
    spy.__getitem__.return_value = launch
    monkeypatch.setattr(paged_2src, "_sparse_attn_v4_paged_2src_csa_kernel", spy)
    mi308x = bf16_paged_attention(*args)
    generic = sparse_attn_v4_paged_2src(*args)
    knobs = ("BLOCK_K", "PREFIX_BLOCK_K", "num_warps", "waves_per_eu")
    assert [tuple(call.kwargs[k] for k in knobs) for call in launch.call_args_list] == [
        (16, 16, 2, 0) if tokens >= 192 else (32, 32, 4, 2),
        (32, 32, 4, 2),
    ]
    torch.testing.assert_close(mi308x, generic, rtol=1 / 64, atol=2**-10)


def test_csa_unsplit_warps_on_gfx942_80cu_keep_the_four_warp_output(monkeypatch):
    """MI308X's unsplit CSA kernel runs its 16-key tile on two warps; the tile,
    and so every reduction's order, is the four-warp kernel's: on MI308X the
    output is bit for bit the same, elsewhere it is within BF16 rounding."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.model_ops.v4_kernels import paged_2src

    torch.manual_seed(17)
    tokens, heads, dim, prefix_count, extend_count = 1100, 16, 512, 512, 128
    q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    pool = torch.randn(1 << 16, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    prefix = torch.randint(
        0, pool.shape[0], (tokens * prefix_count,), device="cuda", dtype=torch.int32
    )
    extend = torch.randint(
        0, tokens, (tokens * extend_count,), device="cuda", dtype=torch.int32
    )
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    args = (
        q,
        pool,
        prefix,
        ptr * prefix_count,
        kv,
        extend,
        ptr * extend_count,
        sink,
        dim**-0.5,
    )

    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx942")
    assert paged_2src._GFX942_80CU_CSA_NUM_WARPS == 2
    two = paged_2src._sparse_attn_v4_paged_2src_triton(
        *args, use_mi308x_unsplit_tile=True
    )
    monkeypatch.setattr(paged_2src, "_GFX942_80CU_CSA_NUM_WARPS", 4)
    four = paged_2src._sparse_attn_v4_paged_2src_triton(
        *args, use_mi308x_unsplit_tile=True
    )
    if get_gfx_runtime() == "gfx942":
        assert torch.equal(two, four)
    torch.testing.assert_close(two, four, rtol=1 / 64, atol=2**-10)


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("count", [192, 640])
def test_v4_bf16_sparse_attention_matches_independent_oracle(length, count):
    from .oracle_kernels import sparse_attn as oracle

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
