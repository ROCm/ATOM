# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unmodified V4 BF16 kernels with V4.1's dimensions and sparse inputs."""

import pytest
import torch
from conftest import require_gpu_stack

from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

require_gpu_stack("aiter", reason="the V4 kernels import the AITER runtime")

from atom.model_ops.attentions.deepseek_v41 import packed_attention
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
    assert real(0, 16, 640.0) == 1


def test_csa_split_table_is_gfx942_80cu_with_16_heads(monkeypatch):
    """Only measured MI308X BF16 capacities use the split table."""
    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    # DSpark verify widths (6 rows a request) and plain decode widths:
    # (splits, warps of the split kernel).
    widths = {
        1: (20, 4),
        5: (20, 4),
        6: (20, 4),
        12: (10, 4),
        24: (6, 4),
        48: (3, 4),
        64: (5, 2),
        72: (2, 4),
        96: (3, 2),
        120: (4, 2),
        121: (2, 2),
        144: (2, 2),
        160: (2, 2),
        161: (3, 2),
        192: (3, 2),
        193: (3, 2),
        213: (3, 2),
        214: (4, 2),
        240: (4, 2),
        241: (2, 2),
        288: (2, 2),
        384: (2, 2),
        1024: (2, 2),
    }

    def config(tokens, heads=16, prefix=512, extend=128, dtype=torch.bfloat16):
        q = torch.empty(tokens, heads, 512, dtype=dtype, device="meta")
        return packed_attention._csa_split_config(q, tokens * prefix, tokens * extend)

    for tokens, expected in widths.items():
        assert config(tokens) == expected
    for tokens in (0, 1025):
        assert config(tokens) is None
    for heads in (8, 32):
        assert config(96, heads=heads) is None
    for prefix, extend in ((56, 16), (64, 16), (624, 16), (511, 128), (512, 127)):
        assert config(96, prefix=prefix, extend=extend) is None
    assert config(96, dtype=torch.float16) is None
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 304)
    assert config(96) is None
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx950")
    assert config(96) is None


def _wide_verify_args(batch, seed, prefix_count=512, extend_count=128):
    """A DSpark verify of `batch` requests (6 rows each): 512 top-k rows in a
    paged pool and 128 window rows in the request's ring, a row."""
    torch.manual_seed(seed)
    length, heads, dim = 6, 16, 512
    tokens = batch * length
    q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    pool = torch.randn(1 << 16, dim, device="cuda", dtype=torch.bfloat16)
    ring = torch.randn(batch * 256, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    prefix = torch.randint(
        0, pool.shape[0], (tokens * prefix_count,), device="cuda", dtype=torch.int32
    )
    rows = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
        length
    )
    extend = (
        rows[:, None] * 256
        + torch.arange(extend_count, device="cuda", dtype=torch.int32)
    ).flatten()
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    return (
        q,
        pool,
        prefix,
        ptr * prefix_count,
        ring,
        extend,
        ptr * extend_count,
        sink,
        dim**-0.5,
    )


@pytest.mark.parametrize(
    "dtype,prefix,extend",
    [
        (torch.float16, 512, 128),
        (torch.bfloat16, 56, 16),
        (torch.bfloat16, 64, 16),
        (torch.bfloat16, 624, 16),
    ],
)
def test_csa_split_table_keeps_generic_dispatch(monkeypatch, dtype, prefix, extend):
    from atom.model_ops.v4_kernels import paged_2src

    args = list(
        _wide_verify_args(batch=16, seed=19, prefix_count=prefix, extend_count=extend)
    )
    for i in (0, 1, 4):
        args[i] = args[i].to(dtype)
    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    run = paged_2src._sparse_attn_v4_paged_2src_triton
    generic = run(*args)
    split = paged_2src._sparse_attn_v4_paged_2src_csa_split_kernel

    def unexpected_split(*args, **kwargs):
        pytest.fail("96 rows outside the table use the generic unsplit kernel")

    monkeypatch.setattr(split, "run", unexpected_split)
    assert torch.equal(
        run(*args, split_config=packed_attention._csa_split_config), generic
    )


@pytest.mark.parametrize("batch", [16, 64])
def test_csa_split_table_matches_the_unsplit_kernel_on_wide_verify(monkeypatch, batch):
    """A 96- or 384-row verify, split by the MI308X table, gives the unsplit
    kernel's output."""
    from atom.model_ops.v4_kernels import paged_2src

    args = _wide_verify_args(batch, 11)
    tokens = args[0].shape[0]
    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    config = packed_attention._csa_split_config(
        args[0], args[2].numel(), args[5].numel()
    )
    assert config[0] > 1
    assert paged_2src._csa_num_splits(tokens, 16, 640.0) == 1
    split = paged_2src._sparse_attn_v4_paged_2src_triton(
        *args, split_config=packed_attention._csa_split_config
    )
    whole = paged_2src._sparse_attn_v4_paged_2src_triton(*args)
    torch.testing.assert_close(split, whole, rtol=1 / 64, atol=2**-10)


@pytest.mark.parametrize(
    "batch,prefix,extend,splits,warps",
    [
        (1, 512, 128, 20, 4),
        (8, 512, 128, 3, 4),
        (16, 512, 128, 3, 2),
        (64, 512, 128, 2, 2),
        (10, 512, 128, 5, 2),
    ],
)
def test_csa_split_warps_on_gfx942_80cu_keep_the_four_warp_output(
    monkeypatch, batch, prefix, extend, splits, warps
):
    """MI308X's split table runs the split kernel on two warps for a 96- or
    384-row verify and on four for a 6- or 48-row one; the 16-key tile, and so
    every reduction's order, is the four-warp kernel's: on MI308X the output is
    bit for bit the same, elsewhere it is within BF16 rounding."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.model_ops.attentions.deepseek_v41.packed_attention import (
        bf16_paged_attention,
    )
    from atom.model_ops.v4_kernels import paged_2src

    monkeypatch.setattr(paged_2src, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(paged_2src.envs, "ATOM_FORCE_ATTN_TRITON", True)
    args = _wide_verify_args(batch, 19, prefix, extend)
    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    monkeypatch.setattr(paged_2src, "_cu_count", lambda: 80)
    launches = []
    kernel = paged_2src._sparse_attn_v4_paged_2src_csa_split_kernel
    run = kernel.run

    def record_launch(*args, **kwargs):
        launches.append((kwargs["NUM_SPLITS"], kwargs["num_warps"]))
        return run(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", record_launch)
    table = bf16_paged_attention(*args)
    monkeypatch.setattr(
        packed_attention,
        "_GFX942_80CU_SPLITS",
        tuple((width, s, 4) for width, s, _ in packed_attention._GFX942_80CU_SPLITS),
    )
    four = bf16_paged_attention(*args)
    assert launches == [(splits, warps), (splits, 4)]
    if (
        get_gfx_runtime() == "gfx942"
        and torch.cuda.get_device_properties(args[0].device).multi_processor_count == 80
    ):
        assert torch.equal(table, four)
    torch.testing.assert_close(table, four, rtol=1 / 64, atol=2**-10)


def test_csa_complete_tiles_check_both_live_lengths(monkeypatch):
    from atom.model_ops.v4_kernels import paged_2src

    args = list(_wide_verify_args(batch=8, seed=19))
    tokens = args[0].shape[0]
    for indices, indptr, lengths in (
        (2, 3, [512, 511, 0, 512, 511, 0]),
        (5, 6, [128, 128, 127, 0, 127, 0]),
    ):
        # Retain full graph buffer capacity even for ragged and empty rows.
        sizes = torch.tensor(lengths * (tokens // 6), device="cuda", dtype=torch.int32)
        args[indptr][1:] = sizes.cumsum(0)
        assert args[indices].numel() == tokens * max(lengths)

    monkeypatch.setattr(packed_attention, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(packed_attention, "_cu_count", lambda: 80)
    run = paged_2src._sparse_attn_v4_paged_2src_triton
    kernel = paged_2src._sparse_attn_v4_paged_2src_csa_split_kernel
    launch = kernel.run
    actual = run(*args, split_config=packed_attention._csa_split_config)

    def masked(*args, **kwargs):
        assert (kwargs["EXPECT_PREFIX"], kwargs["EXPECT_EXTEND"]) == (512, 128)
        kwargs.update(EXPECT_PREFIX=0, EXPECT_EXTEND=0)
        return launch(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", masked)
    expected = run(*args, split_config=packed_attention._csa_split_config)
    assert torch.equal(actual, expected)
