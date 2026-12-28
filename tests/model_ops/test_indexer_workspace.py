# SPDX-License-Identifier: MIT
"""The FP8 prefill key workspace and pass plan: host arithmetic, runnable
without AITER or a GPU. Packed bands: tests/models/deepseek_v41/test_indexer.py."""

import itertools

import numpy as np
import pytest
import torch

from atom.distributed.dcp_layout import dcp_local_index, dcp_owner_rank
from atom.model_ops.indexer.workspace import (
    ConcatKeyWorkspace,
    aligned_spans,
    concat_passes,
    dcp_gather_index,
    uniform_band_offsets,
)


@pytest.mark.parametrize("seed", range(4))
def test_key_workspace_holds_any_pass_and_never_grows(seed):
    """Views of held buffers, refused past capacity; under DCP8 (S=2) any pass
    within the key capacity fits the gathered buffer, shards padded."""
    ws = ConcatKeyWorkspace.for_config(1000, 24, 6, 2, torch.uint8, "cpu", 8, 2)
    held = ws.keys(ws.capacity)[0].data_ptr()
    assert all(ws.keys(n)[0].data_ptr() == held for n in range(8, ws.capacity, 64))
    with pytest.raises(ValueError, match="1025 keys exceed the 1024-key"):
        ws.keys(ws.capacity + 1)
    cuts = np.sort(np.random.default_rng(seed).integers(0, ws.capacity, 5))
    shards = -(-np.diff([0, *cuts, ws.capacity]) // 16) * 2
    assert ws.gathered(8 * int(shards.sum()))[1].dtype == torch.float32


@pytest.mark.parametrize("cuts", [[(0, 4)], [(0, 2), (2, 4)], [(0, 1), (1, 3), (3, 4)]])
def test_dcp_gathers_put_each_pass_of_shards_back_in_key_order(cuts):
    """Interleaved, padded shards (W=4, S=2): each pass's index takes its
    requests' keys out of their all-gather, every key once, in order."""
    world, interleave, lens = 4, 2, np.array([45, 17, 130, 3])
    g_cu = np.concatenate([[0], np.cumsum(lens)])
    cu_pad = np.concatenate([[0], np.cumsum(-(-lens // 8) * interleave)])
    for (first, end), g in zip(
        cuts, dcp_gather_index(cuts, g_cu, cu_pad, world, interleave)
    ):
        shards = np.full((world, g.local_total), -1)
        for r in range(first, end):
            pos = np.arange(lens[r])
            local = cu_pad[r] - cu_pad[first] + dcp_local_index(pos, world, interleave)
            shards[dcp_owner_rank(pos, world, interleave), local] = g_cu[r] + pos
        assert np.array_equal(g.local_cu, cu_pad[first : end + 1] - cu_pad[first])
        taken = shards.reshape(-1)[g.gather_index]
        assert np.array_equal(taken, np.arange(g_cu[first], g_cu[end]))


@pytest.mark.parametrize("world", [1, 2, 8])
@pytest.mark.parametrize("key_capacity", [10**6, 700, 300])
def test_passes_take_whole_requests_that_fit_split_over_every_rank(world, key_capacity):
    rows, keys, plane = [5, 0, 9, 3, 12], [300, 120, 260, 30, 290], 1024
    row_cu = np.array([0, *itertools.accumulate(rows)])
    key_cu = np.array([0, *itertools.accumulate(keys)])
    ends = np.concatenate([np.arange(k - r, k) + 1 for r, k in zip(rows, keys)])
    offsets = [np.full(row_cu[-1], -1, np.int32) for _ in range(world)]
    plans = [
        concat_passes(
            row_cu, key_cu, ends, offsets[rank], key_capacity, plane, rank, world
        )
        for rank in range(world)
    ]
    passes = plans[0]
    assert passes[0].first == 0 and passes[-1].end == len(keys)
    for p, nxt in zip(passes, [*passes[1:], None]):
        assert p.keys == key_cu[p.end] - key_cu[p.first] <= key_capacity
        assert p.key_base == key_cu[p.first] and p.row_base == row_cu[p.first]
        # the next request would not have fit
        assert nxt is None or key_cu[p.end + 1] - key_cu[p.first] > key_capacity
    for index, p in enumerate(passes):
        shares = [plan[index] for plan in plans]
        assert all(s[:6] == p[:6] and s.hi - s.lo <= p.stride for s in shares)
        covered = [row for s in shares for row in range(s.lo, s.hi)]
        assert covered == list(range(row_cu[p.first], row_cu[p.end]))
    for plan, rank_offsets in zip(plans, offsets):
        for p in plan:
            assert [r for b in p.bands for r in range(*b)] == list(range(p.lo, p.hi))
            for first, end in p.bands:
                spans = aligned_spans(ends[first:end].astype(np.int64))
                within = rank_offsets[first:end]
                assert np.array_equal(within, np.cumsum(spans) - spans)
                assert spans.sum() <= plane


def test_passes_refuse_a_request_past_the_key_workspace():
    cu, ends = np.array([0, 1, 2]), np.array([10, 400], np.int32)
    with pytest.raises(ValueError, match="request 1's 400 keys"):
        concat_passes(
            cu, np.array([0, 10, 410]), ends, np.zeros(2, np.int32), 300, 4096
        )


def _mix(seed):
    """Requests of a prefill pass: (new rows, context) with tails and long prompts."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 9))
    rows = rng.choice([0, 1, 17, 128, 640, 2300, 5000], count)
    ctx = rng.integers(rows.max() + 1, 200_000, count)
    row_cu = np.concatenate([[0], np.cumsum(rows)]).astype(np.int32)
    ends = [np.arange(c - r, c) + 1 for r, c in zip(rows, ctx)]
    return row_cu, np.concatenate(ends).astype(np.int32)


@pytest.mark.parametrize("capacity", [1 << 18, 384 << 20, 520_093_696])
@pytest.mark.parametrize("seed", range(12))
def test_uniform_bands_are_planes_that_hold_every_row(seed, capacity):
    row_cu, ends = _mix(seed)
    offsets = np.full(len(ends), -1, np.int32)
    bands, strides = uniform_band_offsets(ends, row_cu, capacity, offsets)
    assert [r for b in bands for r in range(*b)] == list(range(len(ends)))
    spans = aligned_spans(ends.astype(np.int64))
    for (first, end), stride in zip(bands, strides, strict=True):
        assert stride == spans[first:end].max() and stride % 64 == 0
        assert (end - first) * stride <= capacity
        assert np.array_equal(offsets[first:end], np.arange(end - first) * stride)
        if any(first < cut < end for cut in row_cu):  # more than one request's rows
            assert spans[first:end].sum() >= 0.875 * (end - first) * stride - 1


def test_uniform_bands_cost_few_more_launches_than_packed_ones():
    """Six 2,700-row requests near 130K tokens on the plane of a 1M model."""
    row_cu = np.arange(7) * 2700
    ctx = [131_000, 128_000, 122_500, 130_400, 118_000, 126_000]
    ends = np.concatenate([np.arange(c - 2700, c) + 1 for c in ctx]).astype(np.int32)
    plane, spare = 384 << 20, np.zeros(len(ends), np.int32)
    keys = np.concatenate([[0], np.cumsum(ctx)])
    plans = [
        concat_passes(row_cu, keys, ends, spare, 1 << 20, plane, uniform=uniform)[0]
        for uniform in (False, True)
    ]
    assert plans[0].strides is None and len(plans[1].strides) == len(plans[1].bands)
    assert len(plans[1].bands) <= len(plans[0].bands) + 2


def test_uniform_bands_refuse_a_split_and_a_row_past_the_plane():
    cu, ends = np.array([0, 2]), np.array([100, 4097], np.int32)
    with pytest.raises(ValueError, match="one rank"):
        concat_passes(cu, cu, ends, ends, 10, 10, 0, 2, uniform=True)
    with pytest.raises(ValueError, match="exceeds the 4096-element"):
        uniform_band_offsets(ends, cu, 4096, np.zeros(2, np.int32))
