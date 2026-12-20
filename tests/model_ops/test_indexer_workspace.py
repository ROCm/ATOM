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
    dense_band_rows,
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


@pytest.mark.parametrize("key_capacity", [10**6, 700, 300])
def test_dense_passes_list_each_requests_rows_and_pass_local_keys(key_capacity):
    """ATOM_DSA_PREFILL_DENSE_HIP: every request with rows, in order, its rows
    in the step and its keys relative to its pass; the packed plan unchanged."""
    rows, keys, plane = [5, 0, 9, 3, 12], [300, 120, 260, 30, 290], 1024
    row_cu = np.array([0, *itertools.accumulate(rows)])
    key_cu = np.array([0, *itertools.accumulate(keys)])
    ends = np.concatenate([np.arange(k - r, k) + 1 for r, k in zip(rows, keys)])
    args = (row_cu, key_cu, ends)
    packed = concat_passes(*args, np.zeros(29, np.int32), key_capacity, plane)
    dense = concat_passes(
        *args, np.zeros(29, np.int32), key_capacity, plane, dense=True
    )
    assert [p[:12] for p in dense] == [p[:12] for p in packed]
    assert all(p.requests == () for p in packed)
    listed = [req for p in dense for req in p.requests]
    expect = [
        (row_cu[r], row_cu[r + 1], key_cu[r], key_cu[r + 1])
        for r in range(len(rows))
        if rows[r]
    ]
    assert [(a, b) for a, b, _, _ in listed] == [(a, b) for a, b, _, _ in expect]
    for p in dense:
        for (a, b, c0, c1), r in zip(
            p.requests, [r for r in range(p.first, p.end) if rows[r]]
        ):
            assert (c0 + p.key_base, c1 + p.key_base) == (key_cu[r], key_cu[r + 1])
            assert 0 <= c0 < c1 <= p.keys
            assert ends[a:b].max() <= c1 - c0  # a row sees only its request's keys


def test_dense_passes_refuse_a_split_over_ranks():
    cu = np.array([0, 2])
    with pytest.raises(ValueError, match="dense indexer passes"):
        concat_passes(
            cu,
            np.array([0, 9]),
            np.array([8, 9], np.int32),
            np.zeros(2, np.int32),
            100,
            4096,
            0,
            2,
            dense=True,
        )


@pytest.mark.parametrize(
    "rows,keys,capacity,band",
    [
        (8192, 485_000, 384 << 20, 800),  # 830 fit, whole 32-row tiles
        (8192, 1 << 20, 384 << 20, 384),
        (100, 1000, 1 << 20, 100),  # the request in one band
        (8192, 3000, 1 << 14, 5),  # fewer than a tile fit: as many as fit
    ],
)
def test_dense_band_rows(rows, keys, capacity, band):
    got = dense_band_rows(rows, keys, capacity)
    assert got == band and got * keys <= capacity


@pytest.mark.parametrize(
    "rows,keys,capacity,fixed,per_row",
    [
        (8192, 131072, 384 << 20, 1 << 20, 32 << 10),  # 3072 rows -> fewer
        (8192, 1 << 20, 384 << 20, 1 << 20, 64 << 10),
        (96, 131072, 96 * 131072, 4096, 256),  # a plane of the band: shrinks
        (20, 1000, 1 << 20, 0, 4),  # small: rows already fit with the room
    ],
)
def test_dense_band_rows_leave_room_for_scratch(rows, keys, capacity, fixed, per_row):
    """With `scratch`, the band and its scratch (from a 256-byte boundary past
    the band's logits) fit the plane, in whole tiles, and no larger such band
    does."""

    def scratch(m):
        return fixed + m * per_row

    got = dense_band_rows(rows, keys, capacity, scratch)
    plain = dense_band_rows(rows, keys, capacity)
    assert 0 < got <= plain
    assert got * keys * 4 + 255 + scratch(got) <= capacity * 4
    assert got == plain or got % 32 == 0 or got < 32
    bigger = got + 32 if got >= 32 else got + 1
    if bigger <= plain:
        assert bigger * keys * 4 + 255 + scratch(bigger) > capacity * 4


def test_dense_band_rows_zero_when_no_row_fits_with_its_scratch():
    assert dense_band_rows(8, 1000, 1000, lambda m: 1) == 0


def test_dense_band_rows_refuses_a_row_wider_than_the_plane():
    with pytest.raises(ValueError, match="does not fit"):
        dense_band_rows(4, 5000, 4096)
