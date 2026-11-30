# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MORIIO_VERIFY's digests in bounded memory (round 7: a C192 decode
rank ran out of memory widening a whole request's PAGE rows to int64 at once).

The sliced digests must equal the whole-row ones bit for bit: each test keeps
the previous implementation as the reference and runs the new one with a
small slice, so rows span several slices and slices start off the weight
period. CPU tensors stand in for the device ones.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def conn_mod():
    with atom_under_stubs() as load:
        yield load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture
def small_slices(conn_mod, monkeypatch):
    """Slices of one weight period (65521 B), so a few blocks span several."""
    monkeypatch.setattr(conn_mod, "_DIGEST_CHUNK", 65521)
    monkeypatch.setattr(conn_mod, "_DIGEST_WEIGHTS", {})
    seen = []
    real = conn_mod._weighted_sum

    def spy(flat, offset=0):
        seen.append(flat.numel())
        return real(flat, offset)

    monkeypatch.setattr(conn_mod, "_weighted_sum", spy)
    return seen


def ref_byte_digests(rows):
    """The whole-row digest (the implementation before round 7)."""
    flat = [row.reshape(-1).view(torch.uint8) for row in rows]
    weights = torch.arange(max(r.numel() for r in flat), dtype=torch.int64) % 65521 + 1
    sums = [torch.sum(r.to(torch.int64) * weights[: r.numel()]) for r in flat]
    return [int(v) for v in torch.stack(sums).tolist()]


def _rand(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(
        0,
        256,
        (int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size(),),
        dtype=torch.uint8,
        generator=g,
    )
    return raw.view(dtype).reshape(shape)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.bfloat16, torch.float32, torch.int32]
)
@pytest.mark.parametrize("nbytes", [1, 65521, 65522, 3 * 65521 + 17, 400_000])
def test_byte_digests_equal_the_whole_row_ones(conn_mod, small_slices, dtype, nbytes):
    size = max(nbytes // torch.empty((), dtype=dtype).element_size(), 1)
    rows = [_rand((size,), dtype, 1), _rand((size // 2 + 1,), dtype, 2)]
    assert conn_mod._byte_digests(rows) == ref_byte_digests(rows)


def test_the_int64_widening_is_one_slice_at_a_time(conn_mod, small_slices, monkeypatch):
    """What runs a rank out of memory is the 8x widening; it never exceeds a
    slice, whatever the row."""
    row = _rand((5 * 65521 + 3,), torch.uint8, 9)
    want = ref_byte_digests([row])
    widened = []
    real_sum = torch.sum

    def spy_sum(x, *a, **k):
        widened.append(x.numel())
        return real_sum(x, *a, **k)

    monkeypatch.setattr(torch, "sum", spy_sum)
    assert conn_mod._byte_digests([row]) == want
    assert max(widened) <= 65521 and len(widened) == 6


def test_a_non_contiguous_row_digests_as_before(conn_mod, small_slices):
    state = _rand((4, 300, 50), torch.float32, 3).transpose(1, 2)
    assert conn_mod._byte_digests([state[2], state[1]]) == ref_byte_digests(
        [state[2], state[1]]
    )


@pytest.mark.parametrize("row_shape", [(1000,), (3, 5000), (40000,), (70000,)])
def test_a_selection_digests_as_the_selected_rows_did(
    conn_mod, small_slices, row_shape
):
    """Row sizes below, across and above one slice; ids out of order, repeated."""
    view = _rand((50, *row_shape), torch.bfloat16, 4)
    ids = torch.tensor([7, 3, 3, 49, 0, 12, 33, 8, 21], dtype=torch.int64)
    got = int(conn_mod._select_sum(view, ids))
    assert got == ref_byte_digests([view.index_select(0, ids)])[0]
    row_bytes = view[0].numel() * view.element_size()
    assert max(small_slices) <= max(65521, row_bytes)
    assert int(conn_mod._select_sum(view, ids[:0])) == 0


def _connector(conn_mod, views, shards):
    c = object.__new__(conn_mod.MoRIIOConnector)
    c._page_views = views
    c._page_regions = [
        (0, v[0].numel() * v.element_size(), f"r{i}", rank, world)
        for i, (v, (rank, world)) in enumerate(zip(views, shards))
    ]
    return c


@pytest.fixture
def page(conn_mod):
    views = [
        _rand((64, 128, 64), torch.float8_e4m3fn, 5).view(torch.uint8),  # 8 KB a block
        _rand((64, 128, 300), torch.bfloat16, 6),  # 75 KB a block: one a slice
        _rand((16, 128, 32), torch.uint8, 7),  # a 4-way sharded index plane
    ]
    return _connector(conn_mod, views, [(0, 1), (0, 1), (1, 4)])


BLOCKS = [5, 9, 13, 2, 33, 41, 40, 17, 61]


def test_page_digests_equal_the_whole_row_ones(conn_mod, small_slices, page):
    got = page._page_digests(BLOCKS)

    def units(blocks, world, rank):
        return torch.tensor(
            [b // world for b in blocks if b % world == rank], dtype=torch.int64
        )

    ref = []
    for blocks in (BLOCKS[:-1], BLOCKS[-1:]):
        rows = [
            v.index_select(0, units(blocks, e[4], e[3]))
            for v, e in zip(page._page_views, page._page_regions)
        ]
        ref.append(ref_byte_digests(rows))
    assert got == ref


def test_block_sums_equal_the_whole_row_ones(conn_mod, small_slices, page):
    ids = torch.tensor(BLOCKS, dtype=torch.int64)
    ref = torch.zeros(len(BLOCKS), dtype=torch.int64)
    for (rank, world), regions in page._page_shard_groups().items():
        held = (ids % world == rank).nonzero().flatten()
        if not held.numel():
            continue
        units = ids.index_select(0, held) // world
        for i in regions:
            rows = page._page_views[i].index_select(0, units)
            rows = rows.reshape(len(units), -1).view(torch.uint8).to(torch.int64)
            w = torch.arange(rows.shape[1], dtype=torch.int64) % 65521 + 1
            ref.index_add_(0, held, (rows * w).sum(1) * (2 * i + 1))
    assert page._block_sums(BLOCKS) == ref.tolist()


def test_plan_digests_equal_the_whole_row_ones(conn_mod, small_slices, page):
    views = page._page_views[:2]
    page._page_views = views
    cuts = [
        np.array([[0, 0, 4096], [6144, 0, 1024]], dtype=np.int64),
        np.array([[100, 0, 9000]], dtype=np.int64),
    ]
    plan = SimpleNamespace(cuts=[torch.as_tensor(c) for c in cuts], targets=[3, 4])
    got = page._plan_digests(plan, BLOCKS)
    rows = []
    for ids in (torch.tensor(BLOCKS[:-1]), torch.tensor(BLOCKS[-1:])):
        for view, cut in zip(views, plan.cuts):
            blocks = view.index_select(0, ids).flatten(1)
            rows.append(
                torch.cat([blocks[:, a : a + n] for a, _, n in cut.tolist()], 1)
            )
    ref = ref_byte_digests(rows)
    assert got == {"regions": [3, 4], "body": ref[:2], "tail": ref[2:]}
