# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for MooncakeConnector._block_runs (P->D whole-block descriptors)."""

import numpy as np
import pytest
from aiter_stub import stubbed_aiter

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous


def _connector(unit, chunk_units):
    """A connector whose regions of `unit`-byte blocks register in MR chunks
    of `chunk_units` blocks."""
    with stubbed_aiter():
        from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
            MooncakeConnector,
        )

    conn = object.__new__(MooncakeConnector)
    conn._MAX_RDMA_CHUNK_BYTES = unit * chunk_units
    return conn


def _descriptors(src_base, dst_base, s, d, unit, chunk_units):
    """What a region posts: one descriptor per run, as the executors build it."""
    s = np.asarray(s, np.int64)
    d = np.asarray(d, np.int64)
    rs, rd, cnt = _connector(unit, chunk_units)._block_runs(s, d, unit, {})
    return src_base + rs * unit, dst_base + rd * unit, cnt * unit


def _per_block(src_base, dst_base, s, d, unit):
    s = np.asarray(s, np.int64)
    d = np.asarray(d, np.int64)
    return src_base + s * unit, dst_base + d * unit, np.full(s.size, unit, np.int64)


def _expand(srcs, dsts, lens, unit):
    """Byte map dst_addr -> src_addr at unit granularity."""
    out = {}
    for s, d, n in zip(srcs.tolist(), dsts.tolist(), lens.tolist(), strict=True):
        assert n % unit == 0
        for k in range(n // unit):
            assert d + k * unit not in out
            out[d + k * unit] = s + k * unit
    return out


def test_empty():
    s, d, n = _descriptors(0, 0, [], [], 16, 4)
    assert s.size == d.size == n.size == 0


def test_fully_contiguous_one_descriptor():
    s, d, n = _descriptors(1000, 5000, range(10, 20), range(40, 50), 8, 1 << 20)
    assert s.tolist() == [1000 + 80]
    assert d.tolist() == [5000 + 320]
    assert n.tolist() == [80]


def test_breaks_on_either_side():
    # src contiguous but dst jumps; then both contiguous
    s, d, n = _descriptors(0, 0, [1, 2, 3, 4], [7, 8, 20, 21], 4, 1 << 20)
    assert n.tolist() == [8, 8]
    assert s.tolist() == [4, 12] and d.tolist() == [28, 80]


def test_reverse_order_not_merged():
    _, _, n = _descriptors(0, 0, [3, 2, 1], [3, 2, 1], 4, 1 << 20)
    assert n.tolist() == [4, 4, 4]


def test_chunk_boundary_splits_both_sides():
    # chunk of 4 blocks: ids 4, 8 start a chunk
    _, _, n = _descriptors(0, 0, [2, 3, 4, 5], [10, 11, 12, 13], 1, 4)
    assert n.tolist() == [2, 2]  # src id 4 starts a chunk
    _, _, n = _descriptors(0, 0, [5, 6, 7, 8], [1, 2, 3, 4], 1, 4)
    assert n.tolist() == [3, 1]  # dst id 4 (and src id 8) start a chunk


def test_a_missing_block_never_joins_a_run():
    # -1 + 1 is block 0, which starts a chunk on every region.
    s, d, n = _descriptors(0, 0, [-1, 0, 1], [5, 6, 7], 4, 1 << 20)
    assert n.tolist() == [4, 8]
    assert s.tolist() == [-4, 0] and d.tolist() == [20, 24]


def test_runs_are_computed_once_per_chunk_size():
    conn = _connector(16, 4)
    s = np.arange(6, dtype=np.int64)
    runs = {}
    first = conn._block_runs(s, s, 16, runs)
    assert conn._block_runs(s, s, 16, runs) is first
    assert [x.tolist() for x in first] == [[0, 4], [0, 4], [4, 2]]
    # Another width with the same chunk length in blocks shares the runs;
    # one with a longer chunk gets its own.
    assert conn._block_runs(s, s, 15, runs) is first
    wider = conn._block_runs(s, s, 8, runs)
    assert [x.tolist() for x in wider] == [[0], [0], [6]]
    assert len(runs) == 2


@pytest.mark.parametrize("seed", range(20))
def test_matches_reference_and_preserves_bytes(seed):
    rng = np.random.default_rng(seed)
    unit = int(rng.integers(1, 64)) * 16
    chunk = int(rng.integers(1, 40))
    n = int(rng.integers(1, 300))

    # runs of random length on each side
    def ids():
        out, cur = [], int(rng.integers(0, 1000))
        while len(out) < n:
            run = int(rng.integers(1, 12))
            out.extend(range(cur, cur + run))
            cur += run + int(rng.integers(0, 3)) * int(rng.integers(1, 50))
        return np.array(out[:n], np.int64)

    s_ids, d_ids = ids(), ids()
    if len(set(d_ids.tolist())) != n:
        return
    sb, db = 1 << 30, 1 << 40
    ref = _per_block(sb, db, s_ids, d_ids, unit)
    got = _descriptors(sb, db, s_ids, d_ids, unit, chunk)
    # same bytes to same places
    assert _expand(*got, unit) == _expand(*ref, unit)
    # never more descriptors than per-block: what merging the per-block byte
    # descriptors gives, with chunk splits on both sides
    split = (s_ids % chunk == 0) | (d_ids % chunk == 0)
    want = coalesce_contiguous(*ref, split)
    for a, b in zip(got, want, strict=True):
        assert a.tolist() == b.tolist()
    # no descriptor crosses a chunk boundary on either side
    for s, d, ln in zip(*got, strict=True):
        for base, a in ((sb, s), (db, d)):
            first = (a - base) // unit
            last = first + ln // unit - 1
            assert first // chunk == last // chunk


@pytest.mark.parametrize("ids", [[0, 1, 2, 3], [3, 1]])
def test_the_whole_block_path_posts_one_descriptor_per_run_and_mr_chunk(ids):
    """`_execute_block_transfer` (MHA/MLA block-only P/D) writes every block to
    the same bytes as before, one descriptor per run, never across an MR chunk."""
    import ctypes

    from atom.kv_transfer.disaggregation.types import KVTransferRegion

    widths, blocks = [576, 192], 4  # an MLA region and a narrower one
    rng = np.random.default_rng(0)
    src = [rng.integers(0, 256, w * blocks, np.uint8) for w in widths]
    dst = [np.zeros(w * blocks, np.uint8) for w in widths]
    # MR chunks of two blocks in the wide region; the narrow one is one chunk.
    conn = _connector(widths[0], 2)
    conn.__dict__.update(
        kv_caches_base_addr=[a.ctypes.data for a in src],
        _per_block_bytes_list=widths,
        _block_region_roles=["mla.kv", "draft"],
        _block_head_major_runs=(None, None),
        _block_unit_specs=None,
        _block_region_consumer_indices=None,
        _num_local_layers=2,
        _start_layer=0,
        pp_size=1,
        tp_size=1,
        dcp_size=1,
        _kv_staging=None,
        _MAX_RDMA_ENTRIES_PER_BATCH=4096,
    )
    posted = []

    def write(target, srcs, dsts, sizes, req_id, kind, **kwargs):
        for s, d, n in zip(srcs, dsts, sizes, strict=True):
            posted.append((s, d, n))
            ctypes.memmove(d, s, n)
        return True

    conn._rdma_write = write
    request = {
        "consumer_base_addrs": [a.ctypes.data for a in dst],
        "consumer_region_roles": ["mla.kv", "draft"],
        "consumer_block_bpb": widths,
    }
    dst_ids = list(range(len(ids)))
    assert conn._execute_block_transfer(request, "d", ids, dst_ids, "req")

    expected = 0
    for w, s_buf, d_buf in zip(widths, src, dst, strict=True):
        want = np.zeros_like(d_buf)
        for s, d in zip(ids, dst_ids):
            want[d * w : (d + 1) * w] = s_buf[s * w : (s + 1) * w]
        assert np.array_equal(d_buf, want)
        ends = np.cumsum(
            KVTransferRegion.chunk_sizes(w * blocks, w, conn._MAX_RDMA_CHUNK_BYTES)
        )
        mine = [p for p in posted if 0 <= p[1] - d_buf.ctypes.data < d_buf.size]
        for side, buf in ((0, s_buf), (1, d_buf)):
            for p in mine:
                first, last = p[side] - buf.ctypes.data, p[side] + p[2] - 1
                last -= buf.ctypes.data
                assert np.searchsorted(ends, first, "right") == np.searchsorted(
                    ends, last, "right"
                )
        expected += len(mine)
    assert len(posted) == expected
    # [0..3] -> [0..3]: two runs in the wide region (its MR chunk is two
    # blocks), one in the narrow one; [3, 1] stays one per block.
    assert len(posted) == (3 if ids == [0, 1, 2, 3] else 4)
