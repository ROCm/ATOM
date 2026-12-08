# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3 mono layer kernel's build-time layout (no GPU, no AITER)."""

from itertools import pairwise

import pytest

from atom.models.minimax_m3.mono import layout
from atom.models.minimax_m3.mono.config import (
    HEAD_DIM,
    HIDDEN,
    INTER,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    TOP_K,
    IndexHeads,
)
from atom.mono.plan.execution import BLOCKS
from atom.mono.plan.preshuffle import w8_offset

TOKEN_COUNTS = range(1, MAX_TOKENS + 1)


def _regions(table):
    """(name, start, end) of a ``PeerLayout`` in address order."""
    return sorted(
        ((name, off, off + n) for name, (off, n) in table.items()),
        key=lambda region: region[1],
    )


@pytest.mark.parametrize(
    "table",
    [layout.SCRATCH_OF[False], layout.SCRATCH_OF[True], layout.sym_layout(4)],
    ids=["scratch", "scratch_fused_shared", "sym"],
)
def test_regions_are_disjoint_nonempty_and_aligned(table):
    regions = _regions(table)
    for name, start, end in regions:
        assert start % 256 == 0, name
        assert end > start, name
    for (name, _, end), (_, start, _) in pairwise(regions):
        assert end <= start, name


def test_scratch_kinds_overlay_their_moe_regions():
    """Both kinds' tables are the buffer's offsets; each kind's extent (all a step
    zeroes, 16 B stores) ends at its own last region."""
    unfused, fused = layout.SCRATCH_OF[False], layout.SCRATCH_OF[True]
    extent = {
        k: t.extent(t, layout.SCRATCH_ALIGN) for k, t in layout.SCRATCH_OF.items()
    }
    for kind, table in layout.SCRATCH_OF.items():
        assert extent[kind] % 16 == 0
        assert all(layout.SCRATCH[n] == table.offset(n) for n in table)
    assert layout.SCRATCH_BYTES == max(extent.values())
    common = unfused.keys() & fused.keys()
    moe = lambda t: min(t.offset(n) for n in t if n not in common)
    assert moe(unfused) == moe(fused) >= max(layout.SCRATCH[n] for n in common)


@pytest.mark.parametrize("npes", [1, 2, 4, 8])
def test_symmetric_regions_hold_every_rank_and_token(npes):
    table = {
        name: end - start for name, start, end in _regions(layout.sym_layout(npes))
    }
    # (value, tag) pairs of two bf16 each: 4 bytes of payload per 8
    row_bytes = HIDDEN * 4
    assert table["attn"] >= npes * MAX_TOKENS * row_bytes
    assert table["ffn"] >= npes * MAX_TOKENS * row_bytes
    assert table["a_ag"] >= MAX_TOKENS * row_bytes
    assert table["ffn_ag"] >= MAX_TOKENS * row_bytes


@pytest.mark.parametrize("tokens", TOKEN_COUNTS)
def test_every_routed_up_gate_task_runs_once(tokens):
    total = sum(layout.ug_tasks_of(cta, tokens) for cta in range(BLOCKS))
    assert total == TOP_K * layout.UG_PER_SLOT * tokens


@pytest.mark.parametrize("row", ["XN8_ROW", "XSC_ROW", "MID_ROW", "MIDSC_ROW", "O_ROW"])
def test_padded_lds_rows_put_sixteen_rows_in_distinct_bank_groups(row):
    """The 16 rows an MFMA operand gathers (16 B a lane) hit 16 different groups
    of 4 of the 64 LDS banks; an unpadded pitch puts them all in one."""
    pitch = getattr(layout, row)
    assert len({(r * pitch) % 64 // 4 for r in range(16)}) == 16


@pytest.mark.parametrize("count, own", [(1, 0), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_index_heads_locate_the_fused_projection_segments(count, own):
    # the fused projection's segments in order (q heads, k, v, index q, index k),
    # as MinimaxM3QKVParallelLinearWithIndexer emits them
    sizes = [LOCAL_Q_HEADS * HEAD_DIM, HEAD_DIM, HEAD_DIM, count * HEAD_DIM, HEAD_DIM]
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    heads = IndexHeads(count, own)
    assert heads.rows == sum(sizes)
    assert heads.iq_off == starts[3] + own * HEAD_DIM
    assert heads.ik_off == starts[4]


@pytest.mark.parametrize("count, own", [(2, 0), (4, 4), (1, 1)])
def test_index_heads_reject_other_head_sets(count, own):
    with pytest.raises(AssertionError):
        IndexHeads(count, own)


def test_mxfp8_tile_dword_is_w8_offset():
    # mxfp8_tile_dword is w8_offset's (16, 16) preshuffle: lane group g's
    # first 16 B at chunk kc is element (row, 128 kc + 16 g)
    for cols in (HIDDEN, INTER):
        for row in range(64):
            for kc in range(cols // 128):
                for g in range(4):
                    at = w8_offset(row - row % 16, row % 16, 128 * kc + 16 * g, cols)
                    assert 4 * layout.mxfp8_tile_dword(row, cols, kc, g) == at
