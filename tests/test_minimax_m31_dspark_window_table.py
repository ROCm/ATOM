# SPDX-License-Identifier: MIT
"""MiniMax-M3.1 DSpark draft: the per-KV-head block tables under the sliding window.

With several KV heads on a rank (TP1: 4) `_publish_paged_block` turns each block
row's page-16 table into one row per (position, KV head). A row reads only the
entries its length covers, and under the sliding window that is at most
`window_table_cols` of them, so only those columns are expanded. These tests
check the bound against `_window_rows`, which builds the rows' tables and
lengths, and that every entry a row can read is the full expansion's, with the
table handed on at its full width.
"""

import math
import types

import pytest
import torch

pytest.importorskip(
    "atom.models.minimax_m3.dspark",
    reason="the M3 model module imports aiter at module load",
    exc_type=ImportError,
)

import atom.models.minimax_m3.dspark as m3  # noqa: E402

PAGE = 16


def _window_tables(rb, T, W, window, seed, real_rows=None):
    """`_window_rows` on random anchors, page tables and allocations, as the
    proposer stages them: block rows at ``anchor + 1 .. anchor + T``, each
    request's keys ``min(anchor + 1 + T, allocated)``, its pages allocated
    through its anchor and some of the block (whole 128-key pages)."""
    g = torch.Generator().manual_seed(seed)
    P = 8 * W
    anchors = torch.randint(0, W * 128 - T - 1, (rb,), generator=g)
    ctx_lens = anchors + 1 + T
    reach = anchors + 1 + torch.randint(0, T + 1, (rb,), generator=g)
    alloc = torch.minimum((reach + 127) // 128 * 128, torch.full((rb,), W * 128))
    ctx_eff = torch.minimum(ctx_lens, alloc).to(torch.int32)
    positions = (anchors.view(rb, 1) + torch.arange(1, T + 1).view(1, T)).reshape(-1)
    bt16_flat = torch.randint(0, 1 << 20, ((rb + 1) * P,), generator=g, dtype=torch.int32)
    rows = rb * T
    out_tables = torch.zeros(rows, P, dtype=torch.int32)
    out_lens = torch.zeros(rows, dtype=torch.int32)
    m3._window_rows(
        bt16_flat,
        ctx_eff,
        positions,
        torch.arange(rb).repeat_interleave(T),
        window,
        rows if real_rows is None else real_rows,
        torch.zeros(rows, dtype=torch.int64),
        out_tables,
        out_lens,
    )
    return out_tables, out_lens


@pytest.mark.parametrize("window,T", [(4096, 7), (4096, 3), (64, 7), (16, 1)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_row_reads_past_the_window_columns(window, T, seed):
    W = 512  # 64K keys a request
    _, lens = _window_tables(48, T, W, window, seed)
    pages = (lens.long() + PAGE - 1) // PAGE
    bound = math.ceil((window + T + PAGE - 2) / PAGE)
    assert int(pages.max()) <= bound
    assert m3.window_table_cols(window, T, 8 * W) >= bound
    # The bound is tight within a page: some row reaches its last page.
    assert int(pages.max()) >= bound - 1


def test_no_window_keeps_the_whole_width():
    assert m3.window_table_cols(0, 7, 65536) == 65536
    assert m3.window_table_cols(4096, 7, 65536) == 320
    assert m3.window_table_cols(4096, 7, 128) == 128


def _drafter(bt_rows, ctx_rows, H, window):
    rows, P = bt_rows.shape
    return types.SimpleNamespace(
        _bt16_rows=bt_rows,
        _ctx_rows=ctx_rows,
        kv_heads_per_rank=H,
        _bt16_rows_kv=torch.zeros(rows * H, P, dtype=torch.int32),
        _ctx_rows_kv=torch.zeros(rows * H, dtype=torch.int32),
        _kv_head_ids=torch.arange(H, dtype=torch.int32).view(1, H, 1),
        sliding_window=window,
        markov_head=types.SimpleNamespace(fused_sample=False),
    )


@pytest.mark.parametrize("window", [4096, 64, 0])
def test_every_readable_entry_is_the_full_expansion(window):
    rb, T, W, H = 6, 7, 512, 4
    tables, lens = _window_tables(rb, T, W, window or 4096, seed=3)
    if not window:
        lens = torch.randint(1, 8 * W * PAGE, lens.shape, dtype=torch.int32)
    d = _drafter(tables, lens, H, window)
    md = types.SimpleNamespace()
    m3.MiniMaxM3DSpark._publish_paged_block(d, md, rb * T, T)
    rows, P = tables.shape
    assert md.dspark_bt16_rows.shape == (rows * H, P)  # full width, as before
    full = (tables.unsqueeze(1) * H + torch.arange(H, dtype=torch.int32).view(1, H, 1))
    full = full.reshape(rows * H, P)
    got = md.dspark_bt16_rows
    assert torch.equal(md.dspark_ctx_rows, lens.repeat_interleave(H))
    for r in range(rows * H):
        n = (int(md.dspark_ctx_rows[r]) + PAGE - 1) // PAGE
        assert torch.equal(got[r, :n], full[r, :n]), r
    cols = m3.window_table_cols(window, T, P)
    assert torch.equal(got[:, :cols], full[:, :cols])
    assert not got[:, cols:].any()  # never written: the allocation's zeros
