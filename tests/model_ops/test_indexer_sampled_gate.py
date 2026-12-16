# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sampled prefill top-k's gate reads how full each band is, not just the
plane's width: a band of short rows in a wide plane (a fresh prompt batched
with a long cached request) stays on the one-block kernel. CPU, against
aiter's stand-ins: `score._score_paged` and the builder's
`_finish_prefill_index_rows` run as they are, the kernels they call are fakes."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def mods():
    with atom_under_stubs() as load:
        sampled_select = load("atom.model_ops.indexer.sampled_select")
        yield SimpleNamespace(
            sampled_select=sampled_select,
            supports=sampled_select._supports,  # the real check, before patching
            score=load("atom.model_ops.indexer.score"),
            rows=load("atom.model_ops.indexer.rows"),
            aiter_mla=load("atom.model_ops.attentions.aiter_mla"),
        )


CPU = torch.device("cpu")


@pytest.fixture
def sampled_select(mods, monkeypatch):
    """The sampled kernels taking every shape, eager, outside TBO, with the
    scratch held, on CPU."""
    ss = mods.sampled_select
    monkeypatch.setattr(ss, "_supports", lambda *args: True)
    monkeypatch.setattr(ss, "tbo_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    held = (torch.zeros(ss.MAX_ROWS, dtype=torch.int32), torch.empty(64))
    monkeypatch.setitem(ss._held, CPU, held)
    return ss


def test_takes_reads_the_band_fill(sampled_select):
    plane = torch.empty(1).expand(512, 131072)
    assert not sampled_select.takes(plane, 2048, fill=2048 / 131072)
    assert not sampled_select.takes(plane, 2048, fill=0.5)
    assert sampled_select.takes(plane, 2048, fill=0.6)
    assert sampled_select.takes(plane, 2048, fill=1.0)
    assert sampled_select.takes(plane, 2048)  # unknown: the plane alone
    for width in (131071, sampled_select.MAX_WIDTH + 1):
        plane = torch.empty(1).expand(512, width)
        assert not sampled_select.takes(plane, 2048, fill=1.0)
    assert sampled_select.takes(
        torch.empty(1).expand(512, sampled_select.MAX_WIDTH), 2048
    )


def plane(rows):
    return torch.empty(1).expand(rows, 131072)


@pytest.mark.parametrize(
    "case",
    ["capture", "tbo", "not held", "short", "tall"],
)
def test_takes_declines(sampled_select, monkeypatch, case):
    ss, rows = sampled_select, 512
    assert ss.takes(plane(ss.MIN_ROWS), 2048, fill=1.0)
    assert ss.takes(plane(ss.MAX_ROWS), 2048, fill=1.0)
    if case == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "tbo":
        monkeypatch.setattr(ss, "tbo_active", lambda: True)
    elif case == "not held":
        monkeypatch.delitem(ss._held, CPU)
    else:
        rows = ss.MIN_ROWS - 1 if case == "short" else ss.MAX_ROWS + 1
    assert not ss.takes(plane(rows), 2048, fill=1.0)


@pytest.mark.parametrize(
    "supported,scratch,taken", [(False, 8, False), (True, 65, False), (True, 64, True)]
)
def test_takes_asks_aiter_once_per_shape_for_support_and_scratch(
    mods, sampled_select, monkeypatch, supported, scratch, taken
):
    """The real shape check (the fixture's other terms stay): the kernels take
    the shape, within the held scratch (64 bytes here)."""
    real = mods.supports
    asked = []
    monkeypatch.setattr(
        sampled_select,
        "topk_sampled_supports",
        lambda *shape: asked.append(shape) or supported,
    )
    monkeypatch.setattr(
        sampled_select, "topk_sampled_workspace_size", lambda *a: scratch
    )
    monkeypatch.setattr(sampled_select, "_supports", real)
    real.cache_clear()
    try:
        for _ in range(2):
            assert sampled_select.takes(plane(512), 2048, fill=1.0) is taken
    finally:
        real.cache_clear()
    assert asked == [(512, 0, 2048, -1)]


def test_reserve_holds_starts_and_scratch_the_select_uses(mods, monkeypatch):
    ss = mods.sampled_select
    monkeypatch.setattr(ss, "topk_sampled_workspace_size", lambda rows, pitch, k: 1234)
    monkeypatch.setattr(ss, "_held", {})
    monkeypatch.setattr(ss, "topk_sampled_supports", lambda *shape: False)
    ss.reserve("cpu", 262144, 2048)
    assert not ss._held  # a GPU the sampled kernels do not serve holds nothing
    monkeypatch.setattr(ss, "topk_sampled_supports", lambda *shape: True)
    ss.reserve("cpu", 262144, 2048)
    starts, scratch = ss._held[CPU]
    assert starts.numel() == ss.MAX_ROWS and not starts.any()
    assert scratch.numel() == 1234 and scratch.dtype == torch.uint8
    seen = {}

    def sampled(scores, row_starts, row_ends, out, values, rows, *args, **kwargs):
        seen.update(starts=row_starts, rows=rows, kwargs=kwargs)

    monkeypatch.setattr(ss, "top_k_per_row_prefill_sampled", sampled)
    scores = torch.zeros(320, 8)
    ss.stable_sampled_topk(scores, torch.ones(320, dtype=torch.int32), None, 2048)
    assert seen["rows"] == 320 and seen["starts"].numel() == 320
    assert seen["starts"].data_ptr() == starts.data_ptr()
    assert seen["kwargs"]["workspace"] is scratch
    assert seen["kwargs"]["stable"] and seen["kwargs"]["ragged"]


@pytest.mark.parametrize(
    "tp,max_model_len,held",
    [(8, 200000, 200000), (8, 1048576, 262144), (1, 262144, None), (8, 131071, None)],
)
def test_builder_holds_the_scratch_only_where_a_band_can_take_it(
    mods, monkeypatch, tp, max_model_len, held
):
    """A stable top-k (TP > 1) over a plane the gate can take."""
    calls = []
    monkeypatch.setattr(
        mods.sampled_select, "reserve", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(mods.aiter_mla, "aligned_spans", lambda n: n)
    builder = SimpleNamespace(
        device="cuda:3",
        index_topk=2048,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(tensor_parallel_size=tp, max_model_len=max_model_len)
        ),
    )
    mods.aiter_mla.AiterMLAMetadataBuilder._reserve_sampled_topk(builder)
    assert calls == ([("cuda:3", held, 2048)] if held else [])


@pytest.mark.parametrize(
    "asked,stable,next_n,sampled",
    [
        (True, True, 1, True),
        (False, True, 1, False),
        (True, False, 1, False),
        (True, True, 2, False),
    ],
)
def test_score_topk_asks_for_the_sampled_select_only_for_stable_one_row_items(
    mods, monkeypatch, asked, stable, next_n, sampled
):
    """A TP=1 prefill (not stable) and multi-token items keep the one-block
    kernel whatever the caller asks."""
    seen = []
    monkeypatch.setattr(mods.score, "_score_paged", lambda *args: seen.append(args))
    monkeypatch.setattr(mods.score, "_gather_split", lambda *args: None)
    rows = SimpleNamespace(
        split=SimpleNamespace(stripe=False),
        passes=None,
        concat=None,
        next_n=next_n,
        out_rows=4,
    )
    mods.score.score_topk(
        None,
        torch.zeros(4, 1),
        None,
        rows,
        topk=2048,
        stable=stable,
        out=torch.zeros(4, 2048, dtype=torch.int32),
        sampled_topk=asked,
    )
    assert [args[-1] for args in seen] == [sampled]


def test_short_band_keeps_the_one_block_kernel_long_band_takes_sampled(
    mods, sampled_select, monkeypatch
):
    monkeypatch.setattr(sampled_select, "MIN_ROWS", 4)
    monkeypatch.setattr(sampled_select, "MIN_WIDTH", 64)
    one_block, sampled = [], []
    monkeypatch.setattr(
        sampled_select,
        "stable_sampled_topk",
        lambda scores, ends, out, k: sampled.append(tuple(ends.tolist())),
    )

    def decode_topk(scores, group, ends, out, *args, **kwargs):
        one_block.append(tuple(ends.tolist()))

    monkeypatch.setattr(mods.score, "_fp4_band_logits", lambda *args: None)
    monkeypatch.setattr(mods.score, "top_k_per_row_decode", decode_topk)
    # Band 0: rows ending at 1-4 in a 128-column plane; band 1: rows near it.
    ends = torch.tensor([1, 2, 3, 4, 125, 126, 127, 128], dtype=torch.int32)

    def run(band_fills):
        one_block.clear(), sampled.clear()
        rows = SimpleNamespace(
            workspace=None,
            bands=((0, 4), (4, 8)),
            width=128,
            next_n=1,
            packed_offsets=None,
            row_ends=ends,
            band_fills=band_fills,
        )
        query = (torch.zeros(8, 1), torch.zeros(8, 1))
        out = torch.zeros(8, 2048, dtype=torch.int32)
        cache = SimpleNamespace(fp4=True)
        mods.score._score_paged(
            query,
            torch.zeros(8, 1),
            cache,
            rows,
            2048,
            1.0,
            True,
            None,
            out,
            sampled=True,
        )

    run((2.5 / 128, 126.5 / 128))
    assert one_block == [(1, 2, 3, 4)]
    assert sampled == [(125, 126, 127, 128)]
    # A builder that records no fills: both bands read the plane alone.
    run(None)
    assert one_block == [] and len(sampled) == 2


def test_index_rows_carries_band_fills(mods):
    """The field the builder writes and `_score_paged` reads."""
    assert "band_fills" in mods.rows.IndexRows._fields
    assert mods.rows.IndexRows._field_defaults["band_fills"] is None


def test_builder_records_each_band_fill_off_the_host_bounds(mods, monkeypatch):
    """Under a DCP split (rank 1 of 2) the bands index the step's rows; each
    band's fill is its own rows' host bounds over rows x the plane width."""
    host = np.array([5, 9, 2, 7, 100, 128, 64, 1, 3, 30], dtype=np.int32)
    calls = []
    rows_t = namedtuple("Rows", "width bands band_fills", defaults=(None,))

    def fp4_rows(ends, width, attn_metadata, cu_seqlens_q, max_q, split):
        calls.append((ends.tolist(), width, split))
        return rows_t(width, ((5, 8), (8, 10)))

    monkeypatch.setattr(
        mods.aiter_mla,
        "RowSplit",
        SimpleNamespace(of=lambda rows, rank, world: (rows, rank, world)),
    )
    monkeypatch.setattr(mods.sampled_select, "MIN_WIDTH", 128)
    monkeypatch.setattr(mods.sampled_select, "MAX_WIDTH", 1024)
    builder = SimpleNamespace(
        index_kpool=1,
        _indexer_fp4=True,
        dcp_rank=1,
        dcp_world_size=2,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(tensor_parallel_size=8),
            forward_vars={
                "index_row_ends": SimpleNamespace(np=host, gpu=torch.from_numpy(host))
            },
        ),
        _prefill_fp4_rows=fp4_rows,
    )
    finish = mods.aiter_mla.AiterMLAMetadataBuilder._finish_prefill_index_rows
    metadata = SimpleNamespace(cu_seqlens_q=torch.zeros(3), max_seqlen_q=8)
    staged = SimpleNamespace(rows=10, width=128, query_starts=None)
    finish(builder, metadata, 2, staged, 0, "")
    assert calls == [(host.tolist(), 128, (10, 1, 2))]
    assert metadata.index_rows.band_fills == (
        (128 + 64 + 1) / (3 * 128),
        (3 + 30) / (2 * 128),
    )
    # A plane the gate never takes, or a top-k that is not stable (TP=1),
    # records none.
    for tp, min_width, max_width in ((8, 129, 1024), (8, 64, 127), (1, 128, 1024)):
        builder.model_runner.config.tensor_parallel_size = tp
        monkeypatch.setattr(mods.sampled_select, "MIN_WIDTH", min_width)
        monkeypatch.setattr(mods.sampled_select, "MAX_WIDTH", max_width)
        finish(builder, metadata, 2, staged, 0, "")
        assert metadata.index_rows.band_fills is None
