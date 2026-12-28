# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_INDEX_FP8_FLYDSL and ATOM_INDEX_TOPK_SAMPLED on paged FP8 decode rows: which
kernel a band runs, with which arguments, on CPU stand-ins for the kernels."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

REQUESTS, GROUP, WIDTH, TOPK = 9, 7, 4096, 8


@pytest.fixture(scope="module", autouse=True)
def _modules():
    """The modules under test, imported against the suite's AITER stand-ins."""
    global score, IndexRows, RowSplit
    with atom_under_stubs() as load:
        score = load("atom.model_ops.indexer.score")
        rows = load("atom.model_ops.indexer.rows")
        IndexRows, RowSplit = rows.IndexRows, rows.RowSplit
        yield


@pytest.fixture
def run(monkeypatch):
    calls = []
    monkeypatch.setattr(score, "_cu_count", lambda device: 256)
    monkeypatch.setattr(score, "_HELD", {})
    monkeypatch.setattr(
        score, "_flydsl_fp8_reads", lambda rows, dim: rows % 64 == 0 and dim == 132
    )
    for name in ("flydsl_fp8_paged_mqa_logits", "_fp8_paged_mqa_logits"):
        monkeypatch.setattr(
            score, name, lambda *a, _n=name, **k: calls.append((_n, a, k))
        )
    monkeypatch.setattr(
        score, "top_k_per_row_decode", lambda *a, **k: calls.append(("radix", a, k))
    )
    monkeypatch.setattr(
        score,
        "_sampled_kernel",
        lambda *a: lambda *b, **k: calls.append(("sampled", b, k)),
    )

    def go(page=64, group=GROUP, gfx="gfx950", stable=False, **switches):
        calls.clear()
        monkeypatch.setattr(score, "get_gfx", lambda: gfx)
        env = {
            "ATOM_INDEX_FP8_FLYDSL": False,
            "ATOM_INDEX_FP8_STREAM": False,
            "ATOM_INDEX_TOPK_BYLEN": False,
            "ATOM_INDEX_TOPK_SAMPLED": False,
        }
        monkeypatch.setattr(score, "envs", SimpleNamespace(**{**env, **switches}))
        count = REQUESTS * group
        rows = IndexRows(
            row_ends=torch.arange(3000, 3000 + REQUESTS, dtype=torch.int32),
            width=WIDTH,
            bands=((0, count),),
            split=RowSplit(0, count, 0, count, 1, "dcp"),
            row_tables=torch.zeros(REQUESTS, WIDTH // page, dtype=torch.int32),
            next_n=group,
        )
        cache = SimpleNamespace(
            fp4=False,
            rows_per_block=page,
            values=torch.zeros(4, page, 132, dtype=torch.float8_e4m3fn),
        )
        score._score_paged(
            torch.zeros(count, 32, 128),
            torch.zeros(count, 32),
            cache,
            rows,
            TOPK,
            1.0,
            stable,
            None,
            torch.zeros(count, TOPK, dtype=torch.int32),
        )
        return list(calls)

    return go


def test_off_by_default(run):
    assert [c[0] for c in run()] == ["_fp8_paged_mqa_logits", "radix"]


def test_flydsl_scores_with_an_explicit_split(run):
    name, args, kw = run(ATOM_INDEX_FP8_FLYDSL=True)[0]
    assert name == "flydsl_fp8_paged_mqa_logits"
    assert args[0].shape == (REQUESTS, GROUP, 32, 128) and kw["KVBlockSize"] == 64
    assert args[1].dtype == torch.uint8 and args[1].shape == (4, 64, 1, 132)
    assert kw["SplitKV"] == min(WIDTH // 64, -(-3 * 256 // REQUESTS)) == 64
    # Slices are of 64-row tiles, whatever a page holds of them.
    assert run(ATOM_INDEX_FP8_FLYDSL=True, page=128)[0][2]["SplitKV"] == 64


def test_flydsl_reads_what_its_aiter_says(monkeypatch, caplog):
    """An AITER without `supports_pages` reads 64 rows of 132 bytes; ATOM's own
    rows are 144, which such a build must not be handed."""
    name = "aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    reads = score._flydsl_fp8_reads.__wrapped__
    assert reads(64, 132)
    with caplog.at_level("WARNING", logger="atom"):
        assert not reads(128, 144) and not reads(64, 144)
    assert "64 rows of 144 bytes" in caplog.text
    supports = SimpleNamespace(supports_pages=lambda rows, dim: dim == 144)
    monkeypatch.setitem(sys.modules, name, supports)
    assert reads(128, 144) and not reads(64, 132)


@pytest.mark.parametrize("change", [{"page": 96}, {"group": 9}, {"gfx": "gfx1250"}])
def test_flydsl_declines_what_it_does_not_serve(run, change):
    name, _, kw = run(ATOM_INDEX_FP8_FLYDSL=True, **change)[0]
    assert name == "_fp8_paged_mqa_logits" and "SplitKV" not in kw


def test_sampled_topk_gets_every_rows_own_end(run):
    name, args, kw = run(ATOM_INDEX_TOPK_SAMPLED=True)[1]
    assert name == "sampled" and kw == {"k": TOPK}
    _, starts, ends, _, values, count, stride, step = args
    assert values is None and (count, stride, step) == (REQUESTS * GROUP, WIDTH, 1)
    assert starts.eq(0).all() and starts.shape == ends.shape == (count,)
    want = [3000 + b - GROUP + 1 + j for b in range(REQUESTS) for j in range(GROUP)]
    assert ends.tolist() == want and ends.dtype == torch.int32


def test_stable_rows_keep_the_radix_kernel(run):
    assert run(ATOM_INDEX_TOPK_SAMPLED=True, stable=True)[1][0] == "radix"


def test_a_capture_that_comes_first_keeps_the_radix_kernel(run, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert run(ATOM_INDEX_TOPK_SAMPLED=True)[1][0] == "radix"
    assert score._HELD == {}
