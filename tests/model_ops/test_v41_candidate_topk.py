# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A V4.1 candidate-source indexer layer takes its packed bands' top-k over
the blocks it has just picked (`paged_scoring._topk_within_picks`), and the
shared scorer runs its plain top-k only when that does not; every top-k the
scorer runs on a plane states the plane width as its row bound."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def M():
    # AITER and Triton stand in (`tests/aiter_stub.py`), so this runs on the
    # GPU-less CI; nothing here launches a kernel.
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            scoring=load("atom.model_ops.deepseek_v41.paged_scoring"),
            score=load("atom.model_ops.indexer.score"),
            workspace=load("atom.model_ops.deepseek_v41.score_workspace"),
            geometry=load("atom.model_ops.attentions.pool_layout.v41_pool_geometry"),
        )


def _workspace(M, rows, width):
    """`ScoreWorkspace.candidate_scratch` over a plane `rows` x `width`."""
    space = SimpleNamespace(
        candidate_rows=rows,
        _candidate_plane=torch.zeros(rows * width),
        _candidate_lengths=torch.zeros(rows, dtype=torch.int32),
    )
    space.candidate_scratch = lambda *a: M.workspace.ScoreWorkspace.candidate_scratch(
        space, *a
    )
    return space


def test_only_more_blocks_than_the_top_k_hold_it(M):
    chosen = torch.zeros(4, 512, dtype=torch.int32)
    space = _workspace(M, 4, 512 * 8)
    assert M.scoring._topk_within_picks(chosen, 8, 512, space) is None
    assert M.scoring._topk_within_picks(chosen, 8, 511, space) is not None


def test_no_reserved_plane_keeps_the_whole_row_top_k(M):
    chosen = torch.zeros(4, 16, dtype=torch.int32)
    assert M.scoring._topk_within_picks(chosen, 8, 4, _workspace(M, 0, 0)) is None


def test_a_band_takes_its_top_k_within_its_picks(M, monkeypatch):
    calls = []
    monkeypatch.setattr(
        M.scoring, "top_k_within_candidates", lambda *a: calls.append(a)
    )
    monkeypatch.setattr(M.scoring, "candidate_topk_launch", lambda count: ("L", count))
    chosen = torch.arange(6 * 16, dtype=torch.int32).view(6, 16)
    space = _workspace(M, 4, 16 * 8)
    band_topk = M.scoring._topk_within_picks(chosen, 8, 4, space)
    out = torch.empty(2, 4, dtype=torch.int32)
    assert band_topk("scores", slice(2, 4), out, "starts", "ends")
    (args,) = calls
    assert args[:3] == ("scores", "starts", "ends")
    assert torch.equal(args[3], chosen[2:4])
    assert args[4] == 8 and args[5] is out and args[6] == 4
    plane, lengths, launch = args[7:]
    # Views of the reserved plane, not fresh allocations.
    assert plane.shape == (2, 128) and lengths.shape == (2,)
    assert plane.data_ptr() == space._candidate_plane.data_ptr()
    assert lengths.data_ptr() == space._candidate_lengths.data_ptr()
    assert launch == ("L", 16)


def test_launch_constants_are_worked_out_once_per_run(M, monkeypatch):
    counts = []
    monkeypatch.setattr(M.scoring, "top_k_within_candidates", lambda *a: None)
    monkeypatch.setattr(M.scoring, "candidate_topk_launch", counts.append)
    chosen = torch.zeros(6, 16, dtype=torch.int32)
    band_topk = M.scoring._topk_within_picks(chosen, 8, 4, _workspace(M, 4, 128))
    out = torch.empty(2, 4, dtype=torch.int32)
    for span in (slice(0, 2), slice(2, 4), slice(4, 6)):
        assert band_topk("s", span, out, "st", "en")
    assert counts == [16]


def test_a_band_too_tall_keeps_the_whole_row_top_k(M, monkeypatch):
    def refuse(*a):
        pytest.fail("a tall band took the compacted top-k")

    monkeypatch.setattr(M.scoring, "top_k_within_candidates", refuse)
    chosen = torch.zeros(3, 16, dtype=torch.int32)
    band_topk = M.scoring._topk_within_picks(chosen, 8, 4, _workspace(M, 2, 128))
    assert not band_topk("s", slice(0, 3), torch.empty(3, 4), "st", "en")


@pytest.mark.parametrize("index_fp4", [True, False])
@pytest.mark.parametrize("tokens", [8192, 40])
def test_the_reserved_plane_is_sized_from_the_configuration(M, tokens, index_fp4):
    """`min(max_tokens, CANDIDATE_TOPK_MAX_ROWS)` rows of the candidate list's
    width, held by an FP4 (packed) workspace with a candidate list only."""
    W = M.workspace
    geometry = M.geometry.V41PoolGeometry(
        2, ((0, 1), (1, 2)), 256, 128, 512, 128,
        index_block_rows=8, index_fp4=index_fp4,
    )  # fmt: skip
    blocks, columns = 64, 1048576 // geometry.block_size
    plain = W.ScoreWorkspace(geometry, tokens, columns, "meta", pages=columns)
    assert plain.candidate_rows == 0
    assert plain.candidate_scratch(1, blocks * 8) is None
    space = W.ScoreWorkspace(
        geometry, tokens, columns, "meta", pages=columns, candidate_blocks=blocks
    )
    if not index_fp4:
        assert space.candidate_rows == 0
        return
    rows = min(tokens, W.CANDIDATE_TOPK_MAX_ROWS)
    assert space.candidate_rows == rows
    assert space._candidate_plane.numel() == rows * blocks * 8
    plane, lengths = space.candidate_scratch(rows, blocks * 8)
    assert plane.shape == (rows, blocks * 8) and lengths.shape == (rows,)
    assert space.candidate_scratch(rows + 1, blocks * 8) is None
    assert space.candidate_scratch(rows, (blocks + 1) * 8) is None


def _packed_rows(bands):
    return SimpleNamespace(
        workspace=SimpleNamespace(packed_logits=lambda: "packed"),
        bands=bands,
        next_n=1,
        packed_offsets=torch.arange(4, dtype=torch.int32),
        row_ends=torch.arange(10, 14, dtype=torch.int32),
        width=64,
        launches=(),
    )


@pytest.mark.parametrize("taken", [True, False])
def test_the_scorer_runs_its_top_k_only_when_the_band_did_not(M, monkeypatch, taken):
    score_mod = M.score
    plain, seen = [], []
    monkeypatch.setattr(
        score_mod, "top_k_per_row_decode", lambda *a, **k: plain.append(k)
    )
    monkeypatch.setattr(score_mod, "_fp4_band_logits", lambda *a, **k: None)
    cache = SimpleNamespace(fp4=True)

    def band_topk(scores, span, out, starts, ends):
        seen.append((scores, span, starts.tolist(), ends.tolist()))
        return taken

    out = torch.empty(4, 2, dtype=torch.int32)
    query = (torch.zeros(4, 1), torch.zeros(4, 1))
    score_mod._score_paged(
        query,
        torch.zeros(4, 1),
        cache,
        _packed_rows([(0, 2), (2, 4)]),
        2,
        1.0,
        True,
        None,
        out,
        band_topk,
    )
    assert seen == [
        ("packed", slice(0, 2), [0, 1], [10, 11]),
        ("packed", slice(2, 4), [2, 3], [12, 13]),
    ]
    assert len(plain) == (0 if taken else 2)
    # Packed rows state the plane width as their bound, as plain rows do.
    for kwargs in plain:
        assert kwargs["plane_width"] == 64
        assert kwargs["max_row_len"] == 64


def test_plain_rows_bound_their_top_k_by_the_plane_width(M, monkeypatch):
    """Rows scored into the plane itself (no `packed_offsets`) tell the top-k
    the plane width as every row's bound."""
    score_mod = M.score
    calls = []
    monkeypatch.setattr(
        score_mod, "top_k_per_row_decode", lambda *a, **k: calls.append(k)
    )
    monkeypatch.setattr(score_mod, "_fp4_band_logits", lambda *a, **k: None)
    rows = SimpleNamespace(
        workspace=None,
        bands=((0, 2), (2, 4)),
        next_n=1,
        packed_offsets=None,
        row_ends=torch.arange(10, 14, dtype=torch.int32),
        width=48,
        launches=(),
    )
    query = (torch.zeros(4, 1), torch.zeros(4, 1))
    out = torch.empty(4, 2, dtype=torch.int32)
    score_mod._score_paged(
        query, torch.zeros(4, 1), SimpleNamespace(fp4=True), rows,
        2, 1.0, True, None, out,
    )  # fmt: skip
    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["max_row_len"] == rows.width


def test_packed_concat_rows_bound_their_top_k_by_the_longest_row(M, monkeypatch):
    """Packed FP8 prefill rows: `rows.width` is the longest row, stated as
    every row's bound."""
    score_mod = M.score
    calls = []
    monkeypatch.setattr(
        score_mod, "top_k_per_row_decode", lambda *a, **k: calls.append(k)
    )
    monkeypatch.setattr(score_mod, "_gather_pass_keys", lambda *a: ("k", "s"))
    monkeypatch.setattr(score_mod, "fp8_mqa_logits", lambda **k: None)
    one_pass = SimpleNamespace(
        lo=0,
        hi=4,
        stride=4,
        key_base=0,
        bands=((0, 2), (2, 4)),
        world=1,
        strides=None,
    )
    rows = SimpleNamespace(
        concat=SimpleNamespace(row_starts=torch.tensor([0, 10, 21, 33])),
        workspace=SimpleNamespace(packed_logits=lambda: "packed"),
        passes=(one_pass,),
        packed_offsets=torch.arange(4, dtype=torch.int32),
        row_ends=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        width=13,
    )
    out = torch.empty(4, 2, dtype=torch.int32)
    score_mod._score_concat_passes(
        torch.zeros(4, 1), torch.zeros(4, 1), None, rows, 2, True, out
    )
    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["max_row_len"] == rows.width


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("doors", [(1, 1), (90, 10**9)])
def test_sampled_top_k_picks_what_the_packed_kernel_picks(
    M, monkeypatch, doors, stable
):
    """ATOM_INDEX_TOPK_SAMPLED over a real plan: uniform bands scored into the
    plane and selected by the sampled kernel, the packed kernel where a band is
    too small for it or the order must be stable -- the same ids either way."""
    import numpy as np

    from atom.model_ops.indexer.workspace import concat_passes

    score_mod, k = M.score, 8
    row_cu, ctx = np.array([0, 40, 43, 90]), np.array([100, 60, 95])
    ends = np.concatenate(
        [np.arange(c - n, c) + 1 for n, c in zip(np.diff(row_cu), ctx)]
    ).astype(np.int32)
    ends[0] = 3  # shorter than k
    logits = torch.rand(len(ends), int(ctx.max()), dtype=torch.float32)
    plane, used = 40 * 128, {"sampled": 0, "packed": 0}

    def score(Q, out, out_offsets, **_):
        for row, offset in zip(Q[:, 0, 0].long().tolist(), out_offsets.tolist()):
            n = int(ends[row])
            out[offset : offset + n] = logits[row, :n]

    def pick(values, n, out):
        out.fill_(-1)
        got = torch.topk(values[:n], min(n, k)).indices
        out[: len(got)] = got.to(torch.int32)

    def packed(flat, _next, lens, out, rows, *_, row_starts, **__):
        used["packed"] += 1
        for r in range(rows):
            start = int(row_starts[r])
            pick(flat[start:], int(lens[r]), out[r])

    def sampled(view, starts, stops, out, values, rows, stride0, stride1, k):
        used["sampled"] += 1
        assert view.shape == (rows, stride0) and stride1 == 1 and values is None
        assert view.stride() == (stride0, 1) and not starts.any()
        for r in range(rows):
            pick(view[r], int(stops[r]), out[r])

    monkeypatch.setattr(score_mod, "fp8_mqa_logits", score)
    monkeypatch.setattr(score_mod, "top_k_per_row_decode", packed)
    monkeypatch.setattr(score_mod, "_gather_pass_keys", lambda *a: ("k", "s"))
    monkeypatch.setattr(score_mod, "_sampled_kernel", lambda *a: sampled)
    monkeypatch.setattr(score_mod, "_SAMPLED_MIN_WIDTH", doors[0])
    monkeypatch.setattr(score_mod, "_SAMPLED_MIN_WORK", doors[1])

    def run(uniform):
        offsets = np.zeros(len(ends), np.int32)
        keys = np.concatenate([[0], np.cumsum(ctx)])
        passes = concat_passes(row_cu, keys, ends, offsets, 400, plane, uniform=uniform)
        rows = SimpleNamespace(
            concat=SimpleNamespace(
                row_starts=torch.zeros(len(ends), dtype=torch.int32)
            ),
            workspace=SimpleNamespace(packed_logits=lambda: torch.full((plane,), 9.0)),
            passes=passes,
            packed_offsets=torch.from_numpy(offsets),
            row_ends=torch.from_numpy(ends),
            width=int(ctx.max()),
        )
        out = torch.empty(len(ends), k, dtype=torch.int32)
        ids = torch.arange(len(ends)).view(-1, 1, 1).float()
        score_mod._score_concat_passes(ids, ids[:, 0], None, rows, k, stable, out)
        return out

    want = run(False)
    assert used["sampled"] == 0 and used["packed"] > 0
    used["packed"] = 0
    assert torch.equal(run(True), want)
    if stable:
        assert used["sampled"] == 0
    else:
        assert used["sampled"] > 0
        assert (used["packed"] > 0) == (doors == (90, 10**9))


def test_a_striped_split_refuses_a_band_top_k(M):
    score_mod = M.score
    rows = SimpleNamespace(split=SimpleNamespace(stripe=True))
    with pytest.raises(ValueError, match="rank-major"):
        score_mod.score_topk(
            None, torch.zeros(1, 1), None, rows, topk=1, band_topk=lambda *a: True
        )
