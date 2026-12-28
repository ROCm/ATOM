# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_INDEX_FP8_STREAM[_PREFILL] and ATOM_INDEX_SCORE_TOPK_PREFILL without a GPU:
which calls index_stream's kernels take, how the workgroups share the keys, and who
scores a band."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

FP8 = torch.float8_e4m3fn
B, N, WIDTH, PAGE = 3, 7, 1024, 64


@pytest.fixture(scope="module")
def mods():
    """The modules under test, imported against the suite's AITER stand-ins."""
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            stream=load("atom.model_ops.index_stream"),
            topk=load("atom.model_ops.index_stream.prefill_topk"),
            score=load("atom.model_ops.indexer.score"),
            rows=load("atom.model_ops.indexer.rows"),
        )


def decode_call(**change):
    call = {
        "query": torch.zeros(B, N, 32, 128, dtype=FP8),
        "pages": torch.zeros(40, PAGE, 144, dtype=torch.uint8),
        "weights": torch.zeros(B * N, 32),
        "out": torch.zeros(B * N, WIDTH),
        "lengths": torch.full((B,), 900, dtype=torch.int32),
        "tables": torch.zeros(B, WIDTH // PAGE, dtype=torch.int32),
    }
    return {**call, **change}


def test_decode_takes_atoms_pages(mods):
    assert mods.stream._decode_misfit(**decode_call()) is None
    pages = torch.zeros(9, 128, 144, dtype=torch.uint8)
    assert mods.stream._decode_misfit(**decode_call(pages=pages)) is None
    assert mods.stream.decode_refusal(**decode_call()).startswith("not a gfx950")


@pytest.mark.parametrize(
    "change, why",
    [
        ({"query": torch.zeros(B, 9, 32, 128, dtype=FP8)}, "9 rows a request"),
        ({"query": torch.zeros(B, N, 64, 128, dtype=FP8)}, "7 rows a request"),
        ({"query": torch.zeros(B, N, 32, 128)}, "float32 queries"),
        ({"pages": torch.zeros(9, 96, 144, dtype=torch.uint8)}, "pages of 96 rows"),
        ({"pages": torch.zeros(9, 64, 128, dtype=torch.uint8)}, "128 bytes a row"),
        ({"weights": torch.zeros(B * N, 32).to(torch.bfloat16)}, "bfloat16 weights"),
        ({"weights": torch.zeros(B * N, 64)[:, ::2]}, "a strided operand"),
        ({"lengths": torch.zeros(B, N, dtype=torch.int32)}, "tables"),
        ({"tables": torch.zeros(B, 15, dtype=torch.int32)}, "tables (3, 15)"),
        ({"out": torch.zeros(B * N + 1, WIDTH)}, "rows of another count"),
    ],
)
def test_decode_says_what_it_does_not_take(mods, change, why):
    assert why in mods.stream._decode_misfit(**decode_call(**change))


def prefill_call(rows=64, count=500, **change):
    call = {
        "query": torch.zeros(rows, 32, 128, dtype=FP8),
        "keys": torch.zeros(count, 128, dtype=FP8),
        "scales": torch.zeros(count),
        "weights": torch.zeros(rows, 32),
        "starts": torch.zeros(rows, dtype=torch.int32),
        "ends": torch.zeros(rows, dtype=torch.int32),
        "out": torch.zeros(1000),
        "offsets": torch.zeros(rows, dtype=torch.int32),
    }
    return {**call, **change}


def test_prefill_takes_packed_bands(mods):
    assert mods.stream._prefill_misfit(**prefill_call()) is None
    long = torch.zeros(64, dtype=torch.int64)
    assert mods.stream._prefill_misfit(**prefill_call(offsets=long)) is None
    striped = torch.zeros(128, 32, 128, dtype=FP8)[::2]
    assert mods.stream._prefill_misfit(**prefill_call(query=striped)) is None
    # A short pass comes with any number of keys: one reason, so one log line.
    short = {
        mods.stream._prefill_misfit(**prefill_call(rows=rows, count=count))
        for rows, count in ((15, 500), (3, 501), (1, 9000))
    }
    assert len(short) == 1 and "fewer than 16 rows" in short.pop()
    spaced = torch.zeros(500, 132, dtype=FP8)[:, :128]
    assert "strided" in mods.stream._prefill_misfit(**prefill_call(keys=spaced))


@pytest.mark.parametrize("rows", [16, 700, 2048, 4000])
@pytest.mark.parametrize("keys", [900, 9000, 126384])
def test_prefill_cuts(mods, rows, keys):
    splits = mods.stream.prefill_splits(rows, keys)
    assert 1 <= splits <= max(1, keys // 1024)
    if keys == 126384:  # a whole number of cuts an XCD, four rounds or more
        assert splits % 8 == 0 or splits == keys // 1024
        assert splits * -(-rows // 16) >= 2048 or splits == keys // 1024


def test_workgroups_share_every_step_once(mods, tmp_path):
    """split.h, compiled for the host: each 128-key step is served exactly once and
    no other cut into whole steps would finish earlier."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source = Path(__file__).with_name("index_stream_split.cpp")
    include = Path(mods.stream.__file__).parent
    program = tmp_path / "split"
    subprocess.run(
        [cxx, "-O2", "-std=c++17", "-I", include, source, "-o", program], check=True
    )
    done = subprocess.run([program], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and done.stdout.startswith("split: ok"), done.stdout


@pytest.fixture
def band(mods, monkeypatch):
    calls, score, index_stream = [], mods.score, mods.stream
    # `score` imports the package's submodule by name when a band comes.
    monkeypatch.setitem(sys.modules, index_stream.__name__, index_stream)
    for name in ("flydsl_fp8_paged_mqa_logits", "_fp8_paged_mqa_logits"):
        monkeypatch.setattr(score, name, lambda *a, _n=name, **k: calls.append((_n, a)))
    monkeypatch.setattr(score, "top_k_per_row_decode", lambda *a, **k: None)
    monkeypatch.setattr(index_stream, "score_decode", lambda *a: calls.append(a))
    monkeypatch.setattr(score, "get_gfx", lambda: "gfx950")
    score._say_refused.cache_clear()

    def go(refusal, on=True):
        calls.clear()
        monkeypatch.setattr(index_stream, "decode_refusal", lambda *a: refusal)
        env = {"ATOM_INDEX_FP8_STREAM": on, "ATOM_INDEX_FP8_FLYDSL": False}
        env["ATOM_INDEX_TOPK_BYLEN"] = env["ATOM_INDEX_TOPK_SAMPLED"] = False
        monkeypatch.setattr(score, "envs", SimpleNamespace(**env))
        rows = mods.rows.IndexRows(
            row_ends=torch.full((B,), 900, dtype=torch.int32),
            width=WIDTH,
            bands=((0, B * N),),
            split=mods.rows.RowSplit(0, B * N, 0, B * N, 1, "dcp"),
            row_tables=torch.zeros(B, WIDTH // PAGE, dtype=torch.int32),
            next_n=N,
        )
        cache = SimpleNamespace(
            fp4=False,
            rows_per_block=PAGE,
            values=torch.zeros(4, PAGE, 144, dtype=FP8),
        )
        query, weights = torch.zeros(B * N, 32, 128), torch.zeros(B * N, 32)
        ids = torch.zeros(B * N, 8, dtype=torch.int32)
        score._score_paged(query, weights, cache, rows, 8, 1.0, False, None, ids)
        return list(calls)

    return go


def test_prefill_is_asked_once_a_pass_and_leaves_short_bands_to_aiter(
    mods, monkeypatch, caplog
):
    """Three bands of a pass, the last of 7 rows: the kernel takes blocks of 16."""
    calls, asked, score, index_stream = [], [], mods.score, mods.stream
    monkeypatch.setitem(sys.modules, index_stream.__name__, index_stream)
    monkeypatch.setattr(score._k31_kern, "mqa", None, raising=False)
    monkeypatch.setattr(score, "top_k_per_row_decode", lambda *a, **k: None)
    aiter = lambda **k: calls.append(("aiter", k["Q"].shape[0]))
    monkeypatch.setattr(score, "fp8_mqa_logits", aiter)
    new = lambda query, *a: calls.append(("stream", query.shape[0]))
    monkeypatch.setattr(index_stream, "score_prefill", new)
    refusal = [None]
    ask = lambda *a: asked.append(a) or refusal[0]
    monkeypatch.setattr(index_stream, "prefill_refusal", ask)
    keys = torch.zeros(500, 128, dtype=FP8), torch.zeros(500, 1)
    monkeypatch.setattr(score, "_gather_pass_keys", lambda *a: keys)
    score._say_refused.cache_clear()
    n = 39
    one = SimpleNamespace(lo=0, hi=n, stride=n, key_base=0, world=1, strides=None)
    one.bands = ((0, 16), (16, 32), (32, n))
    rows = SimpleNamespace(
        concat=SimpleNamespace(row_starts=torch.zeros(n, dtype=torch.int32)),
        workspace=SimpleNamespace(packed_logits=lambda: torch.zeros(1000)),
        passes=(one,),
        row_ends=torch.full((n,), 64, dtype=torch.int32),
        packed_offsets=torch.zeros(n, dtype=torch.int32),
        width=64,
    )
    query, weights = torch.zeros(n, 32, 128, dtype=FP8), torch.zeros(n, 32)
    ids = torch.zeros(n, 8, dtype=torch.int32)

    def go(on):
        calls.clear(), asked.clear()
        env = SimpleNamespace(
            ATOM_INDEX_FP8_STREAM_PREFILL=on, ATOM_INDEX_SCORE_TOPK_PREFILL=False
        )
        monkeypatch.setattr(score, "envs", env)
        score._score_concat_passes(query, weights, None, rows, 8, True, ids)
        return list(calls), len(asked)

    assert go(True) == ([("stream", 16), ("stream", 16), ("aiter", 7)], 1)
    assert go(False) == ([("aiter", 16), ("aiter", 16), ("aiter", 7)], 0)
    refusal[0] = "too short"
    with caplog.at_level("WARNING", logger="atom"):
        assert go(True) == ([("aiter", 16), ("aiter", 16), ("aiter", 7)], 1)
    assert "AITER scores this band: too short" in caplog.text


def test_the_stream_kernel_scores_a_band_it_takes(band):
    ((query, pages, _, out, lengths, tables),) = band(None)
    assert query.shape == (B, N, 32, 128) and pages.dtype == torch.uint8
    assert pages.shape == (4, PAGE, 144) and out.shape == (B * N, WIDTH)
    assert lengths.shape == (B,) and tables.shape == (B, WIDTH // PAGE)


def test_a_refused_band_goes_to_aiter_and_says_so_once(band, caplog):
    with caplog.at_level("WARNING", logger="atom"):
        assert band("too wide")[0][0] == "_fp8_paged_mqa_logits"
        assert band("too wide")[0][0] == "_fp8_paged_mqa_logits"
    assert caplog.text.count("AITER scores this band: too wide") == 1
    assert band(None, on=False)[0][0] == "_fp8_paged_mqa_logits"


# ---- ATOM_INDEX_SCORE_TOPK_PREFILL: score and select without a plane of logits
PLANE = 503316480  # fp32 elements of a P server's plane


def topk_call(**change):
    rows = 40
    call = {
        "query": torch.zeros(rows, 32, 128, dtype=FP8),
        "keys": torch.zeros(500, 128, dtype=FP8),
        "scales": torch.zeros(500),
        "weights": torch.zeros(rows, 32),
        "starts": torch.zeros(rows, dtype=torch.int32),
        "ends": torch.zeros(rows, dtype=torch.int32),
        "workspace": torch.empty(8 << 20),
        "topk": 2048,
    }
    return {**call, **change}


def test_topk_prefill_takes_the_engines_passes(mods, monkeypatch):
    assert mods.topk.topk_refusal(**topk_call()).startswith("not a gfx950")
    monkeypatch.setattr(mods.topk, "prefill_refusal", mods.stream._prefill_misfit)
    assert mods.topk.topk_refusal(**topk_call()) is None


@pytest.mark.parametrize(
    "change, why",
    [
        ({"topk": 4096}, "the 4096 best keys"),
        ({"topk": 64}, "the 64 best keys"),
        ({"workspace": torch.empty(1000)}, "a workspace too small"),
        ({"workspace": torch.empty((8 << 20) + 1)[1:]}, "16-byte boundary"),
        ({"weights": torch.zeros(40, 32).to(torch.bfloat16)}, "bfloat16 weights"),
        ({"query": torch.zeros(9, 32, 128, dtype=FP8)}, "fewer than 16 rows"),
    ],
)
def test_topk_prefill_names_what_it_does_not_take(mods, monkeypatch, change, why):
    monkeypatch.setattr(mods.topk, "prefill_refusal", mods.stream._prefill_misfit)
    assert why in mods.topk.topk_refusal(**topk_call(**change))


def test_a_full_pass_fits_the_plane_it_replaces(mods):
    """A list for two rows, blocks of 16: the last block may overlap the one before."""
    assert [mods.topk.num_pairs(n) for n in (16, 17, 32, 16384)] == [8, 16, 16, 8192]
    assert mods.topk.workspace_elements(16384) < PLANE
    for rows in (16, 40, 4096, 16384):
        blocks = -(-rows // 16)
        limit = blocks * mods.topk.workspace_elements(16)
        assert mods.topk.workspace_elements(rows) <= limit


def test_bands_of_one_context_are_one_launch(mods):
    bands = ((0, 3632), (3632, 7264), (7264, 10896), (10896, 14528), (14528, 16384))
    merged = mods.topk.merge_bands(bands, (138048,) * 5, PLANE)
    assert merged == [(0, 16384, 138048, (0, 1, 2, 3, 4))]


def test_small_passes_keep_the_separate_launches(mods):
    """Too few rows to fill the CUs, or too little work to pay for a threshold."""
    for rows, keys in ((160, 900032), (1024, 131072), (4096, 32768)):
        assert mods.topk.merge_bands(((0, rows),), (keys,), PLANE) == []
    for rows, keys in ((512, 900032), (2048, 131072), (16384, 16384)):
        whole = [(0, rows, keys, (0,))]
        assert mods.topk.merge_bands(((0, rows),), (keys,), PLANE) == whole


@pytest.fixture
def any_size(mods, monkeypatch):
    monkeypatch.setattr(mods.topk, "MIN_ROWS", 16)
    monkeypatch.setattr(mods.topk, "MIN_WORK", 0)


def test_bands_of_unlike_contexts_are_launched_apart(mods, any_size):
    bands = ((8, 208), (208, 408), (408, 418), (418, 420), (420, 520))
    strides = (60032, 64000, 900032, 128, 900032)
    # The short rows keep to today's path, and part the long ones: no launch spans a gap.
    assert mods.topk.merge_bands(bands, strides, PLANE) == [
        (8, 408, 64000, (0, 1)),
        (420, 520, 900032, (4,)),
    ]


def test_a_launch_stays_within_its_workspace(mods, any_size):
    elements = 3 * mods.topk.workspace_elements(16)
    bands = ((0, 32), (32, 48), (48, 64), (64, 164))
    assert mods.topk.merge_bands(bands, (640,) * 4, elements) == [
        (0, 48, 640, (0, 1)),
        (48, 64, 640, (2,)),
    ]


@pytest.fixture
def topk_pass(mods, monkeypatch, any_size):
    """`go(on, stable, refusal)`: who takes the bands of a pass whose rows 10 .. 58
    come in bands of 16, 16, 9 and 7 rows, the last of other contexts."""
    calls, score = [], mods.score
    monkeypatch.setitem(sys.modules, mods.stream.__name__, mods.stream)
    monkeypatch.setitem(sys.modules, mods.topk.__name__, mods.topk)
    monkeypatch.setattr(mods.stream, "prefill_topk", mods.topk, raising=False)
    monkeypatch.setattr(score._k31_kern, "mqa", None, raising=False)
    monkeypatch.setattr(score, "_sampled_topk", lambda *a: True)
    topk = lambda *a, **k: calls.append(("top-k", a[2].shape[0]))
    monkeypatch.setattr(score, "top_k_per_row_decode", topk)
    aiter = lambda **k: calls.append(("aiter", k["Q"].shape[0]))
    monkeypatch.setattr(score, "fp8_mqa_logits", aiter)

    def new(query, keys, scales, weights, starts, ends, ids, workspace, longest):
        assert len(weights) == len(starts) == len(ends) == len(ids) == len(query)
        assert scales.shape == (500,) and workspace.numel() == 8 << 20
        ids[:] = starts.view(-1, 1)
        calls.append(("new", len(query), longest))

    monkeypatch.setattr(mods.topk, "topk_prefill", new)
    keys = torch.zeros(500, 128, dtype=FP8), torch.zeros(500, 1)
    monkeypatch.setattr(score, "_gather_pass_keys", lambda *a: keys)
    lo, hi, n = 10, 58, 60
    one = SimpleNamespace(
        lo=lo,
        hi=hi,
        stride=hi - lo,
        key_base=100,
        keys=500,
        world=1,
        strides=(64, 64, 64, 448),
        bands=((10, 26), (26, 42), (42, 51), (51, hi)),
    )
    rows = SimpleNamespace(
        concat=SimpleNamespace(row_starts=torch.arange(100, 100 + n).int()),
        workspace=SimpleNamespace(packed_logits=lambda: torch.empty(8 << 20)),
        passes=(one,),
        row_ends=torch.full((n,), 64, dtype=torch.int32),
        packed_offsets=torch.zeros(n, dtype=torch.int32),
        width=448,
    )
    query, weights = torch.zeros(n, 32, 128, dtype=FP8), torch.zeros(n, 32)

    def go(on=True, stable=False, refusal=None):
        calls.clear()
        env = SimpleNamespace(
            ATOM_INDEX_SCORE_TOPK_PREFILL=on, ATOM_INDEX_FP8_STREAM_PREFILL=False
        )
        monkeypatch.setattr(score, "envs", env)
        monkeypatch.setattr(mods.topk, "topk_refusal", lambda *a: refusal)
        ids = torch.full((n, 8), -7, dtype=torch.int32)
        score._score_concat_passes(query, weights, None, rows, 8, stable, ids)
        return list(calls), ids

    return go


def test_the_new_launches_take_the_bands_they_can(topk_pass):
    calls, ids = topk_pass()
    # Three bands of like rows at once; the 7 rows of another context are scored as before.
    assert calls == [("new", 41, 64), ("aiter", 7)]
    assert ids[:, 0].tolist() == [-7] * 10 + list(range(10, 51)) + [-7] * 9


def test_the_switch_and_a_stable_top_k_keep_todays_path(topk_pass, mods, caplog):
    today = [("aiter", n) for n in (16, 16, 9, 7)]
    assert topk_pass(on=False)[0] == today
    stable = topk_pass(stable=True)[0]
    assert [c for c in stable if c[0] != "top-k"] == today
    mods.score._say_refused.cache_clear()
    with caplog.at_level("WARNING", logger="atom"):
        assert topk_pass(refusal="too odd")[0] == today
        assert topk_pass(refusal="too odd")[0] == today
    assert caplog.text.count("AITER scores this band: too odd") == 1
