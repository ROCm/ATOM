# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 mono column gather (``kernels.col_gather``): a sharded step
leaves each rank only its own columns, and one launch pushes them to every
rank and lands every column in place. Here, without a GPU, the plan:
every (rank, plane, row, column) pushed once, every (row, plane, column)
landed once, each in its own CG pairs inside the peer buffer's CG region,
and the runner's choice of gathers."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from aiter_stub import _drop, atom_without_aiter

pytest.importorskip("flydsl")


@pytest.fixture(scope="module")
def M():
    before = set(sys.modules)
    with atom_without_aiter() as load:
        cg = load("atom.models.deepseek_v41.mono.kernels.col_gather")
        layout = load("atom.models.deepseek_v41.mono.kernels.peer_layout")
        runner = load("atom.models.deepseek_v41.mono.runner")
        yield SimpleNamespace(cg=cg, layout=layout, runner=runner)
    for name in set(sys.modules) - before:
        if name.startswith("atom.models.deepseek_v41.mono"):
            _drop(name)


def _settle_past_a_wave(cg, state, taps, tp) -> bool:
    """A settle whose (row, quad) pushes span more than one wave (refused)."""
    lanes = cg.THREADS // cg.WAVES
    return state == cg.State.SETTLE and lanes % ((cg.HC + taps) * tp) != 0


def builds(cg):
    for state in cg.State:
        for taps in range(cg.MAX_TAPS + 1):
            if state == cg.State.NONE and taps == 0:
                continue
            for tp in (2, 4, 8):
                if _settle_past_a_wave(cg, state, taps, tp):
                    continue
                for rows in (1, 6, 11, 48):
                    yield cg.ColGatherBuild(rows=rows, taps=taps, state=state, tp=tp)


def test_a_settle_past_one_wave_is_refused(M):
    """SETTLE lands into the residual its pushes read: only where a (row,
    quad)'s pushes are one wave's lanes, every one reads before a land."""
    cg = M.cg
    refused = [
        (taps, tp)
        for taps in range(cg.MAX_TAPS + 1)
        for tp in (2, 4, 8)
        if _settle_past_a_wave(cg, cg.State.SETTLE, taps, tp)
    ]
    assert refused and (0, 8) not in refused  # the runner's settle builds
    for taps, tp in refused:
        with pytest.raises(AssertionError, match="past one wave"):
            cg.ColGatherBuild(rows=6, taps=taps, state=cg.State.SETTLE, tp=tp)


def tuple_keys(columns, extents):
    """Tuples of ``columns`` (int arrays), each inside [0, its extent), as one
    mixed-radix key each: distinct tuples, distinct keys; every tuple of the
    extents' product, keys ``arange(prod(extents))``."""
    key = np.zeros_like(columns[0])
    for c, n in zip(columns, extents):
        assert ((0 <= c) & (c < n)).all(), n
        key = key * n + c
    return key


def test_every_column_is_pushed_to_every_rank_once(M):
    cg = M.cg
    hidden = cg.HIDDEN
    for p in builds(cg):
        g = np.arange(p.pushes)
        for rank in range(p.tp):
            dst, pl, t, col = cg.push_task(g, p, rank)
            width = hidden // p.tp
            own = np.arange(rank * width, (rank + 1) * width, 8)
            assert np.array_equal(np.unique(col), own)
            extents = (p.tp, p.planes, p.rows)
            key = tuple_keys((dst, pl, t), extents)
            assert np.array_equal(np.unique(key), np.arange(np.prod(extents)))
            whole = tuple_keys((key, col), (np.prod(extents), hidden))
            assert np.unique(whole).size == p.pushes


def test_every_column_lands_once(M):
    cg = M.cg
    for p in builds(cg):
        t, pl, col = cg.land_task(np.arange(p.lands), p)
        assert (col % 8 == 0).all()
        extents = (p.rows, p.planes, cg.HIDDEN // 8)
        key = tuple_keys((t, pl, col // 8), extents)
        assert np.array_equal(np.unique(key), np.arange(np.prod(extents)))


def test_cg_pairs_are_distinct_and_inside_the_region(M):
    cg, layout = M.cg, M.layout
    for p in builds(cg):
        # a land reads pairs at and at + 2, of 2 pairs each: 4 pairs a quad,
        # [at, at + 4): disjoint when sorted starts lie 4 or more apart
        at = np.sort(cg.cg_pair(*cg.land_task(np.arange(p.lands), p)))
        assert (np.diff(at) >= 4).all()
        _, nbytes = layout.peer_layout(p.peer)["cg"]
        assert at[-1] + 3 < nbytes // 8


def test_enough_threads_for_one_round_of_each(M):
    cg = M.cg
    for p in builds(cg):
        assert p.ctas <= cg.BLOCKS
        if p.ctas < cg.BLOCKS:
            assert p.threads >= max(p.pushes, p.lands)


@pytest.mark.parametrize(
    ("shards", "engram", "expect"),
    [
        (False, True, set()),
        (True, False, {"COLLAPSE"}),
        (True, True, {"COLLAPSE", "SETTLE"}),
    ],
)
def test_runner_builds_the_gathers_a_sharded_step_reads(M, shards, engram, expect):
    R, cg = M.runner, M.cg
    runner = R.V41MonoDecodeRunner.__new__(R.V41MonoDecodeRunner)
    runner.tp = 4
    runner.aux = SimpleNamespace(buffers=(object(), object(), object()))
    runner.model = SimpleNamespace(
        layers=[SimpleNamespace(engram=object() if engram else None)]
    )
    runner.plan = SimpleNamespace(shard=lambda s: shards)
    got = runner._gathers(6)
    assert {state.name for state in got} == expect
    if shards:
        assert got[cg.State.COLLAPSE].taps == 3
        if engram:
            assert got[cg.State.SETTLE].taps == 0
