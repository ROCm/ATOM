# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 mono column gather (``kernels.col_gather``): a sharded step
leaves each rank only its own columns, and one launch pushes them to every
rank and lands every column in place. Here, without a GPU, the plan:
every (rank, plane, row, column) pushed once, every (row, plane, column)
landed once, each in its own CG pairs inside the peer buffer's CG region,
and the plan's choice of gathers (``StepPlan.col_gathers``)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import _drop, atom_without_aiter, stubbed_flydsl


@pytest.fixture(scope="module")
def M():
    before = set(sys.modules)
    with atom_without_aiter() as load:
        cg = load("atom.models.deepseek_v41.mono.kernels.col_gather")
        layout = load("atom.models.deepseek_v41.mono.kernels.peer_layout")
        build_plan = load("atom.models.deepseek_v41.mono.build_plan")
        yield SimpleNamespace(cg=cg, layout=layout, build_plan=build_plan)
    for name in set(sys.modules) - before:
        if name.startswith("atom.models.deepseek_v41.mono"):
            _drop(name)


TAP_LAYERS = (1, 21, 41)


def builds(cg):
    for state in cg.State:
        taps = len(TAP_LAYERS) if state == cg.State.NONE else 0
        for tp in (2, 4, 8):
            for rows in (1, 6, 11, 48):
                yield cg.ColGatherBuild(rows=rows, state=state, tp=tp, taps=taps)


def test_the_taps_are_only_landed_alone(M):
    """The taps come from TAPG (their layers pushed them), with no residual
    plane; a residual gather carries no tap."""
    cg = M.cg
    with pytest.raises(AssertionError, match="landed from TAPG"):
        cg.ColGatherBuild(rows=6, state=cg.State.COLLAPSE, taps=3)
    with pytest.raises(AssertionError, match="landed from TAPG"):
        cg.ColGatherBuild(rows=6, state=cg.State.NONE)
    taps = cg.ColGatherBuild(rows=6, state=cg.State.NONE, taps=3)
    assert taps.pushes == 0 and taps.lands == 6 * cg.HIDDEN // 8 * 3


def test_tap_lands_read_distinct_tapg_pairs_inside_the_region(M):
    cg, layout = M.cg, M.layout
    for p in builds(cg):
        if p.state != cg.State.NONE:
            continue
        t, pl, col = cg.land_task(np.arange(p.lands), p)
        at = np.sort(layout.tapg_pair(pl, p.rows, t, col))
        assert (np.diff(at) >= 4).all()
        _, nbytes = layout.peer_layout(p.peer)["tapg"]
        assert at[-1] + 3 < nbytes // 8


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
        if p.state == cg.State.NONE:
            # the taps' layers pushed them: the gather lands only
            assert p.pushes == 0
            continue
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
        extents = (p.rows, p.planes + p.taps, cg.HIDDEN // 8)
        key = tuple_keys((t, pl, col // 8), extents)
        assert np.array_equal(np.unique(key), np.arange(np.prod(extents)))


def test_cg_pairs_are_distinct_and_inside_the_region(M):
    cg, layout = M.cg, M.layout
    for p in builds(cg):
        if p.state == cg.State.NONE:
            continue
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
    ("shards", "engram", "taps", "expect"),
    [
        (False, True, TAP_LAYERS, set()),
        (True, False, (), {"COLLAPSE"}),
        (True, False, TAP_LAYERS, {"COLLAPSE", "NONE"}),
        (True, True, TAP_LAYERS, {"COLLAPSE", "SETTLE", "NONE"}),
    ],
)
def test_the_plan_keys_the_gathers_a_sharded_step_reads(
    M, shards, engram, taps, expect
):
    cg = M.cg
    plan = SimpleNamespace(
        tp=4,
        aux_layer_ids=taps,
        layers=(SimpleNamespace(engram=engram),),
        shard=lambda s: shards,
    )
    plan.pushes_taps = lambda s: M.build_plan.StepPlan.pushes_taps(plan, s)
    got = M.build_plan.StepPlan.col_gathers(plan, 6)
    assert {state.name for state in got} == expect
    # the residual's gathers carry no tap: the tap layers pushed them
    for state in got:
        assert got[state].taps == (len(taps) if state == cg.State.NONE else 0)


def test_a_replayed_steps_taps_land_on_its_own_build(monkeypatch):
    """A replayed step uses the gather for its own row count."""
    with atom_without_aiter() as load, stubbed_flydsl():
        runner = load("atom.models.deepseek_v41.mono.runner")
        step_kernels = load("atom.mono.runtime.step_kernels")
    launched = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        runner, "_run_compiled", lambda launcher, *a: launched.append(launcher)
    )
    land = runner.cg.State.NONE
    instance = object.__new__(runner.V41MonoDecodeRunner)
    instance.kernels = {
        rows: step_kernels.StepLaunchers({("gather", rows): f"gather_s{rows}"})
        for rows in (6, 12)
    }
    instance.draft_ctx = None
    instance.plan = SimpleNamespace(
        pushes_taps=lambda rows: True,
        draft_ctx_key=lambda rows: None,
        col_gathers=lambda rows: {land: ("gather", rows)},
    )
    instance.aux = SimpleNamespace(buffers=[])
    instance.peers = SimpleNamespace(
        kernel_args=lambda: {"sym": 0, "peers": 0, "rank": 0}
    )
    positions = SimpleNamespace(numel=lambda: 6)
    assert not instance.write_context([], positions, None, None)
    assert launched == ["gather_s6"]
