# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K2's expert loop: the ug rounds before the queue's last UG_QUEUED placed
(``run_ug``) and the down's ug flags loaded a batch ahead (``stage_down``).
Both keep every task's work and result; only when a CTA learns of it
changes."""

import random

import pytest
from conftest import gpu_stack_import

moe = gpu_stack_import("atom.models.kimi_k3.mono.kernels.stages.moe")
k2 = gpu_stack_import("atom.models.kimi_k3.mono.kernels.layer")


def _ug_tasks(total, place, seed):
    """``run_ug``'s task sequence on every CTA (``place``: rounds below
    ``placed`` placed, else only the first, the queue's scheme before), the
    queue's atomics landing in a random order across CTAs: ({bid: [task, ..]},
    claims taken from the queue)."""
    n = moe.BLOCKS
    placed = max(total // n - moe.UG_QUEUED, 1) if place else 1
    rng = random.Random(seed)
    queue = 0
    done = {bid: [] for bid in range(n)}
    nxt = {bid: n - 1 - bid for bid in range(n)}
    rounds = {bid: 0 for bid in range(n)}
    live = [bid for bid in range(n) if nxt[bid] < total]
    while live:
        bid = rng.choice(live)
        done[bid].append(nxt[bid])
        rounds[bid] += 1
        r = rounds[bid]
        if r < placed:
            nxt[bid] = n - 1 - bid + n * r
        elif total > n * placed:
            nxt[bid] = n * placed + queue
            queue += 1
        else:
            nxt[bid] = total
        if nxt[bid] >= total:
            live.remove(bid)
    return done, queue


@pytest.mark.parametrize("nu", [1, 16, 21, 22, 43, 62, 86, 113, 188, 270, 350, 448])
def test_ug_runs_every_task_once(nu):
    total = nu * moe.UG_GROUPS
    n = moe.BLOCKS
    placed = max(total // n - moe.UG_QUEUED, 1)
    for seed in range(3):
        done, _ = _ug_tasks(total, True, seed)
        assert sorted(t for ts in done.values() for t in ts) == list(range(total))
        for bid, ts in done.items():
            rounds = [n - 1 - bid + n * r for r in range(placed)]
            assert ts[:placed] == [t for t in rounds if t < total]


@pytest.mark.parametrize("nu", [62, 113, 188, 350])
def test_placing_takes_fewer_claims(nu):
    total = nu * moe.UG_GROUPS
    _, queued = _ug_tasks(total, False, 0)
    _, placed = _ug_tasks(total, True, 0)
    assert placed <= queued
    if total >= (moe.UG_QUEUED + 2) * moe.BLOCKS:
        assert queued - placed == moe.BLOCKS * (total // moe.BLOCKS - moe.UG_QUEUED - 1)


@pytest.mark.parametrize("rows", [5, 20, 42, 64])
def test_compile_keeps_hand_offs_and_resources(rows, tmp_path, monkeypatch):
    from atom.mono.plan.trace import Space
    from atom.mono.runtime.code_objects import launcher_code_objects
    from atom.mono.runtime.compile import kernel_resources, trace

    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    launcher = k2.build(k2.K2Build(tokens=rows, nblocks=4))
    rec = trace(launcher, k2.ABI)
    access = {(a.stage, a.region, a.space, a.kind) for a in rec.accesses}
    assert ("k2.down", "ugf", Space.SCRATCH, "poll") in access
    assert ("k2.ug", "ugf", Space.SCRATCH, "put") in access
    (elf,) = launcher_code_objects(launcher)
    r = kernel_resources(elf)
    assert r["scratch"] == r["vgpr_spill"] == 0, r
    assert r["lds"] <= 163840, r
