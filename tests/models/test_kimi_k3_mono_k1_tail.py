# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's KDA tail hand-offs and its GEMV weight staging. A chunk task convs the
whole head's q / k itself (no QK hand-off between a head's chunks), a task's
f_b rows and ReplaySSM records are issued with its other inputs, a head split
over parts writes its conv state after the norm's poll, and K4 batch 4 (20
rows at qlen 5) keeps the GEMV's weights two column groups ahead
(``kda_plan.AHEAD_STAGING``). Each keeps every sum and its order; only the
round trips between them move."""

from dataclasses import fields

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.build_plan import K1Constants, K3Plan
from atom.models.kimi_k3.mono.kda_plan import AHEAD_STAGING, gemv_staging
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels, trace


def test_the_tail_hand_offs_are_not_build_fields():
    names = {f.name for f in fields(k1.KdaPreBuild)}
    assert not names & {"own_qk", "early_in", "cs_late"}


def test_no_qk_hand_off_region():
    key = k1.KdaPreBuild(tokens=10, qlen=5, nblocks=3, delta=True, state_len=7)
    assert "qk" not in k1.scratch_layout(key)


@pytest.mark.parametrize("w8", [False, True])
def test_w_ahead_at_the_measured_shape(w8):
    """K4 batch 4: 20 rows at qlen 5, two token groups, bf16 and FP8."""
    assert set(AHEAD_STAGING) == {(20, 5)} and k1.groups(20) == 2
    got = gemv_staging(20, 5, w8)
    assert got == {"gemv_unit": 1, "w_ahead": 2, "x_ahead": 3}


@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize(
    "rows, qlen",
    [(r, 5) for r in (5, 10, 15, 25, 30, 35, 60)]
    + [(r, 1) for r in (16, 17, 18, 19, 20)]
    + [(20, 2), (20, 4), (20, 10)],
)
def test_w_ahead_nowhere_else(rows, qlen, w8):
    assert "w_ahead" not in gemv_staging(rows, qlen, w8)


def test_only_a_build_ahead_names_w_ahead():
    base = {"qlen": 5, "nblocks": 3, "delta": True, "state_len": 7}
    plain = k1.KdaPreBuild(tokens=10, **base)
    assert "_wa" not in k1.symbol(plain)
    ahead = k1.KdaPreBuild(tokens=20, **base, **gemv_staging(20, 5, False))
    assert "_wa2" in k1.symbol(ahead)


def _plan(w8=False):
    c = K1Constants(
        layer_id=7,
        nblocks=3,
        write_idx=-1,
        eps=1e-5,
        out_eps=1e-5,
        onorm_eps=1e-5,
        lower_bound=-5.0,
        w8=w8,
    )
    return K3Plan(
        k1_layers=(c,),
        k2_layers=(),
        state_len=7,
        state16=False,
        replay_cap=0,
        replay_window=0,
        diag=False,
    )


@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("rows", [5, 18, 20, 35])
def test_keys_take_the_staging(rows, w8):
    """The plan builds K1 with ``kda_plan.gemv_staging``'s staging, the
    weights ahead at K4 batch 4 included."""
    key = _plan(w8).k1_keys(rows, 5)[7]
    staging = gemv_staging(rows, 5, w8)
    assert {f: getattr(key, f) for f in staging} == staging
    assert key.w_ahead == (2 if rows == 20 else 1)


def _resources(launcher):
    compile_kernels([(launcher, k1.ABI)])
    (r,) = launcher_resources(launcher)
    return r


@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("state16", [False, True])
@pytest.mark.parametrize("rows", [5, 10, 20, 30])
def test_compile_has_no_qk_hand_off(rows, state16, w8, tmp_path, monkeypatch):
    """Chunk tasks (5, 10 rows) and head tasks over four and two parts (20,
    30; 20 with the weights two units ahead), ReplaySSM records issued with
    the inputs (replay_cap 16), bf16 and FP8 (``w8``) weights: no QK region,
    no spill."""
    assert not k1.head_tasks(10, 5) and k1.head_tasks(20, 5)
    assert k1.head_parts(20, 5) == 4 and k1.head_parts(30, 5) == 2
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    key = k1.KdaPreBuild(
        tokens=rows,
        qlen=5,
        nblocks=3,
        delta=True,
        state_len=7,
        state16=state16,
        replay_cap=16,
        replay_window=5,
        w8=w8,
        **gemv_staging(rows, 5, w8),
    )
    launcher = k1.build(key)
    rec = trace(launcher, k1.ABI)
    assert not rec.unnamed
    assert "qk" not in {a.region for a in rec.accesses}
    r = _resources(launcher)
    assert r["scratch"] == r["vgpr_spill"] == 0, r
    print(
        {"rows": rows, "state16": state16, "w8": w8, "vgpr": r["vgpr"], "lds": r["lds"]}
    )
