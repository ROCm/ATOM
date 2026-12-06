# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's one-group weight loads as whole lines (``kda.w_line_at``:
``KdaPreBuild.w_cached`` on a single-slab build, ``w_paired`` on one of more
slabs). Every one-group width compiles without scratch, which the build gate
requires (a refused build would send the step to the original path).
Compile-only (no GPU); bit-equality is in ``test_kimi_k3_mono_fp16_state_twin``."""

from dataclasses import replace

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 64])
def test_only_one_group_builds_take_them(rows):
    got = k1.w_line_at(rows)
    if rows > k1.TG:
        assert got == {}
        return
    one_slab = len(k1.slab_plan(rows)) == 1
    assert got == ({"w_cached": True} if one_slab else {"w_paired": True})


def test_more_than_one_group_refuses_them():
    key = k1.KdaPreBuild(tokens=24, qlen=8, nblocks=4, delta=True, state_len=10)
    with pytest.raises(AssertionError, match="1 group"):
        k1.build(replace(key, w_cached=True))


@pytest.mark.parametrize("replay_cap", [0, 16])
@pytest.mark.parametrize("state16", [False, True])
@pytest.mark.parametrize(
    ("rows", "qlen"),
    [(r, 1) for r in range(1, 17)]
    + [(r, q) for q in (4, 5, 8) for r in (q, 2 * q, 3 * q) if r <= 16],
)
def test_one_group_widths_compile_without_scratch(
    rows, qlen, state16, replay_cap, tmp_path, monkeypatch
):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    key = k1.KdaPreBuild(
        tokens=rows,
        qlen=qlen,
        nblocks=3,
        delta=True,
        state_len=k1.CONV_W - 1 + qlen,
        state16=state16,
        replay_cap=replay_cap,
        replay_window=qlen if replay_cap else 0,
        **k1.gemv_staging(rows),
        **k1.w_line_at(rows),
    )
    launcher = k1.build(key)
    compile_kernels([(launcher, k1.ABI)])
    (r,) = launcher_resources(launcher)
    assert r["scratch"] == r["vgpr_spill"] == 0, (rows, qlen, r)
