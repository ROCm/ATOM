# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K1's staging at every K4 (5-row) width compiles without scratch, which the
build gate requires: 25 and 45 rows at ``kda.LEAN_STAGING``, the rest at the
default. The lean staging moves only when x is loaded (the same sums)."""

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels


def test_lean_widths_move_only_the_staging():
    for rows, staging in k1.LEAN_STAGING.items():
        assert k1.gemv_staging(rows) == staging
        assert set(staging) <= {"gemv_unit", "x_ahead"}


@pytest.mark.parametrize("replay_cap", [0, 16])
@pytest.mark.parametrize("state16", [False, True])
@pytest.mark.parametrize("rows", range(5, 61, 5))
def test_k4_widths_compile_without_scratch(
    rows, state16, replay_cap, tmp_path, monkeypatch
):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    key = k1.KdaPreBuild(
        tokens=rows,
        qlen=5,
        nblocks=3,
        delta=True,
        state_len=7,
        state16=state16,
        replay_cap=replay_cap,
        replay_window=5 if replay_cap else 0,
        **k1.gemv_staging(rows),
    )
    launcher = k1.build(key)
    compile_kernels([(launcher, k1.ABI)])
    (r,) = launcher_resources(launcher)
    assert r["scratch"] == r["vgpr_spill"] == 0, (rows, r)
