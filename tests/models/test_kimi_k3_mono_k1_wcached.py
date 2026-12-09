# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's one-slab, one-group bf16 GEMV weight loads without the nontemporal
hint (``kda.w_cached_at``: ``KdaPreBuild.w_cached``). Every width that takes
them compiles without scratch, which the build gate requires (a refused build
would send the step to the original path). Compile-only (no GPU);
bit-equality is in ``test_kimi_k3_mono_fp16_state_twin``."""

from dataclasses import replace

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels

CACHED = [s for s in range(1, k1.TG + 1) if len(k1.slab_plan(s)) == 1]


def test_only_one_slab_bf16_builds_take_them():
    assert CACHED == list(range(1, CACHED[-1] + 1)) and CACHED[-1] < k1.TG
    for rows in range(1, 3 * k1.TG + 1):
        want = {"w_cached": True} if rows in CACHED else {}
        assert k1.w_cached_at(rows, w8=False) == want, rows
        assert k1.w_cached_at(rows, w8=True) == {}, rows


@pytest.mark.parametrize(
    ("rows", "w8"), [(CACHED[-1] + 1, False), (24, False), (CACHED[0], True)]
)
def test_other_builds_refuse_them(rows, w8):
    key = k1.KdaPreBuild(
        tokens=rows, qlen=8 if rows % 8 == 0 else 1, nblocks=4, delta=True,
        state_len=10, w8=w8,
    )  # fmt: skip
    with pytest.raises(AssertionError, match="w_cached"):
        k1.build(replace(key, w_cached=True))


@pytest.mark.parametrize("replay_cap", [0, 16])
@pytest.mark.parametrize("state16", [False, True])
@pytest.mark.parametrize(
    ("rows", "qlen"),
    [(r, 1) for r in CACHED]
    + [(r, q) for q in (4, 5, 8) for r in (q, 2 * q) if r in CACHED],
)
def test_cached_widths_compile_without_scratch(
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
        **k1.w_cached_at(rows, w8=False),
    )
    assert key.w_cached
    launcher = k1.build(key)
    compile_kernels([(launcher, k1.ABI)])
    (r,) = launcher_resources(launcher)
    assert r["scratch"] == r["vgpr_spill"] == 0, (rows, qlen, r)
