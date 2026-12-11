# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's GEMV staging (``kda_plan.gemv_staging``) compiles without scratch, which
the build gate requires, at K4's (qlen 5) widths: every K4 width on bf16 and
FP8 weights, and the lean shapes (``LEAN_STAGING``: 25 and 45 rows on bf16)
at every AttnRes block count of Kimi-K3.1's KDA layers, with and without a
block write. Compiles on CPU (gfx950 AOT) but needs FlyDSL, which the non-GPU
CI job does not install; the staging decision itself is tested there
(``test_kimi_k3_mono_k1_staging``)."""

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.kda_plan import LEAN_STAGING, gemv_staging
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels

# (AttnRes blocks, the block written or -1) of Kimi-K3.1's KDA layers
# (``config.layer_block``): 1 .. 8 blocks, and a write at every block count
# but the last
BLOCKS = [(b, -1) for b in range(1, 9)] + [(b, b) for b in range(1, 8)]


def _scratch(rows, w8, nblocks, write_idx, state16, replay_cap, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    qlen = 5  # K4
    key = k1.KdaPreBuild(
        tokens=rows,
        qlen=qlen,
        nblocks=nblocks,
        write_idx=write_idx,
        delta=True,
        # the conv window of a pool sized for qlen - 1 draft tokens, as production
        state_len=k1.CONV_W - 1 + qlen - 1,
        state16=state16,
        w8=w8,
        replay_cap=replay_cap,
        replay_window=qlen if replay_cap else 0,
        **gemv_staging(rows, qlen, w8),
    )
    launcher = k1.build(key)
    compile_kernels([(launcher, k1.ABI)])
    (r,) = launcher_resources(launcher)
    return r["scratch"], r["vgpr_spill"]


# the recurrent-state pool (fp16 or not) and ReplaySSM are independent
# deployment settings; ReplaySSM off, at its default cap
# (ATOM_REPLAYSSM_CACHE_LEN 16) and at 24 (the cap sizes K1's record staging)
POOL = pytest.mark.parametrize("state16", [False, True])
REPLAY = pytest.mark.parametrize("replay_cap", [0, 16, 24])


@REPLAY
@POOL
@pytest.mark.parametrize("blocks", [(8, -1), (7, 7)])
@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("rows", range(5, 61, 5))
def test_k4_widths_compile_without_scratch(
    rows, w8, blocks, state16, replay_cap, tmp_path, monkeypatch
):
    scratch = _scratch(rows, w8, *blocks, state16, replay_cap, tmp_path, monkeypatch)
    assert scratch == (0, 0)


@REPLAY
@POOL
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("rows", sorted({r for r, _, _ in LEAN_STAGING}))
def test_lean_shapes_compile_without_scratch_at_every_block_count(
    rows, blocks, state16, replay_cap, tmp_path, monkeypatch
):
    assert (rows, 5, False) in LEAN_STAGING
    scratch = _scratch(rows, False, *blocks, state16, replay_cap, tmp_path, monkeypatch)
    assert scratch == (0, 0)
