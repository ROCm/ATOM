# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1 with a lean GEMV staging (``kda_plan.LEAN_STAGING``: a column group a
unit, x fewer units ahead) writes what its default staging writes, bit for
bit: only when x and the weights are loaded moves, not the sums. Checked at
widths where both stagings build without scratch (the lean shapes are
lean because the default spills there): 30 rows (two token groups, as 25)
and 40 rows (three, as 45), at qlen 5, plain and with ReplaySSM, on the
inputs of ``test_kimi_k3_mono_fp16_state_twin``."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl", reason="K1 is a FlyDSL kernel")
pytest.importorskip("aiter", reason="K1 launches through aiter's FlyDSL shim")

from atom.models.kimi_k3.mono.kda_plan import LEAN_STAGING, gemv_staging
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from tests.models.test_kimi_k3_mono_fp16_state_twin import _bits, _case, _launch

# each lean staging at a width of as many token groups: 25 rows' at 30, 45 rows' at 40
LEAN = {30: LEAN_STAGING[(25, 5, False)], 40: LEAN_STAGING[(45, 5, False)]}


@pytest.mark.parametrize("replay", [False, True], ids=["plain", "replayssm"])
@pytest.mark.parametrize("rows", sorted(LEAN))
def test_lean_staging_writes_what_the_default_writes(rows, replay):
    requests = rows // 5
    if replay:
        # the odd requests flush (h_rec + 2 * window > cap 24: 15 .. 19 records),
        # the even ones replay without one (-1: none committed, 0 or 8)
        h_rec = tuple(
            15 + r // 2 if r % 2 else 4 * (r % 4) - (r == 0) for r in range(requests)
        )
        flush = tuple(r % 2 == 1 for r in range(requests))
        case = _case(requests, 5, 24, h_rec, flush)
    else:
        case = _case(requests, 5)
    default = gemv_staging(rows, 5, False)
    assert default != LEAN[rows]
    lean_rows = {30: 25, 40: 45}[rows]
    assert k1.groups(rows) == k1.groups(lean_rows)
    runs = {}
    for name, staging in (("default", default), ("lean", LEAN[rows])):
        key = replace(case.key, **{"gemv_unit": 2, "x_ahead": 1, **staging})
        assert not k1.lds_refusal(key)
        runs[name] = _launch(replace(case, key=key), state16=True)
    assert runs["default"]["core"].any(), "K1 wrote no core rows"
    # the states K1 stored: every slot plain; under ReplaySSM a flushed checkpoint
    moved = (runs["default"]["rstate"] != case.pool).flatten(1).any(1)
    assert set(moved.nonzero().flatten().tolist()) == case.changed
    for name in [*case.written, "rstate"]:
        assert torch.equal(
            _bits(runs["lean"][name]), _bits(runs["default"][name])
        ), name
