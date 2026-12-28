# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's GEMV staging decision (``kda_plan.gemv_staging``, no FlyDSL): the lean
staging only at the exact shapes it was measured at -- 25 and 45 rows at qlen
5 on bf16 weights --, the weights ahead only at 20 rows at qlen 5 (bf16 and
FP8), and the default staging at every other (rows, qlen, weights) a K1 build
can have."""

import pytest

from atom.models.kimi_k3.mono.config import MAX_QLEN, MAX_ROWS, groups
from atom.models.kimi_k3.mono.kda_plan import AHEAD_STAGING, LEAN_STAGING, gemv_staging


def _default(rows):
    return {"gemv_unit": 1, "x_ahead": 4} if groups(rows) >= 3 else {}


def test_the_lean_shapes():
    assert gemv_staging(25, 5, False) == {"gemv_unit": 1}
    assert gemv_staging(45, 5, False) == {"gemv_unit": 1, "x_ahead": 3}
    assert set(LEAN_STAGING) == {(25, 5, False), (45, 5, False)}
    for staging in LEAN_STAGING.values():
        assert set(staging) <= {"gemv_unit", "x_ahead"}


@pytest.mark.parametrize("w8", [False, True])
def test_the_weights_ahead_shape(w8):
    assert set(AHEAD_STAGING) == {(20, 5)}
    assert gemv_staging(20, 5, w8) == {"gemv_unit": 1, "w_ahead": 2, "x_ahead": 3}


@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("qlen", range(1, MAX_QLEN + 1))
def test_every_other_shape_keeps_the_default(qlen, w8):
    for rows in range(qlen, MAX_ROWS + 1, qlen):
        if (rows, qlen, w8) in LEAN_STAGING or (rows, qlen) in AHEAD_STAGING:
            continue
        assert gemv_staging(rows, qlen, w8) == _default(rows), (rows, qlen, w8)


def test_a_returned_staging_is_a_copy():
    gemv_staging(25, 5, False)["x_ahead"] = 9
    assert gemv_staging(25, 5, False) == {"gemv_unit": 1}
