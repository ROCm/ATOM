# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's (``kernels.attention.kda``) plan, without FlyDSL, so that a CPU test
can check it: where K1 reads ``f_b_proj`` when it is the ``ptpc_fp8`` plane
(``preshuffle``), ``HEAD_DIM`` columns a row, checked against
``pack_ptpc_fp8``'s plane (as ``atom.mono.plan.arith``: the kernel calls these
on traced values, the test on ints); and the GEMV staging of each step shape.
"""

from atom.models.kimi_k3.mono.config import HEAD_DIM, groups
from atom.mono.plan.preshuffle import w8_offset


def fb_w8_offset(h, wave, lane):
    """The dword of the lane's first f_b operand in the FP8 plane: wave w's rows
    16 w .. of head h, row lane % 16 of them, K columns 32 g .. (g = lane / 16)."""
    return (
        w8_offset(h * HEAD_DIM + wave * 16, lane % 16, lane // 16 * 32, HEAD_DIM) // 4
    )


def fb_w8_dword(at, j):
    """The dword of the lane's 16 B half j in the FP8 plane (K columns
    32 g + 16 j .. of its row: f_b operands 2 j and 2 j + 1, 8 B apart),
    ``at`` the lane's first (``fb_w8_offset``)."""
    return at + w8_offset(0, 0, 16 * j, HEAD_DIM) // 4


def gemv_staging(s: int, qlen: int, w8: bool) -> dict:
    """``gemv_groups``' staging for an s-row step of ``qlen`` tokens a request,
    its weights FP8 (``w8``) or bf16 (``KdaPreBuild.gemv_unit`` / ``x_ahead``):
    from three token groups on, a column group a unit with x four units ahead;
    else two groups a unit with x one ahead; at a shape where that spills, its
    ``LEAN_STAGING``; at the shape ``AHEAD_STAGING`` was measured at, the
    weights ahead."""
    staging = LEAN_STAGING.get((s, qlen, w8), AHEAD_STAGING.get((s, qlen)))
    if staging is not None:
        return dict(staging)
    return {"gemv_unit": 1, "x_ahead": 4} if groups(s) >= 3 else {}


# (rows, qlen, w8) -> the staging of a K1 build that spills at the default
# one, which the build gate refuses (the step takes the original path): K4
# batch 5 and 9 on bf16 weights. A column group a unit, x fewer units ahead --
# the same sums. Measured (gfx950 AOT) at these shapes: qlen 5, both state
# pools, with and without ReplaySSM, every AttnRes block count of Kimi-K3.1's
# KDA layers (1 .. 8, with and without a block write). There the default spills
# on bf16 weights and not on FP8 ones, so FP8 keeps it, as does every other
# shape but ``AHEAD_STAGING``'s.
LEAN_STAGING = {
    (25, 5, False): {"gemv_unit": 1},
    (45, 5, False): {"gemv_unit": 1, "x_ahead": 3},
}


# (rows, qlen) -> the staging with the weights two column groups ahead
# (``KdaPreBuild.w_ahead``), bf16 and FP8 weights: K4 batch 4, two token groups,
# the second of four rows. A wave's loads complete in issue order (vmcnt), so
# an x load issued after a unit's weights, stored (waited for) ``x_ahead`` - 1
# units on, waits for them too: the weights stay in flight their two column
# groups (2 G units) only with x 2 G - 1 = 3 ahead; more only costs VGPRs.
# Measured at this shape only: K1 -6.8% on bf16 planes (T0, same sums), -3.2%
# on FP8 planes (3 of 3 paired rounds). At 17 and 19 rows the build spills (as
# the default does there, gfx950 AOT, qlen 1), at 18 only this one does.
AHEAD_STAGING = {
    (20, 5): {"gemv_unit": 1, "w_ahead": 2, "x_ahead": 3},
}
