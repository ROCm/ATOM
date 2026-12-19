# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1's indexer projections (FULL / REINDEX layers): the index query and the
head weights the scorer reads, bit for bit the original chain
(``Indexer.project`` then ``quantize_query_rows`` and ``scale_indexer_weights``,
``p31_indexer_plan.md``). The indexer is replicated: every rank computes all 32
heads, as the original does.

    iw      (32 tasks, a row of weights_proj [32, 5120] each, a wave a token): aiter
            ``wv_splitk_small<bf16, 64, 1, 1, 8, 4, 6>`` -- a lane's 8-element
            chunks at k = k1 + 512 k2 + 8 lane in (k1, k2) order, each
            (a0 b0, a1 b1) then fma chains on the even and odd elements, the
            chunk's x + y added to the lane's sum; across lanes v_add_f32 dpp
            row_shr 8, 4, 2, wave_shr 1, row_bcast 15, row_bcast 31, lane 63
            (``harness/p31_wvsplitk_emul.py``) -> bf16 -> IW
    iq      (256 tasks, 16 rows of wq_b [4096, 1280], ``attn_pre.stage_iq``):
            the FP8 GEMV of the q latent -> bf16 -> GPT-J RoPE on each head's
            dims 64..127 -> IQ
    iquant  (S x 32 tasks, a (token, head) row of 128): aiter
            ``dynamic_per_token_scaled_quant``: amax (seeded 1e-10),
            scale = rn(amax x f32(1/448)), inv = 1 / scale (IEEE), e4m3 of
            clamp(rn(x inv), +-448); then the head weight rn(rn(w q_scale) x
            weights_scale) -> global ``iq_out`` / ``iqs_out`` / ``iw_out``;
            on the FP4 plane (``stage_iquant_fp4``) ``quantize_fp4``'s group-32
            E8M0 E2M1 instead, the scales in the row-group scorer's packed
            order and the weight rn(w x weights_scale)
"""

import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr

from atom.mono.device.ops import (
    bf_hi,
    bf_lo,
    butterfly,
    lane_gather,
    row_shr,
    traced,
)
from atom.mono.dsa_indexer import plan as ip

# shared with the V4.1 layer kernels' fused indexer
IDX_ROWS = ip.HEADS * ip.DIM  # 4096

IDX_ROPE = 64  # a head's rotated tail

IDX_WEIGHTS_SCALE = ip.DIM**-0.5 * ip.HEADS**-0.5  # 1/64: exact

IW_TASKS = ip.HEADS  # a row a task, a wave a token

AMAX_SEED = 1e-10


def scratch_pairs(tokens: int, hidden: int) -> dict[str, int]:
    return {
        "nb": tokens * hidden // 2,  # the normed row, bf16 pairs
        "iq": tokens * IDX_ROWS // 2,  # the rotated index query, bf16 pairs
        "iw": tokens * ip.HEADS,  # weights_proj out, f32 of bf16
    }


def _wv_reduce(v, lane):
    """wv_splitk's cross-lane v_add_f32 dpp chain, the value lane 63 ends with."""
    for k in (8, 4, 2):
        v = row_shr(v, lane, k) + v
    moved = lane_gather(v.bitcast(fx.Int32), fx.max(lane - 1, 0)).bitcast(fx.Float32)
    v = fx.Float32((lane >= 1).select(moved + v, v))  # wave_shr:1
    row = lane // 16
    b15 = lane_gather(v.bitcast(fx.Int32), fx.max(row * 16 - 1, 0)).bitcast(fx.Float32)
    v = fx.Float32((row % 2 == 1).select(b15 + v, v))
    b31 = lane_gather(v.bitcast(fx.Int32), 31).bitcast(fx.Float32)
    v = fx.Float32((row >= 2).select(b31 + v, v))
    return lane_gather(v.bitcast(fx.Int32), 63).bitcast(fx.Float32)


def poll_query(c, t, h, lane):
    """Token t, head h: the lane's pair of the index query and the head's weight,
    one poll batch (IW in the peer buffer in a token-parallel launch: IWG)."""
    q = (c["iq"], (t * IDX_ROWS + h * ip.DIM) // 2 + lane, 1)
    w = (c["iw"], t * ip.HEADS + h, 1)
    return c["poll"]([q, w])


FP4_MIN_AMAX = 6.0 * 2.0**-126  # the smallest normal times E2M1's max


def _e2m1(x):
    """The E2M1 nibble of ``x`` (a value over its scale): nearest-even with
    ``quantize_fp4``'s asymmetric midpoints, the sign bit x's."""
    m = abs(x)
    code = fx.Int32(0)
    for edge, value, inclusive in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False), (1.75, 4, True),
        (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):  # fmt: skip
        past = (m >= fx.Float32(edge)) if inclusive else (m > fx.Float32(edge))
        code = fx.Int32(past.select(fx.Int32(value), code))
    sign = (x.bitcast(fx.Int32) >> 31) & 1
    return code | (sign << 3)


@traced
def head_weight_sum(x_at, wvs, ks, hidden, lane):
    """wv_splitk's per-lane FMA order and cross-lane reduction, shared by K1
    and the standalone projection; ``x_at(i)`` gives the row's chunk at
    ``ks[i]`` (callers choose LDS or global loads, and when they issue them)."""
    total = fx.Float32(0.0)
    for i in range_constexpr(len(ks)):
        xv, wv = x_at(i), wvs[i]
        ax, ay = [bf_lo(xv[j]) for j in range(4)], [bf_hi(xv[j]) for j in range(4)]
        bx, by = [bf_lo(wv[j]) for j in range(4)], [bf_hi(wv[j]) for j in range(4)]
        accx, accy = ax[0] * bx[0], ay[0] * by[0]
        for j in range_constexpr(1, 4):
            accx = fx.Float32(fmath.fma(ax[j], bx[j], accx))
            accy = fx.Float32(fmath.fma(ay[j], by[j], accy))
        total = fx.Float32(
            (ks[i] + lane * 8 < hidden).select(total + (accx + accy), total)
        )
    return _wv_reduce(total, lane)


def _group_max(v):
    """Max over a 32-dim group's 16 lanes (a dim pair a lane)."""
    return butterfly(v, (1, 2, 4, 8), fx.max)


def fp4_group_scale(x0, x1, group_max=_group_max):
    """A dim pair's group-32 E8M0 code and its scale's exact inverse;
    ``group_max`` reduces the lanes' |x| maxima over the group's 16 lanes."""
    amax = group_max(fx.max(abs(x0), abs(x1)))
    bits = (fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)).bitcast(
        fx.Int32
    )
    code = (bits >> 23) + fx.Int32(
        ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
    )
    return code, ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)


def fp4_pair_byte(x0, x1, inv):
    """The pair's two E2M1 nibbles at ``fp4_group_scale``'s inverse, the even
    dim the low nibble."""
    return _e2m1(x0 * inv) | (_e2m1(x1 * inv) << 4)


def quantize_fp4_pair(x0, x1, group_max=_group_max):
    """Group-32 E8M0 scale and two E2M1 nibbles in the reader's lane order."""
    code, inv = fp4_group_scale(x0, x1, group_max)
    return fp4_pair_byte(x0, x1, inv), code
