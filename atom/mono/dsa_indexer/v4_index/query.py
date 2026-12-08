# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DeepSeek-V4 indexer query's stages both mono indexers share (the fused
one's ``kernels.index_query``, the standalone one's ``query``): its scratch,
the head weights' reduction, the query poll and the E2M1 rounding.
"""

import flydsl.expr as fx

from atom.mono.device.ops import lane_gather, row_shr
from atom.mono.dsa_indexer.v4_index import plan as ip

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
