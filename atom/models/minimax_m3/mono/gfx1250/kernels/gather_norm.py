# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 kernel: the routed MoE's gather-reduce and the next layer's input norm in one launch (TP 1, one rank a MoE).

Two launches do this otherwise. aiter's gather-reduce writes ``out = bf16(bf16(bf16(sum_k w_k * row_k) *
scale) + addend)``: a token's four routed rows, the routed scale, the shared expert's row. The input norm
(``gemma_norm`` without its bf16 row) reads ``out`` back, adds the residual, normalises and writes MXFP8.

Here a workgroup takes a token through both. Every rounding step stays where it was (``norm_math.py`` for the
norm's), so the bytes are the same; ``out`` itself is never written.
"""

from __future__ import annotations

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    create_buffer_resource_from_addr,
)
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .lanes import (
    BLOCK,
    _add_bf16x2,
    _bf16x2,
    _bf_pair,
    _high_mask,
    _pair,
    _twice_plus_bf16x2,
)

HIDDEN = M.HIDDEN
#: Workgroups of a launch at most: each takes every ``MAX_BLOCKS``-th token. As many as the compute units of an
#: MI455X hold at once: at 16384 tokens 768 of them take 108 us, 512 take 115, 1024 take 130.
MAX_BLOCKS = 768
TOPK = 4


def make_gather_norm(*, max_rows: int, scale: float):
    """``scale``: the routed scale, baked in (1.0: no multiply)."""
    row_bytes = HIDDEN * 2
    row_b, map_b = max_rows * row_bytes, max_rows * TOPK * 4
    bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    kname = f"m3_moe_gather_norm_s{bits:08x}"
    doubled = float(scale) == 2.0  # MiniMax-M3's

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def gather_norm(
        a_rows: fx.Int64,  # [*, hidden] bf16: the experts' output rows
        a_map: fx.Int64,  # [n, 4] i32: a token's rows in a_rows, < 0 for a dropped route
        a_gw: fx.Int64,  # [n, 4] fp32
        a_add: fx.Int64,  # [n, hidden] bf16
        a_res: fx.Int64,  # [n, hidden] bf16
        a_w: fx.Int64,  # [hidden] bf16
        a_ro: fx.Int64,
        a_q: fx.Int64,
        a_qs: fx.Int64,
        n: fx.Int32,
        blocks: fx.Int32,
        eps: fx.Float64,
    ):
        rs_map = create_buffer_resource_from_addr(a_map, num_records_bytes=map_b)
        rs_gw = create_buffer_resource_from_addr(a_gw, num_records_bytes=map_b)
        rs_add = create_buffer_resource_from_addr(a_add, num_records_bytes=row_b)
        rs_res = create_buffer_resource_from_addr(a_res, num_records_bytes=row_b)
        rs_ro = create_buffer_resource_from_addr(a_ro, num_records_bytes=row_b)
        rs_w = create_buffer_resource_from_addr(a_w, num_records_bytes=row_bytes)
        rs_q = create_buffer_resource_from_addr(
            a_q, num_records_bytes=max_rows * HIDDEN
        )
        rs_qs = create_buffer_resource_from_addr(
            a_qs, num_records_bytes=max_rows * (HIDDEN // 32)
        )
        lds = M.words()
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave, packs = M.place(tid)
        gain = M.gains(rs_w, packs)
        eps_pair = M.split(eps)
        high = _high_mask()
        zero = Vec.filled(2, 0.0, fx.Float32)

        def four(rs, t):
            """A token's four entries of a table, in scalar registers."""
            at = t * fx.Int32(TOPK)
            return Vec(buffer_load(rs, at, vec_width=4, dtype=T.i32, is_scalar=True))

        def routed(row):
            live = row >= fx.Int32(0)
            # A dropped route reads zeros: a descriptor of no bytes.
            rs_row = create_buffer_resource_from_addr(
                a_rows + fx.Int64(live.select(row, fx.Int32(0))) * fx.Int64(row_bytes),
                num_records_bytes=live.select(fx.Int32(row_bytes), fx.Int32(0)),
            )
            return M.load_row(rs_row, fx.Int32(0), packs)

        t = fx.Int32(fx.block_idx.x)
        while t < n:
            rows, gw = four(rs_map, t), four(rs_gw, t).bitcast(fx.Float32)
            at = t * fx.Int32(row_bytes)
            ress, adds = M.load_row(rs_res, at, packs), M.load_row(rs_add, at, packs)
            r = [routed(fx.Int32(rows[k])) for k in range_constexpr(TOPK)]
            w = [_pair(gw[k], gw[k]) for k in range_constexpr(TOPK)]
            s = []
            for j in range_constexpr(M.PACKS):
                out = []
                for c in range_constexpr(4):
                    # 0 + w * r is one instruction, and +0 where the product is -0
                    v = fx.math.fma(w[0], _bf_pair(fx.Int32(r[0][j][c]), high), zero)
                    for k in range_constexpr(1, TOPK):
                        v = v + w[k] * _bf_pair(fx.Int32(r[k][j][c]), high)
                    o, a = _bf16x2(v), fx.Int32(adds[j][c])
                    if const_expr(doubled):
                        o = _twice_plus_bf16x2(o, a)
                    else:
                        if const_expr(float(scale) != 1.0):
                            by = Vec.filled(2, float(scale), fx.Float32)
                            o = _bf16x2(_bf_pair(o, high) * by)
                        o = _add_bf16x2(o, a)
                    out.append(o)
                sj, ro = M.add_residual(out, ress[j])
                s.append(sj)
                M.store_pack(rs_ro, at, packs[j], ro)
            y = M.normed(s, gain, lane, wave, lds, aiter=False, eps=eps_pair)
            M.store_mx(rs_q, rs_qs, t, tid, y, M.group_tops(y, high), "fp8")
            t = t + blocks

    @flyc.jit
    def run(
        a_rows: fx.Int64,
        a_map: fx.Int64,
        a_gw: fx.Int64,
        a_add: fx.Int64,
        a_res: fx.Int64,
        a_w: fx.Int64,
        a_ro: fx.Int64,
        a_q: fx.Int64,
        a_qs: fx.Int64,
        n: fx.Int32,
        blocks: fx.Int32,
        eps: fx.Float64,
        stream: fx.Stream,
    ):
        gather_norm(
            a_rows, a_map, a_gw, a_add, a_res, a_w, a_ro, a_q, a_qs, n, blocks, eps
        ).launch(grid=(blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run
