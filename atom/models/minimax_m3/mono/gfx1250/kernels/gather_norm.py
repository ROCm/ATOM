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
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .lanes import BLOCK, _bf_hi, _bf_lo, _f2bf2, _mxfp8

HIDDEN = M.HIDDEN
#: Workgroups of a launch at most: each takes every ``MAX_BLOCKS``-th token. As many as the compute units of an
#: MI455X hold at once: at 16384 tokens 768 of them take 123 us, 1024 take 138, 2048 take 129.
MAX_BLOCKS = 768
TOPK = 4


def make_gather_norm(*, max_rows: int, scale: float):
    """``scale``: the routed scale, baked in (1.0: no multiply)."""
    row_bytes = HIDDEN * 2
    row_b, map_b = max_rows * row_bytes, max_rows * TOPK * 4
    bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    kname = f"m3_moe_gather_norm_s{bits:08x}"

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
        lane, wave, packs = M.place(fx.Int32(fx.thread_idx.x))
        gain = M.gains(rs_w, packs)
        eps_pair = M.split(eps)

        t = fx.Int32(fx.block_idx.x)
        while t < n:
            rows = Vec(buffer_load(rs_map, t * fx.Int32(4), vec_width=4, dtype=T.i32))
            gw = Vec(
                buffer_load(rs_gw, t * fx.Int32(4), vec_width=4, dtype=T.i32)
            ).bitcast(fx.Float32)
            offs = [
                (t * fx.Int32(HIDDEN // 8) + packs[j]) * fx.Int32(4)
                for j in range_constexpr(M.PACKS)
            ]
            adds, ress = [], []
            for j in range_constexpr(M.PACKS):
                ress.append(Vec(buffer_load(rs_res, offs[j], vec_width=4, dtype=T.i32)))
                adds.append(Vec(buffer_load(rs_add, offs[j], vec_width=4, dtype=T.i32)))
            routed = []
            for k in range_constexpr(TOPK):
                row = fx.Int32(rows[k])
                live = row >= fx.Int32(0)
                # A dropped route reads zeros: a descriptor of no bytes.
                rs_row = create_buffer_resource_from_addr(
                    a_rows
                    + fx.Int64(live.select(row, fx.Int32(0))) * fx.Int64(row_bytes),
                    num_records_bytes=live.select(fx.Int32(row_bytes), fx.Int32(0)),
                )
                routed.append(
                    [
                        Vec(
                            buffer_load(
                                rs_row,
                                packs[j] * fx.Int32(4),
                                vec_width=4,
                                dtype=T.i32,
                            )
                        )
                        for j in range_constexpr(M.PACKS)
                    ]
                )
            s = []
            for j in range_constexpr(M.PACKS):
                lo_ = [fx.Float32(0.0) for _ in range_constexpr(4)]
                hi_ = [fx.Float32(0.0) for _ in range_constexpr(4)]
                for k in range_constexpr(TOPK):
                    wk = fx.Float32(gw[k])
                    for c in range_constexpr(4):
                        v = fx.Int32(routed[k][j][c])
                        lo_[c] = lo_[c] + wk * _bf_lo(v)
                        hi_[c] = hi_[c] + wk * _bf_hi(v)
                out = []
                for c in range_constexpr(4):
                    o = _f2bf2(lo_[c], hi_[c])
                    if const_expr(float(scale) != 1.0):
                        o = _f2bf2(
                            _bf_lo(o) * fx.Float32(float(scale)),
                            _bf_hi(o) * fx.Float32(float(scale)),
                        )
                    a = fx.Int32(adds[j][c])
                    out.append(_f2bf2(_bf_lo(o) + _bf_lo(a), _bf_hi(o) + _bf_hi(a)))
                sj, ro = M.add_residual(out, ress[j])
                s.append(sj)
                buffer_store(ro.ir_value(), rs_ro, offs[j])
            y = M.normed(s, gain, lane, wave, lds, aiter=False, eps=eps_pair)
            for j in range_constexpr(M.PACKS):
                q, code, _ = _mxfp8([fx.Int32(y[j][c]) for c in range_constexpr(4)])
                M.store_mx(rs_q, rs_qs, t, packs[j], lane, q, code, 8)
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
