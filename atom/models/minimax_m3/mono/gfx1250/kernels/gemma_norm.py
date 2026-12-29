# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The TP 1 Gemma RMSNorm in front of a MiniMax-M3 MXFP8 linear in one launch (gfx1250): residual add, norm and
group-32 MXFP8 (host side: ``../gemma_norm.py``).

It writes the bytes of ATOM's ``gemma_rmsnorm_mxfp8``; ``norm_math.py`` holds the sum, the root and the roundings.

A workgroup of eight waves holds one row and walks the rows ``blocks`` apart, so a prefill step of thousands of rows
needs no more than ``MAX_BLOCKS`` workgroups and each reads the weight once.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .lanes import BLOCK, _mxfp8

HIDDEN = M.HIDDEN
#: Workgroups at most: as many as the compute units of an MI455X hold at once. Half as many again leave most of them
#: idle for the last round (16384 rows: 64 us at 1024, 71 at 1280).
MAX_BLOCKS = 1024


def make_gemma_norm(*, max_rows: int):
    """Build the launch for at most ``max_rows`` rows of ``HIDDEN`` columns; returns a ``flyc.jit`` ``run``."""
    row_bytes = max_rows * HIDDEN * 2
    if row_bytes >= 1 << 31:
        raise ValueError(f"{max_rows} rows of {HIDDEN} pass the 2 GiB buffer range")

    @flyc.kernel(name="minimax_m3_gemma_norm_mxfp8", known_block_size=[BLOCK, 1, 1])
    def gemma_norm(
        addr_x: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        eps: fx.Float64,
    ):
        rs_x = create_buffer_resource_from_addr(addr_x, num_records_bytes=row_bytes)
        rs_res = create_buffer_resource_from_addr(addr_res, num_records_bytes=row_bytes)
        rs_w = create_buffer_resource_from_addr(addr_w, num_records_bytes=HIDDEN * 2)
        rs_res_out = create_buffer_resource_from_addr(
            addr_res_out, num_records_bytes=row_bytes
        )
        rs_q = create_buffer_resource_from_addr(
            addr_q, num_records_bytes=max_rows * HIDDEN
        )
        rs_qs = create_buffer_resource_from_addr(
            addr_qs, num_records_bytes=max_rows * (HIDDEN // 32)
        )
        lds = M.words()
        lane, wave, packs = M.place(fx.Int32(fx.thread_idx.x))
        gain = M.gains(rs_w, packs)
        eps_parts = M.split(eps)

        t = fx.Int32(fx.block_idx.x)
        while t < n_rows:
            offs = [
                (t * fx.Int32(HIDDEN // 8) + packs[j]) * fx.Int32(4)
                for j in range_constexpr(M.PACKS)
            ]
            # every load of the row before the first use of one
            xv, rv = [], []
            for j in range_constexpr(M.PACKS):
                xv.append(Vec(buffer_load(rs_x, offs[j], vec_width=4, dtype=T.i32)))
                rv.append(Vec(buffer_load(rs_res, offs[j], vec_width=4, dtype=T.i32)))
            s = []
            for j in range_constexpr(M.PACKS):
                sj, ro = M.add_residual(xv[j], rv[j])
                s.append(sj)
                buffer_store(ro.ir_value(), rs_res_out, offs[j])
            y = M.normed(s, gain, lane, wave, lds, eps_parts)
            for j in range_constexpr(M.PACKS):
                q, code = _mxfp8([fx.Int32(y[j][c]) for c in range_constexpr(4)])
                M.store_mx(rs_q, rs_qs, t, packs[j], lane, q, code)
            t = t + n_blocks

    @flyc.jit
    def run(
        addr_x: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        eps: fx.Float64,
        stream: fx.Stream,
    ):
        gemma_norm(
            addr_x,
            addr_res,
            addr_w,
            addr_res_out,
            addr_q,
            addr_qs,
            n_rows,
            n_blocks,
            eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run
