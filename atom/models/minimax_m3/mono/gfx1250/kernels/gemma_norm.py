# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The two Gemma RMSNorms of a TP 1 decoder layer, each in one launch (gfx1250): residual add, norm and group-32
MXFP8, and for a MoE layer's post-attention norm the normalised row as bf16 (host side: ``../gemma_norm.py``).

Each writes the bytes of the norm it replaces: ATOM's ``gemma_rmsnorm_mxfp8`` without ``write_bf16``, aiter's
``fused_qk_rmsnorm_group_quant`` with it. ``norm_math.py`` holds their sums, roots and roundings.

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
from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .lanes import BLOCK, _mxfp8, _scaled

HIDDEN = M.HIDDEN
#: Workgroups at most, without and with ``write_bf16``: as many as the compute units of an MI455X hold at once. Half
#: as many again leave most of them idle for the last round (16384 rows: 64 us at 1024, 71 at 1280).
MAX_BLOCKS = {False: 1024, True: 1280}


def make_gemma_norm(*, max_rows: int, write_bf16: bool, write_fp4: bool = False):
    """Build the launch for at most ``max_rows`` rows of ``HIDDEN`` columns; returns a ``flyc.jit`` ``run``.
    ``write_bf16``: aiter's norm, which also writes the normalised row; else the Triton one. ``write_fp4`` writes
    the row as group-32 MXFP4 too (E2M1, E8M0 of ceil pow2 of amax / 6): aiter's ``moe_apre_quant`` rows.
    """
    row_bytes = max_rows * HIDDEN * 2
    if row_bytes >= 1 << 31:
        raise ValueError(f"{max_rows} rows of {HIDDEN} pass the 2 GiB buffer range")
    kname = f"gemma_norm_mxfp8_{'aiter_bf16' if write_bf16 else 'triton'}{'_fp4' if write_fp4 else ''}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def gemma_norm(
        addr_x: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        addr_y: fx.Int64,
        addr_q4: fx.Int64,
        addr_q4s: fx.Int64,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_columns: fx.Int32,
        f32_eps: fx.Float32,
        f64_eps: fx.Float64,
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
        rs_y = create_buffer_resource_from_addr(addr_y, num_records_bytes=row_bytes)
        rs_q4 = create_buffer_resource_from_addr(
            addr_q4, num_records_bytes=max_rows * (HIDDEN // 2)
        )
        rs_q4s = create_buffer_resource_from_addr(
            addr_q4s, num_records_bytes=max_rows * (HIDDEN // 32)
        )
        lds = M.words()
        lane, wave, packs = M.place(fx.Int32(fx.thread_idx.x))
        gain = M.gains(rs_w, packs)
        eps = f32_eps
        if const_expr(not write_bf16):
            eps = M.split(f64_eps)
        columns = n_columns.to(fx.Float32)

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
            y = M.normed(
                s, gain, lane, wave, lds, aiter=write_bf16, eps=eps, columns=columns
            )
            for j in range_constexpr(M.PACKS):
                if const_expr(write_bf16):
                    buffer_store(y[j].ir_value(), rs_y, offs[j])
                row = [fx.Int32(y[j][c]) for c in range_constexpr(4)]
                q, code, amax = _mxfp8(row)
                M.store_mx(rs_q, rs_qs, t, packs[j], lane, q, code, 8)
                if const_expr(write_fp4):
                    code4 = fx.Int32(emit_mx_e8m0_scale(amax))
                    q4 = _scaled(row, code4, "fp4")
                    M.store_mx(rs_q4, rs_q4s, t, packs[j], lane, q4, code4, 4)
            t = t + n_blocks

    @flyc.jit
    def run(
        addr_x: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        addr_y: fx.Int64,
        addr_q4: fx.Int64,
        addr_q4s: fx.Int64,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_columns: fx.Int32,
        f32_eps: fx.Float32,
        f64_eps: fx.Float64,
        stream: fx.Stream,
    ):
        gemma_norm(
            addr_x,
            addr_res,
            addr_w,
            addr_res_out,
            addr_q,
            addr_qs,
            addr_y,
            addr_q4,
            addr_q4s,
            n_rows,
            n_blocks,
            n_columns,
            f32_eps,
            f64_eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run
