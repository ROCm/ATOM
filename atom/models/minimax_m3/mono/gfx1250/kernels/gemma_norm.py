# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The two Gemma RMSNorms of a TP 1 decoder layer, each in one launch (gfx1250): residual add, norm and group-32
MXFP8, and for a MoE layer's post-attention norm the normalised row as bf16 (host side: ``../gemma_norm.py``).

Each writes the bytes of the norm it replaces: ATOM's ``gemma_rmsnorm_mxfp8`` without ``write_bf16``, aiter's
``fused_qk_rmsnorm_group_quant`` with it. ``norm_math.py`` holds their sums, roots and roundings.

A workgroup of eight waves holds one row and walks the rows ``blocks`` apart, so a prefill step of thousands of rows
needs no more than ``MAX_BLOCKS`` workgroups and each reads the weight once.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import create_buffer_resource_from_addr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .lanes import BLOCK, _high_mask, _lds_barrier

HIDDEN = M.HIDDEN
#: Workgroups at most, without and with ``write_bf16``: as many as the compute units of an MI455X hold at once. Half
#: as many again leave most of them idle for the last round (16384 rows: 56 us at 1024, 63 at 1280).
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
        formats = [rs_qs, rs_q4s][: 1 + write_fp4]
        lds = M.words(len(formats))
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave, packs = M.place(tid)
        gain = M.gains(rs_w, packs)
        high = _high_mask()
        eps = f32_eps
        if const_expr(not write_bf16):
            eps = M.split(f64_eps)
        columns = n_columns.to(fx.Float32)

        t = fx.Int32(fx.block_idx.x)
        while t < n_rows:
            at = t * fx.Int32(HIDDEN * 2)
            # every load of the row before the first use of one
            xv, rv = M.load_row(rs_x, at, packs), M.load_row(rs_res, at, packs)
            s = []
            for j in range_constexpr(M.PACKS):
                sj, ro = M.add_residual(xv[j], rv[j])
                s.append(sj)
                M.store_pack(rs_res_out, at, packs[j], ro)
            y = M.normed(
                s,
                gain,
                lane,
                wave,
                lds,
                aiter=write_bf16,
                eps=eps,
                columns=columns,
                before=functools.partial(
                    M.store_scales, formats, lds, t - n_blocks, lane, wave
                ),
            )
            if const_expr(write_bf16):
                for j in range_constexpr(M.PACKS):
                    row = Vec.from_elements(
                        [fx.Int32(y[j][c]) for c in range(4)], fx.Int32
                    )
                    M.store_pack(rs_y, at, packs[j], row)
            tops = M.group_tops(y, high)
            M.store_mx(rs_q, rs_qs, t, tid, y, tops, "fp8", lds)
            if const_expr(write_fp4):
                M.store_mx(rs_q4, rs_q4s, t, tid, y, tops, "fp4", lds, 1)
            t = t + n_blocks
        # the last row's
        _lds_barrier()
        M.store_scales(formats, lds, t - n_blocks, lane, wave)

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
