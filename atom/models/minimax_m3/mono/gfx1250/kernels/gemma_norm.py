# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The two Gemma RMSNorms of a TP 1 decoder layer, each in one launch (gfx1250): residual add, norm and group-32
MXFP8, and for a MoE layer's post-attention norm the normalised row as bf16 (host side: ``../gemma_norm.py``).

Each writes the bytes of the norm it replaces: ATOM's ``gemma_rmsnorm_mxfp8`` without ``write_bf16``, aiter's
``fused_qk_rmsnorm_group_quant`` with it. ``norm_math.py`` holds their sums, roots and roundings; the rest is common:

* ``s = fp32(x) + fp32(residual)``, ``residual_out = bf16(s)``;
* E4M3 codes and E8M0 scales (ceil pow2 of amax / 448, amax floored at 1e-10) of the normalised bf16 row.

A workgroup of eight waves holds one row and walks the rows ``blocks`` apart, so a prefill step of thousands of
rows needs no more than ``MAX_BLOCKS`` workgroups and each reads the weight once.
"""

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
from .lanes import (
    BLOCK,
    PACK,
    WAVE,
    _bf_hi,
    _bf_lo,
    _f2bf2,
    _fabs,
    _fmax,
    _fp8x4,
    _mx_code,
)

HIDDEN = M.HIDDEN
#: Grid cap. On MI455X at hidden 6144 the kernel is fastest near this many workgroups from 2048 to 16384 rows.
MAX_BLOCKS = 1536
_DW = PACK // 4  # dwords a lane reads or writes at once: 8 bf16


def make_gemma_norm(*, max_rows: int, write_bf16: bool):
    """Build the launch for at most ``max_rows`` rows of ``HIDDEN`` columns; returns a ``flyc.jit`` ``run``.
    ``write_bf16``: aiter's norm, which also writes the normalised row; else the Triton one.
    """
    row_bytes = max_rows * HIDDEN * 2
    if row_bytes >= 1 << 31:
        raise ValueError(f"{max_rows} rows of {HIDDEN} pass the 2 GiB buffer range")
    ppl = M.PACKS  # packs a lane
    kname = f"gemma_norm_mxfp8_{'aiter_bf16' if write_bf16 else 'triton'}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def gemma_norm(
        addr_x: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        addr_y: fx.Int64,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_columns: fx.Int32,
        f32_eps: fx.Float32,
        f64_eps: fx.Float64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(WAVE)
        wave = tid // fx.Int32(WAVE)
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
        lds = fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Float32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.SharedAllocator(static=True).allocate(M.LDS_WORDS * 4)._ptr,
        )

        # the lane's packs of a row; a 32-wide MXFP8 group is four consecutive lanes
        packs = [tid + fx.Int32(j * BLOCK) for j in range_constexpr(ppl)]
        gain = []  # (w + 1) of the lane's columns
        for j in range_constexpr(ppl):
            wt = Vec(
                buffer_load(rs_w, packs[j] * fx.Int32(_DW), vec_width=4, dtype=T.i32)
            )
            gj = []
            for c in range_constexpr(4):
                gj += [
                    _bf_lo(fx.Int32(wt[c])) + fx.Float32(1.0),
                    _bf_hi(fx.Int32(wt[c])) + fx.Float32(1.0),
                ]
            gain.append(gj)
        eps = f32_eps
        if const_expr(not write_bf16):
            eps = M.split(f64_eps)
        columns = n_columns.to(fx.Float32)

        t = fx.Int32(fx.block_idx.x)
        while t < n_rows:
            offs = [
                (t * fx.Int32(HIDDEN * 2 // PACK) + packs[j]) * fx.Int32(_DW)
                for j in range_constexpr(ppl)
            ]
            # every load of the row before the first use of one
            xv, rv = [], []
            for j in range_constexpr(ppl):
                xv.append(Vec(buffer_load(rs_x, offs[j], vec_width=4, dtype=T.i32)))
                rv.append(Vec(buffer_load(rs_res, offs[j], vec_width=4, dtype=T.i32)))
            s = []  # per pack: 8 fp32 values of x + residual
            for j in range_constexpr(ppl):
                sj, ro = [], []
                for c in range_constexpr(4):
                    a, r = fx.Int32(xv[j][c]), fx.Int32(rv[j][c])
                    lo = _bf_lo(a) + _bf_lo(r)
                    hi = _bf_hi(a) + _bf_hi(r)
                    sj += [lo, hi]
                    ro.append(_f2bf2(lo, hi))
                s.append(sj)
                buffer_store(
                    Vec.from_elements(ro, fx.Int32).ir_value(), rs_res_out, offs[j]
                )
            y = M.normed(
                s, gain, lane, wave, lds, aiter=write_bf16, eps=eps, columns=columns
            )
            for j in range_constexpr(ppl):
                if const_expr(write_bf16):
                    buffer_store(y[j].ir_value(), rs_y, offs[j])
                yb = []
                for c in range_constexpr(4):
                    yb += [_bf_lo(fx.Int32(y[j][c])), _bf_hi(fx.Int32(y[j][c]))]
                amax = _fabs(yb[0])
                for k in range_constexpr(1, 8):
                    amax = _fmax(amax, _fabs(yb[k]))
                amax = _fmax(amax, amax.shuffle_xor(fx.Int32(1), fx.Int32(WAVE)))
                amax = _fmax(amax, amax.shuffle_xor(fx.Int32(2), fx.Int32(WAVE)))
                code, recip = _mx_code(amax)
                q = Vec.from_elements(
                    [_fp8x4(yb[0:4], recip), _fp8x4(yb[4:8], recip)], fx.Int32
                )
                buffer_store(
                    q.ir_value(),
                    rs_q,
                    t * fx.Int32(HIDDEN) + packs[j] * fx.Int32(8),
                    offset_is_bytes=True,
                )
                buffer_store(
                    code.to(fx.Int8).ir_value(),
                    rs_qs,
                    t * fx.Int32(HIDDEN // 32) + packs[j] // fx.Int32(4),
                    mask=(lane % fx.Int32(4)) == fx.Int32(0),
                    offset_is_bytes=True,
                )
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
            n_rows,
            n_blocks,
            n_columns,
            f32_eps,
            f64_eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run
