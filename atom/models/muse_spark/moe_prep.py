# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One FlyDSL kernel for the front of the Muse decode MoE (gfx950, hidden 4096, top-8, EP with a contiguous local expert range).

Replaces four graph nodes per layer
    muse_k1_norm_expand        (pre-expert RMSNorm + 8-fold row repeat)
    moe_sorting P0 / P23       (aiter Opus sort with the EP mask, also zeroes the [8M, 4096] moe_buf)
    fused_mx_quant_moe_sort    (MXFP4 quantisation of the 8M slot rows + scale sort)
by one launch with one workgroup per token row.  Every workgroup re-derives the (tiny) sort of the M * 8 slot ids in LDS
(deterministic: ranks by ballot, no atomics), then normalises + quantises its own token row ONCE and writes that row to the rows of
its local slots (non-local slots are never read by the stage-1 GEMM), writes the sort tables for its share of the experts and zeroes
its 8 rows of moe_buf.  Outputs have the contract of aiter's fused_moe_2stages(prequantized_a1=..., prequantized_a1_scale=...):

  sorted_ids[p]   = slot row s (top_k == 1 slot formulation, so slot field 0); padding (1 << 24) | S
  sorted_weights  = 1.0 on slots, 0.0 on padding
  sorted_expert_ids[block] = local expert index (touched experts only, ascending), num_valid_ids = [32 * blocks, S]
  a1 [S, 2048] fp4x2: row s = MXFP4(norm(h[s // 8])) for local slots;  a1_scale [rows, 128] e8m0 in aiter's shuffled layout of the sorted rows
  moe_buf [S, 4096] bf16 zeros

Same slot order inside an expert as the Opus sort (ascending slot index), same quantisation as fused_mx_quant_moe_sort (e8m0 = ceil_pow2(amax / 6),
hardware round-to-nearest-even fp4), same norm arithmetic as muse_k1_norm_expand -> the MoE output is bitwise identical to the unfused path.

Up to SPLIT_MAX_ROWS rows, a row is served by two workgroups (one per half of its TOPK slots): the
row load, the norm and the sort tables are recomputed identically by both, and every output byte is
written by the workgroup owning its slot, which halves the store phase at the widths where the grid
does not yet fill the CUs.  Longer batches keep the one-workgroup build.

Three row ranges, three build variants sharing the output contract: rows <= 128 write the 32-row
sort block the token 64..1024 tuned rows expect; rows 129..256 write the 64-row sort block of
the token-2048 tuned row; rows 257..512 write the same 64-row sort block with the smaller build's
capacity extended to the token-4096 tuned row (aiter's fused_moe_2stages looks up the next power
of two of the 8 * rows slot count). The row count picks the variant at run time.

Batches of at most FUSED_ROWS (the verify batch-1 step) can also fold the route into this launch: every workgroup recomputes the
(tiny) split-K route of all rows from the same partials and publishes ids/weights, so the separate route launch disappears. Longer
batches keep the two-launch path (a fused workgroup would redo the route per wave, a net loss above 8 rows).
"""

import functools

import torch

from atom.models.muse_spark.g1_route_kernel import (
    _SORT4,
    MERGED_COLS,
    _dpp_reduce_max,
    _readlane_f32,
    _scalar_sigmoid,
)
from atom.models.muse_spark.g1_route_kernel import EXPERTS as ROUTE_EXPERTS
from atom.models.muse_spark.g1_route_kernel import PER_LANE as ROUTE_PER_LANE

_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, lds_ld, lds_st, rsrc
    global _wave_incl_scan_i32, _e8m0_roundup, _run_compiled, ptr_buf_tensor
    global Float32, const_expr, gpu, range_constexpr, rocdl, fmath
    global Int32, Int64, ReductionOp, T
    if _flydsl_ready:
        return _run_compiled, fx
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import (
        bld,
        bst,
        lds_ld,
        lds_st,
        rsrc,
    )
    from aiter.ops.flydsl.kernels.moe_sorting_onewg import _wave_incl_scan_i32
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _e8m0_roundup
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_buf_tensor
    from flydsl.expr import Float32, const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, ReductionOp, T

    from atom.models.muse_spark import g1_route_kernel

    g1_route_kernel._ensure_flydsl()
    _flydsl_ready = True
    return _run_compiled, fx


LOCAL_EXPERTS = 64
TOPK = 8
DECODE_ROWS = (
    128  # rows served by the 32-row sort-block variant (tuned tokens 64..1024)
)
LARGE_ROWS = 256  # rows served by the 64-row sort-block variant (tuned token 2048)
# Highest decode row count served by the 64-row sort-block variant (tuned token 4096);
# this is the sort-block coverage limit, independent of the attention FP8 window FP8_ROWS_MAX.
MAX_ROWS = 512
BM_SMALL = 32
BM_LARGE = 64
ROUTE_KS = 8  # router GEMM split-K partials served by the route-in-prep variant
FUSED_ROWS = 8  # rows of the route-in-prep variant (8 waves x 1 round): the verify batch 1 step; longer batches keep the two-launch path
SPLIT_MAX_ROWS = 128  # rows served by the two-workgroups-a-row variant: it halves the slot-store phase at every decode width up to 128 rows (bit-identical); rows 129..512 keep the one-workgroup build
MERGED_MIN_ROWS = DECODE_ROWS + 1
MERGED_MAX_ROWS = 384  # rows served by the merged [pre | router hi | router lo] FP32 GEMM path (B <= 48); longer batches keep the separate path
_NEG_INF = float("-inf")


def sort_block(rows: int) -> int:
    """The sort block (and tuned-row block_m) a decode row count takes."""
    return BM_SMALL if rows <= DECODE_ROWS else BM_LARGE


def prep_split(rows: int) -> int:
    """Workgroups a token row (2 = the slot-split variant, 1 = the plain one)."""
    return 2 if rows <= SPLIT_MAX_ROWS else 1


def _wave_sum(x, width=64):
    off = width // 2
    while off >= 1:
        x = x + x.shuffle_xor(off, width)
        off //= 2
    return x


def max_sorted_rows(slots: int, bm: int = BM_SMALL) -> int:
    """Rows bound of the sorted table: every touched expert pads by < bm rows."""
    return ((slots + LOCAL_EXPERTS * (bm - 1) + bm - 1) // bm) * bm


@functools.cache
def build_prep(
    hidden: int = 4096,
    max_rows: int = DECODE_ROWS,
    bm: int = BM_SMALL,
    route_ks: int = 0,
    split: int = 1,
    in_fp32: bool = False,
):
    _ensure_flydsl()
    threads = hidden // 8
    waves = threads // 64
    assert threads == 512 and waves == 8
    assert (max_rows, bm) in (
        (DECODE_ROWS, BM_SMALL),
        (LARGE_ROWS, BM_LARGE),
        (MAX_ROWS, BM_LARGE),
    )
    assert route_ks in (0, ROUTE_KS)
    assert not route_ks or (max_rows, bm) == (
        DECODE_ROWS,
        BM_SMALL,
    )  # the fused variant serves <= FUSED_ROWS rows
    assert split in (1, 2) and (split == 1 or route_ks == 0)
    assert not (in_fp32 and route_ks)
    if in_fp32:
        assert hidden + 2 * ROUTE_EXPERTS == MERGED_COLS
    fused = route_ks > 0
    slots_max = max_rows * TOPK
    nch = slots_max // 64  # 64-slot chunks; one chunk = 8 token rows
    nslot_iters = slots_max // threads  # slots each thread block visits, one per thread
    bm_shift = bm.bit_length() - 1
    brow = hidden * 2
    # in_fp32: strided [M, 4608] FP32 merged GEMM output; the norm reads columns 0..4095.
    in_row = (hidden + 2 * ROUTE_EXPERTS) * 4 if in_fp32 else brow  # row stride bytes
    in_len = hidden * 4 if in_fp32 else brow  # bytes of the row this kernel reads
    qrow = hidden // 2
    kblocks = hidden // 32  # 128 scale columns
    OFF_RK = 0  # [slots_max] i32: rank of a slot inside its chunk
    OFF_CC = (
        slots_max * 4
    )  # [nch * 64] i32: per (chunk, expert) count, then exclusive prefix over chunks
    OFF_PB = OFF_CC + nch * 64 * 4  # [64] i32 first sorted row of the expert
    OFF_CNT = OFF_PB + 256  # [64] i32 slots of the expert
    OFF_NB = OFF_CNT + 256  # [64] i32 bm-row blocks of the expert
    OFF_SB = OFF_NB + 256  # [64] i32 first block of the expert
    OFF_RED = OFF_SB + 256  # [8] f32 wave partial sums
    OFF_TOT = OFF_RED + 8 * 4  # [1] i32 total blocks
    LDS_BYTES = OFF_TOT + 16
    OFF_IDS = 0
    OFF_RW = 0
    if fused:
        # the route's ids and normalised weights of every row (recomputed by every workgroup, see below)
        OFF_IDS = LDS_BYTES + (16 - LDS_BYTES % 16) % 16
        OFF_RW = OFF_IDS + FUSED_ROWS * TOPK * 4
        LDS_BYTES = OFF_RW + FUSED_ROWS * TOPK * 4
    if (max_rows, bm) == (DECODE_ROWS, BM_SMALL):
        kname = (
            f"muse_k2_prep_h{hidden}"
            + ("_route" if fused else "")
            + ("_f32" if in_fp32 else "")
            + ("_s2" if split == 2 else "")
        )
    else:
        kname = (
            f"muse_k2_prep_h{hidden}_r{max_rows}"
            + ("_f32" if in_fp32 else "")
            + ("_s2" if split == 2 else "")
        )

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def kernel(
        h_addr: Int64,
        w_addr: Int64,
        ids_addr: Int64,
        a1q_addr: Int64,
        a1s_addr: Int64,
        sid_addr: Int64,
        sw_addr: Int64,
        seid_addr: Int64,
        nv_addr: Int64,
        y_addr: Int64,
        rows: Int32,
        lo: Int32,
        eps: fx.Float32,
        p_addr: Int64,
        bias_addr: Int64,
        rw_addr: Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(64)
        wave = tid // fx.Int32(64)
        # split == 2: two workgroups a row, each owning half of the row's TOPK
        # slots.  The row load, the norm and the sort tables are recomputed by
        # both (they are pure and identical); every output byte is still written
        # once by the owning workgroup.  split == 1 keeps the one-workgroup IR.
        bx = fx.Int32(gpu.block_id("x"))
        t = bx if split == 1 else bx >> fx.Int32(1)
        half = fx.Int32(0) if split == 1 else bx & fx.Int32(1)
        j0 = (
            None if split == 1 else half * fx.Int32(TOPK // split)
        )  # None: the slot loop uses j directly
        slots = rows * fx.Int32(TOPK)
        shared = fx.SharedAllocator(static=False).allocate(LDS_BYTES)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))
        ids_rs = rsrc(ids_addr, slots * fx.Int32(4))

        # issue the token row loads first
        x_rs = rsrc(h_addr + fx.Int64(t) * fx.Int64(in_row), in_len)
        w_rs = rsrc(w_addr, brow)
        byte = tid * fx.Int32(16)
        if const_expr(in_fp32):
            # 8 consecutive fp32 values: two 16-byte loads (strided row of the merged
            # [pre | router hi | router lo] FP32 GEMM output, columns 0..4095)
            xbyte = tid * fx.Int32(32)
            xa = fx.Vector(bld(x_rs, xbyte, 0, T.vec(4, T.f32)))
            xb = fx.Vector(bld(x_rs, xbyte + fx.Int32(16), 0, T.vec(4, T.f32)))
            xv = fx.Vector.from_elements(
                [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]],
                fx.Float32,
            )
        else:
            xv = (
                fx.Vector(bld(x_rs, byte, 0, T.vec(4, T.i32)))
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
        wv = (
            fx.Vector(bld(w_rs, byte, 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )

        if const_expr(fused):
            # ---- 0. Router: split-K partial reduction + sigmoid x multiplier + bias + top-8 of every row, into LDS.
            # The batch-wide sort below reads every row's ids, and one launch cannot wait on another workgroup, so each
            # workgroup recomputes the (tiny) route from the same partials.  Bit-identical to g1_route_kernel:
            # same fixed partial-sum order, same sigmoid constants, same lowest-expert tie break.
            p_rs = rsrc(p_addr, fx.Int32(route_ks * FUSED_ROWS * 2 * ROUTE_EXPERTS * 4))
            bias_buf = ptr_buf_tensor(bias_addr, elem=Float32)
            for r in range_constexpr(FUSED_ROWS // 8):
                row = fx.Int32(r * 8) + wave
                if row < rows:
                    his, los = [], []
                    for k_ in range_constexpr(route_ks):
                        base = (
                            (Int32(k_) * rows + row) * Int32(2 * ROUTE_EXPERTS)
                            + lane * Int32(ROUTE_PER_LANE)
                        ) * Int32(4)
                        his.append(fx.Vector(bld(p_rs, base, 0, T.vec(4, T.f32))))
                        los.append(
                            fx.Vector(
                                bld(
                                    p_rs,
                                    base + Int32(ROUTE_EXPERTS * 4),
                                    0,
                                    T.vec(4, T.f32),
                                )
                            )
                        )
                    vals, scs, rids = [], [], []
                    for j in range_constexpr(ROUTE_PER_LANE):
                        e = lane * Int32(ROUTE_PER_LANE) + Int32(j)
                        hi = his[0][j]
                        lo_ = los[0][j]
                        for k_ in range_constexpr(1, route_ks):
                            hi = hi + his[k_][j]
                            lo_ = lo_ + los[k_][j]
                        s = _scalar_sigmoid(hi + lo_)
                        key = s + bias_buf[e]
                        # NaN never wins (padding rows may hold garbage); torch ranks NaN first.
                        key = fx.isnan(key).select(Float32(_NEG_INF), key)
                        vals.append(key)
                        scs.append(s)
                        rids.append(e)
                    # per-lane sort, larger key first, lower expert first among equal keys
                    for p_, q_ in _SORT4:
                        swap = (vals[q_] > vals[p_]) | (
                            (vals[q_] == vals[p_]) & (rids[q_] < rids[p_])
                        )
                        vp, vq = swap.select(vals[q_], vals[p_]), swap.select(
                            vals[p_], vals[q_]
                        )
                        sp, sq = swap.select(scs[q_], scs[p_]), swap.select(
                            scs[p_], scs[q_]
                        )
                        ip, iq = swap.select(rids[q_], rids[p_]), swap.select(
                            rids[p_], rids[q_]
                        )
                        vals[p_], vals[q_], scs[p_], scs[q_], rids[p_], rids[q_] = (
                            vp,
                            vq,
                            sp,
                            sq,
                            ip,
                            iq,
                        )
                    win_s, win_i = [], []
                    for k in range_constexpr(TOPK):
                        best = _dpp_reduce_max(vals[0])
                        # lowest lane among those whose head equals the max (= lowest expert)
                        mask = Int64(
                            fx.rocdl.ballot(T.i64, (vals[0] == best).ir_value())
                        )
                        win = Int32(fx.cttz(mask))
                        win = (mask == Int64(0)).select(Int32(0), win)
                        win_i.append(
                            Int32(
                                fx.rocdl.readlane(
                                    T.i32, rids[0].ir_value(), win.ir_value()
                                )
                            )
                        )
                        win_s.append(_readlane_f32(scs[0], win))
                        won = lane == win
                        for j in range_constexpr(ROUTE_PER_LANE - 1):
                            vals[j] = won.select(vals[j + 1], vals[j])
                            scs[j] = won.select(scs[j + 1], scs[j])
                            rids[j] = won.select(rids[j + 1], rids[j])
                        vals[ROUTE_PER_LANE - 1] = won.select(
                            Float32(_NEG_INF), vals[ROUTE_PER_LANE - 1]
                        )
                    tot = ((win_s[0] + win_s[4]) + (win_s[2] + win_s[6])) + (
                        (win_s[1] + win_s[5]) + (win_s[3] + win_s[7])
                    )
                    den = tot + Float32(1e-15)
                    if lane < TOPK:
                        my_i, my_s = win_i[TOPK - 1], win_s[TOPK - 1]
                        for k in range_constexpr(TOPK - 1):
                            my_i = (lane == k).select(win_i[k], my_i)
                            my_s = (lane == k).select(win_s[k], my_s)
                        at = fx.Int32(OFF_IDS) + (row * Int32(TOPK) + lane) * Int32(4)
                        lds_st(lds, at, my_i)
                        lds_st(lds, at + fx.Int32(OFF_RW - OFF_IDS), my_s / den)
            gpu.barrier()
            # ids / normalised weights the ops after this launch consume: every workgroup computed the same values,
            # workgroup 0 publishes them.
            if t == fx.Int32(0):
                rw_rs = rsrc(rw_addr, slots * fx.Int32(4))
                if tid < slots:
                    at = fx.Int32(OFF_IDS) + tid * fx.Int32(4)
                    bst(fx.Int32(lds_ld(lds, at, T.i32)), ids_rs, tid * fx.Int32(4), 0)
                    bst(
                        fx.Float32(lds_ld(lds, at + fx.Int32(OFF_RW - OFF_IDS), T.f32)),
                        rw_rs,
                        tid * fx.Int32(4),
                        0,
                    )

        def ids_at(s):
            # the ids of slot s: published by the route (its own launch) or computed above into LDS
            if const_expr(fused):
                return fx.Int32(lds_ld(lds, fx.Int32(OFF_IDS) + s * fx.Int32(4), T.i32))
            return fx.Int32(bld(ids_rs, s * fx.Int32(4), 0, T.i32))

        # ---- 1. zero the chunk counts; per slot: rank among the lower slots of its chunk with the same local expert (ballot, deterministic)
        # A 512-slot pass covers no slot of a decode batch under 64 rows: the block skips it (block-uniform branch), and
        # the chunk prefix below skips the chunks past the batch the same way -- those counts are never read.
        for k in range_constexpr(nslot_iters):
            if fx.Int32(threads * k) < slots:
                lds_st(
                    lds,
                    fx.Int32(OFF_CC) + (tid + fx.Int32(threads * k)) * fx.Int32(4),
                    fx.Int32(0),
                )
        gpu.barrier()
        for k in range_constexpr(nslot_iters):
            if fx.Int32(threads * k) < slots:
                s = tid + fx.Int32(threads * k)
                inr = s < slots
                e = ids_at(s) - lo
                loc = inr & (fx.Uint32(e) < fx.Uint32(LOCAL_EXPERTS))
                vmask = fx.Int64(rocdl.ballot(T.i64, loc.ir_value()))
                eq = vmask
                for b in range_constexpr(6):
                    bit = ((e >> fx.Int32(b)) & fx.Int32(1)) == fx.Int32(1)
                    mb = fx.Int64(rocdl.ballot(T.i64, (loc & bit).ir_value()))
                    eq = eq & bit.select(mb, vmask & ~mb)
                lanemask = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
                rank = fx.Int32(fx.Int64(fx.math.ctpop(eq & lanemask)))
                size = fx.Int32(fx.Int64(fx.math.ctpop(eq)))
                if loc:
                    lds_st(lds, fx.Int32(OFF_RK) + s * fx.Int32(4), rank)
                if loc & (rank == size - fx.Int32(1)):
                    lds_st(
                        lds,
                        fx.Int32(OFF_CC)
                        + ((wave + fx.Int32(8 * k)) * fx.Int32(64) + e) * fx.Int32(4),
                        size,
                    )

        # ---- the norm's partial sums (same order as muse_k1_norm_expand)
        part = _wave_sum((xv * xv).reduce(ReductionOp.ADD, fx.Float32(0.0)))
        if lane == fx.Int32(0):
            lds_st(lds, fx.Int32(OFF_RED) + wave * fx.Int32(4), part)
        gpu.barrier()

        # ---- 2. wave 0: per expert (lane): prefix over the chunks, count, blocks, block scan
        if wave == fx.Int32(0):
            run = fx.Int32(0)
            for c in range_constexpr(nch):
                if (
                    fx.Int32(c * 64) < slots
                ):  # chunks past the batch hold no slot (their counts were not written either)
                    a = fx.Int32(OFF_CC + c * 64 * 4) + lane * fx.Int32(4)
                    v = fx.Int32(lds_ld(lds, a, T.i32))
                    lds_st(lds, a, run)
                    run = run + v
            nb = (run + fx.Int32(bm - 1)) >> fx.Int32(bm_shift)
            incl = _wave_incl_scan_i32(nb)
            start = incl - nb
            lds_st(
                lds, fx.Int32(OFF_PB) + lane * fx.Int32(4), start << fx.Int32(bm_shift)
            )
            lds_st(lds, fx.Int32(OFF_CNT) + lane * fx.Int32(4), run)
            lds_st(lds, fx.Int32(OFF_NB) + lane * fx.Int32(4), nb)
            lds_st(lds, fx.Int32(OFF_SB) + lane * fx.Int32(4), start)
            if lane == fx.Int32(63):
                lds_st(lds, fx.Int32(OFF_TOT), incl)
        gpu.barrier()

        # ---- 3. norm + MXFP4 quantisation of this token row (once)
        tot = fx.Float32(lds_ld(lds, fx.Int32(OFF_RED), T.f32))
        for wi in range_constexpr(1, waves):
            tot = tot + fx.Float32(lds_ld(lds, fx.Int32(OFF_RED + wi * 4), T.f32))
        inv = fmath.rsqrt(tot * fx.Float32(1.0 / hidden) + eps)
        hb = ((xv * inv) * wv).to(fx.BFloat16)
        hf = hb.to(fx.Float32)
        amax = fx.maxnumf(
            fx.Float32(1e-10), fmath.absf(hf[0])
        )  # aiter's kAmaxFloor: an all-zero group still gets a finite scale
        for i in range_constexpr(1, 8):
            amax = fx.maxnumf(amax, fmath.absf(hf[i]))
        amax = fx.maxnumf(amax, amax.shuffle_xor(1, 64))
        amax = fx.maxnumf(amax, amax.shuffle_xor(2, 64))
        e8 = _e8m0_roundup(amax)
        qscale = (e8 << fx.Int32(23)).bitcast(fx.Float32)
        packed = fx.Int32(0).ir_value()
        for w in range_constexpr(4):
            packed = rocdl.cvt_scalef32_pk_fp4_f32(
                T.i32,
                packed,
                hf[2 * w].ir_value(),
                hf[2 * w + 1].ir_value(),
                qscale.ir_value(),
                w,
            )
        packed = fx.Int32(packed)

        a1q_rs = rsrc(a1q_addr, slots * fx.Int32(qrow))
        a1s_rs = rsrc(a1s_addr, fx.Int32(max_sorted_rows(slots_max, bm) * kblocks))
        sid_rs = rsrc(sid_addr, fx.Int32(max_sorted_rows(slots_max, bm) * 4))
        sw_rs = rsrc(sw_addr, fx.Int32(max_sorted_rows(slots_max, bm) * 4))
        y_rs = rsrc(y_addr, slots * fx.Int32(brow))
        zero4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
        kb = tid >> fx.Int32(2)
        for j in range_constexpr(TOPK // split):
            jj = fx.Int32(j) if split == 1 else j0 + fx.Int32(j)
            s = t * fx.Int32(TOPK) + jj
            e = ids_at(s) - lo
            loc = fx.Uint32(e) < fx.Uint32(LOCAL_EXPERTS)
            es = loc.select(e, fx.Int32(0))
            rk = fx.Int32(lds_ld(lds, fx.Int32(OFF_RK) + s * fx.Int32(4), T.i32))
            pre = fx.Int32(
                lds_ld(
                    lds,
                    fx.Int32(OFF_CC)
                    + ((s >> fx.Int32(6)) * fx.Int32(64) + es) * fx.Int32(4),
                    T.i32,
                )
            )
            pb = fx.Int32(lds_ld(lds, fx.Int32(OFF_PB) + es * fx.Int32(4), T.i32))
            p = pb + pre + rk
            if loc:
                bst(packed, a1q_rs, s * fx.Int32(qrow) + tid * fx.Int32(4), 0)
                if (lane & fx.Int32(3)) == fx.Int32(0):
                    a_ = p >> fx.Int32(5)
                    b_ = (p >> fx.Int32(4)) & fx.Int32(1)
                    c_ = p & fx.Int32(15)
                    d_ = kb >> fx.Int32(3)
                    e_ = (kb >> fx.Int32(2)) & fx.Int32(1)
                    f_ = kb & fx.Int32(3)
                    off = (
                        (
                            ((a_ * fx.Int32(16) + d_) * fx.Int32(4) + f_) * fx.Int32(16)
                            + c_
                        )
                        * fx.Int32(2)
                        + e_
                    ) * fx.Int32(2) + b_
                    bst(fx.Int8(e8), a1s_rs, off, 0)
                if tid == jj:
                    bst(s, sid_rs, p * fx.Int32(4), 0)
                    bst(fx.Float32(1.0), sw_rs, p * fx.Int32(4), 0)
            bst(zero4, y_rs, s * fx.Int32(brow) + tid * fx.Int32(16), 0)

        # ---- 4. this workgroup's share of the experts: padding rows of the sorted table, block -> expert
        pad = fx.Int32(1 << 24) | slots
        seid_rs = rsrc(seid_addr, fx.Int32(max_sorted_rows(slots_max, bm) // bm * 4))
        # 16 virtual waves at split 2 (8 a workgroup): the expert padding/block
        # rows are split across them, so each row is written once
        vw = wave if split == 1 else half * fx.Int32(8) + wave
        for r in range_constexpr(8 // split):
            e2 = t + (vw + fx.Int32(8 * split * r)) * rows
            if e2 < fx.Int32(LOCAL_EXPERTS):
                cnt = fx.Int32(lds_ld(lds, fx.Int32(OFF_CNT) + e2 * fx.Int32(4), T.i32))
                nbb = fx.Int32(lds_ld(lds, fx.Int32(OFF_NB) + e2 * fx.Int32(4), T.i32))
                pbb = fx.Int32(lds_ld(lds, fx.Int32(OFF_PB) + e2 * fx.Int32(4), T.i32))
                sbb = fx.Int32(lds_ld(lds, fx.Int32(OFF_SB) + e2 * fx.Int32(4), T.i32))
                npad = nbb * fx.Int32(bm) - cnt
                if lane < npad:
                    q = (pbb + cnt + lane) * fx.Int32(4)
                    bst(pad, sid_rs, q, 0)
                    bst(fx.Float32(0.0), sw_rs, q, 0)
                if lane < nbb:
                    bst(e2, seid_rs, (sbb + lane) * fx.Int32(4), 0)
        do_nv = (
            (t == fx.Int32(0)) & (tid == fx.Int32(0))
            if split == 1
            else (half == fx.Int32(0)) & (t == fx.Int32(0)) & (tid == fx.Int32(0))
        )
        if do_nv:
            nv_rs = rsrc(nv_addr, 8)
            totb = fx.Int32(lds_ld(lds, fx.Int32(OFF_TOT), T.i32))
            bst(totb * fx.Int32(bm), nv_rs, fx.Int32(0), 0)
            bst(slots, nv_rs, fx.Int32(4), 0)

    @flyc.jit
    def launch(
        h_addr: Int64,
        w_addr: Int64,
        ids_addr: Int64,
        a1q_addr: Int64,
        a1s_addr: Int64,
        sid_addr: Int64,
        sw_addr: Int64,
        seid_addr: Int64,
        nv_addr: Int64,
        y_addr: Int64,
        rows: Int32,
        lo: Int32,
        eps: fx.Float32,
        p_addr: Int64,
        bias_addr: Int64,
        rw_addr: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            h_addr,
            w_addr,
            ids_addr,
            a1q_addr,
            a1s_addr,
            sid_addr,
            sw_addr,
            seid_addr,
            nv_addr,
            y_addr,
            rows,
            lo,
            eps,
            p_addr,
            bias_addr,
            rw_addr,
        ).launch(
            grid=(fx.Int64(rows * split), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def _prep_alloc(M, hidden, dev, bm):
    """The prep kernel's outputs (a1 / a1_scale / sorted tables / num_valid_ids / moe_buf)."""
    S = M * TOPK
    ms = max_sorted_rows(S, bm)
    a1 = torch.empty((S, hidden // 2), dtype=torch.uint8, device=dev)
    a1s = torch.empty((ms, hidden // 32), dtype=torch.uint8, device=dev)
    sid = torch.empty(ms, dtype=torch.int32, device=dev)
    sw = torch.empty(ms, dtype=torch.float32, device=dev)
    seid = torch.empty(ms // bm, dtype=torch.int32, device=dev)
    nv = torch.empty(2, dtype=torch.int32, device=dev)
    y = torch.empty((S, hidden), dtype=torch.bfloat16, device=dev)
    return a1, a1s, sid, sw, seid, nv, y


def _moe_prep_impl(h, norm_w, eps, ids, lo, hidden, split):
    M = h.shape[0]
    in_fp32 = h.dtype == torch.float32
    assert 1 <= M <= MAX_ROWS and norm_w.dtype == torch.bfloat16
    assert h.dtype == (torch.float32 if in_fp32 else torch.bfloat16)
    assert (
        h.is_contiguous()
        and ids.is_contiguous()
        and ids.dtype == torch.int32
        and ids.shape == (M, TOPK)
    )
    if in_fp32:
        assert norm_w.is_contiguous()
        assert tuple(h.shape) == (M, MERGED_COLS)
        assert hidden + 2 * ROUTE_EXPERTS == MERGED_COLS
    max_rows = (
        DECODE_ROWS
        if M <= DECODE_ROWS
        else (LARGE_ROWS if M <= LARGE_ROWS else MAX_ROWS)
    )
    bm = sort_block(M)
    if split is None:
        split = prep_split(M)
    assert split == 1 or (M <= SPLIT_MAX_ROWS and max_rows == DECODE_ROWS)
    a1, a1s, sid, sw, seid, nv, y = _prep_alloc(M, hidden, h.device, bm)
    run, fx = _ensure_flydsl()
    fn = build_prep(hidden, max_rows, bm, 0, split, in_fp32)
    run(
        fn,
        h.data_ptr(),
        norm_w.data_ptr(),
        ids.data_ptr(),
        a1.data_ptr(),
        a1s.data_ptr(),
        sid.data_ptr(),
        sw.data_ptr(),
        seid.data_ptr(),
        nv.data_ptr(),
        y.data_ptr(),
        M,
        int(lo),
        float(eps),
        0,
        0,
        0,
        fx.Stream(torch.cuda.current_stream()),
    )
    return (
        a1.view(torch.float4_e2m1fn_x2),
        a1s.view(torch.float8_e8m0fnu),
        sid,
        sw,
        seid,
        nv,
        y,
    )


def moe_prep(h, norm_w, eps, ids, lo, hidden=4096, split=None):
    """h [M, 4096] bf16 (pre_expert output), norm_w [4096] bf16, ids [M, 8] int32 (global expert ids), lo = first local expert id.
    Returns (a1 [S, 2048] fp4x2, a1_scale [rows, 128] e8m0, sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf [S, 4096] bf16).
    """
    return _moe_prep_impl(h, norm_w, eps, ids, lo, hidden, split)


def moe_prep_fp32(merged, norm_w, eps, ids, lo, hidden=4096, split=None):
    """The same prep over ``merged [M, 4608]`` fp32, the single merged GEMM output
    ``[pre_expert_proj | router hi | router lo]``: norm/quant reads columns 0..4095
    directly as fp32 (higher precision than the bf16 pre_expert_proj output, no
    bf16->fp32 conversion), the route came from columns 4096..4607 (``g1_router.route_merged``).
    Returns the same seven tensors as ``moe_prep``."""
    return _moe_prep_impl(merged, norm_w, eps, ids, lo, hidden, split)


def moe_prep_route(h, norm_w, eps, p, bias, lo, hidden=4096):
    """The same prep with the route folded in: p fp32 [ROUTE_KS, M, 512] is the router GEMM's split-K partials
    (columns 0..255 x.hi(w), 256..511 x.lo(w)), bias fp32 [256] the selection bias.
    Returns the moe_prep outputs plus (ids [M, 8] int32, weights [M, 8] fp32) - the route the separate launch would
    have produced, bit for bit."""
    M = h.shape[0]
    assert (
        1 <= M <= FUSED_ROWS
        and h.dtype == torch.bfloat16
        and norm_w.dtype == torch.bfloat16
    )
    assert h.is_contiguous() and norm_w.is_contiguous()
    assert (
        p.dtype == torch.float32
        and tuple(p.shape) == (ROUTE_KS, M, 2 * ROUTE_EXPERTS)
        and p.is_contiguous()
    )
    assert (
        bias.dtype == torch.float32
        and tuple(bias.shape) == (ROUTE_EXPERTS,)
        and bias.is_contiguous()
    )
    a1, a1s, sid, sw, seid, nv, y = _prep_alloc(M, hidden, h.device, BM_SMALL)
    dev = y.device
    ids = torch.empty((M, TOPK), dtype=torch.int32, device=dev)
    weights = torch.empty((M, TOPK), dtype=torch.float32, device=dev)
    run, fx = _ensure_flydsl()
    fn = build_prep(hidden, DECODE_ROWS, BM_SMALL, ROUTE_KS)
    run(
        fn,
        h.data_ptr(),
        norm_w.data_ptr(),
        ids.data_ptr(),
        a1.data_ptr(),
        a1s.data_ptr(),
        sid.data_ptr(),
        sw.data_ptr(),
        seid.data_ptr(),
        nv.data_ptr(),
        y.data_ptr(),
        M,
        int(lo),
        float(eps),
        p.data_ptr(),
        bias.data_ptr(),
        weights.data_ptr(),
        fx.Stream(torch.cuda.current_stream()),
    )
    return (
        a1.view(torch.float4_e2m1fn_x2),
        a1s.view(torch.float8_e8m0fnu),
        sid,
        sw,
        seid,
        nv,
        y,
        ids,
        weights,
    )


# ------------------------------------------------------------------------------------------------------------------------------------------------------------
# The experts call of a MuseSparkMoE layer as one custom op: decode rows (<= 512) take the fused prep kernel + aiter's fused_moe_2stages (stage 1 / stage 2 untouched),
# everything else (prefill, more than 512 rows) takes the original path inside the op, decided at run time (the row count is symbolic while compiling).
# ------------------------------------------------------------------------------------------------------------------------------------------------------------
import csv
import logging
import os

from aiter.jit.core import AITER_CONFIGS, AITER_ROOT_DIR
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.utils.custom_register import direct_register_custom_op

logger = logging.getLogger("atom")
_STATE: dict = {}
_CSV = "muse_spark_fp4_ep4_tuned_fmoe.csv"


def _tuned_csv_paths() -> list[str]:
    """Paths of the tuned FMoE table: the explicit ``AITER_CONFIG_FMOE`` environment
    override wins; with a model scope active (``AITER_CONFIGS.model_key``) the
    overlay-merged ``AITER_CONFIGS.AITER_CONFIG_FMOE_FILE``; else the shared
    ``model_configs`` directory."""
    env_paths = [
        p for p in (os.getenv("AITER_CONFIG_FMOE") or "").strip().split(os.pathsep) if p
    ]
    if env_paths:
        return env_paths
    if AITER_CONFIGS.model_key:
        scoped = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
        if scoped:
            return [scoped]
    return [os.path.join(AITER_ROOT_DIR, "aiter", "configs", "model_configs", _CSV)]


def _tuned_rows() -> dict:
    """The per-token rows of the tuned csv that apply to this MoE shape."""
    rows = []
    for path in _tuned_csv_paths():
        try:
            with open(path, newline="") as f:
                rows.extend(csv.DictReader(f))
        except OSError:
            continue
    return {
        r["token"]: r
        for r in rows
        if r["q_type"].endswith("per_1x32")
        and r["expert"] == "64"
        and r["topk"] == "1"
        and r["model_dim"] == "4096"
        and r["inter_dim"] == "4096"
    }


def _parse_layout_stage2(name: str):
    """The aiter v2 GEMM2 name parser (lazy import: CPU tests stub aiter)."""
    from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

    return parse_flydsl_v2_gemm2_kernel(name)


def _stage2_name_ok(name: str, block_m: str) -> bool:
    """Whether a tuned decode stage-2 kernel name serves the prep path.

    Native ``flydsl_moe2_afp4`` names keep their existing acceptance.  Layout-v2
    ``flydsl_moe2_layout_afp4`` names must parse and be an fp4/bf16 atomic GEMM2
    whose sort block matches the block_m the prep kernel writes.
    """
    if not isinstance(name, str):
        return False
    if name.startswith("flydsl_moe2_afp4"):
        return True
    if not name.startswith("flydsl_moe2_layout_afp4"):
        return False
    try:
        cfg = _parse_layout_stage2(name)
        bm = int(block_m)
    except Exception:  # noqa: BLE001 - an unparseable name never enables the path
        return False
    return (
        isinstance(cfg, dict)
        and cfg.get("a_dtype") == "fp4"
        and cfg.get("b_dtype") == "fp4"
        and cfg.get("out_dtype") == "bf16"
        and cfg.get("epilog") == "atomic"
        and cfg.get("sort_block_m") == bm
    )


def _rows_ok(got: dict, need: set, block_m: str) -> bool:
    return need <= set(got) and all(
        got[t]["block_m"] == block_m
        and got[t]["kernelName1"].startswith("flydsl_moe1_afp4")
        and _stage2_name_ok(got[t]["kernelName2"], block_m)
        for t in need
    )


def _decode_rows_ok() -> bool:
    """The tuned csv must give every decode row count up to 128 rows (token 64..1024) the 32-row sort block this kernel writes."""
    return _rows_ok(_tuned_rows(), {"64", "128", "256", "512", "1024"}, "32")


def _served_max_rows() -> int:
    """Highest decode row count the tuned csv supports (128 / 256 / 512)."""
    rows = _tuned_rows()
    if not _rows_ok(rows, {"2048"}, "64"):
        return DECODE_ROWS
    return MAX_ROWS if _rows_ok(rows, {"4096"}, "64") else LARGE_ROWS


def _why_not(ex) -> str | None:
    """The first reason this layer cannot take the prep path (None = it can)."""
    from aiter import QuantType

    from atom.model_ops.moe import Mxfp4MoEMethod

    m = ex.quant_method
    if get_gfx_runtime() != "gfx950" or not torch.cuda.is_available():
        return "not gfx950"
    if not isinstance(m, Mxfp4MoEMethod):
        return f"experts are not MXFP4 ({type(m).__name__})"
    if m.quant_type.value != QuantType.per_1x32.value:
        return f"quant type {m.quant_type}"
    if (
        m.is_guinterleave
        or m.fused_experts is not None
        or getattr(m, "use_triton", False)
    ):
        return "gate-up interleave / modular kernel / triton experts"
    if not (ex.use_ep and ex.ep_size == 4 and ex.tp_size == 1 and ex.dp_size == 1):
        return f"parallel config ep={ex.use_ep} ep_size={ex.ep_size} tp={ex.tp_size} dp={ex.dp_size}"
    if not (ex.local_num_experts == LOCAL_EXPERTS and ex.global_num_experts == 256):
        return f"experts {ex.local_num_experts} local of {ex.global_num_experts}"
    if ex.has_bias or ex.expert_mask is None:
        return "bias / no expert mask"
    if not _decode_rows_ok():
        return "tuned csv rows"
    mask = ex.expert_mask.detach().cpu()
    nz = mask.nonzero().flatten()
    if (
        mask.numel() not in (256, 257)
        or len(nz) != LOCAL_EXPERTS
        or int(nz[-1]) >= 256
        or int(nz[-1]) - int(nz[0]) != LOCAL_EXPERTS - 1
    ):
        return (
            f"expert mask is not one contiguous range of 64 (numel {mask.numel()}, "
            f"set {len(nz)}, first {nz[:2].tolist()}, last {nz[-2:].tolist()}, "
            f"dtype {mask.dtype})"
        )
    _STATE[ex.layer_name] = int(nz[0])
    # Each wider row range needs its tuned token row: token 2048 for 129..256 and
    # token 4096 for 257..512; without the rows the op keeps the smaller window.
    _STATE["max_rows"] = _served_max_rows()
    return None


def supported(ex) -> bool:
    """Static facts of the layer (called once at construction): Muse-Spark TP4 + EP4 shapes on gfx950, MXFP4 experts, EP4 with a contiguous 64-expert local range."""
    try:
        why = _why_not(ex)
    except Exception as e:  # noqa: BLE001  any surprise keeps the original path
        why = f"{type(e).__name__}: {e}"
    if why is not None:
        if why not in _STATE.setdefault("_logged", set()):
            _STATE["_logged"].add(why)
            logger.warning(
                "[moe-prep] decode MoE front stays on the original path (%s)", why
            )
        return False
    warm_up(torch.device("cuda", torch.cuda.current_device()))
    return True


_warm: set = set()


def warm_up(device: torch.device) -> None:
    """Build and load the kernel before any graph capture (the first launch JIT-compiles)."""
    if device.index in _warm:
        return
    _warm.add(device.index)
    with torch.cuda.device(device):
        w = torch.ones(4096, dtype=torch.bfloat16, device=device)

        def warm_prep(fn, cols, dtype):
            max_rows = _STATE.get("max_rows", DECODE_ROWS)
            # Build every servable row variant before any graph capture (the first launch JIT-compiles).
            for rows in (1, DECODE_ROWS + 1, LARGE_ROWS + 1):
                if rows > 1 and max_rows < rows:
                    continue
                h = torch.zeros((rows, cols), dtype=dtype, device=device)
                ids = torch.zeros((rows, TOPK), dtype=torch.int32, device=device)
                fn(h, w, 1e-6, ids, 0)
                if rows == 1:
                    # the > SPLIT_MAX_ROWS variant (one workgroup a row) is a different build
                    fn(h, w, 1e-6, ids, 0, split=1)

        warm_prep(moe_prep, 4096, torch.bfloat16)
        # The route-in-prep variant (the route folded into this launch); a build failure keeps the two-launch path.
        try:
            h1 = torch.zeros((1, 4096), dtype=torch.bfloat16, device=device)
            p = torch.zeros(
                (ROUTE_KS, 1, 2 * ROUTE_EXPERTS), dtype=torch.float32, device=device
            )
            b = torch.zeros(ROUTE_EXPERTS, dtype=torch.float32, device=device)
            moe_prep_route(h1, w, 1e-6, p, b, 0)
            _STATE["fused_ok"] = True
        except Exception as e:
            _STATE["fused_ok"] = False
            logger.warning(
                "[moe-prep] route-in-prep variant unavailable (%s: %s)",
                type(e).__name__,
                e,
                exc_info=True,
            )
        # The merged [pre_expert_proj | router hi | router lo] FP32 GEMM variant:
        # strided route kernel + FP32-input prep kernel. A build failure keeps the
        # original two-GEMM route + prep path.
        try:
            from atom.models.muse_spark import g1_router

            b = torch.zeros(ROUTE_EXPERTS, dtype=torch.float32, device=device)
            # the merged path starts at MERGED_MIN_ROWS (wpb=4 route build)
            m_min = torch.zeros(
                (MERGED_MIN_ROWS, MERGED_COLS), dtype=torch.float32, device=device
            )
            g1_router.route_merged(m_min, b)
            warm_prep(moe_prep_fp32, MERGED_COLS, torch.float32)
            _STATE["merged_ok"] = True
        except Exception as e:
            _STATE["merged_ok"] = False
            logger.warning(
                "[moe-prep] merged FP32 route+prep variant unavailable (%s: %s)",
                type(e).__name__,
                e,
                exc_info=True,
            )
        torch.cuda.synchronize()


def merged_max_rows() -> int:
    """Highest row count the merged FP32 route+prep path serves on this process
    (0 when the merged kernel build is unavailable)."""
    if not _STATE.get("merged_ok", False):
        return 0
    return min(MERGED_MAX_ROWS, _STATE.get("max_rows", DECODE_ROWS))


_ones: dict = {}


def _slot_ones(rows: int, device) -> torch.Tensor:
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ones.get(key)
    if buf is None or buf.shape[0] < MAX_ROWS * TOPK:
        buf = torch.ones((MAX_ROWS * TOPK, 1), dtype=torch.float32, device=device)
        _ones[key] = buf
    return buf[:rows]


def _experts_from_prep(ex, a1, a1s, sid, sw, seid, nv, y, ids, bm):
    """aiter's fused_moe_2stages over a prep output (stage 1 / stage 2 untouched)."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import GateMode, fused_moe_2stages

    slot_ids = ids.reshape(-1, 1)
    return fused_moe_2stages(
        y,
        ex.w13_weight,
        ex.w2_weight,
        1,
        sid,
        sw,
        seid,
        nv,
        y,
        True,
        bm,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        doweight_stage1=False,
        q_dtype_a=dtypes.fp4x2,
        q_dtype_w=dtypes.fp4x2,
        w1_scale=ex.w13_weight_scale,
        w2_scale=ex.w2_weight_scale,
        a1_scale=None,
        a2_scale=None,
        num_local_tokens=None,
        bias1=None,
        bias2=None,
        topk_ids=slot_ids,
        topk_weights=_slot_ones(slot_ids.shape[0], y.device),
        swiglu_limit=getattr(ex, "swiglu_limit", 0.0),
        gate_mode=GateMode.SEPARATED.value,
        expert_mask=ex.expert_mask,
        routing_num_experts=256,
        prequantized_a1=a1,
        prequantized_a1_scale=a1s,
    )


def _experts_impl(
    h: torch.Tensor,
    ids: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> torch.Tensor:
    from atom.config import get_current_atom_config

    ex = get_current_atom_config().compilation_config.static_forward_context[layer_name]
    rows = h.shape[0]
    if (
        1 <= rows <= _STATE.get("max_rows", DECODE_ROWS)
        and h.dtype == torch.bfloat16
        and h.is_contiguous()
        and ids.dtype == torch.int32
        and ids.is_contiguous()
        and tuple(ids.shape) == (rows, TOPK)
        and tuple(h.shape) == (rows, 4096)
    ):
        a1, a1s, sid, sw, seid, nv, y = moe_prep(
            h, norm_w, eps, ids, _STATE[layer_name]
        )
        return _experts_from_prep(
            ex, a1, a1s, sid, sw, seid, nv, y, ids, sort_block(rows)
        )
    slots = torch.ops.muse_k1.pre_expert_norm_expand(h, norm_w, eps, TOPK)
    return ex(slots, ids.reshape(-1, 1))


def _experts_fake(
    h: torch.Tensor,
    ids: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> torch.Tensor:
    return h.new_empty((h.shape[0] * TOPK, h.shape[1]))


def _experts_route_impl(
    x: torch.Tensor,
    h: torch.Tensor,
    w2: torch.Tensor,
    w32: torch.Tensor,
    bias: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route + prep + experts as one custom op: rows <= FUSED_ROWS fold the route into the prep launch (one kernel
    instead of two) and return the route's (weights, ids) for the combine; every other row count takes the original
    two-launch route + the prep / fallback experts path inside this op."""
    from atom.config import get_current_atom_config
    from atom.models.muse_spark import g1_router

    ex = get_current_atom_config().compilation_config.static_forward_context[layer_name]
    rows = h.shape[0]
    if (
        _STATE.get("fused_ok", False)
        and 1 <= rows <= FUSED_ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and h.dtype == torch.bfloat16
        and h.is_contiguous()
        and norm_w.dtype == torch.bfloat16
        and norm_w.is_contiguous()
        and tuple(x.shape) == (rows, g1_router.HIDDEN)
        and tuple(h.shape) == (rows, 4096)
    ):
        p = g1_router.partials(x, w2)
        if p.dim() == 2:  # a config with NUM_KSPLIT == 1 returns [M, N]
            p = p.unsqueeze(0)
        a1, a1s, sid, sw, seid, nv, y, ids, weights = moe_prep_route(
            h, norm_w, eps, p, bias, _STATE[layer_name]
        )
        return (
            _experts_from_prep(ex, a1, a1s, sid, sw, seid, nv, y, ids, BM_SMALL),
            weights,
            ids,
        )
    weights, ids = g1_router._route_impl(x, w2, w32, bias)
    return _experts_impl(h, ids, norm_w, eps, layer_name), weights, ids


def _experts_route_fake(
    x: torch.Tensor,
    h: torch.Tensor,
    w2: torch.Tensor,
    w32: torch.Tensor,
    bias: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = h.shape[0]
    return (
        h.new_empty((rows * TOPK, h.shape[1])),
        torch.empty((rows, TOPK), dtype=torch.float32, device=h.device),
        torch.empty((rows, TOPK), dtype=torch.int32, device=h.device),
    )


moe_experts = direct_register_custom_op(
    "muse_moe_experts_prep", _experts_impl, [], _experts_fake
)
moe_experts_route = direct_register_custom_op(
    "muse_moe_experts_route", _experts_route_impl, [], _experts_route_fake
)


def router_preproj_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Single hipBLASLt FP32 GEMM ``x [rows, 8192] @ weight.T`` -> ``[rows, 4608]`` over
    the merged ``[pre_expert_proj | router hi | router lo]`` weight (deterministic output;
    no split-K atomics, the route kernel reads the hi and lo columns directly)."""
    return torch.mm(x, weight.t(), out_dtype=torch.float32)


def _experts_route_merged_impl(
    x: torch.Tensor,
    merged_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    router_w2: torch.Tensor,
    w32: torch.Tensor,
    bias: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-count dispatch inside one opaque op (the model forward must stay static for
    the compiled / captured decode graphs): rows in MERGED_MIN_ROWS..merged_max_rows() run
    the single ``[4608, 8192]`` FP32 GEMM, the strided FP32 route kernel over the router
    columns and the FP32-input prep kernel; every other row count (rows below
    MERGED_MIN_ROWS, decode rows above merged_max_rows() and prefill) keeps the original
    path over the layer's ``pre_expert_proj.weight`` and ``gate.g1_w2`` views."""
    from atom.models.muse_spark import g1_router

    rows = x.shape[0]
    if (
        MERGED_MIN_ROWS <= rows <= merged_max_rows()
        and layer_name in _STATE
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and tuple(x.shape) == (rows, g1_router.HIDDEN)
    ):
        from atom.config import get_current_atom_config

        ex = get_current_atom_config().compilation_config.static_forward_context[
            layer_name
        ]
        merged = router_preproj_gemm(x, merged_weight)
        weights, ids = g1_router.route_merged(merged, bias)
        a1, a1s, sid, sw, seid, nv, y = moe_prep_fp32(
            merged, norm_w, eps, ids, _STATE[layer_name]
        )
        return (
            _experts_from_prep(
                ex, a1, a1s, sid, sw, seid, nv, y, ids, sort_block(rows)
            ),
            weights,
            ids,
        )
    from aiter.tuned_gemm import tgemm

    h = tgemm.mm(x, pre_weight, None, otype=torch.bfloat16)
    return _experts_route_impl(x, h, router_w2, w32, bias, norm_w, eps, layer_name)


def _experts_route_merged_fake(
    x: torch.Tensor,
    merged_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    router_w2: torch.Tensor,
    w32: torch.Tensor,
    bias: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        x.new_empty((rows * TOPK, 4096), dtype=torch.bfloat16),
        torch.empty((rows, TOPK), dtype=torch.float32, device=x.device),
        torch.empty((rows, TOPK), dtype=torch.int32, device=x.device),
    )


moe_experts_route_merged = direct_register_custom_op(
    "muse_moe_experts_route_merged",
    _experts_route_merged_impl,
    [],
    _experts_route_merged_fake,
)
