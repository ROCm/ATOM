# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The indexer's query half for the whole-layer kernel (FULL / REINDEX layers): iw, iq, iquant.

The reduction orders are this kernel's own
(native gfx1250 is not the gfx950 wv_splitk order either); validation is the original tolerance.

    stage_iq    (CTAs 0..255, waves 0..2): iq rows b*16..+15 of the replicated indexer wq_b [4096][1280] (plain row-major
                FP8, 32x32 e8m0 block scales; the bind un-preshuffles the checkpoint's (16,16) layout) times the q latent
                qr8 / qrs (stage A's MXFP8, before q_norm's rsqrt, which the epilogue applies as stage C does), bf16, GPT-J
                RoPE of each 128-dim head's dims 64..127 (the layer's table, global for every indexer layer), bf16 -> IQ.
    stage_iw    (CTAs IW0..IW0+IW_SLICES-1, waves 0..5): a K slice of weights_proj [32][5120] bf16 times the normed rows
                (the attention front's axn), one 16x16 tile a wave over the slice's K steps -> f32 partials IWP[slice].
    stage_iquant (S x 32 (token, head) rows, a wave each): iw = bf16(sum of the slices' partials in slice order); the row's
                128 IQ values: amax (seed 1e-10), scale = amax * f32(1/448), inv = 1 / scale, e4m3(clamp(x inv)) -> iq_out
                [S][32][128]; iqs_out = scale; iw_out = (w scale) / 64.
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels import attention as AS_
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import CTAS, QL, HID, T, NORM_EPS, ld_op, mx_loop, rope_cs, rsq

F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16
HEADS, DIM = D.INDEX_HEADS, D.INDEX_DIM
IQ_ROWS = HEADS * DIM            # 4096
IW_SLICES = 32                   # K slices of weights_proj (5120 / 32 = 160 = 5 bf16 WMMA steps)
IW_K = HID // IW_SLICES
IW0 = 0                          # first CTA of stage_iw
AMAX_SEED = 1e-10
WSCALE = 1.0 / 64.0              # 128^-0.5 * 32^-0.5, exact


def i64(x):
    return fx.Int64(x)


@ASTRewriter.transform
def stage_iq(c):
    """iq rows n0 = b*16..+15 (one 16-row tile a CTA); waves 0..2 the three 16-token M tiles."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    if (w < 3) & (w < MT):
        mi = w
        n0 = b * 16
        arow = c["qr8"] + i64(mi * 16 + l % 16) * QL
        brow = c["iqw"] + i64(n0 + l % 16) * QL

        rowq_ = fx.min(mi * 16 + l % 16, I32(c["TR"] - 1))

        cw_ = AS_.a2_codes_ld(c)   # (B') the code words: 4 loads up front, the K steps' codes by lane gathers

        def fa(i):
            kb = i * 128
            return AS_.a2_ld_op(c, rowq_, kb, l), AS_.a2_codes_lg(cw_, rowq_, kb)

        def fb(i):
            kb = i * 128
            return ld_op(brow, kb, l), hx.gload(c["iqws"] + i64(((n0 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

        # the epilogue's row loads (ss -> rsq, rpos -> RoPE cos / sin: two dependent trips a row) issued before the GEMM,
        # 8 rows together: inside the loop below they were ~16 serial round trips, ~3.9 of the stage's ~5.4 us (fixture)
        d = (n0 + l % 16) % DIM
        is_rope = d >= DIM - 64
        fi = fx.max((d - (DIM - 64)) // 2, I32(0))
        odd = (l & 1) == 1
        rows = [mi * 16 + (l // 16) * 8 + i for i in range(8)]
        # the epilogue's row loads: the 8 rows are contiguous, so their sums of squares and positions are one vector load
        # each, issued first; the cos / sin (on the positions) between the GEMV's first ring loads and its first WMMA.
        # (Per-row loads -- rsq(ss[r]), rope_cs(r) -- ran in the step kernel as 4 + 8 serial round trips before the
        # GEMV's first WMMA: s_wait_loadcnt 0 / 1 a row under the kernel's register pressure, 9ac662f71 ISA.)
        ssl_ = AS_.a2_ss_ld(c)   # (the q blocks' row sums of squares: 40 shares, summed in a fixed order after the GEMV)
        pv = hx.gload(c["rpos"] + i64(rows[0]) * 8, fx.Int64, 8)
        hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
        csn = []

        def cs_loads():
            csn.extend([(hx.gload(c["rcos"] + (pv[i] * 32 + i64(fi)) * 2, BF16).to(F32),
                         hx.gload(c["rsin"] + (pv[i] * 32 + i64(fi)) * 2, BF16).to(F32)) for i in range(8)])

        acc = mx_loop(QL // 128, fa, fb, mid=cs_loads)
        s6_ = AS_.a2_ss_red(c, ssl_)
        ssn_ = []
        for i in range_constexpr(8):
            v_ = F32(0.0)
            for q_ in range_constexpr(6):
                v_ = (rows[i] == q_).select(s6_[q_], v_)
            ssn_.append(v_)
        rs = [rsq(ssn_[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
        for i in range_constexpr(8):
            r = rows[i]
            cvi = acc[i] * rs[i]
            x = cvi.to(BF16).to(F32)
            y = cvi.shuffle_xor(1, 32).to(BF16).to(F32)
            cs, sn = csn[i]
            v = is_rope.select(odd.select(y * sn + x * cs, x * cs - y * sn), x)
            c["stx"](c["iq"] + i64(r * IQ_ROWS + n0 + l % 16) * 2, v.to(BF16))


@ASTRewriter.transform
def stage_iw(c):
    """Slice s = b - IW0 of K: waves 0..5 = (M tile w % 3, N tile w // 3) of [tokens][32 heads]. One M tile (MT 1, c1):
    waves 1 / 2 (N tiles 0 / 1), idle through stage_iq (wave 0 alone): iq and iw run side by side, not one after the
    other on wave 0 (iw was +1.0 us on the iw CTAs, the KV_C count's last arrivals)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    s = b - IW0
    if fx.const_expr(MT == 1):
        wq = (w == 1) | (w == 2)
        mi = 0
        ni = w - 1
    else:
        wq = (w < 6) & (w % 3 < MT)
        mi = w % 3
        ni = w // 3
    if (s >= 0) & (s < IW_SLICES) & wq:
        k0 = s * IW_K
        acc = fx.Vector.filled(8, 0.0, F32)
        av = [hx.gload(c["axn"] + i64((mi * 16 + l % 16) * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
              for ks in range(IW_K // 32)]
        bv = [hx.gload(c["iww"] + i64((ni * 16 + l % 16) * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
              for ks in range(IW_K // 32)]
        for ks in range_constexpr(IW_K // 32):
            acc = hx.wmma_bf16(av[ks], bv[ks], acc)
        for i in range_constexpr(8):
            tok = mi * 16 + (l // 16) * 8 + i
            c["stx"](c["iwp"] + i64((s * T + tok) * HEADS + ni * 16 + l % 16) * 4, acc[i])


def iq_waves(MT):
    """iquant's waves a CTA (Python int): 6 at c1 (one M tile), else 8."""
    return 6 if MT == 1 else 8


@ASTRewriter.transform
def stage_iquant(c):
    """(token, head) row q = b * IQ_WAVES + w (S x 32 rows over the grid's waves), 4 dims a lane; c1 (one M tile): waves
    0..5 only (waves 6 / 7 run the REINDEX scorer's page prefill meanwhile), 32 CTAs."""
    t, b, w, l, TR = c["t"], c["b"], c["w"], c["l"], c["TR"]
    nw = iq_waves(c["MT"])
    q = b * nw + w
    if (q < TR * HEADS) & (w < nw):
        tok = q // HEADS
        h = q % HEADS
        ws = F32(0.0)
        for s in range_constexpr(IW_SLICES):
            ws = ws + hx.gload(c["iwp"] + i64((s * T + tok) * HEADS + h) * 4, F32)
        wv = ws.to(BF16).to(F32)
        xv = hx.gload(c["iq"] + i64(tok * IQ_ROWS + h * DIM + 4 * l) * 2, BF16, 4)
        x = [xv[e].to(F32) for e in range(4)]
        if fx.const_expr(c["ifp4"]):   # FP4 query (natural): [tok][h] 64 B E2M1 + 4 E8M0, a 32-dim group = 8 lanes
            a4 = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
            for o_ in range_constexpr(3):
                a4 = fx.max(a4, a4.shuffle_xor(1 << o_, 32))
            code4 = hx.mxfp4_code(a4)
            h16 = hx.fp4_lane4(x, hx.mxfp4_mul(code4))
            word4 = h16 | (fx.Int32(h16.shuffle_xor(1, 32)) << 16)
            sw = (hx.lane_gather(code4, fx.Int32(0)) | (hx.lane_gather(code4, fx.Int32(8)) << 8)
                  | (hx.lane_gather(code4, fx.Int32(16)) << 16) | (hx.lane_gather(code4, fx.Int32(24)) << 24))
            if l % 2 == 0:
                c["stx"](c["iq_out"] + i64((tok * HEADS + h) * (DIM // 2) + (l // 2) * 4), word4)
            if l == 0:
                c["stx"](c["iqs_out"] + i64(tok * HEADS + h) * 4, sw)
                c["stx"](c["iw_out"] + i64(tok * HEADS + h) * 4, wv * F32(WSCALE))   # (the query scale not folded in)
        else:
            am = fx.max(fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3]))), F32(AMAX_SEED))
            for o in range_constexpr(5):
                am = fx.max(am, am.shuffle_xor(16 >> o, 32))
            scale = am * F32(1.0 / 448.0)
            inv = F32(1.0) / scale
            cl = [fx.min(fx.max(x[e] * inv, F32(-448.0)), F32(448.0)) for e in range(4)]
            lo = hx.cvt_pk_fp8_w(0, cl[0], cl[1], False)
            word = hx.cvt_pk_fp8_w(lo, cl[2], cl[3], True)
            c["stx"](c["iq_out"] + i64((tok * HEADS + h) * DIM + 4 * l), word)
            if l == 0:
                c["stx"](c["iqs_out"] + i64(tok * HEADS + h) * 4, scale)
                c["stx"](c["iw_out"] + i64(tok * HEADS + h) * 4, (wv * scale) * F32(WSCALE))
