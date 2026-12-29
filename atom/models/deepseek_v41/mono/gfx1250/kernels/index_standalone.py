# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The V4.1 decode indexer as its own persistent launch on gfx1250 (the native layers' ``BatchStep.indexer``,
``gfx1250.indexer.Gfx1250MonoIndexer``): FP4 index plane in the OPUS natural layout (values [rows][64 B], scales
[rows][4] E8M0, a PAGE's rows contiguous), the query projected, rotated and MXFP4-quantized here.

    stage_iq     (CTAs 0..255, waves 0..MT-1): iq rows b*16..+15 of wq_b [4096][1280] (row-major FP8, 32x32 E8M0
                 block scales) times the layer's q latent qr8 / qrs (MXFP8, as the native layer hands it), bf16, GPT-J
                 RoPE of each head's dims 64..127, bf16 -> IQ [T][4096] (index_query.stage_iq without q_norm's rsqrt:
                 the native qr is normed already).
    stage_iw     (CTAs 0..IW_SLICES-1, waves 0..2 MT-1): a K slice of weights_proj [32][5120] bf16 times the step's
                 hidden rows -> f32 partials IWP[slice][T][32].
    stage_iq4    (T x 32 (token, head) rows, a wave each): iw = bf16(sum of the slices' partials) -> iw (bf16); the
                 row's 128 IQ values, four 32-dim blocks: e8m0 = ceil(log2(max(amax, 6 2^-126) / 6)), E2M1 of x 2^-e
                 rounded to nearest even, saturating at 6 (aiter q_rope_mxfp4_quant on gfx1250) -> q4 [T][32][64],
                 qs4 [T][32][4].
    stage_score  (FULL and REINDEX): a task = (row with a context > 512, SUB chunks of 128 columns); a wave 16 columns
                 of a chunk: one WMMA 32x16x128 F4 = the row's 32 heads against 16 keys, then aiter's OPUS h32 epilogue
                 bit for bit (relu as max_num, two FMA chains of the lane's even / odd heads, their sum, the pair sum,
                 the add across the two lane halves; a NaN key / query scale gives a NaN logit) -> ilog[r][col].
                 The candidate producer also writes the 8-row block maxima (ibmax).
    stage_select (index_plan / topk's selection tree, ``levels`` levels): FULL -> the top-512 rows (isel); REINDEX the
                 same over the compacted candidate columns, lifted to real rows; the producer then the top-2048 blocks
                 (icand).
Device-wide handoffs between the stages (every CTA resident: one a CU).
"""
from __future__ import annotations

import flydsl.compiler as flyc
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T as MT_

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels import index_plan as IP
from atom.models.deepseek_v41.mono.gfx1250.kernels import topk as TK
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import ld_op, mx_loop

F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
CTAS, THREADS = D.CTAS, D.THREADS
HEADS, DIM = D.INDEX_HEADS, D.INDEX_DIM
QL, HID = D.Q_RANK, D.HID
IQ_ROWS = HEADS * DIM
IW_SLICES = 32
IW_K = HID // IW_SLICES
Q4_ROW = HEADS * DIM // 2          # 2048 B: a row's FP4 query
TOKEN_BYTES = DIM // 2             # 64 B: a key's FP4 row
CHUNK, TOPK = IP.CHUNK, IP.TOPK
SEG, KSEL, KBLK, NCAND = IP.SEG, IP.KSEL, IP.KBLK, IP.NCAND
import os as _os
SEGB = 10240                    # the producer's block tree's segment
SEGMIN = IP.SEG                  # the row tree's least segment (the build's levels)
SEGS = int(_os.environ.get("ATOM_GFX1250_IX_SEGS", "17408"))   # the row tree's (lds_topk: SEGS / THREADS keys a thread)
MODE_SEL, MODE_RX, MODE_BLK = TK.MODE_SEL, TK.MODE_RX, TK.MODE_BLK
FLT_MAX = 3.4028234663852886e38
QNAN = 0x7FC00000
assert SEGS >= SEGB and SEGS % 1024 == 0
MAX_TR = 64                        # the lane-scan task maps (rows lane and lane + 32)
KINDS = ("full", "prod", "rx")


def i64(x):
    return fx.Int64(x)


def levels_for(ilw):
    """Selection-tree levels a row of ``ilw`` index rows needs (row tree segments SEGS fan SEGS / KSEL, producer block
    tree SEGB fan SEGB / KBLK)."""
    for lev in range(1, IP.NLMAX + 1):
        if SEGMIN * (SEGMIN // KSEL) ** (lev - 1) >= ilw and SEGB * (SEGB // KBLK) ** (lev - 1) * 8 >= ilw:
            return lev
    raise ValueError(f"{ilw} index rows a row need more than {IP.NLMAX} selection levels")


# index_plan's tree arithmetic with the segment a parameter (the row tree: SEGS, the producer's block tree: SEGB)
def _seg_of(mode):
    return SEGB if mode == MODE_BLK else SEGS


def _p_lists(n, lev, fan, seg):
    x = IP.cdiv(fx.max(n, I32(0)), I32(seg))
    for _ in range(lev):
        x = IP.cdiv(x, I32(fan))
    return x


def _p_lists_rt(n, lev, fan, seg):
    x = IP.cdiv(fx.max(n, I32(0)), I32(seg))
    for i in range(IP.NLMAX):
        x = (I32(i) < lev).select(IP.cdiv(x, fan), x)
    return x


def _p_list_inputs_rt(n, lev, j, k, fan, seg):
    jc = j
    cnts = [None] * (IP.NLMAX + 1)
    for l in range(IP.NLMAX, 0, -1):
        on = I32(l) <= lev
        cnt = fx.min(_p_lists(n, l - 1, fan, seg) - jc * fan, fan)
        cnts[l] = cnt
        jc = on.select(jc * fan + cnt - 1, jc)
    v = fx.min(fx.max(n - jc * seg, I32(0)), I32(seg))
    for l in range(1, IP.NLMAX + 1):
        v = (I32(l) <= lev).select((cnts[l] - 1) * k + fx.min(v, k), v)
    return v


def _p_list_count_rt(n, lev, fan, seg):
    return (lev == 0).select(fx.max(_p_lists(n, 0, fan, seg), I32(1)),
                             (_p_lists_rt(n, fx.max(lev - 1, I32(0)), fan, seg) > 1).select(
                                 _p_lists_rt(n, lev, fan, seg), I32(0)))

def fma(a, b, c):
    return F32(hx.intrin(F32.ir_type, "llvm.fma.f32", [a, b, c]))


def max_num(a, b):
    # maxnum nnan: no canonicalize before v_max_num (which still gives the number for a NaN operand). The scorer's
    # inputs are never NaN: a NaN scale's tile is replaced by the NaN logit after
    return F32(_llvm.call_intrinsic(F32.ir_type, "llvm.maxnum.f32", [hx._v(a), hx._v(b)], [], [],
                                    fastmath_flags=_ir.Attribute.parse("#llvm.fastmath<nnan>")))


def wmma_f4(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_32x16x128_f4(a, b, 0, c, 0, 0, sa, 0, 0, sb, false, false): a vector<16xi32>
    (32 rows x 128 E2M1), b vector<8xi32> (16 columns), c vector<16xf32>, sa / sb i32 E8M0 x4 (lanes 0-15 of b's)."""
    r = rocdl.wmma_scale_f32_32x16x128_f4(hx.vty(16, MT_.f32), hx._v(a), hx._v(b), hx._v(c),
                                          hx._v(fx.Int32(sa)), hx._v(fx.Int32(sb)))
    return fx.Vector(r, (16,), F32)


def e8m0x4_nan(x):
    """Whether a dword of four E8M0 scales holds a 0xFF byte (integer: the pool's NaN rows)."""
    return (((x & 0x7F7F7F7F) + 0x01010101) & x & I32(-0x7F7F7F80)) != I32(0)


def rope_cs(c, r, fi):
    p = hx.gload(c["rpos"] + i64(r) * 8, fx.Int64)
    return (hx.gload(c["rcos"] + (p * 32 + i64(fi)) * 2, BF16).to(F32),
            hx.gload(c["rsin"] + (p * 32 + i64(fi)) * 2, BF16).to(F32))


# ------------------------------------------------------------------------------------------------ query
@ASTRewriter.transform
def stage_iq(c):
    """iq rows n0 = b*16..+15 (one 16-row tile a CTA); waves 0..MT-1 the 16-token M tiles. Input rows past the step's
    ``irows`` read its last row (their outputs are pads)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    last = c["irows"] - 1
    if w < MT:
        mi = w
        n0 = b * 16
        ar = fx.min(mi * 16 + l % 16, last)
        arow = c["qr8"] + i64(ar) * QL
        brow = c["iqw"] + i64(n0 + l % 16) * QL

        def fa(i):
            kb = i * 128
            return ld_op(arow, kb, l), hx.gload(c["qrs"] + i64(ar * (QL // 32) + kb // 32), I32, align=4)

        def fb(i):
            kb = i * 128
            return ld_op(brow, kb, l), hx.gload(c["iqws"] + i64(((n0 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

        acc = mx_loop(QL // 128, fa, fb)
        d = (n0 + l % 16) % DIM
        is_rope = d >= DIM - 64
        fi = fx.max((d - (DIM - 64)) // 2, I32(0))
        odd = (l & 1) == 1
        for i in range_constexpr(8):
            r = mi * 16 + (l // 16) * 8 + i
            x = acc[i].to(BF16).to(F32)
            y = acc[i].shuffle_xor(1, 32).to(BF16).to(F32)
            cs, sn = rope_cs(c, fx.min(r, last), fi)
            v = is_rope.select(odd.select(y * sn + x * cs, x * cs - y * sn), x)
            c["stx"](c["iq"] + i64(r * IQ_ROWS + n0 + l % 16) * 2, v.to(BF16))


@ASTRewriter.transform
def stage_iw(c):
    """Slice s = b of K: waves 0..2 MT-1 = (M tile w % MT, N tile w // MT) of [tokens][32 heads]."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    last = c["irows"] - 1
    s = b
    if (s < IW_SLICES) & (w < 2 * MT):
        mi = w % MT
        ni = w // MT
        k0 = s * IW_K
        ar = fx.min(mi * 16 + l % 16, last)
        acc = fx.Vector.filled(8, 0.0, F32)
        av = [hx.gload(c["hid"] + i64(ar * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
              for ks in range(IW_K // 32)]
        bv = [hx.gload(c["iww"] + i64((ni * 16 + l % 16) * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
              for ks in range(IW_K // 32)]
        for ks in range_constexpr(IW_K // 32):
            acc = hx.wmma_bf16(av[ks], bv[ks], acc)
        for i in range_constexpr(8):
            tok = mi * 16 + (l // 16) * 8 + i
            c["stx"](c["iwp"] + i64((s * c["T"] + tok) * HEADS + ni * 16 + l % 16) * 4, acc[i])


def _e2m1(v):
    """aiter _mxfp4_pack_bits (ties to even, saturating at 6, the sign bit 8) of one normalized fp32 -> its 4-bit code."""
    u = v.bitcast(I32)
    sgn = u & I32(-0x80000000)
    a = u ^ sgn
    af = a.bitcast(F32)
    sat = af >= F32(6.0)
    den = af < F32(1.0)
    dmi = (149 << 23)
    dx = ((af + F32(4194304.0)).bitcast(I32) - I32(dmi)) & 0xFF
    odd = (a >> 22) & 1
    nx = ((a + I32(((1 - 127) << 23) + (1 << 21) - 1) + odd) >> 22) & 0xFF
    code = sat.select(I32(7), den.select(dx, nx))
    return code | (sgn != I32(0)).select(I32(8), I32(0))


@ASTRewriter.transform
def stage_iq4(c):
    """(token, head) row q = b * 8 + w (T x 32 rows over the grid's waves), 4 dims a lane (block l // 8)."""
    t, b, w, l, TR = c["t"], c["b"], c["w"], c["l"], c["TR"]
    q = b * 8 + w
    if q < TR * HEADS:
        tok = q // HEADS
        h = q % HEADS
        ws = F32(0.0)
        for s in range_constexpr(IW_SLICES):
            ws = ws + hx.gload(c["iwp"] + i64((s * c["T"] + tok) * HEADS + h) * 4, F32)
        xv = hx.gload(c["iq"] + i64(tok * IQ_ROWS + h * DIM + 4 * l) * 2, BF16, 4)
        x = [xv[e].to(F32) for e in range(4)]
        am = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
        for o in range_constexpr(3):
            am = fx.max(am, am.shuffle_xor(1 << o, 32))
        ratio = (fx.max(am, F32(6.0 * 2.0 ** -126)) * F32(1.0 / 6.0)).bitcast(I32)
        e = (ratio >> 23) & 255
        e = ((e < I32(255)) & ((ratio & 0x7FFFFF) != I32(0))).select(e + 1, e)
        qs = ((I32(254) - e) << 23).bitcast(F32)
        cd = [_e2m1(x[k] * qs) for k in range(4)]
        word = (cd[0] | (cd[1] << 4)) | ((cd[2] | (cd[3] << 4)) << 8)
        row = tok * HEADS + h
        c["stx"](c["q4"] + i64(row * TOKEN_BYTES + 2 * l), word.to(fx.Int16))
        if l % 8 == 0:
            c["stx"](c["qs4"] + i64(row * 4 + l // 8), e.to(fx.Int8))
        if l == 0:
            c["stx"](c["iwo"] + i64(row) * 2, ws.to(BF16))


# ------------------------------------------------------------------------------------------------ scores
O_SCNT = 0                       # per-group chunk counts [64]
O_SRB = O_SCNT + 64 * 4          # per-row context, bound and batch slot [64] each
O_GRP = O_SRB + 3 * 64 * 4       # per-row lead flag; per-group first row, end row, context, bound [64] each
SCORE_RB = 4                     # tasks a batch
O_PF = O_GRP + 5 * 64 * 4        # a batch's key rows [RB][SUB][256] int64


def _lane_scan2(c, arr, TR, n=None):
    """Inclusive scans of LDS int32 arr[0..TR-1] over lanes ln / ln + 32 (every wave the same) -> (inc0, inc1, total)."""
    ln = hx.fresh(c["t"]) % 32
    v0 = hx.lload(arr + fx.min(ln, I32(TR - 1)) * 4, I32)
    v1 = hx.lload(arr + fx.min(ln + 32, I32(TR - 1)) * 4, I32)
    nn = TR if n is None else n
    v0 = (ln < nn).select(v0, I32(0))
    v1 = (ln + 32 < nn).select(v1, I32(0))
    inc0 = TK.wave_incl_scan(v0, ln)
    tot0 = hx.lane_gather(inc0, I32(31))
    inc1 = TK.wave_incl_scan(v1, ln) + tot0
    return inc0, inc1, hx.lane_gather(inc1, I32(31))


@ASTRewriter.transform
def stage_score(c, isrx, iprod):
    """(see the module doc) isrx / iprod: python (one build a layer kind). FULL / producer: the rows of a request
    (consecutive, one batch slot: the MTP draft rows) read the same keys -- a task is (group, chunk) and a wave loads
    its keys once for every row of the group (REINDEX rows' candidate columns differ: a group a row)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    TR = c["TR"]
    kshare = c.get("kshare", True) and not isrx
    SUB_ = c.get("sub") or IP.score_sub(IP.cdiv(TR, 4) if kshare else TR, CTAS)
    TCOLS_ = SUB_ * CHUNK
    ocnt = sm + O_SCNT
    osr = sm + O_SRB
    og = sm + O_GRP
    ngr = score_groups(c, isrx, kshare, TCOLS_)
    score_tasks_v1(c, isrx, iprod, SUB_, TCOLS_, ngr)


@ASTRewriter.transform
def score_groups(c, isrx, kshare, tcols):
    """The step's rows in LDS (O_SRB: context, bound, slot), its row groups (O_GRP: rows of one batch slot when
    kshare, else a row each: first / end row, context, bound) and their chunk counts (O_SCNT) -> the group count."""
    t, sm = c["t"], c["sm"]
    TR = c["TR"]
    ocnt = sm + O_SCNT
    tc = fx.min(t, I32(TR - 1))
    bdt = hx.gload(c["ibound"] + i64(tc) * 4, I32)
    cxt = fx.max(bdt, I32(0))
    if fx.const_expr(isrx):
        cxt = TK.rx_context(c, tc, bdt)
    qt = hx.gload(c["ibat"] + i64(tc) * 4, I32)
    osr = sm + O_SRB
    og = sm + O_GRP
    if t < TR:
        hx.lstore(osr + t * 4, cxt)
        hx.lstore(osr + (64 + t) * 4, bdt)
        hx.lstore(osr + (128 + t) * 4, qt)
        lead = I32(1)
        if fx.const_expr(kshare):
            qp_ = hx.gload(c["ibat"] + i64(fx.max(t - 1, I32(0))) * 4, I32)
            lead = ((t == 0) | (qt < 0) | (qp_ != qt)).select(I32(1), I32(0))
        hx.lstore(og + t * 4, lead)
        hx.lstore(ocnt + t * 4, IP.score_tasks(cxt, tcols))
    gpu.barrier()
    if fx.const_expr(kshare):
        # sharing serializes a group's rows on one CTA: only worth it past one row chunk a CTA
        _r0, _r1, rtot = _lane_scan2(c, ocnt, TR)
        gpu.barrier()
        if (t < TR) & (rtot <= I32(SHARE_MIN * CTAS)):
            hx.lstore(og + t * 4, I32(1))
        gpu.barrier()
    # group ids (the lead flags' inclusive scan - 1); a group's first / end rows
    g0, g1, ngr = _lane_scan2(c, og, TR)
    if t < TR:
        gid = (t < 32).select(g0, g1) - 1
        isl = hx.lload(og + t * 4, I32)
        nxt = hx.lload(og + fx.min(t + 1, I32(TR - 1)) * 4, I32)
        if isl != I32(0):
            hx.lstore(og + (64 + gid) * 4, t)
        if (t == TR - 1) | (nxt != I32(0)):
            hx.lstore(og + (128 + gid) * 4, t + 1)
    gpu.barrier()
    # a group's context / bound: its rows' largest
    if t < ngr:
        r0 = hx.lload(og + (64 + t) * 4, I32)
        r1 = hx.lload(og + (128 + t) * 4, I32)
        gcx = I32(0)
        gbd = I32(0)
        for rq in range(r1 - r0):
            gcx = fx.max(gcx, hx.lload(osr + (r0 + rq) * 4, I32))
            gbd = fx.max(gbd, hx.lload(osr + (64 + r0 + rq) * 4, I32))
        hx.lstore(og + (192 + t) * 4, gcx)
        hx.lstore(og + (256 + t) * 4, gbd)
        hx.lstore(ocnt + t * 4, IP.score_tasks(gcx, tcols))
    gpu.barrier()
    return ngr


@ASTRewriter.transform
def score_tasks_v1(c, isrx, iprod, SUB_, TCOLS_, ngr):
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    TR = c["TR"]
    ocnt = sm + O_SCNT
    osr = sm + O_SRB
    og = sm + O_GRP
    ln = hx.fresh(t) % 32
    c0 = hx.lload(ocnt + fx.min(ln, I32(TR - 1)) * 4, I32)
    c1 = hx.lload(ocnt + fx.min(ln + 32, I32(TR - 1)) * 4, I32)
    c0 = (ln < ngr).select(c0, I32(0))
    c1 = (ln + 32 < ngr).select(c1, I32(0))
    inc0 = TK.wave_incl_scan(c0, ln)
    tot0 = hx.lane_gather(inc0, I32(31))
    inc1 = TK.wave_incl_scan(c1, ln) + tot0
    nt = hx.lane_gather(inc1, I32(31))
    RB = SCORE_RB
    n_ = l % 16
    g_ = l // 16

    def tmap(ii):   # task -> (group's first row, chunk, context, bound, batch slot, end row)
        p0 = inc0 <= ii
        p1 = inc1 <= ii
        gi = fx.min(TK._popc(TK._ballot(p0)) + TK._popc(TK._ballot(p1)), I32(TR - 1))
        ch = ii - TK.wave_max(fx.max(p0.select(inc0, I32(0)), p1.select(inc1, I32(0))))
        r = hx.lload(og + (64 + gi) * 4, I32)
        return (r, ch, hx.lload(og + (192 + gi) * 4, I32), hx.lload(og + (256 + gi) * 4, I32),
                fx.max(hx.lload(osr + (128 + r) * 4, I32), I32(0)), hx.lload(og + (128 + gi) * 4, I32))

    nme = fx.max((nt - b + (CTAS - 1)) // CTAS, I32(0))
    for gb in range((nme + (RB - 1)) // RB):
        base_i = b + gb * (RB * CTAS)
        pcols = []
        qs = []
        bds = []
        rr = []
        for k in range_constexpr(RB):
            r0_, ch0, cx0, bd0, q0, _e0 = tmap(fx.min(base_i + k * CTAS, nt - 1))
            for u in range_constexpr(SUB_):
                pcols.append(ch0 * TCOLS_ + u * CHUNK + w * 16 + n_)
                qs.append(q0)
                bds.append(bd0)
                rr.append(r0_)
        krows = pcols
        if fx.const_expr(isrx):   # compacted column -> its candidate block's real row
            blks = [hx.gload(c["icand"] + i64(rr[j] * NCAND + fx.min(pcols[j] // 8, I32(NCAND - 1))) * 4, I32)
                    for j in range(RB * SUB_)]
            krows = [fx.max(blks[j], I32(0)) * 8 + pcols[j] % 8 for j in range(RB * SUB_)]
        pages = [hx.gload(c["btab"] + (i64(qs[j]) * i64(c["bstride"]) + i64(IP.key_row(krows[j], bds[j]) // c["irpp"])) * 4, I32)
                 for j in range(RB * SUB_)]
        for j in range_constexpr(RB * SUB_):
            hx.lstore(sm + O_PF + (j * 256 + t) * 8, i64(pages[j]) * i64(c["irpp"]) + i64(IP.key_row(krows[j], bds[j]) % c["irpp"]))
        gpu.barrier()
        for k in range(fx.min(nme - gb * RB, I32(RB))):
            ik = base_i + k * CTAS
            live = ik < nt
            r0, ch, gcx_, gbd_, q, r1 = tmap(fx.min(ik, nt - 1))
            kbs = []
            kss = []
            cols = []
            for u in range_constexpr(SUB_):
                col = ch * TCOLS_ + u * CHUNK + w * 16 + n_
                flat = hx.lload(sm + O_PF + ((k * SUB_ + u) * 256 + t) * 8, I64)
                kbase = c["iplane"] + flat * TOKEN_BYTES
                kp = [hx.gload(kbase + i64((g_ + 2 * v) * 16), I32, 4) for v in range(2)]
                kbs.append(fx.Vector.from_elements([kp[v][e] for v in range(2) for e in range(4)], I32))
                kss.append(hx.gload(c["iscale"] + flat * 4, I32))
                cols.append(col)
            for rq in range(r1 - r0):
                stage_score_row(c, r0 + rq, live, kbs, kss, cols, iprod, SUB_)
        gpu.barrier()


SHARE_MIN = 8                    # score_groups: share keys past this many row chunks a CTA
import os as _os
DBG = int(_os.environ.get("ATOM_GFX1250_IX_DBG", "0"))   # timing experiments only (wrong results)
DBG_NOSTORE_VAL = 1.2345e-30


def _dbg_keep(sc):
    return (sc == F32(DBG_NOSTORE_VAL)) if DBG & 1 else ((sc == sc) | (sc != sc))


PLAIN_SCORES = _os.environ.get("ATOM_GFX1250_IX_PLAIN", "0") == "1"   # score_chunk_out's ilog stores
FLOOR = _os.environ.get("ATOM_GFX1250_IX_FLOOR", "1") == "1"   # the selection's floor prefilter
BOUND = _os.environ.get("ATOM_GFX1250_IX_BOUND", "1") == "1"   # lds_topk's group-maximum bound
FLOOR_MIN = int(_os.environ.get("ATOM_GFX1250_IX_FLOOR_MIN", "131072"))   # only rows of >= FLOOR_MIN columns
PROF_LEV = int(_os.environ.get("ATOM_GFX1250_IX_PROF_LEV", "0"))   # the selection level the tk_ stamps time
QST_MAX = 8                      # stage_score3: a group's rows staged in LDS at a time
SCORE_U = 8                      # stage_score2: chunks a wave's loads are in flight together


@ASTRewriter.transform
def stage_score2(c, isrx, iprod):
    """stage_score with the (row, chunk) space split evenly: CTA b a contiguous range of it, a row's query held in
    registers over its chunks there, SCORE_U chunks' table / key loads issued together (the scorer is latency bound:
    a task's dependent loads, not the plane's bandwidth)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    TR = c["TR"]
    U = c.get("sub") or SCORE_U
    ocnt = sm + O_SCNT
    osr = sm + O_SRB
    tc = fx.min(t, I32(TR - 1))
    bdt = hx.gload(c["ibound"] + i64(tc) * 4, I32)
    cxt = fx.max(bdt, I32(0))
    if fx.const_expr(isrx):
        cxt = TK.rx_context(c, tc, bdt)
    qt = hx.gload(c["ibat"] + i64(tc) * 4, I32)
    if t < TR:
        hx.lstore(ocnt + t * 4, IP.score_tasks(cxt, I32(CHUNK)))
        hx.lstore(osr + t * 4, cxt)
        hx.lstore(osr + (64 + t) * 4, bdt)
        hx.lstore(osr + (128 + t) * 4, qt)
    gpu.barrier()
    inc0, inc1, ntot = _lane_scan2(c, ocnt, TR)
    per = (ntot + (CTAS - 1)) // CTAS
    fs = fx.min(b * per, ntot)
    fe = fx.min(fs + per, ntot)
    n_ = l % 16
    g_ = l // 16

    def row_of(f):
        return fx.min(TK._popc(TK._ballot(inc0 <= f)) + TK._popc(TK._ballot(inc1 <= f)), I32(TR - 1))

    rf = row_of(fs)
    rl = row_of(fx.max(fe - 1, I32(0)))
    nrows = (fe > fs).select(rl - rf + 1, I32(0))
    for rq in range(nrows):
        r = rf + rq
        rend = (r < 32).select(hx.lane_gather(inc0, fx.min(r, I32(31))), hx.lane_gather(inc1, fx.max(r - 32, I32(0))))
        rcnt = hx.lload(ocnt + r * 4, I32)
        rst = rend - rcnt
        c_lo = fx.max(fs, rst) - rst
        c_hi = fx.min(fe, rend) - rst
        score_row_range(c, r, c_lo, c_hi, isrx, iprod, U)
    gpu.barrier()


@ASTRewriter.transform
def score_row_range(c, r, c_lo, c_hi, isrx, iprod, U):
    """Row r's chunks c_lo..c_hi-1 (U at a time): wave w the columns ch*128 + w*16 + l%16."""
    l, w = c["l"], c["w"]
    n_ = l % 16
    g_ = l // 16
    osr = c["sm"] + O_SRB
    cx = hx.lload(osr + r * 4, I32)
    bd = hx.lload(osr + (64 + r) * 4, I32)
    q = fx.max(hx.lload(osr + (128 + r) * 4, I32), I32(0))
    qrow = c["q4"] + i64(r) * Q4_ROW
    qp = [hx.gload(qrow + i64((n_ + (16 if v >= 2 else 0)) * TOKEN_BYTES + (g_ + (2 if v % 2 else 0)) * 16), I32, 4)
          for v in range(4)]
    qa = fx.Vector.from_elements([qp[v][e] for v in range(4) for e in range(4)], I32)
    qsc = hx.gload(c["qs4"] + i64(r * HEADS + l) * 4, I32)
    qnan = TK._ballot(e8m0x4_nan(qsc)) != I32(0)
    wv = [hx.gload(c["iwo"] + i64(r * HEADS + hh * 16 + g_ * 8) * 2, BF16, 8) for hh in range(2)]
    wr = [wv[hh][j].to(F32) * F32(c["wscale"]) for hh in range(2) for j in range(8)]
    tb = c["btab"] + i64(q) * i64(c["bstride"]) * 4
    for gi in range((c_hi - c_lo + (U - 1)) // U):
        cols = [(fx.min(c_lo + gi * U + u, c_hi - 1)) * CHUNK + w * 16 + n_ for u in range(U)]
        oks = [c_lo + gi * U + u < c_hi for u in range(U)]
        krows = cols
        if fx.const_expr(isrx):
            blks = [hx.gload(c["icand"] + i64(r * NCAND + fx.min(cols[u] // 8, I32(NCAND - 1))) * 4, I32)
                    for u in range(U)]
            krows = [fx.max(blks[u], I32(0)) * 8 + cols[u] % 8 for u in range(U)]
        kr = [IP.key_row(krows[u], bd) for u in range(U)]
        pages = [hx.gload(tb + i64(kr[u] // c["irpp"]) * 4, I32) for u in range(U)]
        flats = [i64(pages[u]) * i64(c["irpp"]) + i64(kr[u] % c["irpp"]) for u in range(U)]
        kps = [[hx.gload(c["iplane"] + flats[u] * TOKEN_BYTES + i64((g_ + 2 * v) * 16), I32, 4) for v in range(2)]
               for u in range(U)]
        kss = [hx.gload(c["iscale"] + flats[u] * 4, I32) for u in range(U)]
        for u in range_constexpr(U):
            kb = fx.Vector.from_elements([kps[u][v][e] for v in range(2) for e in range(4)], I32)
            score_epilogue(c, r, cols[u], oks[u], cx, bd, qa, qsc, qnan, wr, kb, kss[u], iprod)


@ASTRewriter.transform
def stage_score3(c, isrx, iprod):
    """stage_score2 over row groups (score_groups: a request's rows share their keys): CTA b a contiguous range of
    the (group, chunk) space; U chunks' keys loaded once for every row of the group."""
    t, b, sm = c["t"], c["b"], c["sm"]
    TR = c["TR"]
    U = c.get("sub") or SCORE_U
    kshare = c.get("kshare", True) and not isrx
    ocnt = sm + O_SCNT
    og = sm + O_GRP
    # With IOD enabled a task is a pair of logical chunks. The two CTAs
    # sharing a ticket make the same deterministic swap decision below.
    paired = c["score"] in (6, 7) and not isrx
    teams = CTAS // 2 if paired else CTAS
    if fx.const_expr(paired):
        ticket = hx.lload(sm, I32)
        n0 = hx.gload(c["cnt"] + i64(64), I32, scope="agent")
        # Unbalanced dispatch still covers every pair exactly once.
        tag = (n0 == CTAS // 2).select(ticket, b)
        c["side"] = tag & 1
        b = tag // 2
        gpu.barrier()
    ngr = score_groups(c, isrx, kshare, I32(CHUNK * (2 if paired else 1)))
    inc0, inc1, ntot = _lane_scan2(c, ocnt, TR, ngr)
    per = (ntot + (teams - 1)) // teams
    fs = fx.min(b * per, ntot)
    fe = fx.min(fs + per, ntot)

    def grp_of(f):
        return fx.min(TK._popc(TK._ballot(inc0 <= f)) + TK._popc(TK._ballot(inc1 <= f)), I32(TR - 1))

    gf = grp_of(fs)
    gl = grp_of(fx.max(fe - 1, I32(0)))
    ng = (fe > fs).select(gl - gf + 1, I32(0))
    for gq in range(ng):
        g = gf + gq
        gend = (g < 32).select(hx.lane_gather(inc0, fx.min(g, I32(31))), hx.lane_gather(inc1, fx.max(g - 32, I32(0))))
        gst = gend - hx.lload(ocnt + g * 4, I32)
        c_lo = fx.max(fs, gst) - gst
        c_hi = fx.min(fe, gend) - gst
        score_group_range(c, g, c_lo, c_hi, isrx, iprod, U)
    gpu.barrier()


@ASTRewriter.transform
def score_group_range(c, g, c_lo, c_hi, isrx, iprod, U):
    """Group g's chunks c_lo..c_hi-1 (U at a time), keys at the group's bound, each row's scores masked to its own."""
    l, w = c["l"], c["w"]
    n_ = l % 16
    g_ = l // 16
    og = c["sm"] + O_GRP
    osr = c["sm"] + O_SRB
    r0 = hx.lload(og + (64 + g) * 4, I32)
    r1 = hx.lload(og + (128 + g) * 4, I32)
    gbd = hx.lload(og + (256 + g) * 4, I32)
    q = fx.max(hx.lload(osr + (128 + r0) * 4, I32), I32(0))
    tb = c["btab"] + i64(q) * i64(c["bstride"]) * 4
    sc4 = c.get("score") >= 4
    for rb in range((r1 - r0 + (QST_MAX - 1)) // QST_MAX):   # the group's rows QST_MAX at a time (staged in LDS)
        rs = r0 + rb * QST_MAX
        stage_group_rows(c, rs, fx.min(r1 - rs, I32(QST_MAX)))
        if fx.const_expr(sc4):
            score_rows_chunks4(c, rs, fx.min(r1, rs + QST_MAX), r0, gbd, tb, c_lo, c_hi, isrx, iprod)
        else:
            score_rows_chunks(c, rs, fx.min(r1, rs + QST_MAX), r0, gbd, tb, c_lo, c_hi, isrx, iprod, U)


@ASTRewriter.transform
def score_rows_chunks(c, r0, r1, rk, gbd, tb, c_lo, c_hi, isrx, iprod, U):
    """Staged rows r0..r1-1 over chunks c_lo..c_hi-1 (keys of row rk's candidates / bound gbd)."""
    l, w = c["l"], c["w"]
    n_ = l % 16
    g_ = l // 16
    for gi in range((c_hi - c_lo + (U - 1)) // U):
        cols = [(fx.min(c_lo + gi * U + u, c_hi - 1)) * CHUNK + w * 16 + n_ for u in range(U)]
        oks = [c_lo + gi * U + u < c_hi for u in range(U)]
        krows = cols
        if fx.const_expr(isrx):
            blks = [hx.gload(c["icand"] + i64(rk * NCAND + fx.min(cols[u] // 8, I32(NCAND - 1))) * 4, I32)
                    for u in range(U)]
            krows = [fx.max(blks[u], I32(0)) * 8 + cols[u] % 8 for u in range(U)]
        kr = [IP.key_row(krows[u], gbd) for u in range(U)]
        pages = [hx.gload(tb + i64(kr[u] // c["irpp"]) * 4, I32) for u in range(U)]
        flats = [i64(pages[u]) * i64(c["irpp"]) + i64(kr[u] % c["irpp"]) for u in range(U)]
        if fx.const_expr(DBG & 2):
            flats = [i64(w * 16 + n_ + u * 128) for u in range(U)]
        kps = [[hx.gload(c["iplane"] + flats[u] * TOKEN_BYTES + i64((g_ + 2 * v) * 16), I32, 4) for v in range(2)]
               for u in range(U)]
        kss = [hx.gload(c["iscale"] + flats[u] * 4, I32) for u in range(U)]
        kbs = [fx.Vector.from_elements([kps[u][v][e] for v in range(2) for e in range(4)], I32) for u in range(U)]
        for rq in range(r1 - r0):
            score_row_keys(c, r0 + rq, cols, oks, kbs, kss, iprod, U, rq)


@ASTRewriter.transform
def score_rows_chunks4(c, r0, r1, rk, gbd, tb, c_lo, c_hi, isrx, iprod):
    """score_rows_chunks with a chunk a wave: wave w chunk c_lo + 8 gi + w, its 128 columns as 8 WMMA tiles of 16
    (the scores then leave through LDS as 4 consecutive columns a lane: a quarter the store instructions)."""
    l, w = c["l"], c["w"]
    n_ = l % 16
    g_ = l // 16
    for gi in range((c_hi - c_lo + (WAVES_ - 1)) // WAVES_):
        ch = c_lo + gi * WAVES_ + w
        ok = ch < c_hi
        chc = fx.min(ch, c_hi - 1)
        if fx.const_expr(c["score"] >= 5 and isrx):
            # A wave covers sixteen candidate blocks. Resolve those once,
            # then broadcast the 8-row bases to both halves of each WMMA.
            block = hx.gload(c["icand"] + i64(rk * NCAND + chc * 16 + (l % 16)) * 4, I32)
            kr0 = IP.key_row(fx.max(block, I32(0)) * 8, gbd)
            page = hx.gload(tb + i64(kr0 // c["irpp"]) * 4, I32)
            flat = page * c["irpp"] + (kr0 % c["irpp"])
            flats = [i64(hx.lane_gather(flat, I32(2 * u) + n_ // 8) + n_ % 8) for u in range(8)]
        elif fx.const_expr(c["score"] == 7):
            # Both sides read just their own pre-resolved entry. The
            # orientation bit restores logical order for selection.
            rpp = 128 if iprod else 64
            np = CHUNK // rpp
            slot = chc * 2 + c["side"]
            codes = [hx.gload(tb + i64(slot * np + u) * 4, I32) for u in range(np)]
            chc = slot ^ (codes[0] >> 30)
            ok = ok & (chc * CHUNK < gbd)
            pages = [v & 0x3fffffff for v in codes]
            flats = [i64(pages[(u * 16) // rpp]) * rpp + i64((u * 16) % rpp + n_) for u in range(8)]
        elif fx.const_expr(c["score"] == 6):
            # 128-token KV pages. Resolve both partners before swapping.
            # The odd tail's missing partner is never scored or stored.
            rpp = 128 if iprod else 64
            np = CHUNK // rpp
            first = chc * (2 * np)
            pp = [hx.gload(tb + i64(fx.min(first + u, (gbd - 1) // rpp)) * 4, I32)
                  for u in range(2 * np)]
            pref = [hx.gload(c["homes"] + i64(p) * 4, I32) for p in pp]
            a, z = pref[0], pref[np]
            if fx.const_expr(not iprod):
                a, z = a + pref[1], z + pref[3]
            other = c["side"] ^ (a > z).select(I32(1), I32(0))
            chc = chc * 2 + other
            ok = ok & (chc * CHUNK < gbd)
            pages = [(other != 0).select(pp[u + np], pp[u]) for u in range(np)]
            flats = [i64(pages[(u * 16) // rpp]) * rpp + i64((u * 16) % rpp + n_) for u in range(8)]
        elif fx.const_expr(c["score"] >= 5):
            # Resolve a chunk's one or two pages once for all eight WMMA
            # tiles. On a partial tail the second lookup stays in bounds.
            if fx.const_expr(iprod):
                page = hx.gload(tb + i64(chc) * 4, I32)
                flats = [i64(page) * 128 + i64(u * 16 + n_) for u in range(8)]
            else:
                two = c["irpp"] == 64
                first = two.select(chc * 2, chc)
                p0 = hx.gload(tb + i64(first) * 4, I32)
                p1 = hx.gload(tb + i64(first + (two & (chc * CHUNK + 64 < gbd)).select(I32(1), I32(0))) * 4, I32)
                bases = [i64(p0) * i64(c["irpp"]), i64(p1) * i64(c["irpp"]) + i64(c["irpp"] - 64)]
                flats = [bases[u // 4] + i64((u % 4) * 16 + n_) for u in range(8)]
        else:
            cols = [chc * CHUNK + u * 16 + n_ for u in range(8)]
            krows = cols
            if fx.const_expr(isrx):
                blks = [hx.gload(c["icand"] + i64(rk * NCAND + fx.min(cols[u] // 8, I32(NCAND - 1))) * 4, I32)
                        for u in range(8)]
                krows = [fx.max(blks[u], I32(0)) * 8 + cols[u] % 8 for u in range(8)]
            kr = [IP.key_row(krows[u], gbd) for u in range(8)]
            pages = [hx.gload(tb + i64(kr[u] // c["irpp"]) * 4, I32) for u in range(8)]
            flats = [i64(pages[u]) * i64(c["irpp"]) + i64(kr[u] % c["irpp"]) for u in range(8)]
        kps = [[hx.gload(c["iplane"] + flats[u] * TOKEN_BYTES + i64((g_ + 2 * v) * 16), I32, 4) for v in range(2)]
               for u in range(8)]
        kss = [hx.gload(c["iscale"] + flats[u] * 4, I32) for u in range(8)]
        kbs = [fx.Vector.from_elements([kps[u][v][e] for v in range(2) for e in range(4)], I32) for u in range(8)]
        for rq in range(r1 - r0):
            score_row_keys4(c, r0 + rq, chc, ok, kbs, kss, iprod, rq)


@ASTRewriter.transform
def score_row_keys4(c, r, chc, ok, kbs, kss, iprod, rq):
    l, w = c["l"], c["w"]
    n_ = l % 16
    g_ = l // 16
    osr = c["sm"] + O_SRB
    cx = hx.lload(osr + r * 4, I32)
    bd = hx.lload(osr + (64 + r) * 4, I32)
    qrow = c["sm"] + O_QST + rq * QST_ROW
    qp = [hx.lload(qrow + (n_ + (16 if v >= 2 else 0)) * TOKEN_BYTES + (g_ + (2 if v % 2 else 0)) * 16, I32, 4)
          for v in range(4)]
    qa = fx.Vector.from_elements([qp[v][e] for v in range(4) for e in range(4)], I32)
    qsc = hx.lload(qrow + Q4_ROW + l * 4, I32)
    qnan = TK._ballot(e8m0x4_nan(qsc)) != I32(0)
    wv = [hx.lload(qrow + Q4_ROW + HEADS * 4 + (hh * 16 + g_ * 8) * 2, I32, 4) for hh in range(2)]
    wr = []
    for hh in range_constexpr(2):
        for j in range_constexpr(4):
            lo, hi = _bf16x2(wv[hh][j])
            wr.append(lo * F32(c["wscale"]))
            wr.append(hi * F32(c["wscale"]))
    if ok:
        score_chunk_out(c, r, chc, cx, bd, qa, qsc, qnan, wr, kbs, kss, iprod)


@ASTRewriter.transform
def score_chunk_out(c, r, chc, cx, bd, qa, qsc, qnan, wr, kbs, kss, iprod):
    """A wave's chunk of row r: 8 WMMA tiles, their h32 epilogues, through the wave's LDS slot to 4 columns a lane
    (two 8 B device stores) and, for the producer, 16 block maxima (a lane's 8 columns)."""
    l, w = c["l"], c["w"]
    sst = c["sm"] + O_SST + w * (CHUNK * 4)
    accs = [wmma_f4(qa, qsc, kbs[u], kss[u], fx.Vector.filled(16, 0.0, F32)) for u in range(8)]
    for u in range_constexpr(8):
        acc = accs[u]
        s0e, s0o, s1e, s1o = F32(0.0), F32(0.0), F32(0.0), F32(0.0)
        for p in range_constexpr(8):
            re_ = max_num(acc[2 * p], F32(0.0))
            ro_ = max_num(acc[2 * p + 1], F32(0.0))
            if fx.const_expr(p % 2 == 0):
                s0e = fma(re_, wr[2 * p], s0e)
                s0o = fma(ro_, wr[2 * p + 1], s0o)
            else:
                s1e = fma(re_, wr[2 * p], s1e)
                s1o = fma(ro_, wr[2 * p + 1], s1o)
        part = (s0e + s1e) + (s0o + s1o)
        sc = part + part.shuffle_xor(16, 32)
        nan = qnan | e8m0x4_nan(kss[u])
        sc = nan.select(I32(QNAN).bitcast(F32), sc)
        hx.lstore(sst + (u * 16 + l % 16) * 4, sc)        # lanes l and l + 16: the same column, the same value
    v4 = hx.lload(sst + l * 16, I32, 4)                  # columns 4 l .. 4 l + 3 (columns past cx: never read)
    if fx.const_expr(PLAIN_SCORES):   # a plain 16 B store: the score handoff's release fence publishes it
        hx.gstore(c["ilog"] + i64(r * c["ilw"] + chc * CHUNK + 4 * l) * 4, v4)
    else:
        c["stx"](c["ilog"] + i64(r * c["ilw"] + chc * CHUNK + 4 * l) * 4, v4)
    b8 = l % 16
    va = hx.lload(sst + b8 * 32, I32, 4)
    vb = hx.lload(sst + b8 * 32 + 16, I32, 4)
    if fx.const_expr(c["floor"]):
        floor_groups(c, r, chc, cx, [va[0], va[1], va[2], va[3], vb[0], vb[1], vb[2], vb[3]], v4)
    if fx.const_expr(iprod):   # the 8-row block maxima (NaN ignored, capped finite, the newest block +inf): block 16 chc + l % 16
        m = F32(float("-inf"))
        for e in range_constexpr(8):
            x = (va[e] if e < 4 else vb[e - 4]).bitcast(F32)
            col = chc * CHUNK + b8 * 8 + e
            m = fx.max(m, ((x != x) | (col >= cx)).select(F32(float("-inf")), x))
        m = fx.min(m, F32(FLT_MAX))
        bk = chc * 16 + b8
        nblk = (bd + 7) // 8
        m = (bk == nblk - 1).select(F32(float("inf")), m)
        # Only the low half-wave owns a real block. Discard the other stores,
        # which otherwise all contend for the same dummy cache lines.
        if (l < 16) & (bk < nblk):
            dst = c["ibmax"] + (i64(r) * i64(2 * (c["ilw"] // 8)) + i64(bk)) * 4
            if fx.const_expr(PLAIN_SCORES):
                hx.gstore(dst, m)
            else:
                c["stx"](dst, m)

def gmax_addr(c, r, g):
    """Row r's floor group g maximum (order key): the second half of its ibmax row ([T + 1][2 ilw / 8])."""
    w8 = c["ilw"] // 8
    return c["ibmax"] + (i64(r) * i64(2 * w8) + i64(w8) + i64(g)) * 4


def gatomic_umax(addr, val):
    _llvm.AtomicRMWOp(_llvm.AtomicBinOp.umax, hx.gptr(addr), hx._v(I32(val)), _llvm.AtomicOrdering.monotonic,
                      syncscope="agent", alignment=4)


@ASTRewriter.transform
def floor_groups(c, r, chc, cx, xs, v4):
    """The floor's group maxima: each of a row's KSEL groups' largest order key (columns < cx), by atomic umax. Rows of
    >= KSEL chunks: whole chunks a group, the chunk's maximum (a lane's 4 columns v4, a float maximum -- v_maximum gives
    a NaN for any NaN, the largest key, so never above the keys' maximum -- then the wave's) by lane 0. Shorter rows:
    nb = cdiv(cx, 8) blocks in KSEL groups (floor_blocks)."""
    l = c["l"]
    nch = (cx + (CHUNK - 1)) // CHUNK
    if cx >= FLOOR_MIN:
        mf = F32(float("-inf"))
        for e in range_constexpr(4):
            mf = (chc * CHUNK + 4 * l + e < cx).select(fx.max(mf, v4[e].bitcast(F32)), mf)
        for o_ in range_constexpr(5):
            mf = fx.max(mf, mf.shuffle_xor(1 << o_, 32))
        if (l == 0) & (c["ilw"] // 8 >= KSEL):
            gatomic_umax(gmax_addr(c, r, chc * KSEL // nch), _order_key(mf.bitcast(I32)))
    if fx.const_expr(FLOOR_MIN < KSEL * CHUNK):
        if cx < FLOOR_MIN:
            floor_blocks(c, r, chc, cx, xs)


@ASTRewriter.transform
def floor_blocks(c, r, chc, cx, xs):
    """floor_groups for rows of < KSEL chunks: groups of blocks, a group's maximum by a segmented max over lanes."""
    l = c["l"]
    b8 = l % 16
    nb = (cx + 7) // 8
    ms = I32(INT_MIN)
    for e in range_constexpr(8):
        col = chc * CHUNK + b8 * 8 + e
        ms = (col < cx).select(fx.max(ms, _order_key(xs[e]) ^ I32(INT_MIN)), ms)
    bk = chc * 16 + b8
    g = bk * KSEL // fx.max(nb, I32(1))
    for off in range_constexpr(4):
        src = fx.max(l - (1 << off), I32(0))
        om = hx.lane_gather(ms, src)
        og = hx.lane_gather(g, src)
        ms = ((l >= (1 << off)) & (og == g)).select(fx.max(ms, om), ms)
    ng = hx.lane_gather(g, fx.min(l + 1, I32(31)))
    if (l < 16) & ((b8 == 15) | (ng != g)) & (nb >= KSEL) & (bk < nb) & (c["ilw"] // 8 >= KSEL):
        gatomic_umax(gmax_addr(c, r, g), ms ^ I32(INT_MIN))


@ASTRewriter.transform
def row_floor(c, tok, nn):
    """A row's floor: the least of its KSEL group maxima (every group holds a key >= it: KSEL keys do, so its top-KSEL
    are all >= it); 0 (none) for a row of fewer than KSEL blocks."""
    t = c["t"]
    l = t % 32
    w = t // 32
    nb = (nn + 7) // 8
    use = (nb >= KSEL) & (nn >= FLOOR_MIN)
    a = hx.gload(gmax_addr(c, tok, t), I32)
    b_ = hx.gload(gmax_addr(c, tok, t + THREADS), I32)
    m = _wave_min(fx.min(a ^ I32(INT_MIN), b_ ^ I32(INT_MIN)))
    slot = c["sm"] + O_SST
    gpu.barrier()
    if l == 0:
        hx.lstore(slot + w * 4, m)
    gpu.barrier()
    for w_ in range_constexpr(WAVES_):
        m = fx.min(m, hx.lload(slot + w_ * 4, I32))
    return use.select(m ^ I32(INT_MIN), I32(0))


QST_ROW = Q4_ROW + HEADS * 4 + HEADS * 2   # a staged row: q4, qs4, iwo (2240 B)
QST_PIECES = QST_ROW // 16


@ASTRewriter.transform
def stage_group_rows(c, r0, nr):
    """Rows r0..r0+nr-1 (nr <= QST_MAX)'s query, scales and head weights -> LDS (O_QST), every thread a 16 B piece."""
    t = c["t"]
    gpu.barrier()
    for it in range_constexpr(IP.cdiv(QST_MAX * QST_PIECES, THREADS)):
        i = hx.fresh(t) + it * THREADS
        rr = i // QST_PIECES
        pc = i % QST_PIECES
        if (i < QST_MAX * QST_PIECES) & (rr < nr):
            row = r0 + rr
            src = (pc < 128).select(c["q4"] + i64(row) * Q4_ROW + i64(pc) * 16,
                                    (pc < 136).select(c["qs4"] + i64(row) * (HEADS * 4) + i64(pc - 128) * 16,
                                                      c["iwo"] + i64(row) * (HEADS * 2) + i64(pc - 136) * 16))
            hx.lstore(c["sm"] + O_QST + (rr * QST_PIECES + pc) * 16, hx.gload(src, I32, 4))
    gpu.barrier()


def _bf16x2(x):
    return (x << 16).bitcast(F32), (x & I32(-65536)).bitcast(F32)


@ASTRewriter.transform
def score_row_keys(c, r, cols, oks, kbs, kss, iprod, U, rq):
    """Row r's scores of a chunk group's keys; its query / scales / weights from LDS (staged row rq)."""
    l = c["l"]
    n_ = l % 16
    g_ = l // 16
    osr = c["sm"] + O_SRB
    cx = hx.lload(osr + r * 4, I32)
    bd = hx.lload(osr + (64 + r) * 4, I32)
    qrow = c["sm"] + O_QST + rq * QST_ROW
    qp = [hx.lload(qrow + (n_ + (16 if v >= 2 else 0)) * TOKEN_BYTES + (g_ + (2 if v % 2 else 0)) * 16, I32, 4)
          for v in range(4)]
    qa = fx.Vector.from_elements([qp[v][e] for v in range(4) for e in range(4)], I32)
    qsc = hx.lload(qrow + Q4_ROW + l * 4, I32)
    qnan = TK._ballot(e8m0x4_nan(qsc)) != I32(0)
    wv = [hx.lload(qrow + Q4_ROW + HEADS * 4 + (hh * 16 + g_ * 8) * 2, I32, 4) for hh in range(2)]
    wr = []
    for hh in range_constexpr(2):
        for j in range_constexpr(4):
            lo, hi = _bf16x2(wv[hh][j])
            wr.append(lo * F32(c["wscale"]))
            wr.append(hi * F32(c["wscale"]))
    if oks[U - 1]:   # every chunk live: one straight block (WMMAs first, the epilogues' chains interleaved)
        accs = [wmma_f4(qa, qsc, kbs[u], kss[u], fx.Vector.filled(16, 0.0, F32)) for u in range(U)]
        if fx.const_expr(DBG & 4):
            accs = [fx.Vector.from_elements([(kbs[u][e % 8] ^ qa[e]).bitcast(F32) for e in range(16)], F32) for u in range(U)]
        for u in range_constexpr(U):
            score_epilogue_nb(c, r, cols[u], cx, bd, qnan, wr, accs[u], kss[u], iprod)
    else:
        for u in range_constexpr(U):
            if oks[u]:
                score_epilogue(c, r, cols[u], oks[u], cx, bd, qa, qsc, qnan, wr, kbs[u], kss[u], iprod)


def score_epilogue_nb(c, r, col, cx, bd, qnan, wr, acc, ks, iprod):
    """score_epilogue without branches: a masked lane's store goes to the dead row T (ilog / ibmax have T + 1)."""
    l = c["l"]
    s0e, s0o, s1e, s1o = F32(0.0), F32(0.0), F32(0.0), F32(0.0)
    for p in range(8):
        re_ = max_num(acc[2 * p], F32(0.0))
        ro_ = max_num(acc[2 * p + 1], F32(0.0))
        if p % 2 == 0:
            s0e = fma(re_, wr[2 * p], s0e)
            s0o = fma(ro_, wr[2 * p + 1], s0o)
        else:
            s1e = fma(re_, wr[2 * p], s1e)
            s1o = fma(ro_, wr[2 * p + 1], s1o)
    part = (s0e + s1e) + (s0o + s1o)
    sc = part + part.shuffle_xor(16, 32)
    nan = qnan | e8m0x4_nan(ks)
    sc = nan.select(I32(QNAN).bitcast(F32), sc)
    dead = I32(c["T"])
    inr = col < cx
    rs = inr.select(r, dead)
    if not DBG & 1:
        c["stx"](c["ilog"] + i64(rs * c["ilw"] + col) * 4, sc)
    if iprod:   # the 8-row block maxima (NaN ignored, capped finite, the newest block +inf)
        m = (sc != sc).select(F32(float("-inf")), inr.select(sc, F32(float("-inf"))))
        for o_ in range(3):
            m = fx.max(m, m.shuffle_xor(1 << o_, 32))
        m = fx.min(m, F32(FLT_MAX))
        bk = col // 8
        nblk = (bd + 7) // 8
        m = (bk == nblk - 1).select(F32(float("inf")), m)
        rb = ((l % 8 == 0) & (bk < nblk)).select(r, dead)
        if not DBG & 8:
            c["stx"](c["ibmax"] + (i64(rb) * i64(2 * (c["ilw"] // 8)) + i64(bk)) * 4, m)


@ASTRewriter.transform
def score_epilogue(c, r, col, live, cx, bd, qa, qsc, qnan, wr, kb, ks, iprod):
    l = c["l"]
    acc = wmma_f4(qa, qsc, kb, ks, fx.Vector.filled(16, 0.0, F32))
    s0e, s0o, s1e, s1o = F32(0.0), F32(0.0), F32(0.0), F32(0.0)
    for p in range_constexpr(8):
        re_ = max_num(acc[2 * p], F32(0.0))
        ro_ = max_num(acc[2 * p + 1], F32(0.0))
        if fx.const_expr(p % 2 == 0):
            s0e = fma(re_, wr[2 * p], s0e)
            s0o = fma(ro_, wr[2 * p + 1], s0o)
        else:
            s1e = fma(re_, wr[2 * p], s1e)
            s1o = fma(ro_, wr[2 * p + 1], s1o)
    part = (s0e + s1e) + (s0o + s1o)
    sc = part + part.shuffle_xor(16, 32)
    nan = qnan | e8m0x4_nan(ks)
    sc = nan.select(I32(QNAN).bitcast(F32), sc)
    if live & (l < 16) & (col < cx) & _dbg_keep(sc):
        c["stx"](c["ilog"] + i64(r * c["ilw"] + col) * 4, sc)
    if fx.const_expr(iprod):   # the 8-row block maxima (NaN ignored, capped finite, the newest block +inf)
        m = (sc != sc).select(F32(float("-inf")), (col < cx).select(sc, F32(float("-inf"))))
        for o_ in range_constexpr(3):
            m = fx.max(m, m.shuffle_xor(1 << o_, 32))
        m = fx.min(m, F32(FLT_MAX))
        bk = col // 8
        nblk = (bd + 7) // 8
        m = (bk == nblk - 1).select(F32(float("inf")), m)
        if live & (l < 16) & (l % 8 == 0) & (bk < nblk):
            c["stx"](c["ibmax"] + (i64(r) * i64(2 * (c["ilw"] // 8)) + i64(bk)) * 4, m)


@ASTRewriter.transform
def stage_score_row(c, r, live, kbs, kss, cols, iprod, SUB_):
    """A row's scores of a task's keys (kbs / kss, columns cols)."""
    l = c["l"]
    n_ = l % 16
    g_ = l // 16
    cx = hx.lload(c["sm"] + O_SRB + r * 4, I32)
    bd = hx.lload(c["sm"] + O_SRB + (64 + r) * 4, I32)
    if fx.const_expr(True):
            # the row's query (A: lane (m0, g) holds heads m0 / m0 + 16, blocks g / g + 2), its scales (lane = head)
            # and head weights (the lane's heads 8g.. and 16 + 8g..)
            qrow = c["q4"] + i64(r) * Q4_ROW
            qp = [hx.gload(qrow + i64((n_ + (16 if v >= 2 else 0)) * TOKEN_BYTES + (g_ + (2 if v % 2 else 0)) * 16), I32, 4)
                  for v in range(4)]
            qa = fx.Vector.from_elements([qp[v][e] for v in range(4) for e in range(4)], I32)
            qsc = hx.gload(c["qs4"] + i64(r * HEADS + l) * 4, I32)
            qnan = TK._ballot(e8m0x4_nan(qsc)) != I32(0)
            wv = [hx.gload(c["iwo"] + i64(r * HEADS + hh * 16 + g_ * 8) * 2, BF16, 8) for hh in range(2)]
            wr = [wv[hh][j].to(F32) * F32(c["wscale"]) for hh in range(2) for j in range(8)]
            for u in range_constexpr(SUB_):
                col = cols[u]
                acc = wmma_f4(qa, qsc, kbs[u], kss[u], fx.Vector.filled(16, 0.0, F32))
                s0e, s0o, s1e, s1o = F32(0.0), F32(0.0), F32(0.0), F32(0.0)
                for p in range_constexpr(8):
                    re_ = max_num(acc[2 * p], F32(0.0))
                    ro_ = max_num(acc[2 * p + 1], F32(0.0))
                    if fx.const_expr(p % 2 == 0):
                        s0e = fma(re_, wr[2 * p], s0e)
                        s0o = fma(ro_, wr[2 * p + 1], s0o)
                    else:
                        s1e = fma(re_, wr[2 * p], s1e)
                        s1o = fma(ro_, wr[2 * p + 1], s1o)
                part = (s0e + s1e) + (s0o + s1o)
                sc = part + part.shuffle_xor(16, 32)
                nan = qnan | e8m0x4_nan(kss[u])
                sc = nan.select(I32(QNAN).bitcast(F32), sc)
                if live & (l < 16) & (col < cx):
                    c["stx"](c["ilog"] + i64(r * c["ilw"] + col) * 4, sc)
                if fx.const_expr(iprod):   # the 8-row block maxima (NaN ignored, capped finite, the newest block +inf)
                    m = (sc != sc).select(F32(float("-inf")), (col < cx).select(sc, F32(float("-inf"))))
                    for o_ in range_constexpr(3):
                        m = fx.max(m, m.shuffle_xor(1 << o_, 32))
                    m = fx.min(m, F32(FLT_MAX))
                    bk = col // 8
                    nblk = (bd + 7) // 8
                    m = (bk == nblk - 1).select(F32(float("inf")), m)
                    if live & (l < 16) & (l % 8 == 0) & (bk < nblk):
                        c["stx"](c["ibmax"] + (i64(r) * i64(2 * (c["ilw"] // 8)) + i64(bk)) * 4, m)


# ------------------------------------------------------------------------------------------------ selection
_ult, _order_key, _wave_max, _bscan = TK.ult, TK.order_key, TK.wave_max, TK.block_excl_scan
PER_THREAD, THREADS_ = TK.PER_THREAD, TK.THREADS
HIST_WORDS = TK.HIST_WORDS
HIST_COPIES = 16
assert TK.THREADS == 256 and (HIST_COPIES + 1) * 256 <= 3 * TK.WAVES * HIST_WORDS
INT_MIN, WAVES_ = TK.INT_MIN, TK.WAVES


def _wave_min(v):
    for off in (1, 2, 4, 8, 16):
        v = fx.min(v, v.shuffle_xor(off, 32))
    return v


def _dpp(v, ctrl, bound_zero=False):
    """llvm.amdgcn.update.dpp.i32 (row_mask / bank_mask all): bound_zero -- lanes whose source is out of the row read 0."""
    old = I32(0) if bound_zero else I32(v)
    return I32(fx.rocdl.update_dpp(I32.ir_type, old.ir_value(), I32(v).ir_value(), ctrl, 0xF, 0xF, bound_zero))


def _rl(v, ln):
    return I32(fx.rocdl.readlane(I32.ir_type, I32(v), ln))


def _wred(v, op):
    """A wave32's reduction (op: fx.max / fx.min / add) by DPP within 16-lane rows (xor 1, xor 2, ror 4, ror 8), then
    lanes 0 and 16 (uniform)."""
    for ctrl in (177, 78, 0x124, 0x128):
        v = op(v, _dpp(v, ctrl))
    return op(_rl(v, 0), _rl(v, 16))


def _scan_dpp(v, lane):
    """A wave32's inclusive prefix sum: DPP row_shr 1 / 2 / 4 / 8, then lane 15's row total into lanes 16..31."""
    for sh in (1, 2, 4, 8):
        v = v + _dpp(v, 0x110 | sh, True)
    return v + (lane >= 16).select(_rl(v, 15), I32(0))


@ASTRewriter.transform
def _bscan_dpp(v, lane, wave, buf):
    """TK.block_excl_scan with the DPP wave scan."""
    lane = hx.fresh(lane)
    wave = hx.fresh(wave)
    incl = _scan_dpp(v, lane)
    gpu.barrier()
    if lane == 31:
        hx.lstore(buf + wave * 4, incl)
    gpu.barrier()
    before = I32(0)
    for w in range_constexpr(WAVES_):
        cnt = hx.lload(buf + w * 4, I32)
        before = before + (w < wave).select(cnt, I32(0))
    return incl - v + before


def _pick(v, hit):
    """The value of the (one) lane where hit (-1 if none): ballot, then readlane."""
    hm = TK._ballot(hit)
    ln = fx.min(I32(hx.intrin(hx.i32(), "llvm.cttz.i32", [hm, fx.Boolean(False)])), I32(31))
    return (hm != I32(0)).select(_rl(v, ln), I32(-1))


@ASTRewriter.transform
def _radix(src, base, nq, n, k, kx, kn, fl, tid, hist, go, pm, npass):
    """lds_topk's radix passes over the thread-contiguous order keys at src (n, nq quads a thread from base; kx / kn:
    their largest / smallest as signed) -> (prefix, mask, need): the k-th largest key's bits (prefix under mask) and the
    keys of its bin that win. Starts at the highest bit the keys differ in, stops once the threshold's bin is taken
    whole. The lane-striped histogram is zero on entry and after every merge."""
    diff = kx ^ kn
    hb = I32(31) - I32(hx.intrin(hx.i32(), "llvm.ctlz.i32", [diff, fx.Boolean(False)]))   # -1: all keys equal
    low = (hb >= 31).select(I32(-1), (I32(1) << (hb + 1)) - 1)        # the bits below the shared prefix
    prefix = (kx ^ I32(INT_MIN)) & ~low
    mask = ~low
    need = I32(k)
    done = (hb < 0).select(I32(1), I32(0))
    if go:
        for p in range_constexpr(npass):
            top = hb - 8 * p
            if (done == I32(0)) & (top >= 0):
                lp = hx.fresh(tid) % 32
                shift = fx.max(top - 7, I32(0))
                dmask = (I32(1) << (top - shift + 1)) - 1
                # gfx1250 lane-striped bins. Each thread owns one bin for
                # merge and clear. Keep arbitrary prefix, floor and tail masks.
                merged = hist + HIST_COPIES * 256 * 4
                stripe = hist + (lp % HIST_COPIES) * (256 * 4)
                for dq in range(nq):
                    kp4 = hx.lload(src + (base + 4 * dq) * 4, I32, 4)
                    for e in range_constexpr(4):
                        keyp = kp4[e]
                        valid = (base + 4 * dq + e < n) & ((keyp & mask) == prefix)
                        if valid & ((keyp != I32(0)) | (fl == I32(0))):
                            hx.latomic_add_i32(stripe + ((keyp >> shift) & dmask) * 4, I32(1))
                gpu.barrier()
                bin_id = hx.fresh(tid)
                total = I32(0)
                for cp in range_constexpr(HIST_COPIES):
                    addr = hist + (cp * 256 + bin_id) * 4
                    total = total + hx.lload(addr, I32)
                    hx.lstore(addr, I32(0))
                hx.lstore(merged + bin_id * 4, total)
                gpu.barrier()
                lo4 = hx.lload(merged + (248 - 8 * lp) * 4, I32, 4)
                hi4 = hx.lload(merged + (252 - 8 * lp) * 4, I32, 4)
                cs = [hi4[3], hi4[2], hi4[1], hi4[0], lo4[3], lo4[2], lo4[1], lo4[0]]
                s4 = cs[0]
                for q in range_constexpr(1, 8):
                    s4 = s4 + cs[q]
                before = _scan_dpp(s4, lp) - s4
                found = I32(-1)
                bcnt = I32(-1)
                hitl = fx.Boolean(False)
                for q in range_constexpr(8):
                    hit = (before < need) & (need <= before + cs[q])
                    found = hit.select(((255 - 8 * lp - q) << 16) | (need - before), found)
                    bcnt = hit.select(cs[q], bcnt)
                    hitl = hitl | hit
                    before = before + cs[q]
                found = _pick(found, hitl)
                bcnt = _pick(bcnt, hitl)
                prefix = prefix | (((found >> 16) & 255) << shift)
                mask = mask | (dmask << shift)
                need = found & 0xFFFF
                done = (bcnt == need).select(I32(1), I32(0))
                if fx.const_expr(pm is not None):
                    pm(21 + p)
    return prefix, mask, need


@ASTRewriter.transform
def lds_topk(n, k, load, emit, sm, tid, pm=None, floor=None, bounded=False, pt=PER_THREAD):
    """topk.lds_topk (same results), here so this launch can change it; pm(i): a profiling stamp. floor (order key,
    0 none): keys below it are out (stored 0); a list of <= k keys at or above it takes them all (no radix). The caller's
    floor never exceeds the row's k-th key: the row's top-k are the same."""
    tid = hx.fresh(tid)
    lane, wave = tid % 32, tid // 32
    keys, buf, outs = sm + (O_KEYS2 if pt > PER_THREAD else TK.O_KEYS), sm + TK.O_BUF, sm + TK.O_OUT
    hist = sm + O_WHIST
    nq = fx.min((fx.max(n, I32(1)) + (4 * THREADS_ - 1)) // (4 * THREADS_), I32(pt // 4))
    base = tid * nq * 4
    last = fx.max(n - 1, I32(0)) & I32(~3)
    # the row's largest / smallest order key (as signed: key ^ INT_MIN), over its n keys
    fl = I32(0) if floor is None else floor
    kx = I32(INT_MIN)
    kn = I32(0x7FFFFFFF)
    ns = I32(0)
    # coalesced: load q of thread t reads quad q THREADS + t (keys at their index in LDS: the phases below read them
    # thread-contiguous, past the barrier)
    nqt = (fx.max(n, I32(0)) + 3) // 4
    quads = [load(q, fx.min((q * THREADS_ + tid) * 4, last)) for q in range(pt // 4)]   # every load in flight first
    for q in range_constexpr(pt // 4):
        quad = quads[q]
        qi = q * THREADS_ + tid
        if qi < nqt:
            ok = [_order_key(quad[e]) for e in range(4)]
            ok = [_ult(ok[e], fl).select(I32(0), ok[e]) for e in range(4)]
            hx.lstore(keys + qi * 16, fx.Vector.from_elements(ok, I32))
            for e in range_constexpr(4):
                live = (qi * 4 + e < n) & ((fl == I32(0)) | (ok[e] != I32(0)))
                ns = ns + live.select(I32(1), I32(0))
                sk = ok[e] ^ I32(INT_MIN)
                kx = live.select(fx.max(kx, sk), kx)
                kn = live.select(fx.min(kn, sk), kn)
    for r in range_constexpr(HIST_COPIES):
        hx.lstore(hist + (hx.fresh(tid) + 256 * r) * 4, I32(0))
    kx = _wred(kx, fx.max)
    kn = _wred(kn, fx.min)
    ns = _wred(ns, lambda a, b_: a + b_)
    if lane == 0:
        hx.lstore(outs + wave * 16, fx.Vector.from_elements([kx, kn, ns, I32(0)], I32))
    gpu.barrier()
    ns = I32(0)
    for w_ in range_constexpr(WAVES_):
        mm = hx.lload(outs + w_ * 16, I32, 4)
        kx = fx.max(kx, mm[0])
        kn = fx.min(kn, mm[1])
        ns = ns + mm[2]
    surv = (fl != I32(0)) & (ns <= k)          # every key at or above the floor wins
    if fx.const_expr(pm is not None):
        pm(20)
    n = fx.max(n, I32(0))
    # the bound (BOUND, sel lists of >= 8 k keys, no floor): the k-th largest of the 1024 maxima of 8-key groups (the
    # thread's own keys) -- k groups hold a key at or above it, so the top k are all at or above it -- and the keys at
    # or above it compacted (key, index) in LDS (<= BCAP: else the full list) for the radix / placement below
    src = keys
    bs = base
    nqq = nq
    nx = n
    knx = kn
    cmp = fx.Boolean(False)
    if fx.const_expr(bounded):
        useb = (n >= fx.max(k * 8, I32(BMIN))) & (fl == I32(0))
        if useb:
            gm = sm + O_BGM
            for gi in range_constexpr(pt // 8):
                lo = base + 8 * gi
                ga = hx.lload(keys + lo * 4, I32, 4)
                gb = hx.lload(keys + (lo + 4) * 4, I32, 4)
                m = I32(0)
                for e in range_constexpr(8):
                    x = ga[e] if e < 4 else gb[e - 4]
                    okg = (lo + e < n) & (I32(8 * gi + e) < nq * 4) & _ult(m, x)
                    m = okg.select(x, m)
                hx.lstore(gm + (tid * (pt // 8) + gi) * 4, m)
            gpu.barrier()
            if fx.const_expr(pm is not None):
                pm(27)
            gpre, _gmk, _gnd = _radix(gm, tid * (pt // 8), I32(pt // 32), I32(THREADS_ * (pt // 8)), k, kx,
                          kn, I32(0), tid, hist, fx.Boolean(True), None, BPASS)
            if fx.const_expr(pm is not None):
                pm(28)
            cnt = I32(0)
            for cq in range(nq):
                kc4 = hx.lload(keys + (base + 4 * cq) * 4, I32, 4)
                for e in range_constexpr(4):
                    cnt = cnt + ((base + 4 * cq + e < n) & (_ult(kc4[e], gpre) == fx.Boolean(False))).select(I32(1), I32(0))
            boff = _bscan_dpp(cnt, lane, wave, buf)
            tot = I32(0)
            for w_ in range_constexpr(WAVES_):
                tot = tot + hx.lload(buf + w_ * 4, I32)
            if fx.const_expr(pm is not None):
                pm(29)
            if tot <= I32(BCAP):
                ck = sm + O_BCK
                ci = sm + O_BCI
                for cq in range(nq):
                    kc4 = hx.lload(keys + (base + 4 * cq) * 4, I32, 4)
                    for e in range_constexpr(4):
                        ic = base + 4 * cq + e
                        cand = (ic < n) & (_ult(kc4[e], gpre) == fx.Boolean(False))
                        slot = cand.select(boff, I32(BCAP) + lane)   # out: a scratch slot past the list
                        hx.lstore(ck + slot * 4, kc4[e])
                        hx.lstore(ci + slot * 4, ic)
                        boff = boff + cand.select(I32(1), I32(0))
                src = ck
                nqq = (tot + (4 * THREADS_ - 1)) // (4 * THREADS_)
                bs = tid * nqq * 4
                nx = tot
                knx = fx.max(kn, gpre ^ I32(INT_MIN))
                cmp = fx.Boolean(True)
            gpu.barrier()
            if fx.const_expr(pm is not None):
                pm(30)
    prefix, mask, need = _radix(src, bs, nqq, nx, k, kx, knx, fl, tid, hist, (nx > k) & (surv == fx.Boolean(False)), pm, 4)
    take_all = (nx <= k) & (surv == fx.Boolean(False))
    above = I32(0)
    ties = I32(0)
    for dg in range(nqq):
        kg4 = hx.lload(src + (bs + 4 * dg) * 4, I32, 4)
        for e in range_constexpr(4):
            vd = bs + 4 * dg + e < nx
            km = kg4[e] & mask
            gt = (vd & surv.select(kg4[e] != I32(0), _ult(prefix, km))).select(I32(1), I32(0))
            eq = (vd & (surv == fx.Boolean(False)) & (km == prefix) & ((kg4[e] != I32(0)) | (fl == I32(0)))).select(I32(1), I32(0))
            above = above + gt
            ties = ties + eq
    packed = _bscan_dpp(above | (ties << 16), lane, wave, buf)
    ab = packed & 0xFFFF
    tb = packed >> 16
    for dw in range(nqq):
        kw4 = hx.lload(src + (bs + 4 * dw) * 4, I32, 4)
        for e in range_constexpr(4):
            dd = 4 * dw + e
            iw = bs + dd
            vw = iw < nx   # gt / tie again (no per-key flag words: up to SEGS / THREADS keys a thread)
            kmw = kw4[e] & mask
            gtw = (vw & surv.select(kw4[e] != I32(0), _ult(prefix, kmw))).select(I32(1), I32(0))
            tiew = (vw & (surv == fx.Boolean(False)) & (kmw == prefix) & ((kw4[e] != I32(0)) | (fl == I32(0)))).select(I32(1), I32(0))
            win = (iw < nx) & (take_all | (gtw != 0) | ((tiew != 0) & (tb < need)))
            at = take_all.select(iw, ab + fx.min(tb, need))
            if win:
                kd = kw4[e]
                io = iw
                if fx.const_expr(bounded):
                    io = cmp.select(hx.lload(sm + O_BCI + iw * 4, I32), iw)
                hx.lstore(outs + at * 8, fx.Vector.from_elements([(kd < 0).select(kd & I32(0x7FFFFFFF), ~kd), io], I32))
            ab = ab + gtw
            tb = tb + tiew
    n = nx
    n_out = surv.select(ns, fx.min(n, I32(k)))
    for rp in range((I32(k) + (THREADS_ - 1)) // THREADS_):
        posp = hx.fresh(tid) + THREADS_ * rp
        if (posp >= n_out) & (posp < k):
            hx.lstore(outs + posp * 8, fx.Vector.from_elements([I32(0), I32(-1)], I32))
    gpu.barrier()
    if fx.const_expr(pm is not None):
        pm(25)
    for re in range((I32(k) + (THREADS_ - 1)) // THREADS_):
        pose = hx.fresh(tid) + THREADS_ * re
        if pose < k:
            ve = hx.lload(outs + pose * 8, I32, 2)
            emit(pose, ve[0], ve[1])
    gpu.barrier()
    if fx.const_expr(pm is not None):
        pm(26)
@ASTRewriter.transform
def _emit(c, mode, lev, final, tok, j, k, lstride, cur, pbase, pos, bits, ii, seg):
    """lds_topk's emit: a final list -> icand (blk) or isel (sel, rx: lifted through icand); else the level's list."""
    TT = c["T"]
    cl = hx.gload((lev == 0).select(c["lvl"], pbase + i64(fx.max(ii, I32(0))) * 8 + 4), I32)
    col = (lev == 0).select(j * seg + ii, cl)
    col = (ii >= 0).select(col, I32(-1))
    cc = fx.max(col, I32(0))
    if final:
        fslot = i64(tok * k + pos) * 4
        if fx.const_expr(mode == MODE_BLK):
            c["stx"](c["icand"] + fslot, col)
        else:
            real = col
            if fx.const_expr(mode == MODE_RX):
                blk = hx.gload(c["icand"] + i64(tok * NCAND + fx.min(cc // 8, I32(NCAND - 1))) * 4, I32)
                real = (col >= 0).select(fx.max(blk, I32(0)) * 8 + cc % 8, I32(-1))
            c["stx"](c["isel"] + fslot, real)
    else:
        lslot = (i64(tok) * i64(lstride) + i64(j * k + pos)) * 8
        # A short survivor list feeds another radix round. A zero
        # filler would outrank a real negative score in the next merge.
        c["stx"](cur + lslot, fx.Vector.from_elements([(ii >= 0).select(bits, I32(-0x800000)), col], I32))


@ASTRewriter.transform
def select_plan(c, lev, mode):
    """A selection pass's task scan (every CTA alike: the step's bounds only) -> (inc0, inc1, nt, seg); its per-row
    counts, bounds, slots and inputs in LDS (TK.O_CNT / O_RBD). seg: the level-0 lists' input (the producer's block tree:
    SEGB; the row tree: SEGS when the step's lists take one round of the CTAs, else the least that keeps its rounds --
    their tasks as small as they go, >= SEGMIN: the build's levels)."""
    t = c["t"]
    k = KBLK if mode == MODE_BLK else KSEL
    TR = c["TR"]
    ocnt = c["sm"] + TK.O_CNT
    tc = fx.min(t, I32(TR - 1))
    bdt = hx.gload(c["ibound"] + i64(tc) * 4, I32)
    qt = hx.gload(c["ibat"] + i64(tc) * 4, I32)
    nnt = TK._n_of_rt(c, I32(mode), tc, bdt)
    orb = c["sm"] + TK.O_RBD
    gpu.barrier()
    if t < TR:
        hx.lstore(orb + t * 4, bdt)
        hx.lstore(orb + (64 + t) * 4, qt)
        hx.lstore(orb + (128 + t) * 4, nnt)
    seg = I32(SEGB)
    if fx.const_expr(mode != MODE_BLK):
        gpu.barrier()
        l = t % 32
        a0 = (l < TR).select(fx.max(hx.lload(orb + (128 + l) * 4, I32), I32(0)), I32(0))
        a1 = I32(0)
        if fx.const_expr(TR > 32):
            a1 = (l + 32 < TR).select(fx.max(hx.lload(orb + (160 + l) * 4, I32), I32(0)), I32(0))
        nsum = _wred(a0 + a1, lambda x_, y_: x_ + y_)
        s0 = _wred(IP.cdiv(a0, I32(SEGS)) + IP.cdiv(a1, I32(SEGS)), lambda x_, y_: x_ + y_)
        rounds = IP.cdiv(s0, I32(CTAS))
        den = fx.max(rounds * CTAS - TR, I32(1))
        sg = IP.cdiv(IP.cdiv(nsum, den), I32(512)) * 512
        seg = (s0 <= I32(CTAS)).select(I32(SEGS), fx.min(fx.max(sg, I32(SEGMIN)), I32(SEGS)))
    myc = _p_list_count_rt(nnt, I32(lev), seg // k, seg)
    if t < TR:
        hx.lstore(ocnt + t * 4, myc)
    gpu.barrier()
    inc0, inc1, nt = _lane_scan2(c, ocnt, TR)
    return inc0, inc1, nt, seg

@ASTRewriter.transform
def stage_select(c, lev, nlev, mode, plan=None):
    """Level lev (python) of an nlev-level selection tree, mode (python): topk.stage_select_any with the build's row
    capacity ``T`` and no attention row ids. plan: select_plan's (computed before the pass's handoff)."""
    t, b = c["t"], c["b"]
    TT = c["T"]
    isblk = mode == MODE_BLK
    prof_here = c.get("pm") is not None and lev == PROF_LEV and not isblk
    k = KBLK if isblk else KSEL
    inc0, inc1, nt, seg = plan
    fan = seg // k
    vals = c["ibmax"] if isblk else c["ilog"]
    vstride = (c["ilw"] // 8) if isblk else c["ilw"]
    TR = c["TR"]
    orb = c["sm"] + TK.O_RBD
    lstride = IP.cdiv(vstride, SEGB if isblk else SEGMIN) * k   # a row's lists (static: the least segment's)
    stage_select_tasks(c, lev, nlev, mode, inc0, inc1, nt, prof_here, k, fan, vals, vstride, TT, orb, lstride, seg)


@ASTRewriter.transform
def stage_select_tasks(c, lev, nlev, mode, inc0, inc1, nt, prof_here, k, fan, vals, vstride, TT, orb, lstride, seg):
    t, b = c["t"], c["b"]
    TR = c["TR"]
    rstride = vstride * 2 if mode == MODE_BLK else vstride   # ibmax rows: [block maxima | floor groups]
    for i in range(b, nt, CTAS):
        p0 = inc0 <= i
        p1 = inc1 <= i
        tok = fx.min(TK._popc(TK._ballot(p0)) + TK._popc(TK._ballot(p1)), I32(TR - 1))
        j = i - TK.wave_max(fx.max(p0.select(inc0, I32(0)), p1.select(inc1, I32(0))))
        nn = hx.lload(orb + (128 + tok) * 4, I32)
        n = _p_list_inputs_rt(nn, I32(lev), j, I32(k), fan, seg)
        final = (I32(lev) == I32(nlev - 1)) | (_p_lists_rt(nn, I32(lev), fan, seg) <= 1)
        # the producer's block tree in its own region past the row tree's: a CU that read the row tree's lists (plain
        # loads, kept in its L0 past a handoff) never reads those addresses again in the launch
        base = c["lvl"]
        if fx.const_expr(mode == MODE_BLK):
            base = base + i64(nlev * (TT + 1)) * i64(IP.cdiv(c["ilw"], SEGMIN) * KSEL) * 8
        prev = base + i64(max(lev - 1, 0) * (TT + 1)) * i64(lstride) * 8
        cur = base + i64(lev * (TT + 1)) * i64(lstride) * 8
        row = vals + i64(tok) * i64(rstride) * 4 + i64(j * seg) * 4
        pbase = prev + (i64(tok) * i64(lstride) + i64(j * fan * k)) * 8

        def load(qd, ii):
            if fx.const_expr(lev == 0):
                v4 = hx.gload(row + i64(ii) * 4, I32, 4)
                return [v4[e] for e in range(4)]
            v8 = hx.gload(pbase + i64(ii) * 8, I32, 8)
            return [v8[2 * e] for e in range(4)]

        def emit(pos, bits, ii):
            _emit(c, mode, I32(lev), final, tok, j, I32(k), lstride, cur, pbase, pos, bits, ii, seg)

        if (nn <= I32(k)) & (I32(lev) == 0):
            # All valid positions win in input order, including a short
            # producer's candidate blocks. Test the entire row, not its tail.
            for slot in range_constexpr(k // THREADS_):
                ix = t + slot * THREADS_
                emit(ix, I32(0), (ix < nn).select(ix, I32(-1)))
            gpu.barrier()
        else:
            fl = I32(0)
            if fx.const_expr(c["floor"] and mode != MODE_BLK):
                if (nn >= FLOOR_MIN) & (c["ilw"] // 8 >= KSEL):
                    fl = row_floor(c, tok, nn)
            lds_topk(n, I32(k), load, emit, c["sm"], t, c["pm"] if prof_here else None, fl, BOUND and mode != MODE_BLK,
                     _seg_of(mode) // THREADS_)


def lvl_bytes(T, ilw, levels):
    """The selection trees' list buffer: levels x (T + 1) rows of the row tree's lists, then as many of the producer's
    block tree's (``stage_select``: apart, never one address read stale)."""
    w = IP.cdiv(ilw, SEGMIN) * KSEL + IP.cdiv(ilw // 8, SEGB) * KBLK
    return levels * (T + 1) * w * 8


# ------------------------------------------------------------------------------------------------ the launch
SCORE_LDS = O_PF + SCORE_RB * IP.SUB * 256 * 8
O_WHIST = (max(SCORE_LDS, TK.LDS_BYTES2) + 15) // 16 * 16   # lds_topk's per-wave histograms (3 sets)
O_SST = O_WHIST + 3 * TK.WAVES * TK.HIST_WORDS * 4   # score_chunk_out's wave slots (and row_floor's)
O_QST = O_SST + TK.WAVES * IP.CHUNK * 4   # stage_score3's staged rows (the scores only: the selection's below reuse it)
O_BGM = O_QST                              # lds_topk's bound: group maxima [THREADS * PER_THREAD / 8]
BPASS = int(_os.environ.get("ATOM_GFX1250_IX_BPASS", "2"))   # the bound's radix passes
BMIN = int(_os.environ.get("ATOM_GFX1250_IX_BMIN", "8192"))   # the bound: lists of >= BMIN keys
BCAP = int(_os.environ.get("ATOM_GFX1250_IX_BCAP", "4096"))                                # its compacted list's capacity
O_BCK = O_BGM + SEGS // 8 * 4
O_BCI = O_BCK + (BCAP + 32) * 4
O_KEYS2 = O_BCI + (BCAP + 32) * 4             # lds_topk's keys past 8192 a list (SEGS)
SMEM_USED = max(O_KEYS2 + (SEGS * 4 if SEGS > TK.LDS_KEYS else 0), O_QST + QST_MAX * QST_ROW)
assert SMEM_USED <= 200 * 1024, SMEM_USED   # measured: past ~208 KB a launch computes wrong
# one CTA a CU (320 KB LDS a CU): a launch whose CTAs a CU may pair up (53 KB, 194 VGPRs: two fit) runs on whichever
# CUs the dispatcher packs them onto -- measured 2x slower launch to launch. More than half the CU's LDS keeps each
# CTA on its own CU.
SMEM = max(SMEM_USED, 164 * 1024)
ARGS = ("qr8 qrs hid iqw iqws iww rpos rcos rsin iq iwp q4 qs4 iwo iplane iscale btab ibat ibound ilog isel icand ibmax "
        "lvl cnt homes").split()
IARGS = ("bstride", "irpp", "ilw", "irows")
HANDOFFS = 3 + 2 * IP.NLMAX   # counters a launch (4 B each)


TIMEOUT_OFF = 128             # the poll-timeout counter + its last site (bytes; past the HANDOFFS counters)
PROF_OFF = 256                # profiling stamps past the handoff counters (bytes)
PROF_BYTES = PROF_OFF + CTAS * 32 * 8



@ASTRewriter.transform
def handoff_fenced(cnt, t):
    """hx.handoff for plain stores: every wave's stores done, then thread 0's agent release / acquire around the count
    (the release writes the CU's dirty lines back, the acquire drops its stale ones)."""
    hx.wait_storecnt0()
    gpu.barrier()
    if t == 0:
        hx.fence_release("agent")
        hx.atomic_add(cnt, 1)
        hx.wait_count(cnt, 256, 5)
        hx.fence_acquire("agent")
    gpu.barrier()

def build(TR, kind, levels, wscale=1.0 / 64.0, sources="", stop=0, prof=False, kshare=True, sub=0, score=5, preproject=False):
    """The indexer launch for a TR-row width (TR <= MAX_TR, a multiple of 16), a layer kind (KINDS) and an
    ``levels``-level selection tree. ``sources``: the kernel sources' digest (part of the JIT key)."""
    assert kind in KINDS and 0 < TR <= MAX_TR and TR % 16 == 0 and 1 <= levels <= IP.NLMAX
    # stop (profiling): 1 after the projection, 2 after the quant, 3 after the scores, 3 + p after select pass p
    keyed = (("TR", TR), ("kind", kind), ("levels", levels), ("wscale", wscale), ("sources", sources), ("stop", stop),
             ("prof", prof), ("kshare", kshare), ("sub", sub), ("score", score), ("preproject", preproject))
    isrx, iprod = kind == "rx", kind == "prod"
    passes = ([(lv, MODE_RX) for lv in range(1 if SEGS >= NCAND * 8 else levels)] if isrx else [(lv, MODE_SEL) for lv in range(levels)]) + (
        [(lv, MODE_BLK) for lv in range(levels)] if iprod else [])

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def body(qr8: Int64, qrs: Int64, hid: Int64, iqw: Int64, iqws: Int64, iww: Int64, rpos: Int64, rcos: Int64,
             rsin: Int64, iq: Int64, iwp: Int64, q4: Int64, qs4: Int64, iwo: Int64, iplane: Int64, iscale: Int64,
             btab: Int64, ibat: Int64, ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ibmax: Int64, lvl: Int64,
             cnt: Int64, homes: Int64, bstride: Int32, irpp: Int32, ilw: Int32, irows: Int32):
        t = hx.opaque_v(fx.thread_idx.x)
        b = hx.opaque_s(fx.block_idx.x)
        c = dict(t=t, b=b, w=t // 32, l=t % 32, sm=hx.lds_base(), TR=TR, T=TR, MT=TR // 16, stx=hx.stx_dev,
                 wscale=wscale, qr8=qr8, qrs=qrs, hid=hid, iqw=iqw, iqws=iqws, iww=iww, rpos=rpos, rcos=rcos,
                 rsin=rsin, iq=iq, iwp=iwp, q4=q4, qs4=qs4, iwo=iwo, iplane=iplane, iscale=iscale, btab=btab,
                 ibat=ibat, ibound=ibound, ilog=ilog, isel=isel, icand=icand, ibmax=ibmax, lvl=lvl, homes=homes, cnt=cnt,
                 bstride=bstride, irpp=irpp, ilw=ilw, irows=irows, kshare=kshare, sub=sub, score=score, floor=FLOOR and kind != "rx")
        def mark(i):   # profiling: CTA b's clock at stamp i -> cnt + PROF_OFF + (b * 32 + i) * 8
            if fx.const_expr(prof):
                if t == 0:
                    hx.gstore(cnt + i64(PROF_OFF) + (i64(b) * 32 + i64(i)) * 8, hx.clock())

        # a handoff poll that gives up (a CTA not resident for ~2 s) counts at cnt + TIMEOUT_OFF: the host can tell a
        # launch that computed on stale data (never zeroed by the step: cumulative)
        hx.timeout_counter(cnt + i64(TIMEOUT_OFF))
        c["pm"] = mark if prof else None
        mark(0)
        # self-resetting counters (a launch may follow its own layer's in the stream: the bench's repeated layers):
        # CTA 0 zeroes counters 1.. before it counts handoff 0 (every other CTA reaches them only past that), and
        # counter 0 once handoff 1 is passed (every CTA is past handoff 0 then)
        if (b == 0) & (t >= 1) & (t < HANDOFFS):
            hx.stx_dev(cnt + i64(t) * 4, I32(0))
        if fx.const_expr(c["floor"]):   # the floor's group maxima start at 0 (published by handoffs 0 and 1)
            gi = b * THREADS + t
            if (gi < TR * KSEL) & (ilw // 8 >= KSEL):
                hx.stx_dev(gmax_addr(c, gi // KSEL, gi % KSEL), I32(0))
        if fx.const_expr(score in (6, 7) and not isrx):
            if (b == 0) & (t < 2):
                hx.stx_dev(cnt + i64(64) + i64(t) * 4, I32(0))
        if fx.const_expr(not preproject):
            stage_iq(c)
            stage_iw(c)
        mark(1)
        if fx.const_expr(stop != 1):
            hx.handoff(cnt, t, True)
            mark(2)
            if fx.const_expr(score in (6, 7) and not isrx):
                if t == 0:
                    side = (hx.xcc_id() >> 2) & 1
                    rank = hx.atomic_add(cnt + i64(64) + i64(side) * 4, 1)
                    hx.lstore(c["sm"], rank * 2 + side)
            if fx.const_expr(not preproject):
                stage_iq4(c)
            mark(3)
            if fx.const_expr(stop != 2):
                hx.handoff(cnt + i64(4), t, True)
                if (b == 0) & (t == 0):
                    hx.stx_dev(cnt, I32(0))
                mark(4)
                if fx.const_expr(score >= 3):
                    stage_score3(c, isrx, iprod)
                elif fx.const_expr(score == 2):
                    stage_score2(c, isrx, iprod)
                else:
                    stage_score(c, isrx, iprod)
                mark(5)
                if fx.const_expr(stop != 3):
                    # a pass without tasks (every CTA counts them alike) skips its handoff with it
                    for pi in range_constexpr(len(passes) if stop == 0 else min(len(passes), stop - 3)):
                        lv, mode = passes[pi]
                        plan = select_plan(c, lv, mode)
                        if plan[2] > I32(0):
                            if fx.const_expr(PLAIN_SCORES and pi == 0):
                                handoff_fenced(cnt + i64(8 + 4 * pi), t)
                            else:
                                hx.handoff(cnt + i64(8 + 4 * pi), t, True)
                            mark(6 + 2 * pi)
                            stage_select(c, lv, levels, mode, plan)
                        mark(7 + 2 * pi)
        hx.timeout_counter(None)
        _ = keyed

    @flyc.jit
    def launch(qr8: Int64, qrs: Int64, hid: Int64, iqw: Int64, iqws: Int64, iww: Int64, rpos: Int64, rcos: Int64,
               rsin: Int64, iq: Int64, iwp: Int64, q4: Int64, qs4: Int64, iwo: Int64, iplane: Int64, iscale: Int64,
               btab: Int64, ibat: Int64, ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ibmax: Int64,
               lvl: Int64, cnt: Int64, homes: Int64, bstride: Int32, irpp: Int32, ilw: Int32, irows: Int32,
               stream: fx.Stream = fx.Stream(None)):
        _ = keyed
        body(qr8, qrs, hid, iqw, iqws, iww, rpos, rcos, rsin, iq, iwp, q4, qs4, iwo, iplane, iscale, btab, ibat,
             ibound, ilog, isel, icand, ibmax, lvl, cnt, homes, bstride, irpp, ilw, irows).launch(
            grid=(CTAS,), block=(THREADS,), smem=SMEM, stream=stream)

    return launch
