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
MODE_SEL, MODE_RX, MODE_BLK = TK.MODE_SEL, TK.MODE_RX, TK.MODE_BLK
FLT_MAX = 3.4028234663852886e38
QNAN = 0x7FC00000
MAX_TR = 64                        # the lane-scan task maps (rows lane and lane + 32)
KINDS = ("full", "prod", "rx")


def i64(x):
    return fx.Int64(x)


def levels_for(ilw):
    """Selection-tree levels a row of ``ilw`` index rows needs (FULL fan 16, producer blocks fan 4)."""
    for lev in range(1, IP.NLMAX + 1):
        if SEG * (SEG // KSEL) ** (lev - 1) >= ilw and SEG * (SEG // KBLK) ** (lev - 1) * 8 >= ilw:
            return lev
    raise ValueError(f"{ilw} index rows a row need more than {IP.NLMAX} selection levels")


def fma(a, b, c):
    return F32(hx.intrin(F32.ir_type, "llvm.fma.f32", [a, b, c]))


def max_num(a, b):
    return F32(hx.intrin(F32.ir_type, "llvm.maxnum.f32", [a, b]))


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
O_SCNT = 0                       # per-row chunk counts [64]
O_SRB = O_SCNT + 64 * 4          # per-row context, bound and batch slot [64] each
SCORE_RB = 4                     # tasks a batch
O_PF = O_SRB + 3 * 64 * 4        # a batch's key rows [RB][SUB][256] int64


@ASTRewriter.transform
def stage_score(c, isrx, iprod):
    """(see the module doc) isrx / iprod: python (one build a layer kind)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    TR = c["TR"]
    SUB_ = IP.score_sub(TR, CTAS)
    TCOLS_ = SUB_ * CHUNK
    ocnt = sm + O_SCNT
    tc = fx.min(t, I32(TR - 1))
    bdt = hx.gload(c["ibound"] + i64(tc) * 4, I32)
    cxt = fx.max(bdt, I32(0))
    if fx.const_expr(isrx):
        cxt = TK.rx_context(c, tc, bdt)
    qt = hx.gload(c["ibat"] + i64(tc) * 4, I32)
    osr = sm + O_SRB
    if t < TR:
        hx.lstore(ocnt + t * 4, IP.score_tasks(cxt, TCOLS_))
        hx.lstore(osr + t * 4, cxt)
        hx.lstore(osr + (64 + t) * 4, bdt)
        hx.lstore(osr + (128 + t) * 4, qt)
    gpu.barrier()
    ln = hx.fresh(t) % 32
    c0 = hx.lload(ocnt + fx.min(ln, I32(TR - 1)) * 4, I32)
    c1 = hx.lload(ocnt + fx.min(ln + 32, I32(TR - 1)) * 4, I32)
    c0 = (ln < TR).select(c0, I32(0))
    c1 = (ln + 32 < TR).select(c1, I32(0))
    inc0 = TK.wave_incl_scan(c0, ln)
    tot0 = hx.lane_gather(inc0, I32(31))
    inc1 = TK.wave_incl_scan(c1, ln) + tot0
    nt = hx.lane_gather(inc1, I32(31))
    RB = SCORE_RB
    n_ = l % 16
    g_ = l // 16

    def tmap(ii):
        p0 = inc0 <= ii
        p1 = inc1 <= ii
        r = fx.min(TK._popc(TK._ballot(p0)) + TK._popc(TK._ballot(p1)), I32(TR - 1))
        ch = ii - TK.wave_max(fx.max(p0.select(inc0, I32(0)), p1.select(inc1, I32(0))))
        return r, ch, hx.lload(osr + r * 4, I32), hx.lload(osr + (64 + r) * 4, I32), fx.max(hx.lload(osr + (128 + r) * 4, I32), I32(0))

    nme = fx.max((nt - b + (CTAS - 1)) // CTAS, I32(0))
    for gb in range((nme + (RB - 1)) // RB):
        base_i = b + gb * (RB * CTAS)
        pcols = []
        qs = []
        bds = []
        rr = []
        for k in range_constexpr(RB):
            r0_, ch0, cx0, bd0, q0 = tmap(fx.min(base_i + k * CTAS, nt - 1))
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
            r, ch, cx, bd, q = tmap(fx.min(ik, nt - 1))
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
                        c["stx"](c["ibmax"] + i64(r * (c["ilw"] // 8) + bk) * 4, m)
        gpu.barrier()


# ------------------------------------------------------------------------------------------------ selection
@ASTRewriter.transform
def _emit(c, mode, lev, final, tok, j, k, lstride, cur, pbase, pos, bits, ii):
    """lds_topk's emit: a final list -> icand (blk) or isel (sel, rx: lifted through icand); else the level's list."""
    TT = c["T"]
    cl = hx.gload((lev == 0).select(c["lvl"], pbase + i64(fx.max(ii, I32(0))) * 8 + 4), I32)
    col = (lev == 0).select(j * SEG + ii, cl)
    col = (ii >= 0).select(col, I32(-1))
    cc = fx.max(col, I32(0))
    fslot = i64(final.select(tok, I32(TT)) * k + pos) * 4
    if fx.const_expr(mode == MODE_BLK):
        c["stx"](c["icand"] + fslot, col)
    else:
        real = col
        if fx.const_expr(mode == MODE_RX):
            blk = hx.gload(c["icand"] + i64(tok * NCAND + fx.min(cc // 8, I32(NCAND - 1))) * 4, I32)
            real = (col >= 0).select(fx.max(blk, I32(0)) * 8 + cc % 8, I32(-1))
        c["stx"](c["isel"] + fslot, real)
    if final.select(I32(0), I32(1)) != I32(0):
        lslot = (i64(tok) * i64(lstride) + i64(j * k + pos)) * 8
        c["stx"](cur + lslot, fx.Vector.from_elements([(ii >= 0).select(bits, I32(0)), col], I32))


@ASTRewriter.transform
def stage_select(c, lev, nlev, mode):
    """Level lev (python) of an nlev-level selection tree, mode (python): topk.stage_select_any with the build's row
    capacity ``T`` and no attention row ids."""
    t, b = c["t"], c["b"]
    TT = c["T"]
    isblk = mode == MODE_BLK
    k = KBLK if isblk else KSEL
    fan = SEG // k
    vals = c["ibmax"] if isblk else c["ilog"]
    vstride = (c["ilw"] // 8) if isblk else c["ilw"]
    TR = c["TR"]
    ocnt = c["sm"] + TK.O_CNT
    tc = fx.min(t, I32(TR - 1))
    bdt = hx.gload(c["ibound"] + i64(tc) * 4, I32)
    qt = hx.gload(c["ibat"] + i64(tc) * 4, I32)
    nnt = TK._n_of_rt(c, I32(mode), tc, bdt)
    myc = IP.list_count_rt(nnt, I32(lev), I32(fan))
    orb = c["sm"] + TK.O_RBD
    if t < TR:
        hx.lstore(ocnt + t * 4, myc)
        hx.lstore(orb + t * 4, bdt)
        hx.lstore(orb + (64 + t) * 4, qt)
        hx.lstore(orb + (128 + t) * 4, nnt)
    gpu.barrier()
    ln = hx.fresh(t) % 32
    c0 = hx.lload(ocnt + fx.min(ln, I32(TR - 1)) * 4, I32)
    c1 = hx.lload(ocnt + fx.min(ln + 32, I32(TR - 1)) * 4, I32)
    c0 = (ln < TR).select(c0, I32(0))
    c1 = (ln + 32 < TR).select(c1, I32(0))
    inc0 = TK.wave_incl_scan(c0, ln)
    tot0 = hx.lane_gather(inc0, I32(31))
    inc1 = TK.wave_incl_scan(c1, ln) + tot0
    nt = hx.lane_gather(inc1, I32(31))
    lstride = IP.cdiv(vstride, SEG) * k
    for i in range(b, nt, CTAS):
        p0 = inc0 <= i
        p1 = inc1 <= i
        tok = fx.min(TK._popc(TK._ballot(p0)) + TK._popc(TK._ballot(p1)), I32(TR - 1))
        j = i - TK.wave_max(fx.max(p0.select(inc0, I32(0)), p1.select(inc1, I32(0))))
        nn = hx.lload(orb + (128 + tok) * 4, I32)
        n = IP.list_inputs_rt(nn, I32(lev), j, I32(k), I32(fan))
        final = (I32(lev) == I32(nlev - 1)) | (IP.lists_rt(nn, I32(lev), I32(fan)) <= 1)
        # the producer's block tree in its own region past the row tree's: a CU that read the row tree's lists (plain
        # loads, kept in its L0 past a handoff) never reads those addresses again in the launch
        base = c["lvl"]
        if fx.const_expr(isblk):
            base = base + i64(nlev * (TT + 1)) * i64(IP.cdiv(c["ilw"], SEG) * KSEL) * 8
        prev = base + i64(max(lev - 1, 0) * (TT + 1)) * i64(lstride) * 8
        cur = base + i64(lev * (TT + 1)) * i64(lstride) * 8
        row = vals + i64(tok) * i64(vstride) * 4 + i64(j * SEG) * 4
        pbase = prev + (i64(tok) * i64(lstride) + i64(j * fan * k)) * 8

        def load(qd, ii):
            if fx.const_expr(lev == 0):
                v4 = hx.gload(row + i64(ii) * 4, I32, 4)
                return [v4[e] for e in range(4)]
            v8 = hx.gload(pbase + i64(ii) * 8, I32, 8)
            return [v8[2 * e] for e in range(4)]

        def emit(pos, bits, ii):
            _emit(c, mode, I32(lev), final, tok, j, I32(k), lstride, cur, pbase, pos, bits, ii)

        TK.lds_topk(n, I32(k), load, emit, c["sm"], t)


def lvl_bytes(T, ilw, levels):
    """The selection trees' list buffer: levels x (T + 1) rows of the row tree's lists, then as many of the producer's
    block tree's (``stage_select``: apart, never one address read stale)."""
    w = IP.cdiv(ilw, SEG) * KSEL + IP.cdiv(ilw // 8, SEG) * KBLK
    return levels * (T + 1) * w * 8


# ------------------------------------------------------------------------------------------------ the launch
SCORE_LDS = O_PF + SCORE_RB * IP.SUB * 256 * 8
SMEM = max(SCORE_LDS, TK.LDS_BYTES2)
ARGS = ("qr8 qrs hid iqw iqws iww rpos rcos rsin iq iwp q4 qs4 iwo iplane iscale btab ibat ibound ilog isel icand ibmax "
        "lvl cnt").split()
IARGS = ("bstride", "irpp", "ilw", "irows")
HANDOFFS = 3 + 2 * IP.NLMAX   # counters a launch (4 B each)


def build(TR, kind, levels, wscale=1.0 / 64.0, sources=""):
    """The indexer launch for a TR-row width (TR <= MAX_TR, a multiple of 16), a layer kind (KINDS) and an
    ``levels``-level selection tree. ``sources``: the kernel sources' digest (part of the JIT key)."""
    assert kind in KINDS and 0 < TR <= MAX_TR and TR % 16 == 0 and 1 <= levels <= IP.NLMAX
    keyed = (("TR", TR), ("kind", kind), ("levels", levels), ("wscale", wscale), ("sources", sources))
    isrx, iprod = kind == "rx", kind == "prod"
    passes = ([(lv, MODE_RX) for lv in range(levels)] if isrx else [(lv, MODE_SEL) for lv in range(levels)]) + (
        [(lv, MODE_BLK) for lv in range(levels)] if iprod else [])

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def body(qr8: Int64, qrs: Int64, hid: Int64, iqw: Int64, iqws: Int64, iww: Int64, rpos: Int64, rcos: Int64,
             rsin: Int64, iq: Int64, iwp: Int64, q4: Int64, qs4: Int64, iwo: Int64, iplane: Int64, iscale: Int64,
             btab: Int64, ibat: Int64, ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ibmax: Int64, lvl: Int64,
             cnt: Int64, bstride: Int32, irpp: Int32, ilw: Int32, irows: Int32):
        t = hx.opaque_v(fx.thread_idx.x)
        b = hx.opaque_s(fx.block_idx.x)
        c = dict(t=t, b=b, w=t // 32, l=t % 32, sm=hx.lds_base(), TR=TR, T=TR, MT=TR // 16, stx=hx.stx_dev,
                 wscale=wscale, qr8=qr8, qrs=qrs, hid=hid, iqw=iqw, iqws=iqws, iww=iww, rpos=rpos, rcos=rcos,
                 rsin=rsin, iq=iq, iwp=iwp, q4=q4, qs4=qs4, iwo=iwo, iplane=iplane, iscale=iscale, btab=btab,
                 ibat=ibat, ibound=ibound, ilog=ilog, isel=isel, icand=icand, ibmax=ibmax, lvl=lvl,
                 bstride=bstride, irpp=irpp, ilw=ilw, irows=irows)
        stage_iq(c)
        stage_iw(c)
        hx.handoff(cnt, t, True)
        stage_iq4(c)
        hx.handoff(cnt + i64(4), t, True)
        stage_score(c, isrx, iprod)
        hx.handoff(cnt + i64(8), t, True)
        for pi in range_constexpr(len(passes)):
            lv, mode = passes[pi]
            stage_select(c, lv, levels, mode)
            if fx.const_expr(pi + 1 < len(passes)):
                hx.handoff(cnt + i64(12 + 4 * pi), t, True)
        _ = keyed

    @flyc.jit
    def launch(qr8: Int64, qrs: Int64, hid: Int64, iqw: Int64, iqws: Int64, iww: Int64, rpos: Int64, rcos: Int64,
               rsin: Int64, iq: Int64, iwp: Int64, q4: Int64, qs4: Int64, iwo: Int64, iplane: Int64, iscale: Int64,
               btab: Int64, ibat: Int64, ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ibmax: Int64,
               lvl: Int64, cnt: Int64, bstride: Int32, irpp: Int32, ilw: Int32, irows: Int32,
               stream: fx.Stream = fx.Stream(None)):
        _ = keyed
        body(qr8, qrs, hid, iqw, iqws, iww, rpos, rcos, rsin, iq, iwp, q4, qs4, iwo, iplane, iscale, btab, ibat,
             ibound, ilog, isel, icand, ibmax, lvl, cnt, bstride, irpp, ilw, irows).launch(
            grid=(CTAS,), block=(THREADS,), smem=SMEM, stream=stream)

    return launch
