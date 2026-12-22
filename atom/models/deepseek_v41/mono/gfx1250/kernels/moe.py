# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The routed MoE as device functions in the attention style: two device-wide phases over all 256 CTAs (faster than one
16-CTA cluster an expert).

  union  every CTA builds the step's expert union and each expert's pick list (LDS atomics for the slots, then a
         16-wide sorting network per expert so every CTA gets the same slot order); experts with > 16 picks get overflow
         chunks; the shared expert joins as ceil(rows / 16) pseudo-experts (last in the union).
  UG     routed work unit = (expert, 32-col group g of 18) = 4 tiles (8 gate + 8 up rows each, one MXFP8 block of MID) over
         the full K = 5120 (40 steps of 128), one wave, FP4 x MXFP8 WMMA, register rings in fixed slots. The FP8 shared
         expert's units run on the last (dedicated) CTAs, K split over the 8 waves. The wave finishes SwiGLU (clamp 10),
         bf16, MXFP8 (code_ceil) of its block and writes fp8 + code to MID scratch.
  --     device-wide handoff (MID scratch)
  DN     work unit = (expert, 16-col output tile of 320): 5 K steps (K 576 padded to 640); the CTA stages the MID of its
         (<= 3) experts in LDS; route weight applied; per (row, pick) fp32 partial to global. The shared expert's down:
         on the dedicated CTAs (< 3 token chunks) or on all CTAs after the routed down (>= 3).

Routed expert weights: the production tensors as loaded (MXFP4, aiter shuffle_weight (16, 16): [E][N/16][K/32][2][16 rows]
[16 B]; w13 rows gate / up interleaved (GUGU), its N = 2 x 768 (576 padded); w2 K = 768 padded; E8M0 scales n32k4:
[E][N/32][K/128][32 rows][4 codes]). An A operand (16 rows x 128 K, unit (tile t, K step k)) is two 512-byte blocks and
32 x 4 codes (``lda``). The shared expert: FP8 E4M3 (32x32-block E8M0 scales) in its own plane c["shplane"] (UNIT8-byte
units: 18 UG work units x 160, then 320 DN tiles x 5).

`c` keys: t b w l sm (traced); pointers (Int64): w13 s13 w2 s2 shplane x8 xs ids wts out mid8 midc shcnt; python ints: NP (picks
used = rows x 6), nexp_max. Exchange stores are device-scope (hx.stx_dev, the fence-free handoff).
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr, rocdl

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels import moe_plan as MP
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import q8words, bf, e8m0_of, handoff, inv_pow2, rsq

H, I, TOPK, NE, CTAS = D.HID, D.MOE_I, D.TOPK, D.EXPERTS, D.CTAS
UGU, NUG, DNU, NDN = 160, I // 32, D.MOE_IPAD // 128, H // 16   # UG groups (32 cols) a rank, the down's K units (128, padded), its 16-col output tiles
assert I % 32 == 0 and D.MOE_IPAD % 128 == 0 and H % 16 == 0
KCODES = 4 * DNU   # e8m0 codes a MID row (a 32-col block each; the blocks past NUG: the K pad)
SHW = I // 2   # bf16-pair words a row of the shared act (4 a 16-row tile: 4 SHT)
# the production routed-expert tensors (bytes): a 16-row tile, a 32-row scale super-row, an expert
IP = D.MOE_IPAD                             # I = 576 padded, as the production MoE stores its experts
W13_TS, W13_KC, W13_E, S13_E = 16 * H // 2, H // 128 * 128, 2 * IP * H // 2, 2 * IP * H // 32
W2_TS, W2_KC, W2_E, S2_E = 16 * IP // 2, IP // 128 * 128, H * IP // 2, H * IP // 32
MAXTOK, MROW, CROW, KMID = 16, IP, 32, IP   # (the down's K, padded: a MID row's fp8 bytes)
assert KCODES <= CROW
DUG = 16                                   # A units in flight (UG)
MSLOT = 3                                  # experts a CTA stages for the down
F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
# LDS layout (bytes)
NOV = 16                                   # overflow chunks (virtual experts V_OV0..): <= 2 a routed expert (<= 48 picks)
V_OV0 = NE + 4
NEX = NE + 4 + NOV                         # + the shared expert as <= 3 pseudo-experts of <= 16 tokens (ids NE..), + overflow chunks
O_CNT = 0                                  # int[NEX]
O_PID = O_CNT + NEX * 4                    # int[288]
O_LST = O_PID + 288 * 4                    # int[NEX][16]
O_UNI = O_LST + NEX * MAXTOK * 4           # int[NEX]
O_NUNI = O_UNI + NEX * 4                   # int
O_MQ = O_NUNI + 16                         # fp8 [MSLOT][16][KMID]
O_MQS = O_MQ + MSLOT * MAXTOK * KMID       # int [MSLOT][16][5] (4 codes a K step)
O_WTS = O_MQS + MSLOT * MAXTOK * DNU * 4     # f32 [288 + 48] route weights (then 1.0 for the shared pseudo-picks) (LDS: a global load in the down loop would
                                           # wait, by the in-order loadcnt, for the prefetched weights)
O_VEXP = O_WTS + (288 + 48) * 4           # int[NOV]: an overflow chunk's routed expert
O_VBASE = O_VEXP + 16 * 4                  # int[NE]: the expert's first overflow chunk
O_CNT2 = O_VBASE + NE * 4                  # int[NE]: overflow pick counters
O_OVP = O_CNT2 + NE * 4                    # int[288]: the picks past 16
O_OVN = O_OVP + 288 * 4                    # int: their count
O_RED8 = O_OVN + 16                       # f32 [8 waves][4 tiles][8][32 lanes]: the FP8 shared UG unit's K-split partials
MOE_LDS = O_RED8 + 8 * 4 * 8 * 32 * 4

UNIT8 = 2176
SHARED_SLOT = 95
WIDE_NCH = MP.WIDE_NCH   # the wide schedule (moe_plan): the shared expert's UG early in the front's idle CTAs, its MID
                         # in the fixed last slots SHS0..
SHS0 = NE - WIDE_NCH                       # the shared MID slots (routed union entries < 288 + 16 overflow chunks < SHS0)


sh_early, sh8_upc, sh8_dnov = MP.sh_early, MP.sh8_upc, MP.sh8_dnov


def pslot(e, sm):
    """routed expert of (virtual) expert id e (the shared pseudo-experts -> SHARED_SLOT, an overflow chunk -> its expert)."""
    r = (e >= NE).select(I32(SHARED_SLOT), e)
    ov = hx.lload(sm + O_VEXP + fx.max(e - V_OV0, I32(0)) * 4, I32)
    return (e >= V_OV0).select(ov, r)


def prow(pk, NP, topk):
    """token row of a pick (routed: pk // 6; shared pseudo-pick: pk - NP)."""
    return (pk >= NP).select(pk - NP, pk // topk)


def _stx(addr, val):
    hx.stx_dev(addr, val)


def i64(x):
    return fx.Int64(x)


def ufl(x):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.readfirstlane.i32", [I32(x)]))


def ballot(p):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.ballot.i32", [p]))


def mbcnt(m):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.mbcnt.lo", [m, I32(0)]))


def popc(m):
    return I32(hx.intrin(hx.i32(), "llvm.ctpop.i32", [m]))


def latomic_add(off, val):
    return I32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, hx.lptr(off), hx._v(I32(val)), llvm.AtomicOrdering.monotonic,
                                syncscope="workgroup", alignment=4).result)


def sched_barrier():
    """__builtin_amdgcn_sched_barrier(0): the machine scheduler moves nothing across (keeps the register-ring loads
    issued where they are written; otherwise it sinks them next to their use and only ~1 unit stays in flight)."""
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])


def wmma_fp4(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, a, 0, b, 0, c, 0, 0, sa, 0, 0, sb): A FP4 (8 dwords used of
    16), B FP8."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(hx.vty(8, F32.ir_type), hx._v(a), hx._v(b), hx._v(c), hx._v(I32(sa)),
                                              hx._v(I32(sb)), fmtA=4, fmtB=0)
    return fx.Vector(r, (8,), F32)


def wmma_fp8(a, sa, b, sb, c):
    """the scaled WMMA with A FP8 (all 16 dwords), B FP8."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(hx.vty(8, F32.ir_type), hx._v(a), hx._v(b), hx._v(c), hx._v(I32(sa)),
                                              hx._v(I32(sb)), fmtA=0, fmtB=0)
    return fx.Vector(r, (8,), F32)


def lda8(u, l):
    """FP8 A operand of the UNIT8 unit at byte address u: lane l's 64 B + its 4 scale codes."""
    p = u + i64(l * 64)
    return (hx.gload(p, I32, 4, nt=True), hx.gload(p + i64(16), I32, 4, nt=True), hx.gload(p + i64(32), I32, 4, nt=True),
            hx.gload(p + i64(48), I32, 4, nt=True), hx.gload(u + i64(2048) + i64(l * 4), I32, nt=True))


def avec8(o):
    return fx.Vector.from_elements([o[k][e] for k in range(4) for e in range(4)], I32)


def lane_offs(l, gugu):
    """Lane l's byte offsets in an A operand: (weights, scale codes). Lane l reads tile row r' (UG: lanes 0..7 the gate
    rows 0..7 = even rows, lanes 8..15 the up rows = odd rows; DN: row l % 16), K half l // 16."""
    r = l % 16
    rp = ((r < 8).select(2 * r, 2 * r - 15)) if gugu else r
    return i64(((l // 16) * 16 + rp) * 16), i64(rp * 4)


def lda(w, s, lo):
    """A operand: lane lo's 32 B of the unit's two 512-byte blocks at w, w + 512 (each a load of 4 cache lines) + its 4
    scale codes at s."""
    return (hx.gload(w + lo[0], I32, 4, nt=True), hx.gload(w + i64(512) + lo[0], I32, 4, nt=True),
            hx.gload(s + lo[1], I32, nt=True))


KV_LAST = I - (DNU - 1) * 128   # valid K cols of the down's last K step (TP8 32, TP4 64)


def lda_k(w, s, lo, l, ks):
    """lda of the down's K step ks; the last one reads only the lines holding data (the zero K pad is not read)."""
    if fx.const_expr(ks != DNU - 1 or KV_LAST >= 128):
        return lda(w + i64(ks * 1024), s + i64(ks * 128), lo)
    z4 = [I32(0)] * 4
    sc = hx.gload(s + i64(ks * 128) + lo[1], I32, nt=True)
    wk = w + i64(ks * 1024)
    if fx.const_expr(KV_LAST > 64):
        return (hx.gload(wk + lo[0], I32, 4, nt=True), hx.gload(wk + i64(512) + lo[0], I32, 4, nt=True), sc)
    if fx.const_expr(KV_LAST > 32):
        return (hx.gload(wk + lo[0], I32, 4, nt=True), z4, sc)
    g = hx.gload(wk + i64((l % 16) * 16), I32, 4, nt=True)   # lane l >= 16 re-reads lane l - 16's 16 B (the same line)
    return ([(l < 16).select(g[e], I32(0)) for e in range(4)], z4, sc)


def ug_refill2(ra, wb, sb, lo, k1, kk, KB):
    """Ring slots kk - 1, kk refilled with K steps k1 - 1, k1, issued tile-major: a tile's two K steps are 2 KB
    contiguous (the 4 tiles of a K step are 40 KB apart in the production layout; one K step at a time was ~0.8 us a
    layer slower)."""
    na = {}
    for tile in range(4):
        for d in (1, 0):
            na[(kk - d) * 4 + tile] = lda(*ug_unit(wb, sb, k1 - d, tile), lo)
    return [na.get(i, ra[i]) for i in range(4 * KB)]


def ug_unit(wb, sb, ks, tile):
    """(weights, scales) of UG unit (K step ks, tile of 4) of the group whose first tile is at wb / sb."""
    return wb + i64(tile * W13_TS) + i64(ks) * 1024, sb + i64((tile // 2) * W13_KC + (tile % 2) * 64) + i64(ks) * 128


def avec(o):
    z = I32(0)
    return fx.Vector.from_elements([o[0][e] for e in range(4)] + [o[1][e] for e in range(4)] + [z] * 8, I32)


def ldb_g(row, srow, ks, l):
    """B operand (fp8 tokens, lane l -> token l%16, 16-byte chunks 2c + l/16 of the K step) from a global row."""
    p = row + i64(ks * 128) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(c * 32), I32, 4) for c in range(4)]
    return (fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32),
            hx.gload(srow + i64(ks * 4), I32))


def _q8t(c):   # (q8T) plain Python: the target launch (the routed router shape), not the draft's top-3
    return c.get("ktop", TOPK) == TOPK


X4LO, X4LS = 220000 + 8192, 250720 + 2048   # (ugbq) the f0 row's MXFP4 row (2560 B) + codes (160 B), in the dead X8LO row's span
X8LO, X8LS = 220000, 250720   # (fx-v3) = mhc_v2.X8LO / X8LS: the CTA's own x8 [TR][5120] + codes [TR][160] in LDS


def ldb_x(c, row, ks, l):
    """(fx-v3) B operand from this CTA's LDS x8 (mhc_v2.x8_self) when c["x8l"], else from the global x8 row."""
    if fx.const_expr(c.get("x8l", False)):
        p = c["sm"] + X8LO + row * H + ks * 128 + (l // 16) * 16
        parts = [hx.lload(p + cc * 32, I32, 4, align=16) for cc in range(4)]
        return (fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32),
                hx.lload(c["sm"] + X8LS + row * (H // 32) + ks * 4, I32))
    return ldb_g(c["x8"] + i64(row) * H, c["xs"] + i64(row) * (H // 32), ks, l)


def ldb_l(row, ks, l):
    """The same from an LDS row (byte offset)."""
    p = row + ks * 128 + (l // 16) * 16
    parts = [hx.lload(p + c * 32, I32, 4, align=16) for c in range(4)]
    return fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32)


def silu_clamp(g, u):
    gc = fx.min(g, F32(10.0))
    uc = fx.max(fx.min(u, F32(10.0)), F32(-10.0))
    e2 = F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [gc * F32(-1.4426950408889634)]))
    sig = F32(hx.intrin(F32.ir_type, "llvm.amdgcn.rcp.f32", [F32(1.0) + e2]))
    return bf(gc * sig * uc).to(F32)


def _sort_pairs(n):
    """Batcher odd-even merge sort network (compare-exchange index pairs) for n = 16."""
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


SORT16 = _sort_pairs(16)
SORT8 = _sort_pairs(8)


@ASTRewriter.transform
def union_init(c):
    """The union's zeroed counters and 'big'-filled pick lists (moe_union's first step; c: t sm)."""
    t, sm = c["t"], c["sm"]
    big = I32(0x7FFFFFFF)
    for k in range_constexpr(2):
        e = t + 256 * k
        if e < NEX:
            hx.lstore(sm + O_CNT + e * 4, I32(0))
            for q in range_constexpr(4):
                hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements([big] * 4, I32), align=16)
        if e < NE:
            hx.lstore(sm + O_CNT2 + e * 4, I32(0))
    if t == 0:
        hx.lstore(sm + O_OVN, I32(0))


@ASTRewriter.transform
def union_count(sm, p, e):
    """Pick p (expert e) into its expert's list: the arrival slot by an LDS atomic (moe_union sorts the lists after)."""
    s = latomic_add(sm + O_CNT + e * 4, 1)
    if s < MAXTOK:
        hx.lstore(sm + O_LST + (e * MAXTOK + s) * 4, p)
    if s == MAXTOK:   # the 17th arrival: its expert overflows (listed once)
        hx.lstore(sm + O_OVP + latomic_add(sm + O_OVN, 1) * 4, e)


@ASTRewriter.transform
def moe_union(c, counted=False):
    """Expert union (S.uni, nuni) and each expert's pick list in pick order (S.lst), in this CTA's LDS. counted: the
    lists already initialized (union_init) and every pick counted (union_count, by the top-k), then a barrier."""
    t, w, l, sm, NP = c["t"], c["w"], c["l"], c["sm"], c["NP"]
    if fx.const_expr(not counted):
        union_init(c)
        ids_g = "ids_lds" not in c or not c["ids_lds"]   # (v2: topk_v2 wrote ids / weights into this LDS)
        wts_g = "wts_lds" not in c or not c["wts_lds"]
        idp = c["ids"]
        wtp = c["wts"]
        for k in range_constexpr((NP + 255) // 256):
            p = t + 256 * k
            if p < NP:
                if fx.const_expr(ids_g):
                    hx.lstore(sm + O_PID + p * 4, hx.gload(idp + i64(p) * 4, I32))
                if fx.const_expr(wts_g):
                    hx.lstore(sm + O_WTS + p * 4, hx.gload(wtp + i64(p) * 4, F32))
        hx.bar()
        for k in range_constexpr((NP + 255) // 256):
            p = t + 256 * k
            if p < NP:
                union_count(sm, p, hx.lload(sm + O_PID + p * 4, I32))
        hx.bar()
    # overflow chunks (hot experts: > 16 picks). The <= 16 overflowing experts (OVP[0 .. novf), arrival order) are put in
    # expert order by wave 0 (lane l holds one: its order = the listed experts with smaller ids; its chunks (1 or 2) and
    # chunk base = an exclusive prefix over them in that order). Then every overflowing expert's picks are re-placed by
    # their rank in pick order (the same in every CTA; the first 16 atomic arrivals differ by CTA): rank < 16 -> the
    # expert's list, else chunk rank // 16 - 1; the ranks from per-(round, wave, expert) ballot counts (O_OVP + 64).
    novf = hx.lload(sm + O_OVN, I32)
    if hx.unlikely(novf > 0):   # (c1 code size: never with <= MAXTOK rows, off the hot path)
        if w == 0:
            ok = l < novf
            e = ok.select(hx.lload(sm + O_OVP + fx.min(l, I32(15)) * 4, I32), I32(NE))
            cn = hx.lload(sm + O_CNT + fx.min(e, I32(NE - 1)) * 4, I32)
            nch = fx.min(fx.max(cn - 1, I32(0)) // MAXTOK, I32(2))
            r = I32(0)
            vb = I32(0)
            for q in range(novf):
                eq = hx.lload(sm + O_OVP + q * 4, I32)
                before = eq < e
                cq = hx.lload(sm + O_CNT + fx.min(eq, I32(NE - 1)) * 4, I32)
                r = r + before.select(I32(1), I32(0))
                vb = vb + before.select(fx.min(fx.max(cq - 1, I32(0)) // MAXTOK, I32(2)), I32(0))
            if ok:
                hx.lstore(sm + O_VBASE + e * 4, vb)
                hx.lstore(sm + O_CNT2 + e * 4, r)
                for j in range_constexpr(2):
                    if (j < nch) & (vb + j < NOV):
                        hx.lstore(sm + O_VEXP + (vb + j) * 4, e)
                        hx.lstore(sm + O_CNT + (V_OV0 + vb + j) * 4, fx.min(cn - MAXTOK * (j + 1), I32(MAXTOK)))
        hx.bar()
        NR = (NP + 255) // 256
        mine = []
        for k in range_constexpr(NR):
            p = t + 256 * k
            e = hx.lload(sm + O_PID + fx.min(p, I32(NP - 1)) * 4, I32)
            ov = (p < NP) & (hx.lload(sm + O_CNT + e * 4, I32) > MAXTOK)
            jj = ov.select(hx.lload(sm + O_CNT2 + e * 4, I32), I32(-1))
            rk = I32(0)
            for j in range(novf):
                m = ballot(jj == j)
                if l == 0:
                    hx.lstore(sm + O_OVP + 64 + ((k * 8 + w) * 16 + j) * 4, popc(m))
                rk = (jj == j).select(mbcnt(m), rk)
            mine.append((p, e, jj, rk))
        hx.bar()
        for k in range_constexpr(NR):
            p, e, jj, rk = mine[k]
            if jj >= 0:
                rank = rk
                for sl in range(k * 8 + w):   # the earlier (round, wave) slots
                    rank = rank + hx.lload(sm + O_OVP + 64 + (sl * 16 + jj) * 4, I32)
                inl = rank < MAXTOK
                vi = hx.lload(sm + O_VBASE + e * 4, I32) + rank // MAXTOK - 1
                dst = inl.select(e * MAXTOK + rank, (V_OV0 + vi) * MAXTOK + rank % MAXTOK)
                if inl | (vi < NOV):
                    hx.lstore(sm + O_LST + dst * 4, p)
        hx.bar()
    # the union (wave 0) first: it reads the counts only, not the sorted lists
    if w == 0:
        base = I32(0)
        cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(NE // 32)]   # all issued first
        for cc in range_constexpr(NE // 32):
            e = cc * 32 + l
            has = cns[cc] > 0
            m = ballot(has)
            if has:
                hx.lstore(sm + O_UNI + (base + mbcnt(m)) * 4, e)
            base = base + popc(m)
        # overflow chunks (before the shared pseudo-experts: those stay last)
        ve = V_OV0 + (l % NOV)
        has = (l < NOV) & (hx.lload(sm + O_CNT + ve * 4, I32) > 0)
        m = ballot(has)
        if has:
            hx.lstore(sm + O_UNI + (base + mbcnt(m)) * 4, ve)
        base = base + popc(m)
        for k in range_constexpr((NP // c["topk"] + MAXTOK - 1) // MAXTOK):
            nk = min(MAXTOK, NP // c["topk"] - MAXTOK * k)
            if l == 0:
                hx.lstore(sm + O_UNI + (base + k) * 4, I32(NE + k))
                hx.lstore(sm + O_CNT + (NE + k) * 4, I32(nk))
            if l < nk:
                hx.lstore(sm + O_LST + ((NE + k) * MAXTOK + l) * 4, NP + MAXTOK * k + l)
                hx.lstore(sm + O_WTS + (NP + MAXTOK * k + l) * 4, F32(1.0))
        base = base + (NP // c["topk"] + MAXTOK - 1) // MAXTOK
        if l == 0:
            hx.lstore(sm + O_NUNI, base)
    SW = 32 if counted else 0   # (counted: wave 0 builds the union above, waves 1..7 sort the lists)
    for k in range_constexpr(2):
        e = t - SW + (256 - SW) * k
        # a wave's lists: no sort if every count <= 1, the 8-wide network if every count <= 8 (the slots past the
        # count hold the 'big' sentinel), else the 16-wide one
        ok = (t >= SW) & (e < NEX) & ((e < NE) | (e >= V_OV0))   # (the shared pseudo-experts' lists: wave 0, in order)
        ce = hx.lload(sm + O_CNT + fx.max(fx.min(e, I32(NEX - 1)), I32(0)) * 4, I32)
        m2 = ballot(ok & (ce > 1))
        m9 = ballot(ok & (ce > 8))
        if ok & (m2 != 0):
            if hx.unlikely(m9 != 0):   # (c1 code size: no list longer than 8 with <= 8 rows, off the hot path)
                vs = [hx.lload(sm + O_LST + (e * MAXTOK + 4 * q) * 4, I32, 4, align=16) for q in range(4)]
                v = [vs[q][j] for q in range(4) for j in range(4)]
                for (i0, i1) in SORT16:
                    lo = fx.min(v[i0], v[i1])
                    hi = fx.max(v[i0], v[i1])
                    v[i0] = lo
                    v[i1] = hi
                for q in range_constexpr(4):
                    hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements(v[4 * q:4 * q + 4], I32),
                              align=16)
            else:
                vs = [hx.lload(sm + O_LST + (e * MAXTOK + 4 * q) * 4, I32, 4, align=16) for q in range(2)]
                v = [vs[q][j] for q in range(2) for j in range(4)]
                for (i0, i1) in SORT8:
                    lo = fx.min(v[i0], v[i1])
                    hi = fx.max(v[i0], v[i1])
                    v[i0] = lo
                    v[i1] = hi
                for q in range_constexpr(2):
                    hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements(v[4 * q:4 * q + 4], I32),
                              align=16)
    hx.bar()


@ASTRewriter.transform
def moe_combine(c, TR, sm_out, v3=False):
    """After the DN -> TP2 handoff: this CTA's TP2 slice (cols (b//4)*80 + (b%4)*20 .. +20, rows 0..TR-1) of the MoE output =
    sum over the row's 6 picks of out[pick] (already route-weighted) + the shared expert's row, as f32 [r][20]
    at sm_out (the layout tp_allreduce reads). One thread = 4 cols of a row (16-byte loads, all issued before the adds)."""
    t, b = c["t"], c["b"]
    NP = TR * c["topk"]
    OW = 32 if v3 else 20   # (fx-v3) owner b < 160: cols 32 b .. + 31, [r][32]; else 256 x 20
    NQ4 = OW // 4
    if (t < TR * NQ4) & ((b < 160) if v3 else (b >= 0)):
        row = t // NQ4
        c4 = (t % NQ4) * 4
        col = (b * 32 + c4) if v3 else ((b // 4) * 80 + (b % 4) * 20 + c4)
        vb = [hx.gload(c["out"] + (i64(row * c["topk"] + k) * H + i64(col)) * 2, fx.BFloat16, 4) for k in range(c["topk"])]
        vsh = hx.gload(c["out"] + (i64(NP + row) * H + i64(col)) * 4, F32, 4)   # the shared expert's row stays f32
        acc = [vb[0][j].to(F32) for j in range(4)]
        for k in range_constexpr(1, c["topk"]):
            acc = [acc[j] + vb[k][j].to(F32) for j in range(4)]
        acc = [acc[j] + vsh[j] for j in range(4)]
        hx.lstore(sm_out + (row * OW + c4) * 4, fx.Vector.from_elements(acc, F32), align=16)
    hx.bar()


def ug_ring_init(wb, sb, lo, xrow, srow, l, KB):
    """The UG register rings, issued in the loop's order (per K step: 4 A units then the B) so the rolled loop's
    waits stay partial."""
    ra, rb = [], []
    ra = [None] * (4 * KB)
    for k0 in range(0, KB, 2):   # a tile's two K steps back to back (2 KB contiguous; see ug_refill2)
        for tile in range(4):
            for kk in (k0, k0 + 1):
                ra[kk * 4 + tile] = lda(*ug_unit(wb, sb, kk, tile), lo)
        rb = rb + [ldb_g(xrow, srow, k0, l), ldb_g(xrow, srow, k0 + 1, l)]
        sched_barrier()
    return ra, rb


@ASTRewriter.transform
def moe_ug(c):
    """UG: routed units (wave w: u0 + w, + 8, ...) on the first CR CTAs; the FP8 shared expert's NCH * 18 units on the
    last NDC (dedicated) CTAs, sh8_upc(NCH) a CTA; one epilogue copy."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    NCH = (c["NP"] // c["topk"] + MAXTOK - 1) // MAXTOK   # shared pseudo-experts (python int)
    SH8_UPC = sh8_upc(NCH)
    SH8_DNOV = sh8_dnov(NCH)
    NSHU = NCH * NUG   # FP8 shared units: the last NDC CTAs take SH8_UPC each (all 8 waves, K split)
    NDC = MP.dedicated_ctas(NCH, NUG)
    CR = CTAS - NDC
    U = (nuni - NCH) * NUG
    u0 = ufl(MP.block_lo(b, U, CR))
    u1 = ufl(MP.block_lo(b + 1, U, CR))
    u1 = (b < CR).select(u1, u0)
    wu = u0 + w
    ded = b >= CR
    if fx.const_expr(sh_early(NCH)):
        if b < NSHU:
            ug_shared_fin(c, b)
            if w == 0:
                hx.wait_storecnt0()
                if l == 0:
                    hx.put(c["ugflag"] + i64(SHFLAG0 + b) * 8, I32(0), c["ugtag"])
    STRIPE = MP.striped(NCH)
    nit = MP.unit_iters(STRIPE, U, CR, b, w, u1, wu)
    if fx.const_expr(not STRIPE):   # the routed units run in ug_routed_tile; the dedicated CTAs keep this loop
        ug_routed_tile(c, U)
        nit = I32(0)
    for it in range(ded.select(I32(SH8_UPC), fx.max(nit, I32(0)))):
        ui = I32(0)
        g = I32(0)
        n = I32(0)
        acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
        if ded:
            su0 = (b - CR) * SH8_UPC + it
            su = fx.min(su0, I32(NSHU - 1))
            ui = nuni - NCH + su // NUG
            g = su % NUG
            acc, n = ug_shared8(c, ui, su // NUG, g)
            n = (su0 < NSHU).select(n, I32(0))   # a dedicated CTA's slot past the shared units: no MID written
        else:
            wv = MP.unit_of(STRIPE, it, CR, b, w, wu)
            ui = wv // NUG
            g = wv % NUG
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
            pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
            ex = i64(pslot(e, sm))
            acc = ug_body(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC))
        ug_epilogue(c, ui, g, n, acc)
    if fx.const_expr(SH8_DNOV):
        # the dedicated CTAs: once all NSHU shared units' MID is out (a counter among them), the shared down
        if ded:
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.atomic_add(c["shcnt"], 1)
                hx.wait_count(c["shcnt"], NDC, 7)
            hx.bar()
            cd = {k: c[k] for k in c if k != "shcnt"}   # a plain dict (LazyC entries evaluated here)
            cd.update(dn8_bi=b - CR, dn8_nct=NDC)
            moe_dn_shared(cd)


UG1_KB = 8       # K steps in flight a wave (v2 tile UG)


@ASTRewriter.transform
def ug_body1(c, pk, wb, sb, tile):
    """One 16-row tile (8 gate + 8 up rows) of the group whose first tile is at wb / sb, all 40 K steps in this wave, a
    ring of UG1_KB K steps in flight (A: the tile's contiguous K stream; B: the picks' MXFP8 rows)."""
    l = c["l"]
    lo = lane_offs(l, True)
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    KB = UG1_KB
    ra, rb = [], []
    for kk in range_constexpr(KB):
        ra.append(lda(*ug_unit(wb, sb, kk, tile), lo))
        rb.append(ldb_x(c, row, kk, l))
    sched_barrier()
    acc = fx.Vector.filled(8, 0.0, F32)
    nsteps = I32(40)
    for j in range(nsteps // KB - 1):
        for kk in range_constexpr(KB):
            ks = j * KB + kk
            acc = wmma_fp4(avec(ra[kk]), ra[kk][2], rb[kk][0], rb[kk][1], acc)
            ra = ra[:kk] + [lda(*ug_unit(wb, sb, ks + KB, tile), lo)] + ra[kk + 1:]
            rb = rb[:kk] + [ldb_x(c, row, ks + KB, l)] + rb[kk + 1:]
            sched_barrier()
    for kk in range_constexpr(KB):
        acc = wmma_fp4(avec(ra[kk]), ra[kk][2], rb[kk][0], rb[kk][1], acc)
    return acc


@ASTRewriter.transform
def ldp_q(x4row, s4row, pi, l):
    """(ugbq) the x4 plane's K-step pair pi (128 B of the row = 2 K steps): both steps' B operands (8 dwords + pad) + B codes."""
    p = x4row + i64(pi) * i64(128) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(cc * 32), I32, 4) for cc in range(4)]
    z = I32(0)
    v0 = fx.Vector.from_elements([parts[cc][e] for cc in range(2) for e in range(4)] + [z] * 8, I32)
    v1 = fx.Vector.from_elements([parts[cc][e] for cc in range(2, 4) for e in range(4)] + [z] * 8, I32)
    return (v0, v1, hx.gload(s4row + i64(pi) * i64(8), I32), hx.gload(s4row + i64(pi) * i64(8) + i64(4), I32))


def ug_body1q(c, pk, wb, sb, tile):
    """(ugbq) One 16-row tile of the group at wb / sb, all 40 K steps, A as before (VGPR ring), B the picks' MXFP4 x4 rows in pair slots (4 = 8 steps in flight)."""
    l = c["l"]
    lo = lane_offs(l, True)
    row = prow(pk, c["NP"], c["topk"])
    TRq = c["NP"] // c["topk"]
    x4row = c["x8"] + i64(TRq * H) + i64(row) * i64(H // 2)
    s4row = c["xs"] + i64(TRq * (H // 32)) + i64(row) * (H // 32)
    KB = UG1_KB
    NP2 = KB // 2
    ra, rb = [], []
    for kk in range_constexpr(KB):
        ra.append(lda(*ug_unit(wb, sb, kk, tile), lo))
    for q in range_constexpr(NP2):
        rb.append(ldp_q(x4row, s4row, q, l))
    sched_barrier()
    acc = fx.Vector.filled(8, 0.0, F32)
    nsteps = I32(40)
    for j in range(nsteps // KB - 1):
        for kk in range_constexpr(KB):
            ks = j * KB + kk
            acc = wmma_f44(avec(ra[kk]), ra[kk][2], rb[kk // 2][kk % 2], rb[kk // 2][2 + kk % 2], acc)
            ra = ra[:kk] + [lda(*ug_unit(wb, sb, ks + KB, tile), lo)] + ra[kk + 1:]
            if fx.const_expr(kk % 2 == 1):
                rb = rb[:kk // 2] + [ldp_q(x4row, s4row, j * NP2 + kk // 2 + NP2, l)] + rb[kk // 2 + 1:]
            sched_barrier()
    for kk in range_constexpr(KB):
        acc = wmma_f44(avec(ra[kk]), ra[kk][2], rb[kk // 2][kk % 2], rb[kk // 2][2 + kk % 2], acc)
    return acc


def _tdm_i32(v):
    v &= 0xFFFFFFFF
    return fx.Int32(v - (1 << 32) if v >= 1 << 31 else v)


def tdm_g1(dim0, dim1, stride=None):
    """TDM GROUP1 (aiter mega_moe tdm_prims, raw addresses): a dim1 x dim0 tile of dwords, rows `stride` dwords apart;
    the dim1 stride set (zero hangs the engine at dim1 == 1); OOB checks off (tensor dims = tile dims)."""
    stride = dim0 if stride is None else stride
    # (block G 11-27) every descriptor word through opaque_s: a plain constant here is loop-invariant, LLVM hoisted it to
    # the kernel's start and kept it in an SGPR across attention D, whose ds_load_b128 lead then fell from ~10 to 4
    # (Q_waitdist COLLAPSE base@0x9000; xtdm1 ISA probe: the words built at their use -> no collapse)
    k = hx.opaque_s
    return fx.Vector.from_elements(
        [k(_tdm_i32(2 << 16)), k(_tdm_i32((dim0 & 0xFFFF) << 16)), k(_tdm_i32(((dim0 >> 16) & 0xFFFF) | ((dim1 & 0xFFFF) << 16))),
         k(_tdm_i32(((dim1 >> 16) & 0xFFFF) | ((dim0 & 0xFFFF) << 16))), k(_tdm_i32(dim1 & 0xFFFF)), k(_tdm_i32(stride)),
         k(_tdm_i32((dim1 & 0xFFFF) << 16)), k(_tdm_i32(0))], I32).ir_value()


def tdm_ld(lds, gaddr, g1, cpol=1):
    """Async global -> LDS (tensor_load_to_lds; wave-uniform addresses, readfirstlane), counted by tensorcnt. cpol 1 =
    th:TH_LOAD_NT, as the VGPR stream's nt loads: the default policy (0) left each layer's ~72 MB of expert weights
    allocated in L2 and slowed every other stage (single-GPU step, the same code run or not: +60 us a step)."""
    from flydsl.expr.rocdl import readfirstlane, tdm_ops
    from flydsl.expr.typing import T as _T
    lo = fx.Int32(gaddr)
    hi = fx.Int32(fx.Uint64(gaddr) >> 32) | _tdm_i32(1 << 31)
    g0 = fx.Vector.from_elements([hx.opaque_s(_tdm_i32(1)), readfirstlane(_T.i32, fx.Int32(lds).ir_value()),
                                  readfirstlane(_T.i32, lo.ir_value()), readfirstlane(_T.i32, hi.ir_value())], I32).ir_value()
    tdm_ops.tensor_load_2d(tdm_ops.TDMDescriptor2D(g0, g1), cpol)


def tdm_wait(n):
    from flydsl.expr.rocdl import tdm_ops
    tdm_ops.tensor_wait(n)


# (ugt) the routed UG's A stream by TDM: a wave's ring of UGT_NB segments of UGT_S K steps of the tile's weights
# (UGT_S KB, contiguous) in LDS; the scale codes stay a b32 a step in the B ring. Measured cold, single GPU, the
# ug_union body alone (nr23 / 26, 240 CTAs; struct-S1 11-26): the per-wave A bytes in flight set the speed -- the VGPR
# ring's ~7 KB: 6.5-6.9 us a CTA; TDM 4 KB x 4: -0.86~-0.88 a CTA, the kernel -0.6~-0.8; TDM at the VGPR ring's
# in-flight bytes: no gain. The rings sit in LDS free in a routed CTA during the UG (past c["sm"]): waves 0..2 in
# [O_LST, O_WTS) (the udir path reads neither the lists nor O_MQ), 3..4 past the UG's own O_RED8 words (amax rounds,
# arrival counters, the helpers' tags) below SHDL, 5..7 past DFL over the dead X8LO row below DRED (the helpers may be
# in dn_row meanwhile: PAL / DFL / SHAL / DRED / SHDL untouched).
UGT_S, UGT_NB = 4, 4
UGT_SEG = UGT_S * 1024
UGT_WB = UGT_NB * UGT_SEG
UGT_R1, UGT_R2, UGT_R3 = 2816, 69760, 203776


def cbar():
    """(ugt) a compiler-only memory barrier: keeps the B ring's per-step b32 loads apart (the load-store vectorizer
    merged them into b128 / b64 loads, so a step's WMMA waited the whole ring: loadcnt 1 at the loop head)."""
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def ugt_base(wv):
    """(ugt) wave wv's (0..7, scalar) ring in LDS past c["sm"]."""
    if UGT_N1 == 3:
        return (wv < 3).select(UGT_R1 + wv * UGT_WB, (wv < 5).select(UGT_R2 + (wv - 3) * UGT_WB, UGT_R3 + (wv - 5) * UGT_WB))
    return (wv < UGT_N1).select(UGT_R1 + wv * UGT_WB, (wv < 3).select(UGT_RX + (wv - UGT_N1) * UGT_WB, (wv < 5).select(UGT_R2 + (wv - 3) * UGT_WB, UGT_R3 + (wv - 5) * UGT_WB)))


@ASTRewriter.transform
def ug_body1t(c, pk, wb, sb, tile):
    """ug_body1 (one 16-row tile, all 40 K steps, B the picks' x8 rows UG1_KB steps ahead in VGPRs) with A's weights --
    the tile's 40 KB K stream -- moved by TDM into this wave's LDS ring (ugt_base), each lane's operand read back from
    LDS; A's scale codes a b32 each step in the B ring. The same WMMA operands, the same K order (bit for bit). As
    ug_body1: a runtime loop over 8 K steps (the ring slots static) while B is refilled, then the last 8 steps. A loop
    segment past the stream issues a dummy (64 B of scale codes, L2-hot, into the ring slot it frees) instead, so every
    wait in the loop is the same count."""
    l = c["l"]
    wv = hx.wave_s()
    lo = lane_offs(l, True)
    r = l % 16
    low = ((l // 16) * 16 + (r < 8).select(2 * r, 2 * r - 15)) * 16
    row = prow(pk, c["NP"], c["topk"])
    KB, S, NB, SEG = UG1_KB, UGT_S, UGT_NB, UGT_SEG
    NSEG = 40 // S
    U = KB // S                          # segments a loop pass (8 K steps)
    NL = NSEG - U                        # segments in the loop; the last U drain
    ND = max(0, NL + NB - NSEG)          # dummies (loop segments whose seg + NB is past the stream)
    assert NL + NB >= NSEG and NL % U == 0 and KB % S == 0
    base = c["sm"] + ugt_base(wv)
    wt = wb + i64(tile * W13_TS)
    stt = sb + i64((tile // 2) * W13_KC + (tile % 2) * 64)
    g1w = tdm_g1(S * 256, 1)
    g1d = tdm_g1(16, 1)

    def ldb(ks):
        return ldb_x(c, row, ks, l) + (hx.gload(stt + i64(ks * 128) + lo[1], I32, nt=True),)

    def step(bb, k, rb, acc, kk):
        pa = bb + k * 1024 + low
        a0 = hx.lload(pa, I32, 4, align=16)
        a1 = hx.lload(pa + 512, I32, 4, align=16)
        return wmma_fp4(avec((a0, a1)), rb[kk][2], rb[kk][0], rb[kk][1], acc)

    def lda_l(bb, k):
        pa = bb + k * 1024 + low
        return (hx.lload(pa, I32, 4, align=16), hx.lload(pa + 512, I32, 4, align=16))

    for q in range_constexpr(NB):
        tdm_ld(base + q * SEG, wt + i64(q * S * 1024), g1w)
    rb = []
    for kk in range_constexpr(KB):
        rb.append(ldb(kk))
        cbar()
    acc = fx.Vector.filled(8, 0.0, F32)
    for it in range(I32(NL // U)):
        for q in range_constexpr(U):
            seg = it * U + q
            buf = seg % NB
            bb = base + buf * SEG
            tdm_wait(NB - 1)
            pre = [lda_l(bb, 0)]
            for k in range_constexpr(S):
                kk = q * S + k
                if fx.const_expr(k + 1 < S):
                    pre.append(lda_l(bb, k + 1))
                    sched_barrier()
                acc = wmma_fp4(avec(pre[k]), rb[kk][2], rb[kk][0], rb[kk][1], acc)
                rb = rb[:kk] + [ldb(seg * S + k + KB)] + rb[kk + 1:]
                cbar()
                sched_barrier()
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
            if seg + NB < NSEG:
                tdm_ld(bb, wt + i64(seg + NB) * (S * 1024), g1w)
            else:
                tdm_ld(bb, stt, g1d)
    for seg in range_constexpr(NL, NSEG):
        bb = base + (seg % NB) * SEG
        tdm_wait(NSEG - 1 - seg + ND)
        pre = [lda_l(bb, 0)]
        for k in range_constexpr(S):
            if fx.const_expr(k + 1 < S):
                pre.append(lda_l(bb, k + 1))
                sched_barrier()
            kk = (seg * S + k) % KB
            acc = wmma_fp4(avec(pre[k]), rb[kk][2], rb[kk][0], rb[kk][1], acc)
            sched_barrier()
    return acc


def wmma_f44(a, sa, b, sb, c):
    """(ugbh) A and B FP4, 8 dwords each used (of 16)."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(hx.vty(8, F32.ir_type), hx._v(a), hx._v(b), hx._v(c), hx._v(I32(sa)),
                                              hx._v(I32(sb)), fmtA=4, fmtB=4)
    return fx.Vector(r, (8,), F32)


UGH_NS = 8
UGH_REAL = 1


def UGH_TR(c):
    return c["NP"] // c["topk"]


def _ugh_plan(NSEG, U, NB):
    NL = U
    while NL < NSEG - U or NL + NB < NSEG:
        NL += U
    return NL, max(0, NL + NB - NSEG)


@ASTRewriter.transform
def ug_body1tq(c, pk, wb, sb, tile):
    """(ugbh) see mkugbh.py"""
    l = c["l"]
    wv = hx.wave_s()
    lo = lane_offs(l, True)
    r = l % 16
    low = ((l // 16) * 16 + (r < 8).select(2 * r, 2 * r - 15)) * 16
    row = prow(pk, c["NP"], c["topk"])
    NS, S, NB, SEG = UGH_NS, UGT_S, UGT_NB, UGT_SEG
    NSEG = 40 // S
    PPS = S // 2
    U = NS // PPS
    assert NS % PPS == 0 and S % 2 == 0
    NL, ND = _ugh_plan(NSEG, U, NB)
    assert NL + NB >= NSEG
    base = c["sm"] + ugt_base(wv)
    wt = wb + i64(tile * W13_TS)
    stt = sb + i64((tile // 2) * W13_KC + (tile % 2) * 64)
    g1w = tdm_g1(S * 256, 1)
    g1d = tdm_g1(16, 1)
    row8 = c["x8"] + i64(UGH_TR(c) * H) + i64(row) * i64(H // 2) + i64((l // 16) * 16)
    srow = c["xs"] + i64(UGH_TR(c) * (H // 32)) + i64(row) * (H // 32)
    zz = I32(0)

    def ldp(pi):
        p = row8 + i64(pi) * i64(128)
        parts = [hx.gload(p + i64(cc * 32), I32, 4) for cc in range(4)]
        v0 = fx.Vector.from_elements([parts[cc][e] for cc in range(2) for e in range(4)] + [zz] * 8, I32)
        v1 = fx.Vector.from_elements([parts[cc][e] for cc in range(2, 4) for e in range(4)] + [zz] * 8, I32)
        return (v0, v1, hx.gload(srow + i64(pi) * i64(8), I32), hx.gload(srow + i64(pi) * i64(8) + i64(4), I32),
                hx.gload(stt + i64(pi) * i64(256) + lo[1], I32, nt=True), hx.gload(stt + i64(pi) * i64(256) + i64(128) + lo[1], I32, nt=True))

    def lda_l(bb, k):
        pa = bb + k * 1024 + low
        return (hx.lload(pa, I32, 4, align=16), hx.lload(pa + 512, I32, 4, align=16))

    def wm(pre, slot, h, acc):
        return wmma_f44(avec(pre), slot[4 + h], slot[h], slot[2 + h], acc)

    for q in range_constexpr(NB):
        tdm_ld(base + q * SEG, wt + i64(q * S * 1024), g1w)
    rb = []
    for kk in range_constexpr(NS):
        rb.append(ldp(kk))
        cbar()
    acc = fx.Vector.filled(8, 0.0, F32)
    for it in range(I32(NL // U)):
        for q in range_constexpr(U):
            seg = it * U + q
            bb = base + (seg % NB) * SEG
            tdm_wait(NB - 1)
            pre = [lda_l(bb, 0)]
            for k in range_constexpr(S):
                kk = q * PPS + k // 2
                if fx.const_expr(k + 1 < S):
                    pre.append(lda_l(bb, k + 1))
                    sched_barrier()
                acc = wm(pre[k], rb[kk], k % 2, acc)
                if fx.const_expr(k % 2 == 1):
                    rb = rb[:kk] + [ldp(fx.min(seg * PPS + (k // 2) + NS, I32(19)))] + rb[kk + 1:]
                cbar()
                sched_barrier()
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
            if seg + NB < NSEG:
                tdm_ld(bb, wt + i64(seg + NB) * (S * 1024), g1w)
            else:
                tdm_ld(bb, stt, g1d)
    for seg in range_constexpr(NL, NSEG):
        bb = base + (seg % NB) * SEG
        tdm_wait(NSEG - 1 - seg + ND)
        pre = [lda_l(bb, 0)]
        for k in range_constexpr(S):
            if fx.const_expr(k + 1 < S):
                pre.append(lda_l(bb, k + 1))
                sched_barrier()
            kk = (seg * PPS + k // 2) % NS
            acc = wm(pre[k], rb[kk], k % 2, acc)
            sched_barrier()
    return acc


@ASTRewriter.transform
def ug_routed_tile(c, U):
    """(v2) Routed UG units = 32-col groups (expert, g) of 4 tiles; CTA b runs groups 2 b + w // 4 (+ 512 a round), wave
    w its tile w % 4 over the full K; the 4 tiles' accumulators meet in LDS and wave 0 / 4 of the group runs the
    epilogue (SwiGLU, the group's MXFP8 block, the MID row)."""
    b, w, l, sm = c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    tile = w % 4
    for it in range((U + 2 * CTAS - 1) // (2 * CTAS)):
        G = it * (2 * CTAS) + b * 2 + w // 4
        live = G < U
        Gc = fx.min(G, U - 1)
        ui = Gc // NUG
        g = Gc % NUG
        e = hx.lload(sm + O_UNI + ui * 4, I32)
        n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
        pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
        ex = i64(pslot(e, sm))
        if fx.const_expr(_q8t(c)):   # (q8T) the routed UG reads MXFP4 activations in the target launch only
            acc1 = ug_body1q(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), tile)
        else:
            acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), tile)
        hx.bar()   # the previous round's epilogue has read the accumulators
        ow = sm + O_RED8 + (w * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc1[i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc1[i] for i in range(4, 8)], F32), align=16)
        hx.bar()
        if tile == 0:
            acc = []
            for q in range_constexpr(4):
                orr = sm + O_RED8 + ((w + q) * 32 + l) * 32
                lo_ = hx.lload(orr, F32, 4, align=16)
                hi_ = hx.lload(orr + 16, F32, 4, align=16)
                acc.append(fx.Vector.from_elements([lo_[i] for i in range(4)] + [hi_[i] for i in range(4)], F32))
            ug_epilogue(c, ui, g, live.select(n, I32(0)), acc)
            hx.wait_storecnt0()   # this group's MID cols are out: its LL flag (the down of expert ui waits for its NUG)
            if (l == 0) & live:
                hx.put(c["ugflag"] + i64(ui * NUG + g) * 8, I32(0), c["ugtag"])



def _pad_codes(crow):
    """The down's K pad codes (blocks NUG .. KCODES - 1) of a MID row's code bytes at crow: 1 (zero data). A plain helper."""
    if KCODES - NUG == 2:   # (TP4: blocks 18, 19 as one 16-bit store)
        _stx(crow + i64(NUG), I32(0x0101).to(fx.Int16))
    else:
        for k in range(NUG, KCODES):
            _stx(crow + i64(k), I32(1).to(fx.Int8))


@ASTRewriter.transform
def ug_epilogue(c, ui, g, n, acc):
    """UG unit epilogue: silu(gate) * up -> MXFP8 MID row (token l) of scratch slot ui, cols 32 g .. 32 g + 31."""
    l = c["l"]
    # epilogue: gate rows 0..7 in lanes 0..15 (token l), up rows in lanes 16..31 (token l - 16)
    v = []
    am = F32(0.0)
    for tile in range_constexpr(4):
        for i in range_constexpr(8):
            gv = acc[tile][i]
            uv = gv.shuffle_xor(16, 32)
            x = silu_clamp(gv, uv)
            v.append(x)
            am = fx.max(am, abs(x))
    if l < n:
        code = e8m0_of(am)
        inv = inv_pow2(code)
        words = q8words([v[j] for j in range(32)], inv)
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(l)) * MROW
        _stx(mrow + i64(g * 32), fx.Vector.from_elements(words[:4], I32))
        _stx(mrow + i64(g * 32 + 16), fx.Vector.from_elements(words[4:], I32))
        crow = c["midc"] + (i64(ui) * MAXTOK + i64(l)) * CROW
        _stx(crow + i64(g), code.to(fx.Int8))
        if g == NUG - 1:   # the K pad of the down: cols 576..639 zero, codes 18, 19 = 1
            zv = fx.Vector.from_elements([I32(0)] * 4, I32)
            for k in range_constexpr((IP - I) // 16):
                _stx(mrow + i64(I + 16 * k), zv)
            _pad_codes(crow)


@ASTRewriter.transform
def ug_epi_w(c, ui, g, n, x, amx, q):
    """(ug_union) wave q of a group: token l's 8 cols 32 g + 8 q .. of MID row (ui, l) from its silu values x and the
    32-col block's amax -- ug_epilogue's code / cvt (bit for bit): one 8-byte word pair; wave 0 the code (+ the K pad)."""
    l = c["l"]
    if fx.const_expr("udir" in c):   # (udir) an MXFP8 mid channel as gfx950 hi's: the 2 words as LL words (mtag), wave 0 also the
        if l < n:                     # block's e8m0 code word -- no storecnt wait, no group flag; the down's pick wave polls
            code = e8m0_of(amx)       # the row (mid_ll)
            wd = q8words(x, inv_pow2(code))
            a = mid_row(c, ui, l) + i64(g * 72)
            hx.put(a + i64(q * 16), wd[0], c["mtag"])
            hx.put(a + i64(q * 16 + 8), wd[1], c["mtag"])
            if q == 0:
                hx.put(a + i64(64), code, c["mtag"])
    elif l < n:
        code = e8m0_of(amx)
        wd = q8words(x, inv_pow2(code))
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(l)) * MROW
        _stx(mrow + i64(g * 32 + q * 8), fx.Vector.from_elements(wd, I32))
        if q == 0:
            crow = c["midc"] + (i64(ui) * MAXTOK + i64(l)) * CROW
            _stx(crow + i64(g), code.to(fx.Int8))
            if g == NUG - 1:   # the K pad of the down: cols 576..639 zero, codes 18, 19 = 1
                zv = fx.Vector.from_elements([I32(0)] * 4, I32)
                for k in range_constexpr((IP - I) // 16):
                    _stx(mrow + i64(I + 16 * k), zv)
                _pad_codes(crow)


@ASTRewriter.transform
def ug_shared8(c, ui, k, g):
    """FP8 shared UG unit g of token chunk k on this (dedicated) CTA: wave w does K steps 5w .. 5w + 4 of the 4 tiles,
    the 8 partials are summed in wave order through LDS, wave 0 runs the epilogue."""
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    # the shared pseudo-expert's picks are NP + 16 k + 0 .. n - 1 by construction (moe_union), so computed here, not
    # read from the union's LDS list (a served 4-request draft layer once read stale 0x7FFFFFFF slots there -> a
    # fault; the writer of that LDS state is not found)
    rows_ = c["NP"] // c["topk"]
    n = fx.min(I32(rows_) - MAXTOK * k, I32(MAXTOK))
    pk = c["NP"] + MAXTOK * k + (tl < n).select(tl, I32(0))
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    ab = c["shplane"] + i64(g * UGU) * UNIT8
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    ks0 = w * 5
    # a runtime loop over the wave's 5 K steps (layer-loop code size), the next step's A / B issued first
    ra = [lda8(ab + (i64(ks0) * 4 + tile) * UNIT8, l) for tile in range(4)]
    rb = ldb_g(xrow, srow, ks0, l)
    for kk in range(5):
        nk = ks0 + fx.min(kk + 1, I32(4))
        na = [lda8(ab + (i64(nk) * 4 + tile) * UNIT8, l) for tile in range(4)]
        nb = ldb_g(xrow, srow, nk, l)
        acc = [wmma_fp8(avec8(ra[tile]), ra[tile][4], rb[0], rb[1], acc[tile]) for tile in range(4)]
        ra = na
        rb = nb
    # partials [w][tile][lane][8] as 2 x 16 B; wave 0 sums them in wave order (a runtime loop over the waves)
    hx.bar()   # the previous unit's sum (wave 0) has read the partials
    for tile in range_constexpr(4):
        ow = sm + O_RED8 + ((w * 4 + tile) * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc[tile][i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc[tile][i] for i in range(4, 8)], F32), align=16)
    hx.bar()
    tot = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for ww in range(8):
        for tile in range_constexpr(4):
            orr = sm + O_RED8 + ((ww * 4 + tile) * 32 + l) * 32
            lo = hx.lload(orr, F32, 4, align=16)
            hi = hx.lload(orr + 16, F32, 4, align=16)
            tot[tile] = fx.Vector.from_elements([tot[tile][i] + lo[i] for i in range(4)] + [tot[tile][i + 4] + hi[i] for i in range(4)], F32)
    return tot, (w == 0).select(n, I32(0))


SHFLAG0 = 1024  # (flag slots: routed ui * NUG + g < SHFLAG0, then the shared units)
SHE_CTAS = 6   # CTAs a shared UG unit in the front's idle window (K split: one CTA's 348 KB unit is too slow)



@ASTRewriter.transform
def ug_shared_fin(c, su):
    """The shared UG unit su's epilogue (wave 0): the SHE_CTAS K-slice partials (partials in c["out"])
    summed, silu * up -> MXFP8 MID slot SHS0 + chunk."""
    w, l = c["w"], c["l"]
    k = su // NUG
    g = su % NUG
    n = fx.min(I32(c["NP"] // c["topk"]) - MAXTOK * k, I32(MAXTOK))
    tot = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for h in range_constexpr(SHE_CTAS):
        for tile in range_constexpr(4):
            po = c["out"] + i64(c["NP"] * H * 2) + i64(((((su * SHE_CTAS + h) * 4) + tile) * 32 + l) * 32)
            lo = hx.gload(po, F32, 4)
            hi = hx.gload(po + i64(16), F32, 4)
            tot[tile] = fx.Vector.from_elements([tot[tile][i] + lo[i] for i in range(4)] + [tot[tile][i + 4] + hi[i] for i in range(4)], F32)
    ug_epilogue(c, I32(SHS0) + k, g, (w == 0).select(n, I32(0)), tot)


@ASTRewriter.transform
def ug_body(c, pk, wb, sb, ks0=None, nst=None):
    """One UG work unit (32 MID cols: 4 tiles x 40 K steps) of the expert, its first tile's weights / scales at wb / sb,
    for the tokens of pick list pk (lane tl's pick); returns the 4 tiles' accumulators."""
    l = c["l"]
    lo = lane_offs(l, True)
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    KB = DUG // 4
    nsteps = I32(40)
    if fx.const_expr(ks0 is not None):   # K steps ks0 .. ks0 + nst - 1 only: every base shifted by ks0
        wb = wb + i64(ks0) * 1024
        sb = sb + i64(ks0) * 128
        xrow = xrow + i64(ks0 * 128)
        srow = srow + i64(ks0 * 4)
        nsteps = nst
    ra, rb = ug_ring_init(wb, sb, lo, xrow, srow, l, KB)
    # rolled over the 40 K steps in blocks of KB, fixed ring slots (slot kk*4+tile / kk refilled with K step
    # ks + KB right after K step ks used it): ~1/10 of the unrolled code, and no ring shifting through
    # loop-carried registers (that made the compiler wait for every load at the loop top)
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for j in range(nsteps // KB - 1):
        for kk in range_constexpr(KB):
            ks = j * KB + kk
            bq = rb[kk]
            acc = [wmma_fp4(avec(ra[kk * 4 + tile]), ra[kk * 4 + tile][2], bq[0], bq[1], acc[tile]) for tile in range(4)]
            if kk % 2 == 1:   # slots kk - 1, kk: K steps ks + KB - 1, ks + KB
                ra = ug_refill2(ra, wb, sb, lo, ks + KB, kk, KB)
                rb = rb[:kk - 1] + [ldb_g(xrow, srow, ks + KB - 1, l), ldb_g(xrow, srow, ks + KB, l)] + rb[kk + 1:]
            sched_barrier()
    for kk in range_constexpr(KB):
        bq = rb[kk]
        acc = [wmma_fp4(avec(ra[kk * 4 + tile]), ra[kk * 4 + tile][2], bq[0], bq[1], acc[tile]) for tile in range(4)]
    return acc


def dn_nuni(c, nuni):
    """Union entries in the routed down ranges (the shared pseudo-experts, last, go to moe_dn_shared)."""
    return nuni - (c["NP"] // c["topk"] + MAXTOK - 1) // MAXTOK


@ASTRewriter.transform
def moe_dn_stage(c):
    """Stage the MID (fp8 + codes) of this CTA's down experts (<= 3) in LDS: every load issued first (branch-free; the
    rows past an expert's pick count are zeroed by a mask)."""
    t, b, sm = c["t"], c["b"], c["sm"]
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    Ud = dn_nuni(c, nuni) * NDN
    d0 = ufl((b * Ud) // CTAS)
    x0 = d0 // NDN
    NCH = MAXTOK * KMID // 16   # 640 16-byte chunks a slot
    pend = []
    for sl in range_constexpr(MSLOT):
        ui = fx.min(x0 + sl, nuni - 1)
        e = hx.lload(sm + O_UNI + ui * 4, I32)
        n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
        for k in range_constexpr((NCH + 255) // 256):
            i = fx.min(t + 256 * k, I32(NCH - 1))
            tok = i // (KMID // 16)
            cc = i % (KMID // 16)
            v = hx.gload(c["mid8"] + (i64(ui) * MAXTOK + i64(tok)) * MROW + i64(cc * 16), I32, 4)
            m = (tok < n).select(I32(-1), I32(0))
            pend.append((sm + O_MQ + (sl * MAXTOK + tok) * KMID + cc * 16, v, m))
        tok = fx.min(t, I32(MAXTOK * DNU - 1)) // DNU
        cc = fx.min(t, I32(MAXTOK * DNU - 1)) % DNU
        cv = hx.gload(c["midc"] + (i64(ui) * MAXTOK + i64(tok)) * CROW + i64(cc * 4), I32)
        pend.append((sm + O_MQS + ((sl * MAXTOK + tok) * DNU + cc) * 4, cv, (tok < n)))
    for (dst, v, m) in pend:
        if fx.const_expr(isinstance(v, fx.Vector)):
            hx.lstore(dst, fx.Vector.from_elements([v[j] & m for j in range(4)], I32), align=16)
        else:
            hx.lstore(dst, m.select(v, I32(0x01010101)))
    hx.bar()


@ASTRewriter.transform
def moe_dn(c):
    """This wave's down tiles: a contiguous eighth [wt0, wt1) of the CTA's range (<= 2 experts), split at its (<= 1)
    expert boundary into segments. B (the MID of the segment's expert, 5 K steps) is held in registers: re-reading it
    from LDS for every tile made the down LDS-bandwidth bound; one B set a segment (85 VGPRs, not 2 + a
    16-dword select a K step), so more down tiles can be in flight (the down is in-flight bound). Per
    (row, pick) partials to out."""
    w, l, b, sm = c["w"], c["l"], c["b"], c["sm"]
    tl = l % 16
    lo = lane_offs(l, False)
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    Ud = dn_nuni(c, nuni) * NDN
    d0 = ufl((b * Ud) // CTAS)
    d1 = ufl(((b + 1) * Ud) // CTAS)
    x0 = d0 // NDN
    wt0 = d0 + (w * (d1 - d0)) // 8
    wt1 = d0 + ((w + 1) * (d1 - d0)) // 8
    last = fx.max(wt1 - 1, wt0)
    uiA = fx.min(wt0, d1 - 1) // NDN
    uiB = fx.min(last, d1 - 1) // NDN

    def bset(ui):
        sl = ui - x0
        mrow = sm + O_MQ + (sl * MAXTOK + tl) * KMID
        return [(ldb_l(mrow, ks, l), hx.lload(sm + O_MQS + ((sl * MAXTOK + tl) * DNU + ks) * 4, I32)) for ks in range(DNU)]

    def loads(inf):
        tile, ui, tt, e = inf
        ex = i64(pslot(e, sm))
        wb = c["w2"] + ex * W2_E + i64(tt) * W2_TS
        sb = c["s2"] + ex * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
        return [lda_k(wb, sb, lo, l, ks) for ks in range(DNU)]

    PD = DN_PD
    bnd = (uiA + 1) * NDN
    nseg = (uiB != uiA).select(I32(2), I32(1))
    for s in range(nseg):
        ts = (s == 0).select(wt0, fx.max(bnd, wt0))
        te = (s == 0).select(fx.min(wt1, bnd), wt1)
        B = bset((s == 0).select(uiA, uiB))

        def stinfo(j):
            tile = ts + j
            tc = fx.min(fx.min(tile, fx.max(te - 1, ts)), d1 - 1)
            ui = tc // NDN
            tt = tc % NDN
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            return tile, ui, tt, e

        infos = []
        ops = []
        for k in range_constexpr(PD):
            infos.append(stinfo(I32(k)))
            ops.append(loads(infos[k]))
            sched_barrier()
        # PD fixed register slots (loop unrolled by PD): slot k computes tile j*PD + k, then is refilled with
        # tile (j+1)*PD + k -- no ring shift through loop-carried registers (that waited for the next tile too)
        for j in range((te - ts + PD - 1) // PD):
            for k in range_constexpr(PD):
                tile, ui, tt, e = infos[k]
                n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
                acc = fx.Vector.filled(8, 0.0, F32)
                for ks in range_constexpr(DNU):
                    bv, sb = B[ks]
                    aq = ops[k][ks]
                    acc = wmma_fp4(avec(aq), aq[2], bv, sb, acc)
                ni = stinfo(j * PD + k + PD)
                infos = infos[:k] + [ni] + infos[k + 1:]
                ops = ops[:k] + [loads(ni)] + ops[k + 1:]
                sched_barrier()
                if (tile < te) & (tl < n):
                    pk = hx.lload(sm + O_LST + (e * MAXTOK + tl) * 4, I32)
                    wt = hx.lload(sm + O_WTS + pk * 4, F32)
                    # routed partials as bf16 [NP][H] (half the stores: a hot expert's 16-pick tiles were store-bound)
                    op = c["out"] + (i64(pk) * H + i64(tt * 16 + (l // 16) * 8)) * 2
                    ov = [(acc[jj] * wt).to(fx.BFloat16) for jj in range(8)]
                    _stx(op, fx.Vector.from_elements(ov, fx.BFloat16))



@ASTRewriter.transform
def moe_dn_shared(c):
    """The FP8 shared expert's down: its NCH * 320 tiles split evenly over the CTAs (all of them, or the dedicated ones:
    c["dn8_bi"] / c["dn8_nct"]), one tile a wave (<= 8 a CTA); B (MID) straight from the global scratch (written before
    the UG -> DN handoff, or counted done among the dedicated CTAs)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    NP = c["NP"]
    NCH = (NP // c["topk"] + MAXTOK - 1) // MAXTOK
    Us = NCH * NDN
    hx.get(c["ugflag"] + i64(SHFLAG0 + fx.min(l, I32(NCH * NUG - 1))) * 8, c["ugtag"], 7)   # the shared MID flags (ug_shared_fin on CTAs < NSHU)
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    bi = c.get("dn8_bi", b)
    nct = c.get("dn8_nct", CTAS)
    d0 = (bi * Us) // nct
    d1 = ((bi + 1) * Us) // nct
    for it in range(fx.max((d1 - d0 - w + 7) // 8, I32(0))):
        tile = d0 + w + it * 8
        k = tile // NDN
        tt = tile % NDN
        ui = (I32(SHS0) + k) if sh_early(NCH) else nuni - NCH + k
        n = fx.min(I32(c["NP"] // c["topk"]) - MAXTOK * k, I32(MAXTOK))   # (as ug_shared8: not the LDS count)
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(tl)) * MROW
        crow = c["midc"] + (i64(ui) * MAXTOK + i64(tl)) * CROW
        base = c["shplane"] + (i64(NUG * UGU) + i64(tt) * DNU) * UNIT8
        acc = fx.Vector.filled(8, 0.0, F32)
        ra = lda8(base, l)
        rb = ldb_g(mrow, crow, 0, l)
        for ks in range(DNU):   # a runtime loop (layer-loop code size), the next K step issued first
            nk = fx.min(ks + 1, I32(DNU - 1))
            na = lda8(base + i64(nk) * UNIT8, l)
            nb = ldb_g(mrow, crow, nk, l)
            acc = wmma_fp8(avec8(ra), ra[4], rb[0], rb[1], acc)
            ra = na
            rb = nb
        if tl < n:
            pk = NP + MAXTOK * k + tl
            op = c["out"] + (i64(pk) * H + i64(tt * 16 + (l // 16) * 8)) * 4
            _stx(op, fx.Vector.from_elements([acc[jj] for jj in range(4)], F32))
            _stx(op + i64(16), fx.Vector.from_elements([acc[jj] for jj in range(4, 8)], F32))
        hx.wait_storecnt0()   # this tile counted in its 128-col block (8 shared tiles a block, NCH chunks)
        if fx.const_expr("dnf" in c):   # the shared tile's LL flag: (block tt // 8, chunk k, tile tt % 8)
            if l == 0:
                hx.put(c["dnf"] + i64((tt // 8) * c["dnstr"] + c["dnmaxu"] + k * 8 + tt % 8) * 8, I32(0), c["dntag"])
        else:
            if l == 0:
                hx.atomic_add(c["dnblk"] + i64(tt // 8) * 4, 1)




def _rv_wmax(v):   # (the router's wave max: front imports moe, so a call-time import)
    from atom.models.deepseek_v41.mono.gfx1250.kernels.front import _wmax
    return _wmax(v)


# ==============================================================================================================
# (merged from moe_v3.py)
# (fx-v3) The FFN / MoE block as TileRT's mega_afm organizes it (design 7: F0 / H / I / G / G' / J), TP4, c1.
# 
# Routed CTAs (240: b < 144 and b >= 160): i = b (< 144) or b - 16, row r = i // 40, slice s = i % 40 (rows >= TR idle).
#   F0   this row's x only: the 160 owners' flags, x1 row r + its 160 square-sum partials -> rstd -> MXFP8 in LDS (1 row)
#   top  wave 0: row r's 384 LL scores + bias -> its 6 picks (ids: the top-k or the fixed route table) + weights -> LDS
#   UG   row r's 108 groups (pick k, 32-col group g): CTA s groups [108 s / 40, 108 (s + 1) / 40), wave w the tile w % 4 of
#        group w // 4 (+ 2 a round), full K; the 4 tiles meet in LDS, SwiGLU + MXFP8 -> MID slot r * 6 + k, one LL flag
#   DN   hidden cols [128 s, 128 s + 128): wave k < 6 the row's pick k (8 tiles x 5 K steps, its first two tiles issued
#        before the wait for the pick's 18 group flags), wave 6 the shared expert (FP8) of row r (its 18 flags); x the
#        route weight, the 7 partials summed in fixed order in LDS -> 128 bf16
#   J    the 128-col partial pushed as tagged 16-byte words {w0, tag, w1, tag} to the TP ranks' receive regions [r][s]
# Shared CTAs 144..159: x8 of all TR rows (x8_self), the FP8 shared UG's 72 16-row tiles evenly (CTA j: tiles
#   [72 j / 16, 72 (j + 1) / 16), 4 or 5), K over the 8 waves, SwiGLU -> bf16 LL words of the rows' act (c["shact"]);
#   the down's shared wave quantizes the row (ug_epilogue's MXFP8, bit-identical).
# Owners b < 160 (recv_owner): their 32 cols of every row: the 4 ranks' words summed in rank order 0..3 -> y2.

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


NRC, NSC, SC0 = 40, 16, 144        # routed CTAs a row, shared CTAs, the first shared CTA
NG = TOPK * NUG                    # 108 UG groups a row
CTAS_R = 240                       # routed CTAs
DRED = 254000                      # LDS: the down's 7 x 128 f32 partials, then 64 packed words
SHDL = 110000                      # LDS: this CTA's shared-expert down slice (8 tiles x 5 K steps x UNIT8 = 87040 B)
NSHD = 8 * DNU * UNIT8 // 16       # its 16-byte chunks
DNPD = 3                           # routed down tiles in flight a wave (2: with the body's waves_per_eu 4, step.WAVES_PER_EU)
DNPRE = 2                          # (dnpre, gradient) K units of the last in-flight tile issued before the MID wait (DNU: all), the rest after it
TP_TG = 40960
KB = 8                             # UG K steps in flight a wave
SHT, SHT_MAX = 4 * NUG, -(-4 * NUG // NSC)          # the shared UG's 72 16-row tiles (8 gate + 8 up rows = 8 MID cols); tiles a shared CTA (4, 5)
SHACT = 16384                      # the rows' shared act LL words [TR][288] (bf16 pairs) past the MoE flags (mflag + SHACT)
SHA_R, SHA_NB, SHA_SL = 4096, 8, 2304   # (shA) the shared UG's async A rings past c["sm"]: 8 waves x SHA_NB slots
assert SHA_R + 8 * SHA_NB * SHA_SL <= 160000
SHAL = 198000                      # LDS (down CTA): the row's shared MID row (fp8 [640], then codes [20] at SHAL + 640)
# Waves 0..2's rings must sit below O_WTS (the route weights: a ring over it overwrote them, TP8: O_WTS = 49264 is below the 3rd
# ring's end 2816 + 3 * 16384; TP4: 61936 is not). N1 rings fit there; the others go past the shared-down slice SHDL (the TP8 slice
# is 3 K units, the TP4 one 5: the TP8 SHDL ends at 162224), below SHAL.
UGT_N1 = min(3, (O_WTS - UGT_R1) // UGT_WB)
UGT_RX = (SHDL + 8 * DNU * UNIT8 + 1023) // 1024 * 1024
assert UGT_N1 == 3 or UGT_RX + (3 - UGT_N1) * UGT_WB <= SHAL, (UGT_N1, UGT_RX)
assert UGT_R1 + UGT_N1 * UGT_WB <= O_WTS and UGT_R1 >= O_LST


def rslot(b):
    """(row, slice) of routed CTA b (b in 144..159: the shared CTAs, row 99)."""
    i = (b < SC0).select(b, b - NSC)
    return (b >= SC0) & (b < SC0 + NSC), i // NRC, i % NRC


@ASTRewriter.transform
def f0_row(c, r):
    """This CTA's LDS x8 (row 0) = MXFP8 of bf(x1[r] rstd nw) (x8_self's arithmetic, one row)."""
    t, w, l, sm = c["t"], c["w"], c["l"], c["sm"]
    NV = [hx.gload(c["nw"] + i64(fx.min(t, I32(159)) * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
    hx.wait_flags(c["pflag"], 160, c["ptag"], w, l, 13, backoff=True)
    hx.bar()
    if w == 0:
        pv = [hx.gload(c["part2"] + i64(((l + 32 * k) * 8 + r) * 32 + 25) * 4, F32) for k in range(5)]
        s = F32(0.0)
        for k in range_constexpr(5):
            s = s + pv[k]
        for o in range_constexpr(5):
            s = s + s.shuffle_xor(16 >> o, 32)
        if l == 0:
            hx.lstore(sm + X8LS + 1024, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    if t < 160:
        rs = hx.lload(sm + X8LS + 1024, F32)
        xv = [hx.gload(c["x1g"] + i64(r * H + t * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        vals = [bf((xv[h][e].to(F32) * rs) * NV[h][e].to(F32)).to(F32) for h in range(4) for e in range(8)]
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(vals[e]))
        code = e8m0_of(am)
        words = q8words(vals, inv_pow2(code))
        hx.lstore(sm + X8LO + t * 32, fx.Vector.from_elements(words[:4], I32), align=16)
        hx.lstore(sm + X8LO + t * 32 + 16, fx.Vector.from_elements(words[4:], I32), align=16)
        hx.lstore(sm + X8LS + t, code.to(fx.Int8))
        if fx.const_expr(_q8t(c)):
            c4 = ((fx.max(am, F32(6.0 * 2.0 ** -126)) * F32(1.0 / 6.0)).bitcast(I32) + I32(0x7FFFFF)) >> 23
            w4 = []
            for h4 in range_constexpr(4):
                w4.append(rocdl.cvt_scalef32_pk8_fp4_f32(I32.ir_type, hx._v(fx.Vector.from_elements(vals[8 * h4:8 * h4 + 8], F32)), hx._v((c4 << 23).bitcast(F32))))
            hx.lstore(sm + X4LO + t * 16, fx.Vector.from_elements([I32(x) for x in w4], I32), align=16)
            hx.lstore(sm + X4LS + t, c4.to(fx.Int8))
    hx.bar()



@ASTRewriter.transform
def shdn_prefetch(c, s):
    """(TileRT H: waves 1..6 during the top-k) the shared expert's down slice of cols [128 s, + 128) (one contiguous
    87 KB span of the plane) -> LDS SHDL; every load issued, then the stores."""
    t, sm = c["t"], c["sm"]
    src = c["shplane"] + (i64(NUG * UGU) + i64(s * 8 * DNU)) * UNIT8
    NIT = (NSHD + 255) // 256
    for k in range_constexpr(NIT):   # (S2 oa2) async copies, waited in ug_union (round 0, before its epilogue barrier)
        if t + 256 * k < NSHD:
            hx.async_to_lds_b128(src + i64(t + 256 * k) * 16, sm + SHDL + (t + 256 * k) * 16, 1)


def lda8_l(u, l):
    """lda8 from an LDS unit at byte offset u."""
    p = u + l * 64
    return (hx.lload(p, I32, 4, align=16), hx.lload(p + 16, I32, 4, align=16), hx.lload(p + 32, I32, 4, align=16),
            hx.lload(p + 48, I32, 4, align=16), hx.lload(u + 2048 + l * 4, I32))



def pick_id(c, k):
    """Row r's pick k: the top-k's (LDS slot k) or the fixed route table's."""
    if fx.const_expr(c["ids_lds"]):
        return hx.lload(c["sm"] + O_PID + (c["row"] * c.get("ktop", TOPK) + k) * 4, I32)
    return hx.gload(c["ids"] + i64(c["row"] * c.get("ktop", TOPK) + k) * 4, I32)



@ASTRewriter.transform
def dn_row(c, s):
    """Row r's down of hidden cols [128 s, + 128): wave k < 6 pick k, wave 6 the shared expert; the 7 partials summed
    in order in LDS -> 64 packed bf16 words at DRED + 7 * 512. c["h16"] (the 16-wave CTA: every wave 0..15 here, the
    helpers woken by the caller): wave w and helper w + 8 the same pick / shared expert, tiles 0..3 / 4..7 (4 a wave,
    DNPD in flight: the pick's chain past its MID row half as long); the main wave polls the MID row / shared act into
    LDS as before and tags it, its helper waits the LDS tag (no second poller on the memory system). Every tile's WMMA
    chain, partial and slot as before (bit for bit)."""
    t, w, l, sm, r = c["t"], c["w"], c["l"], c["sm"], c["row"]
    KT = c.get("ktop", TOPK)   # (draft: top-3; wave KT = the shared expert)
    tl = l % 16
    H16 = "h16" in c
    NT = 8 - 4 * int(H16)   # tiles a wave
    wr = w                  # the wave's role (pick wr / the shared expert) and its first tile
    j0 = 0
    if fx.const_expr(H16):
        wr = w % 8
        j0 = (w // 8) * 4
    if fx.const_expr(H16):
        ws = hx.wave_s()
    if wr < KT:
        lo = lane_offs(l, False)
        p = r * KT + wr
        e = pick_id(c, wr)
        wt = hx.lload(sm + O_WTS + p * 4, F32)
        # (union UG) the pick's union entry ui (O_UNI[ui] == e) and its token slot pos (O_LST[e][pos] == p)
        if fx.const_expr("udir" in c):
            ui, pos = uni_pos(c, e, p)
        else:
            nun = hx.lload(sm + O_NUNI, I32)
            ua = ((hx.lload(sm + O_UNI + l * 4, I32) == e) & (l < nun)).select(l, I32(-1))
            ub = ((hx.lload(sm + O_UNI + fx.min(l + 32, I32(NEX - 1)) * 4, I32) == e) & (l + 32 < nun)).select(l + 32, I32(-1))
            ui = ufl(_rv_wmax(fx.max(ua, ub)))
            ne_ = hx.lload(sm + O_CNT + e * 4, I32)
            pa = ((hx.lload(sm + O_LST + (e * MAXTOK + l % 16) * 4, I32) == p) & (l % 16 < ne_)).select(l % 16, I32(-1))
            pos = ufl(_rv_wmax(pa))

        def tile_loads(j, k0=0, k1=DNU):
            tt = s * 8 + j0 + j
            wb = c["w2"] + i64(e) * W2_E + i64(tt) * W2_TS
            sb = c["s2"] + i64(e) * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
            return [lda_k(wb, sb, lo, l, ks) for ks in range(k0, k1)]

        ops = [tile_loads(j) for j in range(DNPD - 1)] + [tile_loads(DNPD - 1, 0, DNPRE)]   # (dnpre) the last tile part
        if fx.const_expr("udir" in c):   # the pick's MID row from its LL words -> this wave's LDS row
            pal = sm + PAL + wr * PALW
            if fx.const_expr(H16):   # (the pick's main wave polls it, its helper waits the row's LDS tag)
                if ws < 8:
                    mid_ll(c, mid_row(c, ui, pos), l, pal)
                    lds_tag_put(sm + DFL + wr * 4, c["mtag"], l)
                else:
                    lds_tag_wait(sm + DFL + wr * 4, c["mtag"])
            else:
                mid_ll(c, mid_row(c, ui, pos), l, pal)
            B = [(ldb_l(pal, ks, l), hx.lload(pal + MROW + ks * 4, I32)) for ks in range(DNU)]
        else:
            hx.get(c["mflag"] + i64(ui * NUG + fx.min(l, I32(NUG - 1))) * 8, c["mtag"], 7)
            mrow = c["mid8"] + i64(ui * MAXTOK + pos) * MROW
            crow = c["midc"] + i64(ui * MAXTOK + pos) * CROW
            B = [ldb_g(mrow, crow, ks, l) for ks in range(DNU)]
        if fx.const_expr(DNPRE < DNU):   # (dnpre) the last in-flight tile's other K units, after the MID wait
            ops = ops[:DNPD - 1] + [ops[DNPD - 1] + tile_loads(DNPD - 1, DNPRE, DNU)]
        sched_barrier()
        for j in range_constexpr(NT):
            aq = ops[j % DNPD]
            acc = fx.Vector.filled(8, 0.0, F32)
            for ks in range_constexpr(DNU):
                acc = wmma_fp4(avec(aq[ks]), aq[ks][2], B[ks][0], B[ks][1], acc)
            if fx.const_expr(j + DNPD < NT):
                ops = ops[:j % DNPD] + [tile_loads(j + DNPD)] + ops[j % DNPD + 1:]
            sched_barrier()
            if tl == 0:   # token 0: cols j * 16 + (l // 16) * 8 + jj, the pick's weighted bf16 partial
                hx.lstore(sm + DRED + (wr * 128 + (j0 + j) * 16 + (l // 16) * 8) * 4,
                          fx.Vector.from_elements([(acc[jj] * wt).to(BF16).to(F32) for jj in range(8)], F32), align=16)
    if wr == KT:   # the shared expert (FP8) of row r: its MXFP8 MID row made here from the shared act (sh_act_q8)
        if fx.const_expr(H16):
            if ws < 8:
                sh_act_q8(c, r, l, sm)
                lds_tag_put(sm + DFL + KT * 4, c["mtag"], l)
            else:
                lds_tag_wait(sm + DFL + KT * 4, c["mtag"])
        else:
            sh_act_q8(c, r, l, sm)
        B = [(ldb_l(sm + SHAL, ks, l), hx.lload(sm + SHAL + MROW + ks * 4, I32)) for ks in range(DNU)]
        for j in range(NT):
            ra = [lda8_l(sm + SHDL + ((j0 + j) * DNU + ks) * UNIT8, l) for ks in range(DNU)]
            acc = fx.Vector.filled(8, 0.0, F32)
            for ks in range_constexpr(DNU):
                acc = wmma_fp8(avec8(ra[ks]), ra[ks][4], B[ks][0], B[ks][1], acc)
            if tl == 0:
                hx.lstore(sm + DRED + (KT * 128 + (j0 + j) * 16 + (l // 16) * 8) * 4,
                          fx.Vector.from_elements([acc[jj] for jj in range(8)], F32), align=16)
    if fx.const_expr(H16):
        hx.bar_all()
    else:
        hx.bar()
    if t < 64:   # 2 cols a thread: the 6 picks in order, then the shared row -> bf16 pair
        lo2 = [hx.lload(sm + DRED + (k * 128 + 2 * t) * 4, F32, 2) for k in range(KT + 1)]
        a0 = lo2[0][0]
        a1 = lo2[0][1]
        for k in range_constexpr(1, KT + 1):
            a0 = a0 + lo2[k][0]
            a1 = a1 + lo2[k][1]
        wd = a0.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (a1.to(BF16).bitcast(fx.Int16).to(I32) << 16)
        hx.lstore(sm + DRED + 7 * 512 + t * 4, wd)
    if fx.const_expr(H16):
        if ws < 8:   # (the helpers are done: back to their park)
            hx.bar()
    else:
        hx.bar()


@ASTRewriter.transform
def push_row(c, s, region, tag):
    """The row's 128-col partial (64 words) as 32 tagged 16-byte words to the TP ranks' region [r][s] (own rank too)."""
    t, sm, r, rank = c["t"], c["sm"], c["row"], c["rank"]
    if t < 32:
        w0 = hx.lload(sm + DRED + 7 * 512 + (2 * t) * 4, I32)
        w1 = hx.lload(sm + DRED + 7 * 512 + (2 * t + 1) * 4, I32)
        v = fx.Vector.from_elements([w0, I32(tag), w1, I32(tag)], I32)
        slot = (r * NRC + s) * 32 + t
        for o in range_constexpr(D.TP):
            hx.gstore(c["recv"][o] + (i64((region * D.TP) * TP_TG) + i64(rank * TP_TG) + i64(slot)) * 16, v, nt=True)


@ASTRewriter.transform
def recv_owner(c, region, tag, TR):
    """Owner b < 160: its 32 cols of every row from the TP ranks' pushes, summed in rank order -> y2 (bf16)."""
    t, b, rank = c["t"], c["b"], c["rank"]
    if t < TR * 8:
        r = t // 8
        q = t % 8
        slot = (r * NRC + b // 4) * 32 + 8 * (b % 4) + q
        gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(slot)) * 16 for o in range(D.TP)]
        t0 = fx.Int64(0)   # (C2 stopiter) a round count, not the clock
        ts_w = fx.Int64(0)   # (C2b) wall start, read at round 256
        el_w = fx.Int64(0)   # (C2b) wall elapsed, every 256th round
        got = [hx.gload(gp, I32, 4, nt=True) for gp in gps]
        bad = I32(0)
        for o in range_constexpr(D.TP):
            bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
        st = I32(0)
        while (bad != 0) & (el_w < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
            hx.s_sleep(0)
            t0 = t0 + fx.Int64(1)
            ts_w = hx._wall_start(ts_w, t0)
            el_w = hx._wall_el(el_w, t0, ts_w)
            st = hx._stop_due_n(st, t0)
            got = [hx.gload(gp, I32, 4, nt=True) for gp in gps]
            bad = I32(0)
            for o in range_constexpr(D.TP):
                bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
        hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
        for h in range_constexpr(2):
            sl = F32(0.0)
            sh = F32(0.0)
            for o in range_constexpr(D.TP):
                wv = got[o][2 * h]
                sl = sl + (wv << 16).bitcast(F32)
                sh = sh + (wv & I32(-65536)).bitcast(F32)
            wq = sl.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh.to(BF16).bitcast(fx.Int16).to(I32) << 16)
            if fx.const_expr("ylds" in c):   # (seam) the owner's own post reads it: LDS [TR][32] bf16, no global round trip
                hx.lstore(c["ylds"] + (r * 32 + 4 * q + 2 * h) * 2, wq)
            else:
                hx.stx_dev(c["ytgt"] + (i64(r) * H + i64(b * 32 + 4 * q + 2 * h)) * 2, wq)


@ASTRewriter.transform
def recv_owner_s(c, region, tag, TR):
    """(streaming) lane t of row wave r = t // 32 (column col = t % 32 of the owner's 32): polls the 8 ranks' words of its own column group, sums in rank order -> x (f32 of the bf16 y2), no LDS."""
    t, b, rank = c["t"], c["b"], c["rank"]
    x = F32(0.0)
    if t < TR * 32:
        r = t // 32
        col = t % 32
        q = col // 4
        e = col % 4
        slot = (r * NRC + b // 4) * 32 + 8 * (b % 4) + q
        gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(slot)) * 16 for o in range(D.TP)]
        t0 = fx.Int64(0)   # (C2 stopiter) a round count, not the clock
        ts_w = fx.Int64(0)   # (C2b) wall start, read at round 256
        el_w = fx.Int64(0)   # (C2b) wall elapsed, every 256th round
        got = [hx.gload(gp, I32, 4, nt=True) for gp in gps]
        bad = I32(0)
        for o in range_constexpr(D.TP):
            bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
        st = I32(0)
        while (bad != 0) & (el_w < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
            hx.s_sleep(0)
            t0 = t0 + fx.Int64(1)
            ts_w = hx._wall_start(ts_w, t0)
            el_w = hx._wall_el(el_w, t0, ts_w)
            st = hx._stop_due_n(st, t0)
            got = [hx.gload(gp, I32, 4, nt=True) for gp in gps]
            bad = I32(0)
            for o in range_constexpr(D.TP):
                bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
        hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
        sm_ = F32(0.0)
        for o in range_constexpr(D.TP):
            wv = (e < 2).select(got[o][0], got[o][2])
            v = ((e % 2) == 0).select((wv << 16).bitcast(F32), (wv & I32(-65536)).bitcast(F32))
            sm_ = sm_ + v
        x = sm_.to(BF16).to(F32)
    return x


def _pk_bf2(a, b):
    """Two bf16-exact f32 (silu_clamp's outputs) as one bf16 pair word (a low)."""
    return a.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (b.to(BF16).bitcast(fx.Int16).to(I32) << 16)


@ASTRewriter.transform
def shared_ug(c, j, TR):
    """Shared CTA j: the FP8 shared UG's 16-row tiles [72 j / 16, 72 (j + 1) / 16) (4 or 5: the 72 tiles evenly; groups
    j, j + 16 put two groups on CTAs 144 / 145, ~5 us past the others, and every row's down waited for them) for the TR
    rows, K steps 5 w .. 5 w + 4 a wave (each tile's 5-WMMA chain as before), the 8 wave partials summed in wave order
    (LDS), wave q the epilogue of tile q: silu_clamp (bf16-rounded) of token l's 8 cols -> 4 bf16 pair LL words
    c["shact"] [l][4 tp ..] (lanes l < TR). The down's shared wave makes the MXFP8 MID row from them (sh_act_q8)."""
    assert SHACT + TR * SHW * 8 <= 36864   # (below the stage_Apub flags of the same 40 KB half, step.pub)
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    rowx = fx.min(tl, I32(TR - 1))
    D1 = c.get("ktop", TOPK) != TOPK   # (S5 h24) draft: 72 workers, one tile each (t0 = j)
    RW = "s5rw" in c                   # a routed worker (its ring in its UG slot, B from the global x8)
    SMX = 1 if D1 else SHT_MAX
    NBX = 7 if RW else SHA_NB
    if fx.const_expr(D1):
        t0 = j
        t1 = j + 1
    else:
        t0 = (SHT * j) // NSC
        t1 = (SHT * (j + 1)) // NSC
    tid = [fx.min(t0 + q, t1 - 1) for q in range(SMX)]   # (a 4-tile CTA's 5th: its last tile again, not stored)
    base = [c["shplane"] + i64((tid[q] // 4) * UGU) * UNIT8 for q in range(SMX)]
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(SMX)]
    ks0 = w * 5
    ring = (sm + ugt_base(hx.wave_s())) if RW else (sm + SHA_R + w * (SHA_NB * SHA_SL))   # (shA) this wave's units, async_to_lds -> LDS, read back by lda8_l
    NU = 5 * SMX
    l7 = fx.min(l, I32(7))

    def sha_issue(iu):
        kq, qq = divmod(iu, SMX)
        u = base[qq] + (i64(ks0 + kq) * 4 + i64(tid[qq] % 4)) * UNIT8
        sl = ring + (iu % NBX) * SHA_SL
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(l * 16), sl + cq * 512 + l * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(l7 * 16), sl + 2048 + l7 * 16, 1)

    for iu0 in range_constexpr(min(NBX, NU)):
        sha_issue(iu0)
    for kk in range_constexpr(5):
        isd = min(NU, NBX + SMX * kk)   # units issued before this K step's
        ra = []
        for q in range_constexpr(SMX):
            iu1 = kk * SMX + q
            rocdl.s_wait_asynccnt((isd - iu1 - 1) * 5)
            ra.append(lda8_l(ring + (iu1 % NBX) * SHA_SL, l))
        llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
        for q in range_constexpr(SMX):
            iu2 = kk * SMX + q
            if fx.const_expr(iu2 + NBX < NU):
                sha_issue(iu2 + NBX)
        if fx.const_expr(RW):   # (S5 h24) the routed worker: B from the global x8 rows (X8LO is dead in its UG)
            bq, bs = ldb_g(c["x8"] + i64(rowx) * H, c["xs"] + i64(rowx) * (H // 32), ks0 + kk, l)
        else:
            p = sm + X8LO + rowx * H + (ks0 + kk) * 128 + (l // 16) * 16
            parts = [hx.lload(p + cc * 32, I32, 4, align=16) for cc in range(4)]
            bq = fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32)
            bs = hx.lload(sm + X8LS + rowx * (H // 32) + (ks0 + kk) * 4, I32)
        acc = [wmma_fp8(avec8(ra[q]), ra[q][4], bq, bs, acc[q]) for q in range(SMX)]
    hx.bar()
    for q in range_constexpr(SMX):
        ow = sm + O_RED8 + ((w * SMX + q) * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc[q][i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc[q][i] for i in range(4, 8)], F32), align=16)
    hx.bar()
    if (w < SMX) & (t0 + w < t1):
        tot = fx.Vector.filled(8, 0.0, F32)
        for ww in range(8):
            orr = sm + O_RED8 + ((ww * SMX + w) * 32 + l) * 32
            lo = hx.lload(orr, F32, 4, align=16)
            hi = hx.lload(orr + 16, F32, 4, align=16)
            tot = fx.Vector.from_elements([tot[i] + lo[i] for i in range(4)] + [tot[i + 4] + hi[i] for i in range(4)], F32)
        x = []
        for i in range_constexpr(8):
            gv = tot[i]
            uv = gv.shuffle_xor(16, 32)
            x.append(silu_clamp(gv, uv))
        if l < TR:
            a = c["shact"] + i64(l * SHW + (t0 + w) * 4) * 8
            hx.put2(a, _pk_bf2(x[0], x[1]), _pk_bf2(x[2], x[3]), c["mtag"])
            hx.put2(a + i64(16), _pk_bf2(x[4], x[5]), _pk_bf2(x[6], x[7]), c["mtag"])


PAL, PALW = 199168, MROW + CROW             # (udir) LDS: a pick wave's MXFP8 MID row (fp8 [640], codes [20] at + 640), between SHAL and X8LO
DFL = PAL + 6 * PALW                # (16-wave dn_row) LDS: a role's MID row in LDS, tagged (int [8])
LTW = 1 << 20                       # its wait's s_sleep rounds cap (the main wave's own poll is bounded: POLL_TICKS)


@ASTRewriter.transform
def lds_tag_put(a, tag, l):
    """(16-wave dn_row, the main wave) its LDS MID row written (this wave's LDS stores in order): the tag word at a."""
    hx.fence_release("workgroup")
    if l == 0:
        hx.lstore(a, tag, scope="workgroup")


@ASTRewriter.transform
def lds_tag_wait(a, tag):
    """(16-wave dn_row, the helper) wait for the main wave's LDS tag at a (LDS reads + s_sleep, no clock; bounded)."""
    n = I32(0)
    while (hx.lload(a, I32, scope="workgroup") != tag) & (n < I32(LTW)):
        hx.s_sleep(1)
        n = n + 1
    hx.fence_acquire("workgroup")


def mid_row(c, ui, p):
    """(udir) the LL MID row of union entry ui, token slot p (slots < TR): 18 blocks of 8 MXFP8 words + its code word, each
    an LL word (8 B, the layer's 32-bit mtag)."""
    return c["mid8"] + (i64(ui * (c["NP"] // c["topk"])) + i64(p)) * (NUG * 72)


@ASTRewriter.transform
def mid_ll(c, ad, l, dst):
    """(udir) lane l < 18 polls block l of the LL MID row at ad (its 8 words + code word, tag c["mtag"]) -> LDS dst [32 l ..]
    and its e8m0 code -> dst + 640 + l; lanes 18, 19: the down's K pad (zeros, code 1) -- the bytes the global MID row /
    codes had."""
    if l < NUG:
        a = ad + i64(l * 72)
        t0 = I64(0)
        pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
        bad = I32(0)
        for k in range_constexpr(9):
            bad = bad | (pg[k][1] != c["mtag"]).select(I32(1), I32(0))
        while (bad != 0) & (t0 < I64(hx.POLL_ITERS)):
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
            bad = I32(0)
            for k in range_constexpr(9):
                bad = bad | (pg[k][1] != c["mtag"]).select(I32(1), I32(0))
        hx.lstore(dst + l * 32, fx.Vector.from_elements([pg[k][0] for k in range(4)], I32), align=16)
        hx.lstore(dst + l * 32 + 16, fx.Vector.from_elements([pg[k][0] for k in range(4, 8)], I32), align=16)
        hx.lstore(dst + MROW + l, pg[8][0].to(fx.Int8))
    if (l >= NUG) & (l < KCODES):
        zv = fx.Vector.from_elements([I32(0)] * 4, I32)
        hx.lstore(dst + l * 32, zv, align=16)
        hx.lstore(dst + l * 32 + 16, zv, align=16)
        hx.lstore(dst + MROW + l, I32(1).to(fx.Int8))


@ASTRewriter.transform
def sh_act_q8(c, r, l, sm):
    """(the down's shared wave) lane l < 18: block l of row r's shared act (16 LL words: tiles 4 l .. 4 l + 3) polled,
    then ug_epilogue's MXFP8 of the 32 values (same amax / e8m0 / cvt) -> LDS SHAL [32 l ..] + code SHAL + 640 + l;
    lanes 18, 19: the down's K pad (zeros, code 1)."""
    if l < NUG:
        ad = c["shact"] + i64(r * SHW + l * 16) * 8
        t0 = I64(0)
        pg = [hx.peek(ad + i64(8 * k)) for k in range(16)]
        bad = I32(0)
        for k in range_constexpr(16):
            bad = bad | (pg[k][1] != c["mtag"]).select(I32(1), I32(0))
        while (bad != 0) & (t0 < I64(hx.POLL_ITERS)):
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            pg = [hx.peek(ad + i64(8 * k)) for k in range(16)]
            bad = I32(0)
            for k in range_constexpr(16):
                bad = bad | (pg[k][1] != c["mtag"]).select(I32(1), I32(0))
        v = []
        for k in range_constexpr(16):
            wd = pg[k][0]
            v.append((wd << 16).bitcast(F32))
            v.append((wd & I32(-65536)).bitcast(F32))
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(v[e]))
        code = e8m0_of(am)
        words = q8words(v, inv_pow2(code))
        hx.lstore(sm + SHAL + l * 32, fx.Vector.from_elements(words[:4], I32), align=16)
        hx.lstore(sm + SHAL + l * 32 + 16, fx.Vector.from_elements(words[4:], I32), align=16)
        hx.lstore(sm + SHAL + MROW + l, code.to(fx.Int8))
    if (l >= NUG) & (l < KCODES):
        zv = fx.Vector.from_elements([I32(0)] * 4, I32)
        hx.lstore(sm + SHAL + l * 32, zv, align=16)
        hx.lstore(sm + SHAL + l * 32 + 16, zv, align=16)
        hx.lstore(sm + SHAL + MROW + l, I32(1).to(fx.Int8))


@ASTRewriter.transform
def x8_pub(c, r, lr=0):
    """CTA (r, 0), or a shared CTA (x8_self: every row, LDS row lr = r): its LDS x8 row lr -> the global x8 row r
    (fx8 / fxs) + the row's LL flag (the union UG's B rows)."""
    t = c["t"]
    if t < 160:
        v0 = hx.lload(c["sm"] + X8LO + lr * H + t * 32, I32, 4, align=16)
        v1 = hx.lload(c["sm"] + X8LO + lr * H + t * 32 + 16, I32, 4, align=16)
        hx.stx_dev(c["x8"] + i64(r * H + t * 32), v0)
        hx.stx_dev(c["x8"] + i64(r * H + t * 32 + 16), v1)
    if t < 40:   # the 160 codes as 40 words
        hx.stx_dev(c["xs"] + i64(r * (H // 32) + t * 4), hx.lload(c["sm"] + X8LS + lr * (H // 32) + t * 4, I32))
    if fx.const_expr(_q8t(c)):
        TRq = c["NP"] // c["topk"]
        if t < 160:   # (ugbq) the MXFP4 row -> fx8 + TR * H + r * H / 2, its codes -> fxs + TR * H / 32 + r * H / 32
            hx.stx_dev(c["x8"] + i64(TRq * H + r * (H // 2) + t * 16), hx.lload(c["sm"] + X4LO + t * 16, I32, 4, align=16))
        if t < 40:
            hx.stx_dev(c["xs"] + i64(TRq * (H // 32) + r * (H // 32) + t * 4), hx.lload(c["sm"] + X4LS + t * 4, I32))
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.put(c["xflag"] + i64(r) * 8, I32(0), c["xtag"])


def udir_ok(TR, NP):
    """(c1) the union read straight from the top-k's counts / picks (no moe_union, no sorted lists): every expert has
    <= TR <= MAXTOK picks (no overflow chunk), the picks fit two lane chunks, and a wave >= TR is idle in the top-k
    (it waits the x8 row flags there)."""
    return TR <= MAXTOK and TR < 8 and NP <= 64


def uni_masks(c):
    """(udir) the routed union as lane masks (wave-uniform): chunk cc = experts 32 cc + l with a pick (O_CNT > 0), every
    chunk's count issued first; their popcounts (the shared pseudo-experts / overflow chunks not in the union)."""
    sm, l = c["sm"], c["l"]
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(c.get("rne", NE) // 32)]
    ms = [ballot(cn > 0) for cn in cns]
    return ms, [popc(m) for m in ms]


def uni_picks(c):
    """(udir) the top-k's pick ids (O_PID) in lane chunks: pick l + 32 k."""
    sm, l, NP = c["sm"], c["l"], c["NP"]
    return [hx.lload(sm + O_PID + fx.min(l + 32 * k, I32(NP - 1)) * 4, I32) for k in range((NP + 31) // 32)]


def uni_find(ms, pcs, ui, l):
    """(udir) union entry ui (uniform; experts in id order, as moe_union lists them) -> its expert: the chunk holding
    it by the scalar prefix counts, then its (ui - base)-th set lane (one ballot of the matching lane)."""
    base = I32(0)
    msel = I32(0)
    bsel = I32(0)
    csel = I32(0)
    for cc in range_constexpr(len(ms)):
        inn = (ui >= base) & (ui < base + pcs[cc])
        msel = inn.select(ms[cc], msel)
        bsel = inn.select(base, bsel)
        csel = inn.select(I32(32 * cc), csel)
        base = base + pcs[cc]
    hit = (((msel >> l) & 1) != 0) & (mbcnt(msel) == ui - bsel)
    return csel + popc(ballot(hit) - 1)


@ASTRewriter.transform
def uni_pick(c, e, pid, TR):
    """(udir) expert e's picks (pick order = moe_union's sorted list): its count n and lane token slot tl's pick (the tl-th;
    slots tl >= n: the first, as the list's padding read), scalar. (upc) each matching lane writes its pick index at its
    rank among the matches (mbcnt of the ballot) into a per-wave LDS scratch (O_RED8 + 128 w, the UG's amax words, free
    until the K loop ends), and lane tl reads word tl: one LDS round trip instead of a lowest-set-bit loop."""
    l, NP = c["l"], c["NP"]
    tl = l % 16
    scr = c["sm"] + O_RED8 + c["w"] * 128
    mm = [ballot((pid[k] == e) & (l + 32 * k < NP)) for k in range(len(pid))]
    n = I32(0)
    for m in mm:
        n = n + popc(m)
    base = I32(0)
    for k in range_constexpr(len(pid)):
        mt = (pid[k] == e) & (l + 32 * k < NP)
        rk = base + mbcnt(mm[k])
        if mt & (rk < I32(16)):
            hx.lstore(scr + rk * 4, l + 32 * k)
        base = base + popc(mm[k])
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    p0 = (n > 0).select(hx.lload(scr, I32), I32(0))
    pk = hx.lload(scr + tl * 4, I32)
    pk = (tl < n).select(pk, p0)
    return fx.min(n, I32(MAXTOK)), pk


def uni_pos(c, e, p):
    """(udir) pick p (expert e): its union entry ui (the experts with a pick and a smaller id) and its token slot pos
    (the expert's picks before p) -- moe_union's O_UNI / O_LST positions. (l opaque: no address shared with the UG's
    union reads, live across its K loop)"""
    sm, NP = c["sm"], c["NP"]
    l = hx.opaque_v(fx.thread_idx.x) % 32
    c = dict(c, l=l)
    ui = I32(0)
    for cc in range_constexpr(c.get("rne", NE) // 32):
        ui = ui + popc(ballot((hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) > 0) & (I32(32 * cc) + l < e)))
    pid = uni_picks(c)
    pos = I32(0)
    for k in range_constexpr(len(pid)):
        pos = pos + popc(ballot((pid[k] == e) & (l + 32 * k < p)))
    return ufl(ui), ufl(pos)


@ASTRewriter.transform
def ug_union(c, i, TR):
    """Routed CTA i (0..239): union groups [U i / 240, U (i + 1) / 240) (U = routed union entries x 18): 2 groups a
    round (waves 0..3 / 4..7, tile w % 4, full K), B = the expert's picks' x8 rows (global, after the TR row flags);
    the group epilogue -> MID slot ui (token slots = the expert's pick list), one LL flag (ui, g).
    c["udir"] (udir_ok): the top-k's barrier is the entry (the x8 row flags waited by an idle top-k wave before it), a
    wave's groups straight from the counts / picks (uni_find / uni_pick, scalar; no moe_union) -- the same ui / slots,
    bit for bit. c["u16"] (udir, the 16-wave CTA): the first round only -- a CTA's third / fourth group runs on the
    helpers alongside it (ug_union_help), not in a cold second round after it."""
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    UD = "udir" in c
    U16 = "u16" in c
    assert UD or not U16
    if fx.const_expr(UD):
        ms, pcs = uni_masks(c)
        pid = uni_picks(c)
        nr = I32(0)
        for pc in pcs:
            nr = nr + pc
        U = nr * NUG
    else:
        hx.wait_flags(c["xflag"], TR, c["xtag"], w, l, 10)
        hx.bar()
        nuni = ufl(hx.lload(sm + O_NUNI, I32))
        U = dn_nuni(c, nuni) * NUG
    if fx.const_expr(c.get("ktop", TOPK) != TOPK):   # (S5 h24) draft: U <= 240 -> CTA i does group i (packed)
        pkd = U <= I32(CTAS_R)
        u0 = pkd.select(fx.min(i, U), (U * i) // (CTAS_R))
        u1 = pkd.select(fx.min(i + 1, U), (U * (i + 1)) // (CTAS_R))
    else:
        u0 = (U * i) // (CTAS_R)
        u1 = (U * (i + 1)) // (CTAS_R)
    if fx.const_expr(UD):
        wq = ufl(w // 4)
    for rd in range_constexpr(1 if U16 else 2):
        G = u0 + rd * 2 + w // 4
        live = G < u1
        Gc = fx.max(fx.min(G, u1 - 1), I32(0))
        ui = Gc // NUG
        g = Gc % NUG
        if fx.const_expr(UD and rd == 0):
            e = uni_find(ms, pcs, fx.max(fx.min(u0 + wq, u1 - 1), I32(0)) // NUG, l)
            n, pk = uni_pick(c, e, pid, TR)
            ex = i64(e)
        elif fx.const_expr(UD):   # (the rare second round: the union re-read only if live, l opaque -- nothing of
            e = I32(0)            # the first round's union live across its UG)
            n = I32(0)
            pk = I32(0)
            if hx.unlikely(live):
                cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)
                ms1, pcs1 = uni_masks(cu)
                e = uni_find(ms1, pcs1, fx.max(fx.min(u0 + 2 + wq, u1 - 1), I32(0)) // NUG, cu["l"])
                n, pk = uni_pick(cu, e, uni_picks(cu), TR)
            ex = i64(e)
        else:
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
            pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
            ex = i64(pslot(e, sm))
        acc1 = fx.Vector.filled(8, 0.0, F32)
        if (hx.unlikely(live) if rd == 1 else live):   # (c1 code size: a second round is rare, off the hot path)
            if fx.const_expr(U16):   # (ugt) the main waves' A by TDM through their LDS rings
                if fx.const_expr(_q8t(c)):   # (q8T) the routed UG reads MXFP4 activations in the target launch only
                    acc1 = ug_body1tq(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
                else:
                    acc1 = ug_body1t(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
            else:
                if fx.const_expr(_q8t(c)):   # (q8T) the routed UG reads MXFP4 activations in the target launch only
                    acc1 = ug_body1q(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
                else:
                    acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
        # the group's epilogue on its 4 waves, each its own tile's 8 cols (silu, bf16-exact) -- not on one wave over the
        # 4 tiles' sums: that ran its ~540 instructions (4 KB) once a round, I$-cold, 1.6-1.8 us (3 us the second round's
        # copy; 0.25 run again warm); the 32-col block's amax through LDS (one barrier), then ug_epi_w (bit for bit)
        x = []
        am = F32(0.0)
        for q in range_constexpr(8):
            xv = silu_clamp(acc1[q], acc1[q].shuffle_xor(16, 32))
            x.append(xv)
            am = fx.max(am, abs(xv))
        ab = sm + O_RED8 + rd * 1024
        hx.lstore(ab + (w * 32 + l) * 4, am)
        if fx.const_expr(rd == 0 and not UD):
            if c["t"] < 4:   # the groups' arrival counters (rounds 0 / 1)
                hx.lstore(sm + O_RED8 + 2048 + c["t"] * 4, I32(0))
        if fx.const_expr(rd == 0):   # (S2 oa2) this wave's shdn copies landed; the barrier: every main wave's
            hx.wait_asynccnt0()
        hx.bar()
        if (hx.unlikely(live) if rd == 1 else live):
            qq = w % 4
            b0 = w - qq
            amx = hx.lload(ab + (b0 * 32 + l) * 4, F32)
            for j in range_constexpr(1, 4):
                amx = fx.max(amx, hx.lload(ab + ((b0 + j) * 32 + l) * 4, F32))
            ug_epi_w(c, ui, g, n, x, amx, qq)
            if fx.const_expr(not UD):   # (udir: the MID words carry their own tags)
                hx.wait_storecnt0()
                if l == 0:   # the group's last wave past its stores puts its flag
                    if latomic_add(sm + O_RED8 + 2048 + (rd * 2 + w // 4) * 4, 1) == 3:
                        hx.put(c["mflag"] + i64(ui * NUG + g) * 8, I32(0), c["mtag"])


@ASTRewriter.transform
def ug_union_help(c, i, TR):
    """(udir, the 16-wave CTA: helpers 8..15, woken at the UG's entry) ug_union's second round on the helpers, alongside
    the main waves' first: groups u0 + 2 + (w - 8) // 4 (live only in a CTA of > 2 groups, U >= 28), tile w % 4 -- the
    same union reads, body, epilogue and MID words as that round (bit for bit). No CTA barrier: the group's 32-col amax
    through LDS (the second round's slots) and a tag word a wave (mtag), each wave waits its group's 3 tags (bounded,
    s_sleep, no clock)."""
    w, l, sm = c["w"], c["l"], c["sm"]
    hw = w - 8
    ms, pcs = uni_masks(c)
    nr = I32(0)
    for pc in pcs:
        nr = nr + pc
    U = nr * NUG
    if fx.const_expr(c.get("ktop", TOPK) != TOPK):   # (S5 h24) draft: U <= 240 -> CTA i does group i (packed)
        pkd = U <= I32(CTAS_R)
        u0 = pkd.select(fx.min(i, U), (U * i) // (CTAS_R))
        u1 = pkd.select(fx.min(i + 1, U), (U * (i + 1)) // (CTAS_R))
    else:
        u0 = (U * i) // (CTAS_R)
        u1 = (U * (i + 1)) // (CTAS_R)
    G = u0 + 2 + hw // 4
    if hx.unlikely(G < u1):
        ui = G // NUG
        g = G % NUG
        e = uni_find(ms, pcs, ui, l)
        n, pk = uni_pick(c, e, uni_picks(c), TR)
        ex = i64(e)
        if fx.const_expr(_q8t(c)):   # (q8T) the routed UG reads MXFP4 activations in the target launch only
            acc1 = ug_body1q(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
        else:
            acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
        x = []
        am = F32(0.0)
        for q in range_constexpr(8):
            xv = silu_clamp(acc1[q], acc1[q].shuffle_xor(16, 32))
            x.append(xv)
            am = fx.max(am, abs(xv))
        ab = sm + O_RED8 + 1024
        hx.lstore(ab + (hw * 32 + l) * 4, am)
        tg = sm + O_RED8 + UGH_TAG
        lds_tag_put(tg + hw * 4, c["mtag"], l)
        qq = hw % 4
        b0 = hw - qq
        for j in range_constexpr(1, 4):
            lds_tag_wait(tg + ((b0 + (qq + j) % 4) * 4), c["mtag"])
        amx = hx.lload(ab + (b0 * 32 + l) * 4, F32)
        for j in range_constexpr(1, 4):
            amx = fx.max(amx, hx.lload(ab + ((b0 + j) * 32 + l) * 4, F32))
        ug_epi_w(c, ui, g, n, x, amx, qq)


UGH_TAG = 2048 + 64                 # (ug_union_help) past O_RED8: the helpers' amax tags (int [8]); MOE_LDS covers it



# ---- LDS map audit (build time): every absolute LDS offset of the routed MoE CTA, as [start, end) bytes ------------------------------
# The MoE's LDS offsets are constants, not an allocator, and several depend on the TP width (MID rows IP wide, the shared down
# slice DNU K units): TP8 moved O_WTS below the UG TDM rings (the rings overwrote the route weights). This table lists them all and
# asserts, at import, that (a) the regions live through the whole routed CTA are pairwise disjoint, (b) no UG TDM ring of any wave
# overlaps one of them, (c) the rings are disjoint from each other, (d) the arrays are big enough for TR rows. Intentional overlaps
# (the rings over the lists / union arrays / MQ rows the udir path does not use, over O_RED8 past the UG's own words, over the dead
# X8LO row) are the ones named in `_LDS_REUSED`.
def lds_regions():
    """(name -> (start, end)) of the regions live through the routed CTA's UG and down."""
    return {
        "O_PID": (O_PID, O_PID + 288 * 4),
        "O_WTS": (O_WTS, O_WTS + (288 + 48) * 4),
        "O_VEXP": (O_VEXP, O_VEXP + 16 * 4),
        "O_VBASE": (O_VBASE, O_VBASE + NE * 4),
        "O_CNT2": (O_CNT2, O_CNT2 + NE * 4),
        "O_OVP": (O_OVP, O_OVP + 288 * 4),
        "O_OVN": (O_OVN, O_OVN + 16),
        "O_RED8_own": (O_RED8, O_RED8 + UGH_TAG + 64),           # the UG's own words: amax rounds, arrival counters, helper tags
        "SHDL": (SHDL, SHDL + 8 * DNU * UNIT8),                   # the shared down slice
        "SHAL": (SHAL, SHAL + MROW + CROW),                       # the shared MID row + codes
        "PAL": (PAL, PAL + 6 * PALW),                             # the picks' MID rows
        "DFL": (DFL, DFL + 8 * 4),                                # the rows' LDS tags
        "DRED": (DRED, DRED + 7 * 512 + 256),                     # the down's partials + packed words
    }


def lds_rings():
    """(wave -> (start, end)) of the UG TDM rings (ugt_base)."""
    out = {}
    for wv in range(8):
        if UGT_N1 == 3:
            b = UGT_R1 + wv * UGT_WB if wv < 3 else (UGT_R2 + (wv - 3) * UGT_WB if wv < 5 else UGT_R3 + (wv - 5) * UGT_WB)
        else:
            b = (UGT_R1 + wv * UGT_WB if wv < UGT_N1 else (UGT_RX + (wv - UGT_N1) * UGT_WB if wv < 3 else
                 (UGT_R2 + (wv - 3) * UGT_WB if wv < 5 else UGT_R3 + (wv - 5) * UGT_WB)))
        out[wv] = (b, b + UGT_WB)
    return out


def _lds_audit():
    reg, rings = lds_regions(), lds_rings()
    names = sorted(reg, key=lambda n: reg[n][0])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert reg[a][1] <= reg[b][0] or reg[b][1] <= reg[a][0], ("LDS regions overlap", a, reg[a], b, reg[b])
    for wv, (s, e) in rings.items():
        for n, (rs, re_) in reg.items():
            assert e <= rs or re_ <= s, ("UG ring of wave %d overlaps %s" % (wv, n), (s, e), (rs, re_))
    ws = sorted(rings)
    for i, a in enumerate(ws):
        for b in ws[i + 1:]:
            assert rings[a][1] <= rings[b][0] or rings[b][1] <= rings[a][0], ("UG rings overlap", a, rings[a], b, rings[b])
    assert max(e for _, e in rings.values()) <= 320 * 1024 and MOE_LDS <= SHDL, (MOE_LDS, SHDL)
    for tr in (6, 12, 16):   # the arrays are sized for TR rows of TOPK picks and the shared pseudo-picks (O_WTS / O_PID)
        assert tr * D.TOPK + 3 * MAXTOK <= 288 + 48 and tr * D.TOPK <= 288, ("O_PID / O_WTS too small for TR", tr)


_LDS_REUSED = ("O_LST", "O_UNI", "O_NUNI", "O_MQ", "O_MQS", "O_RED8 past its own words", "X8LO / X8LS (the dead x8 row)")
_lds_audit()
