# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The vocab-sharded LM head of one TP rank.
logits[48][32320] fp32 = x[48][5120] bf16 . W[32320][5120]^T bf16 (this rank's vocab slice; no logits all-gather).
256 CTAs x 8 waves, CTA b owns vocab tiles 8b..8b+7 (2020 tiles of 16). The 8 waves form 8/TW groups of TW waves; a group
owns TW tiles and splits K in TW parts: wave kq of the group streams the TW tiles' weights over K part kq and reuses each
x fragment it reads from LDS for TW tiles (LDS operand traffic / TW: without reuse the LDS reads were a large share of the head).
Weights pre-packed host-side as [tile][k-step][lane][16 bf16] (one contiguous 1 KB a wave load). x staged through LDS in
NPH phases (double-buffered async copies; a phase holds every K part's next CK columns). Partial sums of the TW waves are
reduced through LDS at the end."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
# the LM-head weights (331 MB a rank) are streamed non-temporal: default caching evicted the layer loop's hot scratch

T, HID, VR = 16, D.HID, D.VR   # (c1: 6 target / 5 draft rows) one 16-row WMMA group, not 48 rows
NT = VR // 16                 # 2020 vocab tiles
F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16


def i64(x):
    return fx.Int64(x)


NS8 = HID // 128               # (h8) K128 steps
BLK8 = 32 * 64 + 16 * 4        # (h8) bytes a (tile, k-step): 32 lanes x 64 B FP8, then 16 rows x 4 E8M0 codes
XS8 = HID + 16                 # (h8) LDS row stride of the MXFP8 x rows (16 rows)
XC8 = 16 * XS8                 # (h8) LDS: the x rows' E8M0 codes [16][HID // 32] after the rows
LDS8 = XC8 + 16 * (HID // 32)
HRB = (LDS8 + 255) // 256 * 256   # (hda8) the waves' weight rings past the x rows
HSL = 2176                       # (hda8) a ring slot (BLK8 2112 rounded to 128)
CTAS_H = 256                     # (hpart) the head's CTAs
TW_H = 2                         # (hpart) the head's tiles a wave group (tail.py)


def tpc_of(nt):
    """(hpart) tiles a CTA owns: the least of 1, 2, 4, 8 covering nt tiles on CTAS_H CTAs (8 = TP4's 2020 tiles; fewer at a
    wider TP, whose CTAs past nt / TPC would only re-read wrapped tiles). More than 8 a CTA is not a layout the waves cover."""
    need = -(-nt // CTAS_H)
    assert need <= 8, ("head: vocab shard wider than 8 tiles a CTA", nt)
    for c in (1, 2, 4, 8):
        if c >= need:
            return c


def nr_x(nsw, hnb):
    """(h1x) ring depth of a one-tile wave: the deepest of 10, 8, 5, 4, 2, 1 steps dividing nsw within the hnb units a wave holds."""
    for r in (10, 8, 5, 4, 2, 1):
        if nsw % r == 0 and r <= hnb:
            return r


def nr_of(nsw):
    """(hpart) ring depth in K steps: 4 (the TP4 head's) when it divides a wave's NSW K steps, else the next that does."""
    for r in (4, 5, 2, 1):
        if nsw % r == 0:
            return r


TPC_T = tpc_of(NT)                       # (hpart) the target head's tiles a CTA
KP_T = 8 * TW_H // TPC_T                 # (hpart) its K parts a tile group (TP4: 2; TP8: 4)
HNB = TW_H * nr_of(NS8 // KP_T)          # (hpart) units in flight a wave (TP4: 8, unchanged; TP8: 10)
assert TPC_T in (4, 8), TPC_T
TW_X = TPC_T // 4                        # (h1x) the target head's tiles a wave: K parts stay 2 (TP4: 2 tiles; TP8: 1 tile, TPC 4), the original per-tile sum order
LDS8 = HRB + 8 * HNB * HSL       # (hda8) the head's LDS (launch smem >= this; the residual keep at 294912 untouched)
X8OFF = 16 * HID * 2             # (x8pre) the MXFP8 x rows past 16 bf16 rows of the head input: [16][HID] FP8, then [16][HID // 32] E8M0


def _e8m0_of(amax):
    """(h8) attention.e8m0_of: code_ceil(max(amax, 1e-10) / 448) clamped to [1, 254]."""
    v = fx.max(amax, F32(1e-10)) / F32(448.0)
    bits = v.bitcast(I32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(I32(1), I32(0))
    return fx.max(fx.min(e, I32(254)), I32(1))


@ASTRewriter.transform
def head_once_r8(x, wb, out, t, l, w, sm, b, D, TW, QR=16, TPC=8):
    """(h8) the MXFP8 head: x rows -> MXFP8 in LDS (every CTA, 16 rows), then per wave TW tiles x its K part (NS8 / TW
    K128 steps), A = the packed FP8 weights (D-deep ring, non-temporal), B = the x8 fragment from LDS (reused for the TW
    tiles), partials of the TW waves of a group reduced through LDS (as head_once_r)."""
    assert TW == 1 or (TPC in (1, 2, 4, 8) and (8 * TW) % TPC == 0), TPC
    assert TW != 1 or TPC in (4, 8), TPC
    KP = 8 * TW // TPC   # (hpart) K parts a tile group: the 8 waves are 8 / KP groups of KP waves; TPC = TW x 8 / KP tiles a CTA (TW 1, TPC 8: KP 1)
    NSW = NS8 // KP
    NR = nr_of(NSW) if KP != TW else 4      # (hpart) ring depth in K steps (TP4 / KP == TW: 4, as before)
    if TW == 1 and KP == 2:   # (h1x) one tile a wave, its K in 2 parts: as many steps in flight as the 2-tile waves' HNB units
        NR = nr_x(NSW, HNB)
    HNBL = TW * NR
    t = hx.opaque_v(t)
    l = hx.opaque_v(l)
    w = hx.opaque_v(w)
    b = hx.opaque_s(b)
    kq = w % KP
    grp = w // KP
    tiles = [(b * TPC + grp * TW + i) % NT for i in range(TW)]
    wt = [wb + i64(tiles[i]) * (NS8 * BLK8) + i64(kq * NSW) * BLK8 for i in range(TW)]

    # (hda8) the weight ring: unit (step s, tile i) in slot (s TW + i) % HNB; the first HNB // TW steps issued before x
    assert HNBL % TW == 0 and NSW >= HNBL // TW and HNBL <= HNB
    ring = sm + HRB + w * (HNBL * HSL)

    def issA(slot, i, s):
        u = wt[i] + i64(s) * BLK8
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(l * 16), slot + cq * 512 + l * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(fx.min(l, I32(3)) * 16), slot + 2048 + fx.min(l, I32(3)) * 16, 1)   # (cpol 1: non-temporal, as the product head and shA)

    NX8 = QR * (HID // 16 + HID // 32 // 16)   # (x8pre) 16-byte copies: the QR FP8 rows, then their E8M0 code rows
    for it in range((NX8 + 255) // 256):   # (x8pre) the producer's MXFP8 rows -> LDS (before the ring: they land first)
        j = fx.min(t + it * 256, I32(NX8 - 1))
        isc = j >= I32(QR * (HID // 16))
        jr = j // (HID // 16)
        jc = j % (HID // 16)
        k = j - I32(QR * (HID // 16))
        kr = k // (HID // 32 // 16)
        kc = k % (HID // 32 // 16)
        g = isc.select(i64(16 * HID) + i64(kr * (HID // 32) + kc * 16), i64(jr * HID + jc * 16))
        ld = isc.select(XC8 + kr * (HID // 32) + kc * 16, jr * XS8 + jc * 16)
        hx.async_to_lds_b128(x + i64(X8OFF) + g, sm + ld)
    for s_ in range_constexpr(HNBL // TW):
        for i in range_constexpr(TW):
            issA(ring + (s_ * TW + i) * HSL, i, s_)
    rocdl.s_wait_asynccnt(HNBL * 5)   # (x8pre) this lane's x8 copies landed (the ring's HNB units may still be in flight)
    hx.bar()   # (x8pre) every lane's copies: the CTA's MXFP8 x rows in LDS (xh_out quantized them; no per-CTA loop)
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(TW)]
    xr = sm + (l % 16) * XS8 + (l // 16) * 16
    assert NSW % D == 0
    nbad = I32(0)
    for s0 in range(0, NSW, NR):   # (runtime loop of NSW / NR, the ring's NR steps unrolled inside)
        for d in range_constexpr(NR):
            s = s0 + d
            ks = kq * NSW + s
            bp = [hx.lload(xr + ks * 128 + c * 32, I32, 4) for c in range(4)]
            bv = fx.Vector.from_elements([bp[c][e] for c in range(4) for e in range(4)], I32)
            sb = hx.lload(sm + XC8 + (l % 16) * (HID // 32) + ks * 4, I32)
            rocdl.s_wait_asynccnt((HNBL - TW) * 5)   # (this step's TW units landed: the later HNBL - TW still in flight)
            a = []
            for i in range_constexpr(TW):
                slot = ring + (d * TW + i) * HSL
                parts = [hx.lload(slot + l * 64 + c * 16, I32, 4) for c in range(4)]
                sa = hx.lload(slot + 2048 + (l % 16) * 4, I32)
                a.append((fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32), sa))
            for i in range_constexpr(TW):
                acc[i] = hx.wmma_mx(a[i][0], a[i][1], bv, sb, acc[i])
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)   # (the ring slots read)
            sp = fx.min(s + NR, I32(NSW - 1))   # (the last NR steps re-issue step NSW - 1, unused: a constant wait count)
            for i in range_constexpr(TW):
                issA(ring + (d * TW + i) * HSL, i, sp)
            hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
    rocdl.s_wait_asynccnt(0)   # (the clamped re-issues drained before the LDS is reused)
    if fx.const_expr(KP == 1):
        if b * 8 + w < NT:
            for e in range_constexpr(8):
                hx.gstore(out + (i64(l % 16) * VR + i64(tiles[0] * 16 + (l // 16) * 8 + e)) * 4, acc[0][e])
    else:
        hx.bar()
        gbase = sm + grp * (TW * KP * 32 * 32)
        for i in range_constexpr(TW):
            hx.lstore(gbase + ((i * KP + kq) * 32 + l) * 32, acc[i])
        hx.bar()
        tile = b * TPC + grp * TW + kq
        if fx.const_expr(KP > TW):   # (hpart) the group's first TW waves each finish one tile (sum of its KP K parts)
            fin = (kq < TW) & (tile < NT)
        else:
            fin = tile < NT
        if fin:
            sacc = hx.lload(gbase + ((kq * KP + 0) * 32 + l) * 32, F32, 8)
            for q in range_constexpr(1, KP):
                sacc = sacc + hx.lload(gbase + ((kq * KP + q) * 32 + l) * 32, F32, 8)
            for e in range_constexpr(8):
                hx.gstore(out + (i64(l % 16) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])


def geom(TW, NPH):
    CK = HID // (TW * NPH)          # columns of one K part staged per phase
    XS = CK * 2 + 16                # LDS row stride (bytes), padded
    SUB = T * XS                    # one K part's slab
    BUF = TW * SUB                  # one phase buffer
    return CK, XS, SUB, BUF


@ASTRewriter.transform
def head_once_r(x, wb, out, t, l, w, sm, b, D, TW, NPH):
    """head_once with the K phases as a runtime loop (1/NPH of the code: the step tail runs once a step, cold
    instruction fetch of the unrolled code is slow under the weight stream). Needs SPP % D == 0."""
    assert (HID // (TW * NPH) // 32) % D == 0
    CK, XS, SUB, BUF = geom(TW, NPH)
    NS = HID // TW // 32            # k-steps of a wave
    SPP = CK // 32                  # k-steps a phase
    t = hx.opaque_v(t)   # addresses recomputed each pass, not hoisted out of the repetition loop (VGPR blow-up)
    l = hx.opaque_v(l)
    w = hx.opaque_v(w)
    b = hx.opaque_s(b)
    kq = w % TW
    grp = w // TW
    # the 2048 - 2020 slots past the last tile (CTAs 252..255) read real tiles mod NT (stores still guarded by tile < NT):
    # clamped to tile NT - 1 they were 28 waves streaming the same 229 KB, the head's slowest CTAs by ~5 us every step
    tiles = [(b * 8 + grp * TW + i) % NT for i in range(TW)]
    wt = [wb + i64(tiles[i]) * (16 * HID * 2) + i64(kq * NS) * 1024 + i64(l) * 32 for i in range(TW)]
    acc = [[fx.Vector.filled(8, 0.0, F32) for _ in range(NN)] for _ in range(TW)]

    def stage(ph):   # every K part's columns [part*HID/TW + ph*CK, +CK) -> buffer ph % 2 (async)
        for it in range_constexpr(T * TW * (CK // 8) // 256):
            i = t + it * 256
            part = i // (T * (CK // 8))
            r = i % (T * (CK // 8))
            row = r // (CK // 8)
            pc = r % (CK // 8)
            hx.async_to_lds_b128(x + (i64(row) * HID + i64(part * (HID // TW) + ph * CK + pc * 8)) * 2,
                                 sm + (ph % 2) * BUF + part * SUB + row * XS + pc * 16)

    hx.bar()
    stage(0)
    A = [[hx.gload(wt[i] + i64(s * 1024), BF16, 16, nt=True) for s in range(D)] for i in range(TW)]
    for ph in range(NPH):
        hx.wait_asynccnt0()
        hx.bar()
        if ph + 1 < NPH:
            stage(ph + 1)
        xb = sm + (ph % 2) * BUF + kq * SUB
        for kk in range_constexpr(SPP):
            s = ph * SPP + kk
            a = [A[i][kk % D] for i in range(TW)]
            sp = fx.min(s + D, I32(NS - 1))   # last phase re-loads the final step (unused) instead of a branch
            for i in range_constexpr(TW):
                A[i][kk % D] = hx.gload(wt[i] + i64(sp) * 1024, BF16, 16, nt=True)
            for n in range_constexpr(NN):
                bv = hx.lload(xb + (n * 16 + l % 16) * XS + (kk * 32 + (l // 16) * 16) * 2, BF16, 16)
                for i in range_constexpr(TW):
                    acc[i][n] = hx.wmma_bf16(a[i], bv, acc[i][n])
            hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
    if fx.const_expr(TW == 1):
        if b * 8 + w < NT:
            for n in range_constexpr(NN):
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(n * 16 + l % 16) * VR + i64(tiles[0] * 16 + (l // 16) * 8 + e)) * 4, acc[0][n][e])
    else:
        # partials of the group through LDS: slot [tile i][kq][n][lane] vec8 f32; wave kq reduces tile kq
        hx.bar()
        gbase = sm + grp * (TW * TW * 3 * 32 * 32)
        for i in range_constexpr(TW):
            for n in range_constexpr(NN):
                hx.lstore(gbase + (((i * TW + kq) * 3 + n) * 32 + l) * 32, acc[i][n])
        hx.bar()
        tile = b * 8 + grp * TW + kq
        if tile < NT:
            for n in range_constexpr(NN):
                sacc = hx.lload(gbase + (((kq * TW + 0) * 3 + n) * 32 + l) * 32, F32, 8)
                for q in range_constexpr(1, TW):
                    sacc = sacc + hx.lload(gbase + (((kq * TW + q) * 3 + n) * 32 + l) * 32, F32, 8)
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(n * 16 + l % 16) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])
