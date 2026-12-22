# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The attention stages of the step kernel as device functions (each AST-rewritten so runtime if / while lower to scf
ops): A (wqkv_a GEMV over the K halves, the cluster sum, q / kv quantization), kv (kv norm, RoPE, the window ring row),
C (wq_b, RoPE), D (sparse attention over the selected and window keys), E (wo_a), F (wo_b in a 4-CTA cluster) and the TP
all-reduce of its output (tp_allreduce). Handoffs: device.handoff (counters: layout).

`c` is a plain dict of traced values / trace-time constants:
  t b w l sm (Int32)  TR MT RPC QV o SMEM (python)  scale (Float32)
  pointers (Int64): x8 xs wqkv wqkv_s qnw kvnw wqb wqb_s kv sel sink rcos rsin woa woa_s wob wob_s qkv_part qkv ss qr8 qrs
                    kvn q apart aml o8 os y8 ys ypart out opart (layer-specific ones already offset by the caller)
  stx(addr, val): the exchange store (plain, or device-scope for fence-free handoffs)
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D

T, HID, QL, KVD = D.T_MAX, D.HID, D.Q_RANK, D.KV_DIM
SS_LAYER_F32 = 2 * T   # per-layer ss region (f32 words): the q / kv sums of squares [2][T]
NQKV = QL + KVD
H, HD = D.HEADS, D.KV_DIM
HPAD = 16   # a query row's heads as WMMA M rows: H heads, the rest of the 16-row tile padding (ragged tile: TP8's 8 heads; the padded rows duplicate the last head's q, are never stored)
assert H <= HPAD and HPAD % H == 0 or H == HPAD
NQ = H * HD
NJ = NQ // (16 * D.CTAS)   # wq_b's 16-column N tiles a CTA (TP4: 2, TP8: 1: every wave's tile index clamped, the idle waves repeat tile 0)
assert NJ * 16 * D.CTAS == NQ and NJ in (1, 2)
G, OR = D.GROUPS, D.O_RANK   # wo_a groups a rank, each OR out rows
NWOA, KWOA = G * OR, 8 * HD   # (a group: 8 heads x HD)
KQB = NWOA // 4   # wo_b's K a quarter wave (TP4: 512)
NSB = KQB // 128   # its K128 steps (TP4: 4)
# (D -> E4 regions) D's merge writes one 256-byte region per (row cluster, key segment, head pair): D wave w = qv 2 w, 2 w + 1,
# the live waves w * 2 < H, so H // 2 regions a (cluster, segment) (TP8: 4, TP4: 8); E4's (group g, K quarter kq) reads head pair
# g * 4 + kq (a wo_a group is 8 heads). Derived from H / G, never a literal (a TP4 build with 4 a segment overlapped the next segment's)
NHP = H // 2
assert NHP * 2 == H and KWOA == 4 * 2 * HD
THREADS, CTAS = D.THREADS, D.CTAS
REQ, ROWS, KEYS, CL, POOL, KP = D.MAX_REQ, D.ROWS_PER_REQ, 640, D.CL, 2048, 64
KC = KEYS // CL
QKB = 4   # (qkb) the QK loop's LDS operand loads issued together a batch (HD // 32 = 16 steps)
assert (HD // 32) % QKB == 0
# the product's KV geometry (attention.py _keys / _key_row): a row's keys = its selected rows, then its window ring rows;
# per-token kv_len mask, absolute pool rows, the ring-row KV write
KG_TOPK = 512    # sel row stride (index_plan TOPK)
KG_RING = 133    # ring_slots (window 128 + 5): set by the build from the cache geometry (the runner checks it against the cache geometry)
KG_ROW = 512     # pool row stride in bf16 elements (geometry.row_bytes / 2)
# FP4 KV (geometry.packed: every source its own [rows, data] then [rows, scale] planes, cache.main_view / ring_view):
# a main pool row is E2M1 x 512 + an E4M3 a 16 dims, a window ring row MXFP8 (E4M3 x 512 + an E8M0 a 32 dims)
KG_MAIN_DATA, KG_MAIN_SCALE = 256, 32
KG_WIN_DATA, KG_WIN_SCALE = 512, 16
KG_MAIN_FP4_BYTES, KG_WIN_FP8_BYTES = KG_MAIN_DATA + KG_MAIN_SCALE, KG_WIN_DATA + KG_WIN_SCALE
KMETA = 4   # kmeta words a token: first, count, (table offset), base
WG = CL + 4   # LDS row of the merge weights (16 + 1/den, padded to 16 B)
HP = HD + 8
F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16


NORM_EPS = D.RMS_EPS   # q_norm / kv_norm eps (config.rms_norm_eps)


def rope_cs(c, r, fi):
    """cos / sin of rotation pair fi of row r: the product's bf16 cos_cache / sin_cache [pos][32] at the row's position
    rpos[r] (int64)."""
    p = hx.gload(c["rpos"] + i64(r) * 8, fx.Int64)
    return (hx.gload(c["rcos"] + (p * 32 + i64(fi)) * 2, BF16).to(F32),
            hx.gload(c["rsin"] + (p * 32 + i64(fi)) * 2, BF16).to(F32))


def rope_cs16(c, row, f0):
    """pairs f0..f0+15 of row: [4][4] f32 lists (cos, sin)."""
    p = hx.gload(c["rpos"] + i64(row) * 8, fx.Int64)
    cv = hx.gload(c["rcos"] + (p * 32 + i64(f0)) * 2, BF16, 16)
    sv = hx.gload(c["rsin"] + (p * 32 + i64(f0)) * 2, BF16, 16)
    return ([[cv[4 * k + e].to(F32) for e in range(4)] for k in range(4)],
            [[sv[4 * k + e].to(F32) for e in range(4)] for k in range(4)])


def i64(x):
    return fx.Int64(x)


def kv_fp4_of(c):
    """Whether the stage context's build stores FP4 KV (trace-time; a plain call: a method call on `c` inside a runtime
    if makes the AST rewriter carry `c` as the if's state)."""
    return bool(c.get("kvfp4", False))


def smem_layout(TR):
    RPC = 1 if TR <= 8 else 2   # (v3) one row a cluster at c1: 6 x 16 attention CTAs
    QV = RPC * HPAD
    o, off = {}, 0
    for name, nbytes in (("k", RPC * 48 * HP * 2), ("q", QV * HP * 2), ("s", QV * 48 * 4), ("p", QV * KP * 2),
                         ("m", QV * 4), ("l", QV * 4), ("red", QV * 5 * 4), ("red2", QV * 5 * 4),
                         ("wgt", QV * WG * 4), ("ids", RPC * KC * 4), ("kvl", 16),
                         ("stg", RPC * KC * KG_WIN_FP8_BYTES)):   # (FP4 KV) the raw key rows, a 528 B slot a key
        o[name] = off
        off += nbytes
    return dict(TR=TR, MT=(TR + 15) // 16, RPC=RPC, QV=QV, o=o, SMEM=off, LDS=off + 512)


# ------------------------------------------------------------------ device math
def e8m0_of(amax):
    """code_ceil(max(amax, 1e-10) / 448) clamped to [1, 254] (product MXFP8 scale)."""
    v = fx.max(amax, F32(1e-10)) / F32(448.0)
    bits = v.bitcast(I32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(I32(1), I32(0))
    return fx.max(fx.min(e, I32(254)), I32(1))


def inv_pow2(code):
    return ((I32(254) - code) << 23).bitcast(F32)


def to_e4m3(v):
    v = fx.min(fx.max(v, F32(-448.0)), F32(448.0))
    return hx.cvt_pk_fp8(v) & 0xFF


def bf(x):
    return F32(x).to(BF16)


def rsq(x):
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.rsq.f32", [x]))


def expf(x):
    """raw v_exp_f32 (no denormal-range fixup: differs only for results < 2^-126)."""
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [x * F32(1.4426950408889634)]))


def ld_op(row, kb, l, nt=False):
    p = row + i64(kb) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(c * 32), I32, 4, nt=nt) for c in range(4)]
    return fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32)


# ------------------------------------------------------------------ the q blocks' publication: a 256 B region a block (one wave writes payload, then the tag)
# Region of q block j (0..39) at qr8 + A2_BASE + 256 j: [row * 32, +32) the MXFP8 q bytes (rows 0..5), [192, 216) the rows' sums of squares
# (6 x f32 share), [216, 222) the e8m0 codes, [248, 256) the tag (an LL word). The writer is one wave (t < TR * 4 <= 24): its data stores
# and the tag store sit in one 256 B region, back to back, no s_wait_storecnt, no CTA barrier (TP8_PRIM_1206 section 2). The readers poll the
# tags first and read the data after them (never one load of data + tag).
A2R, A2_BASE, A2_SSB, A2_CDB, A2_TAG, A2_SSO = 256, 24576, 192, 216, 248, 16384


def a2_ld_op(c, row, kb, l):
    """the MXFP8 q A operand of K step kb: the 4 blocks of the step, this lane's row and 16-byte half."""
    p = c["qr8"] + i64(A2_BASE) + i64(kb // 32) * A2R + i64(row) * 32 + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(cc * A2R), I32, 4) for cc in range(4)]
    return fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32)


def a2_codes(c, row, kb):
    """the K step's 4 e8m0 codes packed (byte A2_CDB + row of the 4 blocks' regions), by aligned dword loads."""
    j0 = kb // 32
    out = []
    for cc in range(4):
        ad = c["qr8"] + i64(A2_BASE) + i64(j0 + cc) * A2R + i64(A2_CDB) + i64(row)
        w_ = hx.gload(ad & i64(-4), I32, align=4)
        out.append((w_ >> ((ad & i64(3)).to(I32) * 8)) & 255)
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)


def a2_codes_ld(c):
    """(B') the 40 q blocks' e8m0 code words, 2 dwords a block (bytes A2_CDB.. +8: rows 0..3, 4..5): lane l loads block l and block 32 + min(l, 7), once."""
    l = c["l"]
    p0 = c["qr8"] + i64(A2_BASE) + i64(l) * A2R + i64(A2_CDB)
    p1 = c["qr8"] + i64(A2_BASE) + i64(I32(32) + fx.min(l, I32(7))) * A2R + i64(A2_CDB)
    return [hx.gload(p0, I32, align=4), hx.gload(p0 + i64(4), I32, align=4), hx.gload(p1, I32, align=4), hx.gload(p1 + i64(4), I32, align=4)]


def a2_codes_lg(cw, row, kb):
    """(B') the K step's 4 codes packed, taken from the lanes that hold the 4 blocks' code words (ds_bpermute): no loads in the ring."""
    j0 = kb // 32
    out = []
    for cc in range(4):
        b_ = j0 + cc
        s_ = b_ if b_ < 32 else b_ - 32
        wa, wb = (cw[0], cw[1]) if b_ < 32 else (cw[2], cw[3])
        w_ = (row < 4).select(hx.lane_gather(wa, s_), hx.lane_gather(wb, s_))
        out.append((w_ >> ((row & 3) * 8)) & 255)
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)


def a2_ss_ld(c):
    """this lane's share loads of the 40 q blocks' row sums of squares (6 x f32 each): block l and block 32 + min(l, 7)."""
    l = c["l"]
    p0 = c["qr8"] + i64(A2_BASE) + i64(l) * A2R + i64(A2_SSB)
    p1 = c["qr8"] + i64(A2_BASE) + i64(I32(32) + fx.min(l, I32(7))) * A2R + i64(A2_SSB)
    return [hx.gload(p0, F32, 4), hx.gload(p0 + i64(16), F32, 2), hx.gload(p1, F32, 4), hx.gload(p1 + i64(16), F32, 2)]


def a2_ss_red(c, ld):
    """the 6 rows' sums over the 40 blocks: lane share a + (l < 8) b, then a butterfly xor tree over the 32 lanes (a fixed order, every lane
    the same: the old atomic_fadd's sum depended on the arrival order)."""
    l = c["l"]
    s = []
    for i in range_constexpr(6):
        a_ = ld[0][i] if i < 4 else ld[1][i - 4]
        b_ = ld[2][i] if i < 4 else ld[3][i - 4]
        s.append(a_ + (l < 8).select(b_, F32(0.0)))
    for k_ in (16, 8, 4, 2, 1):
        s = [s[i] + s[i].shuffle_xor(k_, 32) for i in range(6)]
    return s



def mx_loop(n, fa, fb, D=4, mid=None):
    """n K128 MXFP8 WMMA steps, D operand pairs in flight. Sched barriers keep the D-deep load ring in flight (each refill
    issued right after the WMMA that freed its slot). mid: issued between the ring's first loads and its first WMMA."""
    A, SA, B, SB = [None] * D, [None] * D, [None] * D, [None] * D
    for i in range(min(D, n)):
        B[i], SB[i] = fb(i)
        A[i], SA[i] = fa(i)
    _sbar()
    if mid is not None:
        mid()
        _sbar()
    c = fx.Vector.filled(8, 0.0, F32)
    for ks in range(0, n, D):
        for i in range(D):
            if ks + i < n:
                c = hx.wmma_mx(A[i], SA[i], B[i], SB[i], c)
                if ks + i + D < n:
                    A[i], SA[i] = fa(ks + i + D)
                    B[i], SB[i] = fb(ks + i + D)
                    _sbar()
    return c


def _sbar():
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])


def q8words(vals, inv):
    """MXFP8 words of vals * inv: same clamp / cvt as to_e4m3 + pack4 (bit-identical), 2 cvt_pk_fp8 a word."""
    n = len(vals)
    cl = [fx.min(fx.max(vals[e] * inv, F32(-448.0)), F32(448.0)) for e in range(n)]
    out = []
    for k in range(n // 4):
        lo = hx.cvt_pk_fp8_w(0, cl[4 * k], cl[4 * k + 1], False)
        out.append(hx.cvt_pk_fp8_w(lo, cl[4 * k + 2], cl[4 * k + 3], True))
    return out


def pack4(b):
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


def cluster_sync():
    hx.fence_release("cluster")
    hx.cluster_barrier()
    hx.fence_acquire("cluster")


def _head_of(qv):
    """The head of query vector qv (HPAD a row; a padded row of a ragged tile: the last head, its sink weight in range)."""
    h = qv % HPAD
    return fx.min(h, I32(H - 1)) if H < HPAD else h


def WMERGE(QV):
    """(c1) D's merge a wave per 4 qv, no CTA barrier: the partials stored [qv / 4][dim][qv % 4] (_d_merge)."""
    return QV == 16 and THREADS >= 128


def _wave_sync():
    """LDS exchange between the lanes of one wave: no code motion across (the wave's LDS ops run in order)."""
    hx.fence_release("wavefront")
    hx.intrin(None, "llvm.amdgcn.wave.barrier", [])
    hx.fence_acquire("wavefront")


handoff = hx.handoff   # (device.handoff: every stage module imports it from here)



def pf_rows(base, stride, rows, nbytes, t):
    """global_prefetch of every 128-byte line of `rows` rows of `nbytes` (stride apart), strided over the CTA."""
    lines = nbytes // 128
    n = rows * lines
    for it in range_constexpr((n + THREADS - 1) // THREADS):
        i = t + it * THREADS
        ic = fx.min(i, I32(n - 1))
        hx.prefetch(base + i64(ic // lines) * stride + i64(ic % lines) * 128)


X8L, X8C = 16384, 16384 + 6 * 2560   # (v2) LDS: stage A's x8 K half [TR][2560] and its block codes [TR][80]


# ------------------------------------------------------------------ A: wqkv_a + cluster sum / q quant / kv bf16
@ASTRewriter.transform
def stage_A(c):
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    if t == 0:   # the reduction's qnw line (a layer's cold weight) -> L2 now, not an HBM round trip after the cluster sync
        hx.prefetch(c["qnw"] + i64(fx.min((b // 4) * 32, I32(QL - 32))) * 4)
    if b < 224:
        nt = b // 2
        kh = b % 2
        n0 = nt * 16
        if fx.const_expr(MT == 1):
            # (v2) one 16-row tile: 5 waves x 4 K steps (all four operand pairs in flight), not 2 waves x 10 serial steps
            NEWA = "newA" in c
            # (contract 6.5) this wave's 4 wqkv K steps issued before any wait (waves 5..7 repeat wave 4's: L2 hits)
            kk0p = kh * 20 + fx.min(w, I32(4)) * 4
            browp = c["wqkv"] + i64(n0 + l % 16) * HID
            preB = [(ld_op(browp, (kk0p + i) * 128, l),
                     hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + (kk0p + i) * 4), I32)) for i in range(4)]
            PUB = "pubflag" in c   # (fx-v3) x8 made once by the 32 publisher CTAs (stage_Apub): wait for them, read it from global
            if fx.const_expr(NEWA and PUB):
                if c["newA"]:
                    # (seam) x8 / xs written by the TP2 owners themselves (ffn_post_owner, un-normalized): this K half's
                    # 80 owners' apflags, no publisher hop
                    hx.wait_flags(c["apflag"] + i64(kh * 80) * 8, 80, c["aptag"], w, l, 9, backoff=True)
                    hx.bar()
            if fx.const_expr(NEWA and not PUB):   # (v2) x1 from the TP2 column owners: wait for them, each row's rstd from 256 partials
                if c["newA"]:
                    # every load in one round: nw (weights) before the wait; after it the x1 blocks and the 256 partials
                    NB = (TR * 80 + 255) // 256
                    blks = [fx.min(t + it * 256, I32(TR * 80 - 1)) for it in range(NB)]
                    cols = [kh * 2560 + (blks[it] % 80) * 32 for it in range(NB)]
                    if fx.const_expr("apflag" in c):   # (v3 e1) the 256 TP2 owners' LL flags
                        hx.wait_flags(c["apflag"], 160, c["aptag"], w, l, 9, backoff=True)
                    else:
                        if t == 0:   # (the poll first: a load issued before it would hold the poll until it lands)
                            hx.wait_count(c["attpost"], 160, 9)
                    hx.bar()
                    nv2 = [[hx.gload(c["anw"] + i64(cols[it] + 8 * h) * 2, BF16, 8, align=16) for h in range(4)] for it in range(NB)]
                    xv2 = [[hx.gload(c["x1a"] + i64((blks[it] // 80) * HID + cols[it] + 8 * h) * 2, BF16, 8, align=16) for h in range(4)] for it in range(NB)]
                    wr = fx.min(w, I32(TR - 1))
                    pv = [hx.gload(c["part2"] + i64(((l + 32 * kq) * 8 + wr) * 32 + 25) * 4, F32) for kq in range(5)]   # (160 owners)
                    if w < TR:
                        sq = F32(0.0)
                        for kq in range_constexpr(5):
                            sq = sq + pv[kq]
                        for o in range_constexpr(5):
                            sq = sq + sq.shuffle_xor(16 >> o, 32)
                        if l == 0:
                            hx.lstore(sm + 8192 + w * 4, rsq(sq * F32(1.0 / HID) + F32(c["norm_eps"])))
                    hx.bar()
                    # this CTA's K half of x8 (TR rows x 80 blocks of 32) quantized once into LDS (front_C's arithmetic):
                    # few registers, then the GEMV reads its A operands from LDS
                    for it in range_constexpr(NB):
                        blk = t + it * 256
                        if blk < TR * 80:
                            rr = blk // 80
                            bc = blk % 80
                            col = kh * 2560 + bc * 32
                            rsr = hx.lload(sm + 8192 + rr * 4, F32)
                            nb = [bf((xv2[it][h][e].to(F32) * rsr) * nv2[it][h][e].to(F32)) for h in range(4) for e in range(8)]
                            vals = [nb[e].to(F32) for e in range(32)]
                            am = F32(0.0)
                            for e in range_constexpr(32):
                                am = fx.max(am, abs(vals[e]))
                            code = e8m0_of(am)
                            wds = q8words(vals, inv_pow2(code))
                            hx.lstore(sm + X8L + rr * 2560 + bc * 32, fx.Vector.from_elements(wds[:4], I32), align=16)
                            hx.lstore(sm + X8L + rr * 2560 + bc * 32 + 16, fx.Vector.from_elements(wds[4:], I32), align=16)
                            hx.lstore(sm + X8C + (rr * 80 + bc) * 4, code)
                            if fx.const_expr("axn" in c):   # the attention input normed (bf16) for the indexer / compressor
                                if b < 2:
                                    for h in range_constexpr(4):
                                        c["stx"](c["axn"] + i64(rr * HID + col + 8 * h) * 2,
                                                 fx.Vector.from_elements([nb[8 * h + e] for e in range(8)], BF16))
                    hx.bar()
            if w < 5:
                kk0 = kh * 20 + w * 4
                arow = c["x8"] + i64(fx.min(l % 16, I32(c["TR"] - 1))) * HID   # (rows past TR: the last row again, cached)
                brow = c["wqkv"] + i64(n0 + l % 16) * HID

                def fa(i):
                    kb = (kk0 + i) * 128
                    xv = hx.gload(c["xs"] + i64(fx.min(l % 16, I32(c["TR"] - 1)) * (HID // 32) + kb // 32) * 4, I32, 4)
                    return ld_op(arow, kb, l), (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)

                def fb(i):
                    kb = (kk0 + i) * 128
                    return ld_op(brow, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)

                if fx.const_expr(NEWA and not PUB):
                    acc = fx.Vector.filled(8, 0.0, F32)
                    if c["newA"]:
                        rowx = fx.min(l % 16, I32(TR - 1))

                        def fa2(i):   # the A operand from the LDS x8 (16-byte chunks c * 32 + (l // 16) * 16 of K step i)
                            kr = (w * 4 + i) * 128
                            pq = sm + X8L + rowx * 2560 + kr + (l // 16) * 16
                            parts = [hx.lload(pq + cc * 32, I32, 4, align=16) for cc in range(4)]
                            cq = [hx.lload(sm + X8C + (rowx * 80 + kr // 32 + cc) * 4, I32) for cc in range(4)]
                            return (fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32),
                                    cq[0] | (cq[1] << 8) | (cq[2] << 16) | (cq[3] << 24))

                        acc = mx_loop(4, fa2, lambda i: preB[i])
                    else:
                        acc = mx_loop(4, fa, lambda i: preB[i])
                else:
                    acc = mx_loop(4, fa, lambda i: preB[i])
                hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
            hx.bar()
            if w == 0:
                tot = hx.lload(sm + (l * 8) * 4, F32, 8)
                for ww in range_constexpr(1, 5):
                    rv = hx.lload(sm + ((ww * 32 + l) * 8) * 4, F32, 8)
                    tot = fx.Vector.from_elements([tot[i] + rv[i] for i in range(8)], F32)
                for i in range_constexpr(8):
                    hx.gstore(c["qkv_part"] + i64((kh * T + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, tot[i])
        else:
            if (w < 6) & (w % 3 < MT):
                mi = w % 3
                kk0 = kh * 20 + (w // 3) * 10
                arow = c["x8"] + i64(mi * 16 + l % 16) * HID
                brow = c["wqkv"] + i64(n0 + l % 16) * HID

                def fa(i):
                    kb = (kk0 + i) * 128
                    xv = hx.gload(c["xs"] + i64((mi * 16 + l % 16) * (HID // 32) + kb // 32) * 4, I32, 4)
                    return ld_op(arow, kb, l), (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)

                def fb(i):
                    kb = (kk0 + i) * 128
                    return ld_op(brow, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)

                acc = mx_loop(10, fa, fb)
                hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
                hx.bar()
                if (w < 3) & (w < MT):
                    r0v = hx.lload(sm + ((w * 32 + l) * 8) * 4, F32, 8)
                    r1v = hx.lload(sm + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                    for i in range_constexpr(8):
                        v = r0v[i] + r1v[i]
                        hx.gstore(c["qkv_part"] + i64((kh * T + mi * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v)
            else:
                hx.bar()
    cluster_sync()
    if (b < 224) & (b % 4 == 0):
        # (a 32-col block's 4 threads a row are adjacent lanes of one wave: the row's sum of squares ((x0 + x1) + x2) + x3
        # in lane order -- the LDS f32 atomics' order -- and the block amax by lane shuffles; no LDS, no barrier)
        c0 = (b // 4) * 32
        r = fx.min(t // 4, I32(TR - 1))
        qq = t % 4
        cc = c0 + qq * 8
        act = t < TR * 4
        p0 = hx.gload(c["qkv_part"] + i64(r * NQKV + cc) * 4, F32, 8)
        p1 = hx.gload(c["qkv_part"] + i64((T + r) * NQKV + cc) * 4, F32, 8)
        qnw8 = hx.gload(c["qnw"] + i64(fx.min(cc, I32(QL - 8))) * 4, F32, 8)   # (kv blocks: in bounds, unused)
        hb = [bf(p0[e] + p1[e]) for e in range(8)]
        xsq = F32(0.0)
        am = F32(0.0)
        vv = []
        for e in range_constexpr(8):
            x = hb[e].to(F32)
            xsq = xsq + x * x
            v = (c0 < QL).select(x * qnw8[e], x)
            vv.append(v)
            am = fx.max(am, abs(v))
        lb = (l // 4) * 4
        xs4 = [hx.lane_gather(xsq.bitcast(I32), lb + k).bitcast(F32) for k in range(4)]
        rsum = ((xs4[0] + xs4[1]) + xs4[2]) + xs4[3]
        am = fx.max(am, am.shuffle_xor(1, 32))
        am = fx.max(am, am.shuffle_xor(2, 32))
        if act & (c0 >= QL):   # (qdead) the bf16 copy: kv columns only (stage_kv's; the q columns' had no reader)
            c["stx"](c["qkv"] + i64(r * NQKV + cc) * 2, fx.Vector.from_elements(hb, BF16))
        if fx.const_expr(TR > 6):
            raise ValueError("the q blocks' 256 B regions hold 6 rows: TR <= 6")
        if (c0 < QL) & act:   # a q block: its 256 B region (payload, codes, row sums of squares), written by this wave only
            code = e8m0_of(am)
            inv = inv_pow2(code)
            bts = [to_e4m3(vv[e] * inv) for e in range(8)]
            rb_ = c["qr8"] + i64(A2_BASE) + i64(b // 4) * A2R
            hx.stx_sys(rb_ + i64(r * 32 + qq * 8), fx.Vector.from_elements([pack4(bts[:4]), pack4(bts[4:])], I32))
            if qq == 0:
                hx.stx_sys(rb_ + i64(A2_CDB + r), code.to(fx.Int8))
                hx.stx_sys(rb_ + i64(A2_SSB + r * 4), rsum)
        if act & (qq == 0) & (c0 >= QL):   # a kv block's sums of squares (the q blocks' travel in their regions)
            hx.atomic_fadd(c["ss"] + i64(I32(T) + r) * 4, rsum)
        if fx.const_expr("a2flag" in c):   # (v3 e3) this 32-col block's q / kv (+ its ss share) out
            if c0 < QL:   # the tag in the same wave, after the data, in the same 256 B region: no drain, no CTA barrier
                hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
                if t == 0:
                    hx.put(c["qr8"] + i64(A2_BASE) + i64(b // 4) * A2R + i64(A2_TAG), I32(0), c["a2tag"])
            else:   # a kv block: the LL flag after the drain
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.put(c["a2flag"] + i64(b // 4) * 8, I32(0), c["a2tag"])


@ASTRewriter.transform
def stage_Apub(c):
    """(fx-v3) CTAs 224..255 (no A GEMV): publisher p = b - 224 makes the x8 / xs of cols 160 p .. + 159 for every row
    (stage A's arithmetic: rstd from the 160 owners' partials, bf(x1 rstd nw), the 32-col MXFP8 block) -> global, the
    attention input normed (axn), one LL flag. c: t b w l sm TR x1a part2 anw apflag aptag x8 xs axn norm_eps stx pubflag pubtag."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    if b >= 224:
        p = b - 224
        rr = fx.min(t // 5, I32(TR - 1))
        bc = p * 5 + t % 5
        col = bc * 32
        nv = [hx.gload(c["anw"] + i64(col + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        hx.wait_flags(c["apflag"], 160, c["aptag"], w, l, 9, backoff=True)
        hx.bar()
        xv = [hx.gload(c["x1a"] + i64(rr * HID + col + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        wr = fx.min(w, I32(TR - 1))
        pv = [hx.gload(c["part2"] + i64(((l + 32 * kq) * 8 + wr) * 32 + 25) * 4, F32) for kq in range(5)]
        if w < TR:
            sq = F32(0.0)
            for kq in range_constexpr(5):
                sq = sq + pv[kq]
            for o in range_constexpr(5):
                sq = sq + sq.shuffle_xor(16 >> o, 32)
            if l == 0:
                hx.lstore(sm + 8192 + w * 4, rsq(sq * F32(1.0 / HID) + F32(c["norm_eps"])))
        hx.bar()
        if t < TR * 5:
            rsr = hx.lload(sm + 8192 + rr * 4, F32)
            nb = [bf((xv[h][e].to(F32) * rsr) * nv[h][e].to(F32)) for h in range(4) for e in range(8)]
            vals = [nb[e].to(F32) for e in range(32)]
            am = F32(0.0)
            for e in range_constexpr(32):
                am = fx.max(am, abs(vals[e]))
            code = e8m0_of(am)
            wds = q8words(vals, inv_pow2(code))
            if fx.const_expr("axn_only" not in c):   # (seam: the owners write stage A's x8 / xs; this publishes axn)
                c["stx"](c["x8"] + i64(rr * HID + col), fx.Vector.from_elements(wds[:4], I32))
                c["stx"](c["x8"] + i64(rr * HID + col + 16), fx.Vector.from_elements(wds[4:], I32))
                c["stx"](c["xs"] + i64(rr * (HID // 32) + bc) * 4, code)   # (i32 codes: stage A reads the attention x8 scales as words)
            for h in range_constexpr(4):
                c["stx"](c["axn"] + i64(rr * HID + col + 8 * h) * 2, fx.Vector.from_elements([nb[8 * h + e] for e in range(8)], BF16))
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["pubflag"] + i64(p) * 8, I32(0), c["pubtag"])


# ------------------------------------------------------------------ kv RMSNorm + RoPE + window write
def kv_fp8_lane8(xr):
    """A window row's MXFP8 (rope_window: fp8_groups of the BF16 row): a lane's 8 adjacent dims (f32 of BF16 values, 4
    lanes a 32-dim group) -> (the group's E8M0 code, 2 words of E4M3 bytes: clamp(x * 2^(127 - code), +-448), RNE)."""
    am = abs(xr[0])
    for e in range(1, 8):
        am = fx.max(am, abs(xr[e]))
    am = fx.max(am, am.shuffle_xor(1, 32))
    am = fx.max(am, am.shuffle_xor(2, 32))
    code = e8m0_of(am)
    inv = inv_pow2(code)
    cl = [fx.min(fx.max(xr[e] * inv, F32(-448.0)), F32(448.0)) for e in range(8)]
    return code, [hx.cvt_pk_fp8_w(hx.cvt_pk_fp8_w(0, cl[4 * h], cl[4 * h + 1], False), cl[4 * h + 2], cl[4 * h + 3], True)
                  for h in range(2)]


KV_CTA0 = 224   # the kv CTAs: the Apub publishers (no A GEMV), ceil(TR / 4) of them


@ASTRewriter.transform
def stage_kv(c):
    t, b, TR = c["t"], c["b"], c["TR"]
    kb = b - KV_CTA0   # (the kv CTAs are past the A GEMV's: on CTAs 0, 1 the kv rows put their C, then every D, ~2.5 us late)
    kvc = (kb >= 0) & (kb * 4 < TR)
    if fx.const_expr(4 * (KVD // 8) != THREADS):
        raise ValueError("kvpre: one chunk a thread")
    rp_ = fx.min(fx.max(kb, I32(0)) * 4 + t // (KVD // 8), I32(TR - 1))
    c8p = (t % (KVD // 8)) * 8
    nwv = fx.Vector.filled(8, 0.0, F32)
    ppos = fx.Int64(0)
    kw = I32(-1)
    cv4 = fx.Vector.filled(4, 0.0, BF16)
    sv4 = fx.Vector.filled(4, 0.0, BF16)
    if kvc:   # (kvpre) the A2-independent loads first: kvnw, the position -> cos / sin, the ring row
        nwv = hx.gload(c["kvnw"] + i64(c8p) * 4, F32, 8)
        ppos = hx.gload(c["rpos"] + i64(rp_) * 8, fx.Int64)
        kw = hx.gload(c["kvw"] + i64(rp_) * 4, I32)
        fip = fx.max((c8p - (HD - 64)) // 2, I32(0))
        cv4 = hx.gload(c["rcos"] + (ppos * 32 + i64(fip)) * 2, BF16, 4)
        sv4 = hx.gload(c["rsin"] + (ppos * 32 + i64(fip)) * 2, BF16, 4)
    if fx.const_expr("a2flag" in c):   # (v3 e3) the kv blocks of A2 (and their ss share)
        if kvc & (t < 32):
            hx.get(c["a2flag"] + i64(QL // 32 + fx.min(t, I32(NQKV // 32 - QL // 32 - 1))) * 8, c["a2tag"], 8)
        hx.bar()
    if kvc:
        for it in range_constexpr((4 * (KVD // 8) + THREADS - 1) // THREADS):
            i = t + it * THREADS
            r = kb * 4 + i // (KVD // 8)
            c8 = (i % (KVD // 8)) * 8
            if (i < 4 * (KVD // 8)) & (r < TR):
                # (v2) every load issued first (one round trip, not a chain): ss, the row, kvnw x 8, rope cos / sin x 4, kvw
                ssv = hx.gload(c["ss"] + i64(T + r) * 4, F32)
                hv = hx.gload(c["qkv"] + i64(r * NQKV + QL + c8) * 2, BF16, 8)   # (kvpre: the rest issued before the get)
                rk = rsq(ssv / F32(KVD) + F32(NORM_EPS))
                o8v = [bf(hv[e].to(F32) * rk * nwv[e]) for e in range(8)]
                c["stx"](c["kvn"] + i64(r * KVD + c8) * 2, fx.Vector.from_elements(o8v, BF16))
                is_r = c8 >= HD - 64
                rot = []
                for e in range_constexpr(0, 8, 2):
                    cs = cv4[e // 2].to(F32)
                    sn = sv4[e // 2].to(F32)
                    x0 = o8v[e].to(F32)
                    x1 = o8v[e + 1].to(F32)
                    rot.append(is_r.select(x0 * cs - x1 * sn, x0).to(BF16))
                    rot.append(is_r.select(x0 * sn + x1 * cs, x1).to(BF16))
                # the product's window row: e4m3 QAT a 32-group (rope_window._quantized_row)
                code, wds = kv_fp8_lane8([rot[e].to(F32) for e in range(8)])
                stp = (code << 23).bitcast(F32)
                rot = []
                for h in range_constexpr(2):
                    wd = wds[h]
                    a0, a1 = hx.fp8x2_to_f32(wd, False)
                    a2, a3 = hx.fp8x2_to_f32(wd, True)
                    rot += [(a0 * stp).to(BF16), (a1 * stp).to(BF16), (a2 * stp).to(BF16), (a3 * stp).to(BF16)]
                if fx.const_expr(kv_fp4_of(c)):
                    # FP4 KV: the window ring holds the MXFP8 row itself (rope_quant_window's): E4M3 bytes in the layer's
                    # data plane (row kw: slot * ring_slots + pos % ring_slots), the E8M0 code a 32 dims in its scale plane
                    kr = i64(kw + c["kring_off"])
                    if kw >= 0:
                        c["stx"](c["kwd"] + kr * KG_WIN_DATA + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](c["kws"] + kr * KG_WIN_SCALE + i64(c8 // 32), code.to(fx.Int8))
                else:
                    if kw >= 0:
                        c["stx"](c["kv"] + (i64(kw + c["kring_off"]) * KG_ROW + i64(c8)) * 2, fx.Vector.from_elements(rot, BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's kv ring rows out
        if kvc:
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.put(c["kvflag"] + i64(kb) * 8, I32(0), c["kvtag"])



@ASTRewriter.transform
def stage_kv_h(c, wh, lh, hwoff, tok):
    """(kvh) stage_kv's work on the kv CTAs' helper waves 8..15 (wh = wave - 8, lh = lane, t = thread - 256)."""
    t, b, TR = c["t"], c["b"], c["TR"]
    kb = b - KV_CTA0   # (the kv CTAs are past the A GEMV's: on CTAs 0, 1 the kv rows put their C, then every D, ~2.5 us late)
    kvc = (kb >= 0) & (kb * 4 < TR)
    if fx.const_expr(4 * (KVD // 8) != THREADS):
        raise ValueError("kvpre: one chunk a thread")
    rp_ = fx.min(fx.max(kb, I32(0)) * 4 + t // (KVD // 8), I32(TR - 1))
    c8p = (t % (KVD // 8)) * 8
    nwv = fx.Vector.filled(8, 0.0, F32)
    ppos = fx.Int64(0)
    kw = I32(-1)
    cv4 = fx.Vector.filled(4, 0.0, BF16)
    sv4 = fx.Vector.filled(4, 0.0, BF16)
    if kvc:   # (kvpre) the A2-independent loads first: kvnw, the position -> cos / sin, the ring row
        nwv = hx.gload(c["kvnw"] + i64(c8p) * 4, F32, 8)
        ppos = hx.gload(c["rpos"] + i64(rp_) * 8, fx.Int64)
        kw = hx.gload(c["kvw"] + i64(rp_) * 4, I32)
        fip = fx.max((c8p - (HD - 64)) // 2, I32(0))
        cv4 = hx.gload(c["rcos"] + (ppos * 32 + i64(fip)) * 2, BF16, 4)
        sv4 = hx.gload(c["rsin"] + (ppos * 32 + i64(fip)) * 2, BF16, 4)
    if fx.const_expr("a2flag" in c):   # (kvh) every helper wave polls the kv blocks' A2 flags itself (no CTA barrier, no clock)
        if kvc:
            ad_ = c["a2flag"] + i64(QL // 32 + fx.min(lh, I32(NQKV // 32 - QL // 32 - 1))) * 8
            pg_ = hx.peek(ad_)
            hn_ = I32(0)
            while (pg_[1] != c["a2tag"]) & (hn_ < I32(1 << 25)):
                hx.s_sleep(1)
                hn_ = hn_ + 1
                pg_ = hx.peek(ad_)
        hx.fence_acquire("workgroup")
    if kvc:
        for it in range_constexpr((4 * (KVD // 8) + THREADS - 1) // THREADS):
            i = t + it * THREADS
            r = kb * 4 + i // (KVD // 8)
            c8 = (i % (KVD // 8)) * 8
            if (i < 4 * (KVD // 8)) & (r < TR):
                # (v2) every load issued first (one round trip, not a chain): ss, the row, kvnw x 8, rope cos / sin x 4, kvw
                ssv = hx.gload(c["ss"] + i64(T + r) * 4, F32)
                hv = hx.gload(c["qkv"] + i64(r * NQKV + QL + c8) * 2, BF16, 8)   # (kvpre: the rest issued before the get)
                rk = rsq(ssv / F32(KVD) + F32(NORM_EPS))
                o8v = [bf(hv[e].to(F32) * rk * nwv[e]) for e in range(8)]
                c["stx"](c["kvn"] + i64(r * KVD + c8) * 2, fx.Vector.from_elements(o8v, BF16))
                is_r = c8 >= HD - 64
                rot = []
                for e in range_constexpr(0, 8, 2):
                    cs = cv4[e // 2].to(F32)
                    sn = sv4[e // 2].to(F32)
                    x0 = o8v[e].to(F32)
                    x1 = o8v[e + 1].to(F32)
                    rot.append(is_r.select(x0 * cs - x1 * sn, x0).to(BF16))
                    rot.append(is_r.select(x0 * sn + x1 * cs, x1).to(BF16))
                # the product's window row: e4m3 QAT a 32-group (rope_window._quantized_row)
                code, wds = kv_fp8_lane8([rot[e].to(F32) for e in range(8)])
                stp = (code << 23).bitcast(F32)
                rot = []
                for h in range_constexpr(2):
                    wd = wds[h]
                    a0, a1 = hx.fp8x2_to_f32(wd, False)
                    a2, a3 = hx.fp8x2_to_f32(wd, True)
                    rot += [(a0 * stp).to(BF16), (a1 * stp).to(BF16), (a2 * stp).to(BF16), (a3 * stp).to(BF16)]
                if fx.const_expr(kv_fp4_of(c)):
                    # FP4 KV: the window ring holds the MXFP8 row itself (rope_quant_window's): E4M3 bytes in the layer's
                    # data plane (row kw: slot * ring_slots + pos % ring_slots), the E8M0 code a 32 dims in its scale plane
                    kr = i64(kw + c["kring_off"])
                    if kw >= 0:
                        c["stx"](c["kwd"] + kr * KG_WIN_DATA + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](c["kws"] + kr * KG_WIN_SCALE + i64(c8 // 32), code.to(fx.Int8))
                else:
                    if kw >= 0:
                        c["stx"](c["kv"] + (i64(kw + c["kring_off"]) * KG_ROW + i64(c8)) * 2, fx.Vector.from_elements(rot, BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's kv ring rows out
        if kvc:   # (kvh) every helper wave drains, counts itself; wave 8 lane 0 puts kvflag once all 8 have
            hx.wait_storecnt0()
            hx.fence_release("workgroup")
            if lh == 0:
                hx.latomic_add_i32(hx.lds_base() + hwoff + 4, 1)
            if (wh == 0) & (lh == 0):
                hn2 = I32(0)
                while (hx.lload(hx.lds_base() + hwoff + 4, I32, scope="workgroup") < tok * 8 - 0) & (hn2 < I32(1 << 25)):
                    hx.s_sleep(1)
                    hn2 = hn2 + 1
                hx.fence_acquire("workgroup")
                hx.put(c["kvflag"] + i64(kb) * 8, I32(0), c["kvtag"])


# ------------------------------------------------------------------ C: wq_b (rstd after the GEMM, RoPE)
# (MT == 1) the q_b GEMM's NKQ K128 steps over the 4 K-quarter waves of a tile, interleaved: quarter kq takes steps
# kq, kq + 4, ..; CQ_STEPS = ceil(NKQ / 4) a wave, and only the last one can run past NKQ (QL 1280: 10 steps -> 3/3/2/2;
# a dead step re-reads the last valid K block and multiplies a zero A, so it adds nothing)
NKQ = QL // 128
CQ_STEPS = (NKQ + 3) // 4
assert QL % 128 == 0


def cq_step(kq, i):
    """K128 step i of quarter kq, clamped into [0, NKQ) (the clamped ones are zeroed in faq)."""
    if i < CQ_STEPS - 1 or NKQ % 4 == 0:
        return kq + 4 * i
    return fx.min(kq + 4 * i, I32(NKQ - 1))


def stage_C_pre(c):
    """stage C's loads that need no A2 (issued before its wait): this wave's wqb K steps (MT == 1) and the epilogue's
    RoPE cos / sin. Plain python (no control flow): its values go to stage_C as c["preC"]. The step issues it before
    stage_kv, so the kv CTAs' (224 ..) weights are in flight during their kv rows (issued after them, their C ended
    ~1 us after every other CTA's: the last cflag, which D waits for)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    if fx.const_expr(C_EPI8(MT)):   # (c1) the 8-wave epilogue's rows' positions first: the wqb loads below do not hold
        # the cos / sin loads behind them (the in-order load counter)
        wv_ = hx.opaque_v(w)
        rp_ = [hx.gload(c["rpos"] + i64((l // 16) * 8 + 2 * (wv_ % 4) + i) * 8, fx.Int64) for i in range(2)]
    preQ = None
    if MT == 1:   # (contract 6.5) this wave's wqb K steps issued before the wait
        n0p = (b + _jtile(w // 4) * CTAS) * 16
        brp = c["wqb"] + i64(n0p + l % 16) * QL
        preQ = [(ld_op(brp, cq_step(w % 4, i) * 128, l),
                 hx.gload(c["wqb_s"] + i64(((n0p + l % 16) // 32) * (QL // 32) + cq_step(w % 4, i) * 4), I32, align=4))
                for i in range(CQ_STEPS)]
    # the epilogue's RoPE cos / sin (position -> table row: two dependent loads a row) before the wait: they do not
    # depend on A2, and after it they were the epilogue's critical path (two serial round trips behind the GEMV)
    if fx.const_expr(C_EPI8(MT)):   # (c1) the epilogue on 8 waves: wave w tile w // 4, rows 2 (w % 4), + 1 of its 8
        n0_p = (b + _jtile(wv_ // 4) * CTAS) * 16
        fi_p = fx.max((n0_p % HD + l % 16 - (HD - 64)) // 2, I32(0))
        rcs = [(hx.gload(c["rcos"] + (rp_[i] * 32 + i64(fi_p)) * 2, BF16).to(F32),
                hx.gload(c["rsin"] + (rp_[i] * 32 + i64(fi_p)) * 2, BF16).to(F32)) for i in range(2)]   # (rope_cs's loads)
        return preQ, rcs
    mi_p = fx.min(w % 3, I32(MT - 1))
    n0_p = (b + _jtile(w // 3) * CTAS) * 16
    fi_p = fx.max((n0_p % HD + l % 16 - (HD - 64)) // 2, I32(0))
    rcs = [rope_cs(c, mi_p * 16 + (l // 16) * 8 + i, fi_p) for i in range(8)]
    return preQ, rcs


C_PAD = 1280   # (layout) bytes: the code saved, skipped over (the 81bfed6ca addresses past stage C, within ~64 B)


def _jtile(j):
    """wq_b's N tile (of NJ a CTA) of a wave's slot j: TP8 has one tile a CTA, so the waves of the second slot repeat tile 0."""
    return j if NJ == 2 else I32(0)


def C_EPI8(MT):
    """(c1) stage C's epilogue (the 4 quarter partials' sum, the row rstd, RoPE, the q stores) on all 8 waves: wave w
    tile w // 4, rows 2 (w % 4), + 1 of the lane's 8 -- not waves 0 / 3 each 8 rows in series (the same arithmetic)."""
    return MT == 1 and THREADS == 256


@ASTRewriter.transform
def stage_C(c):
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    if fx.const_expr("preC" in c):
        preQ, rcs = c["preC"]
    else:
        preQ, rcs = stage_C_pre(c)
    mi_p = fx.min(w % 3, I32(MT - 1))
    if fx.const_expr("a2flag" in c):   # (v3 e3) the q blocks of A2 (wave 0: 2 tags a lane)
        hx.wait_tags_r(c["qr8"] + i64(A2_BASE), A2R, A2_TAG, QL // 32, c["a2tag"], w, l, 8)
        hx.bar()
    if w == 4:   # a spare wave (TP8: NJ == 1, waves 4..7 have no GEMV) sums the 40 blocks' row-sum shares into LDS before the epilogue's barrier
        ssl_ = a2_ss_red(c, a2_ss_ld(c))
        if l == 0:
            for i_ in range_constexpr(6):
                hx.lstore(c["sm"] + A2_SSO + i_ * 4, ssl_[i_])
    # the rows' sums of squares (complete once every A2 flag is in): issued before the GEMV, used after it
    if fx.const_expr(C_EPI8(MT)):
        ssv = None   # (the row sums: the spare wave's LDS words, read in the epilogue)
    else:
        raise ValueError("the a2 regions: TP8 c1 (MT == 1, 8-wave epilogue) only")
    llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)   # (p2al CS) upstream size changes absorbed
    if fx.const_expr(MT == 1):
        # (v2) the CTA's 2 tiles x 4 K quarters on the 8 waves (operands in flight), partials summed in LDS by waves 0 / 4
        jq = _jtile(w // 4)
        kq = w % 4
        n0q = (b + jq * CTAS) * 16
        arq = c["qr8"] + i64(fx.min(l % 16, I32(c["TR"] - 1))) * QL   # (rows past TR: the last row again, cached)

        def faq(i):
            kb = cq_step(kq, i) * 128
            rowq_ = fx.min(l % 16, I32(c["TR"] - 1))
            a = a2_ld_op(c, rowq_, kb, l)
            if fx.const_expr(i == CQ_STEPS - 1 and NKQ % 4 != 0):   # the ragged last step: zero A on the quarters past NKQ
                live = kq < I32(NKQ - 4 * (CQ_STEPS - 1))
                a = fx.Vector.from_elements([live.select(a[e], I32(0)) for e in range(16)], I32)
            return a, a2_codes(c, rowq_, kb)

        if fx.const_expr(NJ == 2):
            accq = mx_loop(CQ_STEPS, faq, lambda i: preQ[i])
            hx.lstore(c["sm"] + ((w * 32 + l) * 8) * 4, accq)
        else:   # NJ == 1: waves 4..7 repeat waves 0..3's tile and K quarter; the epilogue reads only waves 0..3's partials
            if w < 4:
                hx.lstore(c["sm"] + ((w * 32 + l) * 8) * 4, mx_loop(CQ_STEPS, faq, lambda i: preQ[i]))
        hx.bar()
    if fx.const_expr(C_EPI8(MT)):
        wv = hx.opaque_v(w)   # (in a VGPR: the row / address arithmetic not in SGPRs)
        j = _jtile(wv // 4)
        n0 = (b + j * CTAS) * 16
        i0 = 2 * (wv % 4)
        ssv = [hx.lload(c["sm"] + A2_SSO + fx.min((l // 16) * 8 + i0 + kk_, I32(5)) * 4, F32) for kk_ in range(2)]   # (the rows' summed squares)
        is_rope = n0 % HD >= HD - 64
        odd = (l & 1) == 1
        for k in range(hx.opaque_s(I32(2)) if NJ == 2 else (w < 4).select(hx.opaque_s(I32(2)), I32(0))):   # (a runtime loop: one row's code; rows i0, i0 + 1; NJ == 1: waves 4..7 repeat waves 0..3's rows)
            a_ = hx.lload(c["sm"] + (((4 * j) * 32 + l) * 8 + i0 + k) * 4, F32)
            for qq in range_constexpr(1, 4):
                a_ = a_ + hx.lload(c["sm"] + (((4 * j + qq) * 32 + l) * 8 + i0 + k) * 4, F32)
            ssk = (k == 0).select(ssv[0], ssv[1])
            csk = (k == 0).select(rcs[0][0], rcs[1][0])
            snk = (k == 0).select(rcs[0][1], rcs[1][1])
            cvk = a_ * rsq(ssk / F32(QL) + F32(NORM_EPS))
            x = cvk.to(BF16).to(F32)
            y = cvk.shuffle_xor(1, 32).to(BF16).to(F32)
            rv_ = is_rope.select(odd.select(y * snk + x * csk, x * csk - y * snk), cvk)
            c["stx"](c["q"] + i64(((l // 16) * 8 + i0 + k) * NQ + n0 + l % 16) * 2, rv_.to(BF16))
    else:
        if (w < 6) & (w % 3 < MT):
            j = _jtile(w // 3)
            mi = w % 3
            n0 = (b + j * CTAS) * 16
            arow = c["qr8"] + i64(mi * 16 + l % 16) * QL
            brow = c["wqb"] + i64(n0 + l % 16) * QL

            def fa(i):
                kb = i * 128
                return ld_op(arow, kb, l), hx.gload(c["qrs"] + i64((mi * 16 + l % 16) * (QL // 32) + kb // 32), I32, align=4)

            def fb(i):
                kb = i * 128
                return ld_op(brow, kb, l), hx.gload(c["wqb_s"] + i64(((n0 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

            if fx.const_expr(MT == 1):   # tile j's 4 quarter partials (waves 4 j .. 4 j + 3), in order
                acc = hx.lload(c["sm"] + (((4 * j) * 32 + l) * 8) * 4, F32, 8)
                for qq in range_constexpr(1, 4):
                    rv = hx.lload(c["sm"] + (((4 * j + qq) * 32 + l) * 8) * 4, F32, 8)
                    acc = fx.Vector.from_elements([acc[i] + rv[i] for i in range(8)], F32)
            else:
                acc = mx_loop(QL // 128, fa, fb)
            cv = [acc[i] * rsq(ssv[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
            is_rope = n0 % HD >= HD - 64
            fi = fx.max((n0 % HD + l % 16 - (HD - 64)) // 2, I32(0))
            odd = (l & 1) == 1
            res = []
            for i in range_constexpr(8):
                r = mi * 16 + (l // 16) * 8 + i
                x = cv[i].to(BF16).to(F32)
                y = cv[i].shuffle_xor(1, 32).to(BF16).to(F32)
                cs, sn = rcs[i]
                res.append(is_rope.select(odd.select(y * sn + x * cs, x * cs - y * sn), cv[i]))
            for i in range_constexpr(8):
                c["stx"](c["q"] + i64((mi * 16 + (l // 16) * 8 + i) * NQ + n0 + l % 16) * 2, res[i].to(BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's two q tiles out
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["cflag"] + i64(b) * 8, I32(0), c["ctag"])
    if fx.const_expr(C_EPI8(MT) and C_PAD > 0):   # (layout) the code the 8-wave A sums / C epilogue saved, skipped over:
        # every later stage at its former address (a branch over it, never executed)
        llvm.inline_asm(None, [], f"s_branch {C_PAD // 4 - 1}\n" + "s_nop 0\n" * (C_PAD // 4 - 1), "", has_side_effects=True)


# ------------------------------------------------------------------ D: attention (gathered keys), o as MXFP8
SEL_SLOT = 16   # bytes a pick slot of a selecting layer's irow table: {real, tag, pool row, tag} (topk._sel_put); ksel's reads use the pool row at +8


@ASTRewriter.transform
def _selr(c, tok, key, poll):
    """The pool row of a pick: slot (tok, key) of the SEL_SLOT-byte {real, tag, prow, tag} table, prow at +8. poll (a runtime
    bool, or None): the layer's own selection -- the word is polled until it carries this layer's tag (bounded: POLL_TICKS;
    the selection's CTAs publish it as data, no handoff precedes D); else a plain load (an earlier layer's selection, or the
    draft's: complete before this layer's chain began)."""
    ad = c["ksel"] + i64(tok * KG_TOPK + fx.min(key, I32(KG_TOPK - 1))) * SEL_SLOT + 8
    if fx.const_expr(poll is None):
        return hx.gload(ad, I32)
    r = I32(0)
    if poll:
        n0 = fx.Int64(0)   # (TP8: an iteration bound, no clock read in the loop -- 6d2716050)
        pg = hx.peek(ad)
        while (pg[1] != c["seltag"]) & (n0 < fx.Int64(hx.POLL_ITERS // 16)):
            n0 = n0 + fx.Int64(1)
            hx.s_sleep(16)   # (polite poll: s_sleep(1) from 256 CTAs starved the pick stores, 0.5 s-class stalls at n ~ 500..4000)
            pg = hx.peek(ad)
        r = pg[0]
    else:
        r = hx.gload(ad, I32)
    return r


@ASTRewriter.transform
def _kg_rows(c, t, r0, jj, sm, o, RPC, TR, poll=None):
    """This CTA's KC keys of each of its RPC rows -> absolute pool rows in LDS ids (attention.py _key_row: the
    n_sel selected rows first, then the window rows oldest first base + ring_off + (first + key - n_sel) % ring_slots); keys
    past kv_len = n_sel + count clamp to the last valid key's row (masked in the softmax); kv_len -> LDS kvl."""
    if t < RPC * KC:
        rr = t // KC
        tok = r0 + rr
        if fx.const_expr(TR % RPC != 0):   # the last cluster's rows past TR: the last row's keys (their outputs are not stored)
            tok = fx.min(tok, I32(TR - 1))
        first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
        count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
        base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
        nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))   # index_plan.selected = winners(bound, TOPK)
        kvl = nsel + count
        key = fx.min(jj * KC + t % KC, kvl - 1)
        picked = key < nsel
        selr = _selr(c, tok, key, None if poll is None else (poll & picked))
        win = base + c["kring_off"] + (first + key - nsel) % KG_RING
        if fx.const_expr(kv_fp4_of(c)):
            # FP4 KV: a key is a row of one of two sources, tagged (packed_rows' tagged rows): 2 r a main pool row (E2M1),
            # 2 r + 1 a window ring row (MXFP8); a row with no key (kv_len 0) reads ring row 0 (masked)
            tag = picked.select(selr * 2, win * 2 + 1)
            hx.lstore(sm + o["ids"] + t * 4, (kvl > I32(0)).select(tag, I32(1)))
        else:
            hx.lstore(sm + o["ids"] + t * 4, picked.select(selr, win))
        if t % KC == 0:
            hx.lstore(sm + o["kvl"] + rr * 4, kvl)


KDQ_IT = KC * 32 // THREADS   # (FP4 KV) decode: a wave a key, a lane 16 dims -- the CTA's KC keys in KDQ_IT passes
def _kg_rows_wave(c, l, tok, jj, kg0, NIT, TR, poll=None):
    """(e1w) _kg_rows' pool row of key kg0 + l (lane l < NIT; other lanes a clamped copy) of row tok, computed by the
    wave that gathers it (the same loads / arithmetic as _kg_rows: the same integers), so the gather needs no CTA
    barrier behind _kg_rows' LDS ids."""
    first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
    count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
    base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
    nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))
    kvl = nsel + count
    key = fx.min(jj * KC + kg0 + fx.min(l, I32(NIT - 1)), kvl - 1)
    picked = key < nsel
    selr = _selr(c, tok, key, None if poll is None else (poll & picked))
    win = base + c["kring_off"] + (first + key - nsel) % KG_RING
    return picked.select(selr, win)


assert KC * 32 % THREADS == 0


def _iprefetch(kb):
    """Instruction prefetch of the next kb KB of code (s_prefetch_inst_pc_rel, 4 KB a request; step.iprefetch's)."""
    for off in range(0, kb * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, 31", "", has_side_effects=True)


@ASTRewriter.transform
def _kg_fetch(c, t, sm, o, rr):
    """(FP4 KV) row rr's KC keys (tagged rows in LDS ids, _kg_rows): each key row's raw bytes -> its 528 B LDS slot by
    async 16-byte copies, as the BF16 rows are fetched: a wave a key (its format wave-uniform), lane l chunk l -- a window
    row 32 data chunks + lane 0 its 16 B of E8M0 codes; a main row 16 data chunks (lanes 0..15) + its 32 B of E4M3 scales
    (lanes 16, 17)."""
    w = t // 32
    l = t % 32
    kwd, kws, kmd, kms = c["kwd"], c["kws"], c["kmd"], c["kms"]
    for it in range(hx.opaque_s(I32(KDQ_IT))):   # (a runtime loop: the D code runs cold each layer -- I-cache)
        key = w + it * (THREADS // 32)
        idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
        r = i64(idv >> 1)
        slot = sm + o["stg"] + (rr * KC + key) * KG_WIN_FP8_BYTES
        if (idv & I32(1)) != I32(0):
            hx.async_to_lds_b128(kwd + r * KG_WIN_DATA + i64(l * 16), slot + l * 16, 0)
            if l == 0:
                hx.async_to_lds_b128(kws + r * KG_WIN_SCALE, slot + KG_WIN_DATA, 0)
        if ((idv & I32(1)) == I32(0)) & (l < 18):
            src = (l < 16).select(kmd + r * KG_MAIN_DATA + i64(l * 16), kms + r * KG_MAIN_SCALE + i64((l - 16) * 16))
            hx.async_to_lds_b128(src, slot + l * 16, 0)


def _fp8_row16(dst, d0, d1, sw, l):
    """(FP4 KV) a window ring row's 16 dims 16 l .. (16 E4M3 bytes d0 / d1, the scale dword sw holding their E8M0 code)
    -> 16 BF16 at LDS dst: e4m3 * 2^(code - 127), exact (packed_rows._read_plane, FP8)."""
    stp = hx.e8m0_f32((sw >> (((l // 2) % 4) * 8)) & I32(255))
    for h, d in enumerate((d0, d1)):
        v = hx.fp8x8_f32((d[0], d[1]))
        hx.lstore(dst + 16 * h, fx.Vector.from_elements([(v[e] * stp).to(BF16) for e in range(8)], BF16))


def _fp4_row16(dst, d0, sw, l):
    """(FP4 KV) a main pool row's 16 dims 16 l .. (8 bytes of E2M1 nibbles d0, even dim low; the scale dword sw holding
    their group's E4M3) -> 16 BF16 at LDS dst: e2m1 * f32(e4m3), exact (packed_rows._read_plane, FP4)."""
    sc = hx.e4m3_f32(sw >> ((l % 4) * 8))
    for h in range(2):
        v = hx.fp4x8_f32(d0[h])
        hx.lstore(dst + 16 * h, fx.Vector.from_elements([(v[e] * sc).to(BF16) for e in range(8)], BF16))


def _kg_load(sm, o, rr, key, l):
    """(FP4 KV) a staged key row's bytes for lane l: (tag, data 8 + 8 B, scale dword) -- a window row's 16 bytes at 16 l,
    a main row's 8 at 8 l (the next 8 unused)."""
    idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
    slot = sm + o["stg"] + (rr * KC + key) * KG_WIN_FP8_BYTES
    isw = (idv & I32(1)) != I32(0)
    da = slot + isw.select(l * 16, l * 8)
    sa = slot + isw.select(KG_WIN_DATA + (l // 8) * 4, KG_MAIN_DATA + (l // 4) * 4)
    return idv, hx.lload(da, I32, 2), hx.lload(da + 8, I32, 2), hx.lload(sa, I32)


@ASTRewriter.transform
def _kg_store(sm, o, rr, key, l, ld, live):
    """(FP4 KV) one staged key row's lane share -> 16 BF16 of LDS k (the format branch wave-uniform)."""
    idv, d0, d1, sw = ld
    dst = sm + o["k"] + ((rr * 48 + key) * HP + l * 16) * 2
    if live & ((idv & I32(1)) != I32(0)):
        _fp8_row16(dst, d0, d1, sw, l)
    if live & ((idv & I32(1)) == I32(0)):
        _fp4_row16(dst, d0, sw, l)


@ASTRewriter.transform
def _kg_decode(c, t, sm, o, rr):
    """(FP4 KV) row rr's staged key rows (landed, after a barrier) -> BF16 rows of LDS k, as the BF16 pool's rows land
    there: a wave a key (its format branch wave-uniform), a lane 16 dims, every wave busy. A runtime loop, one key an
    iteration: the D code runs cold each layer -- fully unrolled (~8 KB of instructions) the decode took ~1.5 us more in
    I-cache misses than in its loop latency, and two keys an iteration measured slower than one."""
    w = t // 32
    l = t % 32
    for it in range(hx.opaque_s(I32(KDQ_IT))):
        key = w + it * (THREADS // 32)
        _kg_store(sm, o, rr, key, l, _kg_load(sm, o, rr, key, l), key < I32(KC))


@ASTRewriter.transform
def stage_D(c):
    t, b, w, l, sm, o = c["t"], c["b"], c["w"], c["l"], c["sm"], c["o"]
    TR, RPC, QV = c["TR"], c["RPC"], c["QV"]
    # (code size: D runs cold each layer -- I-cache) t's range known: its divisions / remainders by powers of two are
    # shifts / masks, not signed-division sequences (t is an opaque value)
    t = t & I32(THREADS - 1)
    w = t // 32
    l = t % 32
    cl = b // CL
    jj = b % CL
    r0 = cl * RPC
    if fx.const_expr(kv_fp4_of(c)):   # (FP4 KV) D's code -> the I-cache while the kv rows' flags are awaited
        _iprefetch(12)
    # every row: ceil(TR / RPC) clusters (a draft width 5 B need not be a multiple of RPC)
    # dwait (the caller's, a wave's vector load of the layer's lflags issued here, used only at the q copies below):
    # False on the indexer layers -- there C's q tiles are polled early (the cflag wait before the picks: selown), or
    # (INDEX_QUANT with no scorer: step.py) every C CTA's q tiles are stored out before a device-wide handoff. Absent
    # (the draft launch): always poll.
    dw = "dwait" in c
    dwv = c["dwait"] if dw else None
    poll = c["selown"] if "selown" in c else None   # (an indexer layer: its picks are polled as data, C's flags polled below)
    if cl < (TR + RPC - 1) // RPC:
        # (p1a) the merge's RoPE cos / sin (last 64 dims; position -> table row: two dependent loads) and sink weight: step
        # tables / weights only (no C output, no selection) -- issued before the kv-ring flag wait, rpos's round trip under the poll
        rrow = r0 + fx.min(t // 8, I32(QV - 1)) // HPAD   # (the merge: 8 lanes a qv)
        if fx.const_expr(WMERGE(QV)):   # (m8w) RoPE lanes l < 16 of wave w: qv 2 w + l // 8
            rrow = r0 + fx.min(w * 2 + (l % 16) // 8, I32(QV - 1)) // HPAD
        if fx.const_expr(TR % RPC != 0):
            rrow = fx.min(rrow, I32(TR - 1))
        rf0 = fx.max(jj * 32 - (HD - 64), I32(0)) // 2
        rpp = hx.gload(c["rpos"] + i64(rrow) * 8, fx.Int64)
        msk = _d_merge_sink(c, w, l)   # (c1) the merge's sink weight too
        if fx.const_expr("cflag" in c):   # (v3 e4) the kv ring rows first: the key rows load while C still runs
            if fx.const_expr(kv_fp4_of(c)):
                hx.wait_flags(c["kvflag"], (TR + 3) // 4, c["kvtag"], w, l, 8)
                hx.bar()
        rcv = hx.gload(c["rcos"] + (rpp * 32 + i64(rf0 + 2 * (t % 8))) * 2, BF16, 2)   # this lane's 2 pairs
        rsv = hx.gload(c["rsin"] + (rpp * 32 + i64(rf0 + 2 * (t % 8))) * 2, BF16, 2)   # this lane's 2 pairs
        if fx.const_expr(("selown" in c) and ("cflag" in c)):   # (selown) no device handoff before D on an indexer layer: C's q tiles here (long done)
            if poll:
                hx.wait_flags(c["cflag"], CTAS, c["ctag"], w, l, 8)
                hx.bar()
        _kg_rows(c, t, r0, jj, sm, o, RPC, TR, poll)
        if fx.const_expr(kv_fp4_of(c)):   # (e1w) only the FP4 fetch reads _kg_rows' LDS ids across waves
            hx.bar()
        if fx.const_expr(kv_fp4_of(c)):   # FP4 KV: the raw key rows staged by async copies (decoded below)
            for rr in range_constexpr(RPC):
                _kg_fetch(c, t, sm, o, rr)
        else:
            # a thread's keys consecutive (its 16 B chunk cc of NIT key rows): their pool rows are NIT LDS words loaded
            # together, then NIT gathers back to back -- the runtime loop waited for each key's LDS load (s_wait_dscnt 0)
            # before its gather, NIT serial LDS round trips on D's entry (the same bytes to the same LDS slots)
            NIT = KC * HD // 8 // THREADS
            assert NIT * THREADS == KC * HD // 8
            kg0 = (t // (HD // 8)) * NIT
            cc = t % (HD // 8)
            idls_ = []
            for rr in range_constexpr(RPC):
                # (e1w) the wave's NIT pool rows computed in the wave (lane j: key kg0 + j), broadcast by ds_bpermute
                tok_ = r0 + rr
                if fx.const_expr(TR % RPC != 0):
                    tok_ = fx.min(tok_, I32(TR - 1))
                idw = _kg_rows_wave(c, l, tok_, jj, kg0, NIT, TR, poll)
                idls_.append([hx.lane_gather(idw, I32(j)) for j in range(NIT)])   # absolute pool rows
            hx.wait_flags(c["kvflag"], (TR + 3) // 4, c["kvtag"], w, l, 8)   # (dpre) the kv ring rows: only the gathers need them
            hx.bar()
            for rr in range_constexpr(RPC):
                idl = idls_[rr]
                for j in range_constexpr(NIT):
                    hx.async_to_lds_b128(c["kv"] + (i64(idl[j]) * KG_ROW + i64(cc * 8)) * 2,
                                         sm + o["k"] + ((rr * 48 + kg0 + j) * HP + cc * 8) * 2, 0)
        NZ = RPC * (48 - KC) * HD // 8
        if fx.const_expr(NZ % THREADS == 0 and NZ <= 2 * THREADS):   # (c1: 2 chunks a thread) straight-line, t's range
            # known: shifts / masks, not a runtime loop's signed-division sequences (D runs cold each layer -- I-cache)
            for it in range_constexpr(NZ // THREADS):
                i = t + it * THREADS
                bb = i // ((48 - KC) * HD // 8)
                rem = i % ((48 - KC) * HD // 8)
                hx.lstore(sm + o["k"] + ((bb * 48 + KC + rem // (HD // 8)) * HP + (rem % (HD // 8)) * 8) * 2, fx.Vector.filled(4, 0, I32))
        else:
            for it in range(hx.opaque_s(I32((NZ + THREADS - 1) // THREADS))):
                i = t + it * THREADS
                if i < NZ:
                    bb = i // ((48 - KC) * HD // 8)
                    rem = i % ((48 - KC) * HD // 8)
                    hx.lstore(sm + o["k"] + ((bb * 48 + KC + rem // (HD // 8)) * HP + (rem % (HD // 8)) * 8) * 2, fx.Vector.filled(4, 0, I32))
        if fx.const_expr(kv_fp4_of(c)):   # FP4 KV: the staged key rows -> BF16 key rows, while C still runs
            hx.wait_asynccnt0()
            hx.bar()
            for rr in range_constexpr(RPC):
                _kg_decode(c, t, sm, o, rr)
        if fx.const_expr("cflag" in c):   # every C CTA's q tiles: only the q copies wait for them (not where dwait is False)
            if fx.const_expr(not dw):
                hx.wait_flags(c["cflag"], CTAS, c["ctag"], w, l, 8)
                hx.bar()
            else:
                if hx.likely(dwv):
                    # (hpp2) helper wave 8 polled C's flags from the layer's entry (step.target_layer): its LDS tag
                    if w == 0:
                        h0 = fx.Int64(0)
                        while (hx.lload(sm + hpp_word(TR), I32, scope="workgroup") != c["ctag"]) & (h0 < fx.Int64(hx.POLL_ITERS)):
                            h0 = h0 + fx.Int64(1)
                            hx.s_sleep(1)
                    hx.bar()
        for it in range(QV * HD // 8 // THREADS):
            i = t + it * THREADS
            qv = i // (HD // 8)
            cc = i % (HD // 8)
            qrow = r0 + qv // HPAD
            qh = qv % HPAD
            if fx.const_expr(H < HPAD):   # (ragged tile) the padded rows copy the last head
                qh = fx.min(qh, I32(H - 1))
            if fx.const_expr(TR % RPC != 0):
                qrow = fx.min(qrow, I32(TR - 1))
            hx.async_to_lds_b128(c["q"] + i64((qrow * H + qh) * HD + cc * 8) * 2,
                                 sm + o["q"] + (qv * HP + cc * 8) * 2, 0)
        pp = c["apart"] + i64(b * QV * HD) * 2
        hx.wait_asynccnt0()
        hx.bar()
        for tt in range(hx.opaque_s(I32(2))):   # (opaque trip count: kept a loop)
            tile = w + tt * 8
            if tile < RPC * 3:
                mi = tile // 3
                ni = tile % 3
                acc = fx.Vector.filled(8, 0.0, F32)
                # (qkb) QKB steps' q / key operands loaded together, then their WMMAs: the unbatched loop was compiled
                # with an s_wait_dscnt 0 before every WMMA (a serial LDS round trip a step) wherever the register
                # allocation allowed no earlier issue; the same WMMAs in the same order, the same accumulator
                for kg in range_constexpr(HD // 32 // QKB):
                    avs, bvs = [], []
                    for kj in range_constexpr(QKB):
                        d0 = (kg * QKB + kj) * 32 + (l // 16) * 16
                        avs.append(hx.lload(sm + o["q"] + ((mi * HPAD + l % 16) * HP + d0) * 2, BF16, 16))
                        bvs.append(hx.lload(sm + o["k"] + ((mi * 48 + ni * 16 + l % 16) * HP + d0) * 2, BF16, 16))
                    for kj in range_constexpr(QKB):
                        acc = hx.wmma_bf16(avs[kj], bvs[kj], acc)
                for i in range_constexpr(8):
                    hx.lstore(sm + o["s"] + ((mi * HPAD + (l // 16) * 8 + i) * 48 + ni * 16 + l % 16) * 4, acc[i] * c["scale"])
        hx.bar()
        sg = t % 5
        a5 = t < QV * 5
        sq = fx.min(t // 5, I32(QV - 1))
        svv = hx.lload(sm + o["s"] + (sq * 48 + sg * 8) * 4, F32, 8)
        sv = [svv[e] for e in range(8)]
        kvl = hx.lload(sm + o["kvl"] + (sq // HPAD) * 4, I32)   # keys >= this row's kv_len take no weight
        kval = [(jj * KC + sg * 8 + e) < kvl for e in range(8)]
        sv = [kval[e].select(sv[e], F32(-1e30)) for e in range(8)]
        mloc = sv[0]
        for e in range_constexpr(1, 8):
            mloc = fx.max(mloc, sv[e])
        if a5:
            hx.lstore(sm + o["red"] + (sq * 5 + sg) * 4, mloc)
        hx.bar()
        if a5:
            m = hx.lload(sm + o["red"] + sq * 5 * 4, F32)
            for g in range_constexpr(1, 5):
                m = fx.max(m, hx.lload(sm + o["red"] + (sq * 5 + g) * 4, F32))
            pb = [expf(sv[e] - m).to(BF16) for e in range(8)]
            pb = [kval[e].select(pb[e], BF16(0.0)) for e in range(8)]   # keys >= kv_len: no weight
            ssum = F32(0.0)
            for e in range_constexpr(8):
                ssum = ssum + pb[e].to(F32)
            hx.lstore(sm + o["p"] + (sq * KP + sg * 8) * 2, fx.Vector.from_elements(pb, BF16))
            if sg == 0:
                z = fx.Vector.filled(4, 0, I32)
                hx.lstore(sm + o["p"] + (sq * KP + 40) * 2, z)
                hx.lstore(sm + o["p"] + (sq * KP + 48) * 2, z)
                hx.lstore(sm + o["p"] + (sq * KP + 56) * 2, z)
                hx.lstore(sm + o["m"] + sq * 4, m)
            hx.lstore(sm + o["red2"] + (sq * 5 + sg) * 4, ssum)
        hx.bar()
        if t < QV:
            s5 = F32(0.0)
            for g in range_constexpr(5):
                s5 = s5 + hx.lload(sm + o["red2"] + (t * 5 + g) * 4, F32)
            hx.lstore(sm + o["l"] + t * 4, s5)
            if fx.const_expr("a1flag" not in c):   # (dmo) this segment's m / l out now (m in LDS past the barrier above),
                # before the PV tiles: no CTA barrier after them only to read m / l back
                hx.gstore(c["aml"] + i64(b * QV * 2 + t * 2) * 4, hx.lload(sm + o["m"] + t * 4, F32))
                hx.gstore(c["aml"] + i64(b * QV * 2 + t * 2 + 1) * 4, s5)
        hh = l // 16
        for rr in range(hx.opaque_s(I32(RPC))):   # runtime loops over the rows and the 4 N tiles (code size; opaque trip
            # counts: LLVM would unroll constant ones back)
            av = []
            for ks in range_constexpr(2):
                p0 = hx.lload(sm + o["p"] + ((rr * HPAD + l % 16) * KP + ks * 32 + 8 * hh) * 2, BF16, 8)
                p1 = hx.lload(sm + o["p"] + ((rr * HPAD + l % 16) * KP + ks * 32 + 16 + 8 * hh) * 2, BF16, 8)
                av.append(fx.Vector.from_elements([p0[e] for e in range(8)] + [p1[e] for e in range(8)], BF16))
            vl = {}   # (qkb) every ds_load_tr16 of the 4 N tiles before their WMMAs (the loads were one round trip a tile)
            for n in range_constexpr(4):
                nd_ = w * 4 + n
                for ks in range_constexpr(2):
                    for blk in range_constexpr(2):
                        if fx.const_expr(ks * 32 + blk * 16 < 48):
                            vl[(n, ks, blk)] = hx.ds_load_tr16(sm + o["k"] + ((rr * 48 + ks * 32 + blk * 16 + 8 * hh + l % 8) * HP + nd_ * 16 + 8 * ((l // 8) % 2)) * 2)
            for n in range_constexpr(4):
                nd = w * 4 + n
                acc = fx.Vector.filled(8, 0.0, F32)
                for ks in range_constexpr(2):
                    parts = []
                    for blk in range_constexpr(2):
                        if fx.const_expr(ks * 32 + blk * 16 >= 48):
                            # keys 48..63 (p = 0) lie past this row's 48 key slots, in the next row's keys or the q
                            # region: zeros, not those values (0 x NaN there made a NaN row poison its neighbour --
                            # across requests in the draft's 3-row clusters)
                            parts += [BF16(0.0)] * 8
                        else:
                            v8 = vl[(n, ks, blk)]
                            parts += [v8[e] for e in range(8)]
                    acc = hx.wmma_bf16(av[ks], fx.Vector.from_elements(parts, BF16), acc)
                if fx.const_expr(WMERGE(QV)):   # [qv / 4][dim][qv % 4]: the merge's wave reads its 4 qv x 32 dims contiguous
                    qg = (rr * HPAD + (l // 16) * 8) // 4
                    for h2 in range_constexpr(2):
                        hx.gstore(pp + i64(((qg + h2) * HD + nd * 16 + l % 16) * 4) * 2,
                                  fx.Vector.from_elements([acc[4 * h2 + i].to(BF16) for i in range(4)], BF16))
                else:
                    hx.gstore(pp + i64((nd * 16 + l % 16) * QV + rr * HPAD + (l // 16) * 8) * 2,
                              fx.Vector.from_elements([acc[i].to(BF16) for i in range(8)], BF16))
        if fx.const_expr("a1flag" in c):   # (design 8: A1) the partials out: one LL flag; the merge runs on the A2 CTAs
            hx.bar()
            if t < QV:
                hx.gstore(c["aml"] + i64(b * QV * 2 + t * 2) * 4, hx.lload(sm + o["m"] + t * 4, F32))
                hx.gstore(c["aml"] + i64(b * QV * 2 + t * 2 + 1) * 4, hx.lload(sm + o["l"] + t * 4, F32))
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.put(c["a1flag"] + i64(cl * CL + jj) * 8, I32(0), c["a1tag"])
        else:
            mg = _d_merge_pre(c, cl, jj, w, l, msk)   # (c1) the merge's operand bases, before the cluster sync
            cluster_sync()
            _d_merge(c, cl, jj, rcv, rsv, mg)


def _d_merge_sink(c, w, l):
    """(c1, WMERGE) the merge's sink weight of lane l's qv 4 w + l // 8 (wave w < 4; others a clamped copy): loaded at D's
    entry with the RoPE rows (a load issued just before the cluster sync would hold its release fence)."""
    QV = c["QV"]
    if fx.const_expr(not WMERGE(QV)):
        return None
    return hx.gload(c["sink"] + i64(_head_of(fx.min(w * 2 + l // 16, I32(QV - 1)))) * 4, F32)   # (m8w) qv 2 w + l // 16


def _d_merge_pre(c, cl, jj, w, l, snk):
    """(c1, WMERGE) the merge's operand bases, before the cluster sync: lane l of wave w < 4 -- its partials' (dim l,
    qv 4 w ..; partial p at + p * QV * HD * 2 B, immediate offsets), its two (m, l) pairs' (qv 4 w + l // 8, segments
    2 (l % 8), + 1). The pointers are scalar table loads: issued here, not after the cluster barrier."""
    QV = c["QV"]
    if fx.const_expr(not WMERGE(QV)):
        return None
    c0 = cl * CL
    # (m8w) wave w: the dword of qv 2 w, 2 w + 1 (in [qv / 4][dim][qv % 4]); lane l: segment l % 16 of qv 2 w + l // 16
    pvb = c["apart"] + i64(c0 * QV * HD * 2) + i64((((w // 2) * HD + jj * 32 + l) * 4 + (w % 2) * 2) * 2)
    mlb = c["aml"] + i64(c0 * QV * 2 * 4) + i64(((l % 16) * QV * 2 + (w * 2 + l // 16) * 2) * 4)
    return pvb, mlb, snk


@ASTRewriter.transform
def _d_merge(c, cl, jj, rcv, rsv, mg=None):
    """D's merge of row cluster cl, dims jj * 32 .. + 31 of every head: the CL key segments' partials (apart / aml)
    log-sum-exp merged with the sink, RoPE of the last 64 dims, MXFP8 -> o8 / os, the e6 flag."""
    t, w, l, sm, o = c["t"], c["w"], c["l"], c["sm"], c["o"]
    TR, RPC, QV = c["TR"], c["RPC"], c["QV"]
    t = t & I32(THREADS - 1)   # (code size: t's range known, as in stage_D)
    w = t // 32
    l = t % 32
    r0 = cl * RPC
    c0 = cl * CL
    ob = sm + o["k"]
    if fx.const_expr(WMERGE(QV)):
        # c1 (QV 16): wave w < 4 merges qv 4 w .. + 3 (lane l: dim l of this CTA's 32), the qv its RoPE / MXFP8 lanes below
        # read -- every exchange in the merge stays inside the wave (LDS in program order, a wave barrier against code
        # motion), no CTA barrier. The weights by all 32 lanes: lane l of qv 4 w + l // 8 its segments 2 (l % 8), + 1 (one
        # (m, l) load each); the max by xor shuffles (exact in any order); exp / the l * f products as before, the products
        # summed in segment order by lane l % 8 == 0 (the same values, the same order: bit-identical)
        assert THREADS == 256   # (m8w: 8 waves x 2 qv = QV 16)
        if w < 8:   # (m8w) every wave: qv 2 w, 2 w + 1
            pvb, mlb, snk = mg
            pv2 = [hx.gload(pvb + i64(p * QV * HD * 2), I32) for p in range(CL)]   # (the bf16 pair of qv 2 w, 2 w + 1)
            ml = hx.gload(mlb, F32, 2)
            qw = w * 2 + l // 16
            sg = l % 16
            M = fx.max(snk, ml[0])
            for sh in range_constexpr(4):
                M = fx.max(M, M.shuffle_xor(1 << sh, 32))
            f0 = expf(ml[0] - M)
            sp = ml[1] * f0
            def _fmabf(a, b):   # (RM2xf) a * b rounded ONCE to bf16 by v_fma_mixlo_bf16 (as the LDS merge's lowering; two roundings pk_mul + cvt differ by 1 bf16 ulp in ~1e-5 of the outputs)
                r = llvm.inline_asm(hx.i32(), [F32(a).ir_value(), F32(b).ir_value()], "v_fma_mixlo_bf16 $0, $1, $2, neg(0)", "=v,v,v", has_side_effects=False)
                return (I32(r) << 16).bitcast(F32)
            def _rl(x, ln):
                return I32(hx._rd.readlane(hx.i32(), hx._v(I32(x.bitcast(I32))), hx._v(I32(ln)))).bitcast(F32)
            den = expf(snk - M)
            for p in range_constexpr(CL):   # (e4cs RM2x) den in the head's segment order e, s0 .. s15 (bit-identical to the LDS merge): DPP row_share:p = lane p of the 16-lane row
                den = den + I32(llvm.call_intrinsic(I32.ir_type, "llvm.amdgcn.update.dpp.i32",
                                                     [I32(sp.bitcast(I32)).ir_value(), I32(sp.bitcast(I32)).ir_value(), I32(0x150 + p).ir_value(),
                                                      I32(0xF).ir_value(), I32(0xF).ir_value(), (fx.Int32(0) != fx.Int32(0)).ir_value()], [], [])).bitcast(F32)
            inv = F32(1.0) / den
            fw = [[_rl(f0, e2 * 16 + p) for p in range(CL)] for e2 in range(2)]   # one exp a lane; the 16 weights of each qv broadcast by readlane
            iv = [_rl(inv, 0), _rl(inv, 16)]
            for e2 in range_constexpr(2):
                qv = w * 2 + e2
                num = F32(0.0)
                for p in range_constexpr(CL):
                    x = I32((pv2[p] << 16) if e2 == 0 else (pv2[p] & I32(-65536))).bitcast(F32)
                    num = num + x * fw[e2][p]
                hx.lstore(ob + (qv * 32 + l) * 4, _fmabf(num, iv[e2]))
            _wave_sync()
    else:
        # merge: thread g < QV*4 owns dim dd = g // (QV/8) of this CTA's 32 and 8 consecutive qv: one b128 load a partial
        QW = 4 if QV * 32 // 4 <= THREADS else 8   # qv a thread (all 256 threads busy at 2 rows a cluster)
        NG8 = QV * 32 // QW
        QG = QV // QW
        g8 = fx.min(t, I32(NG8 - 1))
        dd8 = g8 // QG
        q08 = (g8 % QG) * QW
        pv8 = [hx.gload(c["apart"] + i64(((c0 + p) * HD + jj * 32 + dd8) * QV + q08) * 2, BF16, QW) for p in range(CL)]
        if t < QV:
            snk = hx.gload(c["sink"] + i64(_head_of(t)) * 4, F32)
            mp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + t * 2) * 4, F32) for p in range(CL)]
            lp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + t * 2 + 1) * 4, F32) for p in range(CL)]
            M = snk
            for p in range_constexpr(CL):
                M = fx.max(M, mp[p])
            den = expf(snk - M)
            for p in range_constexpr(CL):
                f = expf(mp[p] - M)
                hx.lstore(sm + o["wgt"] + (t * WG + p) * 4, f)
                den = den + lp[p] * f
            hx.lstore(sm + o["wgt"] + (t * WG + CL) * 4, F32(1.0) / den)
        hx.bar()
        if t < NG8:
            for e in range_constexpr(QW):
                qv = q08 + e
                wq = [hx.lload(sm + o["wgt"] + (qv * WG + 4 * k) * 4, F32, 4) for k in range(CL // 4)]
                num = F32(0.0)
                for p in range_constexpr(CL):
                    num = num + pv8[p][e].to(F32) * wq[p // 4][p % 4]
                hx.lstore(ob + (qv * 32 + dd8) * 4, (num * hx.lload(sm + o["wgt"] + (qv * WG + CL) * 4, F32)).to(BF16).to(F32))
        hx.bar()
    # RoPE (the last 64 dims) and MXFP8 of each qv's 32 dims in registers: 8 lanes a qv (4 dims = 2 RoPE pairs each; the
    # block amax over the 8 lanes by xor shuffles -- the same values / code / words as one thread's 32: bit-identical)
    assert QV * 8 <= THREADS
    qm = fx.min(t // 8, I32(QV - 1))
    pq = t % 8
    live_q = t < QV * 8
    if fx.const_expr(WMERGE(QV)):   # (m8w) lanes l < 16 of wave w: qv 2 w + l // 8 (the wave's own qv)
        qm = fx.min(w * 2 + (l % 16) // 8, I32(QV - 1))
        pq = l % 8
        live_q = l < 16
    if fx.const_expr(TR % RPC != 0):   # the last cluster's rows past TR: not stored
        live_q = live_q & (r0 + qm // HPAD < TR)
    if fx.const_expr(H < HPAD):   # (ragged tile) the padded heads are not stored
        live_q = live_q & (qm % HPAD < H)
    v4 = hx.lload(ob + (qm * 32 + pq * 4) * 4, F32, 4)
    x = [v4[e] for e in range(4)]
    rot = []
    for k in range_constexpr(2):
        cs = rcv[k].to(F32)
        sn = rsv[k].to(F32)
        rot.append((x[2 * k] * cs + x[2 * k + 1] * sn).to(BF16).to(F32))
        rot.append((F32(0.0) - x[2 * k] * sn + x[2 * k + 1] * cs).to(BF16).to(F32))
    is_rope = jj * 32 >= HD - 64
    vals = [is_rope.select(rot[e], x[e]) for e in range(4)]
    amax = fx.max(fx.max(abs(vals[0]), abs(vals[1])), fx.max(abs(vals[2]), abs(vals[3])))
    for sh in range_constexpr(3):
        amax = fx.max(amax, amax.shuffle_xor(1 << sh, 32))
    code = e8m0_of(amax)
    word = q8words(vals, inv_pow2(code))[0]
    cx_ = code.shuffle_xor(8, 32)   # (p5fix B3) lane 8's code (qv half 1) to lane 0: both codes ride in the tag word's payload
    if live_q:
        reg_ = c["ypart"] + i64(((cl * CL + jj) * NHP + w) * 256)
        c["stx"](reg_ + i64(l * 4), word)
    if (l == 0) & (w * 2 < H):
        hx.put(c["ypart"] + i64(((cl * CL + jj) * NHP + w) * 256 + 72), (code & 255) | ((cx_ & 255) << 8), c["dtag"])




# ------------------------------------------------------------------ E: wo_a (K quarters, cluster sum, MXFP8 y)
@ASTRewriter.transform
def stage_E(c):
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    cgp = b // 4
    kq = b % 4
    g = cgp // 32
    nb = cgp * 32
    if fx.const_expr("dflag" in c):   # (v3 e6) every (row cluster, key segment) of D: wave 0, lanes poll 3 flags each
        NDF = ((TR + c["RPC"] - 1) // c["RPC"]) * CL
        hx.wait_flags(c["dflag"], NDF, c["dtag"], w, l, 8)
        hx.bar()
    if (w < 6) & (w % 3 < MT):
        jt = w // 3
        mi = w % 3
        n0 = nb + jt * 16
        arow = c["o8"] + i64((mi * 16 + l % 16) * NQ + g * KWOA + kq * 1024)
        brow = c["woa"] + i64((n0 + l % 16) * KWOA + kq * 1024)

        def fa(i):
            kb = i * 128
            return ld_op(arow, kb, l), hx.gload(c["os"] + i64((mi * 16 + l % 16) * (NQ // 32) + (g * KWOA + kq * 1024 + kb) // 32), I32, align=4)

        def fb(i):
            kb = i * 128
            return ld_op(brow, kb, l, nt=True), hx.gload(c["woa_s"] + i64(((n0 + l % 16) // 32) * (KWOA // 32) + (kq * 1024 + kb) // 32), I32, align=4)

        acc = mx_loop(8, fa, fb)
        yp = c["ypart"] + i64(b * T * 32) * 4
        for i in range_constexpr(8):
            hx.gstore(yp + i64((mi * 16 + (l // 16) * 8 + i) * 32 + jt * 16 + l % 16) * 4, acc[i])
    cluster_sync()
    if (t < 12 * 16) & (kq * 12 + t // 16 < TR):
        r = kq * 12 + t // 16
        cp = (t % 16) * 2
        v0 = F32(0.0)
        v1 = F32(0.0)
        for qq in range_constexpr(4):
            ypq = c["ypart"] + i64(((cgp * 4 + qq) * T + r) * 32 + cp) * 4
            v0 = v0 + hx.gload(ypq, F32)
            v1 = v1 + hx.gload(ypq + i64(4), F32)
        hx.lstore(sm + ((t // 16) * 32 + cp) * 4, v0.to(BF16).to(F32))
        hx.lstore(sm + ((t // 16) * 32 + cp + 1) * 4, v1.to(BF16).to(F32))
    hx.bar()
    if (t < 12) & (kq * 12 + t < TR):
        r = kq * 12 + t
        vq = [hx.lload(sm + (t * 32 + 4 * k) * 4, F32, 4) for k in range(8)]
        vals = [vq[e // 4][e % 4] for e in range(32)]
        amax = F32(0.0)
        for e in range_constexpr(32):
            amax = fx.max(amax, abs(vals[e]))
        code = e8m0_of(amax)
        inv = inv_pow2(code)
        c["stx"](c["ys"] + i64(r * (NWOA // 32) + cgp), code.to(fx.Int8))
        words = q8words([vals[e] for e in range(32)], inv)
        yb = c["y8"] + i64(r * NWOA + nb)
        c["stx"](yb, fx.Vector.from_elements(words[:4], I32))
        c["stx"](yb + i64(16), fx.Vector.from_elements(words[4:], I32))
    if fx.const_expr("eflag" in c):   # (v3 e7) this (col group, K quarter)'s y8 rows out: one LL flag
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["eflag"] + i64(b) * 8, I32(0), c["etag"])


# ------------------------------------------------------------------ F (4-GPU): 64 col groups (80 cols) x 4 K quarters, cluster sum
@ASTRewriter.transform
def stage_F_cluster(c):
    """CTA kq of group cg ends with its 20 cols x TR rows (fp32) in LDS [r][20] and in `out` (the TP partial)."""
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    cg = b // 4
    kq = b % 4
    cb = cg * 80
    op = c["opart"] + i64(b * T * 80) * 4
    if fx.const_expr("eflag" in c):   # (v3 e7) y8 cols 512 kq .. + 511: wo_a CTAs (cgp, q) with cgp in 16 kq .. 16 kq + 15
        hx.wait_flags(c["eflag"] + i64(kq * (KQB // 8)) * 8, KQB // 8, c["etag"], w, l, 8)   # (cgp, q) = 4 cgp + q: 64 consecutive flags
        hx.bar()
    for pp_ in range_constexpr(2):
        pr = w + pp_ * 8
        nt = pr // 3
        mi = pr % 3
        if (pr < 15) & (mi < MT):
            n0 = cb + nt * 16
            arow = c["y8"] + i64((mi * 16 + l % 16) * NWOA + kq * KQB)
            brow = c["wob"] + i64((n0 + l % 16) * NWOA + kq * KQB)

            def fa(i):
                kb = i * 128
                return ld_op(arow, kb, l), hx.gload(c["ys"] + i64((mi * 16 + l % 16) * (NWOA // 32) + (kq * KQB + kb) // 32), I32, align=4)

            def fb(i):
                kb = i * 128
                return ld_op(brow, kb, l, nt=True), hx.gload(c["wob_s"] + i64(((n0 + l % 16) // 32) * (NWOA // 32) + (kq * KQB + kb) // 32), I32, align=4)

            acc = mx_loop(NSB, fa, fb)
            for i in range_constexpr(8):
                hx.gstore(op + i64((mi * 16 + (l // 16) * 8 + i) * 80 + nt * 16 + l % 16) * 4, acc[i])
    cluster_sync()
    for it in range_constexpr((TR * 20 + THREADS - 1) // THREADS):
        i = t + it * THREADS
        if i < TR * 20:
            r = i // 20
            cc = kq * 20 + i % 20
            v = [hx.gload(c["opart"] + i64(((cg * 4 + q) * T + r) * 80 + cc) * 4, F32) for q in range(4)]
            s = (v[0] + v[1]) + (v[2] + v[3])
            hx.gstore(c["out"] + i64(r * HID + cb + cc) * 4, s)
            hx.lstore(sm + (r * 20 + (cc - kq * 20)) * 4, s)


# ------------------------------------------------------------------ TP push-then-reduce (LL words, all-reduce)
@ASTRewriter.transform
def tp_allreduce(c, region, tag):
    """This CTA's 20 cols x TR rows (fp32 in LDS [r][20]) -> bf16 pairs, 2 pairs a thread as one 16-byte LL pair
    {d0, tag, d1, tag} (hx.put2: two 8-byte SCOPE_SYS stores, each half self-tagged -- no reliance on an untorn 16-byte
    access, which no document guarantees) to every peer's receive region (region * D.TP + src); the TP - 1 peers' halves peeked
    together (8-byte SCOPE_SYS loads, each checked on its own tag) and summed -> tpout and (device scope) row-major bf16
    [row][5120] at ytgt (the next front's input y)."""
    t, b, TR = c["t"], c["b"], c["TR"]
    TP_TG = 40960
    TPG = (TR * 10 + 2) // 3   # (tpout's layout: TPG * 3 words a CTA)
    NWD = TR * 10
    TPG2 = (NWD + 1) // 2      # (LL words: 2 bf16-pair words a thread)
    rank = c["rank"]
    if t < TPG2:
        lo, hi, wv = [], [], []
        for k in range_constexpr(2):
            wi = fx.min(t * 2 + k, I32(NWD - 1))
            lo.append(hx.lload(c["sm"] + ((wi // 10) * 20 + 2 * (wi % 10)) * 4, F32))
            hi.append(hx.lload(c["sm"] + ((wi // 10) * 20 + 2 * (wi % 10) + 1) * 4, F32))
            wv.append(lo[k].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (hi[k].to(BF16).bitcast(fx.Int16).to(I32) << 16))
        for o in range_constexpr(D.TP):
            if o != rank:
                hx.put2(c["recv"][o] + (i64((region * D.TP) * TP_TG) + i64(rank * TP_TG) + i64(b * TPG2 + t)) * 16, wv[0], wv[1], tag)
        sl = [lo[k].to(BF16).to(F32) for k in range(2)]
        sh = [hi[k].to(BF16).to(F32) for k in range(2)]
        gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(b * TPG2 + t)) * 16 for o in range(D.TP) if o != rank]
        t0 = fx.Int64(0)   # (C2 stopiter) a round count, not the clock
        ts_w = fx.Int64(0)   # (C2b) wall start, read at round 256
        el_w = fx.Int64(0)   # (C2b) wall elapsed, every 256th round
        pg = [hx.peek(gp + i64(8 * h)) for gp in gps for h in range(2)]
        bad_ = I32(0)
        for k in range_constexpr(2 * (D.TP - 1)):
            bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
        st_ = I32(0)
        while (bad_ != 0) & (el_w < fx.Int64(hx.POLL_TICKS)) & (st_ == fx.Int32(0)):
            hx.s_sleep(0)
            t0 = t0 + fx.Int64(1)
            ts_w = hx._wall_start(ts_w, t0)
            el_w = hx._wall_el(el_w, t0, ts_w)
            st_ = hx._stop_due_n(st_, t0)
            pg = [hx.peek(gp + i64(8 * h)) for gp in gps for h in range(2)]
            bad_ = I32(0)
            for k in range_constexpr(2 * (D.TP - 1)):
                bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
        hx._stop_mark((bad_ != 0) & (st_ == fx.Int32(0)))
        for o in range_constexpr(D.TP - 1):
            for q in range_constexpr(2):
                sl[q] = sl[q] + (pg[o * 2 + q][0] << 16).bitcast(F32)
                sh[q] = sh[q] + (pg[o * 2 + q][0] & I32(-65536)).bitcast(F32)
        for q in range_constexpr(2):
            wq = sl[q].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh[q].to(BF16).bitcast(fx.Int16).to(I32) << 16)
            wi = t * 2 + q
            col = (b // 4) * 80 + (b % 4) * 20 + 2 * (wi % 10)
            if fx.const_expr(NWD % 2 == 0 or q == 0):
                hx.gstore(c["tpout"] + i64(b * TPG * 3 + wi) * 4, wq)
                hx.stx_dev(c["ytgt"] + (i64(wi // 10) * HID + i64(col)) * 2, wq)
            else:
                if wi < NWD:   # the last thread's padding word: no row
                    hx.gstore(c["tpout"] + i64(b * TPG * 3 + wi) * 4, wq)
                    hx.stx_dev(c["ytgt"] + (i64(wi // 10) * HID + i64(col)) * 2, wq)


# ==============================================================================================================
# (merged from v3tail.py)
# (fx-v3) The attention tail as TileRT's mega_afm partitions it (design 6.7), c1 (one 16-row tile), TP4:
# 
# E4   wo_a: CTAs 192..255 = (group g, 32-row out tile) over the full K = 8 heads x 512 (the head sum in the CTA);
#      its weights read into VGPRs before the wait for D's flags; bf16, MXFP8 of the 32-col block -> y8 / ys, one LL
#      flag a tile.
# F3   wo_b: CTA b < NOWN = 160 owns hidden cols 32 b .. 32 b + 31 over the full K = 2048: wave w = (N tile, K quarter),
#      weights in VGPRs before the wait for the 32 fold flags; the quarters summed ((q0 + q1) + (q2 + q3)) -> f32 [r][32]
#      at LDS 0 (the TP payload) and `out`.
# TP3  the TP all-reduce of that [r][32] slice (LL pairs {d0, tag, d1, tag}, as attention.tp_allreduce, 16 words a row).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


NOWN, OWC = 160, 32          # the column owners (wo_b / TP / mHC post): 160 CTAs x 32 hidden cols
GROUP_ROWS = OR              # wo_a out rows a group (1024)


@ASTRewriter.transform
def stage_F3(c):
    """wo_b of hidden cols 32 b .. + 31 (b < NOWN), full K: c: t b w l sm y8 ys wob wob_s eflag etag out TR.
    Ends with the f32 [r][32] slice at LDS sm + 0 (TP3's payload)."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    NEF = c.get("NEF", NWOA // 64)
    if b < NOWN:
        nt = w // 4
        kq = w % 4
        n0 = b * OWC + nt * 16
        brow = c["wob"] + i64((n0 + l % 16) * NWOA + kq * KQB)
        Bw = [ld_op(brow, s * 128, l, nt=True) for s in range(NSB)]
        Bs = [hx.gload(c["wob_s"] + i64(((n0 + l % 16) // 32) * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4)
              for s in range(NSB)]
        hx.wait_flags(c["eflag"], NEF, c["etag"], w, l, 8)
        hx.bar()
        lr = fx.min(l % 16, I32(TR - 1))   # (rows past TR: the last row again, cached)
        arow = c["y8"] + i64(lr * NWOA + kq * KQB)
        # (f3r) A: all NSB K steps of y8 in flight from the flag's exit (mx_loop's ring)
        acc = mx_loop(NSB, lambda s: (ld_op(arow, s * 128, l),
                                    hx.gload(c["ys"] + i64(lr * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4)),
                      lambda s: (Bw[s], Bs[s]), D=NSB)
        if fx.const_expr(TR <= 8):
            # (S3 f3q) the wave's K-quarter partial of rows < TR (lanes 0..15 hold rows 0..7) -> LDS [w][16][TR] f32 at
            # sm + 0 (<= 4 KB: below FRONT_LDS); tp3_push sums the 4 quarters itself (no reduce pass, one barrier)
            if l < 16:
                for i in range_constexpr(TR):
                    hx.lstore(sm + ((w * 16 + l) * TR + i) * 4, acc[i])
            hx.bar()
        else:   # (wider steps: the former reduce pass into the [r][32] payload)
            hx.lstore(sm + 8192 + ((w * 32 + l) * 8) * 4, acc)
            hx.bar()
            if kq == 0:
                q = [hx.lload(sm + 8192 + (((nt * 4 + qq) * 32 + l) * 8) * 4, F32, 8) for qq in range(4)]
                for i in range_constexpr(8):
                    r = (l // 16) * 8 + i
                    s_ = (q[0][i] + q[1][i]) + (q[2][i] + q[3][i])
                    if fx.const_expr(i < TR):
                        if r < TR:
                            hx.lstore(sm + (r * OWC + nt * 16 + l % 16) * 4, s_)
            hx.bar()


def _tp3_geom(c):
    TR = c["TR"]
    WPR = OWC // 2
    NWD = TR * WPR
    return 40960, WPR, NWD, (NWD + 1) // 2   # TP_TG, words a row, words, LL threads (2 bf16-pair words a thread)


@ASTRewriter.transform
def tp3_push(c, region, tag):
    """(tpov1) tp3's first half: owner b < NOWN pushes its [r][32] partial (bf16 pairs, 2 a thread as one LL pair) to the
    3 peers; the poll and the sum are tp3_sum (the CTA may do independent work between the two)."""
    t, b = c["t"], c["b"]
    TP_TG, WPR, NWD, TPG2 = _tp3_geom(c)
    rank = c["rank"]
    TR = c["TR"]

    def f3v(r, cc):   # (S3 f3q) row r, col cc of the owner's slice: the 4 K quarters of tile cc // 16, summed as before
        if fx.const_expr(TR <= 8):
            nt = cc // 16
            p = [hx.lload(c["sm"] + (((nt * 4 + qq) * 16 + cc % 16) * TR + r) * 4, F32) for qq in range(4)]
            return (p[0] + p[1]) + (p[2] + p[3])
        return hx.lload(c["sm"] + (r * OWC + cc) * 4, F32)

    wv = []
    for k in range_constexpr(2):
        wi = fx.min(t * 2 + k, I32(NWD - 1))
        lo = f3v(wi // WPR, 2 * (wi % WPR))
        hi = f3v(wi // WPR, 2 * (wi % WPR) + 1)
        wv.append(lo.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (hi.to(BF16).bitcast(fx.Int16).to(I32) << 16))
    if (b < NOWN) & (t < TPG2):
        for o in range_constexpr(D.TP):
            if o != rank:
                hx.gstore_b128_sys(c["recv"][o] + (i64((region * D.TP) * TP_TG) + i64(rank * TP_TG) + i64(b * TPG2 + t)) * 16,
                                   fx.Vector.from_elements([wv[0], I32(tag), wv[1], I32(tag)], I32))   # (b128) {d0, tag, d1, tag}: one SCOPE_SYS 16 B store (was put2: two 8 B SYS stores)
    return wv


def _tp3_peek(gps):
    """(b128) each peer's 16 B {d0, tag, d1, tag} in one load (was: two 8 B SYS peeks) -> [(payload, tag)] x 2 a peer"""
    out = []
    for gp in gps:
        g4 = hx.gload(gp, I32, 4, nt=True, align=16)
        out.append((g4[0], g4[1]))
        out.append((g4[2], g4[3]))
    return out


@ASTRewriter.transform
def tp3_sum(c, region, tag, own):
    """(tpov1) tp3's second half: the 3 peers' halves peeked (8-byte SCOPE_SYS loads, each on its own tag) and summed in
    rank order with this rank's own partial (re-read from LDS: the values tp3_push sent) -> LDS c["ylds"] ([TR][32] bf16,
    the owner's FFN post), and to global c["ytgt"] only if given."""
    t, b = c["t"], c["b"]
    TP_TG, WPR, NWD, TPG2 = _tp3_geom(c)
    rank = c["rank"]
    if (b < NOWN) & (t < TPG2):
        # (S3 f3q) this rank's own bf16 values: tp3_push's words (bit for bit the former LDS re-read, rounded to bf16)
        sl = [(own[k] << 16).bitcast(F32) for k in range(2)]
        sh = [(own[k] & I32(-65536)).bitcast(F32) for k in range(2)]
        gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(b * TPG2 + t)) * 16 for o in range(D.TP) if o != rank]
        t0 = fx.Int64(0)   # (C2 stopiter) a round count, not the clock
        ts_w = fx.Int64(0)   # (C2b) wall start, read at round 256
        el_w = fx.Int64(0)   # (C2b) wall elapsed, every 256th round
        pg = _tp3_peek(gps)
        bad_ = I32(0)
        for k in range_constexpr(2 * (D.TP - 1)):
            bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
        st_ = I32(0)
        while (bad_ != 0) & (el_w < fx.Int64(hx.POLL_TICKS)) & (st_ == fx.Int32(0)):
            hx.s_sleep(0)
            t0 = t0 + fx.Int64(1)
            ts_w = hx._wall_start(ts_w, t0)
            el_w = hx._wall_el(el_w, t0, ts_w)
            st_ = hx._stop_due_n(st_, t0)
            pg = _tp3_peek(gps)
            bad_ = I32(0)
            for k in range_constexpr(2 * (D.TP - 1)):
                bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
        hx._stop_mark((bad_ != 0) & (st_ == fx.Int32(0)))
        for o in range_constexpr(D.TP - 1):
            for q in range_constexpr(2):
                sl[q] = sl[q] + (pg[o * 2 + q][0] << 16).bitcast(F32)
                sh[q] = sh[q] + (pg[o * 2 + q][0] & I32(-65536)).bitcast(F32)
        for q in range_constexpr(2):
            wq = sl[q].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh[q].to(BF16).bitcast(fx.Int16).to(I32) << 16)
            wi = t * 2 + q
            col = b * OWC + 2 * (wi % WPR)
            if wi < NWD:
                # the sum's only reader is this owner's FFN post (its 32 cols): an LDS [TR][32] bf16 copy, not a global
                # y1 round trip (a device-scope store drained, then reloaded, on the layer's critical path)
                hx.lstore(c["ylds"] + ((wi // WPR) * OWC + 2 * (wi % WPR)) * 2, wq)
                if fx.const_expr("ytgt" in c):
                    hx.stx_dev(c["ytgt"] + (i64(wi // WPR) * HID + i64(col)) * 2, wq)



E4_CTA0 = 192   # wo_a CTAs 192..255 (D runs on 0..95)


def hpp_word(TR):
    """(hpp2) the LDS word (D's layout, base 0) the helper posts C's flags seen to: kvl's slot + 8 (c1 uses its first word)."""
    return smem_layout(TR)["o"]["kvl"] + 8


@ASTRewriter.transform
def stage_E4(c):
    """wo_a with the head sum inside the CTA: CTA eb = b - 192 < 64 = (group g = eb // 32, 32-row
    out tile tt = eb % 32) over the group's full K = 8 heads x 512; wave w = (16-row half w // 4, K quarter w % 4 of 1024 =
    8 K steps), its weights (128 VGPRs) read before the wait for D's flags; the quarters summed in order in LDS, bf16,
    the tile's MXFP8 block -> y8 / ys, one LL flag (g, tt). c: t b w l sm o8 os woa woa_s dflag dtag NDF eflag etag stx TR."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    eb = b - E4_CTA0   # (CTAs past D's: their weights land while D runs)
    if (eb >= 0) & (eb < 32 * G):
        g = eb // 32
        tt = eb % 32
        nt = w // 4
        kq = w % 4
        n0 = g * GROUP_ROWS + tt * 32 + nt * 16
        brow = c["woa"] + i64((n0 + l % 16) * KWOA + kq * 1024)
        Bw = [ld_op(brow, s * 128, l, nt=True) for s in range(8)]
        Bs = [hx.gload(c["woa_s"] + i64(((n0 + l % 16) // 32) * (KWOA // 32) + (kq * 1024 + s * 128) // 32), I32, align=4)
              for s in range(8)]
        if fx.const_expr(c["NDF"] % CL != 0):
            raise ValueError("e4c: NDF % CL")
        if fx.const_expr(G > 1):   # (D -> E4 regions) head pair g * 4 + kq of D's NHP a (cluster, segment)
            hp_ = g * 4 + kq
        else:
            hp_ = kq
        adn_ = []
        for jc_ in range_constexpr(3):
            ic_ = fx.min(l + 32 * jc_, I32(95))
            adn_.append(c["ypart"] + i64((((fx.min(ic_ // 16, I32(TR - 1)) * CL + ic_ % 16) * NHP) + hp_) * 256 + 72))
        if w < 4:   # (e4p) only the nt = 0 waves poll the D tags (the nt = 1 waves read the same strips)
            pgn_ = [hx.peek(a_) for a_ in adn_]
            bdn_ = I32(0)
            for jc_ in range_constexpr(3):
                bdn_ = bdn_ | (pgn_[jc_][1] != c["dtag"]).select(I32(1), I32(0))
            tn_ = fx.Int64(0)
            while (bdn_ != 0) & (tn_ < fx.Int64(hx.POLL_ITERS)):
                tn_ = tn_ + fx.Int64(1)
                hx.s_sleep(1)
                pgn_ = [hx.peek(a_) for a_ in adn_]
                bdn_ = I32(0)
                for jc_ in range_constexpr(3):
                    bdn_ = bdn_ | (pgn_[jc_][1] != c["dtag"]).select(I32(1), I32(0))
            hx.fence_acquire("workgroup")
            # (p5fix B3) the codes ride in the polled tag words' payloads (byte 0 / 1 = qv half 0 / 1): each lane puts its 3 words'
            # bytes in the wave's LDS strip [half][row * 16 + jj] (sm + 8 KB, past the tail's 8 KB), then reads its own row's
            lb_w = sm + 8192 + w * 256
            for jc_ in range_constexpr(3):
                hx.lstore(lb_w + l + 32 * jc_, (pgn_[jc_][0] & 255).to(fx.Int8))
                hx.lstore(lb_w + 128 + l + 32 * jc_, ((pgn_[jc_][0] >> 8) & 255).to(fx.Int8))
        hx.bar()
        hx.fence_acquire("workgroup")   # (e4p) every wave: its operand loads (ypart words) after the polling waves' observation
        lb_ = sm + 8192 + (w % 4) * 256
        lr = fx.min(l % 16, I32(TR - 1))
        hh_n = (l // 16) * 16

        pb_ = c["ypart"] + i64(((lr * CL) * NHP + hp_) * 256 + hh_n)
        ps_ = c["ypart"] + i64(((lr * CL) * NHP + hp_) * 256 + 128)

        def _fa_n(s):
            hd_ = s // 4
            parts_ = []
            cds_ = []
            for c_ in range_constexpr(4):
                parts_.append(hx.gload(pb_ + i64(((4 * (s % 4) + c_) * NHP) * 256 + hd_ * 32), I32, 4))
                pass
            a_n = fx.Vector.from_elements([parts_[c_][e_] for c_ in range(4) for e_ in range(4)], I32)
            return a_n, hx.lload(lb_ + hd_ * 128 + lr * 16 + 4 * (s % 4), I32, align=4)

        acc = mx_loop(8, _fa_n, lambda s: (Bw[s], Bs[s]), D=4)
        _e4_tail(c, acc, t, b, w, l, sm, TR, g, tt, nt, kq, eb)


@ASTRewriter.transform
def _e4_tail(c, acc, t, b, w, l, sm, TR, g, tt, nt, kq, eb):
    hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
    hx.bar()
    if fx.const_expr(TR > 8):
        raise ValueError("e4q: TR <= 8")
    if w < TR:   # (e4q) wave r = row r, lane l = column l of the tile: sum + quantize in one pass
        from atom.models.deepseek_v41.mono.gfx1250.kernels.front import _wmax
        ntc = l // 16
        qv = [hx.lload(sm + ((((ntc * 4 + qq) * 32 + l % 16) * 8) + w) * 4, F32) for qq in range(4)]
        s_ = ((qv[0] + qv[1]) + (qv[2] + qv[3])).to(BF16).to(F32)
        amax = _wmax(abs(s_).bitcast(I32)).bitcast(F32)
        code = e8m0_of(amax)
        cl = fx.min(fx.max(s_ * inv_pow2(code), F32(-448.0)), F32(448.0))
        byte = hx.cvt_pk_fp8_w(0, cl, cl, False) & 0xFF
        blk = g * (GROUP_ROWS // 32) + tt
        c["stx"](c["y8"] + i64(w * NWOA + blk * 32 + l), byte.to(fx.Int8))
        if l == 0:
            c["stx"](c["ys"] + i64(w * (NWOA // 32) + blk), code.to(fx.Int8))
    hx.wait_storecnt0()
    hx.bar_lds()   # (e4q2) the waves' own storecnt 0 publishes y8 / ys (agent scope); no fence
    if t == 0:
        hx.put(c["eflag"] + i64(eb) * 8, I32(0), c["etag"])
