# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The KV / index compressor (Attention._compress_batch) for the whole-layer kernel, layers 2/8/14 (ratio 2) and
20 (ratio 1).

    stage_cgemm (P1, beside kv / C / iq / iw; every CTA, waves 3..5 = the M tiles): wkv_gate [CW][5120] bf16 (CW = 1024 at
                ratio 2: values | scores, 512 at ratio 1) times the normed rows (axn) -> f32 partials CPART[slice][T][CW],
                CW / 16 N tiles x 256 / (CW / 16) K slices.
    stage_crow  (P2, after the next handoff): a wave a compress-plan row [ragged, batch, position, window_len]:
                ratio 2: the online softmax of its 2 sources (the previous position from the ring when j < window_len,
                else the input row) per channel, fp32; ratio 1: the bf16 value. RMSNorm (eps 1e-20, fp32),
                latent = bf16, RoPE of dims 448..511 at (pos // r) r (global table, fp32) -> bf16 main row;
                keys = bf16(latent . wk^T) [128], k_norm -> bf16, RoPE of 64..127 -> bf16 each, power-of-two FP8 (amax floor
                1e-10) -> the index plane's 8-row block.
    stage_cring (P2): a wave a write-plan row [ragged, batch, position, -]: the raw projections -> ring slot pos % 7:
                kv fp32, score fp32 + ape[pos % ratio]. Reads (stage_crow, j = 0: the PREVIOUS position's slot)
                never alias this step's writes (the 7-slot ring holds the 6 written positions apart).

Per-layer constants (LAYER_TAB): lflags bit 1 compressor, bit 2 ratio 1; cwkv cnw cape cwk cknw (weights), cplan wplan
(plan rows), ccap wcap (their capacities), cmain (the owner's main field, pool rows), crpp (rows a page at the ratio),
cprow (pool rows a page), cplane (the owner's index plane, bytes), ckv cscore (the owner's ring fields at slot 0, bytes),
cstate (state bytes a slot), btab bstride (block tables, int32, row stride), slots.
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import HID, T, e8m0_of, expf, inv_pow2, kv_fp4_of, rsq

F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
LAT = D.KV_DIM                  # the compressed latent (head dim)
KEYS = 128                 # the index key
RING = 7                   # compress_ring_slots
CROW0 = 192    # first CTA of stage_crow (8 rows a CTA)
CRING0 = 200   # first CTA of stage_cring


def i64(x):
    return fx.Int64(x)


@ASTRewriter.transform
def cgemm_prefetch(c, r1):
    """(at the index chain's entry, before its A2 / axn flag waits) This CTA's wkv tile of stage_cgemm -- 16 rows x its
    K slice (640 / 1280 bf16) -> L2, 2 lines a thread. ktrace L2 / L8 / L14 (133K): stage_cgemm on wave 3 took ~10 us
    (10 rounds of its 4-step load batch, ~1 us a round trip), the KV_C count's last arrival (the crows / iquant wait)."""
    t, b = c["t"], c["b"]
    ks_n = r1.select(I32(8), I32(4))
    nt = b // ks_n
    ks = b % ks_n
    kper = HID // ks_n
    lpr = kper * 2 // 128                       # lines a row: 10 or 20
    for k in range_constexpr(2):
        j = t * 2 + k
        if j < 16 * lpr:
            hx.prefetch(c["cwkv"] + i64((nt * 16 + j // lpr) * HID + ks * kper) * 2 + i64((j % lpr) * 128))


CG_WAVE = 7    # (c1) stage_cgemm's wave: idle on the FULL layers through iq / iw / iquant (rx_prefill is REINDEX's)
CG_RING = 4    # (c1) its K loop's load ring depth (divides kper / 32 = 40 / 20)


def _sbar():
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])


@ASTRewriter.transform
def stage_cgemm(c, r1):
    """r1: the layer is ratio 1 (runtime bool).
    c1 (MT 1): wave CG_WAVE, not wave 3 -- wave 3 is an iquant wave (and the iquant CTAs' KV_C poller): there the GEMM's
    ~10 us (ktrace L2 / L8 / L14) held the CTA's iquant row, and its CTA-barrier count held every iquant CTA; the K loop a
    CG_RING-deep load ring (each step's loads waited alone: s_wait_loadcnt 0 a WMMA, ~40 L2 round trips a K slice). The same
    WMMA sequence: bitwise the same partials (CT16 fixture c3kvc/cgstep.py: 5.5 -> 3.5 us a CTA at ratio 2, cold)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    cw = r1.select(I32(LAT), I32(2 * LAT))
    ks_n = r1.select(I32(8), I32(4))           # K slices: 256 CTAs / (CW / 16) N tiles
    nt = b // ks_n
    ks = b % ks_n
    kper = HID // ks_n                          # 640 or 1280
    if fx.const_expr(MT == 1):
        if w == CG_WAVE:
            k0 = ks * kper
            acc = fx.Vector.filled(8, 0.0, F32)
            abase = c["axn"] + i64((l % 16) * HID + k0 + (l // 16) * 16) * 2
            bbase = c["cwkv"] + i64((nt * 16 + l % 16) * HID + k0 + (l // 16) * 16) * 2
            A = [hx.gload(abase + i64(i * 64), BF16, 16) for i in range(CG_RING)]
            B = [hx.gload(bbase + i64(i * 64), BF16, 16) for i in range(CG_RING)]
            _sbar()
            for g in range(kper // (32 * CG_RING) - 1):
                s0 = (g + 1) * CG_RING
                na = []
                nb = []
                for i in range_constexpr(CG_RING):
                    acc = hx.wmma_bf16(A[i], B[i], acc)
                    na.append(hx.gload(abase + i64((s0 + i) * 64), BF16, 16))
                    nb.append(hx.gload(bbase + i64((s0 + i) * 64), BF16, 16))
                    _sbar()
                A = na
                B = nb
            for i in range_constexpr(CG_RING):
                acc = hx.wmma_bf16(A[i], B[i], acc)
            for i in range_constexpr(8):
                tok = (l // 16) * 8 + i
                c["stx"](c["cpart"] + i64((ks * T + tok) * (2 * LAT) + nt * 16 + l % 16) * 4, acc[i])
    else:
        if (w >= 3) & (w < 6) & (w - 3 < MT):
            mi = w - 3
            k0 = ks * kper
            acc = fx.Vector.filled(8, 0.0, F32)
            for st in range(kper // 32):
                kk = k0 + st * 32 + (l // 16) * 16
                av = hx.gload(c["axn"] + i64((mi * 16 + l % 16) * HID + kk) * 2, BF16, 16)
                bv = hx.gload(c["cwkv"] + i64((nt * 16 + l % 16) * HID + kk) * 2, BF16, 16)
                acc = hx.wmma_bf16(av, bv, acc)
            for i in range_constexpr(8):
                tok = mi * 16 + (l // 16) * 8 + i
                c["stx"](c["cpart"] + i64((ks * T + tok) * (2 * LAT) + nt * 16 + l % 16) * 4, acc[i])


CGK_LDS = 1024    # (cgk) LDS: waves 4..6's partials [3][32 lanes][8] f32 (stage C's partials there are read)
CGK_TAG = 488     # (cgk) LDS: their tags (488 / 492 / 496: past the TP payload, before the iquant counts at 504 / 508)


@ASTRewriter.transform
def stage_cgemm_split(c, r1, tag):
    """(cgk, c1) stage_cgemm's K slice over waves 4..7 (quarter q = w - 4: K steps [q nq, (q + 1) nq), nq =
    kper / 32 / 4 = 10 / 5), chunks of 5 steps with their loads issued together; waves 4..6 put their 8 f32 partials in LDS
    and post a tag; wave 7 (CG_WAVE) sums the 4 quarters in K order (q 0 + 1 + 2 + 3) and stores the slice's partials as
    stage_cgemm does (its KV_CG count unchanged, the caller's). Not bit-identical to the one-wave K loop (summation order)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    ks_n = r1.select(I32(8), I32(4))
    nt = b // ks_n
    ks = b % ks_n
    kper = HID // ks_n
    nq = kper // 128                      # steps a quarter: 10 (ratio 2) or 5 (ratio 1)
    if w >= 4:
        q = w - 4
        k0 = ks * kper + q * nq * 32
        acc = fx.Vector.filled(8, 0.0, F32)
        abase = c["axn"] + i64((l % 16) * HID + k0 + (l // 16) * 16) * 2
        bbase = c["cwkv"] + i64((nt * 16 + l % 16) * HID + k0 + (l // 16) * 16) * 2
        for ch in range(nq // 5):
            A = [hx.gload(abase + i64((ch * 5 + i) * 64), BF16, 16) for i in range(5)]
            B = [hx.gload(bbase + i64((ch * 5 + i) * 64), BF16, 16) for i in range(5)]
            _sbar()
            for i in range_constexpr(5):
                acc = hx.wmma_bf16(A[i], B[i], acc)
        if w < CG_WAVE:
            hx.lstore(sm + CGK_LDS + q * 1024 + l * 32, acc)
            hx.fence_release("workgroup")
            if l == 0:
                hx.lstore(sm + CGK_TAG + q * 4, tag, scope="workgroup")
        else:
            for qq in range_constexpr(3):
                hx.wait_lds_tag(sm + CGK_TAG + qq * 4, tag)
            hx.fence_acquire("workgroup")
            tot = hx.lload(sm + CGK_LDS + l * 32, F32, 8)
            for qq in range_constexpr(1, 3):
                pv = hx.lload(sm + CGK_LDS + qq * 1024 + l * 32, F32, 8)
                tot = fx.Vector.from_elements([tot[i] + pv[i] for i in range(8)], F32)
            tot = fx.Vector.from_elements([tot[i] + acc[i] for i in range(8)], F32)
            for i in range_constexpr(8):
                tok = (l // 16) * 8 + i
                c["stx"](c["cpart"] + i64((ks * T + tok) * (2 * LAT) + nt * 16 + l % 16) * 4, tot[i])


@ASTRewriter.transform
def _proj(c, r1, row, d0, col0):
    """The projection of input row `row`, columns col0 + d0 .. +15 (values: col0 0, scores: 512): the K slices' partials
    summed in slice order; ratio 1: rounded to bf16 (its GEMM's output dtype). A runtime slice loop (code size)."""
    ks_n = r1.select(I32(8), I32(4))
    v = [F32(0.0)] * 16
    # all 8 slices' loads issued together (a runtime loop waited one load latency a slice), summed in slice order
    ps = [hx.gload(c["cpart"] + i64((fx.min(I32(ks), ks_n - 1) * T + fx.max(row, I32(0))) * (2 * LAT) + col0 + d0) * 4, F32, 16)
          for ks in range(8)]
    for ks in range_constexpr(8):
        v = [(I32(ks) < ks_n).select(v[e] + ps[ks][e], v[e]) for e in range(16)]
    return [r1.select(v[e].to(BF16).to(F32), v[e]) for e in range(16)]


def _lane_sum(x):
    for o in range_constexpr(5):
        x = x + x.shuffle_xor(16 >> o, 32)
    return x


def _lane_max(x):
    for o in range_constexpr(5):
        x = fx.max(x, x.shuffle_xor(16 >> o, 32))
    return x


def _rope_pair(c, cpos, i):
    """cos / sin (f32 of the bf16 global table) of rotation pair i at position cpos."""
    return (hx.gload(c["rcos"] + (i64(cpos) * 32 + i64(i)) * 2, BF16).to(F32),
            hx.gload(c["rsin"] + (i64(cpos) * 32 + i64(i)) * 2, BF16).to(F32))


def _projn(c, r1, row, d0, col0, n):
    """_proj for n channels d0 .. d0 + n - 1 (all 8 slices' loads issued together, summed in slice order)."""
    ks_n = r1.select(I32(8), I32(4))
    ps = [hx.gload(c["cpart"] + i64((fx.min(I32(ks), ks_n - 1) * T + fx.max(row, I32(0))) * (2 * LAT) + col0 + d0) * 4, F32, n)
          for ks in range(8)]
    v = [F32(0.0)] * n
    for ks in range_constexpr(8):
        v = [(I32(ks) < ks_n).select(v[e] + ps[ks][e], v[e]) for e in range(n)]
    return [r1.select(v[e].to(BF16).to(F32), v[e]) for e in range(n)]


def fp4_main_lane4(rot):
    """(FP4 KV) a lane's 4 adjacent dims of a main row (f32, 4 lanes a 16-dim group) -> (on even lanes: the pair's 4
    bytes of E2M1 nibbles, even dim low; the group's E4M3 scale byte): fused_compress "planar_fp4" ==
    quantization.fp4_groups(E4M3_SCALE=True) on the BF16-rounded row -- scale = e4m3(max(amax, 6 * 2^-9) * f32(1 / 6)),
    E2M1(x / scale) with an IEEE divide, the sign bit x's."""
    x = [rot[e].to(BF16).to(F32) for e in range(4)]
    am = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
    am = fx.max(am, am.shuffle_xor(1, 32))
    am = fx.max(am, am.shuffle_xor(2, 32))
    sbyte, scl = hx.fp4kv_scale(am)
    nb = [hx.e2m1(x[e] / scl) for e in range(4)]
    h16 = nb[0] | (nb[1] << 4) | (nb[2] << 8) | (nb[3] << 12)
    return h16 | (I32(h16.shuffle_xor(1, 32)) << 16), sbyte


@ASTRewriter.transform
def crow_pre(c, r1):
    """(crpre) stage_crow's loads that need nothing of this step's GEMM partials, issued before the KV_CG wait: the plan
    row, the batch's slot / page word, the norm / ape / k-norm weights, the RoPE pairs of the main row and of the key, the
    compress ring's previous kv / score -- each lane's own (as stage_crow used to load them after the wait: a 3-deep chain
    of dependent loads, plan -> slot -> ring). Indices clamped as there (in bounds on every CTA from CROW0)."""
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    q = hx.opaque_v(b - CROW0)
    qq = fx.max(fx.min(q, c["ccap"] - 1), I32(0))
    rag = hx.gload(c["cplan"] + i64(qq * 4) * 4, I32)
    bat = hx.gload(c["cplan"] + i64(qq * 4 + 1) * 4, I32)
    pos = hx.gload(c["cplan"] + i64(qq * 4 + 2) * 4, I32)
    wl = hx.gload(c["cplan"] + i64(qq * 4 + 3) * 4, I32)
    ratio = r1.select(I32(1), I32(2))
    d0 = (w % 4) * 128 + l * 4
    posc = fx.max(pos, I32(0))
    slot = hx.gload(c["slots"] + i64(fx.max(bat, I32(0))) * 4, I32)
    cpos = (posc // ratio) * ratio
    ci = posc // ratio
    phys = hx.gload(c["btab"] + (i64(fx.max(bat, I32(0))) * i64(c["bstride"]) + i64(ci // c["crpp"])) * 4, I32)
    nw = hx.gload(c["cnw"] + i64(d0) * 2, BF16, 4)
    ape0 = hx.gload(c["cape"] + i64(d0) * 4, F32, 4)
    ape1 = hx.gload(c["cape"] + i64(LAT + d0) * 4, F32, 4)
    rps = [_rope_pair(c, cpos, fx.max((d0 + e) // 2 - 224, I32(0))) for e in range(0, 4, 2)]
    kwp = hx.gload(c["cknw"] + i64(l * 4) * 2, BF16, 4)
    rps2 = [_rope_pair(c, cpos, fx.max((l * 4 + jj) // 2 - 32, I32(0))) for jj in range(0, 4, 2)]
    rs = fx.max(posc - 1, I32(0)) % RING
    rbase = i64(slot) * i64(c["cstate"]) + i64(rs * LAT + d0) * 4
    rkv = hx.gload(c["ckv"] + rbase, F32, 4)
    rsc = hx.gload(c["cscore"] + rbase, F32, 4)
    return dict(rag=rag, bat=bat, pos=pos, wl=wl, phys=phys, nw=nw, ape0=ape0, ape1=ape1, rps=rps, kwp=kwp, rps2=rps2,
                rkv=rkv, rsc=rsc)


@ASTRewriter.transform
def stage_crow(c, r1):
    """A CTA a compress-plan row (CTAs CROW0 .. CROW0 + ccap - 1), its 8 waves splitting the 512 channels (2 a lane):
    each lane's loads are 1/8 of a one-wave-a-row layout (that one held a lane's 4 x 8 x 16 floats in flight, VGPR
    bound). RMSNorm: wave sums, then the 8 partials in wave order from LDS. Keys: the CTA's latent row (bf16, LDS) .
    wk^T as WMMA N tiles (wave w: keys 16 w ..), then wave 0 normalizes / quantizes the 128 keys."""
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    P = c["crpre"]   # (crpre) crow_pre's values, loaded before the KV_CG wait
    # the row index per lane (opaque_v): with a wave-uniform index LLVM selects a scaled-SGPR-offset global load that
    # gfx1250 rejects ("scale_offset is not supported for this instruction")
    q = hx.opaque_v(b - CROW0)
    act = (b >= CROW0) & (b - CROW0 < c["ccap"])
    qq = fx.max(fx.min(q, c["ccap"] - 1), I32(0))
    rag, bat, pos, wl = P["rag"], P["bat"], P["pos"], P["wl"]
    live = act & (pos >= 0)
    ratio = r1.select(I32(1), I32(2))
    d0 = (w % 4) * 128 + l * 4   # waves 4..7 repeat waves 0..3's channels (only 0..3 store)
    lb = c["sm"]                     # bf16 [LAT]: the latent row (the WMMA's A operand: every lane reads it, see below)
    kb = c["sm"] + 16 * LAT * 2      # f32 [KEYS]
    red = kb + KEYS * 4              # f32 [8] the waves' sums of squares
    if live:   # (CTA-uniform) a dead plan row (pos < 0) skips the row: it stored nothing, but its loads and math ran ~11 us
        # on each of the ~60 dead rows' CTAs (L2 / L8 / L14 at c1, 3 live rows of ccap = T), ahead of their score tasks
        posc = fx.max(pos, I32(0))
        ci = posc // ratio
        phys, nw, ape0, ape1, rps = P["phys"], P["nw"], P["ape0"], P["ape1"], P["rps"]
        cur_v = _projn(c, r1, rag, d0, 0, 4)
        pv = _projn(c, r1, rag - 1, d0, 0, 4)
        ps = _projn(c, r1, rag - 1, d0, LAT, 4)
        cs_ = _projn(c, r1, rag, d0, LAT, 4)
        s_prev = posc - 1
        from_ring = wl > 0
        rkv, rsc = P["rkv"], P["rsc"]
        ok0 = s_prev >= 0
        comp = []
        for e in range_constexpr(4):
            kv0 = from_ring.select(rkv[e], pv[e])
            sc0 = from_ring.select(rsc[e], ps[e] + ape0[e])
            kv0 = ok0.select(kv0, F32(0.0))
            sc0 = ok0.select(sc0, F32(-1e30))
            sc1 = cs_[e] + ape1[e]
            m1 = fx.max(sc0, sc1)
            e0 = expf(sc0 - m1)
            e1 = expf(sc1 - m1)
            comp.append(r1.select(cur_v[e], (kv0 * e0 + cur_v[e] * e1) / (e0 + e1)))
        ws = _lane_sum(comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2] + comp[3] * comp[3])
        if (l == 0) & (w < 4):
            hx.lstore(red + w * 4, ws)
        hx.bar()
        tot = hx.lload(red, F32)
        for ww in range_constexpr(1, 4):
            tot = tot + hx.lload(red + ww * 4, F32)
        rr = rsq(tot * F32(1.0 / LAT) + F32(D.RMS_EPS))
        nrm = [(comp[e] * rr) * nw[e].to(F32) for e in range(4)]
        isr = d0 >= LAT - 64
        rot = []
        for e in range_constexpr(0, 4, 2):
            cs, sn = rps[e // 2]
            rot.append(isr.select(nrm[e] * cs - nrm[e + 1] * sn, nrm[e]))
            rot.append(isr.select(nrm[e + 1] * cs + nrm[e] * sn, nrm[e + 1]))
        mrow = i64(phys) * i64(c["cprow"]) + i64(c["cmain"] + ci % c["crpp"])
        if fx.const_expr(kv_fp4_of(c)):
            # FP4 KV (fused_compress "planar_fp4"): the BF16 row quantized a 16 dims (4 lanes) at a time --
            # scale = e4m3(max(amax, 6 * 2^-9) / 6), E2M1(x / scale) (an IEEE divide), sign kept; the owner's main
            # source row mrow (page * rows_per_page + id % rows_per_page): 256 B of nibbles (even dim low), then an
            # E4M3 byte a group in the scale plane
            mword, msbyte = fp4_main_lane4(rot)
            if live & (w < 4) & (l % 2 == 0):
                c["stx"](c["kmd"] + mrow * 256 + i64(d0 // 2), mword)
            if live & (w < 4) & (l % 4 == 0):
                c["stx"](c["kms"] + mrow * 32 + i64(d0 // 16), msbyte.to(fx.Int8))
        else:
            if live & (w < 4):
                c["stx"](c["kv"] + (mrow * LAT + i64(d0)) * 2, fx.Vector.from_elements([rot[e].to(BF16) for e in range(4)], BF16).bitcast(fx.Int64)[0])
        if w < 4:
            hx.lstore(lb + d0 * 2, fx.Vector.from_elements([live.select(nrm[e], F32(0.0)).to(BF16) for e in range(4)], BF16))
        hx.bar()
        wkr = c["cwk"] + i64((w * 16 + l % 16) * LAT) * 2
        bvs = [hx.gload(wkr + i64(ks * 32 + (l // 16) * 16) * 2, BF16, 16) for ks in range(LAT // 32)]
        acc = fx.Vector.filled(8, 0.0, F32)
        for ks in range_constexpr(LAT // 32):
            # (lbc) every lane reads row 0: one address a half-wave, an LDS broadcast. The 16 M rows at 1 KB apart (row 0 the
            # latent, rows 1..15 zero) were one bank group: 16-way conflicts, ~4.7 -> 2.3 us for this loop (CT18_C4COMP).
            # The A rows 1..15 now repeat row 0; only output row 0 (acc[0]) is used, and a WMMA output row depends on its own A
            # row alone (bit for bit)
            av = hx.lload(lb + (ks * 32 + (l // 16) * 16) * 2, BF16, 16)
            acc = hx.wmma_bf16(av, bvs[ks], acc)
        if l < 16:   # lane l (< 16): row 0 (i = 0) of key 16 w + l
            hx.lstore(kb + (w * 16 + l) * 4, acc[0])
        hx.bar()
        if live & (w == 0):
            ka = hx.lload(kb + (l * 4) * 4, F32, 4)
            key = [ka[jj].to(BF16).to(F32) for jj in range(4)]
            sk = F32(0.0)
            for jj in range_constexpr(4):
                sk = sk + key[jj] * key[jj]
            rk = rsq(_lane_sum(sk) * F32(1.0 / KEYS) + F32(D.RMS_EPS))
            kw = P["kwp"]
            kn = [((key[jj] * rk) * kw[jj].to(F32)).to(BF16).to(F32) for jj in range(4)]
            ratio2 = r1.select(I32(1), I32(2))
            cpos2 = (posc // ratio2) * ratio2
            kr = []
            for jj in range_constexpr(0, 4, 2):
                j = l * 4 + jj
                ip = fx.max(j // 2 - 32, I32(0))
                cs2, sn2 = P["rps2"][jj // 2]   # (cpos2 = cpos: the same ratio)
                isr2 = j >= KEYS - 64
                ev, od = kn[jj], kn[jj + 1]
                kr.append(isr2.select((ev * cs2 - od * sn2).to(BF16).to(F32), ev))
                kr.append(isr2.select((od * cs2 + ev * sn2).to(BF16).to(F32), od))
            row = posc // ratio2
            phys2 = phys   # (row = ci: the main row's page word)
            flat = i64(phys2) * i64(c["crpp"]) + i64(row % c["crpp"])
            a4 = fx.max(fx.max(abs(kr[0]), abs(kr[1])), fx.max(abs(kr[2]), abs(kr[3])))
            if fx.const_expr(c["ifp4"]):   # FP4 natural plane: 64 B of E2M1 at flat * 64, an E8M0 a 32 dims at flat * 4
                for o_ in range_constexpr(3):   # (a group = 8 lanes: lane l holds dims 4 l .. 4 l + 3)
                    a4 = fx.max(a4, a4.shuffle_xor(1 << o_, 32))
                code4 = hx.mxfp4_code(a4)
                h16 = hx.fp4_lane4(kr, hx.mxfp4_mul(code4))
                word4 = h16 | (I32(h16.shuffle_xor(1, 32)) << 16)   # (even lanes: their pair's 4 bytes)
                sw = (hx.lane_gather(code4, I32(0)) | (hx.lane_gather(code4, I32(8)) << 8)
                      | (hx.lane_gather(code4, I32(16)) << 16) | (hx.lane_gather(code4, I32(24)) << 24))
                if l % 2 == 0:
                    c["stx"](c["cplane"] + flat * 64 + i64((l // 2) * 4), word4)
                if l == 0:
                    c["stx"](c["cscale"] + flat * 4, sw)
            else:
                am = _lane_max(a4)
                code = e8m0_of(am)
                inv = inv_pow2(code)
                cl = [fx.min(fx.max(kr[jj] * inv, F32(-448.0)), F32(448.0)) for jj in range(4)]
                word = hx.cvt_pk_fp8_w(hx.cvt_pk_fp8_w(0, cl[0], cl[1], False), cl[2], cl[3], True)
                tile = flat // 8
                tt = flat % 8
                blk = c["cplane"] + tile * 1056
                c["stx"](blk + i64((l // 4) * 128) + tt * 16 + i64((l % 4) * 4), word)
                if l == 0:
                    c["stx"](blk + 1024 + tt * 4, (code << 23).bitcast(F32))   # the fp32 scale 2^(code - 127)


@ASTRewriter.transform
def crow_wk_prefetch(c):
    """(before the KV_C wait) A live plan row's CTA: its index-key weights wk (128 x 512 bf16, 128 KB, 512 B a thread)
    -> L2. ktrace L2 / L8 / L14 (133K): the wk loads + WMMA 5.6 / 4.6 / 4.8 -> 3.8 us; the row's other loads
    prefetched as well changed nothing."""
    t, b = c["t"], c["b"]
    q = b - CROW0
    qq = fx.max(fx.min(q, c["ccap"] - 1), I32(0))
    if (b >= CROW0) & (q < c["ccap"]) & (hx.gload(c["cplan"] + i64(qq * 4 + 2) * 4, I32) >= 0):
        for k in range_constexpr(4):
            hx.prefetch(c["cwk"] + i64(t * 512 + k * 128))


@ASTRewriter.transform
def crow_flag(c):
    """(B) A compressor-row CTA's new keys (its device-scope stores) are out: its LL flag (CTAs CROW0 .. CROW0 + T - 1;
    the grouped scorer's last-column tasks wait for all T)."""
    t, b = c["t"], c["b"]
    if (b >= CROW0) & (b < CROW0 + T):
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["crflag"] + i64(b - CROW0) * 8, I32(0), c["crtag"])


@ASTRewriter.transform
def stage_cring(c, r1):
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    q = (b - CRING0) * 8 + w
    act = (b >= CRING0) & (q < c["wcap"])
    qq = fx.max(fx.min(q, c["wcap"] - 1), I32(0))
    rag = hx.gload(c["wplan"] + i64(qq * 4) * 4, I32)
    bat = hx.gload(c["wplan"] + i64(qq * 4 + 1) * 4, I32)
    pos = hx.gload(c["wplan"] + i64(qq * 4 + 2) * 4, I32)
    if act & (pos >= 0):
        d0 = l * 16
        ratio = r1.select(I32(1), I32(2))
        slot = hx.gload(c["slots"] + i64(fx.max(bat, I32(0))) * 4, I32)
        v = _proj(c, r1, rag, d0, 0)
        s = _proj(c, r1, rag, d0, LAT)
        ape = hx.gload(c["cape"] + i64((pos % ratio) * LAT + d0) * 4, F32, 16)
        sc = [r1.select(v[e], s[e]) + ape[e] for e in range(16)]
        base = i64(slot) * i64(c["cstate"]) + i64((pos % RING) * LAT + d0) * 4
        for h in range_constexpr(4):
            c["stx"](c["ckv"] + base + h * 16, fx.Vector.from_elements(v[4 * h:4 * h + 4], F32))
            c["stx"](c["cscore"] + base + h * 16, fx.Vector.from_elements(sc[4 * h:4 * h + 4], F32))
