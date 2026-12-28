# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's KDA decode / verify step in one FlyDSL launch, from the in_proj
output to o_proj's input: the conv, ``f_b_proj``, the gate, the ReplaySSM
recurrence and the gated output RMSNorm (`replayssm_kda_lowrank_update`), one
CTA of four waves a head of a request.

`replayssm._replayssm_kda_fwd_kernel` rebuilds the whole state S (a 128 x 128
GEMM) and walks the step's tokens over it one after another. The outputs need S
only against the step's own keys and queries, though. With G_t the running sum
of the step's log decays, E_t = exp(G_t), and S_h the state the committed
records leave,

    S_{t-1} diag(e_t) k_t = S_h (E_t k_t) + sum_{s<t} u_s <k_s / E_s, E_t k_t>
    o_t                   = S_h (E_t q_t) + sum_{s<=t} u_s <k_s / E_s, E_t q_t>

so one product S_h X with the 2 T columns X = [E_t k_t, E_t q_t], and one of the
step's keys with X, turn the recurrence into a T x T triangular solve that every
V element does on its own. S_h X = S_0 (D X) + sum_j u_j <k~_j, X> needs no S_h
either: the checkpoint S_0 is read once, in one round trip, and S_h is formed
and stored on a flush only.

What bounds it on MI355X at Kimi-K3.1's TP1 shape (9 requests x 7 tokens, 96
heads, fp32 checkpoints of 56.6 MB a layer): reading the checkpoints takes about
10 us, writing them back on a flush 13 more, so a longer record cache pays
here (``ATOM_REPLAYSSM_CACHE_LEN=24``: a flush every third step at 3.8 accepted
tokens, against every step at 16), where the state-walking kernel loses with one.

The waves of a CTA by role up to the state product: 0 convolves q, 1 k, 2 v (and
stages the records' u), 3 the gate and the records' k / g; then each takes 32
rows of S. A CU has to hold four CTAs (864 on 256 CUs): 128 VGPRs a lane and
40 KB of LDS each, which is what the register pool the roles share and the LDS
overlays are for. Three measured facts shape the memory code: the L1 serves a
128-byte line to 8 adjacent lanes in 4 cycles but scattered lanes one a cycle,
hence loads of 8 rows x 128 bytes that a small LDS window turns into the MFMA's
lanes; 16 lanes reading LDS at a stride of 128 words share one bank, hence the
padded and turned rows; an fp32 MFMA keeps its SIMD's ALU busy for its 8 passes.
"""

import functools
import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64, T

from atom.model_ops.fla_ops.replayssm import seed_forked_slots
from atom.mono.device.ops import (
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    bound,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    keep_issued,
    lane_all_gather,
    lane_reduce_scatter,
    mfma_bf16,
    readlane,
    ring_release,
    rsrc,
    traced,
)
from atom.mono.device.pointers import lds_ptr, raw, scalar_load
from atom.mono.plan.build_key import key_tuple, source_digest

HEAD_DIM = 128  # K = V
WAVE_SIZE = 64
# Words of an N / E row: 16 lanes a row of 128 apart would read one LDS bank.
PADDED_ROW = HEAD_DIM + 4
THREADS = 256
LOG2E = 1.0 / math.log(2.0)
_STREAM = fx.Stream(None)
_SOURCES = source_digest("mono/device", "model_ops/fla_ops/kda_lowrank.py")


@dataclass(frozen=True)
class KdaLowRankBuild:
    """One build of the kernel."""

    num_heads: int  # KDA heads of this rank
    max_query_len: int  # the flush rule's T: the most tokens a request brings (<= 8)
    cache_len: int  # ReplaySSM records a slot holds
    conv_state_len: int  # rows of a slot's conv state
    in_proj_width: int  # elements of a token's fused in_proj row
    lower_bound: float
    norm_eps: float
    has_num_accepted: bool
    # The waves a SIMD the build must allow (0: the compiler's choice).
    waves_per_simd: int
    # A CU gets its next CTA once every CU has one: the waves' roles turn by one
    # then, or one SIMD would run the same role of all its CTAs.
    num_compute_units: int


def f32(v):
    return fx.Float32(v)


def fma(a, b, c):
    return fx.Float32(fmath.fma(raw(f32(a)), raw(f32(b)), raw(f32(c))))


def exp(z):
    return hw_exp2(z * f32(LOG2E))


def sigmoid(z):
    return hw_rcp(f32(1.0) + hw_exp2(z * f32(-LOG2E)))


def half(w, b):
    return bf_lo(w) if b == 0 else bf_hi(w)


def words(v):
    return fx.Vector.from_elements([fx.Int32(z) for z in v], fx.Int32)


def vec4(v):
    return fx.Vector.from_elements(list(v), fx.Float32)


def zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


def load_words(r, dw, words=1, so=0, f=False):
    """``words`` words of the resource ``r`` at a lane's dword ``dw`` + ``so`` bytes (wave uniform)."""
    v = bo.buffer_load(
        rsrc(r), dw, vec_width=words, dtype=T.f32 if f else T.i32, soffset_bytes=so
    )
    return fx.Vector(v) if words > 1 else (fx.Float32(v) if f else fx.Int32(v))


def store_words(v, r, dw, so=0):
    bo.buffer_store(v, rsrc(r), dw, soffset_bytes=so)


class LdsAddress:
    """An LDS word: a region's base in bytes, a lane's word index and a constant one, kept apart so that the constant folds into the instruction's offset."""

    def __init__(self, base, index=None, const=0):
        self.base, self.index, self.const = base, index, const

    def __add__(self, more):
        if isinstance(more, int):
            return LdsAddress(self.base, self.index, self.const + more)
        return LdsAddress(
            self.base, more if self.index is None else self.index + more, self.const
        )

    def ptr(self, halves=None):
        """The pointer, ``halves`` (a lane's 16-bit index) further."""
        at = self.base
        if self.index is not None:
            at = at + self.index * 4
        if halves is not None:
            at = at + halves * 2
        return lds_ptr(at + self.const * 4)


def lds_load(at, words=4):
    """``words`` f32 of LDS at ``at``."""
    v = llvm.load(
        T.f32 if words == 1 else T.vec(words, T.f32), at.ptr(), alignment=4 * words
    )
    return fx.Float32(v) if words == 1 else fx.Vector(v)


def lds_store(at, v, words=4):
    llvm.store(raw(v), at.ptr(), alignment=4 * words)


def lds_load_bf16(at, halves):
    """The f32 of the bf16 ``halves`` past ``at`` in LDS."""
    v = llvm.load(T.i16, at.ptr(halves), alignment=2)
    return (fx.Int32(fx.Uint16(v).to(fx.Uint32)) << 16).bitcast(fx.Float32)


def token_sums(lane, rows):
    """Each token's sum over the wave of its lanes' squares, for every lane: one halving tree for all (at most 8), not a butterfly each."""
    leaf = lambda t: (
        fma(rows[t][0], rows[t][0], rows[t][1] * rows[t][1])
        if t < len(rows)
        else f32(0.0)
    )
    offsets = (32, 16, 8, 4, 2, 1)
    one, _ = lane_reduce_scatter(leaf, 8, offsets, lane)
    return lane_all_gather(one, 8, offsets, lane)


def undef(like):
    """Registers of ``like``'s types holding nothing: what `pick` leaves where its role does not load."""
    return [
        (
            type(v)(llvm.UndefOp(raw(v).type).result)
            if not isinstance(v, fx.Vector)
            else fx.Vector(llvm.UndefOp(raw(v).type).result)
        )
        for v in like
    ]


def mfma_f32(a, b, c):
    """c + one 16x16x4 fp32 MFMA: lane l holds A's row and B's column l % 16 at K = l // 16, and C's column l % 16, rows 4 (l // 16) .. + 3."""
    return fx.Vector(
        rocdl.mfma_f32_16x16x4f32(
            T.vec(4, T.f32), raw(f32(a)), raw(f32(b)), raw(c), 0, 0, rocdl._blgp_attr(0)
        ).result
    )


def metadata(c):
    a, n, k = c["a"], c["n"], c["key"]
    at = lambda p, i: scalar_load(a[p] + fx.Int64(i) * 4, fx.Int32)
    c["bos"] = at("cu", n)
    c["n_t"] = at("cu", n + 1) - c["bos"]
    c["slot"] = at("slot_idx", n)
    c["cin"] = at("conv_in", n * a["in_stride"])
    c["cout"] = at("conv_idx", n * a["idx_stride"])
    c["acc"] = at("acc", n) if k.has_num_accepted else fx.Int32(1)


def out_rsrc(c):
    """The head's rows of this request in the output; a token past the request is out of range (its store is dropped)."""
    lp = c["key"].num_heads * HEAD_DIM
    return bound(
        c["a"]["out"] + (fx.Int64(c["bos"]) * lp + fx.Int64(c["h"]) * HEAD_DIM) * 2,
        (fx.Int64(c["n_t"]) * lp - fx.Int64(c["h"]) * HEAD_DIM) * 2,
    )


def idle_head(c):
    def zero():
        r = out_rsrc(c)
        for t in range(c["key"].max_query_len):
            store_words(
                fx.Int32(0), r, c["lane"], so=t * c["key"].num_heads * HEAD_DIM * 2
            )

    when(c["wave"] == 0, zero)


def use(v):
    """``v`` computed here: its operands' registers are free past this point."""
    llvm.inline_asm(None, [raw(v)], "; use $0", "v", has_side_effects=True)


def barrier():
    """The CTA's barrier behind this wave's LDS accesses; its vector loads stay in flight."""
    ring_release()


@traced
def when(cond, body):
    if cond:
        body()


@traced
def pick(cond, value, body):
    """``body()`` where ``cond``, else ``value`` (the same structure): what a role loads or adds, in registers every role shares."""
    if cond:
        value = body()
    return value


def constants(c):
    """The loads that need the head alone, issued ahead of the metadata's return: the wave's 32 rows of f_b, its part's conv taps."""
    a, h, lane, w = c["a"], c["h"], c["lane"], c["wave"]
    i64 = fx.Int64
    r = bound(a["w_fb"] + i64(h) * (HEAD_DIM * HEAD_DIM * 2))
    # rows lane // 8 + 8 e of a 16-row tile, 128 bytes each: a line to 8 adjacent lanes is what the L1 serves at full rate
    c["wfb"] = [
        load_words(
            r,
            (w * 2048) + (lane // 8) * 64 + (lane % 8) * 4,
            4,
            so=g * 4096 + half * 128 + e * 2048,
        )
        for g in range(2)
        for half in range(2)
        for e in range(2)
    ]
    r = bound(a["conv_w"] + i64(h) * (HEAD_DIM * 16))
    c["part"] = fx.min(w, fx.Int32(2))
    c["dt"] = load_words(
        bound(a["dt_bias"] + i64(h) * (HEAD_DIM * 4)), lane * 2, 2, f=True
    )
    c["cw"] = [
        load_words(
            r,
            c["part"] * (c["key"].num_heads * HEAD_DIM * 4) + lane * 8 + 4 * b,
            4,
            f=True,
        )
        for b in range(2)
    ]
    keep_issued()


def live_head(c):
    """Waves by role up to the state product: 0 convolves q, 1 k, 2 v (and stages the u records), 3 the gate and the k / g records; then each takes 32 rows of the state."""
    k, a, lane, w, h, n_t = c["key"], c["a"], c["lane"], c["wave"], c["h"], c["n_t"]
    g16, i16 = lane // 16, lane % 16
    W, NH = k.max_query_len, k.num_heads
    LP, ROWB = NH * HEAD_DIM, k.in_proj_width * 2
    R = max(W, k.cache_len - W)  # most live records
    V = W + R  # virtual rows: the step's keys, then the records
    NM = -(-V // 16)
    J0, J1 = W // 4, -(-V // 4)  # groups of 4 virtual rows that hold records
    N, E, RK, UL, DL, ML, VL = c["lds"]
    GA, ST, Y = ML, N, N  # overlays: see `build`
    DL, MT = (UL, UL + HEAD_DIM) if J0 else (DL, DL + HEAD_DIM)
    i64 = fx.Int64
    hb = i64(h) * (HEAD_DIM * 2)
    part = c["part"]
    v2 = lambda p: fx.Vector.from_elements(list(p), fx.Float32)

    # ---- 1. the request's inputs, in the order they are waited for ----
    h_rec = fx.max(
        scalar_load(a["write_pos"] + i64(c["slot"]) * 4, fx.Int32), fx.Int32(0)
    )
    flush = h_rec + 2 * W > k.cache_len
    x0, nb = a["x"] + i64(c["bos"]) * ROWB, i64(n_t) * ROWB
    fa_at = (4 * LP + NH) * 2
    rf = bound(x0 + fa_at, nb - fa_at)  # a token past the request reads zeros
    fa = pick(
        i16 < W,
        undef([words([0] * 4)] * 4),
        lambda: [
            load_words(rf, i16 * (k.in_proj_width // 2) + g16 * 4, 4, so=64 * s)
            for s in range(4)
        ],
    )  # a token a column
    rx = bound(x0 + hb, nb - hb)
    at = part * (LP // 2) + lane
    rw = bound(
        a["conv_st"]
        + i64(c["cin"]) * (k.conv_state_len * 3 * LP * 2)
        + i64(c["acc"] - 1) * (3 * LP * 2)
        + hb
    )
    inputs = pick(
        w < 3,
        undef([fx.Int32(0)] * (W + 3)),
        lambda: [load_words(rw, at, so=3 * j * LP * 2) for j in range(3)]
        + [load_words(rx, at, so=t * ROWB) for t in range(W)],
    )
    win, xw = inputs[:3], inputs[3:]
    rec0 = i64(c["slot"] * NH + h) * k.cache_len
    rk, ru, rg = (
        bound(a["buf_k"] + rec0 * (HEAD_DIM * 2)),
        bound(a["buf_u"] + rec0 * (HEAD_DIM * 2)),
        bound(a["buf_g"] + rec0 * (HEAD_DIM * 4)),
    )
    rh = bound(a["ckpt"] + i64(c["slot"] * NH + h) * (HEAD_DIM * HEAD_DIM * 4))
    hl = w * (32 * HEAD_DIM) + i16 * HEAD_DIM + g16 * 4
    hc = w * (32 * HEAD_DIM) + (lane // 8) * HEAD_DIM + (lane % 8) * 4
    h_rows = lambda g: [
        load_words(rh, hc + 32 * q, 4, so=(g * 16 + e * 8) * HEAD_DIM * 4, f=True)
        for q in range(4)
        for e in range(2)
    ]  # 8 rows x 128 bytes a load
    zero = fx.Int32(0)
    # Records by age (0 the newest committed one), virtual row W + age. The registers of a wave's first state rows (waves 0, 1) hold, in the
    # waves that stage the records, those loads: issued with the inputs, their round trip is no stage's own.
    R0 = min(R, 16)
    rec = lambda age: fx.max(h_rec - 1 - age, zero)
    quads = lambda v: [
        words(v[i : i + 4] + [zero] * (4 - len(v[i : i + 4])))
        for i in range(0, len(v), 4)
    ]
    NP = max(8, -(-R0 // 2) + -(-R0 // 4), -(-R // 4))
    full = lambda v: v + undef([words([zero] * 4)] * (NP - len(v)))
    ints = lambda v: [x.bitcast(fx.Int32) for x in v]

    def kg_loads():
        ks, gs = [], []
        for age in range(R0):
            ks.append(load_words(rk, lane, so=rec(age) * (HEAD_DIM * 2)))
            g = load_words(rg, lane * 2, 2, so=rec(age) * (HEAD_DIM * 4))
            gs += [g[0], g[1]]
        return full(quads(gs) + quads(ks))

    pool = pick(w < 2, undef([words([zero] * 4)] * NP), lambda: full(ints(h_rows(0))))
    pool = pick(w == 3, pool, kg_loads)
    pool = pick(
        w == 2,
        pool,
        lambda: full(
            quads(
                [load_words(ru, lane, so=rec(age) * (HEAD_DIM * 2)) for age in range(R)]
            )
        ),
    )
    keep_issued()
    base = flush.select(fx.Int32(0), h_rec)
    nt64 = i64(n_t)
    new = lambda n, sz: bound(
        a[n] + (rec0 + i64(base)) * (HEAD_DIM * sz), nt64 * (HEAD_DIM * sz)
    )  # the step's records; past the request out of range

    # ---- 2. the gate's f_b f_a: 16 channels a tile, two a wave ----
    st = (
        ST + w * 512
    )  # a wave's 2 KB window, 16 rows x 128 bytes: loads go in line by line, come out in the MFMA's lanes, in order
    # row r is turned by r quads, so that neighbouring rows' quads lie in different LDS banks
    into = st + ((lane // 8) * 32 + 4 * ((lane % 8 + lane // 8) % 8))
    outs = [st + (i16 * 32 + 4 * ((g16 + 4 * e + i16) % 8)) for e in range(2)]

    def shuffled(pair):
        for e in range(2):
            lds_store(into + 256 * e, pair[e])
        return [lds_load(outs[e]) for e in range(2)]

    for g in range(2):
        acc = zero4()
        for s in range(4):
            if s % 2 == 0:
                op = shuffled(c["wfb"][4 * g + s : 4 * g + s + 2])
            acc = mfma_bf16(
                op[s % 2].bitcast(fx.BFloat16), fa[s].bitcast(fx.BFloat16), acc
            )
        when(
            i16 < 8,
            functools.partial(
                lds_store,
                GA + (i16 * (HEAD_DIM // 2) + w * 16 + 2 * g16) + 8 * g,
                fx.Vector.from_elements(
                    [bf16_pair(acc[0], acc[1]), bf16_pair(acc[2], acc[3])], fx.Float32
                ),
                2,
            ),
        )
    barrier()

    # ---- 3. conv (waves 0 - 2); the gates and the records (3, 2) ----
    def conv():
        out = [[None, None] for _ in range(W)]
        for b in range(2):
            z = [half(x, b) for x in win + xw]
            for t in range(W):
                y = z[t] * c["cw"][b][0]
                for q in range(1, 4):
                    y = fma(z[t + q], c["cw"][b][q], y)
                out[t][b] = bf16_round(y * sigmoid(y))
        rco = bound(
            a["conv_st"] + i64(c["cout"]) * (k.conv_state_len * 3 * LP * 2) + hb,
            (nt64 + 2) * (3 * LP * 2) - hb,
        )
        for j, x in enumerate(win[1:] + xw):
            store_words(x, rco, at, so=3 * j * LP * 2)

        def norm():
            ss = token_sums(lane, out)
            sc = (w == 0).select(f32(HEAD_DIM**-0.5), f32(1.0))
            for t in range(W):
                r = hw_rsq(ss[t] + f32(1e-6)) * sc
                lds_store(
                    N + (w * (-8 * PADDED_ROW) + 2 * lane) + (8 + t) * PADDED_ROW,
                    v2(out[t][b] * r for b in range(2)),
                    2,
                )  # k at rows t, q at 8 + t

        def values():
            for t in range(W):
                lds_store(VL + t * (HEAD_DIM // 2) + lane, bf16_pair(*out[t]), 1)

        when(w < 2, norm)
        when(w == 2, values)

    word = lambda i: pool[i // 4][i % 4]

    def gates():
        ea = exp(scalar_load(a["a_log"] + i64(h) * 4, fx.Float32))
        dt = [f32(z) for z in (c["dt"][0], c["dt"][1])]
        ga = [
            lds_load(GA + lane + t * (HEAD_DIM // 2), 1).bitcast(fx.Int32)
            for t in range(W)
        ]
        glog = [
            [
                f32(k.lower_bound) * sigmoid(ea * (half(ga[t], b) + dt[b]))
                for b in range(2)
            ]
            for t in range(W)
        ]
        run = [f32(0.0), f32(0.0)]
        for t in range(W):
            run = [run[b] + glog[t][b] for b in range(2)]
            lds_store(
                E + 2 * lane + t * PADDED_ROW, v2(exp(run[b]) for b in range(2)), 2
            )

        def take(run, age, kd, gd):
            """Record ``age`` decayed by the newer ones' gates; the gates up to and with its own."""
            on = fx.Int32(age) < h_rec
            kd = on.select(kd, zero)
            lds_store(
                RK + 2 * lane + (W + age) * HEAD_DIM,
                v2(half(kd, b) * exp(run[b]) for b in range(2)),
                2,
            )
            return [
                run[b] + on.select(gd[b].bitcast(fx.Float32), f32(0.0))
                for b in range(2)
            ]

        run = [f32(0.0), f32(0.0)]
        for age in range(R0):
            run = take(
                run,
                age,
                word(4 * -(-R0 // 2) + age),
                (word(2 * age), word(2 * age + 1)),
            )

        def older():
            got = [
                (
                    age,
                    load_words(rk, lane, so=rec(age) * (HEAD_DIM * 2)),
                    load_words(rg, lane * 2, 2, so=rec(age) * (HEAD_DIM * 4)),
                )
                for age in range(R0, R)
            ]
            r = run
            for age, kd, gd in got:
                r = take(r, age, kd, gd)
            return r

        def none_older():
            for age in range(R0, R):
                lds_store(
                    RK + 2 * lane + (W + age) * HEAD_DIM, v2([f32(0.0), f32(0.0)]), 2
                )

        if R > R0:
            when(h_rec <= R0, none_older)
            run = pick(h_rec > R0, run, older)
        lds_store(DL + 2 * lane, v2(exp(run[b]) for b in range(2)), 2)
        r = new("buf_g", 4)
        for t in range(W):
            store_words(v2(glog[t]), r, lane * 2, so=t * HEAD_DIM * 4)

    def u_records():
        for age in range(R):
            lds_store(
                UL + lane + (W + age) * (HEAD_DIM // 2),
                (fx.Int32(age) < h_rec).select(word(age), zero).bitcast(fx.Float32),
                1,
            )
        for j in range(4 * J0, W):
            lds_store(UL + lane + j * (HEAD_DIM // 2), f32(0.0), 1)

    when(w == 3, gates)
    when(w == 2, u_records)
    pool = pick(w >= 2, pool, lambda: full(ints(h_rows(0))))
    keep_issued()
    h0 = [pool[q].bitcast(fx.Float32) for q in range(8)]
    when(w < 3, conv)
    barrier()

    # ---- 4. M [virtual row][column] = (new keys, records) x X, X = [k, q of every token], decayed to its token ----
    def new_keys():
        kn = [lds_load(N + t * PADDED_ROW + 2 * lane, 2) for t in range(W)]
        r = new("buf_k", 2)
        for t in range(W):
            e = lds_load(E + t * PADDED_ROW + 2 * lane, 2)
            lds_store(
                RK + t * HEAD_DIM + 2 * lane,
                v2(kn[t][b] * hw_rcp(e[b]) for b in range(2)),
                2,
            )
            store_words(bf16_pair(kn[t][0], kn[t][1]), r, lane, so=t * HEAD_DIM * 2)

    when(w == 1, new_keys)
    # K step m = 4 q + r of every fp32 product: a lane holds channel 16 q + 4 g + r
    xb = []
    for q in range(8):
        x, e = lds_load(N + (i16 * PADDED_ROW + 4 * g16) + 16 * q), lds_load(
            E + ((i16 % 8) * PADDED_ROW + 4 * g16) + 16 * q
        )
        xb.append([x[r] * e[r] for r in range(4)])
    barrier()  # N read: the state's windows until Y

    def product():
        rows = (
            (1 - w) * 16 + 4 * (i16 % 4) + i16 // 4
        )  # so that a lane's 4 output rows are virtual rows 4 r + g
        ra = [lds_load(RK + rows * HEAD_DIM + 16 * q + 4 * g16) for q in range(8)]
        acc = zero4()
        for m in range(32):
            acc = mfma_f32(ra[m // 4][m % 4], xb[m // 4][m % 4], acc)
        for r in range(4):
            lds_store(ML + (w * -256 + g16 * 16 + i16) + (16 + 4 * r) * 16, acc[r], 1)

        def by_column():
            for r in range(2):
                lds_store(MT + i16 * 8 + 4 * r + g16, acc[r], 1)

        when(w == 1, by_column)

    when(
        (w == 1) | ((w == 0) & (h_rec > 16 - W)) if NM == 2 else w == 1, product
    )  # pass 2 holds the records past the first 16 - W

    # ---- 5. S (D X), 16 rows at a time; on a flush S itself back to the checkpoint ----
    dk = [lds_load(DL + 16 * q + 4 * g16) for q in range(8)]
    dx = [[xb[q][r] * dk[q][r] for r in range(4)] for q in range(8)]
    use(dx[7][3])
    h1 = h_rows(1)  # past D's registers: a CU holds four CTAs only at 128 VGPRs a lane
    keep_issued()
    accs = []
    for g, hs in enumerate((h0, h1)):
        acc, op = zero4(), []
        for q in range(0, 8, 2):
            op += shuffled(hs[q : q + 2])
            for m in range(4 * q, 4 * q + 8):
                acc = mfma_f32(dx[m // 4][m % 4], op[m // 4][m % 4], acc)
        hs = op
        accs.append(acc)
        when(flush, functools.partial(fold_rows, c, g, hs, rh, hl, h_rec, J0, J1))
    rb = bound(x0 + 8 * LP + i64(h) * 2, nb - 8 * LP - i64(h) * 2)

    def token_loads():
        """What `tokens` needs beside the products: the output gate, a token's beta a lane, o_norm's weight."""
        gate = [
            load_words(rx, lane, so=t * ROWB + 3 * LP * 2, f=True) for t in range(W)
        ]
        token = fx.min(lane, fx.Int32(W - 1))
        beta = bo.buffer_load(
            rsrc(rb), token * k.in_proj_width, vec_width=1, dtype=T.bf16
        )
        norm = load_words(bound(a["on_w"]), lane * 2, 2, f=True)
        return [*gate, f32(beta), f32(norm[0]), f32(norm[1])]

    late = pick(w == 0, undef([f32(0.0)] * (W + 3)), token_loads)
    gate, bt, onw = [z.bitcast(fx.Int32) for z in late[:W]], late[W], late[W + 1 :]
    keep_issued()
    barrier()  # M and every wave's reads of N are done: Y takes its place
    mop = []
    for j in range(J0, J1):
        o = 4 * j + g16
        mop.append(
            ((o >= W) & (o < h_rec + W)).select(
                f32(lds_load(ML + (g16 * 16 + i16) + 64 * j, 1)), f32(0.0)
            )
        )
    for g in range(2):
        acc = accs[g]
        v = 32 * w + 16 * g + i16
        for j in range(J0, J1):
            # only a group with a live record
            term = functools.partial(
                record_term,
                acc,
                mop[j - J0],
                UL + 4 * j * (HEAD_DIM // 2),
                g16 * HEAD_DIM + v,
            )
            acc = add_if(h_rec > 4 * j - W, acc, term)
        lds_store(Y + (g16 * 512 + (32 * w + i16) * 4) + 64 * g, acc)
    barrier()
    when(w == 0, functools.partial(tokens, c, gate, bt, onw, new))


def tokens(c, gate, bt, onw, new):
    """The token recurrence on the lane's two V elements, the gated RMSNorm, the stores (one wave)."""
    k, lane = c["key"], c["lane"]
    W, LP = k.max_query_len, k.num_heads * HEAD_DIM
    Y, _, _, UL, DL, _, VL = c["lds"]
    y = [[lds_load(Y + 8 * lane + 4 * b + 512 * q) for q in range(4)] for b in range(2)]
    MT = UL + HEAD_DIM if W >= 4 else DL + HEAD_DIM
    vw = [
        lds_load(VL + t * (HEAD_DIM // 2) + lane, 1).bitcast(fx.Int32) for t in range(W)
    ]
    sg = sigmoid(bt)
    beta = [readlane(sg, t) for t in range(W)]
    u, o = [], []
    for t in range(
        W
    ):  # a token's products with the keys up to it: read when it is reached (all of them would take 112 VGPRs)
        mk, mq = (
            [lds_load(MT + col * 8 + 4 * q) for q in range(t // 4 + 1)]
            for col in (t, 8 + t)
        )
        ut = []
        for b in range(2):
            e = half(vw[t], b) - y[b][t // 4][t % 4]
            for s in range(t):
                e = fma(f32(0.0) - mk[s // 4][s % 4], u[s][b], e)
            ut.append(e * beta[t])
        u.append(ut)
        ot = []
        for b in range(2):
            e = f32(y[b][2 + t // 4][t % 4])
            for s in range(t + 1):
                e = fma(mq[s // 4][s % 4], u[s][b], e)
            ot.append(bf16_round(e))
        o.append(ot)
        use(ot[1])
    ss = token_sums(lane, o)
    ro, su = out_rsrc(c), new("buf_u", 2)
    for t in range(W):
        r = hw_rsq(fma(ss[t], f32(1.0 / HEAD_DIM), f32(k.norm_eps)))
        z = [o[t][b] * r * onw[b] * sigmoid(half(gate[t], b)) for b in range(2)]
        store_words(bf16_pair(z[0], z[1]), ro, lane, so=t * LP * 2)
        store_words(bf16_pair(*u[t]), su, lane, so=t * HEAD_DIM * 2)


def add_if(cond, acc, term):
    """``term()``, the accumulator past one more product, where ``cond``."""
    return pick(cond, [acc], lambda: [term()])[0]


def record_term(acc, m, u_at, halves):
    return mfma_f32(m, lds_load_bf16(u_at, halves), acc)


def fold_term(acc, key_at, u):
    return mfma_f32(lds_load(key_at, 1), u, acc)


def fold_rows(c, g, hs, rh, hl, h_rec, J0, J1):
    """The wave's row group ``g`` of the checkpoint with the records folded in: tile q is channels 16 q .. of the state."""
    lane, w = c["lane"], c["wave"]
    g16, i16 = lane // 16, lane % 16
    _, _, RK, UL, DL, _, _ = c["lds"]
    DL = UL if J0 else DL
    uo = [
        lds_load_bf16(
            UL + 4 * j * (HEAD_DIM // 2) + 8 * g, g16 * HEAD_DIM + 32 * w + i16
        )
        for j in range(J0, J1)
    ]
    W = c["key"].max_query_len
    for q in range(8):
        d = lds_load(DL + 16 * q + 4 * g16)
        acc = vec4(hs[q][r] * d[r] for r in range(4))
        for j in range(J1 - J0):
            key_at = RK + (g16 * HEAD_DIM + i16) + 4 * (J0 + j) * HEAD_DIM + 16 * q
            term = functools.partial(fold_term, acc, key_at, uo[j])
            acc = add_if(h_rec > 4 * (J0 + j) - W, acc, term)
        store_words(acc, rh, hl + 16 * q, so=g * 16 * HEAD_DIM * 4)
        keep_issued()  # a tile's registers at a time


@traced
def head(c):
    if c["n_t"] > 0:
        if (c["slot"] >= 0) & (c["cin"] >= 0):
            live_head(c)
        else:
            idle_head(c)


ARGS = (
    "x",
    "conv_w",
    "conv_st",
    "w_fb",
    "a_log",
    "dt_bias",
    "on_w",
    "ckpt",
    "buf_k",
    "buf_u",
    "buf_g",
    "write_pos",
    "slot_idx",
    "cu",
    "conv_idx",
    "conv_in",
    "acc",
    "out",
)


@functools.lru_cache(maxsize=32)
def build(key: KdaLowRankBuild):
    keys = key.max_query_len + max(key.max_query_len, key.cache_len - key.max_query_len)
    rows, tiles = 4 * -(-keys // 4), 16 * -(-keys // 16)

    @fx.struct
    class Lds:
        n: fx.Array[
            fx.Float32, 16 * PADDED_ROW, 16
        ]  # the waves' windows onto f_b; the normalised k [t] and q [8 + t] of every token; the windows onto the state; Y [V element][column]
        e: fx.Array[fx.Float32, key.max_query_len * PADDED_ROW, 16]  # exp(G_t)
        rk: fx.Array[
            fx.Float32, rows * HEAD_DIM, 16
        ]  # the new keys / exp(G_s), the records' keys
        ul: fx.Array[fx.Int32, rows * HEAD_DIM // 2, 16]  # the records' u, bf16
        dl: fx.Array[
            fx.Float32, 4 if key.max_query_len >= 4 else 2 * HEAD_DIM, 16
        ]  # the checkpoint's decay; the new keys' products by column where `ul` has no rows to spare
        ml: fx.Array[
            fx.Float32, max(tiles * 16, 8 * HEAD_DIM // 2), 16
        ]  # f_b f_a [token][channel] in bf16, then M
        vl: fx.Array[fx.Int32, key.max_query_len * HEAD_DIM // 2, 16]  # v, bf16

    keyed = key_tuple(key, _SOURCES)  # in the JIT cache's key: it reads no helper

    @flyc.kernel(name="atom_kda_lowrank", known_block_size=[THREADS, 1, 1])
    def kda_lowrank(
        x: Int64,
        conv_w: Int64,
        conv_st: Int64,
        w_fb: Int64,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        ckpt: Int64,
        buf_k: Int64,
        buf_u: Int64,
        buf_g: Int64,
        write_pos: Int64,
        slot_idx: Int64,
        cu: Int64,
        conv_idx: Int64,
        conv_in: Int64,
        acc: Int64,
        out: Int64,
        idx_stride: Int32,
        in_stride: Int32,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds).peek()
        w = lambda p: LdsAddress(fx.Int32(fx.ptrtoint(p)))
        c = {
            "key": key,
            "lane": fx.Int32(fx.thread_idx.x) % WAVE_SIZE,
            "wave": (
                fx.Int32(fx.thread_idx.x) // WAVE_SIZE
                + (
                    fx.Int32(fx.block_idx.x) // key.num_compute_units
                    if key.num_compute_units
                    else 0
                )
            )
            % 4,
            "n": fx.Int32(fx.block_idx.x) // key.num_heads,
            "h": fx.Int32(fx.block_idx.x) % key.num_heads,
            "lds": tuple(
                w(p)
                for p in (
                    lds.n.ptr,
                    lds.e.ptr,
                    lds.rk.ptr,
                    lds.ul.ptr,
                    lds.dl.ptr,
                    lds.ml.ptr,
                    lds.vl.ptr,
                )
            ),
            "a": {
                "x": x,
                "conv_w": conv_w,
                "conv_st": conv_st,
                "w_fb": w_fb,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "on_w": on_w,
                "ckpt": ckpt,
                "buf_k": buf_k,
                "buf_u": buf_u,
                "buf_g": buf_g,
                "write_pos": write_pos,
                "slot_idx": slot_idx,
                "cu": cu,
                "conv_idx": conv_idx,
                "conv_in": conv_in,
                "acc": acc,
                "out": out,
                "idx_stride": idx_stride,
                "in_stride": in_stride,
            },
        }
        constants(c)
        metadata(c)
        head(c)

    @flyc.jit
    def launch(
        x: Int64,
        conv_w: Int64,
        conv_st: Int64,
        w_fb: Int64,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        ckpt: Int64,
        buf_k: Int64,
        buf_u: Int64,
        buf_g: Int64,
        write_pos: Int64,
        slot_idx: Int64,
        cu: Int64,
        conv_idx: Int64,
        conv_in: Int64,
        acc: Int64,
        out: Int64,
        idx_stride: Int32,
        in_stride: Int32,
        programs: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kda_lowrank(
            x,
            conv_w,
            conv_st,
            w_fb,
            a_log,
            dt_bias,
            on_w,
            ckpt,
            buf_k,
            buf_u,
            buf_g,
            write_pos,
            slot_idx,
            cu,
            conv_idx,
            conv_in,
            acc,
            out,
            idx_stride,
            in_stride,
        ).launch(grid=(programs,), block=(THREADS,), stream=stream)

    if key.waves_per_simd:
        launch.compile_hints = {"waves_per_eu": key.waves_per_simd}
    return launch


MAX_CACHE_LEN = 32  # past it four CTAs no longer fit a CU's LDS


def kda_lowrank_unsupported(
    in_proj,
    conv_state,
    conv_weight,
    f_b_weight,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    indices,
    max_query_len,
    lower_bound,
) -> str | None:
    """Why this layer's pools and step do not fit the kernel, None where they do.
    ``in_proj``: the fused ``[tokens, 4 P + heads + 128]`` output, P = heads x
    128; ``conv_state``: ``[slot, row, 3 P]``; ``indices``: the step's int32
    index tensors. Metadata only."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    bf16, f32_ = torch.bfloat16, torch.float32
    _, heads, v_dim, k_dim = ckpt.shape
    proj = heads * HEAD_DIM
    cache_len = buf_k.shape[2]
    if get_gfx_runtime() != "gfx950":
        return "not gfx950"
    if (v_dim, k_dim) != (HEAD_DIM, HEAD_DIM) or lower_bound is None:
        return "not a 128 x 128 head with a lower-bounded gate"
    if (
        not 1 <= max_query_len <= 8
        or not 2 * max_query_len <= cache_len <= MAX_CACHE_LEN
    ):
        return f"a window of {max_query_len} tokens over {cache_len} records"
    if (
        in_proj.dtype,
        conv_state.dtype,
        f_b_weight.dtype,
        buf_k.dtype,
        buf_u.dtype,
    ) != (bf16,) * 5:
        return "projections, conv state or records not bf16"
    if (conv_weight.dtype, ckpt.dtype, buf_g.dtype) != (f32_,) * 3:
        return "conv weight, checkpoint or gate records not fp32"
    if (
        in_proj.shape[-1] != 4 * proj + heads + HEAD_DIM
        or in_proj.stride(-1) != 1
        or in_proj.stride(0) % 2  # f_a is read by the word
        or heads % 2
        or conv_state.shape[-1] != 3 * proj
        or conv_state.shape[-2] < max_query_len + 2
        or conv_weight.shape != (3 * proj, 4)
        or f_b_weight.shape != (proj, HEAD_DIM)
    ):
        return "an unexpected shape"
    if not all(
        t.is_contiguous()
        for t in (conv_state, conv_weight, f_b_weight, ckpt, buf_k, buf_u, buf_g)
    ):
        return "a pool or weight that is not contiguous"
    if any(t is not None and t.dtype != torch.int32 for t in indices):
        return "index tensors that are not int32"
    return None


def replayssm_kda_lowrank_update(
    in_proj: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    f_b_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    ckpt: torch.Tensor,
    buf_k: torch.Tensor,
    buf_u: torch.Tensor,
    buf_g: torch.Tensor,
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    conv_state_indices: torch.Tensor,
    conv_state_indices_in: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    lower_bound: float,
    norm_eps: float,
    fork_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """What :func:`causal_conv1d_update` (silu, varlen), ``f_b_proj`` (a plain
    bf16 linear), :func:`replayssm_sigmoid_gating_delta_rule` (q / k
    l2-normalised) and ``rmsnorm_gated`` compute in sequence, with the same
    buffer updates and the same flush rule; -> ``[tokens, heads x 128]``.

    ``in_proj`` is the whole fused row ``[q | k | v | g | beta | f_a]``,
    ``conv_state`` ``[slot, row, channel]``; the index tensors may be columns of
    a slot table. A request whose slot or conv read slot is negative gets zeros
    and keeps its state, one of no tokens nothing. `kda_lowrank_unsupported`
    says what does not fit."""
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    seed_forked_slots(ckpt, fork_slots)
    heads = ckpt.shape[1]
    num_requests = cu_seqlens.numel() - 1
    out = in_proj.new_empty(in_proj.shape[0], heads * HEAD_DIM)
    if conv_state_indices_in is None:
        conv_state_indices_in = conv_state_indices
    accepted = (
        slot_idx if num_accepted_tokens is None else num_accepted_tokens
    )  # not read where None
    build_key = KdaLowRankBuild(
        num_heads=heads,
        max_query_len=max_query_len,
        cache_len=buf_k.shape[2],
        conv_state_len=conv_state.shape[1],
        in_proj_width=in_proj.stride(0),
        lower_bound=float(lower_bound),
        norm_eps=float(norm_eps),
        has_num_accepted=num_accepted_tokens is not None,
        # At 16 records the hint costs no spill and saves 0.6 us a layer; at 24
        # and 32 the compiler's own choice was as fast or faster.
        waves_per_simd=4 if buf_k.shape[2] <= 16 else 0,
        num_compute_units=get_cu_num(),
    )
    tensors = (
        in_proj,
        conv_weight,
        conv_state,
        f_b_weight,
        A_log,
        dt_bias,
        norm_weight,
        ckpt,
        buf_k,
        buf_u,
        buf_g,
        write_pos,
        slot_idx,
        cu_seqlens,
        conv_state_indices,
        conv_state_indices_in,
        accepted,
        out,
    )
    _run_compiled(
        build(build_key),
        *[t.data_ptr() for t in tensors],
        conv_state_indices.stride(0),
        conv_state_indices_in.stride(0),
        num_requests * heads,
        # the caller's stream: left to its default a launcher submits on the NULL
        # stream outside a graph capture
        torch.cuda.current_stream(),
    )
    return out
