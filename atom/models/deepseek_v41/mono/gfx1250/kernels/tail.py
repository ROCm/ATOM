# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# ruff: noqa
# fmt: off
"""The step tail as two callable blocks of the step kernel:

    for Ly in range(NL):            layer_body(Ly)        # the target loop stays tail-free (instruction cache)
    tail.target(tp, wv, b, sm, st, cnt_tail, recv, rank, pre)   # head -> 4-rank top-p sampling -> verify
    for Ly in range(NL, NL + 3):    layer_body(Ly)              # draft layers (second copy of the layer code)
    tail.draft(tp, wv, b, sm, st, cnt_tail, recv, rank, pre)    # draft head -> 4-rank Markov block sampling

(pre = tail.entry_ptrs(...) at the kernel's entry)

Pointers come from a device table `tp` (TPTRS order, 8 B each), read wave-uniform like the layer table (kernel args
push SGPRs into spills), each segment's where it opens or at the kernel's entry (`HEAD_PTRS` ..). `wv`: the wave's index (`hx.wave_of`). `recv` = the 4 ranks' fine-grained receive buffers; the tail uses offsets SOFF (sampling, 1.18 MB)
and SOFF2 (Markov, 2.5 KB) after the TP regions -> allocate >= 16*40960*16 + 2 MB. `cnt_tail` = 512 B of zeroed counters
(reset every step), stamps (if st != 0) at slots 19 head, 20 sampling, 21 verify, 22 draft head, 24 Markov.
Inputs/outputs (all per rank): xh [48][5120] bf16 final-normed target hidden; hw [32320 tiles packed][5120] bf16 head shard
(head v3 layout); logits [48][32320] f32; s0..s3 sampling records; sids [48] i32; dids [8][5] i32 previous drafts;
outtok [8][6], verify_outcome [3][8], anc [8]; dh [48][5120] bf16 draft hidden (rows req*5+k); dlog [48][32320] f32;
mw1 [129280][256], mw2 shard [32320][256] bf16; mids [8][5], memb [8][5][256]; mbest [40] i64 (= INT64_MIN each step)."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import layout as LY
from atom.models.deepseek_v41.mono.gfx1250.kernels import head as HF
from atom.models.deepseek_v41.mono.gfx1250.kernels import sample_common as SF
from atom.models.deepseek_v41.mono.gfx1250.kernels import sample as SPF
from atom.models.deepseek_v41.mono.gfx1250.kernels import markov as MPF
from atom.models.deepseek_v41.mono.gfx1250.kernels import draft_ctx as CX
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import handoff
from atom.mono.device.kernargs import kernarg_load

# Each tail segment's pointers. A segment that opens with a handoff (the head, Markov) reads its own where that
# handoff is about to wait, which covers their latency and holds them through that wait only. One that opens with no
# wait in front of it (the sampling, the draft head, the draft context KV's stages) takes them from the kernel's entry
# (``entry_ptrs``), one contiguous run of the table read in the fewest wide loads (``hx.table_group``): their latency
# there overlaps the entry's other loads, and they are held (spilled) to their use.
HEAD_PTRS = ('xh', 'hw', 'logits')
SAMPLE_PTRS = ('logits', 's0', 's1', 's2', 's3', 'sids', 'sparam', 'qlog', 'dids', 'prow', 'outtok', 'verify_outcome', 'anc',
               'qids')
DRAFT_HEAD_PTRS = ('dh', 'hw', 'dlog')
MARKOV_PTRS = ('dlog', 'anc', 'mw1', 'mw2', 'mids', 'memb', 'mbest', 'sparam', 'qlog', 'qids')
# The table's ABI (the host fills it in this order, 8 B a pointer): the entry-read runs first, each contiguous --
# SAMPLE_PTRS at bytes [0, 112), DRAFT_HEAD_PTRS at [112, 136) -- then the pointers only the per-segment reads take.
TPTRS = list(SAMPLE_PTRS + DRAFT_HEAD_PTRS + ('xh', 'mw1', 'mw2', 'mids', 'memb', 'mbest'))
# sparam [48][8] (32 B a row, host-filled a step; sample.SPW): invT, topp, seed, greedy | invTd, hasq, qsrc, seed_acc.
# T > 0 rows use the recipe's prob drafting + block verification (markov / sample; ATOM dspark_prob_sample
# PROB_DRAFT + BLOCK_VERIFY), greedy rows the argmax match. qlog [8][5][32320] f32: this rank's draft logits of the step
# (read by the next step's verification), qids [8][5] i32 the drafts it was kept for (both persistent across steps);
# prow [48][8] f32 scratch.
SOFF = 16 * 40960 * 16
SOFF2 = SOFF + 4 * 4 * 48 * SF.UNITS * 16
HEAD_LDS = 2 * HF.geom(2, 4)[3]      # LDS the head needs (launch smem >= this)


def i64(x):
    return fx.Int64(x)


def tptr(tp, name):
    """Pointer `name` of the table, read where it is traced (a volatile scalar load: not held from an earlier point)."""
    return kernarg_load(tp, TPTRS.index(name) * 8, True)


def seg_ptrs(tp, names):
    """Pointers `names` of the table, read here (``tptr``)."""
    return {k: tptr(tp, k) for k in names}


def entry_ptrs(tp, ctx, target, draft):
    """(plain python, at the kernel's entry) The pointers of the tail segments with no wait in front of them: the
    sampling's and the draft context KV stages' (``ctx``: its table, or None) if the launch runs ``target``, the draft
    head's if it runs ``draft``."""
    return dict(sample=hx.table_group(tp, TPTRS, SAMPLE_PTRS) if target else None,
                ctx=CX.ctx_ptrs(ctx) if target and ctx is not None else None,
                draft_head=hx.table_group(tp, TPTRS, DRAFT_HEAD_PTRS) if draft else None)


@ASTRewriter.transform
def _stamp(st, b, wv, k, on):
    if fx.const_expr(on):
        if hx.thread_id(wv) == 0:
            hx.gstore(st + i64(b) * (32 * 8) + i64(k * 8), hx.clock())


def _ctxp(ctx, wv, b, T):   # (plain python) the draft context KV's 4 stages, run inside the sampling's exchanges
    return None if ctx is None else CX.ctx_parts(ctx, wv, b, T, 65536)


@ASTRewriter.transform
def target(tp, wv, b, sm, st, tc, recv, rank, pre, stamps=True, head_d=4, T=None):
    """Each segment makes its own thread index (``hx.thread_id(wv)``): none is held from one segment into the next.
    ``pre``: ``entry_ptrs``'."""
    P = seg_ptrs(tp, HEAD_PTRS)
    t = hx.thread_id(wv)
    handoff(tc, t, False)   # LY.HEAD (offset 0)
    HF.head_once_r(P['xh'], P['hw'], P['logits'], t, t % 32, t // 32, sm, b, head_d, 2, 4)
    S = pre['sample']
    ctx = pre['ctx']
    handoff(tc + i64(LY.HEAD_DONE), hx.thread_id(wv), False)
    _stamp(st, b, wv, 19, stamps)
    # sampling + verification in one (outtok / verify_outcome / anc written by CTA 0 after its last handoff)
    SPF.sample_once_p(S['logits'], S['s0'], S['s1'], S['s2'], S['s3'], S['sids'], tc + i64(LY.SAMPLE), hx.thread_id(wv),
                      b, sm, HF.VR, [r + i64(SOFF) for r in recv], rank, 1, S['sparam'], S['qlog'], S['dids'],
                      S['prow'], S['outtok'], S['verify_outcome'], S['anc'], S['qids'], ctxp=_ctxp(ctx, wv, b, T))
    _stamp(st, b, wv, 20, stamps)
    handoff(tc + i64(LY.VERIFY_DONE), hx.thread_id(wv), False)
    _stamp(st, b, wv, 21, stamps)


@ASTRewriter.transform
def draft(tp, wv, b, sm, st, tc, recv, rank, pre, stamps=True, head_d=4):
    """Each segment makes its own thread index, as ``target``'s. ``pre``: ``entry_ptrs``'."""
    P = pre['draft_head']
    t = hx.thread_id(wv)
    HF.head_once_r(P['dh'], P['hw'], P['dlog'], t, t % 32, t // 32, sm, b, head_d, 2, 4)
    M = seg_ptrs(tp, MARKOV_PTRS)
    handoff(tc + i64(LY.DRAFT_HEAD_DONE), hx.thread_id(wv), False)
    _stamp(st, b, wv, 22, stamps)
    MPF.markov_once(M['dlog'], M['anc'], M['mw1'], M['mw2'], M['mids'], M['memb'], M['mbest'], tc + i64(LY.MARKOV),
                    [r + i64(SOFF2) for r in recv], rank, 101, hx.thread_id(wv), b, sm, M['sparam'], M['qlog'], M['qids'])
    _stamp(st, b, wv, 24, stamps)
