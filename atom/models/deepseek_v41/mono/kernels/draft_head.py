# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSpark draft head in one launch: the LM head's logits of every block
position, then the block sampled position by position with the Markov head,
the argmax taken over every rank's vocab shard by tagged pairs.

Per request b and block position j (``x_{-1}``: the request's anchor)::

    x_j = argmax_v ( bf16(x[b, j] . W[v]) + W1[x_{j-1}] . W2[v] )

``W`` this rank's vocab rows ``n`` (ids ``first .. first + n``, ``first``
rank x n: the vocab-parallel head's shard, row-major
[n, K] bf16: the target's LM head shard as loaded), ``W1`` / ``W2`` the whole
[V, r] bf16 Markov tables. The positions are sequential: each one's bias needs
the previous one's id, the argmax over every rank.

One stage, a task a CTA of ``blocks`` blocks of ``VT`` ids (a block 8 row
groups of 16, a wave each); every task resident, each waits on all of them:

0. ``from_state``: CTA t < rows makes row t of x from the backbone's last
   stage (``tail_row``: the owed post, the collapse and the final norm, each
   rounded as the original) and flags it; the other rows are awaited past
   each CTA's first weight loads. A column-sharded residual
   (``gather_cols``): each rank's CTA t collapses its own columns of row t
   and puts them to every rank's CG (``layer_pushes``: the last stage's K2
   put them already), then lands the whole row from there;
1. the dot, a block at a time: x [rows, K] (``x``, plain bf16, every
   request's positions) in LDS -- whole, or in ``kparts`` K slices landed in
   turn -- the wave's 16 W rows streamed over K in units of 128 elements
   (whole cache lines a load, through the wave's LDS tile), one bf16 MFMA a
   32-element step and 16-row chunk of x (A = the 16 ids, B = the rows: the same
   products and K order at any slicing); each logit rounded to bf16 into LDS
   [row][id of the task];
2. per position j: each request's ``W1[x_{j-1}]`` into LDS (task 0 also into
   ``embeds`` [rows][r], the confidence head's input); the biases of a
   wave's 16 ids, every request at once: a bf16 MFMA a 32-wide Markov K step
   (A = the ids' ``W2`` rows, from LDS or L2; B = the requests' W1 rows), val
   = base + bias; the task's best (largest val, then lowest id: a total
   order) to its rank, CTA b of every rank reduces request b's and puts the
   rank's best to every rank, and every CTA of every rank reduces the ranks'
   bests alike, so all pick the same id; after the last position task 0
   writes every row's to ``ids`` [rows] (int32, as the anchors).

Numerics: the original path (``dspark_markov_argmax_tp``) sums the same exact
bf16 products in another fp32 order and its base logits come from another
GEMM's order: ids agree except where two candidates are within that rounding.

``race``: the lossless race draft (``spec_sampling.draft.race_sample``) in
the same launch. A request's ``s = val / T`` (``val`` as above; T its
temperature, ``s = val`` where T <= ``greedy_eps``) is stored to the race's
dense q store (``sstore``, row ``qbase[b] + j``, this rank's shard), and each
id raced by its key ``s log2(e) - log2(E)`` (``race_key``: E an exponential
variable of the id's Philox word at the draft's noise counter; ``s`` itself
for a greedy request), the argmax of which is a draw from softmax(s). The
pairs the argmax hands on become records (``REC`` words: the key, the id,
``s`` there, and the shard's max s and sum exp(s - max)), so every rank also
takes the row's ``lse`` and ``q(x) = exp(s_x - lse)``: after the last
position CTA r writes row r's one-entry q row, its lse and its raced mark
(``race_rows``), as ``race_sample._publish`` does. Given the same ``s`` the ids are
``race_sample``'s bit for bit (``race_sample._race_noise``).
"""

from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN
from atom.models.deepseek_v41.mono.kernels.mhc_cols import (
    collapsed,
    seam_mixes,
    settled8,
)
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    HEAD_REC,
    HEAD_TAG,
    PeerKey,
    WriterGroup,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.mono.device.ops import (
    CM_DEV,
    LOG2E,
    bf2_f32,
    bf16_words,
    butterfly,
    div_rn,
    hw_exp2,
    hw_log2,
    i64_words,
    kernel_symbol,
    launcher,
    ld_i32,
    mfma_bf16,
    rsrc,
    traced,
    uniform,
    words4,
    xshfl,
)
from atom.mono.device.race import exp_var, philox4x32
from atom.mono.device.ranks import group_view
from atom.mono.device.select import u32_lt
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, preg, publish
from atom.mono.lm_head import argmax as va
from atom.mono.lm_head.dot import (
    KSTEP,
    LDS_BYTES,
    RG,
    UNIT,
    VT,
    dot_layout,
    dots,
    lds_quad,
    row_rstd,
    stage_words,
)
from atom.mono.plan.build_key import key_tuple, parallel_tag
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.trace import enter_stage
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)

# ``confidence``'s arguments ``cw`` / ``conf``: the confidence head's weight
# [hidden + r] (bf16, no bias) and [rows] its fp32 output. Else 0.
# ``from_state``'s ``res`` .. ``hidden``: the last stage's residual [rows, HC,
# K] (before its owed post), its FFN output [rows, K] (bf16), the post [rows,
# HC], comb [rows, HC, HC] and next pre [rows, HC] mixes (fp32), the final
# norm's weight [K] (bf16), and [rows, K] the collapsed rows out (bf16); x is
# then where the normed rows land (device scope). Else 0.
# ``race``'s arguments (else 0): ``temps`` [requests] fp32 the requests'
# temperatures, ``seed`` [1] int32 the step's noise seed, ``qbase``
# [requests] int32 each request's first q row (< 0: none), ``qids`` /
# ``qprobs`` [q rows, ``qstride``] int32 / fp32 and ``qmeta`` [q rows, 2]
# int32 the draft's sparse q store, ``lse`` [q rows] fp32 and ``raced`` [q
# rows] int32 the race store's, ``sstore`` [q rows, vocab] fp32 this rank's
# shard of s, ``nstride`` a position's noise counter stride
# (``race_sample``'s ``position_stride``)
ABI = KernelAbi(
    (
        "x", "w", "w1", "w2", "anchor", "ids", "embeds", "res", "sub", "post",
        "comb", "pre", "norm_w", "hidden", "cw", "conf", "temps", "seed",
        "qbase", "qids", "qprobs", "qmeta", "lse", "raced", "sstore",
        "nstride", "qstride", "sym", "peers", "rank", "tl",
    )
)  # fmt: skip
RACE_ARGS = (
    "temps",
    "seed",
    "qbase",
    "qids",
    "qprobs",
    "qmeta",
    "lse",
    "raced",
    "sstore",
    "nstride",
    "qstride",
)
# a race record's words (``race``): the key, the id, s at the id, the max s,
# the sum exp(s - max), a pad (three 16-byte pair puts)
REC = HEAD_REC
# LDS words a request's race factors (``race_info``): 1 / T, T, its first q
# row, greedy
RACE_INFO = 4
LN2 = 0.6931471805599453
# ``timeline`` stamps: the start, the tail rows (``from_state``), the dot, the
# W2 rows, then per position its W1 rows, its bias and waves' bests, its push,
# its pick
TL_HEAD = ("tail", "dot", "w2")
TL_POSITION = ("w1", "bias", "push", "reduce", "pick")


def tl_points(positions: int) -> int:
    return 1 + len(TL_HEAD) + positions * len(TL_POSITION)


@dataclass(frozen=True)
class DraftHeadBuild:
    requests: int
    positions: int
    # this rank's vocab rows (a multiple of RG), the hidden width, the Markov rank
    vocab: int
    hidden: int
    rank_r: int
    tp: int = 4
    # weight K steps in flight a wave (whole ``UNIT``s)
    prefetch: int = 16
    # x from the backbone's last stage (``tail_row``: its owed post settled,
    # the streams collapsed, the final RMSNorm with epsilon ``eps``), not given
    from_state: bool = False
    # ``from_state`` of a column-sharded residual (``StepPlan.shard``): a
    # row's columns each settled and collapsed by its owner and gathered
    # through every rank's CG (``push_own_quad``, ``gathered_row``)
    gather_cols: bool = False
    # ``gather_cols`` with every rank's columns pushed by the last stage's K2
    # (``LayerPostBuild.collapse_out``): the tail only lands them
    layer_pushes: bool = False
    eps: float = 0.0
    # the confidence head after the last position (``confidence_row``):
    # sigmoid(cw . [hidden ; embeds]) a row, from ``from_state``'s rows
    confidence: bool = False
    timeline: bool = field(default=False, metadata={"sym": "tl"})
    # the deployment's MoE ranks under DP attention (``PeerKey.of``): the peer
    # layout's, every rank's rows
    ep: int = 1
    moe_tp: int = 1
    # the lossless race draft (module docstring): a request of temperature T
    # > ``greedy_eps`` races softmax(val / T), its s and q rows stored
    race: bool = False
    greedy_eps: float = 0.0

    @property
    def rec(self) -> int:
        """LDS / mailbox words a wave's or task's best: a (key, id) pair, a
        race record (``REC``)."""
        return REC if self.race else 2

    @property
    def peer(self) -> PeerKey:
        """The step's peer layout (``peer_layout``)."""
        return PeerKey.of(self.rows, self.tp, self.ep, self.moe_tp)

    def refusal(self) -> str | None:
        """Why the launch is not built for this key (None: it is)."""
        if self.vocab % RG or self.hidden % (KSTEP * UNIT):
            return "vocab rows a row group, hidden whole weight units"
        if self.prefetch % UNIT or self.rank_r % KSTEP:
            return "prefetch whole units, the Markov rank whole K steps"
        if self.requests > RG:
            return "a request a column of the bias MFMA"
        if self.tp & (self.tp - 1):
            return "a request's ranks: xor lanes"
        if self.requests * self.rank_r // 8 > THREADS:
            return "a W1 load a thread"
        if self.lds_words * 4 > LDS_BYTES:
            return "no K slicing fits the LDS"
        if self.from_state and (self.hidden % 8 or self.rows > self.tasks):
            return "a tail_row thread 8 columns a round, a tail row a CTA"
        if self.confidence and not self.from_state:
            return "a row's hidden on its CTA"
        if self.gather_cols and (
            not self.from_state or self.hidden != HIDDEN or self.peer.dp_attention
        ):
            return "gathered columns: the tail's, the model's width, CG's ranks"
        if self.layer_pushes and not self.gather_cols:
            return "the last stage's pushes are gathered columns"
        if self.race and self.tasks > THREADS:
            return "race: a task's record a thread of the rank reduce"
        return None

    @property
    def rows(self) -> int:
        return self.requests * self.positions

    @property
    def tail_rounds(self) -> int:
        """``tail_row``'s rounds of 8 columns a thread."""
        return -(-self.hidden // (8 * THREADS))

    @property
    def own_quads(self) -> int:
        """``gather_cols``: a row's 8-column quads this rank owns."""
        return self.hidden // (8 * self.tp)

    @property
    def own_rounds(self) -> int:
        """``push_own_quad``'s rounds of a quad a thread."""
        return -(-self.own_quads // THREADS)

    @property
    def blocks(self) -> int:
        """VT-id blocks a task: the fewest that keep a task a CTA."""
        return -(-self.vocab // (VT * BLOCKS))

    @property
    def tasks(self) -> int:
        return -(-self.vocab // (VT * self.blocks))

    @property
    def chunks(self) -> int:
        return -(-self.rows // RG)

    @property
    def _layout(self) -> tuple:
        """The dot's (fused, w2_lds, kparts) in the LDS (``dot.dot_layout``):
        the W2 rows in LDS where some K slicing fits them."""
        return dot_layout(
            self.steps, self.blocks, self.chunks, self._words, options=(True, False)
        )

    @property
    def fused(self) -> int:
        """Blocks a pass of the dot takes (``dot.dot_layout``)."""
        return self._layout[0]

    @property
    def steps(self) -> int:
        return self.hidden // KSTEP

    @property
    def w2_lds(self) -> bool:
        """The task's W2 rows held in LDS over x once the dot is done (where
        some K slicing fits them, ``dot.dot_layout``); else read from L2 at
        every position."""
        return self._layout[1]

    @property
    def kparts(self) -> int:
        """K slices x lands in (``dot.dot_layout``)."""
        return self._layout[2]

    @property
    def w2pitch(self) -> int:
        """LDS words a W2 row (+4: bank spread)."""
        return self.rw + 4

    @property
    def psteps(self) -> int:
        return self.steps // self.kparts

    @property
    def pitch(self) -> int:
        """LDS words a row of x's slice (+4: the 16 rows of an operand load on
        distinct banks)."""
        return self.psteps * KSTEP // 2 + 4

    @property
    def rw(self) -> int:
        """32-bit words a Markov table row."""
        return self.rank_r // 2

    # LDS words: x's slice (the W2 rows over it, ``w2_lds``); the base
    # logits [row][id of the task]; each request's W1 row; the waves' (key,
    # id) a request (``race``: records); each request's x_{j-1}; every row's
    # id; ``race``: each request's race factors; the staging tiles, one a
    # fused block
    def _words(self, kp, fused, w2_lds) -> int:
        x = self.rows * (self.steps // kp * KSTEP // 2 + 4)
        if w2_lds:
            x = max(x, self.blocks * VT * (self.rw + 4))
        tail = -(-(x + self.rows * VT * self.blocks + self._tail) // 4) * 4
        return tail + stage_words(fused)

    @property
    def _tail(self) -> int:
        info = RACE_INFO if self.race else 0
        return self.requests * (self.rw + WAVES * self.rec + 1 + info) + self.rows

    @property
    def a_base(self) -> int:
        w2 = self.blocks * VT * self.w2pitch if self.w2_lds else 0
        return max(self.rows * self.pitch, w2)

    @property
    def a_w1(self) -> int:
        return self.a_base + self.rows * VT * self.blocks

    @property
    def a_red(self) -> int:
        return self.a_w1 + self.requests * self.rw

    @property
    def a_prev(self) -> int:
        return self.a_red + self.requests * WAVES * self.rec

    @property
    def a_ids(self) -> int:
        """Every row's picked id, written out at the end (``ids_out``)."""
        return self.a_prev + self.requests

    @property
    def a_info(self) -> int:
        """``race``: each request's race factors (``race_info``)."""
        return self.a_ids + self.rows

    @property
    def a_stage(self) -> int:
        """Each wave's staging tiles of a weight unit (``stage_unit``), one a
        fused block, 16 B aligned, past everything else."""
        return self.lds_words - stage_words(self.fused)

    @property
    def x_in_launch(self) -> bool:
        """x made by this launch (``tail_row``): ``lm_head.dot`` reads it after
        the rows' flags, at device scope."""
        return self.from_state

    @property
    def lds_words(self) -> int:
        return self._words(self.kparts, self.fused, self.w2_lds)


# ---------------------------------------------------------------- the tail
@traced
def tail_row(c, t):
    """``from_state``: row t of the backbone's last stage -> its owed post
    settled and the streams collapsed (``mhc_cols``, to ``hidden``) and the
    final RMSNorm (bf16((h rstd) w), to x at device scope), then the row's
    flag. A thread 8 columns a round (``cols``); ``gather_cols``: each
    column collapsed by its owner rank (``push_own_quad``; ``layer_pushes``:
    by the last stage's K2) and gathered (``gathered_row``)."""
    enter_stage("dh.tail")
    p, tid = c["key"], c["tid"]
    cols = [tid * 8 + 8 * THREADS * k for k in range(p.tail_rounds)]
    lives = [col < p.hidden for col in cols]
    cols = [fx.min(col, fx.Int32(p.hidden - 8)) for col in cols]
    if const_expr(p.gather_cols and not p.layer_pushes):
        for k in range_constexpr(p.own_rounds):
            push_own_quad(c, t, tid + THREADS * k)
    hss = gathered_row(c, t, cols) if p.gather_cols else collapsed_row(c, t, cols)
    rstd = row_rstd(c, hss, lives)
    for k in range_constexpr(p.tail_rounds):
        tail_out(c, t, cols[k], lives[k], hss[k], rstd)
    publish(c["mb"].put, c["hxr"], t, 1, tid == 0)


def collapsed_row(c, t, cols):
    """Row t's columns ``cols`` (8 each): the owed post settled, the streams
    collapsed (``mhc_cols``), f32 each bf16-rounded."""
    p, a = c["key"], c["args"]
    mix = seam_mixes(a["post"], a["comb"], a["pre"], t)
    return [
        collapsed(settled8(a["res"], a["sub"], p.hidden, t, col, mix), mix)
        for col in cols
    ]


@traced
def push_own_quad(c, t, q):
    """``gather_cols``: row t's own quad q (``own_quads``) collapsed
    (``collapsed_row``) and put to every rank's CG, plane 0 (``cg_pair``)."""
    p = c["key"]
    if q < p.own_quads:
        col = c["rank"] * (p.hidden // p.tp) + 8 * q
        w = bf16_words(collapsed_row(c, t, [col])[0])
        at = cg.cg_pair(t, 0, col)
        for dst in c["cg_fan"]:
            c["mb"].put_words(dst, at, [w[0], w[1]])
            c["mb"].put_words(dst, at + 2, [w[2], w[3]])


def gathered_row(c, t, cols):
    """``gather_cols``: row t's collapsed columns ``cols`` (8 each) from their
    owners' pushes into this rank's CG, one batched poll; f32 as
    ``collapsed_row`` made them."""
    specs = []
    for col in cols:
        at = cg.cg_pair(t, 0, col)
        specs += [(c["cg"], at, 2), (c["cg"], at + 2, 2)]
    got = c["mb"].poll(specs)
    out = []
    for k in range(len(cols)):
        lo, hi = got[2 * k], got[2 * k + 1]
        words = [lo[0], lo[1], hi[0], hi[1]]
        out.append([bf2_f32(words[e // 2])[e % 2] for e in range(8)])
    return out


@traced
def tail_out(c, t, col, live, hs, rstd):
    """Row t's columns col .. + 7: collapsed to ``hidden``, normed to x."""
    if live:
        nw = words4(c["args"]["norm_w"], col // 2)
        ys = [(hs[k] * rstd) * bf2_f32(nw[k // 2])[k % 2] for k in range(8)]
        at = (t * c["key"].hidden + col) // 2
        bo.buffer_store(bf16_words(hs), rsrc(c["args"]["hidden"]), at)
        x = rsrc(c["args"]["x"])
        bo.buffer_store(bf16_words(ys), x, at, cache_modifier=CM_DEV)


@traced
def tail(c):
    """``from_state``: CTA t < rows its row t (``tail_row``)."""
    if c["t"] < c["key"].rows:
        tail_row(c, c["t"])


# ---------------------------------------------------------------- the dot
@traced
def base_put(c, blk, ch, vals):
    """``lm_head.dot``'s logits of a chunk into LDS [row][id of the task]."""
    p, lane = c["key"], c["lane"]
    row = lane % 16 + RG * ch
    if row < p.rows:
        at = (
            p.a_base + row * (VT * p.blocks) + blk * VT + c["wave"] * RG
            + (lane // 16) * 4
        )  # fmt: skip
        for e in range_constexpr(4):
            fx.ptr_store(vals[e], c["ldsf"] + (at + e))


# ---------------------------------------------------------------- positions
@traced
def anchors(c):
    """Each request's anchor (int32) into LDS ``a_prev``, four a 16-byte load
    (the words past the buffer: 0, not stored)."""
    p, tid = c["key"], c["tid"]
    if tid < -(-p.requests // 4):
        a = fx.Vector(
            bo.buffer_load(
                rsrc(c["args"]["anchor"], p.requests * 4), tid * 4, vec_width=4,
                dtype=T.i32,
            )
        )  # fmt: skip
        for e in range_constexpr(4):
            put_live(
                c["lds"] + (p.a_prev + 4 * tid + e), a[e], 4 * tid + e < p.requests
            )


@traced
def put_live(ptr, v, live):
    if live:
        fx.ptr_store(v, ptr)


@traced
def w1_rows(c, j):
    """Every request's ``W1[x_{j-1}]`` (its x_{j-1} from LDS ``a_prev``) into
    its LDS row, one 16-byte load a thread, every request's in one round
    trip; task 0 also into ``embeds`` at row (b, j)."""
    p, tid = c["key"], c["tid"]
    per = p.rw // 4
    if tid < p.requests * per:
        b, k = tid // per, tid % per
        xp = fx.Int32(fx.ptr_load(c["lds"] + (p.a_prev + b)))
        got = fx.Vector(
            bo.buffer_load(
                rsrc(c["args"]["w1"]), xp * p.rw + k * 4, vec_width=4, dtype=T.i32
            )
        )
        fx.ptr_store(got.bitcast(fx.Float32), c["ldsf"] + (p.a_w1 + b * p.rw + k * 4))
        if c["t"] == 0:
            # device scope: the confidence stage reads it on every CTA
            row = b * p.positions + j
            bo.buffer_store(
                got, rsrc(c["args"]["embeds"]), row * p.rw + k * 4,
                cache_modifier=CM_DEV,
            )  # fmt: skip


def w2_quads(c, blk):
    """Lane ``lane``'s 16 B of each Markov K step of ``W2`` row ``lane % 16``
    of its wave's row group in block ``blk`` (the MFMA's A): from LDS
    (``w2_lds``), else from L2 (a row past ``vocab``: the last one)."""
    p, lane = c["key"], c["lane"]
    v = blk * VT + c["wave"] * RG + lane % 16
    kq = (lane // 16) * 4
    steps = range(0, p.rw, KSTEP // 2)
    if const_expr(p.w2_lds):
        return [lds_quad(c, v * p.w2pitch + s + kq) for s in steps]
    lid = fx.min(c["t"] * (p.blocks * VT) + v, fx.Int32(p.vocab - 1))
    at = (c["first"] + lid) * p.rw + kq
    return [
        fx.Vector(bo.buffer_load(c["r_w2"], at + s, vec_width=4, dtype=T.i32))
        for s in steps
    ]


@traced
def w2_tile(c):
    """``w2_lds``: the task's W2 rows (a row past ``vocab``: the last one)
    into LDS over x, 16 B a load, every load of a round issued before its
    stores."""
    p, tid = c["key"], c["tid"]
    per = p.rw // 4
    total = p.blocks * VT * per
    for k0 in range_constexpr(0, -(-total // THREADS), 8):
        got = []
        for k in range_constexpr(k0, min(k0 + 8, -(-total // THREADS))):
            i = fx.min(fx.Int32(k * THREADS) + tid, fx.Int32(total - 1))
            v, w4 = i // per, i % per
            lid = c["t"] * (p.blocks * VT) + v
            gid = c["first"] + fx.min(lid, fx.Int32(p.vocab - 1))
            load = bo.buffer_load(
                c["r_w2"], gid * p.rw + w4 * 4, vec_width=4, dtype=T.i32
            )
            got.append((v, w4, fx.Vector(load)))
        for v, w4, g in got:
            fx.ptr_store(g, c["lds"] + (v * p.w2pitch + w4 * 4))


def bias(c, w2):
    """The block's biases ``W1[x_{j-1}] . W2[id]``: one bf16 MFMA a Markov K
    step (A = the row group's W2 rows, B = the requests' W1 rows, a column a
    request), lane ``lane``'s ids 4 (lane // 16) .. + 3 of request lane % 16."""
    p, lane = c["key"], c["lane"]
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    w1 = p.a_w1 + b * p.rw + (lane // 16) * 4
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for k in range_constexpr(len(w2)):
        bq = lds_quad(c, w1 + k * (KSTEP // 2))
        acc = mfma_bf16(w2[k].bitcast(fx.BFloat16), bq.bitcast(fx.BFloat16), acc)
    return acc


@traced
def wave_bests(c, kk, ii):
    """Lane b < requests: request b's wave best into LDS ``a_red``."""
    if c["lane"] < c["key"].requests:
        at = c["key"].a_red + (c["lane"] * WAVES + c["wave"]) * 2
        fx.ptr_store(kk, c["lds"] + at)
        fx.ptr_store(ii, c["lds"] + (at + 1))


@traced
def task_push(c, j):
    """Thread b < requests: request b's task best of position j into this
    rank's MTOP (row (b, j), task t)."""
    enter_stage("dh.task_push")
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        kb, ib = va.red_waves(c, p.a_red + tid * WAVES * 2)
        va.task_push(c, tid * p.positions + j, c["t"], p.tasks, kb, ib)


@traced
def rank_reduce(c, j):
    """CTA b < requests: request b's task bests of position j on this rank
    -> the rank's best, to every rank's MRANK (this rank, row (b, j)); its
    waves' bests in ``a_red``, once every request's was read (``task_push``)."""
    enter_stage("dh.rank_reduce")
    p = c["key"]
    if c["t"] < p.requests:
        row = c["t"] * p.positions + j
        va.rank_reduce(c, row, p.tasks, p.rows, p.a_red)


@traced
def pick(c, j):
    """Every rank's best of each request (MRANK, lane b tp + src) -> each
    request's x_j into LDS (``a_prev``, and its row of ``a_ids``): the same
    on every CTA of every rank."""
    enter_stage("dh.pick")
    p = c["key"]
    b, ii, lead = va.pick(c, p.requests, p.tp, p.rows, lambda b: b * p.positions + j)
    if lead:
        fx.ptr_store(ii, c["lds"] + (p.a_prev + b))
        fx.ptr_store(ii, c["lds"] + (p.a_ids + b * p.positions + j))


@traced
def position(c, j):
    """Position j of every request given its x_{j-1} (LDS ``a_prev``) -> its
    x_j there (module docstring, 2.)."""
    p = c["key"]
    k0 = 1 + len(TL_HEAD) + j * len(TL_POSITION)
    w1_rows(c, j)
    gpu.barrier()
    c["stamp"](k0)
    lane = c["lane"]
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    live = lane % 16 < p.requests
    kk, ii = None, None
    for blk in range_constexpr(p.blocks):
        acc = bias(c, w2_quads(c, blk))
        v0 = blk * VT + c["wave"] * RG + (lane // 16) * 4
        row = b * p.positions + j
        base = lds_quad(c, p.a_base + row * (VT * p.blocks) + v0).bitcast(fx.Float32)
        for e in range_constexpr(4):
            lid = c["t"] * (p.blocks * VT) + v0 + e
            ok = live & (lid < p.vocab)
            ke = ok.select(va.value_key(base[e] + acc[e]), fx.Int32(0))
            ie = ok.select(lid + c["first"], fx.Int32(va.INT_MAX))
            if const_expr(kk is None):
                kk, ii = ke, ie
            else:
                kk, ii = va.take(kk, ii, ke, ie)
    # the lanes of a request: xor 16, 32
    for off in (16, 32):
        kk, ii = va.take(kk, ii, xshfl(kk, off), xshfl(ii, off))
    wave_bests(c, kk, ii)
    if const_expr(p.confidence):
        # task 0's ``embeds`` stores drained before its bests are pushed: the
        # confidence stage on every CTA reads them once the picks are in
        # (``publish``: a barrier does not wait for them)
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    c["stamp"](k0 + 1)
    # the argmax in two hops: the tasks' bests to their rank, a rank's best
    # (one CTA a request) to every rank
    task_push(c, j)
    c["stamp"](k0 + 2)
    rank_reduce(c, j)
    c["stamp"](k0 + 3)
    pick(c, j)
    gpu.barrier()
    c["stamp"](k0 + 4)


@traced
def positions(c):
    """The positions in a loop (a position's registers not live into the
    next)."""
    for j in range(c["key"].positions):
        if const_expr(c["key"].race):
            race_position(c, j)
        else:
            position(c, j)


# ---------------------------------------------------------------- the race
def race_key(s, counter, seed):
    """The race key of an id of score ``s`` (fp32) at its noise ``counter``
    (Int64; ``race_sample``'s ``noise_offset + row V + id``): s log2(e) -
    log2(E), E = ``exp_var`` of the first word of Philox4x32-10 at the
    counter's two words under the sign-extended ``seed``
    (``race_sample._race_noise``)."""
    lo, hi = i64_words(counter)
    word, _ = philox4x32(lo, hi, seed, seed >> 31)
    return fmath.fma(
        fx.Float32(s), fx.Float32(LOG2E), fx.Float32(-hw_log2(exp_var(word)))
    )


def take_s(ka, ia, sa, kb, ib, sb):
    """``argmax.take`` of two (key, id), the winner's s along."""
    b = u32_lt(ka, kb) | ((ka == kb) & (ib < ia))
    return b.select(kb, ka), b.select(ib, ia), b.select(sb, sa)


def lse_merge(ma, za, mb, zb):
    """Two (max s, sum exp(s - max)) as one; (-inf, 0) the empty one.
    Symmetric bit for bit (max, products, one sum): any butterfly's lanes
    agree."""
    m = fx.max(ma, mb)
    ninf = fx.Float32(float("-inf"))
    ea = (ma > ninf).select(za * hw_exp2((ma - m) * fx.Float32(LOG2E)), fx.Float32(0.0))
    eb = (mb > ninf).select(zb * hw_exp2((mb - m) * fx.Float32(LOG2E)), fx.Float32(0.0))
    return m, fx.Float32(ea) + fx.Float32(eb)


def rec_merge(a, b):
    """Two race records (key, id, s, m, z) as one."""
    k, i, s = take_s(a[0], a[1], a[2], b[0], b[1], b[2])
    m, z = lse_merge(a[3], a[4], b[3], b[4])
    return [k, i, s, m, z]


def rec_xshfl(r, off):
    return [xshfl(v, off) for v in r]


def rec_words(r):
    """A record's mailbox words: three pairs of pairs (``REC``)."""
    f = lambda v: fx.Float32(v).bitcast(fx.Int32)
    return [[r[0], r[1]], [f(r[2]), f(r[3])], [f(r[4]), fx.Int32(0)]]


def rec_of(got):
    """A record from its polled pairs (``rec_words``)."""
    f = lambda w: fx.Int32(w).bitcast(fx.Float32)
    return [
        fx.Int32(got[0][0]),
        fx.Int32(got[0][1]),
        f(got[1][0]),
        f(got[1][1]),
        f(got[2][0]),
    ]


def rec_put(c, a, at, r):
    for k, words in enumerate(rec_words(r)):
        c["mb"].put_words(a, at + 2 * k, words)


def rec_specs(a, at, live=None):
    return [(a, at + 2 * k, 2) + (() if live is None else (live,)) for k in range(3)]


def lds_rec(c, at):
    """A record from LDS words ``at`` .. + 4."""
    lds, ldsf = c["lds"], c["ldsf"]
    return [
        fx.Int32(fx.ptr_load(lds + at)),
        fx.Int32(fx.ptr_load(lds + (at + 1))),
        fx.ptr_load(ldsf + (at + 2)),
        fx.ptr_load(ldsf + (at + 3)),
        fx.ptr_load(ldsf + (at + 4)),
    ]


def lds_rec_put(c, at, r):
    fx.ptr_store(r[0], c["lds"] + at)
    fx.ptr_store(r[1], c["lds"] + (at + 1))
    for k in range_constexpr(2, 5):
        fx.ptr_store(fx.Float32(r[k]), c["ldsf"] + (at + k))


def red_wave_recs(c, at):
    """The waves' records at LDS ``at`` + w ``REC``, reduced in wave order."""
    r = lds_rec(c, at)
    for w in range_constexpr(1, WAVES):
        r = rec_merge(r, lds_rec(c, at + REC * w))
    return r


@traced
def race_info(c):
    """``race``: thread b < requests request b's race factors into LDS
    ``a_info`` (1 / T, T, its first q row, greedy: T <= ``greedy_eps``)."""
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        a = c["args"]
        t = fx.Float32(bo.buffer_load(rsrc(a["temps"]), tid, vec_width=1, dtype=T.f32))
        greedy = t <= fx.Float32(p.greedy_eps)
        at = p.a_info + tid * RACE_INFO
        fx.ptr_store(fx.Float32(1.0) / t, c["ldsf"] + at)
        fx.ptr_store(t, c["ldsf"] + (at + 1))
        fx.ptr_store(ld_i32(a["qbase"], tid), c["lds"] + (at + 2))
        fx.ptr_store(greedy.select(fx.Int32(1), fx.Int32(0)), c["lds"] + (at + 3))


def info_of(c, b):
    """Request b's race factors (``race_info``): (1 / T, T, first q row,
    greedy)."""
    at = c["key"].a_info + b * RACE_INFO
    return (
        fx.ptr_load(c["ldsf"] + at),
        fx.ptr_load(c["ldsf"] + (at + 1)),
        fx.Int32(fx.ptr_load(c["lds"] + (at + 2))),
        fx.Int32(fx.ptr_load(c["lds"] + (at + 3))) != fx.Int32(0),
    )


@traced
def s_put(c, at, ss):
    """A lane's 4 s values to the race store (word ``at``)."""
    word = fx.Vector.from_elements([fx.Float32(v) for v in ss], fx.Float32)
    bo.buffer_store(word, c["r_s"], at)


@traced
def race_position(c, j):
    """``race``: position j of every request given its x_{j-1} (LDS
    ``a_prev``) -> its x_j there, its s stored, its q row written (module
    docstring)."""
    p = c["key"]
    k0 = 1 + len(TL_HEAD) + j * len(TL_POSITION)
    w1_rows(c, j)
    gpu.barrier()
    c["stamp"](k0)
    lane = c["lane"]
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    live = lane % 16 < p.requests
    rt, t, qb, greedy = info_of(c, b)
    stores = live & (qb >= fx.Int32(0))
    row = b * p.positions + j
    # the noise counter of id 0 of this request and position
    counter0 = fx.Int64(j) * c["nstride"] + fx.Int64(b) * fx.Int64(p.vocab * p.tp)
    ninf = fx.Float32(float("-inf"))
    best, ss_all, oks = None, [], []
    for blk in range_constexpr(p.blocks):
        acc = bias(c, w2_quads(c, blk))
        v0 = blk * VT + c["wave"] * RG + (lane // 16) * 4
        base = lds_quad(c, p.a_base + row * (VT * p.blocks) + v0).bitcast(fx.Float32)
        lid0 = c["t"] * (p.blocks * VT) + v0
        ss = []
        for e in range_constexpr(4):
            val = base[e] + acc[e]
            ss.append(greedy.select(val, div_rn(val, t, rt)))
        if stores & (lid0 < p.vocab):
            s_put(c, (qb + j) * p.vocab + lid0, ss)
        for e in range_constexpr(4):
            lid = lid0 + e
            ok = live & (lid < p.vocab)
            gid = lid + c["first"]
            key = greedy.select(
                ss[e], race_key(ss[e], counter0 + fx.Int64(gid), c["seed"])
            )
            ke = ok.select(va.value_key(key), fx.Int32(0))
            ie = ok.select(gid, fx.Int32(va.INT_MAX))
            if const_expr(best is None):
                best = (ke, ie, ss[e])
            else:
                best = take_s(*best, ke, ie, ss[e])
            oks.append(ok)
        ss_all += ss
    # the lane's (max s, sum exp(s - max)) over its ids
    m = ninf
    for s, ok in zip(ss_all, oks):
        m = ok.select(fx.max(m, s), m)
    z = fx.Float32(0.0)
    for s, ok in zip(ss_all, oks):
        z = z + ok.select(hw_exp2((s - m) * fx.Float32(LOG2E)), fx.Float32(0.0))
    r = [*best, m, z]
    # the lanes of a request: xor 16, 32
    for off in (16, 32):
        r = rec_merge(r, rec_xshfl(r, off))
    if lane < p.requests:
        lds_rec_put(c, p.a_red + (lane * WAVES + c["wave"]) * REC, r)
    if const_expr(p.confidence):
        # as ``position``: task 0's ``embeds`` stores drained before its pushes
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    c["stamp"](k0 + 1)
    race_task_push(c, j)
    c["stamp"](k0 + 2)
    race_rank_reduce(c, j)
    c["stamp"](k0 + 3)
    race_pick(c, j)
    gpu.barrier()
    c["stamp"](k0 + 4)


@traced
def race_task_push(c, j):
    """Thread b < requests: request b's task record of position j into this
    rank's MTOP (row (b, j), task t; ``REC`` pairs a record): its (key, id)
    pair first -- the next position waits on it alone -- then s at the id
    and the (max s, sum exp) the launch's end reads (``race_rows``)."""
    enter_stage("dh.task_push")
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        at = p.a_red + tid * WAVES * REC
        recs = [lds_rec(c, at + REC * w) for w in range(WAVES)]
        k, i, s = recs[0][:3]
        for r in recs[1:]:
            k, i, s = take_s(k, i, s, r[0], r[1], r[2])
        pair = ((tid * p.positions + j) * p.tasks + c["t"]) * REC
        c["mb"].put_words(c["mtop"], pair, [k, i])
        m, z = recs[0][3], recs[0][4]
        for r in recs[1:]:
            m, z = lse_merge(m, z, r[3], r[4])
        words = rec_words([k, i, s, m, z])
        c["mb"].put_words(c["mtop"], pair + 2, words[1])
        c["mb"].put_words(c["mtop"], pair + 4, words[2])


@traced
def race_rank_reduce(c, j):
    """CTA b < requests: request b's task (key, id) pairs of position j on
    this rank -> the rank's, to every rank's MRANK (this rank, row (b, j),
    the record's first pair; its rest at the launch's end, ``race_rows``)."""
    enter_stage("dh.rank_reduce")
    p, tid = c["key"], c["tid"]
    if c["t"] < p.requests:
        row = c["t"] * p.positions + j
        fan = [dst.read_base() for dst in c["mrank_fan"]]
        task = fx.min(tid, fx.Int32(p.tasks - 1))
        got = c["mb"].poll([(c["mtop"], (row * p.tasks + task) * REC, 2)])
        kk, ii = va.lane_best(got[0][0], got[0][1])
        gpu.barrier()  # the area's earlier readers past it
        if c["lane"] == 0:
            fx.ptr_store(kk, c["lds"] + (p.a_red + c["wave"] * 2))
            fx.ptr_store(ii, c["lds"] + (p.a_red + c["wave"] * 2 + 1))
        gpu.barrier()
        if tid == 0:
            kb, ib = va.red_waves(c, p.a_red)
            at = (c["rank"] * p.rows + row) * REC
            for dst in fan:
                c["mb"].put_words(dst, at, [kb, ib])


@traced
def race_pick(c, j):
    """Every rank's (key, id) of each request (MRANK, lane b tp + src) ->
    each request's x_j into LDS (``a_prev``, ``a_ids``), the same on every
    CTA of every rank."""
    enter_stage("dh.pick")
    p, tid = c["key"], c["tid"]
    n, tp = p.requests, p.tp
    i = fx.min(tid, fx.Int32(n * tp - 1))
    b = i // tp
    row = b * p.positions + j
    got = c["mb"].poll([(c["mrank"], ((i % tp) * p.rows + row) * REC, 2)])
    kk, ii = got[0][0], got[0][1]
    for k in range_constexpr(tp.bit_length() - 1):
        kk, ii = va.take(kk, ii, xshfl(kk, 1 << k), xshfl(ii, 1 << k))
    if (tid < n * tp) & (tid % tp == 0):
        fx.ptr_store(ii, c["lds"] + (p.a_prev + b))
        fx.ptr_store(ii, c["lds"] + (p.a_ids + row))


@traced
def race_rows(c):
    """``race``, past the last position: CTA r < rows its row r's whole
    records -- this rank's from its tasks' (MTOP) to every rank's MRANK (the
    rank record's rest: s at its id, its (max s, sum exp)), then every
    rank's, from which the row's q row (``race_publish``). Off the
    positions' path: a position waits on the (key, id) pairs alone."""
    p, tid = c["key"], c["tid"]
    # a call on ``p`` in the dynamic ``if`` below would carry it as a state
    hops = p.tp.bit_length() - 1
    if c["t"] < p.rows:
        row = c["t"]
        enter_stage("dh.rank_reduce")
        fan = [dst.read_base() for dst in c["mrank_fan"]]
        mine = tid < p.tasks
        task = fx.min(tid, fx.Int32(p.tasks - 1))
        got = c["mb"].poll(rec_specs(c["mtop"], (row * p.tasks + task) * REC, mine))
        r = rec_of(got)
        r = [
            mine.select(r[0], fx.Int32(0)),
            mine.select(r[1], fx.Int32(va.INT_MAX)),
            r[2],
            mine.select(r[3], fx.Float32(float("-inf"))),
            mine.select(r[4], fx.Float32(0.0)),
        ]
        for off in (1, 2, 4, 8, 16, 32):
            r = rec_merge(r, rec_xshfl(r, off))
        gpu.barrier()  # the area's earlier readers past it
        if c["lane"] == 0:
            lds_rec_put(c, p.a_red + c["wave"] * REC, r)
        gpu.barrier()
        if tid == 0:
            r = red_wave_recs(c, p.a_red)
            words = rec_words(r)
            at = (c["rank"] * p.rows + row) * REC
            for dst in fan:
                c["mb"].put_words(dst, at + 2, words[1])
                c["mb"].put_words(dst, at + 4, words[2])
        gpu.barrier()  # the lead's ``a_red`` reads past it (``confidence``)
        enter_stage("dh.pick")
        src = fx.min(tid, fx.Int32(p.tp - 1))
        got = c["mb"].poll(rec_specs(c["mrank"], (src * p.rows + row) * REC))
        r = rec_of(got)
        for k in range_constexpr(hops):
            r = rec_merge(r, rec_xshfl(r, 1 << k))
        if tid == 0:
            race_publish(c, row // p.positions, row % p.positions, r)


@traced
def race_publish(c, b, j, r):
    """Request b's position j (record ``r``, every rank's): where it has a q
    row, its one-entry store row (the draft id, q(x)), lse and raced mark --
    ``race_sample._publish``'s (q(x) = 1, lse = 0 for a greedy request)."""
    a = c["args"]
    _, _, qb, greedy = info_of(c, b)
    if qb >= fx.Int32(0):
        q_row = qb + j
        lse = r[3] + hw_log2(r[4]) * fx.Float32(LN2)
        qx = hw_exp2((r[2] - lse) * fx.Float32(LOG2E))
        qs = q_row * c["qstride"]
        bo.buffer_store(r[1], rsrc(a["qids"]), qs)
        bo.buffer_store(greedy.select(fx.Float32(1.0), qx), rsrc(a["qprobs"]), qs)
        meta = fx.Vector.from_elements([fx.Int32(1), fx.Int32(0)], fx.Int32)
        bo.buffer_store(meta, rsrc(a["qmeta"]), q_row * 2)
        bo.buffer_store(greedy.select(fx.Float32(0.0), lse), rsrc(a["lse"]), q_row)
        bo.buffer_store(fx.Int32(1), rsrc(a["raced"]), q_row)


@traced
def ids_out(c):
    """Task 0: every row's id into ``ids`` (int32), four rows a 16-byte store
    (the words past the buffer: dropped)."""
    p, tid = c["key"], c["tid"]
    if (c["t"] == 0) & (tid < -(-p.rows // 4)):
        word = fx.Vector.from_elements(
            [
                fx.Int32(
                    fx.ptr_load(c["lds"] + (p.a_ids + fx.min(4 * tid + e, p.rows - 1)))
                )
                for e in range(4)
            ],
            fx.Int32,
        )
        bo.buffer_store(word, rsrc(c["args"]["ids"], p.rows * 4), tid * 4)


@traced
def confidence_row(c, t):
    """Row t's confidence: sigmoid(cw . [hidden[t] ; embeds[t]]), fp32 over
    the bf16 operands (``DSparkConfidenceHead`` without a bias), to ``conf``.
    ``hidden[t]`` is this CTA's own (``tail_row``); ``embeds[t]`` task 0's, at
    device scope, before the pushes every later position's pick waited on."""
    p, tid, lane = c["key"], c["tid"], c["lane"]
    a = c["args"]
    s = fx.Float32(0.0)
    for k in range_constexpr(p.tail_rounds):
        col = tid * 8 + 8 * THREADS * k
        live = col < p.hidden
        col = fx.min(col, fx.Int32(p.hidden - 8))
        hs = words4(a["hidden"], (t * p.hidden + col) // 2)
        ws = words4(a["cw"], col // 2)
        for e in range_constexpr(8):
            h, w = bf2_f32(hs[e // 2])[e % 2], bf2_f32(ws[e // 2])[e % 2]
            s = s + live.select(h * w, fx.Float32(0.0))
    # the Markov embedding: 8 values a thread of the first rank_r / 8
    mine = tid < p.rank_r // 8
    ec = fx.min(tid, fx.Int32(p.rank_r // 8 - 1)) * 8
    es = fx.Vector(
        bo.buffer_load(
            rsrc(a["embeds"]), (t * p.rank_r + ec) // 2, vec_width=4,
            dtype=T.i32, cache_modifier=CM_DEV,
        )
    )  # fmt: skip
    wes = words4(a["cw"], (p.hidden + ec) // 2)
    for e in range_constexpr(8):
        v, w = bf2_f32(es[e // 2])[e % 2], bf2_f32(wes[e // 2])[e % 2]
        s = s + mine.select(v * w, fx.Float32(0.0))
    s = butterfly(s, (1, 2, 4, 8, 16, 32))
    if lane == 0:
        fx.ptr_store(s, c["ldsf"] + (p.a_red + c["wave"]))
    gpu.barrier()
    if tid == 0:
        z = fx.ptr_load(c["ldsf"] + p.a_red)
        for w in range_constexpr(1, WAVES):
            z = z + fx.ptr_load(c["ldsf"] + (p.a_red + w))
        e = hw_exp2(z * fx.Float32(-LOG2E))
        bo.buffer_store(fx.Float32(1.0) / (fx.Float32(1.0) + e), rsrc(a["conf"]), t)


@traced
def confidence(c):
    """``confidence``: CTA t < rows its row t (``confidence_row``), past the
    last position's pick (every row's embedding written)."""
    if c["t"] < c["key"].rows:
        confidence_row(c, c["t"])


@builds(DraftHeadBuild, ABI)
def build_draft_head(key: DraftHeadBuild):
    assert key.refusal() is None, key.refusal()
    keyed = key_tuple(key, SOURCES)
    peer = peer_layout(key.peer)
    attn_ranks = key.peer.ranks(WriterGroup.ATTN)

    points = tl_points(key.positions)

    @fx.struct
    class Smem:
        words: fx.Array[fx.Int32, key.lds_words, 16]
        tls: fx.Array[fx.Int64, points if key.timeline else 1, 16]

    marks = parallel_tag(key.tp, key.ep, key.moe_tp)
    if key.gather_cols:
        marks["gc"] = 1
    if key.layer_pushes:
        marks["lp"] = 1
    if key.race:
        marks["rc"] = 1
    name = kernel_symbol(
        "v41_draft_head", b=key.requests, t=key.positions, n=key.vocab,
        fs=int(key.from_state), cf=int(key.confidence), tl=int(key.timeline),
        **marks,
    )  # fmt: skip

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def draft_head(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        embeds: Int64, res: Int64, sub: Int64, post: Int64, comb: Int64,
        pre: Int64, norm_w: Int64, hidden: Int64, cw: Int64, conf: Int64,
        temps: Int64, seed: Int64, qbase: Int64, qids: Int64, qprobs: Int64,
        qmeta: Int64, lse: Int64, raced: Int64, sstore: Int64, nstride: Int64,
        qstride: Int32, sym: Int64, peers: Int64, rank: Int32, tl: Int64,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(Smem).peek()
        lds, tls = smem.words.ptr, smem.tls.ptr
        bases, rank, _ = group_view(peers, sym, rank, attn_ranks)
        c = {
            "key": key, "tid": tid, "lane": tid % 64, "wave": tid // 64,
            # this rank's vocab shard's first id (the runner's ``_head_refusal``)
            "t": fx.block_idx.x, "first": rank * key.vocab, "rank": rank,
            "lds": lds, "ldsf": fx.recast_iter(fx.Float32, lds),
            "args": {"x": x, "w": w, "w1": w1, "anchor": anchor, "ids": ids,
                     "embeds": embeds, "res": res, "sub": sub, "post": post,
                     "comb": comb, "pre": pre, "norm_w": norm_w,
                     "hidden": hidden, "cw": cw, "conf": conf},
            "r_w": rsrc(w, key.vocab * key.hidden * 2),
            "r_w2": rsrc(w2),
            "mb": Mailbox(HEAD_TAG, epoch=step_epoch(sym)),
            "mtop": preg(sym, peer, "mtop"),
            "mrank": preg(sym, peer, "mrank"),
            "mrank_fan": [preg(base, peer, "mrank") for base in bases],
            "hxr": preg(sym, peer, "hxr"),
        }  # fmt: skip
        if const_expr(key.gather_cols):
            c["cg"] = preg(sym, peer, "cg")
            c["cg_fan"] = [preg(base, peer, "cg") for base in bases]
        if const_expr(key.race):
            c["args"].update(
                temps=temps,
                qbase=qbase,
                qids=qids,
                qprobs=qprobs,
                qmeta=qmeta,
                lse=lse,
                raced=raced,
            )
            c["seed"] = uniform(ld_i32(seed, 0))
            c["r_s"] = rsrc(sstore)
            c["nstride"] = fx.Int64(nstride)
            c["qstride"] = fx.Int32(qstride)
        c["stamp"] = lambda k: stamp(key.timeline, tls, tid, k)
        stamp_begin(key.timeline, tls, tid, points)
        if const_expr(key.from_state):
            tail(c)
        c["stamp"](1)
        enter_stage("dh.dot")
        dots(c, base_put)
        c["stamp"](2)
        if const_expr(key.w2_lds):
            gpu.barrier()  # every wave past x
            w2_tile(c)
        anchors(c)
        if const_expr(key.race):
            race_info(c)
        gpu.barrier()
        c["stamp"](3)
        positions(c)
        ids_out(c)
        if const_expr(key.race):
            race_rows(c)
        if const_expr(key.confidence):
            confidence(c)
        stamp_flush(key.timeline, tls, tl, tid, fx.block_idx.x, points)
        _ = keyed

    @launcher(name)
    def launch(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        embeds: Int64, res: Int64, sub: Int64, post: Int64, comb: Int64,
        pre: Int64, norm_w: Int64, hidden: Int64, cw: Int64, conf: Int64,
        temps: Int64, seed: Int64, qbase: Int64, qids: Int64, qprobs: Int64,
        qmeta: Int64, lse: Int64, raced: Int64, sstore: Int64, nstride: Int64,
        qstride: Int32, sym: Int64, peers: Int64, rank: Int32, tl: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        draft_head(
            x, w, w1, w2, anchor, ids, embeds, res, sub, post, comb, pre, norm_w,
            hidden, cw, conf, temps, seed, qbase, qids, qprobs, qmeta, lse, raced,
            sstore, nstride, qstride, sym, peers, rank, tl,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(draft_head, launch)
    return launch
