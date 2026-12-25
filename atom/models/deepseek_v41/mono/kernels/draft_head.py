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

One stage, a task a CTA of ``blocks`` blocks of ``row_groups_per_block`` row
groups of 16 ids, ``k_split`` waves each (``lm_head.dot.task_shape``; a row
group's first wave scores its positions); every task resident, each waits on all of
them:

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
the same launch, its numerics op for op. A request's Markov logits ``l =
val`` (as above) are stored at its race row (``race_logits``, row
``race_row_base[b] + j``, this rank's shard; none where it has no race row). A
task (one block of ``RACE_TASK_ROWS`` ids, a wave a row group, no K split
(``DraftHeadBuild.shape``): ``race_sample``'s tile of ``BLOCK_V`` ids) keys
each id on its own max m, ``(l - m) / T - log E`` (``race_noise``: E the
exponential variable of the id's whole Philox word at the draft's noise
counter, ``exp_var(word, bits=32)``; ``(l - m)`` itself for a greedy request,
T <= ``greedy_eps``), and hands on a record:
its best (key, id) -- the larger key, then the lower id -- ``l`` there, m and
``sum exp((l - m) / T)``. The rank's reduce moves each task's key by ``(m -
max) / T`` (max the rank's), every rank's pick each rank's by ``(max - M) /
T`` (M the row's), before they compare, so the argmax is a draw from
``softmax(l / T)`` at any sampled temperature. After the last position CTA r
writes row r's one-entry q row (the draft, ``q(x) = exp((l_x - M) / T - log
Z)``) at its q row and ``(M, log Z)`` at its race row (``race_reduce_rows``), as
``race_sample._publish`` does. Given the same logits and seed the ids are
``race_sample``'s bit for bit, M the same, ``log Z`` and q(x) to fp32
rounding (their sums run in another order). The records cross in MTOP /
MRANK (the (key, id) pairs) and MTOPR / MRANKR (the rest), which only a race
plan's peer layout holds (``PeerKey.has_race_head``).
"""

from dataclasses import dataclass, field
from typing import ClassVar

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
    HEAD_TAG,
    RACE_REST_PAIRS_PER_RECORD,
    PeerKey,
    WriterGroup,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.mono.device.hand_off import WITHIN_LAUNCH, load_hand_off, store_hand_off
from atom.mono.device.ops import (
    LN2,
    LOG2E,
    bf2_f32,
    bf16_words,
    butterfly,
    div_rn,
    hw_exp2,
    hw_log2,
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
from atom.mono.device.race import exp_var, philox_word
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
    TaskShape,
    dot_layout,
    dots,
    lds_quad,
    row_group,
    row_rstd,
    stage_words,
    task_count,
    task_shape,
)
from atom.mono.plan.build_key import key_tuple, parallel_tag
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.trace import enter_stage
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.kernels import AbiOfKey, builds

_CURRENT_STREAM = fx.Stream(None)

# ``confidence``'s arguments ``cw`` / ``conf``: the confidence head's weight
# [hidden + r] (bf16, no bias) and [rows] its fp32 output. Else 0.
# ``from_state``'s ``res`` .. ``hidden``: the last stage's residual [rows, HC,
# K] (before its owed post), its FFN output [rows, K] (bf16), the post [rows,
# HC], comb [rows, HC, HC] and next pre [rows, HC] mixes (fp32), the final
# norm's weight [K] (bf16), and [rows, K] the collapsed rows out (bf16); x is
# then where the normed rows land (device scope). Else 0.
ABI = KernelAbi(
    (
        "x", "w", "w1", "w2", "anchor", "ids", "embeds", "res", "sub", "post",
        "comb", "pre", "norm_w", "hidden", "cw", "conf", "sym", "peers",
        "rank", "tl",
    )
)  # fmt: skip
# A ``race`` build's arguments past the plain head's (``RACE_ABI``, last, so
# the plain head's kernargs are main's): ``temps`` [requests] fp32 the
# requests' temperatures, ``seed`` [1] int32 the step's noise seed,
# ``q_row_base`` [requests] int32 each request's first q row (< 0: none),
# ``q_ids`` / ``q_probs`` [q rows, ``stride_q``] int32 / fp32 and ``q_meta``
# [q rows, 2] int32 the draft's sparse q store, ``race_row_base`` [requests]
# int32 each request's first race row (< 0: none), ``row_stats`` [race rows,
# 2] fp32 and ``race_logits`` [race rows, vocab] fp32 the race store's
# (``RaceStore``: (M, log Z), this rank's shard of l), ``position_stride`` a
# position's noise counter stride (``DraftSampling.position_stride``)
RACE_ARGS = (
    "temps",
    "seed",
    "q_row_base",
    "q_ids",
    "q_probs",
    "q_meta",
    "race_row_base",
    "row_stats",
    "race_logits",
    "position_stride",
    "stride_q",
)
RACE_ABI = KernelAbi(ABI.names + RACE_ARGS)
# The draft GEMM reuses the target head shard while it fits in MALL.
REUSE_HEAD_WEIGHT = True

# LDS words a wave's race candidate (``race``): the key, the id, l at the id,
# the sum exp
RACE_CANDIDATE_WORDS = 4
# LDS words a request's race factors (``race_info``): 1 / T, T, its first q
# row, its first race row, greedy
RACE_INFO_WORDS = 5
# ids a race task: ``race_sample``'s tile (``BLOCK_V``), a block of WAVES row
# groups, a wave each
RACE_TASK_ROWS = WAVES * RG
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
    vocab_shard_size: int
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
    # The target and draft GEMMs share the head shard.
    reuse_weight: bool = REUSE_HEAD_WEIGHT
    # the lossless race draft (module docstring): a request of temperature T
    # > ``greedy_eps`` races softmax(l / T), its logits, (M, log Z) and q
    # rows stored
    race: bool = False
    greedy_eps: float = 0.0

    # Every weight unit passes through the LDS tiles in ``stage_unit``.
    direct: ClassVar[bool] = False

    @property
    def best_words(self) -> int:
        """LDS words a wave's best: a (key, id) pair, a race candidate
        (``RACE_CANDIDATE_WORDS``)."""
        return RACE_CANDIDATE_WORDS if self.race else 2

    @property
    def peer(self) -> PeerKey:
        """The step's peer layout (``peer_layout``); a race build's with its
        records' rest (``PeerKey.has_race_head``)."""
        return PeerKey.of(
            self.num_tokens, self.tp, self.ep, self.moe_tp, has_race_head=self.race
        )

    def refusal(self) -> str | None:
        """Why the launch is not built for this key (None: it is)."""
        if self.vocab_shard_size % RG or self.hidden % (KSTEP * UNIT):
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
        if self.from_state and (self.hidden % 8 or self.num_tokens > self.tasks):
            return "a tail_row thread 8 columns a round, a tail row a CTA"
        if self.confidence and not self.from_state:
            return "a row's hidden on its CTA"
        if self.gather_cols and (
            not self.from_state or self.hidden != HIDDEN or self.peer.dp_attention
        ):
            return "gathered columns: the tail's, the model's width, CG's ranks"
        if self.layer_pushes and not self.gather_cols:
            return "the last stage's pushes are gathered columns"
        if self.race and self.num_tokens > self.tasks:
            return "race: a row's record a CTA (``race_reduce_rows``)"
        if self.race and self.task_rows != RACE_TASK_ROWS:
            return "race: a task one race tile (race_sample's BLOCK_V = WAVES RG ids)"
        if self.race and self.peer.dp_attention:
            return "race: its records' rest past every tagged region, not DP's"
        return None

    @property
    def num_tokens(self) -> int:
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
    def shape(self) -> TaskShape:
        """The dot's task geometry (``dot.task_shape``); a race build's a wave
        a row group (no K split), so its task is ``race_sample``'s tile
        (``RACE_TASK_ROWS``)."""
        shape = task_shape(self.vocab_shard_size, self.hidden)
        if self.race and shape.k_split > 1:
            blocks = -(-self.vocab_shard_size // (RACE_TASK_ROWS * BLOCKS))
            return TaskShape(WAVES, blocks, 1)
        return shape

    @property
    def row_groups_per_block(self) -> int:
        """The dot's row groups a block (``shape``)."""
        return self.shape.row_groups_per_block

    @property
    def blocks(self) -> int:
        """The dot's blocks a task (``shape``)."""
        return self.shape.blocks

    @property
    def k_split(self) -> int:
        """The dot's waves a row group, each a K split (``shape``)."""
        return self.shape.k_split

    @property
    def task_rows(self) -> int:
        """Ids a task (task t: from t ``task_rows``)."""
        return self.row_groups_per_block * RG * self.blocks

    @property
    def tasks(self) -> int:
        if self.race:
            return -(-self.vocab_shard_size // self.task_rows)
        return task_count(self.vocab_shard_size, self.hidden)

    @property
    def chunks(self) -> int:
        return -(-self.num_tokens // RG)

    @property
    def _layout(self) -> tuple:
        """The dot's (fused, w2_lds, kparts) in the LDS (``dot.dot_layout``):
        the W2 rows in LDS where some K slicing fits them."""
        return dot_layout(
            self.steps,
            self.blocks,
            self.chunks,
            self._words,
            options=(True, False),
            k_split=self.k_split,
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
    # id) a request (``race``: candidates); each request's x_{j-1}; every
    # row's id; ``race``: each request's race factors and waves' maxes; the
    # staging tiles, one a fused block
    def _words(self, kp, fused, w2_lds) -> int:
        x = self.num_tokens * (self.steps // kp * KSTEP // 2 + 4)
        if w2_lds:
            x = max(x, self.task_rows * (self.rw + 4))
        tail = -(-(x + self.num_tokens * self.task_rows + self._tail) // 4) * 4
        return tail + stage_words(fused)

    @property
    def _tail(self) -> int:
        # ``race``: each request's race factors and its waves' maxes
        info = RACE_INFO_WORDS + WAVES if self.race else 0
        return (
            self.requests * (self.rw + WAVES * self.best_words + 1 + info)
            + self.num_tokens
        )

    @property
    def a_base(self) -> int:
        w2 = self.task_rows * self.w2pitch if self.w2_lds else 0
        return max(self.num_tokens * self.pitch, w2)

    @property
    def a_w1(self) -> int:
        return self.a_base + self.num_tokens * self.task_rows

    @property
    def a_red(self) -> int:
        return self.a_w1 + self.requests * self.rw

    @property
    def a_prev(self) -> int:
        return self.a_red + self.requests * WAVES * self.best_words

    @property
    def a_ids(self) -> int:
        """Every row's picked id, written out at the end (``ids_out``)."""
        return self.a_prev + self.requests

    @property
    def a_info(self) -> int:
        """``race``: each request's race factors (``race_info``)."""
        return self.a_ids + self.num_tokens

    @property
    def a_tmax(self) -> int:
        """``race``: each request's waves' max ``l`` (``race_position``); the
        rank reduce's waves' maxes."""
        return self.a_info + self.requests * RACE_INFO_WORDS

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
    publish(c["mailbox"].put, c["hxr"], t, 1, tid == 0)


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
            c["mailbox"].put_words(dst, at, [w[0], w[1]])
            c["mailbox"].put_words(dst, at + 2, [w[2], w[3]])


def gathered_row(c, t, cols):
    """``gather_cols``: row t's collapsed columns ``cols`` (8 each) from their
    owners' pushes into this rank's CG, one batched poll; f32 as
    ``collapsed_row`` made them."""
    specs = []
    for col in cols:
        at = cg.cg_pair(t, 0, col)
        specs += [(c["cg"], at, 2), (c["cg"], at + 2, 2)]
    got = c["mailbox"].poll(specs)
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
        store_hand_off(WITHIN_LAUNCH, bf16_words(ys), x, at)


@traced
def tail(c):
    """``from_state``: CTA t < rows its row t (``tail_row``)."""
    if c["t"] < c["key"].num_tokens:
        tail_row(c, c["t"])


# ---------------------------------------------------------------- the dot
@traced
def base_put(c, blk, ch, vals):
    """``lm_head.dot``'s logits of a chunk into LDS [row][id of the task]
    (one writer per chunk and row group)."""
    p, lane = c["key"], c["lane"]
    row = lane % 16 + RG * ch
    if row < p.num_tokens:
        at = (
            p.a_base
            + row * p.task_rows
            + blk * p.row_groups_per_block * RG
            + row_group(c) * RG
            + (lane // 16) * 4
        )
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
            store_hand_off(
                WITHIN_LAUNCH, got, rsrc(c["args"]["embeds"]), row * p.rw + k * 4
            )


def w2_quads(c, blk):
    """Lane ``lane``'s 16 B of each Markov K step of ``W2`` row ``lane % 16``
    of its wave's row group in block ``blk`` (the MFMA's A): from LDS
    (``w2_lds``), else from L2 (a row past ``vocab_shard_size``: the last one)."""
    p, lane = c["key"], c["lane"]
    v = blk * p.row_groups_per_block * RG + row_group(c) * RG + lane % 16
    kq = (lane // 16) * 4
    steps = range(0, p.rw, KSTEP // 2)
    if const_expr(p.w2_lds):
        return [lds_quad(c, v * p.w2pitch + s + kq) for s in steps]
    lid = fx.min(c["t"] * p.task_rows + v, fx.Int32(p.vocab_shard_size - 1))
    at = (c["first"] + lid) * p.rw + kq
    return [
        fx.Vector(bo.buffer_load(c["r_w2"], at + s, vec_width=4, dtype=T.i32))
        for s in steps
    ]


@traced
def w2_tile(c):
    """``w2_lds``: the task's W2 rows (a row past ``vocab_shard_size``: the last one)
    into LDS over x, 16 B a load, every load of a round issued before its
    stores."""
    p, tid = c["key"], c["tid"]
    per = p.rw // 4
    total = p.task_rows * per
    for k0 in range_constexpr(0, -(-total // THREADS), 8):
        got = []
        for k in range_constexpr(k0, min(k0 + 8, -(-total // THREADS))):
            i = fx.min(fx.Int32(k * THREADS) + tid, fx.Int32(total - 1))
            v, w4 = i // per, i % per
            lid = c["t"] * p.task_rows + v
            gid = c["first"] + fx.min(lid, fx.Int32(p.vocab_shard_size - 1))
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
        kb, ib = va.red_waves(
            c, p.a_red + tid * WAVES * 2, count=p.row_groups_per_block
        )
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
        va.rank_reduce(c, row, p.tasks, p.num_tokens, p.a_red)


@traced
def pick(c, j):
    """Every rank's best of each request (MRANK, lane b tp + src) -> each
    request's x_j into LDS (``a_prev``, and its row of ``a_ids``): the same
    on every CTA of every rank."""
    enter_stage("dh.pick")
    p = c["key"]
    b, ii, lead = va.pick(
        c, p.requests, p.tp, p.num_tokens, lambda b: b * p.positions + j
    )
    if lead:
        fx.ptr_store(ii, c["lds"] + (p.a_prev + b))
        fx.ptr_store(ii, c["lds"] + (p.a_ids + b * p.positions + j))


@traced
def position_bests(c, j):
    """One wave per row group scores the position for every request."""
    p = c["key"]
    lane = c["lane"]
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    live = lane % 16 < p.requests
    kk, ii = None, None
    for blk in range_constexpr(p.blocks):
        acc = bias(c, w2_quads(c, blk))
        v0 = blk * p.row_groups_per_block * RG + row_group(c) * RG + (lane // 16) * 4
        row = b * p.positions + j
        base = lds_quad(c, p.a_base + row * p.task_rows + v0).bitcast(fx.Float32)
        for e in range_constexpr(4):
            lid = c["t"] * p.task_rows + v0 + e
            ok = live & (lid < p.vocab_shard_size)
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


@traced
def position(c, j):
    """Position j of every request given its x_{j-1} (LDS ``a_prev``) -> its
    x_j there (module docstring, 2.)."""
    p = c["key"]
    k0 = 1 + len(TL_HEAD) + j * len(TL_POSITION)
    w1_rows(c, j)
    gpu.barrier()
    c["stamp"](k0)
    if const_expr(p.k_split == 1):
        position_bests(c, j)
    else:
        if c["wave"] < p.row_groups_per_block:
            position_bests(c, j)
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
def race_noise(counter, seed):
    """-log2(E) of an id's noise at its ``counter`` (Int64; ``race_sample``'s
    ``noise_offset + row V + id``): E = ``exp_var(word, bits=32)`` of the
    first word of Philox4x32-10 at the counter's two words under the
    sign-extended ``seed`` (``race_sample._race_noise``, bit for bit)."""
    return fx.Float32(-hw_log2(exp_var(philox_word(seed, counter), bits=32)))


def race_rel(d, info):
    """``d / T`` as ``race_sample`` divides (the IEEE quotient, ``div_rn``);
    ``d`` itself for a greedy request (T 1). ``info``: ``info_of``'s."""
    rt, t, _, _, greedy = info
    return greedy.select(fx.Float32(d), div_rn(d, t, rt))


def candidate(key, gid, logit, live):
    """A race candidate: (order key, id, key, ``l`` at the id); a dead one
    (``live`` false) the order's least, past every id, its key -inf: the
    key is what crosses LDS and the mailboxes (``lds_cand``, ``rec_of``),
    where its order is rebuilt from it, so a dead lane's key (a shard's
    tail past its last id) never comes back as a live one's."""
    ninf = fx.Float32(float("-inf"))
    return [
        live.select(va.value_key(key), fx.Int32(0)),
        live.select(gid, fx.Int32(va.INT_MAX)),
        live.select(fx.Float32(key), ninf),
        fx.Float32(logit),
    ]


def take_race(a, b):
    """``argmax.take`` of two candidates (the larger key, then the lower id: a
    total order, so any reduction order picks the same), the winner's key
    and ``l`` along."""
    better = u32_lt(a[0], b[0]) | ((a[0] == b[0]) & (b[1] < a[1]))
    return [better.select(y, x) for x, y in zip(a, b)]


def cand_xshfl(r, off):
    return [xshfl(v, off) for v in r]


def lds_cand(c, at):
    """A candidate and its sum exp from LDS words ``at`` .. + 3 (key, id,
    ``l``, sum exp: ``lds_cand_put``)."""
    lds, ldsf = c["lds"], c["ldsf"]
    key = fx.ptr_load(ldsf + at)
    gid = fx.Int32(fx.ptr_load(lds + (at + 1)))
    cand = [va.value_key(key), gid, key, fx.ptr_load(ldsf + (at + 2))]
    return cand, fx.ptr_load(ldsf + (at + 3))


def lds_cand_put(c, at, cand, z):
    fx.ptr_store(fx.Float32(cand[2]), c["ldsf"] + at)
    fx.ptr_store(cand[1], c["lds"] + (at + 1))
    fx.ptr_store(fx.Float32(cand[3]), c["ldsf"] + (at + 2))
    fx.ptr_store(fx.Float32(z), c["ldsf"] + (at + 3))


def red_wave_cands(c, at):
    """The waves' candidates and sums at LDS ``at`` + w
    ``RACE_CANDIDATE_WORDS``, reduced in wave order."""
    cand, z = lds_cand(c, at)
    for w in range_constexpr(1, WAVES):
        other, zw = lds_cand(c, at + RACE_CANDIDATE_WORDS * w)
        cand = take_race(cand, other)
        z = z + zw
    return cand, z


def lds_max(c, at):
    """The max of the waves' words at LDS ``at`` .. + WAVES - 1."""
    m = fx.ptr_load(c["ldsf"] + at)
    for w in range_constexpr(1, WAVES):
        m = fx.max(m, fx.ptr_load(c["ldsf"] + (at + w)))
    return m


def rec_put(c, pair, rest, at, cand, m, z):
    """A record into slot ``at`` of a (key, id) region ``pair`` and its rest's
    ``rest`` (``peer_layout.RACE_REST_PAIRS_PER_RECORD`` pairs a slot): (key,
    id), then (max ``l``, ``l`` at the id), (sum exp, 0)."""
    key, m, logit, z = (
        fx.Float32(v).bitcast(fx.Int32) for v in (cand[2], m, cand[3], z)
    )
    rest_at = at * RACE_REST_PAIRS_PER_RECORD
    c["mailbox"].put_words(pair, at * 2, [key, cand[1]])
    c["mailbox"].put_words(rest, rest_at, [m, logit])
    c["mailbox"].put_words(rest, rest_at + 2, [z, fx.Int32(0)])


def rec_specs(pair, rest, at, live=None):
    """``rec_put``'s three pairs of slot ``at`` as poll specs."""
    tail = () if live is None else (live,)
    return [
        (pair, at * 2, 2) + tail,
        (rest, at * RACE_REST_PAIRS_PER_RECORD, 2) + tail,
        (rest, at * RACE_REST_PAIRS_PER_RECORD + 2, 2) + tail,
    ]


def rec_of(got):
    """(key, id, max ``l``, ``l`` at the id, sum exp) of ``rec_specs``'
    polled words."""
    (k, i), (m, l), (z, _) = got[0], got[1], got[2]
    k, m, l, z = (fx.Int32(w).bitcast(fx.Float32) for w in (k, m, l, z))
    return k, fx.Int32(i), m, l, z


@traced
def race_info(c):
    """``race``: thread b < requests request b's race factors into LDS
    ``a_info`` (1 / T, T, its first q row, its first race row, greedy: T <=
    ``greedy_eps``)."""
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        a = c["args"]
        t = fx.Float32(bo.buffer_load(rsrc(a["temps"]), tid, vec_width=1, dtype=T.f32))
        greedy = t <= fx.Float32(p.greedy_eps)
        at = p.a_info + tid * RACE_INFO_WORDS
        fx.ptr_store(fx.Float32(1.0) / t, c["ldsf"] + at)
        fx.ptr_store(t, c["ldsf"] + (at + 1))
        fx.ptr_store(ld_i32(a["q_row_base"], tid), c["lds"] + (at + 2))
        fx.ptr_store(ld_i32(a["race_row_base"], tid), c["lds"] + (at + 3))
        fx.ptr_store(greedy.select(fx.Int32(1), fx.Int32(0)), c["lds"] + (at + 4))


def info_of(c, b):
    """Request b's race factors (``race_info``): (1 / T, T, first q row, first
    race row, greedy)."""
    at = c["key"].a_info + b * RACE_INFO_WORDS
    return (
        fx.ptr_load(c["ldsf"] + at),
        fx.ptr_load(c["ldsf"] + (at + 1)),
        fx.Int32(fx.ptr_load(c["lds"] + (at + 2))),
        fx.Int32(fx.ptr_load(c["lds"] + (at + 3))),
        fx.Int32(fx.ptr_load(c["lds"] + (at + 4))) != fx.Int32(0),
    )


@traced
def logits_put(c, at, ls):
    """A lane's 4 logits to the race store (word ``at``)."""
    word = fx.Vector.from_elements([fx.Float32(v) for v in ls], fx.Float32)
    bo.buffer_store(word, c["r_logits"], at)


@traced
def race_position(c, j):
    """``race``: position j of every request given its x_{j-1} (LDS
    ``a_prev``) -> its x_j there, its logits stored at its race row (module
    docstring)."""
    p = c["key"]
    k0 = 1 + len(TL_HEAD) + j * len(TL_POSITION)
    w1_rows(c, j)
    gpu.barrier()
    c["stamp"](k0)
    lane = c["lane"]
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    live = lane % 16 < p.requests
    info = info_of(c, b)
    row = b * p.positions + j
    # one block a task (``refusal``): the task is race_sample's tile t
    acc = bias(c, w2_quads(c, 0))
    v0 = c["wave"] * RG + (lane // 16) * 4
    base = lds_quad(c, p.a_base + row * p.task_rows + v0).bitcast(fx.Float32)
    lid0 = c["t"] * p.task_rows + v0
    # the quad's ids all in the shard or none (vocab a multiple of RG)
    ok = live & (lid0 < p.vocab_shard_size)
    ls = [fx.Float32(base[e] + acc[e]) for e in range(4)]
    if ok & (info[3] >= fx.Int32(0)):
        logits_put(c, (info[3] + j) * p.vocab_shard_size + lid0, ls)
    # the task's max l: its lanes', then its waves' (LDS ``a_tmax``)
    ninf = fx.Float32(float("-inf"))
    m = fx.max(fx.max(ls[0], ls[1]), fx.max(ls[2], ls[3]))
    m = ok.select(m, ninf)
    for off in (16, 32):
        m = fx.max(m, xshfl(m, off))
    if lane < p.requests:
        fx.ptr_store(m, c["ldsf"] + (p.a_tmax + lane * WAVES + c["wave"]))
    gpu.barrier()
    m = lds_max(c, p.a_tmax + b * WAVES)
    # each id keyed on the task's max: (l - m) / T - log E (``race_sample``)
    row_v = fx.Int64(b) * fx.Int64(p.vocab_shard_size * p.tp)
    counter0 = fx.Int64(j) * c["position_stride"] + row_v
    best, z = None, fx.Float32(0.0)
    for e in range_constexpr(4):
        rel = race_rel(ls[e] - m, info)
        gid = lid0 + e + c["first"]
        noise = race_noise(counter0 + fx.Int64(gid), c["seed"])
        key = info[4].select(
            rel, fx.Float32(fmath.fma(noise, fx.Float32(LN2), fx.Float32(rel)))
        )
        z = z + ok.select(hw_exp2(rel * fx.Float32(LOG2E)), fx.Float32(0.0))
        cand = candidate(key, gid, ls[e], ok)
        if const_expr(best is None):
            best = cand
        else:
            best = take_race(best, cand)
    # the lanes of a request: xor 16, 32
    for off in (16, 32):
        best = take_race(best, cand_xshfl(best, off))
        z = z + xshfl(z, off)
    if lane < p.requests:
        lds_cand_put(
            c, p.a_red + (lane * WAVES + c["wave"]) * RACE_CANDIDATE_WORDS, best, z
        )
    if const_expr(p.confidence):
        # as ``position``: task 0's ``embeds`` stores drained before its pushes
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    c["stamp"](k0 + 1)
    race_task_push(c, j, m)
    c["stamp"](k0 + 2)
    race_rank_reduce(c, j)
    c["stamp"](k0 + 3)
    race_pick(c, j)
    gpu.barrier()
    c["stamp"](k0 + 4)


@traced
def race_task_push(c, j, m):
    """Thread b < requests: request b's task record of position j (its waves'
    candidates, the task's max ``m`` and sum exp) into this rank's MTOP /
    MTOPR (row (b, j), task t)."""
    enter_stage("dh.task_push")
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        cand, z = red_wave_cands(c, p.a_red + tid * WAVES * RACE_CANDIDATE_WORDS)
        at = (tid * p.positions + j) * p.tasks + c["t"]
        rec_put(c, c["mtop"], c["mtopr"], at, cand, m, z)


@traced
def race_rank_reduce(c, j):
    """CTA b < requests: request b's task records of position j on this rank
    -> the rank's record, to every rank's MRANK / MRANKR (this rank, row (b,
    j)): the rank's max ``l``, each task's key moved by ``(m - max) / T``
    before the tasks compare (``race_sample._race_step``'s reduce), the sum
    exp likewise."""
    enter_stage("dh.rank_reduce")
    p, tid = c["key"], c["tid"]
    if c["t"] < p.requests:
        b = c["t"]
        row = b * p.positions + j
        # the lead's puts' bases, read with the whole wave ahead of the waits
        fan = [dst.read_base() for dst in c["mrank_fan"]]
        fan_rest = [dst.read_base() for dst in c["mrankr_fan"]]
        mine = tid < p.tasks
        task = fx.min(tid, fx.Int32(p.tasks - 1))
        got = c["mailbox"].poll(
            rec_specs(c["mtop"], c["mtopr"], row * p.tasks + task, mine)
        )
        key, gid, task_max, logit, task_z = rec_of(got)
        ninf = fx.Float32(float("-inf"))
        task_max = mine.select(task_max, ninf)
        rank_max = task_max
        for off in (1, 2, 4, 8, 16, 32):
            rank_max = fx.max(rank_max, xshfl(rank_max, off))
        gpu.barrier()  # the areas' earlier readers past it
        if c["lane"] == 0:
            fx.ptr_store(rank_max, c["ldsf"] + (p.a_tmax + c["wave"]))
        gpu.barrier()
        rank_max = lds_max(c, p.a_tmax)
        shift = race_rel(task_max - rank_max, info_of(c, b))
        cand = candidate(key + shift, gid, logit, mine)
        z = mine.select(task_z * hw_exp2(shift * fx.Float32(LOG2E)), fx.Float32(0.0))
        for off in (1, 2, 4, 8, 16, 32):
            cand = take_race(cand, cand_xshfl(cand, off))
            z = z + xshfl(z, off)
        if c["lane"] == 0:
            lds_cand_put(c, p.a_red + c["wave"] * RACE_CANDIDATE_WORDS, cand, z)
        gpu.barrier()
        if tid == 0:
            cand, z = red_wave_cands(c, p.a_red)
            at = c["rank"] * p.num_tokens + row
            for dst, rest in zip(fan, fan_rest):
                rec_put(c, dst, rest, at, cand, rank_max, z)


@traced
def race_pick(c, j):
    """Every rank's record of each request (MRANK / MRANKR, lane b tp + src)
    -> each request's x_j into LDS (``a_prev``, ``a_ids``), the same on every
    CTA of every rank: each rank's key moved by ``(max - M) / T``, M the
    ranks' max (``race_sample._winner``)."""
    enter_stage("dh.pick")
    p, tid = c["key"], c["tid"]
    n, tp = p.requests, p.tp
    i = fx.min(tid, fx.Int32(n * tp - 1))
    b = i // tp
    row = b * p.positions + j
    got = c["mailbox"].poll(
        rec_specs(c["mrank"], c["mrankr"], (i % tp) * p.num_tokens + row)[:2]
    )
    key, ii = fx.Int32(got[0][0]).bitcast(fx.Float32), fx.Int32(got[0][1])
    rank_max = fx.Int32(got[1][0]).bitcast(fx.Float32)
    row_max = rank_max
    for k in range_constexpr(tp.bit_length() - 1):
        row_max = fx.max(row_max, xshfl(row_max, 1 << k))
    kk = va.value_key(key + race_rel(rank_max - row_max, info_of(c, b)))
    for k in range_constexpr(tp.bit_length() - 1):
        kk, ii = va.take(kk, ii, xshfl(kk, 1 << k), xshfl(ii, 1 << k))
    if (tid < n * tp) & (tid % tp == 0):
        fx.ptr_store(ii, c["lds"] + (p.a_prev + b))
        fx.ptr_store(ii, c["lds"] + (p.a_ids + row))


@traced
def race_reduce_rows(c):
    """``race``, past the last position: CTA r < rows its row r from every
    rank's record (MRANK / MRANKR): the winner (as ``race_pick``), ``l`` at
    it, the row's max M and ``log Z`` (``race_publish``). Off the positions'
    path: a position waits on the (key, id) pairs and the ranks' maxes
    alone."""
    p, tid = c["key"], c["tid"]
    # a call on ``p`` in the dynamic ``if`` below would carry it as a state
    hops = p.tp.bit_length() - 1
    if c["t"] < p.num_tokens:
        enter_stage("dh.pick")
        row = c["t"]
        b = row // p.positions
        src = fx.min(tid, fx.Int32(p.tp - 1))
        got = c["mailbox"].poll(
            rec_specs(c["mrank"], c["mrankr"], src * p.num_tokens + row)
        )
        key, gid, rank_max, logit, rank_z = rec_of(got)
        row_max = rank_max
        for k in range_constexpr(hops):
            row_max = fx.max(row_max, xshfl(row_max, 1 << k))
        info = info_of(c, b)
        shift = race_rel(rank_max - row_max, info)
        cand = candidate(key + shift, gid, logit, tid < p.tp)
        z = rank_z * hw_exp2(shift * fx.Float32(LOG2E))
        for k in range_constexpr(hops):
            cand = take_race(cand, cand_xshfl(cand, 1 << k))
            z = z + xshfl(z, 1 << k)
        if tid == 0:
            race_publish(c, row % p.positions, cand, row_max, z, info)


@traced
def race_publish(c, j, cand, row_max, z, info):
    """A request's position j (its winner ``cand``, every rank's, the row's
    max ``row_max`` and sum ``z``): where it has a race row, ``(M, log Z)``
    and, where it also has a q row, its one-entry store row (the draft id,
    ``q(x) = exp((l_x - M) / T - log Z)``, 1 for a greedy request) --
    ``race_sample._publish``'s."""
    a = c["args"]
    _, _, qb, rb, greedy = info
    log_z = hw_log2(z) * fx.Float32(LN2)
    if (qb >= fx.Int32(0)) & (rb >= fx.Int32(0)):
        q_row = qb + j
        rel = race_rel(cand[3] - row_max, info) - log_z
        q_x = greedy.select(fx.Float32(1.0), hw_exp2(rel * fx.Float32(LOG2E)))
        qs = q_row * c["stride_q"]
        bo.buffer_store(cand[1], rsrc(a["q_ids"]), qs)
        bo.buffer_store(q_x, rsrc(a["q_probs"]), qs)
        meta = fx.Vector.from_elements([fx.Int32(1), fx.Int32(0)], fx.Int32)
        bo.buffer_store(meta, rsrc(a["q_meta"]), q_row * 2)
    if rb >= fx.Int32(0):
        stats = fx.Vector.from_elements(
            [fx.Float32(row_max), fx.Float32(log_z)], fx.Float32
        )
        bo.buffer_store(stats, rsrc(a["row_stats"]), (rb + j) * 2)


@traced
def ids_out(c):
    """Task 0: every row's id into ``ids`` (int32), four rows a 16-byte store
    (the words past the buffer: dropped)."""
    p, tid = c["key"], c["tid"]
    if (c["t"] == 0) & (tid < -(-p.num_tokens // 4)):
        word = fx.Vector.from_elements(
            [
                fx.Int32(
                    fx.ptr_load(
                        c["lds"] + (p.a_ids + fx.min(4 * tid + e, p.num_tokens - 1))
                    )
                )
                for e in range(4)
            ],
            fx.Int32,
        )
        bo.buffer_store(word, rsrc(c["args"]["ids"], p.num_tokens * 4), tid * 4)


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
        load_hand_off(WITHIN_LAUNCH, rsrc(a["embeds"]), (t * p.rank_r + ec) // 2, 4)
    )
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
    if c["t"] < c["key"].num_tokens:
        confidence_row(c, c["t"])


def head_body(key, smem_type, peer, attn_ranks, points, a):
    """``key``'s kernel over its arguments ``a`` (``abi_for(key)``'s, by
    name), its LDS ``smem_type`` and its peer layout ``peer``."""
    tid = fx.thread_idx.x
    smem = fx.SharedAllocator().allocate(smem_type).peek()
    lds, tls = smem.words.ptr, smem.tls.ptr
    sym = a["sym"]
    bases, rank, _ = group_view(a["peers"], sym, a["rank"], attn_ranks)
    c = {
        "key": key,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        # this rank's vocab shard's first id (the runner's ``_head_refusal``)
        "t": fx.block_idx.x,
        "first": rank * key.vocab_shard_size,
        "rank": rank,
        "lds": lds,
        "ldsf": fx.recast_iter(fx.Float32, lds),
        "args": a,
        "r_w": rsrc(a["w"], key.vocab_shard_size * key.hidden * 2),
        "r_w2": rsrc(a["w2"]),
        "mailbox": Mailbox(HEAD_TAG, epoch=step_epoch(sym)),
        "mtop": preg(sym, peer, "mtop"),
        "mrank": preg(sym, peer, "mrank"),
        "mrank_fan": [preg(base, peer, "mrank") for base in bases],
        "hxr": preg(sym, peer, "hxr"),
    }
    if const_expr(key.gather_cols):
        c["cg"] = preg(sym, peer, "cg")
        c["cg_fan"] = [preg(base, peer, "cg") for base in bases]
    if const_expr(key.race):
        c["mtopr"] = preg(sym, peer, "mtopr")
        c["mrankr"] = preg(sym, peer, "mrankr")
        c["mrankr_fan"] = [preg(base, peer, "mrankr") for base in bases]
        c["seed"] = uniform(ld_i32(a["seed"], 0))
        c["r_logits"] = rsrc(a["race_logits"])
        c["position_stride"] = fx.Int64(a["position_stride"])
        c["stride_q"] = fx.Int32(a["stride_q"])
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
        race_reduce_rows(c)
    if const_expr(key.confidence):
        confidence(c)
    stamp_flush(key.timeline, tls, a["tl"], tid, fx.block_idx.x, points)


def abi_for(key: DraftHeadBuild) -> KernelAbi:
    """The arguments ``key``'s launcher takes: the plain head's, a race
    build's past them (``kernels.abi`` reads it)."""
    return RACE_ABI if key.race else ABI


@builds(DraftHeadBuild, AbiOfKey(abi_for))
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
    marks["reuse"] = int(key.reuse_weight)
    if key.gather_cols:
        marks["gc"] = 1
    if key.layer_pushes:
        marks["lp"] = 1
    if key.race:
        marks["rc"] = 1
    name = kernel_symbol(
        "v41_draft_head",
        b=key.requests,
        t=key.positions,
        n=key.vocab_shard_size,
        fs=int(key.from_state),
        cf=int(key.confidence),
        tl=int(key.timeline),
        **marks,
    )
    if key.race:
        return build_race_head(key, name, keyed, Smem, peer, attn_ranks, points)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def draft_head(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        embeds: Int64, res: Int64, sub: Int64, post: Int64, comb: Int64,
        pre: Int64, norm_w: Int64, hidden: Int64, cw: Int64, conf: Int64,
        sym: Int64, peers: Int64, rank: Int32, tl: Int64,
    ):  # fmt: skip
        args = {
            "x": x,
            "w": w,
            "w1": w1,
            "w2": w2,
            "anchor": anchor,
            "ids": ids,
            "embeds": embeds,
            "res": res,
            "sub": sub,
            "post": post,
            "comb": comb,
            "pre": pre,
            "norm_w": norm_w,
            "hidden": hidden,
            "cw": cw,
            "conf": conf,
            "sym": sym,
            "peers": peers,
            "rank": rank,
            "tl": tl,
        }
        head_body(key, Smem, peer, attn_ranks, points, args)
        _ = keyed

    @launcher(name)
    def launch(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        embeds: Int64, res: Int64, sub: Int64, post: Int64, comb: Int64,
        pre: Int64, norm_w: Int64, hidden: Int64, cw: Int64, conf: Int64,
        sym: Int64, peers: Int64, rank: Int32, tl: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        draft_head(
            x, w, w1, w2, anchor, ids, embeds, res, sub, post, comb, pre, norm_w,
            hidden, cw, conf, sym, peers, rank, tl,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(draft_head, launch)
    return launch


def build_race_head(key, name, keyed, smem_type, peer, attn_ranks, points):
    """A ``race`` build's launcher (``build_draft_head``): the plain head's
    arguments, then ``RACE_ARGS`` (``RACE_ABI``)."""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def race_head(
        x: Int64,
        w: Int64,
        w1: Int64,
        w2: Int64,
        anchor: Int64,
        ids: Int64,
        embeds: Int64,
        res: Int64,
        sub: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        norm_w: Int64,
        hidden: Int64,
        cw: Int64,
        conf: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
        temps: Int64,
        seed: Int64,
        q_row_base: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        race_row_base: Int64,
        row_stats: Int64,
        race_logits: Int64,
        position_stride: Int64,
        stride_q: Int32,
    ):
        args = {
            "x": x,
            "w": w,
            "w1": w1,
            "w2": w2,
            "anchor": anchor,
            "ids": ids,
            "embeds": embeds,
            "res": res,
            "sub": sub,
            "post": post,
            "comb": comb,
            "pre": pre,
            "norm_w": norm_w,
            "hidden": hidden,
            "cw": cw,
            "conf": conf,
            "sym": sym,
            "peers": peers,
            "rank": rank,
            "tl": tl,
            "temps": temps,
            "seed": seed,
            "q_row_base": q_row_base,
            "q_ids": q_ids,
            "q_probs": q_probs,
            "q_meta": q_meta,
            "race_row_base": race_row_base,
            "row_stats": row_stats,
            "race_logits": race_logits,
            "position_stride": position_stride,
            "stride_q": stride_q,
        }
        head_body(key, smem_type, peer, attn_ranks, points, args)
        _ = keyed

    @launcher(name)
    def launch(
        x: Int64,
        w: Int64,
        w1: Int64,
        w2: Int64,
        anchor: Int64,
        ids: Int64,
        embeds: Int64,
        res: Int64,
        sub: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        norm_w: Int64,
        hidden: Int64,
        cw: Int64,
        conf: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
        temps: Int64,
        seed: Int64,
        q_row_base: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        race_row_base: Int64,
        row_stats: Int64,
        race_logits: Int64,
        position_stride: Int64,
        stride_q: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        _ = keyed
        race_head(
            x,
            w,
            w1,
            w2,
            anchor,
            ids,
            embeds,
            res,
            sub,
            post,
            comb,
            pre,
            norm_w,
            hidden,
            cw,
            conf,
            sym,
            peers,
            rank,
            tl,
            temps,
            seed,
            q_row_base,
            q_ids,
            q_probs,
            q_meta,
            race_row_base,
            row_stats,
            race_logits,
            position_stride,
            stride_q,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)

    RACE_ABI.check(race_head, launch)
    return launch
