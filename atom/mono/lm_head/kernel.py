# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Copyright (ctx) 2026 ATOM Project Contributors
"""A model's LM head on this rank's vocab shard picking each token's id in
one launch: ``x`` the step's tokens (``norm``: the final RMSNorm of
``hidden``, else ``hidden`` itself), each token's id over every rank's vocab
of ``bf16(x . W[v])`` -- the lowest id of the largest, as the sampler's
argmax of the gathered logits; a token of temperature T > ``greedy_eps`` its
sample of softmax(logits / T) instead (``num_tokens_per_req``), within its
top-p set where top_p < 1 (``top_p``: its logits kept in the launch's ``lg``,
sampled by ``helpers`` CTAs once its largest logit is known).

``norm``: CTA t < ``num_tokens`` norms token t (``norm_row``: bf16((h rstd)
w), rstd = rsq(sum h^2 / K + eps), the original norm's rounding; x at device
scope) and flags it. Every CTA streams its vocab rows' weights (``dot``:
whole cache lines a load) while it awaits x, lands it, and keeps each
token's best (``argmax``: its task's, then its rank's, then every rank's).

The launch's hand-offs are its own buffer's (``peer_layout``), tagged with
the launch (``Mailbox.of_launch``: ``tag``, the verify launch count, + 1),
so nothing zeroes it between launches. Every region peers push into (MRANK;
a top-p token's CANDX, H1 and H2) is kept in two copies, a launch's by its
tag's parity: a rank's next launch pushes into the other copy, never into
one a slower peer may still be reading.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from atom.mono.device import race
from atom.mono.device.ops import (
    CM_DEV,
    LOG2E,
    bf2_f32,
    bf16_pair,
    bf16_words,
    hw_rcp,
    kernel_symbol,
    launcher,
    ld_i32,
    pin_v,
    rsrc,
    traced,
    words4,
    xshfl,
)
from atom.mono.device.ranks import peer_bases
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, preg, publish, shift
from atom.mono.lm_head import argmax as va
from atom.mono.lm_head import top_p, top_p_candidates, top_p_scan
from atom.mono.lm_head import top_p_logits as tl
from atom.mono.lm_head.dot import (
    KSTEP,
    LDS_BYTES,
    RG,
    STAGE_PITCH,
    UNIT,
    VT,
    dot_layout,
    dots,
    row_rstd,
    stage_words,
)
from atom.mono.plan.build_key import key_tuple, source_digest
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import PeerLayout, Writers
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.kernels import builds
from atom.mono.runtime.step_begin import ZERO_ALIGN

_CURRENT_STREAM = fx.Stream(None)

# the kernel's sources, in every build's JIT key: the shared mono framework
SOURCES = source_digest("mono")

ABI = KernelAbi(
    (
        "hidden",
        "norm_w",
        "x",
        "w",
        "ids",
        "temps",
        "top_ps",
        "lg",
        "tag",
        "sym",
        "peers",
        "rank",
        "tl",
    )
)

# a ``timeline`` build's stamps, a CTA's point after each (a top-p token's
# steps, ``top_p_candidates``, on its lead and helpers)
TL_POINTS = (
    "start", "dot", "task_best", "rank_best", "select", "rank_list", "decide", "end",
)  # fmt: skip


def task_blocks(vocab_shard_size: int) -> int:
    """VT-row blocks a task of a ``vocab_shard_size``-row shard: the fewest
    that keep a task a CTA."""
    return -(-vocab_shard_size // (VT * BLOCKS))


def task_count(vocab_shard_size: int) -> int:
    """The launch's tasks (CTAs) over a ``vocab_shard_size``-row shard."""
    return -(-vocab_shard_size // (VT * task_blocks(vocab_shard_size)))


def shape_refusal(vocab_shard_size: int, hidden: int, tp_size: int) -> str | None:
    """Why the launch is not built for a bf16 head shard
    [``vocab_shard_size``, ``hidden``] of a TP group of ``tp_size``, None
    where it is."""
    if vocab_shard_size % RG or hidden % (KSTEP * UNIT):
        return f"head shard [{vocab_shard_size}, {hidden}]"
    # the dot's weight loads take Int32 byte offsets (``buffer_load``: its
    # word index times 4)
    if vocab_shard_size * hidden * 2 >= 1 << 31:
        return f"head shard [{vocab_shard_size}, {hidden}] past 2 GiB"
    if vocab_shard_size * tp_size > race.MAX_VOCAB:
        return (
            f"vocab {vocab_shard_size * tp_size} past the sampling's {race.MAX_VOCAB}"
        )
    return None


def max_num_tokens_per_launch(
    max_num_tokens: int, tp_size: int, vocab_shard_size: int
) -> int:
    """The tokens a step of the launch takes at most, of a runner's steps of
    up to ``max_num_tokens``: a pick lane a (token, rank), a norm token a
    CTA."""
    return min(max_num_tokens, THREADS // tp_size, task_count(vocab_shard_size))


def verify_build(
    num_tokens: int, vocab_shard_size: int, hidden: int, tp_size: int,
    max_num_tokens: int, norm_eps, num_tokens_per_req: int, greedy_eps: float,
    seed: int,
) -> "LmHeadBuild | None":  # fmt: skip
    """The build of a step of ``num_tokens`` tokens of whole verify requests
    of ``num_tokens_per_req`` tokens (its sampling: ``greedy_eps``, ``seed``)
    over a [``vocab_shard_size``, ``hidden``] shard, its tokens normed by the
    launch with epsilon ``norm_eps`` (None: they come normed),
    ``max_num_tokens`` its buffers' (``max_num_tokens_per_launch``); None
    where the launch does not take the step: not whole requests within
    ``max_num_tokens``, or no K slicing of the width fits the LDS
    (``LmHeadBuild``'s ``MonoUnsupported``)."""
    if num_tokens > max_num_tokens or num_tokens % num_tokens_per_req:
        return None
    try:
        return LmHeadBuild(
            rows=num_tokens, vocab=vocab_shard_size, hidden=hidden,
            tp_size=tp_size, max_num_tokens=max_num_tokens,
            norm=norm_eps is not None,
            eps=0.0 if norm_eps is None else float(norm_eps),
            num_tokens_per_req=num_tokens_per_req, greedy_eps=greedy_eps,
            seed=seed,
        )  # fmt: skip
    except MonoUnsupported:
        return None


@dataclass(frozen=True)
class LmHeadBuild:
    # the step's tokens (the name ``dot``'s build keys share)
    rows: int
    # this rank's vocab shard size (a multiple of RG; the name ``dot``'s build
    # keys share), the hidden width
    vocab: int
    hidden: int
    tp_size: int
    # the tokens its buffer holds (``peer_layout``): every step's alike
    max_num_tokens: int
    # the final RMSNorm of ``hidden`` first (its epsilon); else x is ``hidden``
    norm: bool = False
    eps: float = 0.0
    # weight K steps in flight a wave (whole ``UNIT``s)
    prefetch: int = 16
    # a token of temperature T > ``greedy_eps`` samples its id
    # (``atom.mono.device.race``: the launch's ``tag``, key ``seed``), within
    # its top-p set where top_p < 1 (``top_p``), T and top_p its
    # request's ``temps`` / ``top_ps`` f32 entries, a request
    # ``num_tokens_per_req`` tokens; 0: every token greedy
    num_tokens_per_req: int = 0
    greedy_eps: float = 0.0
    seed: int = 0
    # per-CTA stamps at ``TL_POINTS`` into ``tl`` [CTA][points] (debug only)
    timeline: bool = False

    def __post_init__(self):
        assert self.vocab % RG == 0 and self.hidden % (KSTEP * UNIT) == 0
        assert self.prefetch % UNIT == 0 and self.hidden % 8 == 0
        assert self.rows <= self.max_num_tokens
        assert self.rows <= self.tasks, "a norm token a CTA"
        if self.lds_words * 4 > LDS_BYTES:
            # a head this wide over these tokens: its width takes the original
            raise MonoUnsupported(
                f"LM head [{self.vocab}, {self.hidden}] at "
                f"{self.rows} tokens: no K slicing fits the LDS"
            )
        assert 2 * self.rows <= self.best_step, "a wave's bests in its tile"
        assert self.rows * self.tp_size <= THREADS, "a pick lane a (token, rank)"

    @property
    def x_in_launch(self) -> bool:
        """``dot``'s layout: x made by this launch (``norm``)."""
        return self.norm

    @property
    def blocks(self) -> int:
        return task_blocks(self.vocab)

    @property
    def tasks(self) -> int:
        return task_count(self.vocab)

    @property
    def task_rows(self) -> int:
        """Vocab rows a task's dot covers (task t: from t ``task_rows``)."""
        return VT * self.blocks

    @property
    def chunks(self) -> int:
        return -(-self.rows // RG)

    @property
    def _layout(self) -> tuple:
        """The dot's (fused, -, kparts) in the LDS (``dot.dot_layout``)."""
        return dot_layout(
            self.steps,
            self.blocks,
            self.chunks,
            lambda kp, fused, _: self._words(kp, fused),
        )

    @property
    def fused(self) -> int:
        """Blocks a pass of the dot takes (``dot.dot_layout``)."""
        return self._layout[0]

    @property
    def steps(self) -> int:
        return self.hidden // KSTEP

    @property
    def norm_rounds(self) -> int:
        """``norm_row``'s rounds of 8 columns a thread."""
        return -(-self.hidden // (8 * THREADS))

    @property
    def kparts(self) -> int:
        """K slices x lands in (``dot.dot_layout``)."""
        return self._layout[2]

    @property
    def psteps(self) -> int:
        return self.steps // self.kparts

    @property
    def pitch(self) -> int:
        """LDS words a row of x's slice (+4: bank spread)."""
        return self.psteps * KSTEP // 2 + 4

    # LDS words: x's slice; the norm's waves' sums; a sampling build's tokens'
    # race factors; the staging tiles, one a fused block (once the dot is done
    # each wave's first its tokens' bests, ``a_best``)
    def _words(self, kp, fused) -> int:
        x = self.rows * (self.steps // kp * KSTEP // 2 + 4)
        tiles = stage_words(fused)
        return -(-(x + WAVES + self.sampling_words) // 4) * 4 + tiles

    @property
    def sampling_words(self) -> int:
        """A sampling build's word a token (``stage_race_factors``)."""
        return self.rows if self.num_tokens_per_req else 0

    @property
    def a_best(self) -> int:
        """Wave 0's tokens' bests (``task_bests``): a (key, id) pair a token in
        the wave's first staging tile, the wave's own and past its dot's last
        read of it; wave w's ``best_step`` w on."""
        return self.a_stage

    @property
    def best_step(self) -> int:
        """Words from a wave's bests to the next wave's (a staging tile)."""
        return RG * STAGE_PITCH

    @property
    def a_rank(self) -> int:
        """The rank reduce's pair a wave (``argmax.rank_reduce``), over x:
        past every wave's dot."""
        return 0

    @property
    def a_red(self) -> int:
        return self.rows * self.pitch

    @property
    def a_race_factor(self) -> int:
        """Each token's race factor (``stage_race_factors``), past the norm's
        sums."""
        return self.a_red + WAVES

    @property
    def a_stage(self) -> int:
        return self.lds_words - stage_words(self.fused)

    @property
    def lds_words(self) -> int:
        """The dot's words, or a top-p token's sampling's
        (``top_p_scan.WORDS``, ``top_p_candidates.WORDS``, from word 0 once the
        dot is done) where more."""
        dot = self._words(self.kparts, self.fused)
        if not self.num_tokens_per_req:
            return dot
        top_p_words = max(top_p_scan.WORDS, top_p_candidates.WORDS)
        return max(dot, -(-top_p_words // 4) * 4)

    @property
    def fix_log2(self) -> int:
        """``top_p_scan``'s mass fixed point over every rank's vocab."""
        return top_p_scan.fix_log2(self.vocab * self.tp_size)

    @property
    def helpers(self) -> int:
        """CTAs a top-p token's sampling is split over (``top_p_logits``)."""
        return tl.helpers(self.rows, self.tasks)

    @property
    def scan_loads(self) -> int:
        """16-byte loads a thread of a helper's slice of a top-p token's
        logits (``top_p_logits``)."""
        slice_quads = -(-(self.vocab // 8) // self.helpers)
        return -(-slice_quads // THREADS)


def peer_layout(
    max_num_tokens: int, tasks: int, tp_size: int, samples: bool
) -> PeerLayout:
    """The head's own peer buffer, 8 B a (word, tag) pair: HXR a token's x
    landed (``norm_row``), MTOP the tasks' (key, id) bests on this rank
    [token][task], MRANK every rank's [copy] [source rank][token]; ``samples``
    (a sampling head), a top-p token's sampling's: CANDX every rank's
    candidate lists [copy][source rank][token], this rank's CAND (a helper's
    list [CTA]) and GO ([token]) (``top_p_candidates``); H1 / H2, every rank's
    level-1 / level-2 records [copy][source rank][token], this rank's L1 / L2
    (a helper's records [CTA]) and B1 ([token]) (``top_p_scan``). A launch's
    copy of a region peers push into is its tag's parity. Every rank's regions
    are put into by the ``tp_size`` ranks, this rank's by this rank alone."""
    cand, candx, go = top_p_candidates.region_pairs(tasks, max_num_tokens, tp_size)
    h1, h2 = top_p_scan.region_pairs(max_num_tokens, tp_size)
    l1, l2, b1 = top_p_scan.local_pairs(tasks, max_num_tokens)
    sizes = [
        ("candx", 2 * candx, Writers.GROUP), ("cand", cand, Writers.SELF),
        ("go", go, Writers.SELF), ("h1", 2 * h1, Writers.GROUP),
        ("h2", 2 * h2, Writers.GROUP), ("l1", l1, Writers.SELF),
        ("l2", l2, Writers.SELF), ("b1", b1, Writers.SELF),
    ]  # fmt: skip
    return PeerLayout(
        [
            ("hxr", max_num_tokens, Writers.SELF),
            ("mtop", max_num_tokens * tasks * 2, Writers.SELF),
            ("mrank", 2 * tp_size * max_num_tokens * 2, Writers.GROUP),
            *((name, n if samples else 0, writers) for name, n, writers in sizes),
        ],
        {Writers.SELF: 1, Writers.GROUP: tp_size},
    )


def peer_bytes(max_num_tokens: int, tasks: int, tp_size: int, samples: bool) -> int:
    """The buffer's bytes: past its last region, in whole ``ZERO_ALIGN``
    units."""
    layout = peer_layout(max_num_tokens, tasks, tp_size, samples)
    end = max(off + n for off, n in layout.values())
    return -(-end // ZERO_ALIGN) * ZERO_ALIGN


@traced
def norm_row(ctx, t):
    """Token t's row of ``hidden`` -> bf16((h rstd) w) into x (device scope),
    then the token's flag. A thread 8 columns a round."""
    p, tid = ctx["key"], ctx["tid"]
    a = ctx["args"]
    cols = [tid * 8 + 8 * THREADS * k for k in range(p.norm_rounds)]
    lives = [col < p.hidden for col in cols]
    cols = [fx.min(col, fx.Int32(p.hidden - 8)) for col in cols]
    hws = [words4(a["hidden"], (t * p.hidden + col) // 2) for col in cols]
    hss = [[bf2_f32(hw[k // 2])[k % 2] for k in range(8)] for hw in hws]
    rstd = row_rstd(ctx, hss, lives)
    for k in range_constexpr(p.norm_rounds):
        norm_out(ctx, t, cols[k], lives[k], hss[k], rstd)
    publish(ctx["mb"].put, ctx["hxr"], t, 1, tid == 0)


@traced
def norm_out(ctx, t, col, live, hs, rstd):
    if live:
        nw = words4(ctx["args"]["norm_w"], col // 2)
        ys = [(hs[k] * rstd) * bf2_f32(nw[k // 2])[k % 2] for k in range(8)]
        at = (t * ctx["key"].hidden + col) // 2
        bo.buffer_store(
            bf16_words(ys), rsrc(ctx["args"]["x"]), at, cache_modifier=CM_DEV
        )


@traced
def norms(ctx):
    """CTA t < ``num_tokens``: token t (``norm_row``)."""
    if ctx["t"] < ctx["key"].rows:
        norm_row(ctx, ctx["t"])


@traced
def logit_put(ctx, keep, row, v0, vals):
    """A top-p token's (``row``, ``keep``) 4 bf16 logits to ``lg``
    [num_tokens][vocab_shard_size] at device scope (the token's sampling reads
    them, ``top_p``)."""
    p = ctx["key"]
    if keep & (v0 < p.vocab):
        words = fx.Vector.from_elements(
            [
                bf16_pair(vals[0], vals[1]).bitcast(fx.Int32),
                bf16_pair(vals[2], vals[3]).bitcast(fx.Int32),
            ],
            fx.Int32,
        )
        bo.buffer_store(
            words, ctx["r_lg"], (row * p.vocab + v0) // 2, cache_modifier=CM_DEV
        )


def best_put(ctx, blk, ch, vals):
    """``dot``'s 4 logits of a lane into its running best of chunk ch
    (``ctx["best"][ch]``: blocks in vocab order, so a tie keeps the earlier,
    lower id); a sampling token's (``stage_race_factors``) by their race
    scores, a top-p token's logits kept for its sampling (``logit_put``)."""
    p, lane = ctx["key"], ctx["lane"]
    v0 = ((ctx["t"] * p.blocks + blk) * WAVES + ctx["wave"]) * RG + (lane // 16) * 4
    keys = [va.value_key(v) for v in vals]
    if const_expr(p.num_tokens_per_req):
        # the lane's token and its race factor read here: made at entry they
        # would be held across the whole dot
        row = pin_v(lane % 16) + RG * ch
        race_factor, keep = row_race_factor(ctx, row)
        logit_put(ctx, keep, row, v0, vals)
        scores = race.race_scores(
            vals, ctx["first"] + v0, row, race_factor, ctx["sample_tag"],
            *race.seed_words(p.seed), race.counter_shift(p.vocab * p.tp_size),
        )  # fmt: skip
        keys = [
            (race_factor > fx.Float32(0.0)).select(va.value_key(s), k)
            for s, k in zip(scores, keys)
        ]
    for e in range_constexpr(4):
        ok = v0 + e < p.vocab
        ke = ok.select(keys[e], fx.Int32(0))
        ie = ok.select(ctx["first"] + v0 + e, fx.Int32(va.INT_MAX))
        got = ctx["best"][ch]
        ctx["best"][ch] = (ke, ie) if got is None else va.take(*got, ke, ie)


@traced
def task_bests(ctx):
    """Each token's best of this task: a chunk's lanes (xor 16, 32) -> the
    wave's, into its tile at ``a_best`` (token r at 2 r), then thread r <
    ``num_tokens`` the waves' -> MTOP (token r, this task)."""
    p, lane = ctx["key"], ctx["lane"]
    tile = p.a_best + ctx["wave"] * p.best_step
    for ch in range_constexpr(p.chunks):
        kk, ii = ctx["best"][ch]
        for off in (16, 32):
            kk, ii = va.take(kk, ii, xshfl(kk, off), xshfl(ii, off))
        row = lane + RG * ch
        if (lane < RG) & (row < p.rows):
            at = tile + row * 2
            fx.ptr_store(kk, ctx["lds"] + at)
            fx.ptr_store(ii, ctx["lds"] + (at + 1))
    if const_expr(p.num_tokens_per_req):
        # a top-p token's logits (``logit_put``) drained before its MTOP pair:
        # the sampling reads them once every task's pair is in
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    # tested here: the entry's test (``stage_race_factors``) held over the dot
    if pin_v(ctx["tid"]) < p.rows:
        kb, ib = va.red_waves(ctx, p.a_best + ctx["tid"] * 2, p.best_step)
        va.task_push(ctx, ctx["tid"], ctx["t"], p.tasks, kb, ib)


@traced
def picks(ctx):
    """The tokens' ids over every rank (``argmax``): this task's bests, CTA
    r < ``num_tokens`` token r's rank best; a token that samples within its
    top-p, by its helpers (``top_p.sample_slot``); CTA 0 the other tokens'
    picks into ``ids``."""
    p = ctx["key"]
    task_bests(ctx)
    ctx["stamp"]("task_best")
    if ctx["t"] < p.rows:
        va.rank_reduce(ctx, ctx["t"], p.tasks, p.max_num_tokens, p.a_rank)
    ctx["stamp"]("rank_best")
    if const_expr(p.num_tokens_per_req):  # noqa: SIM102 (traced)
        if ctx["t"] < p.rows * p.helpers:
            top_p.sample_slot(ctx)
    if ctx["t"] == 0:
        b, ii, lead = va.pick(ctx, p.rows, p.tp_size, p.max_num_tokens, lambda b: b)
        if const_expr(p.num_tokens_per_req):
            lead = lead & ~tl.samples_top_p(*tl.row_sampling(ctx, b), p.greedy_eps)
        if lead:
            bo.buffer_store(ii, rsrc(ctx["args"]["ids"], p.rows * 4), b)


@traced
def stage_race_factors(ctx):
    """A sampling build's tokens' race factors, made before the norms: thread
    r < ``num_tokens`` token r's race factor log2(e) / T (0: greedy, T <=
    ``greedy_eps``), or -1 where the token samples within its top-p (its
    logits kept, ``logit_put``), into LDS ``a_race_factor`` [token]
    (``row_race_factor``)."""
    p, tid = ctx["key"], ctx["tid"]
    if tid < p.rows:
        t, top = tl.row_sampling(ctx, tid)
        races = (t > fx.Float32(p.greedy_eps)).select(
            fx.Float32(LOG2E) * hw_rcp(t), fx.Float32(0.0)
        )
        factor = tl.samples_top_p(t, top, p.greedy_eps).select(fx.Float32(-1.0), races)
        fx.ptr_store(factor, ctx["ldsf"] + (p.a_race_factor + tid))


def row_race_factor(ctx, row):
    """Token ``row``'s race factor (``stage_race_factors``; 0: greedy, a
    top-p token or past the tokens) and whether it samples within its top-p."""
    p = ctx["key"]
    factor = fx.ptr_load(
        ctx["ldsf"] + (p.a_race_factor + fx.min(row, fx.Int32(p.rows - 1)))
    )
    live = row < p.rows
    races = live & (factor > fx.Float32(0.0))
    return races.select(factor, fx.Float32(0.0)), live & (factor < fx.Float32(0.0))


@builds(LmHeadBuild, ABI)
def build_lm_head(key: LmHeadBuild):
    keyed = key_tuple(key, SOURCES)
    samples = key.num_tokens_per_req > 0
    peer = peer_layout(key.max_num_tokens, key.tasks, key.tp_size, samples)
    # one copy's bytes of each two-copy region
    mrank_copy = key.tp_size * key.max_num_tokens * 2 * 8
    h1_copy, h2_copy = (
        8 * n for n in top_p_scan.region_pairs(key.max_num_tokens, key.tp_size)
    )
    candx_copy = (
        8 * top_p_candidates.region_pairs(key.tasks, key.max_num_tokens, key.tp_size)[1]
    )
    name = kernel_symbol(
        "mono_lm_head", num_tokens=key.rows, vocab_shard_size=key.vocab,
        hidden_size=key.hidden, tp_size=key.tp_size, norm=int(key.norm),
        num_tokens_per_req=key.num_tokens_per_req, timeline=int(key.timeline),
    )  # fmt: skip
    points = len(TL_POINTS)

    @fx.struct
    class Smem:
        words: fx.Array[fx.Int32, key.lds_words, 16]
        tls: fx.Array[fx.Int64, points if key.timeline else 1, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def lm_head(
        hidden: Int64, norm_w: Int64, x: Int64, w: Int64, ids: Int64,
        temps: Int64, top_ps: Int64, lg: Int64, tag: Int64, sym: Int64,
        peers: Int64, rank: Int32, tl: Int64,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(Smem).peek()
        lds, tls = smem.words.ptr, smem.tls.ptr
        stamp_begin(key.timeline, tls, tid, points)
        # the verify launch count (``verify_ids.IdVerifiers.launches``): the
        # samples' tag, and + 1 (nonzero) the hand-offs'
        sample_tag = ld_i32(tag, 0)
        launch_tag = (sample_tag & fx.Int32(0x7FFFFFFF)) + fx.Int32(1)
        parity = launch_tag & fx.Int32(1)
        bases = peer_bases(peers, key.tp_size)

        def copies(region, copy_bytes):
            """This rank's and every rank's ``region``, the launch's copy."""
            at = fx.Int64(parity * fx.Int32(copy_bytes))
            own = shift(preg(sym, peer, region), at)
            fan = [shift(preg(b, peer, region), at) for b in bases]
            return own, fan

        ctx = {
            "key": key, "tid": tid, "lane": tid % 64, "wave": tid // 64,
            "t": fx.block_idx.x, "lds": lds, "ldsf": fx.recast_iter(fx.Float32, lds),
            "args": {
                "hidden": hidden, "norm_w": norm_w, "ids": ids, "temps": temps,
                "top_ps": top_ps, "x": x if const_expr(key.norm) else hidden,
            },
            "r_w": rsrc(w, key.vocab * key.hidden * 2),
            "mb": Mailbox.of_launch(launch_tag),
            "hxr": preg(sym, peer, "hxr"),
            "sample_tag": sample_tag, "rank": rank, "first": rank * key.vocab,
            "best": [None] * key.chunks,
            "mtop": preg(sym, peer, "mtop"),
        }  # fmt: skip
        if const_expr(samples):
            ctx["r_lg"] = rsrc(lg, key.rows * key.vocab * 2)
            for region in ("l1", "l2", "b1", "cand", "go"):
                ctx[region] = preg(sym, peer, region)
            stage_race_factors(ctx)
        ctx["stamp"] = lambda k: stamp(key.timeline, tls, tid, TL_POINTS.index(k))
        if const_expr(key.norm):
            norms(ctx)
        dots(ctx, best_put)
        ctx["stamp"]("dot")
        ctx["mrank"], ctx["mrank_fan"] = copies("mrank", mrank_copy)
        if const_expr(samples):
            ctx["h1"], ctx["h1_fan"] = copies("h1", h1_copy)
            ctx["h2"], ctx["h2_fan"] = copies("h2", h2_copy)
            ctx["candx"], ctx["candx_fan"] = copies("candx", candx_copy)
        picks(ctx)
        ctx["stamp"]("end")
        stamp_flush(key.timeline, tls, tl, tid, fx.block_idx.x, points)
        _ = keyed

    @launcher(name)
    def launch(
        hidden: Int64, norm_w: Int64, x: Int64, w: Int64, ids: Int64,
        temps: Int64, top_ps: Int64, lg: Int64, tag: Int64, sym: Int64,
        peers: Int64, rank: Int32, tl: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        lm_head(
            hidden, norm_w, x, w, ids, temps, top_ps, lg, tag, sym, peers, rank,
            tl,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(lm_head, launch)
    return launch
