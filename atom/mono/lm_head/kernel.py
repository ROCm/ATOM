# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model's LM head on this rank's vocab shard picking each token's id in
one launch: ``x`` the step's tokens (``norm``: the final RMSNorm of
``hidden``, else ``hidden`` itself), each token's id over every rank's vocab
of ``bf16(x . W[v])`` -- the lowest id of the largest, as the sampler's
argmax of the gathered logits; a token of temperature T > ``greedy_eps`` its
sample of softmax(logits / T) instead (``num_tokens_per_req``), within its
top-p set where top_p < 1 (``top_p``: its logits kept in the launch's ``lg``,
sampled by ``helpers`` CTAs once its largest logit is known).

``norm``: CTA t < ``num_tokens`` norms token t (``common.norm_row``: bf16((h rstd)
w), rstd = rsq(sum h^2 / K + eps), the original norm's rounding; x at device
scope) and flags it. Every CTA streams its vocab rows' weights (``dot``:
whole cache lines a load) while it awaits x, lands it, and keeps each
token's best (``argmax``: its task's, then its rank's, then every rank's).

The launch's hand-offs are its own buffer's (``common.peer_layout``), tagged with
the launch (``Mailbox.of_launch``: ``tag``, the verify launch count, + 1),
so nothing zeroes it between launches. Every region peers push into (MRANK;
a top-p token's CANDX, H1 and H2) is kept in two copies, a launch's by its
tag's parity: a rank's next launch pushes into the other copy, never into
one a slower peer may still be reading.
"""

from dataclasses import dataclass
from typing import ClassVar

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from atom.mono.device import race
from atom.mono.device.hand_off import WITHIN_LAUNCH
from atom.mono.device.ops import (
    LOG2E,
    hw_rcp,
    launcher,
    pin_v,
    rsrc,
    traced,
    xshfl,
)
from atom.mono.device.ranks import peer_bases
from atom.mono.device.stamps import stamp_flush
from atom.mono.device.sync import preg, shift
from atom.mono.lm_head import argmax as va
from atom.mono.lm_head import (
    common,
    top_p,
    top_p_candidates,
    top_p_scan,
)
from atom.mono.lm_head import top_p_logits as tl
from atom.mono.lm_head.dot import (
    RG,
    STAGE_PITCH,
    dots,
    put_vocab_row,
    row_group,
)
from atom.mono.plan.build_key import key_tuple, source_digest
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)

SOURCE_PATHS = (*common.SOURCE_PATHS, "mono/lm_head/kernel.py", "mono/lm_head/top_p.py")
SOURCES = source_digest(*SOURCE_PATHS)
PICKS_ARGS = (*common.DOT_ARGS, "ids", "temps", "top_ps", "lg", *common.STEP_ARGS)
ABI = KernelAbi(PICKS_ARGS)

TL_POINTS = (
    "start",
    "dot",
    "task_best",
    "rank_best",
    "select",
    "rank_list",
    "decide",
    "end",
)


def max_num_tokens_per_launch(
    max_num_tokens: int, tp_size: int, vocab_shard_size: int, hidden: int
) -> int:
    """The tokens a step of the launch takes at most, of a runner's steps of
    up to ``max_num_tokens``: a pick lane a (token, rank), a norm token a
    CTA."""
    return min(
        max_num_tokens, THREADS // tp_size, common.task_count(vocab_shard_size, hidden)
    )


@dataclass(frozen=True)
class PicksBuild(common.HeadDot):
    # a token of temperature T > ``greedy_eps`` samples its id
    # (``atom.mono.device.race``: the launch's ``tag``, key ``seed``), within
    # its top-p set where top_p < 1 (``top_p``), T and top_p its
    # request's ``temps`` / ``top_ps`` f32 entries, a request
    # ``num_tokens_per_req`` tokens; 0: every token greedy
    num_tokens_per_req: int = 0
    greedy_eps: float = 0.0
    seed: int = 0

    # Every weight unit passes through the LDS tiles in ``stage_unit``.
    direct: ClassVar[bool] = False

    def __post_init__(self):
        super().__post_init__()
        assert self.num_tokens * self.tp_size <= THREADS, "a pick lane a (token, rank)"
        if self.k_split == 2:
            end = self.a_best + self.row_groups_per_block * self.best_step
            assert end <= self.a_red, "row-group bests must fit in the x slice"
        else:
            assert 2 * self.num_tokens <= self.best_step, "a wave's bests in its tile"

    @property
    def sampling_words(self) -> int:
        """A sampling build's word a token (``stage_race_factors``)."""
        return self.num_tokens if self.num_tokens_per_req else 0

    @property
    def a_best(self) -> int:
        """K splits use x after the first exchange barrier. Their staging
        tiles still hold the partial sums of other chunks."""
        return 0 if self.k_split == 2 else self.a_stage

    @property
    def best_step(self) -> int:
        """Words between row groups' bests."""
        return 2 * self.num_tokens if self.k_split == 2 else RG * STAGE_PITCH

    @property
    def a_rank(self) -> int:
        """The rank reduce's pair a wave (``argmax.rank_reduce``), over x:
        past every wave's dot."""
        return 0

    @property
    def a_race_factor(self) -> int:
        """Each token's race factor (``stage_race_factors``), past the norm's
        sums."""
        return self.a_red + WAVES

    @property
    def lds_words(self) -> int:
        """The dot's words, or a top-p token's sampling's
        (``top_p_scan.WORDS``, ``top_p_candidates.WORDS``, from word 0 once the
        dot is done) where more."""
        dot = super().lds_words
        if not self.num_tokens_per_req:
            return dot
        top_p_words = max(top_p_scan.WORDS, top_p_candidates.WORDS)
        return max(dot, -(-top_p_words // 4) * 4)

    @property
    def fix_log2(self) -> int:
        """``top_p_scan``'s mass fixed point over every rank's vocab."""
        return top_p_scan.fix_log2(self.vocab_shard_size * self.tp_size)

    @property
    def helpers(self) -> int:
        """CTAs a top-p token's sampling is split over (``top_p_logits``)."""
        return tl.helpers(self.num_tokens, self.tasks)

    @property
    def scan_loads(self) -> int:
        """16-byte loads a thread of a helper's slice of a top-p token's
        logits (``top_p_logits``)."""
        slice_quads = -(-(self.vocab_shard_size // 8) // self.helpers)
        return -(-slice_quads // THREADS)


def best_put(ctx, blk, ch, vals):
    """``dot``'s 4 logits of a lane into its running best of chunk ch
    (``ctx["best"][ch]``: blocks in vocab order, so a tie keeps the earlier,
    lower id); a sampling token's (``stage_race_factors``) by their race
    scores, a top-p token's logits kept for its sampling (``logit_put``)."""
    p, lane = ctx["key"], ctx["lane"]
    v0 = put_vocab_row(ctx, blk)
    keys = [va.value_key(v) for v in vals]
    if const_expr(p.num_tokens_per_req):
        # the lane's token and its race factor read here: made at entry they
        # would be held across the whole dot
        row = pin_v(lane % 16) + RG * ch
        race_factor, keep = row_race_factor(ctx, row)
        common.logit_put(ctx, keep, row, v0, vals, WITHIN_LAUNCH)
        scores = race.race_scores(
            vals,
            ctx["first"] + v0,
            row,
            race_factor,
            ctx["sample_tag"],
            *race.seed_words(p.seed),
            race.counter_shift(p.vocab_shard_size * p.tp_size),
        )
        keys = [
            (race_factor > fx.Float32(0.0)).select(va.value_key(s), k)
            for s, k in zip(scores, keys)
        ]
    for e in range_constexpr(4):
        ok = v0 + e < p.vocab_shard_size
        ke = ok.select(keys[e], fx.Int32(0))
        ie = ok.select(ctx["first"] + v0 + e, fx.Int32(va.INT_MAX))
        got = ctx["best"][ch]
        ctx["best"][ch] = (ke, ie) if got is None else va.take(*got, ke, ie)
    if const_expr(p.k_split == 2):
        store_best(ctx, ch, row_group(ctx))


@traced
def store_best(ctx, ch, group):
    """One wave per row group writes this chunk's bests."""
    p, lane = ctx["key"], ctx["lane"]
    kk, ii = ctx["best"][ch]
    for off in (16, 32):
        kk, ii = va.take(kk, ii, xshfl(kk, off), xshfl(ii, off))
    row = lane + RG * ch
    if (lane < RG) & (row < p.num_tokens):
        at = p.a_best + group * p.best_step + row * 2
        fx.ptr_store(kk, ctx["lds"] + at)
        fx.ptr_store(ii, ctx["lds"] + (at + 1))


@traced
def task_bests(ctx):
    """Thread r reduces token r's best from each row group into MTOP.
    Split groups already stored their bests in the dot's chunk owners."""
    p = ctx["key"]
    if const_expr(p.k_split == 1):
        for ch in range_constexpr(p.chunks):
            store_best(ctx, ch, ctx["wave"])
    if const_expr(p.num_tokens_per_req):
        # a top-p token's logits (``logit_put``) drained before its MTOP pair:
        # the sampling reads them once every task's pair is in
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    # tested here: the entry's test (``stage_race_factors``) held over the dot
    if pin_v(ctx["tid"]) < p.num_tokens:
        kb, ib = va.red_waves(
            ctx, p.a_best + ctx["tid"] * 2, p.best_step, p.row_groups_per_block
        )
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
    if ctx["t"] < p.num_tokens:
        va.rank_reduce(ctx, ctx["t"], p.tasks, p.max_num_tokens, p.a_rank)
    ctx["stamp"]("rank_best")
    if const_expr(p.num_tokens_per_req):
        helper_tasks = p.num_tokens * p.helpers
        if ctx["t"] < helper_tasks:
            top_p.sample_slot(ctx)
    if ctx["t"] == 0:
        b, ii, lead = va.pick(
            ctx, p.num_tokens, p.tp_size, p.max_num_tokens, lambda b: b
        )
        if const_expr(p.num_tokens_per_req):
            lead = lead & ~tl.samples_top_p(*tl.row_sampling(ctx, b), p.greedy_eps)
        if lead:
            bo.buffer_store(ii, rsrc(ctx["args"]["ids"], p.num_tokens * 4), b)


@traced
def stage_race_factors(ctx):
    """A sampling build's tokens' race factors, made before the norms: thread
    r < ``num_tokens`` token r's race factor log2(e) / T (0: greedy, T <=
    ``greedy_eps``), or -1 where the token samples within its top-p (its
    logits kept, ``logit_put``), into LDS ``a_race_factor`` [token]
    (``row_race_factor``)."""
    p, tid = ctx["key"], ctx["tid"]
    if tid < p.num_tokens:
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
        ctx["ldsf"] + (p.a_race_factor + fx.min(row, fx.Int32(p.num_tokens - 1)))
    )
    live = row < p.num_tokens
    races = live & (factor > fx.Float32(0.0))
    return races.select(factor, fx.Float32(0.0)), live & (factor < fx.Float32(0.0))


def lm_head_symbol(key: PicksBuild) -> str:
    return common.head_symbol(
        key,
        num_tokens_per_req=key.num_tokens_per_req,
        greedy_eps=key.greedy_eps,
        seed=key.seed,
    )


@builds(PicksBuild, ABI)
def build_lm_head(key: PicksBuild):
    """Pick each token's id from the logits over all TP ranks."""
    samples = key.num_tokens_per_req > 0
    keyed = key_tuple(key, SOURCES)
    peer = common.peer_layout(key.max_num_tokens, key.tasks, key.tp_size, samples)
    name = lm_head_symbol(key)
    points = len(TL_POINTS)
    tls_words = points if key.timeline else 1

    @fx.struct
    class Smem:
        words: fx.Array[fx.Int32, key.lds_words, 16]
        tls: fx.Array[fx.Int64, tls_words, 16]

    def body(params):
        tid = fx.thread_idx.x
        sym, lg, tl = params["sym"], params["lg"], params["tl"]
        smem = fx.SharedAllocator().allocate(Smem).peek()
        lds, tls = smem.words.ptr, smem.tls.ptr
        ctx, parity = common.dot_context(key, params, lds, tls, peer, TL_POINTS)
        ctx["args"].update((name, params[name]) for name in ("ids", "temps", "top_ps"))
        bases = peer_bases(params["peers"], key.tp_size)

        def copies(region):
            """This rank's and every rank's ``region``, the launch's copy."""
            at = fx.Int64(parity * fx.Int32(peer.bytes(region) // 2))
            own = shift(preg(sym, peer, region), at)
            fan = [shift(preg(b, peer, region), at) for b in bases]
            return own, fan

        ctx["best"] = [None] * key.chunks
        ctx["mtop"] = preg(sym, peer, "mtop")
        if const_expr(samples):
            ctx["r_lg"] = rsrc(lg, key.num_tokens * key.vocab_shard_size * 2)
            for region in ("l1", "l2", "b1", "cand", "go"):
                ctx[region] = preg(sym, peer, region)
            stage_race_factors(ctx)
        if const_expr(key.norm):
            common.norms(ctx)
        dots(ctx, best_put)
        ctx["stamp"]("dot")
        ctx["mrank"], ctx["mrank_fan"] = copies("mrank")
        if const_expr(samples):
            ctx["h1"], ctx["h1_fan"] = copies("h1")
            ctx["h2"], ctx["h2_fan"] = copies("h2")
            ctx["candx"], ctx["candx_fan"] = copies("candx")
        picks(ctx)
        ctx["stamp"]("end")
        stamp_flush(key.timeline, tls, tl, tid, fx.block_idx.x, points)

    return _head_launcher(key, name, keyed, body)


def _head_launcher(key: PicksBuild, name: str, keyed: tuple, body):
    """The launcher of a build that picks ids: ``ABI``'s arguments."""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def lm_head(
        hidden: Int64,
        norm_w: Int64,
        x: Int64,
        w: Int64,
        ids: Int64,
        temps: Int64,
        top_ps: Int64,
        lg: Int64,
        tag: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
    ):
        got = locals()
        body({n: got[n] for n in ABI.names})
        _ = keyed

    @launcher(name)
    def launch(
        hidden: Int64,
        norm_w: Int64,
        x: Int64,
        w: Int64,
        ids: Int64,
        temps: Int64,
        top_ps: Int64,
        lg: Int64,
        tag: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        _ = keyed
        lm_head(
            hidden,
            norm_w,
            x,
            w,
            ids,
            temps,
            top_ps,
            lg,
            tag,
            sym,
            peers,
            rank,
            tl,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)

    ABI.check(lm_head, launch)
    return launch
