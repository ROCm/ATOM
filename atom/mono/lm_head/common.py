# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Dot geometry, normalization and peer layout shared by picks and ratio verify."""

from dataclasses import dataclass

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from atom.mono.device import race
from atom.mono.device.hand_off import WITHIN_LAUNCH, HandOffAccess, store_hand_off
from atom.mono.device.ops import (
    bf2_f32,
    bf16_pair,
    bf16_words,
    ld_i32,
    rsrc,
    traced,
    words4,
)
from atom.mono.device.stamps import stamp, stamp_begin
from atom.mono.device.sync import Mailbox, preg, publish
from atom.mono.lm_head import (
    top_p_candidates,
    top_p_scan,
)
from atom.mono.lm_head.dot import (
    KSTEP,
    LDS_BYTES,
    RG,
    UNIT,
    dot_layout,
    row_rstd,
    stage_words,
    task_count,
    task_shape,
)
from atom.mono.plan.build_key import kernel_symbol
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import PeerLayout, Writers
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.step_begin import ZERO_ALIGN

# Both heads use the same peer offsets, including the top-p workspace.
SOURCE_PATHS = (
    "mono/device",
    "mono/plan",
    "mono/runtime",
    "mono/polling.py",
    "mono/polling_env.py",
    "mono/lm_head/common.py",
    "mono/lm_head/dot.py",
    "mono/lm_head/tuning.py",
    "mono/lm_head/top_p_candidates.py",
    "mono/lm_head/top_p_scan.py",
    "mono/lm_head/top_p_logits.py",
    "mono/lm_head/argmax.py",
)
DOT_ARGS = ("hidden", "norm_w", "x", "w")
STEP_ARGS = ("tag", "sym", "peers", "rank", "tl")
HEAD_ARGS = (*DOT_ARGS, "temps", *STEP_ARGS)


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


@dataclass(frozen=True)
class HeadDot:
    # the number of tokens verified by the launch
    num_tokens: int
    # this rank's vocab shard size (a multiple of RG), the hidden width
    vocab_shard_size: int
    hidden: int
    tp_size: int
    # the tokens its buffer holds (``peer_layout``): every step's alike
    max_num_tokens: int
    # the final RMSNorm of ``hidden`` first (its epsilon); else x is ``hidden``
    norm: bool = False
    eps: float = 0.0
    # weight K steps in flight a wave (whole ``UNIT``s)
    prefetch: int = 16
    # per-CTA stamps at ``TL_POINTS`` into ``tl`` [CTA][points] (debug only)
    timeline: bool = False
    # The draft GEMM reads this same bf16 shard again.
    reuse_weight: bool = False

    def __post_init__(self):
        assert self.vocab_shard_size % RG == 0 and self.hidden % (KSTEP * UNIT) == 0
        assert self.prefetch % UNIT == 0 and self.hidden % 8 == 0
        assert self.num_tokens <= self.max_num_tokens
        assert self.num_tokens <= self.tasks, "a norm token a CTA"
        if self.lds_words * 4 > LDS_BYTES:
            # a head this wide over these tokens: its width takes the original
            raise MonoUnsupported(
                f"LM head [{self.vocab_shard_size}, {self.hidden}] at "
                f"{self.num_tokens} tokens: no K slicing fits the LDS"
            )
        # every CTA resident at once, one a CU: its waits are on each other
        assert self.tasks <= BLOCKS, (self.vocab_shard_size, self.tasks)

    @property
    def x_in_launch(self) -> bool:
        """``dot``'s layout: x made by this launch (``norm``)."""
        return self.norm

    @property
    def row_groups_per_block(self) -> int:
        """The dot's row groups a block (``dot.task_shape``)."""
        return task_shape(self.vocab_shard_size, self.hidden)[0]

    @property
    def blocks(self) -> int:
        """The dot's blocks a task (``dot.task_shape``)."""
        return task_shape(self.vocab_shard_size, self.hidden)[1]

    @property
    def k_split(self) -> int:
        """The dot's waves a row group, each a K split (``dot.task_shape``)."""
        return task_shape(self.vocab_shard_size, self.hidden)[2]

    @property
    def tasks(self) -> int:
        return task_count(self.vocab_shard_size, self.hidden)

    @property
    def task_rows(self) -> int:
        """Vocab rows a task's dot covers (task t: from t ``task_rows``)."""
        return self.row_groups_per_block * RG * self.blocks

    @property
    def chunks(self) -> int:
        return -(-self.num_tokens // RG)

    @property
    def _layout(self) -> tuple:
        """The dot's (fused, -, kparts) in the LDS (``dot.dot_layout``)."""
        return dot_layout(
            self.steps,
            self.blocks,
            self.chunks,
            lambda kp, fused, _: self._words(kp, fused),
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
    # race factors; the staging tiles, one per fused block and wave
    def _words(self, kp, fused) -> int:
        x = self.num_tokens * (self.steps // kp * KSTEP // 2 + 4)
        tiles = self.weight_words(fused)
        return -(-(x + WAVES + self.sampling_words) // 4) * 4 + tiles

    def weight_words(self, fused: int) -> int:
        """LDS for staging weights in MFMA order."""
        return stage_words(fused)

    @property
    def sampling_words(self) -> int:
        return 0

    @property
    def lds_words(self) -> int:
        return self._words(self.kparts, self.fused)

    @property
    def a_red(self) -> int:
        return self.num_tokens * self.pitch

    @property
    def a_stage(self) -> int:
        return self.lds_words - self.weight_words(self.fused)


def peer_layout(
    max_num_tokens: int,
    tasks: int,
    tp_size: int,
    samples: bool,
    flags=(),
) -> PeerLayout:
    """The head's own peer buffer, 8 B a (word, tag) pair: HXR a token's x
    landed (``norm_row``), MTOP the tasks' (key, id) bests on this rank
    [token][task], MRANK every rank's [copy] [source rank][token]; ``samples``
    (a sampling head), a top-p token's sampling's: CANDX every rank's
    candidate lists [copy][source rank][token], this rank's CAND (a helper's
    list [CTA]) and GO ([token]) (``top_p_candidates``); H1 / H2, every rank's
    level-1 / level-2 records [copy][source rank][token], this rank's L1 / L2
    (a helper's records [CTA]) and B1 ([token]) (``top_p_scan``);
    ``flags`` extends this layout with the ratio verify's ready flags. A launch's
    copy of a region peers push into is its tag's parity. Every rank's regions
    are put into by the ``tp_size`` ranks, this rank's by this rank alone."""
    assert samples or not flags, "a ratio build's flags past every region"
    cand, candx, go = top_p_candidates.region_pairs(tasks, max_num_tokens, tp_size)
    h1, h2 = top_p_scan.region_pairs(max_num_tokens, tp_size)
    l1, l2, b1 = top_p_scan.local_pairs(tasks, max_num_tokens)
    sizes = [
        ("candx", 2 * candx, Writers.GROUP),
        ("cand", cand, Writers.SELF),
        ("go", go, Writers.SELF),
        ("h1", 2 * h1, Writers.GROUP),
        ("h2", 2 * h2, Writers.GROUP),
        ("l1", l1, Writers.SELF),
        ("l2", l2, Writers.SELF),
        ("b1", b1, Writers.SELF),
    ]
    return PeerLayout(
        [
            ("hxr", max_num_tokens, Writers.SELF),
            ("mtop", max_num_tokens * tasks * 2, Writers.SELF),
            ("mrank", 2 * tp_size * max_num_tokens * 2, Writers.GROUP),
            *((name, n if samples else 0, writers) for name, n, writers in sizes),
            *flags,
        ],
        {Writers.SELF: 1, Writers.GROUP: tp_size},
    )


def peer_bytes(
    max_num_tokens: int,
    tasks: int,
    tp_size: int,
    samples: bool,
    flags=(),
) -> int:
    """The buffer's bytes: past its last region, in whole ``ZERO_ALIGN``
    units; the plain part (``ratio_plan.plain_layout``) lies ``FENCE_BYTES``
    past them (``PeerBuffer.plain``)."""
    layout = peer_layout(max_num_tokens, tasks, tp_size, samples, flags)
    return layout_bytes(layout)


def layout_bytes(layout: PeerLayout) -> int:
    """Peer regions rounded up for zeroing at bind."""
    end = max(off + n for off, n in layout.values())
    return -(-end // ZERO_ALIGN) * ZERO_ALIGN


@traced
def logit_put(c, keep, row, v0, vals, access: HandOffAccess):
    """A put's 4 bf16 logits of token ``row`` from vocab row ``v0``, where
    ``keep``, to the launch's logits (``c["r_lg"]``: bf16 [num_tokens]
    [vocab_shard_size]) for ``access``: the LM head's top-p
    token's (``lm_head.top_p``, device scope), a ratio build's every
    token's (``lm_head.ratio``, system scope: its TP peers read them)."""
    p = c["key"]
    if keep & (v0 < p.vocab_shard_size):
        words = fx.Vector.from_elements(
            [
                bf16_pair(vals[0], vals[1]).bitcast(fx.Int32),
                bf16_pair(vals[2], vals[3]).bitcast(fx.Int32),
            ],
            fx.Int32,
        )
        store_hand_off(access, words, c["r_lg"], (row * p.vocab_shard_size + v0) // 2)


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
    publish(ctx["mailbox"].put, ctx["hxr"], t, 1, tid == 0)


@traced
def norm_out(ctx, t, col, live, hs, rstd):
    if live:
        nw = words4(ctx["args"]["norm_w"], col // 2)
        ys = [(hs[k] * rstd) * bf2_f32(nw[k // 2])[k % 2] for k in range(8)]
        at = (t * ctx["key"].hidden + col) // 2
        store_hand_off(WITHIN_LAUNCH, bf16_words(ys), rsrc(ctx["args"]["x"]), at)


@traced
def norms(ctx):
    """CTA t < ``num_tokens``: token t (``norm_row``)."""
    if ctx["t"] < ctx["key"].num_tokens:
        norm_row(ctx, ctx["t"])


def head_symbol(key: HeadDot, **mode) -> str:
    """The dot geometry followed by the active sampling parameters."""
    return kernel_symbol(
        "mono_lm_head",
        num_tokens=key.num_tokens,
        vocab_shard_size=key.vocab_shard_size,
        hidden_size=key.hidden,
        tp_size=key.tp_size,
        max_num_tokens=key.max_num_tokens,
        has_norm=key.norm,
        norm_eps=key.eps,
        prefetch=key.prefetch,
        reuse_weight=key.reuse_weight,
        **mode,
        timeline=key.timeline,
    )


def dot_context(key, params, lds, tls, peer, tl_points):
    """The per-CTA dot inputs and this launch's hand-off parity."""
    tid = fx.thread_idx.x
    hidden, norm_w, x, w = (params[n] for n in ("hidden", "norm_w", "x", "w"))
    tag, sym, rank = params["tag"], params["sym"], params["rank"]
    stamp_begin(key.timeline, tls, tid, len(tl_points))
    # the verify launch count (``verify_ids.IdVerifiers.launches``): the
    # samples' tag, and + 1 (nonzero) the hand-offs'
    sample_tag = ld_i32(tag, 0)
    launch_tag = Mailbox.next_tag(sample_tag)
    parity = launch_tag & fx.Int32(1)
    ctx = {
        "key": key,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        "t": fx.block_idx.x,
        "lds": lds,
        "ldsf": fx.recast_iter(fx.Float32, lds),
        "args": {
            "hidden": hidden,
            "norm_w": norm_w,
            "x": x if const_expr(key.norm) else hidden,
        },
        "r_w": rsrc(w, key.vocab_shard_size * key.hidden * 2),
        "mailbox": Mailbox.of_launch(launch_tag),
        "hxr": preg(sym, peer, "hxr"),
        "sample_tag": sample_tag,
        "rank": rank,
        "first": rank * key.vocab_shard_size,
    }
    ctx["stamp"] = lambda k: stamp(key.timeline, tls, tid, tl_points.index(k))
    return ctx, parity
