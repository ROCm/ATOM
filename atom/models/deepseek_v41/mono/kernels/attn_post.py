# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2a ``attn_post``: one V4.1 layer from the sparse decode attention to the MoE
input.

One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows:

Task counts are TP4's (``Dims``: the rank's widths at the build's ``tp``):

    score    (S x 8 a head tile, 8 splits a task): the decode attention's scores
             and softmax statistics (``attention.py``) -> AM, AL, AP
    irq      (S x 16 a head tile, 32 columns of its heads a task): the attention's PV and
             split combine (``attention.py``), then the inverse RoPE of each
             head's tail, group-32 FP8 of the fp32 result (aiter
             ``inverse_rope_group_quant``: amax floored at AMAX_FLOOR, the ceil code,
             the hardware scaled convert) -> mailbox XO
    wo_a     (64, 32 rows: two tiles, K split 4 each): the grouped FP8 GEMV (8
             heads a group) -> bf16 -> ATOM ``quantize_fp8`` of the 32 (one
             group: the ceil code, floor AMAX_FLOOR) -> X8B, X8BS
    wo_b     (320, 16 rows): FP8 GEMV -> the rank's bf16 partial -> pushed to
             every rank's ATTN region (system scope)
    slice    (160): the TP partials of its 32 columns summed as the all-reduce
             the original path runs sums them (fp32, in rank order 0 .. TP - 1;
             bf16) -- the attention output -- folded into the residual; then
             the FFN seam as in K1
    norm, gate: ffn_norm -> ``normed`` (the MoE input), then the FFN gates

Token parallel (``tok_par``, S a multiple of TP): wo_b pushes a token's partial
to its owner alone (rank r owns rows r S/TP ..: a reduce-scatter), and the
slice, gate and norm run on this rank's tokens (``own_view``); the caller
gathers the normed rows (``layer_post``). The sums are the all-reduce's, in
the same order, so every output is the same to the bit.

A selecting layer's indexer (``index_score.py``) runs first in this launch;
before it stay the compressor and each token's window metadata
(``step_meta.write_step_meta``).
"""

import functools
from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from atom.models.deepseek_v41.mono import attention_plan as aplan
from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.config import WOA_WARM_MAX_SHARE
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import mla_rowgroup_stage
from atom.models.deepseek_v41.mono.kernels.attention import (
    MERGE_OUT_WORDS,
    MERGE_P_WORDS,
    MERGE_STAT_WORDS,
    MERGE_SUM_WORDS,
    MERGE_TREE_WORDS,
    MERGE_V_WORDS,
    Q_LDS_WORDS,
    SCORE_LDS_WORDS,
    SCORE_Q_WORDS,
    SLICE,
    merge_heads,
    merge_slices,
    merge_task,
    merge_tasks,
    only_live,
    score_tasks,
    stage_attn_merge,
    stage_attn_score,
    tile_head,
)
from atom.models.deepseek_v41.mono.kernels.attention import (
    scratch_pairs as attention_pairs,
)

# helpers the kernel calls are imported by name: FlyDSL keys a build by the
# source of the same-directory functions it names, never through a module
from atom.models.deepseek_v41.mono.kernels.attn_pre import (
    EPI_GROUPS,
    EPI_THREADS,
    MAX_TOKENS,
    TILE,
    epi_view,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    gemv_fp8_tile_accs,
    ld_bf,
    lds_row,
    lds_struct,
    lds_union,
    plus,
    poll_copy,
    slice_prefetch,
    stage_gate,
    stage_norm,
    stage_slice,
    strided_span,
    tile_rows,
    tile_tasks,
    token_tiles,
)
from atom.models.deepseek_v41.mono.kernels.debug import mailbox
from atom.models.deepseek_v41.mono.kernels.dims import (
    HEAD_TILE,
    WOA_ROWS,
    Dims,
)
from atom.models.deepseek_v41.mono.kernels.index_score import (
    PER_THREAD as SEL_PER_THREAD,
)
from atom.models.deepseek_v41.mono.kernels.index_score import (
    SEL_RADIX_WORDS,
    run_indexer,
)
from atom.models.deepseek_v41.mono.kernels.index_score import (
    scratch_aliases as index_aliases,
)
from atom.models.deepseek_v41.mono.kernels.index_score import (
    scratch_pairs as index_pairs,
)
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    PeerKey,
    WriterGroup,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.kernels.token_par import own_view
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.models.deepseek_v41.mono.step_meta import KMETA
from atom.mono.device.gemv import acc_sum, acc_word
from atom.mono.device.kernargs import stage_args
from atom.mono.device.lane_max import lane_amax
from atom.mono.device.mx import clamp_fp8, quantize_fp8_code
from atom.mono.device.numa import region_addrs
from atom.mono.device.ops import (
    CM_DEV,
    bf16_round,
    fp8_pack4,
    kernel_symbol,
    lane_gather,
    launcher,
    ld_i32,
    pin_v,
    rsrc,
    st_dev,
    traced,
    xshfl,
)
from atom.mono.device.ranks import group_view, sum_partials
from atom.mono.device.ring_gemv import (
    CODES_STEP,
    RingGeometry,
    RingTokens,
    RingWeights,
    ring_gemv,
    ring_layout,
)
from atom.mono.device.select import lds_topk_words
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import preg, publish
from atom.mono.plan.build_key import key_tuple, parallel_tag
from atom.mono.plan.execution import (
    BLOCKS,
    THREADS,
    WAVES,
    XCDS,
    first_task,
    round_unit,
)
from atom.mono.plan.layout import pair_layout
from atom.mono.plan.shard import Tiles, own_count
from atom.mono.plan.trace import enter_stage
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.kernels import builds

HEAD_DIM, ROPE = k1.HEAD_DIM, k1.ROPE
HIDDEN = k1.HIDDEN
ROWS = k1.ROWS
# wo_a's K order: the first WOA_SPLIT_K waves of a 32-row task's two tiles take
# one contiguous K range each, summed in wave order. Picked for speed: the
# original's own split need not be matched
WOA_SPLIT_K = WAVES * ROWS // WOA_ROWS
_SEL = lds_topk_words(SEL_PER_THREAD)
SEL_KEYS, SEL_HIST, SEL_BUF = _SEL["keys"], _SEL["hist"], _SEL["buf"]
WOB_TASKS = HIDDEN // ROWS  # 320
# past one token tile (TP 1: two K parts) a K part of wo_b runs in WOB_HALVES
# halves on a pair of CTAs (``stage_wob_ring``): every CTA a half of WOB_LIVE
# tasks, a consumer wave each
WOB_HALVES = 2
WOB_GROUPS = BLOCKS // (2 * WOB_HALVES)
WOB_LIVE = WOB_TASKS // WOB_GROUPS
# ``stage_wob_ring``'s ``ring_gemv``: WOB_RING stages of a K step each, read
# WOB_SYNC steps a barrier, a consumer's weight loads WOB_W_AHEAD steps ahead
WOB_RING = 12
WOB_SYNC = 4
WOB_W_AHEAD = 8
# up to this many rows past one token tile wo_b runs a pair of tasks a CTA on
# every token (``wob_pairs_tiles``)
WOB_PAIRS_MAX = 24
# ``stage_woa_resident``'s ``ring_gemv``: WOA_RING stages of a K step each,
# read WOA_SYNC steps a barrier (all but one group's in flight), a consumer's
# weight loads WOA_W_AHEAD K steps ahead
WOA_RING = 20
WOA_SYNC = 4
WOA_W_AHEAD = 8

GATE0 = k1.SLICES
NORM0 = GATE0 + 8
_CURRENT_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class AttnPostBuild:
    tokens: int
    # the indexer's largest column bound (max_model_len): its mailbox regions and
    # merge levels (``index_plan``); 0 builds no indexer
    index_bound_max: int = 0
    # the index plane is FP4: its scorer is ``index_score_fp4`` (``iqs``,
    # ``pscale`` and the FULL layers' task plan ``iplan``)
    index_fp4: bool = False
    # FP4 keys in OPUS 64-row groups; the query remains Mono's own layout.
    index_mfma: bool = False
    # the TP size: every width a rank holds (``Dims``)
    tp: int = 4
    timeline: bool = field(default=False, metadata={"sym": "tl"})
    # ``ATOM_MONO_DEBUG``: bounded mailbox waits recording at this scratch
    # offset (``debug``); -1 is the normal build
    diag_off: int = -1
    # token parallel: wo_b's partials go to each token's owner rank only (a
    # reduce-scatter), and the slice, gate and norm run on this rank's tokens
    # (``own_view``); the caller gathers the normed rows
    tok_par: bool = False
    # the pool's rows are MXFP8: QK on FP8 (q quantized by the original path's
    # rule), PV on the rows dequantized (``attention``)
    kv_fp8: bool = False
    # the regions kept in two copies, one on each I/O die (``numa_plan``); the
    # scratch's calibration word that picks a CTA's copy is the ``numa_word``
    # argument, measured at run time
    numa: str = ""
    # the attention's keys include a selection (its first ``index_plan.TOPK``
    # slots, ``attention_plan.selection_slots``); False: window keys alone,
    # every slot the window's (the DSpark draft: window and block)
    attn_sel: bool = True
    # a request's step rows form a block every row of which sees all of it
    # (the DSpark draft's, its width): a row's keys run past its own, through
    # the block's last row (``attention._new_rows``); 0: causal (the target)
    block_rows: int = 0
    # the attention core is ``sparse_mla_rowgroup``'s, a stage of this launch
    # (``mla_rowgroup_stage``): the indexer, then a unit a CTA into the XO / XOS
    # regions (plain rows: row-major [token][head x dim] E4M3, [token][(head x
    # dim) / 32] E8M0 bytes) and its flag, which wo_a (its tasks from CTA 0)
    # polls before it reads them
    attn_mla_rowgroup: bool = False
    # a layer's window ring slots: a window position's ring slot is it modulo
    # these. A plan's builds take the deployment's (``build_plan.pool_layout``:
    # the window and the drafted rows); the default V4.1's window alone
    ring_slots: int = 128

    def __post_init__(self):
        assert self.attn_sel or not self.index_bound_max, "window-only keys select none"

    @property
    def peer(self) -> PeerKey:
        """The peer layout of a K2a launch of its own (check mode, which
        refuses DP attention). In its layer's launch it takes the layer's
        (``LayerPostBuild.peer``)."""
        return PeerKey.of(self.tokens, self.tp)

    @property
    def woa_warm(self) -> bool:
        """The rowgroup units' wo_a weights warmed in L2 (``woa_warms``)."""
        if not self.attn_mla_rowgroup:
            return False
        d = Dims(self.tp)
        n = mla_rowgroup_stage.cta_count(self.tokens, d.heads)
        return woa_warms(
            self.tokens, d, self.attn_mla_rowgroup, n, self.index_bound_max > 0
        )

    @property
    def score0(self) -> int:
        """The score stage's first CTA, from which the attention chain (merge,
        wo_a, wo_b, seam F, K2b) is laid out: past the indexer's last list
        level, a task a token from CTA 0 (``index_score._run_tree``), whose
        CTAs end with the selection."""
        if self.index_bound_max == 0:
            return 0
        return self.tokens // self.tp if self.tok_par else self.tokens

    @property
    def index_split(self) -> bool:
        """The FULL layers' long rows split over the TP ranks
        (``index_plan.row_shares``; ``index_score.stage_imerge``): the FP4
        plane's walk plan carries the shares, a token-parallel launch selects
        its own rows instead."""
        return (
            self.index_fp4
            and not self.tok_par
            and self.index_bound_max > ip.SPLIT_FROM
            and ip.split_tp(self.tp)
        )

    @property
    def index_prefilter(self) -> bool:
        """A FULL row past ``TOPK`` blocks ranks only its ``TOPK`` best
        blocks' rows (``index_plan.prefilters``; ``index_score.run_indexer``)
        on a step that prefilters (``index_plan.prefilter_step``, in the
        step's plan), else every row the whole-row tree's: the FP4 plane's
        scorer writes its block keys on such a step. DP attention's builds
        (TP 1), whose step plan covers every row a rank selects (the word is
        one step's choice over them, ``step_meta.write_step_meta``): a TP
        build's rows split over the ranks or selected by their owner keep the
        whole-row tree."""
        return (
            self.index_fp4
            and self.tp == 1
            and not self.tok_par
            and self.index_bound_max > ip.PREFILTER_COLS
        )


# the per-token arguments the token-parallel stages read and write
K2A_OWN = (
    "res_in", "res_out", "pre_in", "post_in", "comb_in", "pre_out", "post_out",
    "comb_out", "normed",
)  # fmt: skip


# each later stage's arguments in the layer kernel (``kernargs.stage_args``):
# wo_a's, wo_b's and seam F's (slices, norm) weight addresses each read a
# stage ahead, before the wait into it, so the stage's weights issue as the
# wait ends (the FFN gates': ``k1.GATE_ARGS``). The indexer reads its own
# (``index_score_fp4.SCORE4_ARGS``, ``index_score.TREE_ARGS``) on a copy of
# the context; the attention core (score / merge, rowgroup units) keeps the
# kernel's parameters: its own descriptors and loop state hold the SGPR
# budget, a read there would be spilled at once
WOA_ARGS = ("woa", "woa_s")
WOB_ARGS = ("wob", "wob_s")
SEAM_F_ARGS = ("res_in", "post_in", "comb_in", "pre_in", "hc_fn", "attn_w", "res_out")


# ``timeline`` stamps: kernel start, then the end of each stage's task loop
TL_STAGES = (
    "index",
    "attn_score",
    "irq",
    "wo_a",
    "wo_b",
    "slice",
    "norm",
    "gate",
)
TL_POINTS = 1 + len(TL_STAGES)


ABI = KernelAbi(
    (
        "iact", "iq", "iw", "plane", "iqs", "pscale", "iplan", "itab", "itab_stride",
        "itab_len", "ibatch", "ishift", "ibound",
        "ilog", "isel", "icand", "ilift", "iprod", "ibmax",
        "irow", "ixsel", "sbound",
        "q", "pool", "pool_scale", "window", "window_scale", "sel", "kmeta", "table", "rows_per_page", "page_rows",
        "main_off", "ring_off", "sink", "pos", "cos", "sin",
        "woa", "woa_s", "wob", "wob_s",
        "res_in", "post_in", "comb_in", "pre_in", "hc_fn", "hc_scale", "hc_base",
        "ffn_w", "res_out", "post_out", "comb_out", "pre_out", "normed",
        "scratch", "numa_word", "sym", "peers", "rank", "layer", "tl",
    )
)  # fmt: skip

# the KV planes the attention reads (``check_kv_planes``): an MXFP8 cache's
# window on every layer (a masked or absent key reads ring row 0), its pool
# only on a layer that selects; a BF16 cache's one pool
KV_PLANES = ("window", "window_scale")
KV_SELECTED_PLANES = ("pool", "pool_scale")


def check_kv_planes(args: dict, selects: bool, kv_fp8: bool) -> None:
    """Refuse K2a arguments that leave a KV plane the attention reads at
    address 0 (a window-only layer's pool is a zero-row view: data_ptr 0)."""
    if kv_fp8:
        read = KV_PLANES + (KV_SELECTED_PLANES if selects else ())
    else:
        read = ("pool",)
    missing = [name for name in read if not args[name]]
    if missing:
        raise ValueError(f"K2a reads {missing} at address 0")


def scratch_layout(key: AttnPostBuild) -> dict[str, tuple[int, int]]:
    tokens, index_bound_max, d = key.tokens, key.index_bound_max, Dims(key.tp)
    base = k1.scratch_layout(tokens)
    pairs = {
        "xo": tokens * d.xo_words,
        "xos": tokens * d.heads * HEAD_DIM // 32,
    } | attention_pairs(tokens, d)
    if x8b_plain(tokens, d):
        # wo_a's output as plain words and a (task, tile) flag
        pairs |= {
            "x8p": tokens * d.yb_words // 2,
            "x8ps": tokens * d.o_rows // 32 // 2,
            "woaf": d.woa_tasks * len(token_tiles(tokens)),
            # wo_b's first K halves' C (``wob_ring_out``), a CTA pair's
            # WOB_LIVE tasks on every tile, and a pair's flag
            "wobh": wob_half_word(WOB_GROUPS * d.wob_parts, 0, 0, tokens) // 2,
            "wobhf": WOB_GROUPS * d.wob_parts,
        }
    else:
        # tagged pairs
        pairs |= {"x8b": tokens * d.yb_words, "x8bs": tokens * d.o_rows // 32}
    if index_bound_max:
        pairs |= index_pairs(tokens, index_bound_max, key.tok_par)
    if key.attn_mla_rowgroup:
        pairs.update(mla_rowgroup_stage.scratch_pairs(tokens, d.heads))
    out = {name: base[name] for name in ("lin", "lssq", "pmix", "x8", "x8s")}
    start = max(o + n for o, n in base.values())
    out |= pair_layout(pairs.items(), start=start)
    if key.index_prefilter:
        # the FULL rows' prefilter lists in the candidate blocks' regions
        out |= index_aliases(out, index_bound_max)
    return out


def scratch_bytes(key: AttnPostBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def attn_region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def merge0(s, tiles: Tiles, first):
    """The merge stage's first CTA: past the score tasks (from ``first``,
    ``AttnPostBuild.score0``) of the head ``tiles``."""
    return (first + score_tasks(s, tiles.count)[1]) % BLOCKS


def woa0(s, tiles: Tiles, first):
    """wo_a's first CTA: past the merge tasks, so no wo_a
    task waits behind a merge task to start its weights' loads."""
    return (merge0(s, tiles, first) + merge_tasks(s, tiles)) % BLOCKS


# ---------------------------------------------------------------- irq
@traced
def stage_attn_irq(c, task):
    """Merge task ``task`` (``attention.merge_task``): the decode attention's
    softmax, PV and combine (``stage_attn_merge``), then each of its slices'
    inverse RoPE and group-32 FP8 quant, a thread (head of the group, a pair of
    dims). A slice's RoPE table loads issue before its P V: they do not wait on
    it."""
    s = c["S"]
    tiles = c["d"].head_tiles
    mh = merge_heads(s, tiles)
    t, tile, head_group, sl0 = merge_task(task, s, tiles)
    slice_out = (
        lambda sl: irq_rope_loads(c, t, sl),
        lambda sl, rope: irq_slice(c, t, tile, head_group, sl, mh, rope),
    )
    stage_attn_merge(c, t, tile, head_group, sl0, mh, merge_slices(s, tiles), slice_out)


def irq_rope_loads(c, t, sl):
    """This thread's (cos, sin) of its dim pair in slice ``sl`` of token t (1, 0
    off the rotated tail): loads only."""
    a = c["args"]
    pos = ld_i32(a["pos"], 2 * t)
    d = sl * SLICE + c["tid"] % (SLICE // 2) * 2
    live = d >= HEAD_DIM - ROPE
    jj = fx.max((d - (HEAD_DIM - ROPE)) // 2, 0)
    return (
        live.select(ld_bf(a["cos"], pos * k1.HALF + jj), fx.Float32(1.0)),
        live.select(ld_bf(a["sin"], pos * k1.HALF + jj), fx.Float32(0.0)),
    )


@traced
def irq_slice(c, t, tile, head_group, sl, mh, rope):
    """Token t, heads ``mh`` head_group .. of a head tile, dims 64 sl .. (the merge's
    ``att["out"]`` [head][64], the dims' ``rope`` (cos, sin):
    ``irq_rope_loads``) -> inverse RoPE, group-32 FP8 quant -> XO / XOS: a
    thread (head, dim pair), a group 16 lanes."""
    tid, dims = c["tid"], c["d"]
    if const_expr(merge_slices(c["S"], dims.head_tiles) > 1):
        # the slice's lane math at its puts, not every slice's held from the
        # task's first
        tid = pin_v(tid)
    pairs = SLICE // 2
    mine = tid < mh * pairs
    h = fx.min(tid, mh * pairs - 1) // pairs
    head, live = tile_head(dims, tile, head_group * mh + h)
    mine = only_live(mine, live)
    tt = tid % pairs
    d = sl * SLICE + tt * 2
    out = c["att"]["out"] + h * SLICE
    e = fx.ptr_load(out + tt * 2)
    o = fx.ptr_load(out + (tt * 2 + 1))
    cs, sn = rope
    # inverse rotation, kept fp32 (bf16 products are exact: any contraction agrees)
    e1 = e * cs + o * sn
    o1 = o * cs - e * sn
    amax = lane_amax(fx.max(abs(e1), abs(o1)), 16)
    code, inv = quantize_fp8_code(amax)
    # this thread's two bytes and its neighbour's make a word (4 dims)
    q0, q1 = clamp_fp8(e1 * inv), clamp_fp8(o1 * inv)
    n0, n1 = xshfl(q0, 1), xshfl(q1, 1)
    w = fp8_pack4(q0, q1, n0, n1)
    if mine & (tt % 2 == 0):
        c["put_words"](c["xo"], t * dims.xo_words + (head * HEAD_DIM + d) // 4, [w])
    if mine & (tt % 16 == 0):
        c["put"](
            c["xos"],
            t * (dims.heads * HEAD_DIM // 32) + (head * HEAD_DIM + d) // 32,
            code,
        )


def pad_row(kmeta, t):
    """Whether row t of this rank's step is a pad (no request: a batch id < 0,
    a window count of 0, ``step_meta.write_step_meta``): every rank of a TP
    group reads the same."""
    return ld_i32(kmeta, t * KMETA + 1) == 0


@traced
def load_rows(
    c, words_mb, codes_mb, stride_w, words, stride_g, groups, part, xl, xsl,
    t0=0, n=None,
):  # fmt: skip
    """Tokens t0 .. t0 + n's (every token's by default) part ``part`` (words
    ``[part words, (part + 1) words)``) of a mailbox of rows ``stride`` words
    apart (and its codes), into LDS rows at the ``lds_row`` stride. ``n``
    traced (a tile a CTA picks at run time): a TILE-row copy of which only n
    rows are polled."""
    n = c["S"] if n is None else n
    rows = n if isinstance(n, int) else TILE
    poll_copy(
        c,
        c["tid"],
        THREADS,
        [
            (
                words_mb,
                strided_span(t0, stride_w, part, words, words),
                rows * words,
                xl,
                words,
            ),
            (
                codes_mb,
                strided_span(t0, stride_g, part, groups, groups),
                rows * groups,
                xsl,
                groups,
            ),
        ],
        live=None if isinstance(n, int) else [n * words, n * groups],
    )
    gpu.barrier()


@traced
def stage_woa(c, task, ops, t0=0, n=None):
    """Rows 32 task .. of wo_a (two tiles, ``woa_loads``' operands) -> bf16 ->
    ATOM ``quantize_fp8`` of the 32 (one group: amax floored AMAX_FLOOR, the ceil
    code) -> X8B / X8BS, wo_b's input; the token tile from ``t0`` (its x in
    LDS)."""
    red, d = c["red"], c["d"]
    n = c["S"] if n is None else n
    split = WOA_SPLIT_K
    gemv_fp8_mfmas(c, d.group_k, c["xl"], c["xsl"], red, ops, split, tiled=True, rows=n)
    gpu.barrier()
    woa_epilogue(c, task, t0, n, red, split * 64 * 4, tuple(range(split)))


@traced
def woa_epilogue(c, task, t0, n, red, rg_words, waves, flag=True):
    """``stage_woa``'s rows of task ``task`` on tokens t0 .. t0 + n from their
    partial C: row group r's at ``red`` + r ``rg_words`` (``acc_word``'s layout),
    summed over ``waves``. ``flag`` false: plain words (``x8b_plain``) without
    the tile's flag, which the caller publishes."""
    tid, d = c["tid"], c["d"]
    # thread (t, row): a token's 32 rows are 32 lanes of one wave
    mine = tid < WOA_ROWS * n
    tl = fx.min(tid // WOA_ROWS, n - 1)
    t = plus(t0, tl)
    row = tid % WOA_ROWS
    tile = row // ROWS
    y = fx.Float32(
        acc_sum(red + tile * rg_words, row % ROWS, tl, waves).to(fx.BFloat16)
    )
    code, inv = quantize_fp8_code(lane_amax(abs(y), 32))
    q = clamp_fp8(y * inv)
    # rows row .. row + 3 (row a multiple of 4) make a word
    lane = c["lane"]
    w = fp8_pack4(
        q,
        *[
            lane_gather(q.bitcast(fx.Int32), fx.min(lane + k, 63)).bitcast(fx.Float32)
            for k in (1, 2, 3)
        ],
    )
    word_at = t * d.yb_words + (task * WOA_ROWS + row) // 4
    code_at = t * (d.o_rows // 32) + task
    if const_expr(x8b_plain(c["S"], d)):
        # plain words, then the (task, tile)'s flag (``wob_ready`` polls)
        if mine & (row % 4 == 0):
            st_dev(w, c["x8p"].base, c["x8p"].at(word_at))
        if mine & (row == 0):
            st_dev(code, c["x8ps"].base, c["x8ps"].at(code_at))
        if const_expr(flag):
            tiles = len(token_tiles(c["S"]))
            publish(c["put"], c["woaf"], task * tiles + (t0 >> 4), 1, tid == 0)
        return
    if mine & (row % 4 == 0):
        c["put_words"](c["x8b"], word_at, [w])
    if mine & (row == 0):
        c["put"](c["x8bs"], code_at, code)
    gpu.barrier()


@traced
def woa_tile(c, task, ops, t0, n):
    """wo_a task ``task`` (``woa_loads``' ``ops``) on tokens t0 .. t0 + n: its
    group's attention output rows into LDS (plain under ``attn_mla_rowgroup``:
    ``load_unit_rows``), then ``stage_woa``."""
    d = c["d"]
    g = task // (d.woa_tasks // d.groups)
    if const_expr(c["attn_mla_rowgroup"]):
        load_unit_rows(c, g, t0, n)
    else:
        load_rows(
            c, c["xo"], c["xos"], d.xo_words, d.group_k // 4,
            d.heads * HEAD_DIM // 32, d.group_k // 32, g, c["xl"], c["xsl"], t0, n,
        )  # fmt: skip
    stage_woa(c, task, ops, t0, n)


def woa_resident(s, d, rows_in) -> bool:
    """Whether wo_a runs its task on every token at once (``stage_woa_resident``):
    the attention's output plain rows (``AttnPostBuild.attn_mla_rowgroup``), a
    task a CTA (TP 1), past one token tile."""
    return rows_in and d.woa_tasks == BLOCKS and len(token_tiles(s)) > 1


def woa_xcd_task(bid, d):
    """``woa_resident``'s task of CTA ``bid``: group g's on XCD g, so the
    group's rows, which each of its CTAs reads whole, fill one XCD's L2 and
    not every XCD's."""
    assert d.groups == XCDS and d.woa_tasks == BLOCKS
    return bid % XCDS * (BLOCKS // XCDS) + bid // XCDS


# 16-byte loads a thread in flight a batch of ``woa_l2_warm``
WARM_BATCH = 8


def woa_warm_share(n) -> int:
    """``woa_l2_warm``'s tasks a CTA past the units' ``n`` CTAs: its XCD's
    unit CTAs over its CTAs without a unit (0: the units take every CTA)."""
    units, idle = n // XCDS, (BLOCKS - n) // XCDS
    return -(-units // idle) if idle else 0


def woa_warms(s, d, rows_in, n, index) -> bool:
    """Whether the resident ring's weights are warmed (``woa_l2_warm``): a
    share of at most the layer's ``WOA_WARM_MAX_SHARE`` (``index``: the build
    runs the indexer) tasks a CTA; past it the warm-up itself is late."""
    share = woa_warm_share(n)
    return woa_resident(s, d, rows_in) and 0 < share <= WOA_WARM_MAX_SHARE[index]


@traced
def woa_l2_warm(c, n):
    """``attn_mla_rowgroup`` on the resident ring: a CTA past the units' ``n``
    CTAs reads, while the units run, the wo_a weights of its XCD's unit CTAs'
    tasks once (a share each, ``woa_warm_share``; ``woa_xcd_task``), folded
    into an LDS word: the units' CTAs' rings then read them from the XCD's
    L2."""
    d, tid, bid = c["d"], c["tid"], c["bid"]
    per_xcd = BLOCKS // XCDS
    units = n // XCDS
    share = woa_warm_share(n)
    words = WOA_ROWS // ROWS * d.group_k * 4
    rounds = words // (THREADS * 4)
    r_w = rsrc(c["args"]["woa"])
    if bid >= n:
        x, i = bid % XCDS, (bid - n) // XCDS
        acc = fx.Int32(0)
        for j in range_constexpr(share):
            jj = fx.min(i * share + j, units - 1)
            at = (x * per_xcd + jj) * words + tid * 4
            for b in range_constexpr(0, rounds, WARM_BATCH):
                vs = [
                    fx.Vector(
                        bo.buffer_load(
                            r_w, at + (b + r) * THREADS * 4, vec_width=4, dtype=T.i32
                        )
                    )
                    for r in range(min(WARM_BATCH, rounds - b))
                ]
                for v in vs:
                    for q in range_constexpr(4):
                        acc = acc ^ v[q]
        fx.ptr_store(acc, c["xl"] + tid)


def woa_ring_geometry(s, d) -> RingGeometry:
    """``stage_woa_resident``'s ``ring_gemv``: the task's row groups a
    consumer each over its group's K, a C slot a (token tile, row group) past
    the GEMV's regions."""
    rgs = WOA_ROWS // ROWS
    return RingGeometry(
        k=d.group_k, rows=s, consumers=rgs, ring=WOA_RING, sync=WOA_SYNC,
        w_ahead=WOA_W_AHEAD, out_words=len(token_tiles(s)) * rgs * 64 * 4,
    )  # fmt: skip


def woa_resident_words(s, d) -> int:
    """LDS words of ``stage_woa_resident`` (its ring)."""
    return ring_layout(woa_ring_geometry(s, d)).words


def ring_c_at(slot, consumers, lane, tile, rg):
    """This lane's C quad of row group ``rg`` on token tile ``tile`` in a
    ``ring_gemv`` caller's slots from ``slot`` (``acc_word``'s layout of one
    wave a slot), which the epilogue (``woa_epilogue``, ``wob_push``) reads as
    one wave's."""
    return slot + ((tile * consumers + rg) * 256 + acc_word(0, lane // 16, lane % 16))


def ring_store_c(slot, consumers, lane, tile, rg, acc):
    """A ``ring_gemv`` ``out`` (wo_a's): the C quad into its slot
    (``ring_c_at``)."""
    fx.ptr_store(acc, ring_c_at(slot, consumers, lane, tile, rg))


def stage_woa_resident(c, task, tiles):
    """``woa_resident``: wo_a task ``task``'s two row groups on every token tile
    [(t0, n)], as one ``ring_gemv``: a row group
    a consumer wave, the whole K in order on every tile, no wave summing
    another's partials; the group's attention output rows (E4M3, the
    ``attn_mla_rowgroup`` units', once their flags are up, read past the XCD's
    L2) stream through the ring, their codes and the task's in panels.
    Then each (tile, row group)'s C in its slot and the tiles' epilogues after
    one barrier."""
    d, s, tid = c["d"], c["S"], c["tid"]
    a, k = c["args"], d.group_k
    g = task // (d.woa_tasks // d.groups)
    geo = woa_ring_geometry(s, d)
    rgs = geo.consumers
    row = d.heads * HEAD_DIM  # a token's E4M3 bytes; a code each 32
    mla_rowgroup_stage.await_units(c, c["key"], g, 0, s)
    xo, xos = mla_rowgroup_stage.rows_in(c)
    tokens = RingTokens(
        rows=rsrc(xo, s * row), stride=row, k0=g * k,
        codes=rsrc(xos, s * row // 32), code_stride=row // 32,
        code_k0=g * (k // 32), aux=CM_DEV,
    )  # fmt: skip
    weights = RingWeights(
        rows=rsrc(a["woa"]),
        row_base=lambda rg: (task * rgs + rg) * (k * 4),
        codes=rsrc(a["woa_s"]),
        code_base=lambda panel: task * (k // 32),
    )
    slot = fx.recast_iter(fx.Float32, c["xl"]) + ring_layout(geo).out
    out = functools.partial(ring_store_c, slot, rgs, c["lane"])
    ring_gemv(geo, tokens, weights, c["xl"], tid, c["lane"], out)
    gpu.barrier()
    assert x8b_plain(s, d)
    for j, (t0, n) in enumerate(tiles):
        woa_epilogue(c, task, t0, n, slot + j * rgs * 256, 256, (0,), flag=False)
    # every tile's flag after one drain of the tiles' words (a flag a thread)
    first = task * len(tiles)
    publish(
        c["put"], c["woaf"], first + fx.min(tid, len(tiles) - 1), 1, tid < len(tiles)
    )


@traced
def load_unit_rows(c, g, t0, n):
    """``load_rows`` of group g from the attention's plain MXFP8 rows
    (``mla_rowgroup_stage.rows_in``: E4M3 [token][head x dim], E8M0 bytes
    [token][(head x dim) / 32]) this launch's units write (``attn_mla_rowgroup``:
    their flags awaited, then loads past the XCD's L2), into the same LDS rows
    (a code a word)."""
    d, tid = c["d"], c["tid"]
    rows = n if isinstance(n, int) else TILE
    words, groups = d.group_k // 4, d.group_k // 32
    row_words, row_codes = d.heads * HEAD_DIM // 4, d.heads * HEAD_DIM // 32
    xo, xos = mla_rowgroup_stage.rows_in(c)
    x, xs = rsrc(xo), rsrc(xos)
    cm = CM_DEV
    mla_rowgroup_stage.await_units(c, c["key"], g, t0, n)
    quads = words // 4
    for i in range_constexpr(-(-rows * quads // THREADS)):
        q = tid + THREADS * i
        j = q // quads
        if (q < rows * quads) & (j < n):
            at = plus(t0, j) * row_words + g * words + q % quads * 4
            v = fx.Vector(
                bo.buffer_load(x, at, vec_width=4, dtype=T.i32, cache_modifier=cm)
            )
            fx.ptr_store(v, c["xl"] + (j * lds_row(words) + q % quads * 4))
    code_words = groups // 4
    for i in range_constexpr(-(-rows * code_words // THREADS)):
        q = tid + THREADS * i
        j = q // code_words
        if (q < rows * code_words) & (j < n):
            at = (plus(t0, j) * row_codes + g * groups) // 4 + q % code_words
            w = fx.Int32(
                bo.buffer_load(xs, at, vec_width=1, dtype=T.i32, cache_modifier=cm)
            )
            for k in range_constexpr(4):
                slot = j * lds_row(groups) + q % code_words * 4 + k
                fx.ptr_store((w >> (8 * k)) & 0xFF, c["xsl"] + slot)
    gpu.barrier()


def woa_loads(c, task):
    a = c["args"]
    split = WOA_SPLIT_K
    return gemv_fp8_loads(
        c, a["woa"], a["woa_s"], c["d"].group_k, task * (WOA_ROWS // ROWS), split,
        tiled=True,
    )  # fmt: skip


def wob_loads(c, task, part=0):
    """wo_b task ``task``'s weight operands over K part ``part``
    (``Dims.wob_parts``)."""
    a, d = c["args"], c["d"]
    if const_expr(d.wob_parts == 1):
        return gemv_fp8_loads(c, a["wob"], a["wob_s"], d.o_rows, task)
    return gemv_fp8_loads(
        c, a["wob"], a["wob_s"], d.wob_k, task,
        k_row=d.o_rows, k0=part * d.wob_k,
    )  # fmt: skip


def load_wob_rows(c, part, t0, n):
    """wo_b's input over K part ``part`` (X8B / X8BS) of tokens t0 .. t0 + n
    into LDS ``xl`` / ``xsl``."""
    d = c["d"]
    load_rows(
        c, c["x8b"], c["x8bs"], d.yb_words, d.wob_k // 4,
        d.o_rows // 32, d.wob_k // 32, part, c["xl"], c["xsl"], t0, n,
    )  # fmt: skip


def stage_wob(c, task, ops, t0=0, n=None, part=0):
    """Rows 16 task .. of wo_b over K part ``part`` (``wob_loads``' operands)
    -> this rank's bf16 partial of the part, pushed to every rank (token
    parallel: to the token's owner) as source ``rank parts + part``; the token
    tile from ``t0`` (its x in LDS)."""
    wob_mfma(c, ops, n)
    wob_push(c, task, t0, n, part)
    gpu.barrier()


@traced
def stage_wob_adjacent_pair(c, pair):
    """wo_b tasks 2 pair, 2 pair + 1 on this CTA (none past WOB_TASKS / 2)."""
    if pair < WOB_TASKS // 2:
        pair_tasks = [2 * pair, 2 * pair + 1]
        pair_ops = [wob_loads(c, t) for t in pair_tasks]
        load_wob_rows(c, 0, 0, c["S"])
        stage_wob_pair(c, pair_tasks, pair_ops, True, 0)


def wob_to_owner(c) -> bool:
    """Whether wo_b pushes a partial to one rank only (``wob_push``): a
    column's to its owner (a sharded seam F) or a token's (token parallel)."""
    return c["shard_f"] or c["tok_par"]


def gates_past_units(units_end, rows) -> bool:
    """Whether the layer kernel's seam A gates (``rows`` of them, a CTA each)
    fit on the CTAs past the rowgroup units' (``units_end``; 0: none)."""
    return units_end > 0 and units_end + rows <= BLOCKS


def seam_a_gates0(s, d, to_owner, first, units_end=0, rows=0) -> int:
    """The layer kernel's first CTA of seam A's gates, which only seam F
    reads: with the rowgroup units, the CTAs past them where its ``rows`` fit
    (``gates_past_units``: there they run before the units' wait, on a unit's
    CTA a gate ends past the unit, the CTA's wo_a with it); else, after the
    merge, a CTA without a wo_a task -- seam F's first slice CTAs in the
    one-tile ring (``seam_rot``: no wo_a / wo_b task there); with every
    token's wo_b pairs, which wrap onto wo_a's CTAs, the CTAs past wo_a's
    units (wo_b's, which wait for wo_a anyway); else ``GATE0``."""
    if gates_past_units(units_end, rows):
        return units_end
    tiles = len(token_tiles(s))
    if tiles > 1 and wob_pairs_tiles(s, d, to_owner):
        return (woa0(s, d.head_tiles, first) + d.woa_tasks * tiles) % BLOCKS
    rot = seam_rot(s, d, to_owner, first)
    return rot if rot > 0 else GATE0


def x8b_plain(s, d) -> bool:
    """Whether wo_a hands wo_b its output as plain words (X8P / X8PS) and a
    (task, tile)'s flag (WOAF), not tagged pairs (X8B / X8BS): TP 1 past one
    token tile (``stage_wob_ring``), where every CTA reads every token's
    rows -- the pairs doubled their bytes and polls."""
    return d.wob_parts == 2 and len(token_tiles(s)) > 1


def wob_pairs_tiles(s, d, to_owner) -> bool:
    """Past one token tile, whether wo_b runs a pair of tasks a CTA on every
    token: where a partial goes to one rank only (``to_owner``:
    ``wob_to_owner``; to every rank, the (tile, task) units), up to
    ``WOB_PAIRS_MAX`` tokens, every token's input (one K part) in the LDS rows
    ``xl`` holds (a tile's wo_a group rows)."""
    return (
        to_owner and TILE < s <= WOB_PAIRS_MAX and d.wob_parts == 1
        and s * lds_row(d.wob_k // 4) <= TILE * lds_row(d.group_k // 4)
    )  # fmt: skip


@traced
def stage_wob_adjacent_pair_tiles(c, pair, tiles):
    """``stage_wob_adjacent_pair`` past one token tile: every token's rows in LDS,
    each K step's weight operands on every tile [(t0, n)] (each tile's chain
    in ``gemv_fp8_mfmas``' order: bits equal); then a tile at a time, the two
    tasks' partials through ``red``'s halves."""
    if pair < WOB_TASKS // 2:
        lane, wave, d = c["lane"], c["wave"], c["d"]
        tasks = [2 * pair, 2 * pair + 1]
        ops = [wob_loads(c, t) for t in tasks]
        load_wob_rows(c, 0, 0, c["S"])
        accs = gemv_fp8_tile_accs(c, d.wob_k, c["xl"], c["xsl"], ops, tiles)
        reds = [c["red"], c["red"] + WAVES * 64 * 4]
        for j, (t0, n) in enumerate(tiles):
            for i in range_constexpr(2):
                fx.ptr_store(
                    accs[i][j], reds[i] + acc_word(wave, lane // 16, lane % 16)
                )
            gpu.barrier()
            for i in range_constexpr(2):
                wob_push(c, tasks[i], t0, n, red=reds[i])
            gpu.barrier()


def wob_ring_geometry(s, d) -> RingGeometry:
    """``stage_wob_ring``'s ``ring_gemv``: a CTA's WOB_LIVE tasks a consumer
    each over its half of a K part, the token rows' codes copied with each
    stage's rows (X8PS, written in this launch a code a word: wo_a's CTAs
    storing a byte each into words they share slowed wo_a), a weight-code
    panel a task (a CTA's tasks lie WOB_GROUPS apart: no two share an MX
    block), a C slot a (token tile, task) past the GEMV's regions."""
    return RingGeometry(
        k=d.wob_k // WOB_HALVES, rows=s, consumers=WOB_LIVE, ring=WOB_RING,
        sync=WOB_SYNC, w_ahead=WOB_W_AHEAD, w_panels=WOB_LIVE,
        token_codes=CODES_STEP, code_bytes=4,
        out_words=len(token_tiles(s)) * WOB_LIVE * 64 * 4,
    )  # fmt: skip


def wob_ready(c, col0):
    """``stage_wob_ring``'s readiness hook (each producer wave once, before
    its first copy): the flags (WOAF) of the wo_a tasks of its K half (from
    wo_b column ``col0``) on every tile, a lane's share in one batch."""
    tiles = len(token_tiles(c["S"]))
    flags = c["d"].wob_k // WOB_HALVES // WOA_ROWS * tiles
    first = col0 // WOA_ROWS * tiles
    lane = c["lane"]
    c["poll"](
        [
            (c["woaf"], first + fx.min(lane + 64 * i, flags - 1), 1)
            for i in range(-(-flags // 64))
        ]
    )


def stage_wob_ring(c, unit, tiles):
    """TP 1 past one token tile (``x8b_plain``): wo_b's unit ``unit``, tasks
    g + k WOB_GROUPS on K half unit % 2 of part p (CTA pair unit // 2 = 2 g +
    p), as one ``ring_gemv``: a task a consumer
    wave, the half's K in order on every tile [(t0, n)]; every token's wo_a
    output of the half (X8P, written by every CTA's wo_a: the producers poll
    its flags once) streams through the ring, its codes (X8PS) with each
    stage. The first half's C goes to the second's CTA, which sums the two
    and pushes the part's partials (``wob_ring_out``, ``wob_ring_finish``)."""
    d, s, a, lane = c["d"], c["S"], c["args"], c["lane"]
    assert d.wob_parts * WOB_HALVES * WOB_GROUPS == BLOCKS
    assert WOB_LIVE * WOB_GROUPS == WOB_TASKS
    half, pair = unit % WOB_HALVES, unit // WOB_HALVES
    part, g = pair % d.wob_parts, pair // d.wob_parts
    tasks = [g + WOB_GROUPS * k for k in range(WOB_LIVE)]
    k, row = d.wob_k // WOB_HALVES, d.o_rows  # a token's E4M3 bytes
    col0 = part * d.wob_k + half * k  # the half's first column

    def task(i):
        # consumer / weight panel i's task
        return g + WOB_GROUPS * i

    x8p, x8ps = c["x8p"], c["x8ps"]
    tokens = RingTokens(
        rows=rsrc(x8p.base, x8p.limit(s * row)), stride=row, k0=x8p.offset + col0,
        # a code word each 32 columns
        codes=rsrc(x8ps.base, x8ps.limit(s * row // 8)), code_stride=row // 8,
        code_k0=x8ps.offset + col0 // 8, aux=CM_DEV,
    )  # fmt: skip
    weights = RingWeights(
        rows=rsrc(a["wob"]),
        row_base=lambda w: task(w) * (row * 4) + col0 * 4,
        codes=rsrc(a["wob_s"]),
        code_base=lambda p: task(p) // 2 * (row // 32) + col0 // 32,
    )
    geo = wob_ring_geometry(s, d)
    slot = fx.recast_iter(fx.Float32, c["xl"]) + ring_layout(geo).out
    out = functools.partial(wob_ring_out, c, half, pair, slot)
    ready = functools.partial(wob_ready, c, col0)
    # wo_a's epilogue read its C slots in this LDS
    gpu.barrier()
    ring_gemv(geo, tokens, weights, c["xl"], c["tid"], lane, out, ready)
    wob_ring_finish(c, half, pair, part, tasks, slot, tiles)


def wob_half_word(pair, tile, task, s):
    """WOBH's first word of a first K half's C (``pair``'s ``task``-th task on
    ``tile`` of S = ``s`` rows): a wave's 64 lanes' quads (``wob_ring_out``)."""
    return ((pair * WOB_LIVE + task) * len(token_tiles(s)) + tile) * 64 * 4


@traced
def wob_ring_out(c, half, pair, slot, tile, consumer, acc):
    """``stage_wob_ring``'s ``ring_gemv`` ``out``: the first K half's C quad
    to WOBH (its CTA flags them after the GEMV), the second half's into its C
    slot."""
    if half == 0:
        word = wob_half_word(pair, tile, consumer, c["S"]) + c["lane"] * 4
        st_dev(acc, c["wobh"].base, c["wobh"].at(word))
    else:
        ring_store_c(slot, WOB_LIVE, c["lane"], tile, consumer, acc)


@traced
def wob_ring_finish(c, half, pair, part, tasks, slot, tiles):
    """``stage_wob_ring`` past its GEMV: the first K half's CTA flags its C
    (WOBHF); the second's consumers, once it is up, add it (a lane its own
    quad) into their C slots, then the part's partials are pushed side by
    side, unit u = (tile j, task k) from its C slot on thread group u %
    EPI_GROUPS (a (task, tile)'s EPI_THREADS, its own thread ids)."""
    if half == 0:
        publish(c["put"], c["wobhf"], pair, 1, c["tid"] == 0)
    else:
        wave, lane = c["wave"], c["lane"]
        if wave < WOB_LIVE:
            c["poll"]([(c["wobhf"], pair, 1)])
            quad = fx.Vector.make_type(4, fx.Float32)
            for j in range_constexpr(len(tiles)):
                word = wob_half_word(pair, j, wave, c["S"]) + lane * 4
                first = bo.buffer_load(
                    rsrc(c["wobh"].base), c["wobh"].at(word), vec_width=4,
                    dtype=T.f32, cache_modifier=CM_DEV,
                )  # fmt: skip
                at = ring_c_at(slot, WOB_LIVE, lane, j, wave)
                own = fx.Vector(fx.ptr_load(at, result_type=quad))
                fx.ptr_store(own + fx.Vector(first), at)
        gpu.barrier()
        group, ev = c["tid"] // EPI_THREADS, epi_view(c)
        units = [(j, k) for j in range(len(tiles)) for k in range(len(tasks))]
        for u, (j, k) in enumerate(units):
            if group == u % EPI_GROUPS:
                red = slot + (j * len(tasks) + k) * 64 * 4
                t0, n = tiles[j]
                wob_push(ev, tasks[k], t0, n, part, red=red, waves=(0,))
    gpu.barrier()


def seam_rot(s, d, to_owner, first) -> int:
    """Seam F's first CTA, and every later stage's placement turned by as much
    (the norm, the gate, K2b's): past wo_b's CTAs in the paired layout (one
    token tile, or every token's pairs: ``wob_pairs_tiles``) -- the ring wo_a,
    then wo_b, then the slices; else 0. ``first``: the score stage's first CTA
    (``AttnPostBuild.score0``)."""
    tiles = len(token_tiles(s))
    if (tiles == 1 and d.wob_parts == 1) or wob_pairs_tiles(s, d, to_owner):
        woa_units = d.woa_tasks * tiles
        woa = woa0(s, d.head_tiles, first)
        return (woa + woa_units + WOB_TASKS // 2) % BLOCKS
    return 0


@traced
def stage_wob_pair(c, tasks, ops, has_second, part):
    """A CTA's one or two wo_b tasks (``stage_wob``) on every token: the
    second's GEMV into ``red``'s upper half before the first's barrier, then
    both pushed -- the pair's MFMAs and row sums together, not one task's after
    the other's."""
    red2 = c["red"] + WAVES * 64 * 4
    gemv_fp8_mfmas(c, c["d"].wob_k, c["xl"], c["xsl"], c["red"], ops[0])
    if has_second:
        gemv_fp8_mfmas(c, c["d"].wob_k, c["xl"], c["xsl"], red2, ops[1])
    gpu.barrier()
    wob_push(c, tasks[0], part=part)
    if has_second:
        wob_push(c, tasks[1], part=part, red=red2)
    gpu.barrier()


def wob_mfma(c, ops, n=None):
    """``stage_wob``'s GEMV into LDS ``red``: once it is issued, the registers
    of ``ops`` are free for the next task's loads."""
    n = c["S"] if n is None else n
    gemv_fp8_mfmas(c, c["d"].wob_k, c["xl"], c["xsl"], c["red"], ops, rows=n)
    gpu.barrier()


@traced
def wob_push(c, task, t0=0, n=None, part=0, red=None, waves=None):
    """``stage_wob``'s row sums of ``red`` (LDS ``red`` by default) over
    ``waves`` (``acc_sum``'s: every wave's partial by default) pushed as
    source ``rank parts + part``; the caller's barrier frees ``red``."""
    s, tid, d = c["S"], c["tid"], c["d"]
    red = c["red"] if red is None else red
    n = s if n is None else n
    src = c["rank"] * d.wob_parts + part if d.wob_parts > 1 else c["rank"]
    if tid < ROWS * n // 2:
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
        t = plus(t0, tl)
        col = task * ROWS + 2 * rp
        v0 = acc_sum(red, 2 * rp, tl, waves)
        v1 = acc_sum(red, 2 * rp + 1, tl, waves)
        if const_expr(c["shard_f"]):
            # a sharded seam F: the column's owner only (a reduce-scatter)
            owner = col // (HIDDEN // d.tp)
            for p, base in enumerate(c["bases"]):
                if owner == p:
                    c["put_bf"](
                        preg(base, c["peer"], "attn"),
                        2 * attn_region_pair(src, t, s, col), [v0, v1],
                    )  # fmt: skip
        elif const_expr(c["tok_par"]):
            # to the token's owner only, at its own token index there
            own_n = own_count(s, d.tp)
            owner = t // own_n
            for p, base in enumerate(c["bases"]):
                if owner == p:
                    dst = preg(base, c["peer"], "attn")
                    pair = attn_region_pair(src, t - p * own_n, own_n, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])
        else:
            for base in c["bases"]:
                dst = preg(base, c["peer"], "attn")
                c["put_bf"](dst, 2 * attn_region_pair(src, t, s, col), [v0, v1])


@traced
def stage_reduce(c, task):
    """The attention output at this slice's 32 columns: the TP ranks' partials
    in the all-reduce's order (``sum_partials``), in fp32 -> bf16 ->
    ``pend_lds``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * k1.COLS // 2, THREADS):
        reduce_attn_pair(c, task, plus(pas, tid))
    gpu.barrier()


@traced
def reduce_attn_pair(c, task, idx):
    """Thread ``idx``'s column pair of token idx / 16 (``stage_reduce``)."""
    s = c["S"]
    c0 = task * k1.COLS
    if idx < s * k1.COLS // 2:
        t = idx // (k1.COLS // 2)
        col = c0 + 2 * (idx % (k1.COLS // 2))
        own = preg(c["sym"], c["peer"], "attn")
        acc0, acc1 = sum_partials(
            c["poll"],
            own,
            lambda src: attn_region_pair(src, t, s, col),
            c["d"].attn_sources,
        )
        lds = c["pend_lds"] + (t * k1.COLS + col - c0)
        fx.ptr_store(bf16_round(acc0), lds)
        fx.ptr_store(bf16_round(acc1), lds + 1)


def attn_post_args(key: AttnPostBuild, *values) -> dict:
    """K2a's kernel arguments by name (``ABI`` order, less the shared tail),
    and those build ``key`` fixes (``build_constants``)."""
    names = ABI.names[: ABI.names.index("scratch")]
    assert len(values) == len(names)
    out = dict(zip(names, values))
    out["attn_w"] = out.pop("ffn_w")
    out.update(build_constants(key))
    return out


def build_constants(key: AttnPostBuild) -> dict:
    """The arguments build ``key`` fixes, by name: the indexer's logits and
    block maxima rows (``ilog`` / ``ibmax``, the runner's, a row its widest
    bound), the window ring's slots; and those it never reads, a 0 (so a
    stage's read table skips them, ``kernargs.stage_args``): the split rows'
    answers (``ixsel``: ``stage_imerge`` / ``_put_place``) in a build that
    does not split, the main pool's rows a page and offset (``page_rows`` /
    ``main_off``) on an FP8 cache (``index_score._selected_rows`` takes its
    PAGE's rows instead)."""
    return {
        "lstride": key.index_bound_max,
        "bstride": ip.blocks(key.index_bound_max),
        "ring_slots": key.ring_slots,
    } | unread_args(key)


def unread_args(key: AttnPostBuild) -> dict:
    """The arguments build ``key`` never reads, a 0 (``build_constants``'):
    what a launch passes for them (the runner's ``_attn_post_args``)."""
    out = {}
    if not key.index_split:
        out["ixsel"] = 0
    if key.kv_fp8:
        out["page_rows"] = out["main_off"] = 0
    return out


def attn_post_smem(s, bound_max, d, kv_fp8=False, attn_mla_rowgroup=False) -> dict:
    """K2a's LDS, a struct a stage: the members of a union, so only one stage's
    buffers take space at a time (``run_attn_post`` fences each hand-over).
    Each opens with what every stage shares at the same offset, ``red``; the
    stamp record lies outside the union (the launch's ``Stamps``).
    ``kv_fp8``: the score's MXFP8 q operands (``attention._q_shared``).
    ``attn_mla_rowgroup``: the unit's (``mla_rowgroup_stage.lds_fields``),
    none of the shared; and wo_a's rows a pass of every token where it runs
    ``stage_woa_resident``."""
    x_words = tile_rows(s) * lds_row(d.group_k // 4)
    code_words = tile_rows(s) * lds_row(d.group_k // 32)
    if woa_resident(s, d, attn_mla_rowgroup):
        x_words = max(x_words, woa_resident_words(s, d))
    if x8b_plain(s, d):
        x_words = max(x_words, ring_layout(wob_ring_geometry(s, d)).words)
    shared = {
        # the reductions' words, or the score's padded q tile (``_q_tile``)
        "red": fx.Array[fx.Float32, max(k1.WAVES * 2 * 64 * 4, Q_LDS_WORDS), 16],
    }
    stages = {
        # the score's key rows, 16 a wave (``attention``)
        "score": {
            "sc_kv": fx.Array[fx.Int32, WAVES * SCORE_LDS_WORDS, 16],
            "sc_q": fx.Array[fx.Int32, SCORE_Q_WORDS if kv_fp8 else 1, 16],
        },
        "sel": {
            "sk": fx.Array[fx.Int32, SEL_KEYS if bound_max else 1, 16],
            "sh": fx.Array[fx.Int32, SEL_HIST, 16],
            "sb": fx.Array[fx.Int32, SEL_BUF, 16],
            # the radix select (``index_score._select_sel``)
            "sx": fx.Array[fx.Int32, SEL_RADIX_WORDS if bound_max else 1, 16],
        },
        # the merge's values, p, statistics and output (``attention``)
        "attn": {
            "at_vt": fx.Array[fx.Int32, MERGE_V_WORDS, 16],
            "at_p": fx.Array[fx.Int32, MERGE_P_WORDS, 16],
            "at_mx": fx.Array[fx.Float32, MERGE_STAT_WORDS, 16],
            "at_sum": fx.Array[fx.Float32, MERGE_SUM_WORDS, 16],
            "at_stat": fx.Array[fx.Float32, 2 * HEAD_TILE, 16],
            "at_tree": fx.Array[fx.Float32, MERGE_TREE_WORDS, 16],
            "at_out": fx.Array[fx.Float32, MERGE_OUT_WORDS, 16],
        },
        # wo_a's group row, and wo_b's input (``yb_words``, not longer)
        "gemv": {
            "xl": fx.Array[fx.Int32, x_words, 16],
            "xsl": fx.Array[fx.Int32, code_words, 16],
        },
        "slice": {
            "rl": fx.Array[fx.Float32, s * k1.KT_ROW, 16],
            "fl": fx.Array[fx.Float32, k1.MIX * k1.KT_ROW, 16],
            "pl": fx.Array[fx.Float32, s * k1.COLS, 16],
            "mixr": fx.Array[fx.Float32, k1.mixr_words(s), 16],
        },
    }
    members = {
        f"k2a_{name}": lds_struct(f"K2a{name.title()}Lds", shared | fields)
        for name, fields in stages.items()
    }
    if attn_mla_rowgroup:
        members["k2a_mla_rowgroup"] = lds_struct(
            "K2aMlaRowgroupLds", mla_rowgroup_stage.lds_fields()
        )
    return members


def attn_post_context(
    key, s, lds, mb, bases, peer, layout, scratch, args, rank, sym
):  # fmt: skip
    """K2a's stage context: LDS (``attn_post_smem``'s member views by name),
    mailbox, the attention's ranks (``bases``, ``rank``: ``group_view``) and
    the step's peer layout (``peer``), scratch regions, arguments."""
    tid = fx.thread_idx.x
    sl, gm, at, se, sc = (
        lds[f"k2a_{n}"] for n in ("slice", "gemv", "attn", "sel", "score")
    )
    c = {
        "S": s, "tid": tid, "bid": fx.block_idx.x, "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr, "fl": sl.fl.ptr, "mixr": sl.mixr.ptr, "red": gm.red.ptr,
        "xl": gm.xl.ptr, "xsl": gm.xsl.ptr, "pend_lds": sl.pl.ptr,
        "att": {
            "vt": at.at_vt.ptr, "p": at.at_p.ptr, "mx": at.at_mx.ptr,
            "sum": at.at_sum.ptr, "stat": at.at_stat.ptr, "tree": at.at_tree.ptr,
            "out": at.at_out.ptr, "score_kv": sc.sc_kv.ptr, "score_q": sc.sc_q.ptr,
        },
        "put": mb.put, "put_bf": mb.put_bf, "put_words": mb.put_words,
        "poll": mb.poll, "epoch": mb.epoch, "bases": bases, "rank": rank,
        "sym": sym, "peer": peer, "fold": True, "index": False, "aux": False, "tap_plane": -1, "ffn": True,
        "normed_out": False, "normed_gather": False,
        # the FFN's normed row feeds the experts and the router: its rstd kept
        "norm_rstd": True,
        "index_fp4": key.index_fp4, "index_mfma": key.index_mfma,
        "index_split": key.index_split,
        "index_prefilter": key.index_prefilter,
        "tok_par": key.tok_par, "kv_fp8": key.kv_fp8,
        "attn_mla_rowgroup": key.attn_mla_rowgroup, "key": key,
        # the attention core's unit (``attn_mla_rowgroup``: ``mla_rowgroup_stage``)
        "mla_rowgroup_lds": lds["k2a_mla_rowgroup"] if key.attn_mla_rowgroup else None,
        "sel_slots": aplan.selection_slots(key.attn_sel),
        "block_rows": key.block_rows,
        "args": args, "d": Dims(key.tp),
        # the layer kernel (``layer``): K1's stages ran before, in this launch
        "fused": False,
        # a sharded seam F (``layer``): its outputs' every rank's copy (``put_out``)
        "shard_f": False, "fan": {}, "dst": None,
        # its slices' and gates' outputs flagged for K2b's reduce
        # (``layer_post.bind_collapse_out``)
        "collapse_out": False,
    }  # fmt: skip
    c.update(region_addrs(scratch, layout, key.numa, args["numa_word"]))
    if const_expr(key.tok_par and key.index_bound_max > 0):
        c["irdy"] = preg(sym, c["peer"], "irdy")
    c["sel_lds"] = {
        "keys": se.sk.ptr, "hist": se.sh.ptr, "buf": se.sb.ptr,
        "hi": se.sx.ptr,
    }  # fmt: skip
    return c


@traced
def attn_woa0(key, tiles):
    """wo_a's first CTA: past the units' CTAs (``attn_mla_rowgroup``: its
    weights in flight while they run; a task a CTA takes every CTA, a unit's
    then first), else past the merge tasks (``woa0``)."""
    if key.attn_mla_rowgroup:
        return mla_rowgroup_stage.cta_count(key.tokens, Dims(key.tp).heads)
    return woa0(key.tokens, tiles, key.score0)


@traced
def run_attention_core(c, key, bid, tiles, tls, tl0):
    """The attention core over the head ``tiles``: the score tasks
    (``timeline`` point tl0 + 2), then the merge tasks (softmax, PV, inverse
    RoPE, FP8) -> XO. Returns the thread id the later stages take (a pinned
    one, ``pin_v``, past a merge of several slices)."""
    s, timeline, tid = key.tokens, key.timeline, c["tid"]
    enter_stage("k2a.attn_score")
    per, scores = score_tasks(s, tiles.count)
    for task in range(first_task(bid, key.score0), scores, BLOCKS):
        stage_attn_score(c, task, per)
    stamp(timeline, tls, tid, tl0 + 2)
    enter_stage("k2a.irq")
    merges = merge_tasks(s, tiles)
    if const_expr(aplan.merge_one_test(s, merges, BLOCKS)):
        merge_one = first_task(bid, merge0(s, tiles, key.score0))
        if merge_one < merges:
            stage_attn_irq(c, merge_one)
    else:
        for task in range(
            first_task(bid, merge0(s, tiles, key.score0)), merges, BLOCKS
        ):
            stage_attn_irq(c, task)
    if const_expr(merge_slices(s, tiles) > 1):
        # the later stages' lane math from a pinned id: held through a merge of
        # several slices, its offsets spilled (DP attention, 33 .. 48 rows)
        tid = pin_v(fx.thread_idx.x)
        c.update({"tid": tid, "lane": tid % 64, "wave": tid // 64})
    return tid


@traced
def run_attn_post(
    c, key, bid, tls, tl0, after_norm=None, gates=True, before_woa=None,
    after_index=None, before_units=None,
):  # fmt: skip
    """K2a's stages, in order; ``timeline`` stamps from point ``tl0`` + 1.
    ``after_norm(t)``: once token t's ``normed`` row is written (a launch that
    also reads it: ``layer_post``). ``gates``: the FFN gates last (else the
    caller runs ``run_gates`` later and stamps it). ``before_woa()``: work
    after the attention's merge, before wo_a (the layer kernel: seam A's
    gates, off K1's chain). ``before_units()``: the same work on the CTAs
    past the rowgroup units, before the units (the layer kernel's gates
    where they fit there: ``gates_past_units``; a unit's CTA has none of
    it). ``after_index()``: work after the indexer, before the attention
    (the layer kernel's indexer layer: K1's wq_b)."""
    s, timeline, tid, d = key.tokens, key.timeline, c["tid"], c["d"]
    bound_max = key.index_bound_max
    head_tiles = d.head_tiles
    if const_expr(bound_max > 0):  # noqa: SIM102
        if c["args"]["iact"] != 0:
            run_indexer(c, s, bid, bound_max)
    # the stages' LDS is one union (``attn_post_smem``): a barrier hands it over
    gpu.barrier()
    if const_expr(after_index is not None):
        after_index()
        gpu.barrier()
    stamp(timeline, tls, tid, tl0 + 1)
    if const_expr(key.attn_mla_rowgroup):
        if const_expr(before_units is not None):
            before_units()
            gpu.barrier()
        enter_stage("k2a.mla_rowgroup")
        mla_rowgroup_stage.run_units(c, key, bid, c["mla_rowgroup_lds"])
        if const_expr(key.woa_warm):
            woa_l2_warm(c, mla_rowgroup_stage.cta_count(s, d.heads))
        stamp(timeline, tls, tid, tl0 + 2)
        # each weight address a stage ahead of its stage (``stage_args``'
        # loads stay where they are traced): wo_a's past the units, whose
        # own values hold the SGPR budget
        stage_args(c, WOA_ARGS)
    else:
        # wo_a's ahead of the attention core: the core's work hides the
        # load; read just before wo_a's barrier, the barrier would wait for it
        stage_args(c, WOA_ARGS)
        tid = run_attention_core(c, key, bid, head_tiles, tls, tl0)
    if const_expr(before_woa is not None):
        gpu.barrier()
        before_woa()
    woa_0 = attn_woa0(key, head_tiles)
    gpu.barrier()
    stamp(timeline, tls, tid, tl0 + 3)
    stage_args(c, WOB_ARGS)
    enter_stage("k2a.wo_a")
    # a CTA's wo_a task (at most one): its weights in flight before the
    # attention output's wait
    tiles = token_tiles(s)
    if const_expr(len(tiles) == 1):
        woa_task = round_unit(bid, woa_0, d.woa_tasks)
        if woa_task < d.woa_tasks:
            woa_ops = woa_loads(c, woa_task)
            woa_tile(c, woa_task, woa_ops, 0, s)
    elif const_expr(woa_resident(s, d, c["attn_mla_rowgroup"])):
        # from CTA 0 (``attn_woa0``), every CTA a task
        stage_woa_resident(c, woa_xcd_task(bid, d), tiles)
    elif const_expr(d.woa_tasks == BLOCKS):
        # TP 1 (DP attention): a task a CTA fills every CTA already, so a CTA
        # runs its task's token tiles in series on its weights, loaded once
        # (EP 24 / 48 rows -3.4 / -5.1 us)
        woa_task = round_unit(bid, woa_0, d.woa_tasks)
        woa_ops = woa_loads(c, woa_task)
        for t0, n in tiles:
            woa_tile(c, woa_task, woa_ops, t0, n)
    else:
        # a (task, token tile) a unit, a CTA each: a task's tiles in series on
        # one CTA left three quarters of the CTAs idle through wo_a (its weights
        # read again a tile: L2 hits)
        for unit in range(first_task(bid, woa_0), d.woa_tasks * len(tiles), BLOCKS):
            woa_task = unit % d.woa_tasks
            t0 = unit // d.woa_tasks * TILE
            woa_ops = woa_loads(c, woa_task)
            woa_tile(c, woa_task, woa_ops, t0, fx.min(fx.Int32(TILE), s - t0))
    stamp(timeline, tls, tid, tl0 + 4)
    # seam F's a stage ahead, under wo_b's wait for wo_a: read at seam F's
    # start (its inputs ready once wo_b ends) their latency would be the
    # slice's first wait
    stage_args(c, SEAM_F_ARGS)
    enter_stage("k2a.wo_b")
    assert d.wob_k // 4 <= d.group_k // 4  # xl holds a part
    assert BLOCKS < WOB_TASKS <= 2 * BLOCKS
    if const_expr(len(tiles) == 1 and d.wob_parts == 2):
        # TP 1 (DP attention): wo_a takes every CTA, so wo_b's weights wait for
        # it; a CTA a K part of 2 or 3 tasks (half the CTAs a part), every
        # task's weights in flight at once and the part's rows loaded once: one
        # HBM round, not a part's after the other's
        unit = first_task(bid, woa_0 + d.woa_tasks)
        part, slot = unit % 2, unit // 2
        per = BLOCKS // 2
        tasks = [plus(slot, per * k) for k in range(-(-WOB_TASKS // per))]
        ops = [wob_loads(c, fx.min(t, WOB_TASKS - 1), part) for t in tasks]
        load_wob_rows(c, part, 0, s)
        for k in range_constexpr(len(tasks)):
            if tasks[k] < WOB_TASKS:
                stage_wob(c, tasks[k], ops[k], 0, s, part)
    elif const_expr(len(tiles) == 1 and d.wob_parts == 1):
        # wo_b off the wo_a CTAs, two adjacent 16-row tasks a CTA
        stage_wob_adjacent_pair(c, round_unit(bid, woa_0 + d.woa_tasks, WOB_TASKS // 2))
    elif const_expr(len(tiles) == 1):
        # every CTA has one or two wo_b tasks: both tasks' weights in flight
        # before y's wait (a CTA with one loads its own again: L2 hits); a
        # later K part's after the part before it
        wob_task = first_task(bid, woa_0 + d.woa_tasks)
        wob_second = wob_task + BLOCKS
        has_second = wob_second < WOB_TASKS
        second = has_second.select(wob_second, wob_task)
        wob_ops = wob_loads(c, wob_task)
        wob_ops2 = wob_loads(c, second)
        for part in range_constexpr(d.wob_parts):
            if const_expr(part > 0):
                wob_ops = wob_loads(c, wob_task, part)
                wob_ops2 = wob_loads(c, second, part)
            load_wob_rows(c, part, 0, s)
            stage_wob_pair(
                c, [wob_task, wob_second], [wob_ops, wob_ops2], has_second, part
            )
    elif const_expr(x8b_plain(s, d)):
        # TP 1 past one tile: a CTA a K part and its tasks on every token, one
        # ring GEMV (``stage_wob_ring``)
        stage_wob_ring(c, first_task(bid, woa_0 + d.woa_tasks * len(tiles)), tiles)
    elif const_expr(wob_pairs_tiles(s, d, wob_to_owner(c))):
        # two adjacent 16-row tasks a CTA on every token, weights read once
        stage_wob_adjacent_pair_tiles(
            c, first_task(bid, woa_0 + d.woa_tasks * len(tiles)), tiles
        )
    else:
        tile, wob_tasks = tile_tasks(
            bid, woa_0 + d.woa_tasks * len(tiles), len(tiles), WOB_TASKS
        )
        t0 = tile * TILE
        n = fx.min(fx.Int32(TILE), s - t0)
        for part in range_constexpr(d.wob_parts):
            wob_ops = [wob_loads(c, fx.min(t, WOB_TASKS - 1), part) for t in wob_tasks]
            load_wob_rows(c, part, t0, n)
            for k in range_constexpr(len(wob_tasks)):
                if wob_tasks[k] < WOB_TASKS:
                    stage_wob(c, wob_tasks[k], wob_ops[k], t0, n, part)
    stamp(timeline, tls, tid, tl0 + 5)
    # token parallel: this rank's tokens from here on (``after_norm`` gets the
    # token's index among them)
    co = own_view(c, K2A_OWN) if const_expr(key.tok_par) else c
    n = co["S"]
    enter_stage("k2a.slice")
    # a sharded seam F: this rank's quarter of the slices (its columns)
    shard = co["shard_f"]
    own = k1.SLICES // d.tp if shard else k1.SLICES
    # a sharded seam: a task a (slice of this rank's, destination rank)
    units = own * d.tp if shard else k1.SLICES
    rot = seam_rot(s, d, wob_to_owner(co), key.score0)
    collapse_out = co["collapse_out"]
    if const_expr(shard):
        # at most a task a CTA: its destination set outside the task's region
        unit = round_unit(bid, rot, units)
        co["dst"] = unit // own
        task = co["rank"] * own + unit % own
        if unit < units:
            seam_f_task(co, task)
            if const_expr(collapse_out):
                # K2b's reduce reads this task's R_new columns
                publish(co["put"], co["fsdone"], task, 1,
                        (tid == 0) & (co["dst"] == co["rank"]))  # fmt: skip
        co["dst"] = None
    else:
        for task in range(first_task(bid, rot), units, BLOCKS):
            seam_f_task(co, task)
    if const_expr(shard):
        # this rank's gate blocks, on the CTAs past its slices'
        enter_stage("k2a.gate_block")
        blocks = own // k1.shard_gate_block(co["d"].tp)
        for unit in range(first_task(bid, rot + units), blocks, BLOCKS):
            k1.stage_gate_block(co, co["rank"] * blocks + unit)
    stamp(timeline, tls, tid, tl0 + 6)
    # the norm before the gate: the MoE waits for it, the gate's outputs are
    # the next layer's
    enter_stage("k2a.norm")
    for t in range(first_task(bid, NORM0 + rot), n, BLOCKS):
        stage_norm(co, t)
        if const_expr(after_norm is not None):
            after_norm(t)
    stamp(timeline, tls, tid, tl0 + 7)
    if const_expr(gates):
        run_gates(c, key, bid)
        stamp(timeline, tls, tid, tl0 + 8)


def seam_f_task(c, task):
    """Seam F's slice ``task``: its inputs awaited, its residual and gate loads in
    flight through the partials' wait, the partials reduced, the slice."""
    await_seam_inputs(c, task)
    pre = slice_prefetch(c, task)
    stage_reduce(c, task)
    stage_slice(c, task, pre)


@traced
def await_seam_inputs(c, task):
    """The layer kernel: slice ``task``'s residual columns (K1's slice task
    ``task``, SDONE) and every token's gates (GDONE) written, polled at K1's
    tag."""
    if const_expr(c["fused"]):
        tid = c["tid"]
        c["k1_poll"]([(c["sdone"], task, 1), (c["gdone"], tid % c["S"], 1)])
        gpu.barrier()


@traced
def run_gates(c, key, bid, base=None):
    """The FFN seam's gates (``stage_gate``) -> the next layer's post / comb /
    pre: nothing in this launch waits on them but a ``collapse_out`` K2b's
    reduce (each token's flagged, FGDONE). From CTA ``base`` (default past
    the seam's slices)."""
    co = own_view(c, K2A_OWN) if const_expr(key.tok_par) else c
    collapse_out = co["collapse_out"]
    if const_expr(base is None):
        base = GATE0 + seam_rot(key.tokens, c["d"], wob_to_owner(c), key.score0)
    enter_stage("k2a.gate")
    for t in range(first_task(bid, base), co["S"], BLOCKS):
        stage_gate(co, [t])
        if const_expr(collapse_out):
            publish(co["put"], co["fgdone"], t, 1, co["tid"] == 0)


@builds(AttnPostBuild, ABI)
def build_attn_post(key: AttnPostBuild):
    s = key.tokens
    timeline = key.timeline
    assert 1 <= s <= MAX_TOKENS
    bound_max = key.index_bound_max
    layout = scratch_layout(key)
    peer = peer_layout(key.peer)
    attn_ranks = key.peer.ranks(WriterGroup.ATTN)
    keyed = key_tuple(key, SOURCES)
    members = attn_post_smem(
        s,
        bound_max,
        Dims(key.tp),
        key.kv_fp8,
        key.attn_mla_rowgroup,
    )
    Smem = lds_union("K2aLds", members)

    @fx.struct
    class Stamps:
        tls: fx.Array[fx.Int64, TL_POINTS if timeline else 1, 16]

    name = kernel_symbol(
        "v41_attn_post",
        s=s,
        tl=int(timeline),
        ix=int(bound_max > 0),
        i4=int(key.index_fp4),
        im=int(key.index_mfma),
        **parallel_tag(key.tp),
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def attn_post(
        iact: Int32, iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ilift: Int32,
        iprod: Int32, ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64, sel: Int64, kmeta: Int64, table: Int64,
        rows_per_page: Int32, page_rows: Int32, main_off: Int32, ring_off: Int32,
        sink: Int64, pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64,
        rank: Int32, layer: Int32, tl: Int64,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        tls = alloc.allocate(Stamps).peek().tls.ptr
        smem = alloc.allocate(Smem)
        lds = {name: getattr(smem, name).peek() for name in members}
        args = attn_post_args(
            key,
            iact, iq, iw, plane, iqs, pscale, iplan, itab, itab_stride, itab_len,
            ibatch, ishift, ibound, ilog,
            isel, icand, ilift, iprod, ibmax, irow, ixsel, sbound,
            q, pool, pool_scale, window, window_scale, sel, kmeta, table, rows_per_page, page_rows, main_off,
            ring_off, sink, pos, cos, sin, woa, woa_s, wob,
            wob_s, res_in, post_in, comb_in, pre_in, hc_fn, hc_scale, hc_base, ffn_w,
            res_out, post_out, comb_out, pre_out, normed,
        )  # fmt: skip
        args["numa_word"] = numa_word
        bases, rank, _ = group_view(peers, sym, rank, attn_ranks)
        c = attn_post_context(
            key, s, lds,
            mailbox(layer, scratch, key.diag_off, layout, step_epoch(sym)),
            bases, peer, layout, scratch, args, rank, sym,
        )  # fmt: skip
        stamp_begin(timeline, tls, tid, TL_POINTS)
        run_attn_post(c, key, bid, tls, 0)
        stamp_flush(timeline, tls, tl, tid, bid, TL_POINTS)
        _ = keyed

    @launcher(name)
    def launch(
        iact: Int32, iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ilift: Int32,
        iprod: Int32, ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64, sel: Int64, kmeta: Int64, table: Int64,
        rows_per_page: Int32, page_rows: Int32, main_off: Int32, ring_off: Int32,
        sink: Int64, pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64,
        rank: Int32, layer: Int32, tl: Int64, stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        attn_post(
            iact, iq, iw, plane, iqs, pscale, iplan, itab, itab_stride, itab_len,
            ibatch, ishift, ibound, ilog,
            isel, icand, ilift, iprod, ibmax, irow, ixsel, sbound,
            q, pool, pool_scale, window, window_scale, sel, kmeta, table, rows_per_page, page_rows, main_off,
            ring_off, sink, pos, cos, sin, woa, woa_s, wob,
            wob_s, res_in, post_in, comb_in,
            pre_in, hc_fn, hc_scale, hc_base, ffn_w, res_out, post_out, comb_out,
            pre_out, normed, scratch, numa_word, sym, peers, rank,
            layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(attn_post, launch)
    return launch
