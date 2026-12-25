# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio build's device side (``ratio_launch.RatioHeadBuild``): the head's
launch past its norms verifying the step's drafts by the probability ratio
over every rank's vocab shard, ``verify(ctx)`` over the kernel's context
(its host side, the build key, arguments and layouts: ``ratio_plan``; its
hand-offs: ``ratio_hand_offs``). Its stages are the verify's own stage
functions (`spec_sampling.verify`), every rank running them alike:

A. every CTA below the launch's tasks its task's dot, every token's logits
   into this rank's LG at system scope (``common.logit_put``: its peers read
   them), then its LG_READY;
B. CTAs from 0 (``ratio_plan.CtaPlan``'s ``stats``): a token's tile of this
   rank's shard (`slot_tile_stats`) once its tasks' LG_READY are in, its
   statistics pushed into every rank's TSTAT, then its TSTAT_READY into
   every rank's, which announces the tile's LG too;
H. a token's hand-over host (``ratio_plan.CtaPlan``: a CTA B does not run
   on, those below the slot CTAs first, then slot CTAs ahead of their C),
   on the token's group of `layout.THREADS` threads there
   (``ratio_q_logits.hand_over_threads``; the host's waves past its groups
   end): the token's stored q's logits of this rank's shard off its own LG
   into every rank's, then its announcement into every rank's
   (``ratio_q_logits``);
C. CTA G - 1 - s of the launch's G, on its first `layout.THREADS` threads
   (its other waves end): token s's renorm (`renorm_slot`) from every
   rank's TSTAT once each tile's TSTAT_READY is in, its draft's logit read
   off its rank's LG (``PeerTokenLogits``), its stored q's off this rank's
   row of them (H's) past every rank's announcement; a pending token's
   floor then counted over the ranks and the token finished
   (``ratio_pending_floor``, C'); then its RENORMED;
D. a request's bonus token's CTA, past its C: the request's chain
   (`chain_request`, the verify's outputs: its ids and spec status) once
   each of its tokens' RENORMED is in. A sampled Race request leaves
   the dense verdict to the grid (E), or its anchor for the standalone
   verdict where this build cannot cover the request.
E. the first four waves of a CTA group per slot, after their other stages,
   run the dense residual race and decide in place (``ratio_race``).

then each CTA's arrival at the verify launch count (``tag``), the last
advancing it. Two copies of each region peers push into suffice: a rank
starts its launch past the next only once each peer has pushed the next
launch's TSTAT, past its every read of this launch's.
"""

import functools

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.sampling_filter import writes_window_counts
from atom.model_ops.spec_sampling.sampling_request import request_filter
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    RENORM_NAMES,
    REQUEST_CHAIN_ARGS,
    chain_request,
    chain_smem,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import FilterArgs
from atom.model_ops.spec_sampling.verify.layout import (
    TILE,
    cta_waves,
    q_entries_per_thread_for,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitsArgs,
    TileRead,
    shard_resource,
    slot_span_and_logits_base,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    compiler_fence_after_wait,
)
from atom.model_ops.spec_sampling.verify.race_stages import raced as is_raced
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import (
    FILTER_ARGS,
    Q_READ_ARGS,
)
from atom.model_ops.spec_sampling.verify.renorm.pending_floor_helper_ctas import (
    helper_smem,
)
from atom.model_ops.spec_sampling.verify.renorm.q_candidates import (
    issue_q_candidate_loads,
    load_q_row_base,
    q_candidate_count,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    renorm_slot,
    renorm_smem,
)
from atom.model_ops.spec_sampling.verify.softmax_tile_stats_from_logits import (
    RUNS_PER_TILE,
    TileStatsOut,
    slot_tile_stats,
    stats_smem,
)
from atom.mono.device import target
from atom.mono.device.hand_off import (
    ACROSS_RANKS,
    WITHIN_LAUNCH,
)
from atom.mono.device.kernargs import read_stage_args
from atom.mono.device.ops import (
    dpp_pin_tid,
    end_program,
    keep_issued,
    ld_f32,
    lds_bytes,
    rsrc,
    traced,
    uniform,
    uniform_below,
    uniform_f32,
    vector_memory_landed,
    wave_of,
)
from atom.mono.device.pointers import g_ptr
from atom.mono.device.ranks import rank_bases
from atom.mono.device.sync import publish
from atom.mono.lm_head.common import logit_put
from atom.mono.lm_head.dot import LDS_BYTES, RG, dots, put_vocab_row
from atom.mono.lm_head.ratio_hand_offs import (
    HEAD_LAUNCH,
    PeerTokenLogits,
    PlainCopy,
    SlotTokenLogits,
    await_flags,
    flag,
    plain_copy,
    plain_offset,
    put_to_ranks,
)
from atom.mono.lm_head.ratio_pending_floor import finish_pending
from atom.mono.lm_head.ratio_plan import (
    HAND_OVER_GROUPS,
    LOGIT_FORMAT,
    PLAIN_ARGS,
    SCRATCH_REGIONS,
    RaceMode,
    cta_plan,
    geometry,
)
from atom.mono.lm_head.ratio_q_logits import (
    await_q_candidate_logits,
    hand_over_threads,
    hand_q_candidate_logits,
    lay_q_candidate_places,
    q_candidate_logits_row,
    q_hand_smem,
    q_places_smem,
)
from atom.mono.lm_head.ratio_race import await_renorms, dense_verdict
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.runtime.consensus import MonoUnsupported

#: A ``timeline`` build's stamps, in the order a
#: CTA passes them: A's dot (wave 0's), every wave's, then their LG landed;
#: B's tile's LG_READY in, its statistics, their push landed, its
#: TSTAT_READY pushes landed, the stage's end; H's announcement's pushes
#: landed (``ratio_q_logits``); C's TSTAT_READY in, the renorm's first read
#: of the stored q's and the draft's logits and their landing
#: (`renorm_slot`'s ``stamp``), its end; a pending slot's parts
#: (``ratio_pending_floor``); D's RENORMED in, its verdict
#: (`chain_request`'s ``stamp``), its end. A stamp past a landing waits for
#: it there, the timeline build alone.
TL_POINTS = (
    "start",
    "dot",
    "dot_waves",
    "lg_landed",
    "lg_ready",
    "tile_stats",
    "tstat_landed",
    "tstat_pushed",
    "stats",
    "q_pushed",
    "tstat_ready",
    "q_use",
    "q_landed",
    "renorm",
    "coarse_counted",
    "coarse",
    "coarse_pushed",
    "coarse_ready",
    "floor",
    "fine_first_loaded",
    "fine_last_loaded",
    "fine_counted",
    "fine",
    "fine_pushed",
    "fine_ready",
    "pending",
    "renormed",
    "chain_verdict",
    "chain",
    "end",
)
#: The head's arguments the stages read where they start
#: (``kernargs.stage_args``): this rank's peer buffer, the table of every
#: rank's, and the verify launch count.
SHARED_HEAD_ARGS = ("sym", "peers", "tag")


def launch_ctas(key):
    """The ``ratio_plan.CtaPlan`` of ``key``'s launch: its grid and which
    of its CTAs run each stage. A launch whose hand-over hosts take more
    tokens than a host's groups (``HAND_OVER_GROUPS``) is refused
    (``MonoUnsupported``): its build, as past a CU's LDS
    (``launch_smem``), and the head's gate sends its width to the original
    path."""
    shards = geometry(key.vocab_shard_size, key.tp_size)
    ctas = cta_plan(
        key.num_tokens,
        shards.tiles_per_vocab_shard,
        key.tasks,
    )
    if ctas.num_tokens_per_host > HAND_OVER_GROUPS:
        raise MonoUnsupported(
            f"LM head at {key.num_tokens} tokens: ratio verify hand-over hosts of "
            f"{ctas.num_tokens_per_host} tokens past {HAND_OVER_GROUPS}"
        )
    return ctas


def launch_smem(key, tls_words: int):
    """The launch's LDS (``ratio_launch.build``'s): its stages' in turn one
    place -- the dot's words, B's (`stats_smem`), a token's renorm, pending
    count and stored q's places (`renorm_smem`, `helper_smem`,
    ``ratio_q_logits.q_places_smem``), a request's chain (`chain_smem`), a
    hand-over host's tokens (``ratio_q_logits.q_hand_smem``, a part a
    group) -- then a timeline's stamps. A struct holding a union takes no
    peek: a stage reaches its own by path. Past a CU's LDS the
    build is refused (``MonoUnsupported``): its CTAs, one a CU, all resident
    at once, and the head's gate (``MonoLmHead.prepare``) sends its width
    to the original path."""
    build, shards = key.ratio, geometry(key.vocab_shard_size, key.tp_size)
    wave_size = wave_of(None)
    ctas = launch_ctas(key)
    plan = ctas.stats
    # a lane's flag each: a token's tiles, a request's tokens, the ranks, the
    # tasks a tile's logits come from
    assert max(shards.num_tiles, build.slots_per_req, key.tp_size) <= wave_size
    tasks_per_tile = _max_tasks_per_tile(key, shards.tiles_per_vocab_shard)
    assert tasks_per_tile <= wave_size, (key.task_rows, tasks_per_tile)
    stage_threads = cta_waves(wave_size) * wave_size
    q_park_words = (
        stage_threads * q_entries_per_thread_for(build.num_q_candidates)
        if build.filtered
        else 0
    )

    @fx.struct
    class SlotSmem:
        renorm: renorm_smem(shards, wave_size, q_park_words)
        if build.filtered:
            helper: helper_smem(wave_size)
        q_places: q_places_smem(build.num_q_candidates, key.tp_size, wave_size)

    @fx.union
    class StageSmem:
        dot: fx.Array[fx.Int32, key.lds_words, 16]
        stats: stats_smem(THREADS, plan.waves_per_tile, wave_size)
        slot: SlotSmem
        chain: chain_smem(
            build.slots_per_req, shards.num_tiles, build.num_q_candidates, wave_size
        )
        hand: q_hand_smem(
            build.num_q_candidates,
            key.tp_size,
            wave_size,
            ctas.num_tokens_per_host,
        )

    @fx.struct
    class Smem:
        stages: StageSmem
        tls: fx.Array[fx.Int64, tls_words, 16]

    if lds_bytes(Smem) > LDS_BYTES:
        raise MonoUnsupported(
            f"LM head at {key.num_tokens} tokens: ratio verify LDS {lds_bytes(Smem)}"
            f" past {LDS_BYTES}"
        )
    return Smem


def _at_offset(offset: int, base):
    """``base`` + ``offset`` bytes: a region of this rank's own work."""
    return base + Int64(offset)


def _arg_views(key, buffers) -> dict:
    """The verify stages' arguments made of a buffer argument
    (``kernargs.stage_args``' views): this rank's own work's regions, by the
    renorm's names and the chain's (``RENORM_NAMES``), at their offsets off
    ``scratch`` (``ratio_plan.scratch_layout``); this rank's copies of the
    plain regions, off ``sym`` (``ratio_plan.PLAIN_ARGS``)."""
    scratch = key.scratch_layout()
    views = {}
    for name in SCRATCH_REGIONS:
        view = ("scratch", functools.partial(_at_offset, scratch[name][0]))
        views[name] = view
        if name in RENORM_NAMES:
            views[RENORM_NAMES[name]] = view
    for name, region in PLAIN_ARGS.items():
        views[name] = ("sym", functools.partial(plain_copy, buffers, region))
    return views


def _verify_kernel(ctx) -> dict:
    """The verify stages' kernel context (`kernargs.read_stage_args`): the
    launch's arguments by the verify kernels' names, each read where a stage
    starts; those the build fixes, fixed -- the filters' unread forms (as
    `renorm_context` fixes them), the logits' and their tiles' sizes; the
    step's logits a rank's LG, from its offset in a peer buffer
    (``PeerTokenLogits``); and the regions of this rank's own work and its
    plain copies, views of ``scratch`` and ``sym`` (``_arg_views``)."""
    key, buffers = ctx["key"], ctx["buffers"]
    build = key.ratio
    args = dict(ctx["args"])
    args["top_k_val" if build.has_per_req_top_k else "top_k_ptr"] = 0
    args["top_p_val" if build.has_per_req_top_p else "top_p_ptr"] = 0
    args["logits"] = plain_offset(buffers, "lg")
    args["logits_stride"] = key.vocab_shard_size
    args["vocab_shard_stride"] = 0
    args["vocab_size"] = geometry(key.vocab_shard_size, key.tp_size).vocab_size
    args["batch_size"] = key.num_tokens // build.slots_per_req
    return {
        "args": args,
        "arg_fields": ctx["arg_fields"],
        "arg_views": _arg_views(key, buffers),
    }


def _peer_token_logits(kernel, tp_size: int, base, args):
    """Bind the peer logits for ``chain_request``'s ``token_logits_of`` callback.

    The kernel supplies the peer addresses. The callback's ``args`` is unused.
    """
    peers = read_stage_args(kernel, ("peers",))["peers"]
    return PeerTokenLogits(base, rank_bases(peers, tp_size))


def _slot_token_logits(ctx, kernel, slot, base, args):
    """Return ``SlotTokenLogits`` for ``renorm_slot``'s ``token_logits_of`` callback.

    The bound slot and kernel supply the addresses. The callback's ``args``
    is unused.
    """
    key = ctx["key"]
    token_logits = _peer_token_logits(kernel, key.tp_size, base, args)
    sym = read_stage_args(kernel, ("sym",))["sym"]
    row = q_candidate_logits_row(ctx["buffers"], sym, slot, key.ratio.num_q_candidates)
    places = ctx["stages"].slot.q_places.peek().places.ptr
    return SlotTokenLogits(token_logits, row, places)


@traced
def verify(ctx):
    """The ratio verify of the launch's step over the kernel's context
    ``ctx`` (``ratio_launch.build``'s): its stages on their CTAs
    (``launch_ctas``, module doc), then this CTA's arrival at the verify
    launch count."""
    key = ctx["key"]
    ctas = launch_ctas(key)
    kernel = _verify_kernel(ctx)
    if const_expr(ctas.grid > key.tasks):
        if ctx["t"] < key.tasks:
            _logits(ctx)
    else:
        _logits(ctx)
    if ctx["t"] < ctas.stats.num_ctas:
        _stats(ctx, kernel, ctas.stats)
    if const_expr(ctas.num_idle_hosts > 0):
        # hand-over host h below the slot CTAs: the h-th below them
        host = (ctas.grid - key.num_tokens - 1) - ctx["t"]
        if (host >= 0) & (host < ctas.num_idle_hosts):
            _hand_over(ctx, kernel, ctas, host)
    if ctx["t"] >= ctas.grid - key.num_tokens:
        _slot(ctx, kernel, ctas)
    if const_expr(key.ratio.race == RaceMode.FUSED):
        race_row_base = read_stage_args(kernel, ("race_row_base",))["race_row_base"]
        if race_row_base != 0:
            dense_verdict(ctx, kernel, ctas.ctas_per_slot)
    _arrive(ctx, kernel, ctas.grid)


def _put_logits(c, blk, ch, vals):
    """``dot``'s put: a lane's 4 logits of its token into this rank's LG
    (``logit_put``) at system scope, its peers reading them. The token is
    made here, off a pinned thread index: made at entry it would be held
    across the dot."""
    row = dpp_pin_tid(c["tid"], THREADS) % RG + RG * ch
    keep = row < c["key"].num_tokens
    logit_put(
        c,
        keep,
        row,
        put_vocab_row(c, blk),
        vals,
        ACROSS_RANKS,
    )


def _logits(ctx):
    """Stage A: this task's dot of every token into this rank's LG, then the
    task's LG_READY once every wave's stores landed."""
    key, buffers = ctx["key"], ctx["buffers"]
    lg = plain_copy(buffers, "lg", buffers.sym)
    ctx["r_lg"] = rsrc(lg, key.num_tokens * key.vocab_shard_size * LOGIT_FORMAT.bytes)
    dots(ctx, _put_logits)
    ctx["stamp"]("dot")
    if const_expr(key.timeline):
        gpu.barrier()
        ctx["stamp"]("dot_waves")
        vector_memory_landed()
        gpu.barrier()
        ctx["stamp"]("lg_landed")
    lg_ready = flag(buffers, "lg_ready", buffers.sym)
    publish(ctx["mailbox"].put, lg_ready, ctx["t"], 1, ctx["tid"] == 0)


def _stats_args(build) -> tuple:
    """Stage B's arguments, in the order they lie in the kernel's segment
    (the backend's perf hint takes two kernarg reads of a block far apart
    for a large stride): its tokens' temperatures, this rank's buffer and
    the table of every rank's, a filtered build's filters, its requests'
    spans."""
    filters = FILTER_ARGS if build.filtered else ()
    return ("temperatures", "sym", "peers", *filters, "cu_num_draft_tokens")


@traced
def _stats(ctx, kernel, plan):
    """Stage B on a CTA below ``plan.num_ctas``: its slot tiles, a group of
    ``plan.waves_per_tile`` waves each, ``plan.rounds`` rounds (``ratio_plan``'s
    ``StatsPlan``), the tile statistics pushed into every rank's copy."""
    key, buffers = ctx["key"], ctx["buffers"]
    tps = geometry(key.vocab_shard_size, key.tp_size).tiles_per_vocab_shard
    wave = uniform_below(ctx["tid"] // wave_of(None), WAVES)
    a = read_stage_args(kernel, _stats_args(key.ratio))
    bases = rank_bases(a["peers"], key.tp_size)
    out = TileStatsOut(tuple(PlainCopy(buffers, b) for b in bases), ACROSS_RANKS)
    stage = (a, bases, out, ctx["mailbox"].put, ctx["stages"].stats.peek())
    for r in range_constexpr(plan.rounds):
        item = (r * plan.num_ctas + ctx["t"]) * plan.tiles_per_cta
        item = item + wave // plan.waves_per_tile
        if item < key.num_tokens * tps:
            _stats_tile(ctx, stage, item, (wave, plan.waves_per_tile))
    ctx["stamp"]("stats")


@traced
def _stats_tile(ctx, stage, item, waves):
    """Slot tile ``item`` (a token's tile of this rank's shard, in token
    order) on its group of waves (``waves``: the wave and the group's
    waves): its token's reads issued, its tasks' LG awaited, its statistics
    into every rank's TSTAT where the token is live, then (the group's first
    wave, past its stores) its TSTAT_READY into every rank's, live or not."""
    key, buffers = ctx["key"], ctx["buffers"]
    build, shards = key.ratio, geometry(key.vocab_shard_size, key.tp_size)
    a, bases, out, put, sm = stage
    wave, waves_per_tile = waves
    lane = ctx["tid"] % wave_of(None)
    part = wave % waves_per_tile
    slot = item // shards.tiles_per_vocab_shard
    tile_in_shard = item - slot * shards.tiles_per_vocab_shard
    tile = ctx["rank"] * shards.tiles_per_vocab_shard + tile_in_shard
    req_idx = slot // build.slots_per_req
    temp = uniform_f32(ld_f32(a["temperatures"], req_idx))
    counted = False
    if const_expr(build.filtered):
        filters = FilterArgs(*(a[k] for k in FILTER_ARGS))
        has_filters = (build.has_per_req_top_k, build.has_per_req_top_p)
        top_k, top_p = request_filter(req_idx, *filters, *has_filters)
        counted = writes_window_counts(temp, top_k, top_p, shards.vocab_size)
    lg = LogitsArgs(plain_copy(buffers, "lg", a["sym"]), key.vocab_shard_size)
    (_, slot_in_req, _, num_draft_tokens), base = slot_span_and_logits_base(
        slot, a["cu_num_draft_tokens"], lg, build.slots_per_req, LOGIT_FORMAT
    )
    keep_issued()
    _await_tile_logits(ctx, a["sym"], tile_in_shard)
    ctx["stamp"]("lg_ready")
    local = tile_in_shard * TILE
    read = TileRead(
        shard_resource(base, key.vocab_shard_size, LOGIT_FORMAT),
        local,
        key.vocab_shard_size,
        ctx["first"] + local,
        WITHIN_LAUNCH,
    )
    if slot_in_req <= num_draft_tokens:
        slot_tile_stats(
            sm,
            read,
            (temp, counted),
            (slot, tile, shards.num_tiles),
            (lane, wave, part, RUNS_PER_TILE // waves_per_tile, waves_per_tile),
            out,
            LOGIT_FORMAT,
        )
        ctx["stamp"]("tile_stats")
    if part == 0:
        # the wave's statistics landed before their flags
        vector_memory_landed()
        ctx["stamp"]("tstat_landed")
        if lane == 0:
            put_to_ranks(
                put, buffers, bases, "tstat_ready", slot * shards.num_tiles + tile
            )
        if const_expr(key.timeline):
            vector_memory_landed()
            ctx["stamp"]("tstat_pushed")


def _max_tasks_per_tile(key, tiles_per_shard: int) -> int:
    """The most tasks whose dots write one of this rank's ``tiles_per_shard``
    tiles of a token's logits (``_await_tile_logits``' lanes)."""
    return max(
        (min((tile + 1) * TILE, key.vocab_shard_size) - 1) // key.task_rows
        - tile * TILE // key.task_rows
        + 1
        for tile in range(tiles_per_shard)
    )


def _await_tile_logits(ctx, sym, tile_in_shard):
    """The LG_READY of the tasks whose dots wrote this rank's tile
    ``tile_in_shard`` of a token's logits, a lane a task; the tile's loads
    kept past them."""
    key = ctx["key"]
    lane = ctx["tid"] % wave_of(None)
    first = tile_in_shard * TILE // key.task_rows
    end = fx.min((tile_in_shard + 1) * TILE, Int32(key.vocab_shard_size))
    last = (end - 1) // key.task_rows
    a = flag(ctx["buffers"], "lg_ready", sym)
    await_flags(ctx["mailbox"], a, fx.min(first + lane, last), lane <= last - first)
    compiler_fence_after_wait()


@traced
def _end_past_verify_waves(ctx, groups: int):
    """The CTA's first ``groups`` groups of the verify stages'
    `layout.THREADS` threads (a hand-over host's, ``ratio_plan.CtaPlan``;
    one: the stages' CTA): the other waves end, the barriers past this
    left to these."""
    wave_size = wave_of(None)
    if const_expr(groups < HAND_OVER_GROUPS):
        wave = uniform_below(ctx["tid"] // wave_size, WAVES)
        if wave >= groups * cta_waves(wave_size):
            end_program()


#: The hand-over's arguments (``_hand_over``), in the order they lie in the
#: kernel's segment: this rank's buffer and the table of every rank's, the
#: requests' spans, their rows of stored q and the store.
HAND_OVER_ARGS = ("sym", "peers", "cu_num_draft_tokens", "q_row_base", *Q_READ_ARGS)


@traced
def _hand_over(ctx, kernel, ctas, host):
    """Stage H on hand-over host ``host`` of the launch's ``ctas``
    (``ratio_plan.CtaPlan``): its tokens at once, a token a group of the
    verify stages' threads (``ratio_q_logits.hand_over_threads``; the CTA's
    waves past its groups end), ``_hand_over_tokens``."""
    key = ctx["key"]
    _end_past_verify_waves(ctx, ctas.num_tokens_per_host)
    put = ctx["mailbox"].put
    sm = ctx["stages"].hand.peek()
    a = read_stage_args(kernel, HAND_OVER_ARGS)
    _hand_over_tokens(ctx, (a, sm, put), ctas, ctas.first_token(host))
    if const_expr(key.timeline):
        vector_memory_landed()
        ctx["stamp"]("q_pushed")


@traced
def _hand_over_tokens(ctx, stage, ctas, first):
    """A hand-over host's tokens from ``first``, a group's token ``first +
    group``: its stored q read as its renorm reads it
    (`issue_q_candidate_loads`), this rank's run of their logits off its row
    of this rank's LG handed over the ranks
    (``ratio_q_logits.hand_q_candidate_logits``). ``stage``: the stage's
    arguments, the host's LDS and the launch's mailbox's ``put``. A host of
    one token skips the hand-over where its token has no stored q, its
    waves alike; past one, every group meets the same barriers, a group
    whose token has none or lies past the launch's (its loads at the last
    token's) handing nothing over."""
    key, buffers = ctx["key"], ctx["buffers"]
    build = key.ratio
    a, sm, put = stage
    groups = ctas.num_tokens_per_host
    if const_expr(groups == 1):
        token, tid = first, ctx["tid"]
    else:
        group, (tid, _, _) = hand_over_threads(groups)
        live = first + group < key.num_tokens
        token = fx.min(first + group, Int32(key.num_tokens - 1))
    q_row_base = load_q_row_base(a["q_row_base"], token // build.slots_per_req)
    (_, slot_in_req, _, num_draft_tokens), base = slot_span_and_logits_base(
        token,
        a["cu_num_draft_tokens"],
        LogitsArgs(plain_offset(buffers, "lg"), key.vocab_shard_size),
        build.slots_per_req,
        LOGIT_FORMAT,
    )
    q_loads = issue_q_candidate_loads(
        tuple(a[k] for k in Q_READ_ARGS),
        (q_row_base, slot_in_req, num_draft_tokens),
        (tid, build.num_q_candidates, q_entries_per_thread_for(build.num_q_candidates)),
    )
    q_count = q_candidate_count(q_loads, build.num_q_candidates)
    if const_expr(groups == 1):
        if q_count > 0:
            token_logits = PeerTokenLogits(base, rank_bases(a["peers"], key.tp_size))
            hand_q_candidate_logits(
                ctx, a["sym"], token, (sm, q_loads.ids, q_count), token_logits, put, 1
            )
    else:
        token_logits = PeerTokenLogits(base, rank_bases(a["peers"], key.tp_size))
        q = (sm, q_loads.ids, live.select(q_count, Int32(0)))
        hand_q_candidate_logits(ctx, a["sym"], token, q, token_logits, put, groups)


@traced
def _slot(ctx, kernel, ctas):
    """Stages C, C' and D on CTA G - 1 - s (token s's) of the launch's
    ``ctas``: its renorm, a pending token's floor and finish, its RENORMED;
    on its request's bonus token's CTA, the request's chain. On a
    hand-over host among the slot CTAs, H first."""
    key, buffers = ctx["key"], ctx["buffers"]
    build, shards = key.ratio, geometry(key.vocab_shard_size, key.tp_size)
    slot = (ctas.grid - 1) - ctx["t"]
    put = ctx["mailbox"].put
    if const_expr(ctas.stats.num_ctas > ctas.grid - key.num_tokens):
        # every wave past its B before H or C writes over B's LDS
        gpu.barrier()
    if const_expr(ctas.num_slot_hosts > 0):
        # H's LDS written over by C's past its announcement's barrier
        hosts = slot < ctas.num_slot_hosts
        if hosts:
            _hand_over(ctx, kernel, ctas, ctas.num_idle_hosts + slot)
    _end_past_verify_waves(ctx, 1)
    pending = renorm_slot(
        ctx["stages"].slot.renorm.peek(),
        slot,
        kernel,
        build.renorm_params(shards),
        functools.partial(_slot_token_logits, ctx, kernel, slot),
        HEAD_LAUNCH,
        queue_pending=False,
        await_tile_stats=functools.partial(_await_tile_stats, ctx, kernel, slot),
        stamp=functools.partial(_stamp_q, ctx) if key.timeline else None,
        window_read=build.window_read(target.arch(), shards),
    )
    ctx["stamp"]("renorm")
    if const_expr(build.filtered):
        finish_pending(ctx, kernel, slot, pending)
    sym = read_stage_args(kernel, ("sym",))["sym"]
    publish(put, flag(buffers, "renormed", sym), slot, 1, ctx["tid"] == 0)
    if slot % build.slots_per_req == build.slots_per_req - 1:
        request = slot // build.slots_per_req
        if const_expr(build.race != RaceMode.CHAIN):
            _verdict(ctx, kernel, request)
        else:
            _chain(ctx, kernel, request)


@traced
def _verdict(ctx, kernel, request):
    """Chain only the requests without a dense verdict. The standalone
    race reads its anchor as outcome[2] - outcome[0]."""
    a = read_stage_args(kernel, ("race_row_base", "temperatures"))
    raced = Int32(0)
    if a["race_row_base"] != 0:
        base = uniform(load_q_row_base(a["race_row_base"], request))
        temp = uniform_f32(ld_f32(a["temperatures"], request))
        raced = is_raced(base, temp).select(Int32(1), Int32(0))
    if raced == 0:
        _chain(ctx, kernel, request)
    else:
        key = ctx["key"]
        if const_expr(key.ratio.race == RaceMode.ANCHOR):
            _anchor(ctx, kernel, request)


@traced
def _anchor(ctx, kernel, request):
    if ctx["tid"] == 0:
        slots = ctx["key"].ratio.slots_per_req
        outcome = rsrc(read_stage_args(kernel, ("verify_outcome",))["verify_outcome"])
        bo.buffer_store(Int32(0), outcome, request)
        bo.buffer_store(
            request * slots, outcome, 2 * (ctx["key"].num_tokens // slots) + request
        )


def _stamp_q(ctx):
    ctx["stamp"]("q_use")
    vector_memory_landed()
    ctx["stamp"]("q_landed")


@traced
def _await_tile_stats(ctx, kernel, slot, q_loads, token_logits):
    """Wait for this slot's tile statistics before reading them or the logits.

    With stored q candidates, lay out their positions in the local row.
    The last wave waits for every rank's q logits instead of tile statistics.
    A barrier joins the waves before the slot reads either result.
    """
    key = ctx["key"]
    shards = geometry(key.vocab_shard_size, key.tp_size)
    num_tiles = shards.num_tiles
    wave_size = wave_of(None)
    lane = fx.thread_idx.x % wave_size
    sym = read_stage_args(kernel, ("sym",))["sym"]
    sm = ctx["stages"].slot.q_places.peek()
    q_count = q_candidate_count(q_loads, key.ratio.num_q_candidates)
    if q_count > 0:
        lay_q_candidate_places(sm, q_loads.ids, q_count, shards, ctx["rank"])
    # the flags' address made past the places: not held across them
    index = slot * num_tiles + fx.min(lane, Int32(num_tiles - 1))
    a = flag(ctx["buffers"], "tstat_ready", sym)
    wave = uniform_below(fx.thread_idx.x // wave_size, cta_waves(wave_size))
    if (wave == cta_waves(wave_size) - 1) & (q_count > 0):
        await_q_candidate_logits(ctx, sym, slot, lane)
    else:
        await_flags(ctx["mailbox"], a, index, lane < num_tiles)
    compiler_fence_after_wait()
    if q_count > 0:
        gpu.barrier()
    ctx["stamp"]("tstat_ready")


@traced
def _chain(ctx, kernel, request):
    """Stage D: request ``request``'s chain (`chain_request`), its renorms
    awaited past its own reads (``_await_renorms``)."""
    key = ctx["key"]
    shards = geometry(key.vocab_shard_size, key.tp_size)
    chain_request(
        ctx["stages"].chain.peek(),
        read_stage_args(kernel, REQUEST_CHAIN_ARGS),
        key.ratio.chain_build(shards),
        request,
        functools.partial(_peer_token_logits, kernel, key.tp_size),
        functools.partial(_await_renorms, ctx, kernel, request),
        functools.partial(ctx["stamp"], "chain_verdict") if key.timeline else None,
    )
    ctx["stamp"]("chain")


def _await_renorms(ctx, kernel, request):
    """`chain_request`'s ``await_renorms``: each of request ``request``'s
    tokens' RENORMED, a lane a token, in every wave, past the request's own
    reads; then an agent-scope acquire, which invalidates this CU's cache:
    the chain reads its tokens' renorm outputs, other CTAs' device-scope
    stores, by plain loads."""
    slots_per_req = ctx["key"].ratio.slots_per_req
    sym = read_stage_args(kernel, ("sym",))["sym"]
    keep_issued()
    await_renorms(ctx, sym, request * slots_per_req, slots_per_req)
    ctx["stamp"]("renormed")


@traced
def _arrive(ctx, kernel, grid: int):
    """This CTA's arrival at the verify launch count (``tag``: int64 [2], the
    count and the launch's arrivals; `verify_ids.IdVerifiers.launches`),
    past its read of the count at entry (the launch's tag): the id verify's
    rule (`verify_ids._verify_ids_kernel`, a program its CTA) -- the last
    of the launch's ``grid`` CTAs to arrive advances the count and clears
    the arrivals for the next launch. Its acquire-release add orders every
    CTA's read of the count before the advance, as the id verify's
    ``tl.atomic_add`` does."""
    if ctx["tid"] == 0:
        launches = read_stage_args(kernel, ("tag",))["tag"]
        arrived = fx.llvm.atomic_add(
            g_ptr(launches + Int64(8)),
            Int64(1),
            syncscope="agent",
            ordering=fx.AtomicOrdering.AcqRel,
        )
        if arrived == grid - 1:
            fx.llvm.atomic_add(g_ptr(launches), Int64(1), syncscope="agent")
            zero = fx.Vector.from_elements([Int32(0), Int32(0)], Int32)
            bo.buffer_store(zero, rsrc(launches), 2)
