# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2a's indexer (a layer that selects: FULL, and REINDEX within layer 20's
candidates): the scores of every visible index row, the top-512 of them and, on
the candidate-producing layer, the top-2048 blocks -- the answer of the
original ``score_topk_paged`` (logits: gluon ``deepgemm_fp8_paged_mqa_logits``;
selection: ``top_k_per_row_decode(stable=True)``; blocks: ``pick_candidate_blocks``)
at any context length. Which cells each stage writes and polls is decided per
step only in ``index_plan`` (DESIGN_v3 4.9); the CPU test there checks it.

    iscore  (a task: a run of a request's tokens x up to TASK_CHUNKS chunks
            of 128 columns, ``index_plan.score_tasks``; a wave a tile pair):
            every key load first, then each token's scores (4 chained
            16x16x32 fp8 MFMAs, relu x k-scale, gluon's head sum;
            ``harness/p31_score.py``) -> global ``ilog``; a candidate
            producer's 8-row block maxima (NaN ignored, capped at the largest
            finite, the newest block +inf) -> global ``ibmax``; then, once a
            task, the flags (ISF) of its (token, chunk)s. On the FP4 plane
            ``index_score_fp4.run_scores4`` instead (the mqa_rowgroup scorer's
            arithmetic), writing the same cells
    ilist   (a level's lists, per token): ``select.radix_select`` of a segment's
            values (level 0, after its chunks' flags) or of the lists it merges
            (level l > 0, from ISEL<l-1> / IBLK<l-1>), in index order. A list
            that is its token's last -> global (``isel``, lifted to real rows on
            a REINDEX layer; ``icand``) and, for the selection, the ready flag
            (IRDY) the attention waits on; else -> ISEL<l> / IBLK<l>. A
            candidate producer ranks its blocks first: a row with TOPK_BLOCKS
            of them or more then has its candidates in ``icand`` (ICRDY), and
            its selection ranks their scores alone, read by block in place
            order, lifted as a REINDEX row's
            (``index_plan.selects_within_candidates``)
    imerge  (a row split over the TP ranks, ``index_plan.row_shares``): each
            rank's tree ranks its share; its last list goes to every rank's
            IXSEL (plain words, then the IXRDY flag), and every rank ranks a
            split row's tp lists into its selection.

Data too large for tagged pairs (the logits, up to max_model_len a token) goes
through global memory at device scope (SC1: past the per-XCD L2): stored,
``s_waitcnt vmcnt(0)``, then the flag: a task's drain and barrier, hence
several chunks a task.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, T

from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.kernels.index_query import await_queries
from atom.models.deepseek_v41.mono.kernels.index_score_fp4 import (
    run_scores4,
    sload4,
    step_prefilters,
)
from atom.models.deepseek_v41.mono.step_meta import KMETA
from atom.mono.device.kernargs import stage_args
from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    CM_SYS,
    ballot,
    butterfly,
    head_sum,
    ld_dev,
    ld_i32,
    mfma_fp8,
    pin_v,
    popcount,
    readlane,
    rsrc,
    st_dev,
    traced,
    uniform,
    wave_prefix_dpp,
)
from atom.mono.device.select import (
    key_bits,
    order_key,
    radix_select,
    radix_slot,
    select_words,
)
from atom.mono.device.sync import POLL_MAX, preg, publish
from atom.mono.plan.arith import pick, sel
from atom.mono.plan.execution import BLOCKS, THREADS, first_task
from atom.mono.plan.shard import own_rows
from atom.mono.plan.trace import enter_stage

TILE = ip.BLOCK_ROWS
# a score task's chunks at most: 1 << this, loads in flight together
TASK_CHUNKS_LOG2 = 3
TASK_CHUNKS = 1 << TASK_CHUNKS_LOG2
TILE_BYTES = TILE * ip.DIM + TILE * 4  # 8 preshuffled rows, then 8 fp32 scales
PER_THREAD = ip.SEG // THREADS
# the selects' LDS (``select.radix_select``, 16-bit places: the rows' and the
# candidate blocks')
SEL_RADIX_WORDS = select_words(max(ip.TOPK, ip.TOPK_BLOCKS))
NEG = float("-inf")
FLT_MAX = 3.4028234663852886e38
# a negative NaN's bits (0xFFFFFFFF): the lowest order key (``order_key``)
LOWEST = -1


def scratch_pairs(tokens: int, bound_max: int, tok_par: bool = False) -> dict[str, int]:
    """The indexer's mailbox regions. A tree's last level's list is always a
    token's final one (global), so only levels below it have a region, sized
    for every tree of its kind (``index_plan.trees``; a prefilter's lists in
    the candidate blocks', ``index_plan.region_kind``). A token-parallel
    launch's selection and candidate flags are peer regions (``peer_layout``:
    its owner's)."""
    out = {"isf": tokens * ip.chunks(bound_max)}
    if not tok_par:
        out["irdy"] = tokens
        out["icrdy"] = tokens
    for kind, k in ip.KINDS.items():
        if ip.region_kind(kind) != kind:
            continue
        for level in range(ip.region_levels(kind, bound_max)):
            slots = ip.region_slots(kind, level, bound_max)
            out[f"i{kind}{level}"] = tokens * slots * k * 2
    return out


def list_flag_pairs(tokens: int, bound_max: int) -> dict[str, int]:
    """A plain-list launch's (``plain_lists``) flags: one a list of every level
    with a region (``scratch_pairs``' lists, a flag each)."""
    return {
        f"i{kind}{level}f": tokens * ip.region_slots(kind, level, bound_max)
        for kind in ip.KINDS
        if ip.region_kind(kind) == kind
        for level in range(ip.region_levels(kind, bound_max))
    }


def plain_lists(c) -> bool:
    """Does this launch hand its trees' lists off as plain words, then a flag a
    list (``_put_list``, ``_await_lists``), rather than as tagged pairs? A
    compressing layer kernel's (``layer.plain_lists``): a level's lists polled
    once by their flags, half the bytes, no stale pair re-polled. Any other
    launch's levels read their lists in one batch, where a publish's drain
    would not pay."""
    return bool(c.get("plain_lists"))


def scratch_aliases(layout, bound_max: int) -> dict[str, tuple[int, int]]:
    """A prefiltering build's "bsel" regions: each level's at the candidate
    blocks' region of that level (``index_plan.region_kind``), named apart so
    the hand-off contract tells the two trees' stages apart."""
    out = {}
    for level in range(ip.region_levels("bsel", bound_max)):
        lists = ip.region_slots("bsel", level, bound_max) * ip.TOPK
        assert lists <= ip.region_slots("blk", level, bound_max) * ip.TOPK_BLOCKS
        out[f"ibsel{level}"] = layout[f"iblk{level}"]
    return out


def _plane_ptr(plane, tile, byte):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
        plane + fx.Int64(tile) * TILE_BYTES + fx.Int64(byte),
    )


def _chunk_keys(a, t, ch0, width, wave, lane):
    """This lane's keys of chunks [ch0, ch0 + width) through token t's tile
    table (wave: a tile pair a chunk): every table load, then every key load,
    none waited on. A slot past ``width`` re-reads the last chunk (cache hits);
    a chunk past the table reads its last tile."""
    j = lane // 16
    r8 = lane % 8
    blks = [
        (ch0 + fx.min(width - 1, m)) * (ip.CHUNK // TILE) + 2 * wave + lane % 16 // 8
        for m in range(TASK_CHUNKS)
    ]
    tiles = [
        fx.Int32(
            bo.buffer_load(
                rsrc(a["itab"]),
                t * a["itab_stride"] + fx.min(blk, a["itab_len"] - 1),
                vec_width=1,
                dtype=T.i32,
            )
        )
        for blk in blks
    ]
    keys = []
    for blk, tile in zip(blks, tiles):
        ks = fx.Int32(
            fx.ptr_load(_plane_ptr(a["plane"], tile, TILE * ip.DIM + r8 * 4))
        ).bitcast(fx.Float32)
        kv = [
            fx.Vector(
                fx.ptr_load(
                    _plane_ptr(a["plane"], tile, ((4 * p + j) * TILE + r8) * 16),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for p in range(2)
        ]
        b64 = fx.Vector.from_elements(
            [kv[p][d] for p in range(2) for d in range(4)], fx.Int32
        ).bitcast(fx.Int64)
        keys.append((blk, ks, b64))
    return keys


def _token_query(a, t, lane):
    """Token t's index q (this lane's MFMA A operand) and head weights, per
    16-head half."""
    j = lane // 16
    query = []
    for h in range(2):
        qw = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iq"]),
                    ((t * ip.HEADS + h * 16 + lane % 16) * ip.DIM + (4 * p + j) * 16)
                    // 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for p in range(2)
        ]
        a64 = fx.Vector.from_elements(
            [qw[p][d] for p in range(2) for d in range(4)], fx.Int32
        ).bitcast(fx.Int64)
        wts = [
            fx.Float32(
                bo.buffer_load(
                    rsrc(a["iw"]),
                    t * ip.HEADS + h * 16 + 4 * j + e,
                    vec_width=1,
                    dtype=T.f32,
                )
            )
            for e in range(4)
        ]
        query.append((a64, wts))
    return query


@traced
def _score_chunk(c, t, bound, blocks, query, blk, ks, b64):
    """Token t's scores (``bound`` its columns, ``blocks`` its candidate
    blocks) of the tile holding ``blk``, and its block's best on a candidate
    producer; see the module."""
    lane = c["lane"]
    a = c["args"]
    r8 = lane % 8
    col = blk * TILE + r8
    terms = {}
    for h in range_constexpr(2):
        a64, wts = query[h]
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for x in range_constexpr(4):
            acc = mfma_fp8(a64[x], b64[x], acc)
        for e in range_constexpr(4):
            terms[h, e] = (fx.max(acc[e] * ks, fx.Float32(0.0)), wts[e])
    live = col < bound
    score = fx.Float32(live.select(head_sum(terms), fx.Float32(NEG)))
    if lane < 16:
        st_dev(score, a["ilog"], t * a["lstride"] + col)
    if a["iprod"] != 0:
        # a block's best visible score: its 8 rows are 8 lanes
        best = fx.Float32(fx.isnan(score).select(fx.Float32(NEG), score))
        best = fx.Float32(live.select(best, fx.Float32(NEG)))
        best = butterfly(best, (1, 2, 4), fx.max)
        best = fx.min(best, fx.Float32(FLT_MAX))
        newest = blk == blocks - 1
        best = fx.Float32(newest.select(fx.Float32(float("inf")), best))
        if (lane < 16) & (r8 == 0) & (blk < blocks):
            st_dev(best, a["ibmax"], t * a["bstride"] + blk)


@traced
def stage_iscore(c, lead, span, span_max, ch0, width, max_chunks):
    """Chunks [ch0, ch0 + width) of the ``span`` tokens from ``lead`` (traced,
    at most the static ``span_max``), which read lead's tile table
    (``index_plan.score_tasks``): the keys loaded once, every (token, chunk)
    scored, then one drain and the chunks' flags."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]
    # a thread a (token, chunk) flag; its bound loaded with the keys
    row = lead + tid // TASK_CHUNKS
    m = tid % TASK_CHUNKS
    row_bound = ld_i32(a["ibound"], fx.min(row, c["S"] - 1))
    keys = _chunk_keys(a, lead, ch0, width, wave, lane)
    # the layer kernel: the rows' queries from this launch's K1 (the key
    # loads above go out first)
    await_queries(c, lead, span, span_max)
    for r in range(span):
        tok = lead + r
        tok_bound = ld_i32(a["ibound"], tok)
        query = _token_query(a, tok, lane)
        tok_blocks = ip.blocks(tok_bound)
        for k in range_constexpr(TASK_CHUNKS):
            if ip.task_writes(tok_bound, ch0, width, k):
                _score_chunk(c, tok, tok_bound, tok_blocks, query, *keys[k])
    who = (tid < span * TASK_CHUNKS) & ip.task_writes(row_bound, ch0, width, m)
    publish(c["put"], c["isf"], row * max_chunks + ch0 + m, 1, who)


def _put_list(region, w, bits, ident):
    """A list's place: its (value bits, ident) as two plain words at word ``w``
    of its level's region (device scope, untagged): the level above reads
    them past the list's flag (``_publish_list``, ``_await_lists``)."""
    st_dev(fx.Vector.from_elements([bits, ident], fx.Int32), region.base, region.at(w))


@traced
def _publish_list(c, flag, i):
    """The CTA's list stores drained, then (thread 0) flag i of region ``flag``."""
    publish(c["put"], c[flag], i, 1, c["tid"] == 0)


@traced
def _await_lists(c, t, j, n, per, kind, level, bound, k, seg, below):
    """List j of ``level``'s inputs (``plain_lists``): the flags of the level
    ``level - 1`` lists it merges (a lane each), the barrier, then this
    thread's ``per`` places' (value bits, ident) as plain loads
    (``_put_list``'s layout) -- the pairs the tagged poll returns."""
    tid = c["tid"]
    fan = ip.fan(k, seg)
    count = ip.imin(ip.lists(bound, level - 1, k, seg) - j * fan, fan)
    if tid < count:
        c["poll"]([(c[f"i{kind}{level - 1}f"], t * below + j * fan + tid, 1)])
    gpu.barrier()
    region = c[f"i{kind}{level - 1}"]
    got = []
    for d in range_constexpr(per):
        e = fx.min(tid * per + d, n - 1)
        w = ((t * below + j * fan + e // k) * k + e % k) * 2
        v = fx.Vector(ld_dev(region.base, region.at(w), 2))
        got.append((fx.Int32(v[0]), fx.Int32(v[1])))
    return got


@traced
def stage_ilist(
    c, t, j, share, kind, level, bound_max, max_chunks, seg, gathers_ok=True
):
    """List j of ``level`` for token t (``share``: its (column bound, columns
    on this rank, split), ``_shares``; a split build's FULL rows carry no
    bound) of a tree of ``seg`` segments; see the module. Only the lists
    ``index_plan.list_count`` gives a token run. ``gathers_ok`` False: the
    tree ranks every column of its rows (a candidate producer's full tree,
    ``run_indexer``)."""
    tid = c["tid"]
    a = c["args"]
    k = ip.KINDS[kind]
    raw, cols, split = share
    col0 = 0 if split is None else _row_share(c, t)[0]
    # a split row's columns are always scored (its bound is past SPLIT_FROM)
    any_scored = ip.scored(raw) if split is None else (split != 0) | ip.scored(cols)
    slots = ip.list_slots(kind, level, bound_max, seg)
    bound = ip.kind_bound(kind, cols)
    # a candidate producer's row of TOPK_BLOCKS blocks or more: its selection
    # ranks its blocks' rows, read by block in place order
    # (``_candidate_column``); a prefiltering FULL row's blocks' final list
    # ranks its blocks' rows itself (``_select_within_blocks``)
    gathers = _gathers(c, kind, raw) if gathers_ok else False
    if j < ip.list_count(bound, level, k, seg):
        n = ip.list_inputs(bound, level, j, k, seg)
        final = ip.is_final(bound, level, k, seg)
        # the top level has one list, a token's last: it has no region above it
        to_final = True if level == ip.top_level(kind, bound_max, seg) else final
        per = ip.per_thread(level, ip.kind_bound(kind, bound_max), k, THREADS, seg)
        got = []
        if const_expr(level == 0):
            if const_expr(kind == "sel"):
                first = col0 // ip.CHUNK + seg // ip.CHUNK * j
                count = ip.share_chunks(any_scored, cols, j, seg)
                if const_expr(raw is not None):
                    # a row ranking its candidates' columns: their flag instead
                    count = sel(gathers, 0, count)
                    if const_expr(gathers is not False):  # noqa: SIM102
                        if gathers & (tid == 0):
                            c["poll"]([(_icrdy(c), t, 1)])
            else:
                first, count = ip.block_chunks(raw, j)
            if tid < count:
                c["poll"]([(c["isf"], t * max_chunks + first + tid, 1)])
            gpu.barrier()
        else:
            below = ip.list_slots(kind, level - 1, bound_max, seg)
            base = tid * per
            if const_expr(plain_lists(c)):
                got = _await_lists(c, t, j, n, per, kind, level, bound, k, seg, below)
            else:
                got = c["poll"](
                    [
                        (
                            c[f"i{kind}{level - 1}"],
                            (
                                (
                                    t * below
                                    + j * ip.fan(k, seg)
                                    + fx.min(base + d, n - 1) // k
                                )
                                * k
                                + fx.min(base + d, n - 1) % k
                            )
                            * 2,
                            2,
                        )
                        for d in range(per)
                    ]
                )
        src, stride = (
            (a["ilog"], a["lstride"]) if kind == "sel" else (a["ibmax"], a["bstride"])
        )

        def load(q, i):
            if const_expr(level == 0):
                # a quad stays in the row: strides are whole chunks / blocks
                col = col0 + j * seg + i
                if const_expr(kind == "sel" and raw is not None):
                    col = _candidate_column(c, t, col, gathers)
                v = fx.Vector(ld_dev(src, t * stride + col, 4))
                return [fx.Int32(v[e]) for e in range(4)]
            return [got[4 * q + e][0] for e in range(4)]

        # a final selection's winners by place (``hist``: free once the passes
        # are done), lifted to their rows one a thread after the routine
        slot = c["sel_lds"]["hist"]

        if const_expr(kind == "sel"):
            # a list above: written by place here (none at the top level)
            listed = (
                None
                if to_final is True
                else (c[f"i{kind}{level}"], ip.lists(bound, level, k, seg) > 1)
            )
            _select_sel(
                c, t, j, n, per, load, got, level, seg, slots, to_final, listed,
                col0, split,
            )  # fmt: skip
            if to_final:
                _final_rows(c, t, slot, split, gathers)
        else:
            idents = _select_blk(
                c, t, j, n, per, load, got, level, seg, slots, to_final, kind
            )
            if const_expr(kind == "bsel"):  # noqa: SIM102
                if final & gathers:
                    _select_within_blocks(c, t, idents, raw)
        # a selection's flag for the attention (a split row's answer's for
        # every rank's merge instead; a prefiltering row's from its blocks'
        # final list); the candidate blocks' (``icand``) for this row's
        # selection within them and, in a token-parallel launch, every rank's
        # ``await_candidates``
        if final:
            _publish_final(c, "icrdy" if kind == "blk" else "irdy", t, split)


def _gathers(c, kind, raw):
    """Does row ``raw`` (its bound; None: a split row's share) rank its
    blocks' rows: a prefiltering FULL row past ``TOPK`` blocks
    (``index_plan.prefilters``; its blocks' tree runs no other), a candidate
    producer's of ``TOPK_BLOCKS`` blocks or more
    (``index_plan.selects_within_candidates``)."""
    if const_expr(raw is None):
        return False
    if const_expr(kind == "bsel"):
        return ip.prefilters(raw)
    prod = c["args"]["iprod"] != 0
    if const_expr(isinstance(prod, bool)):
        # the layer kernel's kind (``layer.index_constants``): no row of
        # another kind's build gathers, none of its code traced
        return prod and ip.selects_within_candidates(raw)
    return prod & ip.selects_within_candidates(raw)


@traced
def _select_sel(
    c, t, j, n, per, load, got, level, seg, slots, to_final, listed, col0=0,
    split=None,
):  # fmt: skip
    """The top-512 of a selection list's ``n`` values (``select.radix_select``:
    keys in registers, a pass whose digit is taken whole ends the search, the
    winners into slots in place order), then a place a thread: a final list's
    columns into the slots (``_final_rows``) -- a split row's (bits, column)
    pairs to every rank's merge instead (``_put_place``) --, another's into
    its region ``listed`` (region, put?). A merge's columns go by place
    through ``keys`` (its inputs' own); level 0's are its segment's past the
    share's first column ``col0``."""
    tid = c["tid"]
    k = ip.TOPK
    keys, slot, rlds = c["sel_lds"]["keys"], c["sel_lds"]["hist"], c["sel_lds"]["hi"]
    base = tid * per
    last = fx.max(n - 1, 0) & ~3
    us = []
    for q in range_constexpr(per // 4):
        quad = load(q, fx.min(base + 4 * q, last))
        us += [order_key(quad[e]) for e in range(4)]
    if const_expr(level > 0):
        for d in range_constexpr(per):
            fx.ptr_store(got[d][1], keys + (base + d))
    n_out = radix_select(rlds, tid, us, base, n, k)
    for p in range_constexpr((k + THREADS - 1) // THREADS):
        place = tid + THREADS * p
        if place < k:
            u, idx = radix_slot(rlds, place, n_out, k)
            won = idx >= 0
            if const_expr(level == 0):
                col = col0 + j * seg + idx
            else:
                col = fx.Int32(fx.ptr_load(keys + fx.max(idx, 0)))
            ident = won.select(col, fx.Int32(-1))
            bits = won.select(key_bits(u), fx.Float32(NEG).bitcast(fx.Int32))
            if to_final:
                fx.ptr_store(ident, slot + place)
                if const_expr(split is not None):  # noqa: SIM102
                    if split != 0:
                        _put_place(c, t, place, bits, ident)
            if const_expr(listed is not None):
                region, more = listed
                w = ((t * slots + j) * k + place) * 2
                if more:
                    if const_expr(plain_lists(c)):
                        _put_list(region, w, bits, ident)
                    else:
                        c["put_words"](region, w, [bits, ident])
    gpu.barrier()
    if const_expr(listed is not None and plain_lists(c)):
        region, more = listed
        if more:
            _publish_list(c, f"{region.region}f", t * slots + j)


@traced
def _select_blk(c, t, j, n, per, load, got, level, seg, slots, to_final, kind):
    """A block list: the top-k (the kind's: a candidate producer's 2048, a
    prefilter's 512) of its ``n`` block maxima (``select.radix_select``, as
    ``_select_sel``), a place a thread out to the level's region, or a
    producer's final list to ``icand`` (its candidate table row; a
    prefilter's final list is its own row's alone). A merge's
    blocks go by place through ``keys`` (its inputs' own); level 0's are its
    segment's. -> this thread's places' blocks (-1 past the list), in place
    order."""
    tid = c["tid"]
    idents = []
    k = ip.KINDS[kind]
    keys, rlds = c["sel_lds"]["keys"], c["sel_lds"]["hi"]
    base = tid * per
    last = fx.max(n - 1, 0) & ~3
    us = []
    for q in range_constexpr(per // 4):
        quad = load(q, fx.min(base + 4 * q, last))
        us += [order_key(quad[e]) for e in range(4)]
    if const_expr(level > 0):
        for d in range_constexpr(per):
            fx.ptr_store(got[d][1], keys + (base + d))
    n_out = radix_select(rlds, tid, us, base, n, k)
    for p in range_constexpr(k // THREADS):
        place = tid + THREADS * p
        u, idx = radix_slot(rlds, place, n_out, k)
        won = idx >= 0
        if const_expr(level == 0):
            ident = won.select(j * seg + idx, fx.Int32(-1))
        else:
            ident = won.select(
                fx.Int32(fx.ptr_load(keys + fx.max(idx, 0))), fx.Int32(-1)
            )
        idents.append(ident)
        if to_final:
            # a producer's final list is the REINDEX layers' candidate table;
            # a prefiltering row's blocks are only its own (``idents``)
            if const_expr(kind == "blk"):
                _st_out(c, ident, "icand", t * ip.TOPK_BLOCKS + place)
        else:
            bits = won.select(key_bits(u), fx.Float32(NEG).bitcast(fx.Int32))
            w = ((t * slots + j) * k + place) * 2
            if const_expr(plain_lists(c)):
                _put_list(c[f"i{kind}{level}"], w, bits, ident)
            else:
                c["put_words"](c[f"i{kind}{level}"], w, [bits, ident])
    gpu.barrier()
    if const_expr(plain_lists(c) and to_final is not True):
        # a list below its token's last: its flag past its plain words (a
        # traced ``to_final``: its else branch)
        if to_final:
            pass
        else:
            _publish_list(c, f"i{kind}{level}f", t * slots + j)
    return idents


@traced
def _candidate_column(c, t, col, gathers):
    """The ``ilog`` column of token t's column ``col`` as its selection ranks
    it: on a row ranking its candidates' columns (``gathers``,
    ``index_plan.candidate_bound``) place col // 8's block's row col % 8,
    the place's block from ``icand`` (this launch's: read at device scope),
    lifted back the same way by ``_selected_rows``; else ``col`` itself. A
    quad never crosses a block (``col`` a multiple of 4)."""
    out = col
    if gathers:
        off = ip.candidate_offset(t, col)
        block = fx.Int32(ld_dev(c["args"]["icand"], off))
        out = block * TILE + col % TILE
    return out


# a prefiltering row's selection: a block a thread, its rows a thread's
# values of one REINDEX_SEG list
assert ip.TOPK == THREADS and ip.PREFILTER_COLS == ip.REINDEX_SEG


@traced
def _select_within_blocks(c, t, idents, bound):
    """A prefiltering row's selection (``index_plan.prefilters``), in the CTA
    whose final list ranked its TOPK blocks (``idents``: place ``tid``'s,
    ascending): place p's block's eight scores are the list's values 8p ..
    8p + 7 -- the newest block's rows past ``bound`` the lowest key
    (``LOWEST``), never taken: the row holds more than TOPK visible ones --,
    ranked as one REINDEX_SEG list (``_select_sel``) and lifted back through
    the blocks, kept in LDS by place (``_final_rows_of``). The same values in
    the same places as a candidate producer's list read by block
    (``_candidate_column``): the same ids."""
    a = c["args"]
    tid = c["tid"]
    blocks = c["sel_lds"]["keys"]
    (block,) = idents
    fx.ptr_store(block, blocks + tid)
    base = t * a["lstride"] + block * TILE
    quads = []
    for h in range_constexpr(2):
        v = fx.Vector(ld_dev(a["ilog"], base + 4 * h, 4))
        col = block * TILE + 4 * h
        quads.append(
            [(col + e < bound).select(fx.Int32(v[e]), Int32(LOWEST)) for e in range(4)]
        )

    def load(q, i):
        return quads[q]

    n = Int32(ip.PREFILTER_COLS)
    per = ip.PREFILTER_COLS // THREADS
    _select_sel(c, t, 0, n, per, load, [], 0, ip.REINDEX_SEG, 0, True, None)
    _final_rows_of(c, t, c["sel_lds"]["hist"], blocks=blocks)


def _icrdy(c):
    """This rank's ICRDY: token t's candidate blocks out (``icand``), what its
    selection within them reads (``_candidate_column``); in a token-parallel
    launch the peer region every row's owner puts on every rank."""
    if const_expr(c["tok_par"]):
        return preg(c["sym"], c["peer"], "icrdy")
    return c["icrdy"]


@traced
def _final_rows(c, t, slot, split=None, lift=False):
    """Token t's final selection out of the winners' slots (``stage_ilist``'s
    emit, by place): thread p lifts place p's column (``_selected_rows``) and
    stores it whole -- the 512 winners' table reads alone, not every ranked
    key's before the passes, and contiguous stores. A padding place (-1) keeps
    row -1 and pool row 0. The barrier ends the slots' reads before the CTA's
    next list reuses them. A split row's goes to every rank's merge instead,
    as selected (``_put_place``). ``lift``: a row's columns within its
    candidates, lifted as a REINDEX layer's (a split row never ranks within
    them)."""
    if const_expr(split is None):
        _final_rows_of(c, t, slot, lift)
    else:
        if split == 0:
            _final_rows_of(c, t, slot)


@traced
def _final_rows_of(c, t, slot, lift=False, blocks=None):
    """``_final_rows``' for an unsplit row; ``blocks``: ``_selected_rows``'."""
    tid = c["tid"]
    for p in range_constexpr((ip.TOPK + THREADS - 1) // THREADS):
        place = tid + THREADS * p
        if place < ip.TOPK:
            ident = fx.ptr_load(slot + place)
            row, pool_row = _selected_rows(c, t, ident, lift, blocks)
            # the attention reads the pool rows; the selection only check mode
            # compares, which never runs token parallel: this rank's alone
            st_dev(row, c["args"]["isel"], t * ip.TOPK + place)
            _st_out(c, (ident >= 0).select(pool_row, 0), "irow", t * ip.TOPK + place)
    gpu.barrier()


@traced
def _selected_rows(c, t, ident, lift=False, blocks=None):
    """Column ``ident`` of token t as a selection holds it (a REINDEX layer's
    column within its candidates, or a ``lift`` one -- a candidate
    producer's, ``_candidate_column`` --, lifted back to the row it stands
    for) and as the
    attention reads it: its pool row, through the block table (``attention.
    _key_row``'s arithmetic; every layer sharing this selection shares its KV
    owner, so its row). Keep candidate loads inside the token's candidate
    row; FULL and padding discard their values. A ``lift`` row's candidates
    are this launch's: read at device scope (a REINDEX layer's are an
    earlier launch's, a plain load). ``blocks``: a prefiltering row's blocks
    by place in this CTA's LDS (``_select_within_blocks``), its column lifted
    through them."""
    a = c["args"]
    if const_expr(blocks is not None):
        cand = fx.Int32(fx.ptr_load(blocks + fx.max(ident, 0) // TILE))
        lift = True
    else:
        off = ip.candidate_offset(t, ident)
        cand = ld_i32(a["icand"], off)
        if const_expr(lift is not False):  # noqa: SIM102
            if lift:
                cand = fx.Int32(ld_dev(a["icand"], off))
    lifted = cand * TILE + fx.max(ident, 0) % TILE
    lifts = (a["ilift"] != 0) | lift
    row = fx.Int32((lifts & (ident >= 0)).select(lifted, ident))
    toff = fx.Int32(
        bo.buffer_load(rsrc(a["kmeta"]), t * KMETA + 2, vec_width=1, dtype=T.i32)
    )
    rpp = a["rows_per_page"]
    live = fx.max(row, 0)
    page = fx.Int32(
        bo.buffer_load(rsrc(a["table"]), toff + live // rpp, vec_width=1, dtype=T.i32)
    )
    # an FP8 pool's planes: a PAGE the owner's rows alone, from row 0
    # (``V41PoolGeometry.main_offset``)
    page_rows, main_off = (rpp, 0) if c["kv_fp8"] else (a["page_rows"], a["main_off"])
    return row, page * page_rows + main_off + live % rpp


def _st_out(c, v, name, i):
    """Word i of output ``name``: this rank's, or in a token-parallel launch,
    which selects only its own rows (``_own_rows``), every rank's copy. The
    outputs live in the peer buffer's plain part (``peer_layout.plain_layout``),
    at one offset from every rank's base."""
    a = c["args"]
    if const_expr(c["tok_par"]):
        off = a[name] - c["sym"]
        for base in c["bases"]:
            bo.buffer_store(v, rsrc(base + off), i, cache_modifier=CM_SYS)
    else:
        st_dev(v, a[name], i)


@traced
def _publish_all(c, region, t):
    """Token t's flag in ``region`` after this CTA's outputs: this rank's
    scratch, or in a token-parallel launch every rank's peer region."""
    if const_expr(c["tok_par"]):
        _publish_peers(c, region, t)
    else:
        publish(c["put"], c[region], t, 1, c["tid"] == 0)


def _publish_peers(c, region, i):
    """Flag i of every rank's peer region ``region`` after this CTA's outputs."""
    flags = [preg(base, c["peer"], region) for base in c["bases"]]

    def put_each(dsts, i, v):
        for dst in dsts:
            c["put"](dst, i, v)

    publish(put_each, flags, i, 1, c["tid"] == 0)


@traced
def _publish_final(c, region, t, split):
    """Token t's final list published: its selection's flag, or a split row's
    answer's (IXRDY [token][source rank]) for every rank's merge."""
    if const_expr(split is None):
        _publish_all(c, region, t)
    else:
        if split != 0:
            _publish_peers(c, "ixrdy", t * c["d"].tp + c["rank"])
        else:
            _publish_all(c, region, t)


def _put_place(c, t, place, bits, ident):
    """Place ``place`` of a split row's answer on this rank, (value bits,
    column), into every rank's IXSEL [token][source rank][TOPK] (the peer
    buffer's plain part, at one offset from every rank's base) as the select
    hands it out; its flag after the CTA's drain (``_publish_final``)."""
    off = c["args"]["ixsel"] - c["sym"]
    pair = fx.Vector.from_elements([bits, ident], fx.Int32)
    w = ((t * c["d"].tp + c["rank"]) * ip.TOPK + place) * 2
    for base in c["bases"]:
        bo.buffer_store(pair, rsrc(base + off), w, cache_modifier=CM_SYS)


@traced
def await_candidates(c, s, bid):
    """A token-parallel launch of the candidate-producing layer ends only once
    every rank's rows' candidate blocks are in this rank's copy: the host's
    candidate table reads them after it (one CTA waits, at the launch's end)."""
    enter_stage("k2a.icwait")
    if (c["args"]["iact"] != 0) & (c["args"]["iprod"] != 0) & (bid == 0):
        flags = preg(c["sym"], c["peer"], "icrdy")
        for t0 in range_constexpr(0, s, POLL_MAX):
            c["poll"]([(flags, t, 1) for t in range(t0, min(t0 + POLL_MAX, s))])


def _own_rows(c, s):
    """(first row, rows) this rank scores and selects: every row, or in a
    token-parallel launch its own (``token_par.own_rows``) -- a row's
    selection depends on that row alone, and ``_st_out`` hands it to every rank."""
    if const_expr(c["tok_par"]):
        return own_rows(s, c["d"].tp, c["rank"])
    return 0, s


# the kernel arguments the selection's trees read (``stage_ilist`` and the
# selects, rows and outputs past it; ``run_indexer``'s choice of trees), read
# past the scores (``kernargs.stage_args``)
TREE_ARGS = (
    "ilift", "iprod", "ibound", "iplan", "ilog", "lstride", "ibmax", "bstride",
    "icand", "isel", "irow", "ixsel", "kmeta", "table", "rows_per_page",
    "page_rows", "main_off",
)  # fmt: skip

# a candidate producer's selection tasks' first CTA when they take every column:
# past its blk tree's first-level lists (6 rows x 7 segments at 400K columns)
PROD_SEL0 = 48
# a candidate producer's widest row up to which its selection takes every
# column (32 segments: 6 rows' first level within the grid beside the blk tree;
# at 400K columns, 49 segments, it ran slower than the compacted columns)
PROD_FULL_MAX = 32 * ip.SEG


@traced
def run_indexer(c, s, bid, bound_max):
    """Every indexer stage of a selecting layer, the tasks of each laid out from
    the step's bounds (``index_plan``): only live tasks. The bounds were written
    before this launch: plain loads."""
    max_chunks = ip.chunks(bound_max)
    t0, n = _own_rows(c, s)
    # the FP4 scorer reads its arguments itself (``SCORE4_ARGS``): the
    # trees' are read past it, none held through its walk
    if const_expr(c["index_fp4"]):
        run_scores4(c, t0, n, bid, max_chunks)
    else:
        run_scores(c, t0, n, bid, _bounds(c, t0, n), max_chunks)
    # the trees' arguments read here, on a view of ``c``: none held past the
    # indexer
    c = c | {}
    stage_args(c, TREE_ARGS)
    a = c["args"]
    # a candidate producer's blocks first: its long rows' selection ranks
    # only their rows (``index_plan.selects_within_candidates``), a CTA's
    # tasks in this order
    if a["iprod"] != 0:
        ((blk, bseg),) = ip.trees("blk", bound_max)
        _run_tree(c, t0, n, bid, "blk", _whole(c, t0, n), blk, max_chunks, bseg)
    # a prefiltering build's FULL layer on a step that prefilters (the step's
    # choice, every row alike: ``index_plan.prefilter_step``): its blocks'
    # tree, then its selection (``_run_prefiltered``) -- ahead of every other
    # selection tree, as a candidate producer's blocks
    if const_expr(c["index_prefilter"]):  # noqa: SIM102
        # a FULL row's plan only: a REINDEX layer's ``iplan`` is a dummy
        if (a["ilift"] == 0) & (a["iprod"] == 0):  # noqa: SIM102
            if step_prefilters(c):
                _run_prefiltered(c, t0, n, bid, bound_max, max_chunks)
    # the selection's trees (``index_plan.trees``): the columns', a REINDEX
    # row's -- a candidate producer's too, over its candidates
    (full, seg), (reindex, rseg) = ip.trees("sel", bound_max)
    if a["ilift"] != 0:
        _run_tree(c, t0, n, bid, "sel", _whole(c, t0, n), reindex, max_chunks, rseg)
    elif a["iprod"] != 0:
        bound = _lane_bound(c, t0, n)
        # a narrow build (``index_plan.producer_ranks_every_column``): every
        # column on a step whose rows are at most PROD_FULL_MAX
        if const_expr(ip.producer_ranks_every_column(s)):
            full_tree = uniform(lane_max(bound)) <= PROD_FULL_MAX
        else:
            full_tree = False
        if full_tree:
            # every column, a FULL row's tree, on CTAs from PROD_SEL0 (past the
            # blk tree's first level), beside the blk tree: the same answer
            # (every top-512 row lies in a block whose maximum reaches it)
            _run_tree(
                c, t0, n, bid, "sel", _whole(c, t0, n), full, max_chunks, seg,
                first=PROD_SEL0, gathers_ok=False,
            )  # fmt: skip
        else:
            # its candidates' columns (``index_plan.candidate_bound``), apart
            # from a REINDEX row's tree: that one computes none
            cols = ip.candidate_bound(bound)
            _run_tree(
                c, t0, n, bid, "sel", (_whole_of, cols), reindex, max_chunks, rseg
            )
    else:
        if const_expr(c["index_prefilter"]):
            # a step that does not prefilter: as a build without the prefilter
            if ~step_prefilters(c):
                rows = _whole(c, t0, n)
                _run_tree(c, t0, n, bid, "sel", rows, full, max_chunks, seg)
        else:
            _run_tree(c, t0, n, bid, "sel", _shares(c, t0, n), full, max_chunks, seg)
            if const_expr(c["index_split"]):
                _run_merge(c, t0, n, bid)


@traced
def _run_prefiltered(c, t0, n, bid, bound_max, max_chunks):
    """A FULL layer of a prefiltering build on a step that prefilters
    (``index_plan.prefilter_step``): where a row is past TOPK blocks
    (``index_plan.prefilters``; a step without runs none of the blocks'
    tree) the blocks' tree over those rows' block keys (``_block_keys``),
    whose final list ranks the rows of the row's TOPK best blocks
    (``_select_within_blocks``); every other row's at most PREFILTER_COLS
    columns as one REINDEX_SEG list."""
    bound = _lane_bound(c, t0, n)
    rows = (_whole_of, bound)
    if ip.prefilters(uniform(lane_max(bound))):
        ((bsel, bseg),) = ip.trees("bsel", bound_max)
        _run_tree(
            c, t0, n, bid, "bsel", rows, bsel, max_chunks, bseg, ip.prefilters
        )  # fmt: skip
    _, rseg = ip.trees("sel", bound_max)[1]
    cols = min(bound_max, ip.PREFILTER_COLS)
    _run_tree(c, t0, n, bid, "sel", rows, cols, max_chunks, rseg, ip.ranks_whole)


def _bounds(c, t0, n):
    return [ld_i32(c["args"]["ibound"], t0 + t) for t in range(n)]


def _lane_bound(c, t0, n):
    """Row t0 + lane's bound (a lane a row, ``_run_tree``; a lane past the
    rows reads the last row's). Its word afresh (``pin_v``): CSE'd with the
    other stages' reads of a row a lane it is a VGPR held through the launch."""
    return ld_i32(c["args"]["ibound"], pin_v(t0 + fx.min(c["lane"], fx.Int32(n) - 1)))


def _whole(c, t0, n):
    """A tree's rows as (decode, the word of row t0 + lane): the decode gives
    a row's (column bound, columns, split) from its word. Here every row's
    bound, all its columns, unsplit (split None: a build or tree that never
    splits)."""
    return _whole_of, _lane_bound(c, t0, n)


def _shares(c, t0, n):
    """A FULL layer's rows (``_whole``'s form) in a build that splits
    (``AttnPostBuild.index_split``): a row's word from the step's plan past its
    tasks (``index_plan.share_word``; a whole row's columns are its bound,
    which the tree then needs no more of), decoded at its use; the share's
    first column at its use (``_row_share``)."""
    if const_expr(not c["index_split"]):
        return _whole(c, t0, n)
    row = ip.share_row(BLOCKS, t0) + fx.min(c["lane"], fx.Int32(n) - 1)
    return _share_of, ld_i32(c["args"]["iplan"], row * 4 + 1)


def _share_of(word):
    """A row's share from its ``share_word``: no bound (``stage_ilist``)."""
    return None, ip.word_cols(word), ip.word_split(word)


def _whole_of(bound):
    return bound, bound, None


def _row_share(c, t):
    """Row t's (first column, ``share_word``, 0, 0) on this rank -- row 0's
    word ``PREFILTER_WORD`` the step's ``prefilter_step``
    (``index_plan.fill_shares``) --, a scalar load."""
    share0 = fx.Int64(ip.share_row(BLOCKS, 0) * 16)
    return sload4(c["args"]["iplan"] + share0 + fx.Int64(t) * 16)


@traced
def run_scores(c, t0, n, bid, bounds, max_chunks):
    """The score stage's tasks (``index_plan.score_tasks``) over rows t0 ..
    t0 + n. A request's tokens share its tile table (key metadata word 2: its
    block table offset); a REINDEX layer's are each token's own candidates."""
    assert n * TASK_CHUNKS <= THREADS, n  # a thread a (token, chunk) flag
    a = c["args"]
    reindex = a["ilift"] != 0
    owners = [
        sel(reindex, t0 + t, ld_i32(a["kmeta"], (t0 + t) * KMETA + 2)) for t in range(n)
    ]
    counts, spans, width_log2 = ip.score_tasks(bounds, owners, BLOCKS, TASK_CHUNKS_LOG2)
    width = Int32(1) << width_log2
    enter_stage("k2a.iscore")
    for task in range(first_task(bid, 0), ip.flat_total(counts), BLOCKS):
        lead, i = ip.flat_task(counts, task)
        stage_iscore(
            c, t0 + lead, pick(spans, lead), n, i << width_log2, width, max_chunks
        )


@traced
def _run_tree(
    c, t0, n, bid, kind, rows, bound_max, max_chunks, seg, gate=None, first=0,
    gathers_ok=True,
):  # fmt: skip
    """A ``kind`` tree's levels over ``rows`` (decode, the word of row
    ``lane``); ``gate(raw bound)``: the rows it runs
    (``index_plan.kind_lists``). A level's tasks are its rows' lists laid row
    after row (``index_plan.flat_task``'s order) from CTA ``first``, counted a
    lane a row: a CTA finds its task's row by a ballot, so no SGPR holds a
    row's word or count through the trees. ``gathers_ok``: ``stage_ilist``'s."""
    decode, words = rows
    lane = c["lane"]
    for level in range_constexpr(ip.top_level(kind, bound_max, seg) + 1):
        lists = ip.kind_lists(kind, decode(words), level, seg, gate)
        count = (lane < n).select(lists, fx.Int32(0))
        through = wave_prefix_dpp(count)
        enter_stage(f"k2a.i{kind}{level}")
        for task in range(first_task(bid, first), readlane(through, 63), BLOCKS):
            # the rows wholly before the task: its own row's index
            t = popcount(ballot(through <= task))
            j = task - readlane(through - count, t)
            share = decode(readlane(words, t))
            stage_ilist(
                c, t0 + t, j, share, kind, level, bound_max, max_chunks, seg,
                gathers_ok,
            )  # fmt: skip


@traced
def _run_merge(c, t0, n, bid):
    """The merges of the step's split rows (``stage_imerge``), a row a CTA from
    CTA 0 -- the CTAs whose selection lists end first."""
    enter_stage("k2a.imerge")
    for t in range(first_task(bid, 0), n, BLOCKS):
        if ip.word_split(_row_share(c, t0 + t)[1]) != 0:
            stage_imerge(c, t0 + t)


@traced
def stage_imerge(c, t):
    """Split row t's selection: every rank's answer (TOPK (value bits, column)
    pairs, ``_put_place``; rank order is column order) ranked as one list --
    the top-512 of them is the unsplit tree's (``index_plan.row_shares``) --
    into its slots, rows and IRDY as an unsplit row's last list."""
    tid = c["tid"]
    tp = c["d"].tp
    n = tp * ip.TOPK
    per = n // THREADS
    flags = preg(c["sym"], c["peer"], "ixrdy")
    if tid < tp:
        c["poll"]([(flags, t * tp + tid, 1)])
    gpu.barrier()
    # the peers' plain stores, past their flags: loads at their scope
    src = rsrc(c["args"]["ixsel"])
    base = t * n + tid * per
    words = [
        fx.Vector(
            bo.buffer_load(
                src, (base + 2 * w) * 2, vec_width=4, dtype=T.i32, cache_modifier=CM_SYS
            )
        )
        for w in range(per // 2)
    ]
    got = [
        (fx.Int32(words[d // 2][2 * (d % 2)]), fx.Int32(words[d // 2][2 * (d % 2) + 1]))
        for d in range(per)
    ]

    def load(q, i):
        return [got[4 * q + e][0] for e in range(4)]

    _select_sel(c, t, 0, fx.Int32(n), per, load, got, 1, ip.SEG, 0, True, None)
    _final_rows_of(c, t, c["sel_lds"]["hist"])
    _publish_all(c, "irdy", t)
