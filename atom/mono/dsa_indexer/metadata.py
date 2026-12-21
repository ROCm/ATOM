# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode step's metadata, in one launch (``_step_meta_kernel``): each
token's window ring row and window key metadata (``token_meta``), and the FP4
score stage's FULL-layer tasks a ratio. The standalone indexer's
(``write_step_meta``) lays its tasks out a CTA each, its rank's share of a
split request (``_rank_chunks``), with each row's request group (``ix_meta``,
under TP) and the step's flag resets; the mono layers' (``SHARES``:
``deepseek_v41.mono.step_meta.write_step_meta``) with each row's column share
and the prefilter word (``_share_walk_plan``); a DSpark draft block's
(``DRAFT``: ``step_meta.write_draft_step_meta``) its rows' positions and keys
alone (``draft_token_meta``)."""

import triton
import triton.language as tl

from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer import tp_plan as tp
from atom.mono.dsa_indexer.selection_plan import SHORT_VERIFY_CTX, SPLIT_MIN
from atom.mono.dsa_indexer.tp_plan import IX_WORDS, WIDE_SHORT_CTX
from atom.mono.plan.execution import BLOCKS

# a token's window key metadata words: first window position, window count,
# block table offset, slot row base
KMETA = 4
# a row's work modes (``tp_plan``), as the Triton kernels name them
_LOCAL = tl.constexpr(tp.LOCAL)
_OWNED = tl.constexpr(tp.OWNED)
_SPLIT = tl.constexpr(tp.SPLIT)
# ``ix_meta``'s words a row, as the Triton kernels read it
_IX = tl.constexpr(IX_WORDS)
# the mono layers' plan (``_share_walk_plan``): a request's column split
# (``plan.row_shares``), the select tree it keeps, the prefilter word
# (``plan.prefilter_step``) and where the shares and that word sit
_SPLIT_FROM = tl.constexpr(ip.SPLIT_FROM)
_SPLIT_UNIT = tl.constexpr(ip.SPLIT_UNIT)
_SPLIT_BIT = tl.constexpr(ip.SPLIT_BIT)
_SPLIT_DEEP_ROWS = tl.constexpr(ip.SPLIT_DEEP_ROWS)
_SEG = tl.constexpr(ip.SEG)
_FAN = tl.constexpr(ip.fan(ip.TOPK))
_PREFILTER_COLS = tl.constexpr(ip.PREFILTER_COLS)
_PREFILTER_LONG = tl.constexpr(ip.PREFILTER_LONG)
_BLOCK_ROWS = tl.constexpr(ip.BLOCK_ROWS)
_SHARE0 = tl.constexpr(ip.share_row(BLOCKS, 0))
_PREFILTER_AT = tl.constexpr(ip.prefilter_at(BLOCKS))


@triton.jit
def _request_groups(batch_ids, lo, hi, BLOCK: tl.constexpr):
    t = lo + tl.arange(0, BLOCK)
    live = t < hi
    ids = tl.load(batch_ids + t, mask=live, other=-1)
    prev = tl.load(batch_ids + t - 1, mask=live & (t > lo), other=-1)
    boundary = live & ((t == lo) | (ids != prev))
    start = boundary & (ids >= 0)
    first = tl.associative_scan(tl.where(start, t, lo), 0, running_max)
    ends = tl.associative_scan(tl.where(boundary, t, hi), 0, _running_min, reverse=True)
    next_row = tl.gather(ends, tl.minimum(tl.arange(0, BLOCK) + 1, BLOCK - 1), 0)
    next_row = tl.where(t + 1 < hi, next_row, hi)
    end = tl.gather(next_row, first - lo, 0)
    ordinal = tl.cumsum(start.to(tl.int32), 0) - 1
    return (
        t,
        live & (ids >= 0),
        start,
        first,
        end,
        ordinal,
        tl.sum(start.to(tl.int32), 0),
    )


@triton.jit
def _request_work(
    batch_ids,
    positions,
    lo,
    hi,
    RATIO: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    SHORT_CTX: tl.constexpr,
    SPLIT_CTX: tl.constexpr,
):
    """The step's TP work decision for the rows [lo, hi), made here once for
    the walk plan (``_rank_chunks``) and each row's work (``_row_work``, which
    the indexer kernel reads: ``tp_work.row_work``); ``tp_plan.reference_work``
    on the host. A row's bound is ``(position + 1) // RATIO`` (the step's
    ``visible``). ``local``: no request's first row past SHORT_CTX; ``split``:
    a request's keys split over the WORLD ranks, else owned by one;
    ``span``: a split request's chunks a rank."""
    t, live, start, first, end, request, requests = _request_groups(
        batch_ids, lo, hi, BLOCK
    )
    last_pos = tl.load(positions + end - 1, mask=live, other=-1)
    request_bound = ((last_pos + 1) // RATIO).to(tl.int32)
    first_pos = tl.load(positions + first, mask=start, other=-1)
    first_bound = ((first_pos + 1) // RATIO).to(tl.int32)
    local = tl.sum((start & (first_bound > SHORT_CTX)).to(tl.int32), 0) == 0
    total = tl.sum(tl.where(start, request_bound, 0), 0)
    split = ((requests < WORLD) & (request_bound > SHORT_CTX)) | (
        (request_bound > SPLIT_CTX) & (2 * WORLD * request_bound > total)
    )
    span = ((request_bound + CHUNK - 1) // CHUNK + WORLD - 1) // WORLD
    return t, live, request, local, split, span


@triton.jit
def _row_work(
    meta,
    batch_ids,
    positions,
    n,
    RATIO: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    SHORT_CTX: tl.constexpr,
    SPLIT_CTX: tl.constexpr,
):
    """Each row's work on this rank, ``IX_WORDS`` words 4 .. 6 of ``meta``:
    its mode (``tp_plan.LOCAL`` / ``OWNED`` / ``SPLIT``), its first key column
    and its key count (``tp_plan.work_kind`` / ``key_window``; 0 for a pad)."""
    t, live, request, local, split, span = _request_work(
        batch_ids, positions, 0, n, RATIO, CHUNK, BLOCK, WORLD, SHORT_CTX, SPLIT_CTX
    )
    pos = tl.load(positions + t, mask=live, other=-1)
    bound = ((pos + 1) // RATIO).to(tl.int32)
    mode = tl.where(local, _LOCAL, tl.where(split, _SPLIT, _OWNED))
    mode = tl.where(live, mode, _LOCAL)
    cols = span * CHUNK
    first = tl.where(mode == _SPLIT, RANK * cols, 0)
    count = tl.maximum(tl.minimum(bound - first, cols), 0)
    owns = (mode == _LOCAL) | (request % WORLD == RANK)
    count = tl.where(mode == _SPLIT, count, tl.where(owns, tl.maximum(bound, 0), 0))
    count = tl.where(live, count, 0)
    m = t < n
    tl.store(meta + t * _IX + 4, mode, mask=m)
    tl.store(meta + t * _IX + 5, first, mask=m)
    tl.store(meta + t * _IX + 6, count, mask=m)
    tl.store(meta + t * _IX + 7, tl.zeros_like(count), mask=m)


@triton.jit
def _rank_chunks(
    batch_ids,
    positions,
    lo,
    hi,
    top,
    lead,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    SHORT_CTX: tl.constexpr,
    SPLIT_CTX: tl.constexpr,
):
    _t, live, request, local, split, span = _request_work(
        batch_ids, positions, lo, hi, RATIO, CHUNK, BLOCK, WORLD, SHORT_CTX, SPLIT_CTX
    )
    offset = tl.where(~local & split, RANK * span, 0)
    need = tl.maximum(tl.minimum((top + CHUNK - 1) // CHUNK - offset, span), 0)
    owns = request % WORLD == RANK
    need = tl.where(
        local,
        (top + CHUNK - 1) // CHUNK,
        tl.where(split, need, tl.where(owns, (top + CHUNK - 1) // CHUNK, 0)),
    )
    need = tl.where(lead & live & (top > TOPK), need, 0)
    return offset, need


@triton.jit
def running_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def token_meta(
    batch_ids,
    slots,
    positions,
    ring_rel,
    key_meta,
    table_stride,
    slot_rows,
    ring_slots,
    window_size,
    n,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """A decode step's per-token integers: each token's window ring row (-1 a
    pad) and its window key metadata (``KMETA`` words)."""
    i = tl.arange(0, BLOCK)
    m = i < n
    batch = tl.load(batch_ids + i, mask=m, other=-1).to(tl.int64)
    live = batch >= 0
    row = tl.maximum(batch, 0)
    slot = tl.load(slots + row, mask=m, other=0).to(tl.int64)
    pos = tl.load(positions + i, mask=m, other=0).to(tl.int64)
    # the bf16 pool's WindowParams: slot * slot_rows + pos % ring_slots; -1 a pad
    rel = slot * slot_rows + pos % ring_slots
    tl.store(ring_rel + i, tl.where(live, rel, -1).to(tl.int32), mask=m)
    # the original index build's (indices._indices) integers for a decode
    first = tl.maximum(pos - window_size + 1, 0)
    count = tl.where(live, pos + 1 - first, 0)
    tl.store(key_meta + i * WORDS, first.to(tl.int32), mask=m)
    tl.store(key_meta + i * WORDS + 1, count.to(tl.int32), mask=m)
    tl.store(key_meta + i * WORDS + 2, (row * table_stride).to(tl.int32), mask=m)
    tl.store(key_meta + i * WORDS + 3, (slot * slot_rows).to(tl.int32), mask=m)


@triton.jit
def draft_token_meta(
    anchors,
    slots,
    positions,
    ring_rel,
    key_meta,
    scheduled_tokens,
    slot_rows,
    ring_slots,
    window_size,
    width,
    num_slots,
    n,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """A DSpark draft block's per-token integers
    (``step_meta.write_draft_step_meta``): each row's position, ring row and
    window key metadata."""
    i = tl.arange(0, BLOCK)
    m = i < n
    # row i: request i // width's block row i % width
    request = i // width
    anchor = tl.load(anchors + request, mask=m, other=0).to(tl.int64)
    slot = tl.load(slots + request, mask=m, other=0).to(tl.int64)
    # a token past the pass's scheduled ones (its request's staged slot is the
    # filler 0, a running request's) or a slot outside the pool (a warmup
    # batch's) writes no key and reads none
    live = (i < tl.load(scheduled_tokens)) & (slot >= 0) & (slot < num_slots)
    slot = tl.where(live, slot, 0)
    pos = anchor + 1 + i % width
    tl.store(positions + i, pos, mask=m)
    rel = tl.where(live, slot * slot_rows + pos % ring_slots, -1)
    tl.store(ring_rel + i, rel.to(tl.int32), mask=m)
    # every row: its request's window up to the anchor and whole block, both ways
    first = tl.maximum(anchor - window_size + 1, 0)
    count = tl.where(live, anchor + width - first + 1, 0)
    tl.store(key_meta + i * WORDS, first.to(tl.int32), mask=m)
    tl.store(key_meta + i * WORDS + 1, count.to(tl.int32), mask=m)
    # no block table offset: the draft has no indexer, so nothing selects through it
    tl.store(key_meta + i * WORDS + 2, tl.zeros([BLOCK], dtype=tl.int32), mask=m)
    tl.store(key_meta + i * WORDS + 3, (slot * slot_rows).to(tl.int32), mask=m)


@triton.jit
def _running_min(a, b):
    return tl.minimum(a, b)


@triton.jit
def _walk_leads(batch_ids, lo, hi, WALK_ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """Rows lo .. hi's pieces (``plan.walk_pieces``): a piece leads at a
    request's first row (``start``) and every WALK_ROWS rows after it, and
    ends at the next lead (``end``)."""
    t = lo + tl.arange(0, BLOCK)
    m = t < hi
    owner = tl.load(batch_ids + t, mask=m, other=0)
    prev = tl.load(batch_ids + t - 1, mask=m & (t > lo), other=0)
    start = m & ((t == lo) | (owner != prev))
    first_row = tl.associative_scan(tl.where(start, t, 0), 0, running_max)
    lead = m & (start | ((t - first_row) % WALK_ROWS == 0))
    next_lead = tl.associative_scan(
        tl.where(lead, t, hi), 0, _running_min, reverse=True
    )
    end = tl.gather(next_lead, tl.minimum(tl.arange(0, BLOCK) + 1, BLOCK - 1), 0)
    end = tl.where(t + 1 < hi, end, hi)
    return t, m, owner, start, lead, end


@triton.jit
def _spread(need, CTAS: tl.constexpr):
    """Each piece's task count and first task: the narrowest chunk run width
    that leaves every piece with chunks a task and fits them all in CTAS."""
    total = tl.sum(need, 0)
    width = tl.maximum((total + CTAS - 1) // CTAS, 1)
    # (pieces past CTAS -- kept off by the host -- would never fit: bounded)
    while (tl.sum((need + width - 1) // width, 0) > CTAS) & (width < 1 << 20):
        width += 1
    counts = (need + width - 1) // width
    return counts, tl.cumsum(counts, 0) - counts


@triton.jit
def _task_rows(plan, cta, t, end, need, counts, first, offset):
    """CTAs ``cta``'s rows of a walk plan's task table: (lead, span, ch0, ch1)
    -- a piece's ``counts`` tasks share its ``need`` chunks from ``offset``
    evenly -- and zeros past the last task."""
    s = cta[:, None]
    hit = (s >= first[None, :]) & (s < (first + counts)[None, :])
    task_lead = tl.sum(tl.where(hit, t[None, :], 0), 1)
    task_span = tl.sum(tl.where(hit, (end - t)[None, :], 0), 1)
    task_need = tl.sum(tl.where(hit, need[None, :], 0), 1)
    task_k = tl.maximum(tl.sum(tl.where(hit, counts[None, :], 0), 1), 1)
    task_offset = tl.sum(tl.where(hit, offset[None, :], 0), 1)
    i = cta - tl.sum(tl.where(hit, first[None, :], 0), 1)
    live = tl.sum(hit.to(tl.int32), 1) > 0
    row = plan + cta * 4
    tl.store(row, tl.where(live, task_lead, 0))
    tl.store(row + 1, tl.where(live, task_span, 0))
    tl.store(row + 2, tl.where(live, task_offset + i * task_need // task_k, 0))
    tl.store(row + 3, tl.where(live, task_offset + (i + 1) * task_need // task_k, 0))


@triton.jit
def _walk_tasks(
    batch_ids,
    positions,
    lo,
    hi,
    RATIO: tl.constexpr,
    CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    SHORT_CTX: tl.constexpr,
    SPLIT_CTX: tl.constexpr,
):
    t, _m, owner, start, lead, end = _walk_leads(batch_ids, lo, hi, WALK_ROWS, BLOCK)
    top = tl.full((BLOCK,), 0, tl.int32)
    for r in tl.static_range(WALK_ROWS):
        p = tl.load(positions + t + r, mask=lead & (t + r < end), other=-1)
        top = tl.maximum(top, ((p + 1) // RATIO).to(tl.int32))
    need = tl.where(lead & (top > TOPK), (top + CHUNK - 1) // CHUNK, 0)
    offset = tl.full((BLOCK,), 0, tl.int32)
    if WORLD > 1:
        first_pos = tl.load(positions + t, mask=start & (owner >= 0), other=-1)
        if tl.max((first_pos + 1) // RATIO, 0) > SHORT_CTX:
            offset, need = _rank_chunks(
                batch_ids,
                positions,
                lo,
                hi,
                top,
                lead,
                TOPK,
                RATIO,
                CHUNK,
                BLOCK,
                WORLD,
                RANK,
                SHORT_CTX,
                SPLIT_CTX,
            )
    counts, first = _spread(need, CTAS)
    return t, end, need, offset, counts, first


@triton.jit
def _walk_plan(
    plan,
    batch_ids,
    positions,
    lo,
    hi,
    RATIO: tl.constexpr,
    CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
    SHORT_CTX: tl.constexpr = SHORT_VERIFY_CTX,
    SPLIT_CTX: tl.constexpr = SPLIT_MIN,
):
    t, end, need, offset, counts, first = _walk_tasks(
        batch_ids,
        positions,
        lo,
        hi,
        RATIO,
        CTAS,
        WALK_ROWS,
        TOPK,
        CHUNK,
        BLOCK,
        WORLD,
        RANK,
        SHORT_CTX,
        SPLIT_CTX,
    )
    _task_rows(plan, tl.arange(0, CTAS), t, end, need, counts, first, offset)


# chunks past the even width before a walk plan takes two descriptors a CTA
FLAT_GAIN = tl.constexpr(8)


@triton.jit
def _walk_plan_one(
    plan,
    batch_ids,
    positions,
    lo,
    hi,
    task,
    RATIO: tl.constexpr,
    CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
    SHORT_CTX: tl.constexpr = SHORT_VERIFY_CTX,
    SPLIT_CTX: tl.constexpr = SPLIT_MIN,
):
    t, end, need, offset, counts, first = _walk_tasks(
        batch_ids,
        positions,
        lo,
        hi,
        RATIO,
        CTAS,
        WALK_ROWS,
        TOPK,
        CHUNK,
        BLOCK,
        WORLD,
        RANK,
        SHORT_CTX,
        SPLIT_CTX,
    )
    hit = (task >= first) & (task < first + counts)
    tok = tl.sum(tl.where(hit, t, 0), 0)
    span = tl.sum(tl.where(hit, end - t, 0), 0)
    chunks = tl.sum(tl.where(hit, need, 0), 0)
    num = tl.maximum(tl.sum(tl.where(hit, counts, 0), 0), 1)
    i = task - tl.sum(tl.where(hit, first, 0), 0)
    live = tl.sum(hit.to(tl.int32), 0) > 0
    chunk_offset = tl.sum(tl.where(hit, offset, 0), 0)
    a0 = tl.where(live, tok, 0)
    a1 = tl.where(live, span, 0)
    a2 = tl.where(live, chunk_offset + i * chunks // num, 0)
    a3 = tl.where(live, chunk_offset + (i + 1) * chunks // num, 0)
    row = plan + task * 4
    tl.store(row, a0)
    tl.store(row + 1, a1)
    tl.store(row + 2, a2)
    tl.store(row + 3, a3)
    if WORLD == 1:
        # the FULL binary's rows: every piece's chunks end to end, W a CTA
        e0, e1, e2, e3 = a0, a1, a2, a3
        f0 = tl.full((), 0, tl.int32)
        f1 = tl.full((), 0, tl.int32)
        f3 = tl.full((), 0, tl.int32)
        total = tl.sum(need, 0)
        w = tl.maximum((total + CTAS - 1) // CTAS, 1)
        widest = tl.max(
            tl.where(counts > 0, (need + counts - 1) // tl.maximum(counts, 1), 0), 0
        )
        smallest = tl.min(tl.where(need > 0, need, 1 << 30), 0)
        if (smallest >= w) & (widest > w + FLAT_GAIN):
            pfx = tl.cumsum(need, 0) - need
            w_lo = task * w
            w_hi = tl.minimum(w_lo + w, total)
            h1 = (need > 0) & (pfx <= w_lo) & (pfx + need > w_lo)
            h2 = (need > 0) & (pfx > w_lo) & (pfx < w_hi)
            p1 = tl.sum(tl.where(h1, pfx, 0), 0)
            n1 = tl.sum(tl.where(h1, need, 0), 0)
            p2 = tl.sum(tl.where(h2, pfx, 0), 0)
            live1 = (tl.sum(h1.to(tl.int32), 0) > 0) & (w_lo < total)
            e0 = tl.where(live1, tl.sum(tl.where(h1, t, 0), 0), 0)
            e1 = tl.where(live1, tl.sum(tl.where(h1, end - t, 0), 0), 0)
            e2 = tl.where(live1, w_lo - p1, 0)
            e3 = tl.where(live1, tl.minimum(w_hi, p1 + n1) - p1, 0)
            live2 = (tl.sum(h2.to(tl.int32), 0) > 0) & live1
            f0 = tl.where(live2, tl.sum(tl.where(h2, t, 0), 0), 0)
            f1 = tl.where(live2, tl.sum(tl.where(h2, end - t, 0), 0), 0)
            f3 = tl.where(live2, w_hi - p2, 0)
        row1 = plan + (CTAS + task) * 4
        tl.store(row1, e0)
        tl.store(row1 + 1, e1)
        tl.store(row1 + 2, e2)
        tl.store(row1 + 3, e3)
        row2 = plan + (2 * CTAS + task) * 4
        tl.store(row2, f0)
        tl.store(row2 + 1, f1)
        tl.store(row2 + 2, tl.full((), 0, tl.int32))
        tl.store(row2 + 3, f3)


@triton.jit
def _tree_depth(n, SEG: tl.constexpr, FAN: tl.constexpr):
    """``plan.tree_depth``: up to three levels (FAN^3 segments)."""
    m = (n + SEG - 1) // SEG
    depth = tl.zeros_like(m)
    for _ in tl.static_range(3):
        deeper = m > 1
        depth += deeper.to(depth.dtype)
        m = tl.where(deeper, (m + FAN - 1) // FAN, m)
    return depth


@triton.jit
def _share_walk_plan(
    plan,
    batch_ids,
    positions,
    lo,
    hi,
    part,
    RATIO: tl.constexpr,
    CTAS: tl.constexpr,
    PART_CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """The mono layers' plan: ``plan.fill_walk_plan`` over
    ``plan.walk_pieces`` (``WALK_ROWS``: ``plan.NARROW_WALK_ROWS``) of rows
    lo .. hi, each row's bound its visible columns at ``RATIO`` and its share
    on ``RANK`` of ``WORLD`` (``plan.row_shares``; ``SPLIT``: ``plan.splits``):
    ``plan`` [CTAS + rows, 4] gets a (lead, span, ch0, ch1) a task, piece
    after piece, zeros past the last, then from row ``_SHARE0`` a row's (first
    column, ``share_word``, 0, 0), and word ``_PREFILTER_AT`` the step's
    ``plan.prefilter_step`` (``plan.fill_shares``). Program ``part`` writes
    the tasks of CTAs part PART_CTAS .. (part + 1) PART_CTAS, part 0 the
    shares and the prefilter word too."""
    t, m, owner, _start, lead, end = _walk_leads(batch_ids, lo, hi, WALK_ROWS, BLOCK)
    pos = tl.load(positions + t, mask=m, other=0)
    bound = ((pos + 1) // RATIO).to(tl.int32)
    # a row's share: its request's largest bound decides the split
    same = (owner[None, :] == owner[:, None]) & m[None, :]
    whole = tl.max(tl.where(same, bound[None, :], 0), 1)
    q = (whole + WORLD * _SPLIT_UNIT - 1) // (WORLD * _SPLIT_UNIT) * _SPLIT_UNIT
    # ``plan.split_gains``: a split keeps the levels, or the step is wide
    keeps = _tree_depth(q, _SEG, _FAN) + 1 <= _tree_depth(whole, _SEG, _FAN)
    gains = keeps | (hi - lo >= _SPLIT_DEEP_ROWS)
    split = (whole > _SPLIT_FROM) & gains & SPLIT
    col0 = tl.where(split, RANK * q, 0)
    cols = tl.where(split, tl.minimum(tl.maximum(bound - col0, 0), q), bound)
    # ``plan.prefilter_step``: the step's longest row
    longest = tl.max(tl.where(m, bound, 0), 0)
    segs = (longest + _SEG - 1) // _SEG
    block_segs = ((longest + _BLOCK_ROWS - 1) // _BLOCK_ROWS + _SEG - 1) // _SEG
    prefilter = (
        (longest <= _PREFILTER_COLS)
        | ((segs > 1) & (block_segs <= 1))
        | ((hi - lo) * segs > CTAS)
        | (longest > _PREFILTER_LONG)
    )
    if part == 0:
        share = (_SHARE0 + t) * 4
        tl.store(plan + share, col0, mask=m)
        tl.store(plan + share + 1, cols | (split.to(tl.int32) << _SPLIT_BIT), mask=m)
        for w in tl.static_range(2, 4):
            tl.store(plan + share + w, 0, mask=m & (share + w != _PREFILTER_AT))
        tl.store(plan + _PREFILTER_AT, prefilter.to(tl.int32))
    # a piece's chunks are its widest row's columns on this rank
    inside = (t[None, :] >= t[:, None]) & (t[None, :] < end[:, None])
    top = tl.max(tl.where(inside, bound[None, :], 0), 1)
    top_cols = tl.max(tl.where(inside, cols[None, :], 0), 1)
    need = tl.where(lead & (top > TOPK), (top_cols + CHUNK - 1) // CHUNK, 0)
    counts, first = _spread(need, CTAS)
    cta = part * PART_CTAS + tl.arange(0, PART_CTAS)
    _task_rows(plan, cta, t, end, need, counts, first, col0 // CHUNK)


@triton.jit
def _step_meta_kernel(
    batch_ids,
    slots,
    positions,
    ring_rel,
    key_meta,
    slot_rows,
    ring_slots,
    window_size,
    n,
    walk_plans=(),
    walk_lo=0,
    walk_hi=0,
    table_stride=0,
    reset_buffers=(),
    ix_meta=(),
    peer_reset=None,
    anchors=None,
    scheduled_tokens=None,
    draft_width=1,
    num_slots=0,
    BLOCK: tl.constexpr = 1,
    WORDS: tl.constexpr = KMETA,
    RATIOS: tl.constexpr = (),
    PLAN_CTAS: tl.constexpr = 1,
    SHARES: tl.constexpr = False,
    SPLITS: tl.constexpr = (),
    DRAFT: tl.constexpr = False,
    CTAS: tl.constexpr = BLOCKS,
    WALK_ROWS: tl.constexpr = ip.WALK_ROWS,
    TOPK: tl.constexpr = ip.TOPK,
    CHUNK: tl.constexpr = ip.CHUNK,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
    SHORT_CTX: tl.constexpr = WIDE_SHORT_CTX,
    SPLIT_CTX: tl.constexpr = SPLIT_MIN,
    reset_sizes: tl.constexpr = (),
    reset_split_only: tl.constexpr = (),
    RESET_CTAS: tl.constexpr = 0,
    PEER_BYTES: tl.constexpr = 0,
    PEER_NONSPLIT_BYTES: tl.constexpr = 0,
    SPLIT_RESETS: tl.constexpr = False,
):
    """Program 0 the per-token integers (``token_meta``; ``DRAFT``:
    ``draft_token_meta``, with no plans), programs 1 + r PLAN_CTAS .. ratio
    r's walk plan (``SHARES``: ``_share_walk_plan``, PLAN_CTAS parts of the
    task table; else ``_walk_plan`` at PLAN_CTAS 1, ``_walk_plan_one`` a CTA
    each at CTAS), then RESET_CTAS programs the step's resets."""
    meta_ctas = 1 + len(RATIOS) * PLAN_CTAS
    if tl.program_id(0) >= meta_ctas:
        u = (tl.program_id(0) - meta_ctas) * 1024 + tl.arange(0, 1024)
        long_step = tl.full((), False, tl.int1)
        split_step = tl.full((), False, tl.int1)
        if PEER_BYTES or SPLIT_RESETS:
            t = tl.arange(0, BLOCK)
            live = t < n
            ids = tl.load(batch_ids + t, mask=live, other=-1)
            prev = tl.load(batch_ids + t - 1, mask=live & (t > 0), other=-1)
            start = live & (ids >= 0) & ((t == 0) | (ids != prev))
            p = tl.load(positions + t, mask=live & (ids >= 0), other=-1)
            long_step = tl.max(tl.where(start, p + 1, 0), 0) > SHORT_CTX
            # Conservative over all compression ratios: only low-request
            # steps or a possible dominant >256K request can split keys.
            # Owners never read radix histograms, including after a split.
            split_step = long_step & (
                (tl.sum(start.to(tl.int32), 0) < WORLD) | (tl.max(p + 1, 0) > SPLIT_CTX)
            )
        for r in tl.static_range(len(reset_sizes)):
            if not reset_split_only[r] or split_step:
                for base in range(0, reset_sizes[r], RESET_CTAS * 1024):
                    tl.store(
                        reset_buffers[r] + base + u, 0, mask=base + u < reset_sizes[r]
                    )
        if PEER_BYTES:  # noqa: SIM102
            if long_step:
                peer_words = tl.where(split_step, PEER_BYTES, PEER_NONSPLIT_BYTES) // 4
                for base in range(0, peer_words, RESET_CTAS * 1024):
                    tl.store(peer_reset + base + u, 0, mask=base + u < peer_words)
        return
    # (program 0's walk of -1 is no ratio's)
    walk = tl.program_id(0) - 1
    for r in tl.static_range(len(RATIOS)):
        if (walk >= r * PLAN_CTAS) & (walk < (r + 1) * PLAN_CTAS):
            if SHARES:
                _share_walk_plan(
                    walk_plans[r],
                    batch_ids,
                    positions,
                    walk_lo,
                    walk_hi,
                    walk - r * PLAN_CTAS,
                    RATIOS[r],
                    CTAS,
                    CTAS // PLAN_CTAS,
                    WALK_ROWS,
                    TOPK,
                    CHUNK,
                    BLOCK,
                    WORLD,
                    RANK,
                    SPLITS[r],
                )
            elif PLAN_CTAS == 1:
                _walk_plan(
                    walk_plans[r],
                    batch_ids,
                    positions,
                    walk_lo,
                    walk_hi,
                    RATIOS[r],
                    CTAS,
                    WALK_ROWS,
                    TOPK,
                    CHUNK,
                    BLOCK,
                    WORLD,
                    RANK,
                    SHORT_CTX,
                    SPLIT_CTX,
                )
            else:
                _walk_plan_one(
                    walk_plans[r],
                    batch_ids,
                    positions,
                    walk_lo,
                    walk_hi,
                    walk - r * PLAN_CTAS,
                    RATIOS[r],
                    CTAS,
                    WALK_ROWS,
                    TOPK,
                    CHUNK,
                    BLOCK,
                    WORLD,
                    RANK,
                    SHORT_CTX,
                    SPLIT_CTX,
                )
    if tl.program_id(0) != 0:
        return
    if DRAFT:
        draft_token_meta(
            anchors,
            slots,
            positions,
            ring_rel,
            key_meta,
            scheduled_tokens,
            slot_rows,
            ring_slots,
            window_size,
            draft_width,
            num_slots,
            n,
            WORDS,
            BLOCK,
        )
    else:
        if (WORLD > 1) and not SHARES:
            # each selecting ratio's rows (``IX_WORDS`` a row): the request
            # group, then the row's work on this rank (``_row_work``)
            t, valid, start, first, end, request, requests = _request_groups(
                batch_ids, 0, n, BLOCK
            )
            first_pos = tl.load(positions + t, mask=start, other=-1)
            short = tl.sum((start & (first_pos + 1 > SHORT_CTX)).to(tl.int32), 0) == 0
            for r in tl.static_range(len(RATIOS)):
                meta = ix_meta[r]
                tl.store(meta + t * _IX, tl.where(valid, request, -1), mask=t < n)
                tl.store(meta + t * _IX + 1, first, mask=t < n)
                tl.store(meta + t * _IX + 2, end - 1, mask=t < n)
                tl.store(
                    meta + t * _IX + 3,
                    requests | tl.where(short, 65536, 0),
                    mask=t < n,
                )
                _row_work(
                    meta,
                    batch_ids,
                    positions,
                    n,
                    RATIOS[r],
                    CHUNK,
                    BLOCK,
                    WORLD,
                    RANK,
                    SHORT_CTX,
                    SPLIT_CTX,
                )
        token_meta(
            batch_ids,
            slots,
            positions,
            ring_rel,
            key_meta,
            table_stride,
            slot_rows,
            ring_slots,
            window_size,
            n,
            WORDS,
            BLOCK,
        )


def write_step_meta(
    step,
    geometry,
    window,
    ring_rel,
    key_meta,
    walk_plans,
    walk_rows,
    reset_buffers=(),
    parallel_plans=False,
    ix_meta=None,
    tp_world=1,
    tp_rank=0,
    peer_reset=None,
    split_reset_buffers=(),
    peer_nonsplit_bytes=None,
) -> None:
    """``ring_rel`` [S] int32: each token's window row before the layer's ring
    start, -1 for a pad row. ``key_meta`` [S, KMETA] int32: its first window
    position, window count (0 for a pad), block table offset and slot row base.
    ``walk_plans``: ratio -> [3 * BLOCKS, 4] int32, the FP4 score stage's FULL-layer
    tasks over this step's rows (``plan.fill_walk_plan``); none on the
    FP8 plane. ``walk_rows``: (first row, rows) the plans cover. ``ix_meta``
    (TP, ``tp_world`` > 1): ratio -> [S, IX_WORDS] int32 a ``walk_plans``
    ratio, each row's request group and work on this rank (``_row_work``)."""
    n = ring_rel.shape[0]
    walk_lo, walk_n = walk_rows
    assert key_meta.shape == (n, KMETA) and key_meta.is_contiguous()
    if peer_nonsplit_bytes is not None:
        assert peer_reset is not None
        assert 0 <= peer_nonsplit_bytes <= peer_reset.nbytes
        assert peer_nonsplit_bytes % 4 == 0
    # each piece needs a task of its own: at most BLOCKS * WALK_ROWS rows, and
    # past BLOCKS rows only steps of fewer than BLOCKS pieces
    # (``indexer_dispatch.pieces_fit``)
    assert n < BLOCKS * ip.WALK_ROWS or not walk_plans, n
    ratios = tuple(walk_plans)
    if ix_meta is not None:
        assert tuple(ix_meta) == ratios, (tuple(ix_meta), ratios)
        assert all(m.shape == (n, IX_WORDS) for m in ix_meta.values())
    split_only = (False,) * len(reset_buffers) + (True,) * len(split_reset_buffers)
    resets = tuple(reset_buffers) + tuple(split_reset_buffers)
    reset_ctas = (32 if n <= 64 else 128) if resets or peer_reset is not None else 0
    plan_ctas = BLOCKS if parallel_plans else 1
    _step_meta_kernel[(1 + len(ratios) * plan_ctas + reset_ctas,)](
        step.batch_ids,
        step.slots,
        step.positions,
        ring_rel,
        key_meta,
        window.slot_rows,
        window.ring_slots,
        geometry.window_size,
        n,
        walk_plans=tuple(walk_plans.values()),
        walk_lo=walk_lo,
        walk_hi=walk_lo + walk_n,
        table_stride=step.block_tables.stride(0),
        reset_buffers=resets,
        ix_meta=(
            tuple(ix_meta.values())
            if ix_meta is not None
            else (ring_rel,) * len(ratios)
        ),
        peer_reset=peer_reset if peer_reset is not None else ring_rel,
        BLOCK=triton.next_power_of_2(n),
        RATIOS=ratios,
        PLAN_CTAS=plan_ctas,
        WORLD=tp_world,
        RANK=tp_rank,
        reset_sizes=tuple(t.numel() for t in resets),
        reset_split_only=split_only,
        RESET_CTAS=reset_ctas,
        PEER_BYTES=peer_reset.nbytes if peer_reset is not None else 0,
        PEER_NONSPLIT_BYTES=(
            (peer_reset.nbytes if peer_nonsplit_bytes is None else peer_nonsplit_bytes)
            if peer_reset is not None
            else 0
        ),
        SPLIT_RESETS=bool(split_reset_buffers),
    )
