# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Every per-step decision of which mailbox cells the indexer writes and reads,
defined once (DESIGN_v3 4.9, I3).

Each function takes a token's ``bound`` -- how many columns its scorer may read:
``step.visible[ratio]``, or the candidate table's context on a REINDEX layer --
and is called both by the kernel (on traced Int32) and by the CPU property test
(on Python ints), so the test checks what the kernel runs. Only non-negative
operands reach ``//`` and ``%``, where Python's floor and the device's
truncation agree; ``i32`` asserts the device's range on the CPU side.
"""

import numpy as np

# shared with the V4.1 fused indexer
from atom.mono.dsa_indexer.v4_index.plan import (  # noqa: F401 - re-exported
    BLOCK_ROWS,
    CHUNK,
    CHUNKS_PER_SEG,
    DIM,
    HEADS,
    REINDEX_CHUNKS,
    SEG,
    STEP,
    TOPK,
    TOPK_BLOCKS,
    blocks,
    candidate_offset,
    cdiv,
    chunk_written,
    chunks,
    fan,
    flat_task,
    flat_total,
    i32,
    imax,
    imin,
    kind_bound,
    reindex_chunks,
    reindex_split,
    score_chunks,
    score_tasks,
    scored,
    seg_len,
    segments,
    selected,
    task_writes,
    winners,
)
from atom.mono.plan.arith import sel

KEY_META_WORDS = 4  # ABI key metadata: request id in word 2

# a piece's rows at most (a request's adjacent rows on one page table): qlen 8
WALK_ROWS = 8
# the rows a narrow walk scores off each key load: a piece of at most this
# many (qlen 6) takes it, a wider one the WALK_ROWS walk
NARROW_WALK_ROWS = 6
# Packed E8M0 query scales: [32-dim chunk][head % 16][head // 16],
# with the M tile count padded to a dword for the row-group FP4 scorer.
QS_M_TILES = -(-(HEADS // 16) // 4) * 4
QS_BYTES = DIM // 32 * 16 * QS_M_TILES
# the two selections: a token's top rows, and on a candidate-producing layer its
# top blocks -- each a tree over its own bound (``kind_bound``)
KINDS = {"sel": TOPK, "blk": TOPK_BLOCKS}


def seg_chunks(bound, s, seg=SEG):
    """The chunk flags segment s polls: [CHUNKS_PER_SEG s, + this)."""
    return sel(scored(bound), cdiv(seg_len(bound, s, seg=seg), CHUNK), 0)


# The selection is a tree. Level 0: segment s of SEG values -> its top-k list.
# Level l > 0: list j merges the level l - 1 lists [FAN j, FAN (j + 1)), FAN =
# SEG // k, laid end to end: every list but a level's last holds exactly k
# valid entries (its inputs held >= k), so the merged input is dense and in
# index order. A global winner is in its own list's top-k (fewer than k beat it
# there), so each level keeps every winner. The tree ends at a level of one list.


def lists(bound, level, k, seg=SEG):
    """Lists at ``level`` (static unroll: callers loop over levels in Python)."""
    n = segments(bound, seg=seg)
    for _ in range(level):
        n = cdiv(n, fan(k, seg=seg))
    return n


def list_inputs(bound, level, j, k, seg=SEG):
    """Values list j of ``level`` ranks: a segment's columns at level 0, else the
    valid entries of the lists it merges."""
    if level == 0:
        return seg_len(bound, j, seg=seg)
    below = lists(bound, level - 1, k, seg=seg)
    first = j * fan(k, seg=seg)
    count = imin(below - first, fan(k, seg=seg))
    last = first + count - 1
    return i32(imax(count - 1, 0) * k + list_valid(bound, level - 1, last, k, seg=seg))


def list_valid(bound, level, j, k, seg=SEG):
    """Valid entries of list j at ``level``."""
    return winners(list_inputs(bound, level, j, k, seg=seg), k)


def levels(bound_max, k, seg=SEG):
    """Merge levels a build needs for bounds up to ``bound_max`` (Python ints):
    the depth at which one list remains."""
    level, n = 0, segments(bound_max, seg=seg)
    while n > 1:
        n = cdiv(n, fan(k, seg=seg))
        level += 1
    return level


def is_final(bound, level, k, seg=SEG):
    """Is ``level``'s list the token's answer (one list or none): the selection
    publishes IRDY from it."""
    return lists(bound, level, k, seg=seg) <= 1


def final_level(bound, depth, k, seg=SEG):
    """The level whose single list is the token's answer: the first that
    ``is_final`` (a token below the build's maximum ends early)."""
    at = depth
    for level in range(depth, -1, -1):
        at = sel(is_final(bound, level, k, seg=seg), level, at)
    return at


def block_chunks(bound, j, seg=SEG):
    """(first chunk, chunk count) whose logits hold the rows of block segment j
    (blocks [seg j, seg (j + 1))): the flags that segment's task polls."""
    rows = seg * BLOCK_ROWS
    first = j * (rows // CHUNK)
    count = cdiv(imax(imin(bound, (j + 1) * rows) - j * rows, 0), CHUNK)
    return first, sel(scored(bound), count, 0)


def walk_pieces(owners):
    """A step's rows as pieces, ``(lead, span)``: at most WALK_ROWS adjacent
    tokens of one owner (one page table), scored off each key load. ``owners``
    is the step's rows' requests (int numpy); every ratio's plan shares them."""
    n = owners.shape[0]
    t = np.arange(n)
    run_start = np.ones(n, dtype=bool)
    run_start[1:] = owners[1:] != owners[:-1]
    run_first = np.maximum.accumulate(np.where(run_start, t, 0))
    lead = np.flatnonzero(run_start | ((t - run_first) % WALK_ROWS == 0))
    return lead, np.diff(lead, append=n)


def fill_walk_plan(bounds, pieces, plan):
    """The FP4 plane's FULL-layer score tasks of a step, on the host -- the
    reference ``step_meta._walk_plan`` lays them out by on the device: ``plan``
    [ctas, 4] int32 gets a (lead, span, ch0, ch1) a CTA -- chunks [ch0, ch1)
    of the ``span`` tokens from ``lead``, one of ``pieces`` (`walk_pieces`) --
    and zeros past the last task. ``bounds`` is the step's rows (int numpy).
    Every piece gets ceil(need / width) tasks sharing its chunks evenly, at the
    smallest width that fits them all in ``ctas``: a width one chunk too wide
    left a wave per CTA a step behind the rest."""
    ctas = plan.shape[0]
    plan.fill(0)
    lead, span = pieces
    # A piece's chunks are its widest row's: `scored` and `cdiv` are monotone.
    top = np.maximum.reduceat(bounds, lead)
    need = np.where(scored(top), cdiv(top, CHUNK), 0)
    # (lead, span, need, tasks) a piece; tasks is need at width 1
    record = np.array((lead, span, need, need))
    if not need.all():
        record = record[:, need > 0]
    need, k = record[2], record[3]
    if not need.size:
        return
    assert need.size < ctas, (need.size, ctas)
    total = int(need.sum())
    if total > ctas:
        # the width search's range: ceil(total / ctas), the least that could
        # fit, to ceil(total / (ctas - pieces)), which does (a piece's ceil adds
        # under one task); feasibility is monotone, so the first width that fits
        lo = cdiv(total, ctas)
        widths = np.arange(lo, max(cdiv(total, ctas - need.size), lo) + 1)[:, None]
        width = lo + int(np.argmax(cdiv(need, widths).sum(1) <= ctas))
        k[:] = cdiv(need, width)
    piece = np.repeat(np.arange(need.size), k)
    i = np.arange(piece.size) - np.repeat(np.cumsum(k) - k, k)
    lead, span, need, k = record[:, piece]
    tasks = plan[: piece.size]
    tasks[:, 0] = lead
    tasks[:, 1] = span
    tasks[:, 2] = i * need // k
    tasks[:, 3] = (i + 1) * need // k


def list_count(bound, level, k, seg=SEG):
    """Lists a token runs at ``level``: level 0 always one (so a token that sees
    nothing still emits its -1s), a higher level only while the one below had
    more than one."""
    if level == 0:
        return imax(lists(bound, 0, k, seg=seg), 1)
    return sel(
        lists(bound, level - 1, k, seg=seg) > 1, lists(bound, level, k, seg=seg), 0
    )


def top_level(kind, bound_max, seg=SEG):
    """A ``kind`` selection tree's last level for bounds up to ``bound_max``."""
    return levels(kind_bound(kind, bound_max), KINDS[kind], seg=seg)


def list_slots(kind, level, bound_max, seg=SEG):
    """Lists a token can have at ``level`` (a region's per-token size)."""
    return lists(kind_bound(kind, bound_max), level, KINDS[kind], seg=seg)


def own_rows(s, tp, rank):
    """(first row, rows) of an evenly token-sharded step."""
    assert s % tp == 0, f"{s} rows do not split over {tp} ranks"
    n = s // tp
    return rank * n, n
