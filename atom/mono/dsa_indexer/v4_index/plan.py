# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DeepSeek-V4 indexer's shape and the per-step decisions both of its
mono forms take alike: the fused one of the V4.1 layer kernels
(``deepseek_v41.mono.index_plan``) and the standalone one
(``dsa_indexer.standalone.plan``), each adding its own. Defined once, on
traced Int32 and on Python ints alike (the CPU property tests).
"""

from atom.mono.plan.arith import sel

CHUNK = 128  # columns a score task: 16 tiles of 8 rows

SEG = 8192  # values a select task ranks: its LDS-resident keys (K2a's LDS budget)

CHUNKS_PER_SEG = SEG // CHUNK

TOPK = 512

TOPK_BLOCKS = 2048

BLOCK_ROWS = 8  # a candidate block, and an index tile (an FP4 plane's page)

STEP = 64  # keys an FP4 walk step: a wave's 4 MFMA tiles, 8 pages

HEADS = 32  # the indexer's heads (``index_n_heads``)

DIM = 128  # an index head's dims (``index_head_dim``)


def imin(a, b):
    return sel(a < b, a, b)


def imax(a, b):
    return sel(a > b, a, b)


def i32(x):
    """``x``, asserted inside the device's Int32 range when it is a Python int."""
    if isinstance(x, int):
        assert -(2**31) <= x < 2**31, x
    return x


def cdiv(a, b):
    """ceil(a / b) for a >= 0, b > 0."""
    return i32((a + b - 1) // b)


def chunks(bound):
    """Chunks of a token's columns: chunk ch covers [CHUNK ch, CHUNK (ch + 1))."""
    return cdiv(imax(bound, 0), CHUNK)


def scored(bound):
    """Does the score stage run for a token? Not while its selection is every
    column it sees (bound <= TOPK: the top-k takes them all, in column order,
    and so does the candidate-block top-k, its blocks <= TOPK_BLOCKS)."""
    return bound > TOPK


def score_chunks(bound):
    """The chunks the score stage scores for a token."""
    return sel(scored(bound), chunks(bound), 0)


def chunk_written(bound, ch):
    """Does the score stage write chunk ch's flag (and logits)?"""
    return scored(bound) & (ch * CHUNK < bound)


def segments(bound, seg=SEG):
    """Select segments of a token: segment s covers columns [seg s, seg (s + 1))."""
    return cdiv(imax(bound, 0), seg)


def seg_len(bound, s, seg=SEG):
    """Columns in segment s."""
    return imax(imin(bound - s * seg, seg), 0)


def winners(n, k):
    """Valid entries a top-k of n values emits (the rest are -1)."""
    return imin(imax(n, 0), k)


def fan(k, seg=SEG):
    return seg // k


def selected(bound, k=TOPK):
    """Valid ids in the final selection, which the attention reads as its first
    keys (the rest of the ``k`` slots are -1)."""
    return winners(bound, k)


def candidate_offset(t, ident):
    """Candidate address inside token t's row, including FULL and padding.

    A live REINDEX column is in [0, TOPK_BLOCKS * BLOCK_ROWS), so its block
    slot is unchanged. FULL history rows and negative padding may lie outside
    that range: clamp the speculative address, not the selected row. The
    caller discards the candidate value for FULL and padding.
    """
    slot = imin(imax(ident, 0) // BLOCK_ROWS, TOPK_BLOCKS - 1)
    return i32(t * TOPK_BLOCKS + slot)


def blocks(bound):
    """Candidate blocks a candidate-producing layer ranks: the blocks holding
    visible rows, the newest pinned."""
    return cdiv(imax(bound, 0), BLOCK_ROWS)


def flat_total(counts):
    """Tasks of a stage whose token t has ``counts[t]``: laid token after token."""
    total = 0
    for n in counts:
        total = total + n
    return total


def flat_task(counts, task):
    """(token, its index) of flat task ``task`` < ``flat_total(counts)``."""
    # task's own type for the accumulators: a select needs a traced operand
    t, start, running = task * 0, task * 0, 0
    for i, n in enumerate(counts[:-1]):
        running = running + n
        past = task >= running
        t = sel(past, i + 1, t)
        start = sel(past, running, start)
    return t, task - start


def score_tasks(bounds, owners, ctas, width_log2_max):
    """(counts, spans, width_log2): flat task (t, i) scores chunks
    [i << width_log2, (i + 1) << width_log2) of the ``spans[t]`` tokens from t.
    Adjacent tokens of one owner (one tile table) share a task, then chunk
    groups widen, each only while the step keeps a task for each of ``ctas``."""
    n = len(bounds)
    own = [score_chunks(b) for b in bounds]
    same = [owners[t] == owners[t + 1] for t in range(n - 1)]
    one = bounds[0] * 0 + 1  # the bounds' type: a select operand
    run, widest = [one] * n, list(own)
    for t in range(n - 2, -1, -1):
        run[t] = sel(same[t], run[t + 1] + 1, one)
        widest[t] = sel(same[t], imax(own[t], widest[t + 1]), own[t])
    shared = widest[:1] + [sel(s, 0, w) for s, w in zip(same, widest[1:])]
    together = flat_total(shared) >= ctas
    need = [sel(together, s, o) for s, o in zip(shared, own)]
    spans = [sel(together, r, 1) for r in run]
    total, width_log2 = flat_total(need), one - 1
    for g in range(1, width_log2_max + 1):
        width_log2 = sel((total >> g) >= ctas, g, width_log2)
    counts = [(c + (one << width_log2) - 1) >> width_log2 for c in need]
    return counts, spans, width_log2


# a REINDEX token's chunks at most: its candidate blocks' rows
REINDEX_CHUNKS = TOPK_BLOCKS * BLOCK_ROWS // CHUNK


def reindex_split(tokens, ctas, least):
    """FP4 plane, a REINDEX layer: tasks a token (each its own piece on its own
    candidate table), REINDEX_CHUNKS shared over them -- fixed by the step's
    width, so a CTA finds its task from its index alone. At least ``least``
    chunks a task."""
    return max(1, min(ctas // tokens, REINDEX_CHUNKS // least))


def reindex_chunks(i, per):
    """Chunks [ch0, ch1) of a REINDEX token's task i of ``per``."""
    return i * REINDEX_CHUNKS // per, (i + 1) * REINDEX_CHUNKS // per


def task_writes(bound, ch0, width, m):
    """Does a score task over chunks [ch0, ch0 + width) write its chunk ch0 + m
    for a token whose scorer reads ``bound`` columns?"""
    return (m < width) & chunk_written(bound, ch0 + m)


def kind_bound(kind, bound):
    """The values a ``kind`` selection ranks for a token whose scorer reads
    ``bound`` columns: the columns, or the blocks holding them."""
    return bound if kind == "sel" else blocks(bound)
