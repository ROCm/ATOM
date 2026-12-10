# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A DSA indexer's shape and its per-row decisions over the ranks that split a
row's keys, one definition for the mono kernel (traced Int32) and its CPU test
(Python ints): which local keys a rank holds, where a key's index row lives,
whether a row needs scoring at all.

A rank's keys are runs of ``interleave`` global positions, every ``W``-th run:
local key ``j`` of rank ``r`` is global ``((j // I) W + r) I + j % I``
(``key_pos``). Under DCP (interleave 1, ``atom.distributed.dcp_layout``) a
rank stores only its own keys, local key j at its local index j, and a block
table entry names a rank-local block of ``block_rows`` rows. Without DCP every
rank stores every key at its global position and the ranks split the scoring
by 128-key runs (``REPLICA_INTERLEAVE``: a score unit's keys stay one run).
"""

from dataclasses import dataclass

import numpy as np

from atom.model_ops.indexer.layout import MFMA, PRESHUFFLE
from atom.mono.plan.arith import sel
from atom.mono.plan.execution import BLOCKS, WAVES

TILE = 16  # the preshuffled layout's and the MFMA's 16 x 16 tile
SCALE_BYTES = 4  # a key's fp32 scale
# a score unit: a row's local keys 16 a wave over every wave, whatever the
# cache's block size (each wave reads its 16 from the block they sit in)
SCORE_KEYS = TILE * WAVES
# the runs the ranks split a replicated cache's keys by: one score unit
REPLICA_INTERLEAVE = SCORE_KEYS
# the index RoPE the kernel rotates: dims 0 .. 63, a q lane's pair or a k
# lane and its partner lane (``kernel.stage_k`` / ``iquant_task``)
ROPE_DIM = 64


@dataclass(frozen=True)
class IndexerShape:
    """What a DSA indexer is, as the kernel reads it: the layer's numbers and
    the storage of its operands. Every field is in the kernel's name."""

    heads: int  # index_n_heads
    head_dim: int  # index_head_dim
    topk: int  # index_topk
    q_lora: int  # q_lora_rank: wq_b's K
    wq_dtype: str  # wq_b's storage: "bf16", or what it is instead
    kv_dtype: str  # the index cache: "fp8" (+ an fp32 scale a key) or "fp4"
    block_rows: int  # index rows a cache block (kv_cache_block_size)
    # index_rope_dim: 0, a NoPE indexer (the NoPE writer's numerics, nope.py);
    # else the fused RoPE writer's (``indexer_qk_rope_quant_and_cache``)
    rope_dim: int
    rope_neox: bool = False  # the rotation's pairs: (d, d + half), else (2i, 2i + 1)
    # FP4 must explicitly name OPUS's layout; the old FlyDSL plane has the
    # same byte count but a different permutation.
    cache_layout: str = PRESHUFFLE

    @property
    def qrows(self) -> int:
        """wq_b's output rows."""
        return self.heads * self.head_dim

    @property
    def fp4(self) -> bool:
        return self.kv_dtype == "fp4"

    @property
    def row_bytes(self) -> int:
        """Data plane bytes per row. FP8 includes an inline FP32 scale and
        16 B padding; FP4 has a separate E8M0 plane."""
        if self.kv_dtype == "fp4":
            return self.head_dim // 2
        return -(-(self.head_dim + SCALE_BYTES) // 16) * 16

    @property
    def block_bytes(self) -> int:
        return self.block_rows * self.row_bytes

    @property
    def scale_block_bytes(self) -> int:
        """An FP4 block's E8M0 plane, or zero when the cache has no scale plane."""
        return self.block_rows * (self.head_dim // 32) if self.fp4 else 0

    @property
    def weights_scale(self) -> float:
        """The head weights' factor, the original's ``_weights_scale``."""
        return self.head_dim**-0.5 * self.heads**-0.5

    @property
    def tag(self) -> str:
        return (
            f"h{self.heads}_d{self.head_dim}_topk{self.topk}_ql{self.q_lora}"
            f"_wq{self.wq_dtype}_kv{self.kv_dtype}_blk{self.block_rows}"
            f"_rope{self.rope_dim}{'n' if self.rope_neox else ''}"
            + (f"_{self.cache_layout}" if self.kv_dtype == "fp4" else "")
        )


# Functions of a shape, not its methods: a method called on a local inside a
# traced ``if`` makes FlyDSL carry that local through the branch as state, and
# a shape is no IR value.
def short(shape: IndexerShape, ctx):
    """A row whose every key is selected (``ctx <= topk``): nothing to score,
    every rank emits all of its keys in local order."""
    return ctx <= shape.topk


def cache_byte(shape: IndexerShape, row, col):
    """The byte of key ``row`` (in its block), dim ``col``: the preshuffled
    16 x 16 MFMA layout the gluon scorer reads."""
    return (
        (row // TILE) * TILE * shape.head_dim
        + (col // TILE) * TILE * TILE
        + (row % TILE) * TILE
        + col % TILE
    )


def scale_byte(shape: IndexerShape, row):
    """A block's fp32 scales follow its fp8 rows."""
    return shape.block_rows * shape.head_dim + SCALE_BYTES * row


def unsupported(shape: IndexerShape) -> str:
    """Why the kernel cannot run an indexer of this shape, or ''. Each is a
    piece of the kernel written for one value, not a measured limit."""
    if shape.wq_dtype != "bf16":
        return f"wq_b {shape.wq_dtype}: the q GEMV reads bf16"
    if shape.kv_dtype not in ("fp8", "fp4"):
        return f"{shape.kv_dtype} index cache: expected FP8 or MXFP4"
    if shape.kv_dtype == "fp4" and (
        shape.cache_layout != MFMA or shape.block_rows % 64
    ):
        return "FP4 requires OPUS gfx950 mfma layout and complete 64-row groups"
    if shape.rope_dim not in (0, ROPE_DIM):
        return f"index RoPE {shape.rope_dim}: the rotation is written for {ROPE_DIM}"
    if shape.head_dim != 128:
        return f"head_dim {shape.head_dim}: a key is 2 dims a lane of one wave"
    if shape.heads != 32:
        return f"{shape.heads} heads: the head sum is gluon's 32-head order"
    if shape.qrows != TILE * BLOCKS:
        return f"wq_b {shape.qrows} rows: the q GEMV is one 16-row task a CTA"
    if shape.block_rows % TILE:
        return f"{shape.block_rows}-row blocks: a score wave reads 16 keys of a block"
    if shape.topk % 4:
        return f"top-{shape.topk}: a rank's winners are copied 4 slots a 16 B load"
    return ""


def local_len(ctx, rank, world, interleave=1):
    """How many of a row's ``ctx`` global keys rank ``rank`` holds."""
    span = world * interleave
    rest = ctx % span - rank * interleave
    return ctx // span * interleave + sel(
        rest > interleave, interleave, sel(rest > 0, rest, 0)
    )


def key_pos(j, rank, world, interleave):
    """Local key ``j`` of rank ``rank``'s global position."""
    return ((j // interleave) * world + rank) * interleave + j % interleave


# ==== the DeepSeek V4 indexer (``dsa_indexer`` V4 modules)
# Every per-step decision of which mailbox cells the indexer writes and reads,
# defined once (DESIGN_v3 4.9, I3).
#
# Each function takes a token's ``bound`` -- how many columns its scorer may read:
# ``step.visible[ratio]``, or the candidate table's context on a REINDEX layer --
# and is called both by the kernel (on traced Int32) and by the CPU property test
# (on Python ints), so the test checks what the kernel runs. Only non-negative
# operands reach ``//`` and ``%``, where Python's floor and the device's
# truncation agree; ``i32`` asserts the device's range on the CPU side.

# shared with the V4.1 layer kernels' fused indexer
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
KINDS = {"sel": TOPK, "blk": TOPK_BLOCKS, "bsel": TOPK}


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
    publishes IRDY from it (a split row's share: its answer to every rank's
    merge)."""
    return lists(bound, level, k, seg) <= 1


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


def walk_pieces(owners, walk_rows=WALK_ROWS):
    """A step's rows as pieces, ``(lead, span)``: at most ``walk_rows``
    adjacent tokens of one owner (one page table), scored off each key load
    (``NARROW_WALK_ROWS`` for the V4.1 layer kernels' fused walk). ``owners``
    is the step's rows' requests (int numpy); every ratio's plan shares them."""
    n = owners.shape[0]
    t = np.arange(n)
    run_start = np.ones(n, dtype=bool)
    run_start[1:] = owners[1:] != owners[:-1]
    run_first = np.maximum.accumulate(np.where(run_start, t, 0))
    lead = np.flatnonzero(run_start | ((t - run_first) % walk_rows == 0))
    return lead, np.diff(lead, append=n)


def fill_walk_plan(bounds, pieces, plan, shares=None):
    """The FP4 plane's FULL-layer score tasks of a step, on the host -- the
    reference ``step_meta._walk_plan`` lays them out by on the device: ``plan``
    [ctas, 4] int32 gets a (lead, span, ch0, ch1) a CTA -- chunks [ch0, ch1)
    of the ``span`` tokens from ``lead``, one of ``pieces`` (`walk_pieces`) --
    and zeros past the last task. ``bounds`` is the step's rows (int numpy);
    ``shares`` their (first column, columns) on this rank (``row_shares``;
    None: every column). Every piece gets ceil(need / width) tasks sharing its
    chunks evenly, at the smallest width that fits them all in ``ctas``: a
    width one chunk too wide left a wave per CTA a step behind the rest."""
    ctas = plan.shape[0]
    plan.fill(0)
    lead, span = pieces
    first, cols = (np.zeros_like(bounds), bounds) if shares is None else shares
    # A piece's chunks are its widest row's: `scored` and `cdiv` are monotone;
    # whether it is scored is its rows' own (a share may be short or empty).
    top = np.maximum.reduceat(bounds, lead)
    need = np.where(scored(top), cdiv(np.maximum.reduceat(cols, lead), CHUNK), 0)
    # (lead, span, need, tasks, first chunk) a piece; tasks is need at width 1
    record = np.array((lead, span, need, need, first[lead] // CHUNK))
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
    lead, span, need, k, ch = record[:, piece]
    tasks = plan[: piece.size]
    tasks[:, 0] = lead
    tasks[:, 1] = span
    tasks[:, 2] = ch + i * need // k
    tasks[:, 3] = ch + (i + 1) * need // k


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
    """Lists a token can have at ``level`` of one tree."""
    return lists(kind_bound(kind, bound_max), level, KINDS[kind], seg)


# ==== the V4.1 layer kernels' fused indexer: its walks score NARROW_WALK_ROWS
# query rows off each key load (``walk_pieces(owners, NARROW_WALK_ROWS)``)

# a prefiltering row's columns ranked: its TOPK best blocks' rows
PREFILTER_COLS = TOPK * BLOCK_ROWS


def region_kind(kind):
    """The kind whose mailbox regions a ``kind`` tree's lists go to: the
    prefilter's ("bsel") the candidate blocks' -- a FULL layer never runs a
    candidate producer's tree, and a bsel level's lists (as many as a blk
    level's: the same segments of blocks) are a quarter of its size."""
    return "blk" if kind == "bsel" else kind


def share_chunks(any_scored, cols, s, seg=SEG):
    """The chunk flags segment s of a row's share polls, ``cols`` its columns
    (``row_shares``): ``any_scored`` the row's, by its whole bound (a split
    row's always)."""
    return sel(any_scored, cdiv(seg_len(cols, s, seg), CHUNK), 0)


# The selection is a tree. Level 0: segment s of ``seg`` values -> its top-k
# list. Level l > 0: list j merges the level l - 1 lists [FAN j, FAN (j + 1)),
# FAN = seg // k, laid end to end: every list but a level's last holds exactly
# k valid entries (its inputs held >= k), so the merged input is dense and in
# index order. A global winner is in its own list's top-k (fewer than k beat it
# there), so each level keeps every winner. The tree ends at a level of one list.
# ``seg`` is SEG but for a REINDEX row (REINDEX_SEG): its at most REINDEX_CHUNKS
# x CHUNK columns as four lists and one merge, each a quarter of SEG's keys.

# a REINDEX row's segment
REINDEX_SEG = 4096


def per_thread(level, bound_max, k, threads, seg=SEG):
    """Values a thread holds in a ``level`` list of a build for bounds up to
    ``bound_max`` (Python ints): a segment at level 0, else the most the list
    can merge (min(lists below, FAN) x k), over ``threads`` in whole quads. A
    select's cost follows its per-thread capacity, not its inputs."""
    if level == 0:
        most = seg
    else:
        most = min(lists(bound_max, level - 1, k, seg), fan(k, seg)) * k
    return cdiv(cdiv(most, threads), 4) * 4


def selects_within_candidates(cols):
    """Does a candidate-producing layer's row rank only its candidate blocks'
    rows (its selection's lists reading them by block,
    ``index_score._candidate_column``)? Once its newest block is block
    ``TOPK_BLOCKS - 1`` or later; ``cols`` its bound or its
    ``candidate_bound``, the same answer. Its selection is the same for finite
    scores: every top-``TOPK`` row lies in a block whose maximum is at least
    that row's score, so among the top-``TOPK_BLOCKS`` blocks (ties: the lower
    column, the lower block, in both trees). With exactly ``TOPK_BLOCKS``
    blocks its candidates are every block, in place."""
    return cols > (TOPK_BLOCKS - 1) * BLOCK_ROWS


def prefilters(bound):
    """Does a FULL row rank only the rows of its ``TOPK`` best blocks (the
    "bsel" tree over its block maxima, whose final list then ranks those
    blocks' ``PREFILTER_COLS`` rows in block order,
    ``index_score._select_within_blocks``)? Once it has more than ``TOPK``
    blocks. Its selection is the unfiltered one for any values: a block's
    maximum is its best visible row under the selection's own order
    (``order_key``: NaN, the infinities and -0 / +0 as the select ranks them),
    so every block ranked above a selected row's holds a row ranked above it
    -- the lower column first on ties, as the lower block -- selected too,
    one a block: fewer than ``TOPK`` blocks can. A partly visible newest
    block's rows past the bound rank lowest and last: never taken, the row
    holding more than ``TOPK`` visible ones."""
    return blocks(bound) > TOPK


def ranks_whole(bound):
    """Does a FULL row of a prefiltering step rank every column itself (at
    most ``PREFILTER_COLS``: one ``REINDEX_SEG`` list), not ``prefilters``?"""
    return blocks(bound) <= TOPK


# a step whose longest FULL row passes this ranks its rows prefiltered
# (``prefilter_step``): the whole-row tree's levels cost more past it
PREFILTER_LONG = 1 << 17


def prefilter_step(bounds, ctas):
    """Does a prefiltering build's FULL layer rank this step's rows prefiltered
    (``index_score._run_prefiltered``), else as a build without the prefilter
    (the whole-row tree)? A choice the step makes for every row
    (``bounds``, int numpy): its longest row at most ``PREFILTER_COLS`` (one
    ``REINDEX_SEG`` list), its longest row's whole-row tree past one list while
    its blocks' tree is one, the whole-row tree's level-0 lists past a round of
    ``ctas``, or its longest row past ``PREFILTER_LONG``. The step plan's
    word ``prefilter_at`` (``fill_shares``)."""
    longest = int(np.max(bounds, initial=0))
    return (
        longest <= PREFILTER_COLS
        or segments(longest) > 1 >= segments(blocks(longest))
        or len(bounds) * segments(longest) > ctas
        or longest > PREFILTER_LONG
    )


def candidate_bound(bound):
    """The columns a candidate-producing layer's row ranks: its candidate
    blocks' rows in block order (place p's at 8p ..), the newest block
    (pinned, partly visible: its ``(bound - 1) % BLOCK_ROWS + 1`` rows) last;
    every column while it has at most ``TOPK_BLOCKS`` blocks."""
    newest = (TOPK_BLOCKS - 1) * BLOCK_ROWS + ((bound - 1) & (BLOCK_ROWS - 1)) + 1
    return imin(bound, newest)


# the widest candidate-producing build whose selection ranks every column
# (``producer_ranks_every_column``)
PRODUCER_EVERY_COLUMN_ROWS = 12


def producer_ranks_every_column(rows: int) -> bool:
    """Does a candidate-producing build of ``rows`` rows rank a short row's
    every column with a FULL row's tree, beside its blocks' tree, rather than
    its ``candidate_bound`` columns? The same selection either way
    (``selects_within_candidates``); a narrow build ranks every column, a wide
    one its candidates."""
    return rows <= PRODUCER_EVERY_COLUMN_ROWS


# A FULL layer's request whose rows' largest bound m is past SPLIT_FROM columns
# is scored and ranked in shares over
# the TP ranks (``splits``): rank r its columns [r Q, r Q + Q), Q =
# ``share_len(m)``. Each rank's top-k goes to every rank as (value, column)
# pairs, and every rank's merge (``index_score.stage_imerge``) ranks the tp x k
# of them: a winner is in its own rank's top-k (fewer than k beat it there,
# ties to the lower column in both, and rank order is column order), so the
# same ids in the same order as one tree over every column. A shorter request
# is ranked whole on every rank, with no hand-off.
SPLIT_FROM = 32768
SPLIT_UNIT = CHUNK
# a step of this many index rows splits a request even where a share's tree
# then takes a level more (``split_gains``)
SPLIT_DEEP_ROWS = 16


def split_tp(tp):
    """Can a selection split over ``tp`` ranks? The merge's tp x TOPK keys
    must be whole quads a thread (tp 4 or 8)."""
    return tp > 1 and tp % 4 == 0


def splits(tp, ratio):
    """Do a FULL layer's long requests split over ``tp`` ranks? The candidate
    producer (ratio 1) ranks blocks over every column, so it stays whole."""
    return ratio > 1 and split_tp(tp)


def share_len(m, tp):
    """A split request's columns a rank, its rows' largest bound ``m``."""
    return cdiv(m, tp * SPLIT_UNIT) * SPLIT_UNIT


def tree_depth(n):
    """Merge levels of a selection tree over ``n`` columns (int numpy): 0 for
    one segment."""
    m = (np.asarray(n) + SEG - 1) // SEG
    depth = np.zeros_like(m)
    while (m > 1).any():
        deeper = m > 1
        depth = depth + deeper
        m = np.where(deeper, (m + fan(TOPK) - 1) // fan(TOPK), m)
    return depth


def split_gains(m, tp, rows):
    """Does splitting a request whose rows' largest bound is ``m`` pay, in a
    step of ``rows`` index rows? Where it keeps its selection's levels (a
    split share's tree, then the merge, against the whole row's tree); where
    it adds one (a hand-off and a select), only from ``SPLIT_DEEP_ROWS`` rows:
    every rank scoring every row's columns then costs more than the level."""
    keeps = tree_depth(share_len(m, tp)) + 1 <= tree_depth(m)
    return keeps | (rows >= SPLIT_DEEP_ROWS)


def row_shares(bounds, owners, tp, ratio, rank):
    """Each row's (first column, columns, split) on ``rank``, on the host --
    the reference ``step_meta._walk_plan`` writes them by on the device: a
    split request's share (``share_len`` from rank x it, within the row's
    bound), a whole one's every column. ``owners``: the rows' requests, a
    request's rows adjacent (int numpy)."""
    bounds = np.asarray(bounds, dtype=np.int64)
    owners = np.asarray(owners)
    top = np.zeros_like(bounds)
    for owner in np.unique(owners):
        mine = owners == owner
        top[mine] = bounds[mine].max()
    split = splits(tp, ratio) & (top > SPLIT_FROM) & split_gains(top, tp, len(bounds))
    q = share_len(top, tp)
    first = np.where(split, rank * q, 0)
    n = np.where(split, np.clip(bounds - first, 0, q), bounds)
    return first, n, split


SPLIT_BIT = 30  # a share word's split flag, above any column count


def share_word(cols, split):
    """A row's columns on this rank and split flag in one word (the plan's
    share row, word 1): what a selection tree reads of every row."""
    return cols | (split << SPLIT_BIT)


def word_cols(word):
    return word & ((1 << SPLIT_BIT) - 1)


def word_split(word):
    return word >> SPLIT_BIT


def share_row(ctas, t):
    """The step plan's row of step row t's share: past its ``ctas`` task rows
    (``fill_walk_plan``), a row each (``fill_shares``)."""
    return ctas + t


# the word of the plan's share row of step row 0 (``share_row``) that holds
# ``prefilter_step``, whichever rows the plan covers
PREFILTER_WORD = 2


def prefilter_at(ctas):
    """The step plan's int32 word that holds ``prefilter_step``."""
    return share_row(ctas, 0) * 4 + PREFILTER_WORD


def fill_shares(shares, plan, lo, ctas, prefilter):
    """``plan`` [ctas + rows, 4] int32's share rows of step rows lo .. (one a
    row of ``shares``) := each row's (first column, ``share_word``, 0, 0) of
    ``row_shares``, and word ``prefilter_at`` the step's ``prefilter``
    (``prefilter_step``)."""
    first, cols, split = shares
    rows = plan[share_row(ctas, lo) : share_row(ctas, lo + len(first))]
    rows.fill(0)
    rows[:, 0] = first
    rows[:, 1] = share_word(cols.astype(np.int64), split.astype(np.int64))
    plan.reshape(-1)[prefilter_at(ctas)] = prefilter


def kind_lists(kind, share, level, seg=SEG, gate=None):
    """Lists a token whose ``kind`` tree reads ``share`` (raw bound, columns,
    split) runs at ``level`` (``list_count``); ``gate(raw bound)``: none on a
    row it refuses (the prefilter's blocks' tree on the rows it takes)."""
    n = list_count(kind_bound(kind, share[1]), level, KINDS[kind], seg)
    return n if gate is None else sel(gate(share[0]), n, 0)


def reindex_bound(bound_max):
    """A REINDEX row's columns at most, in a build for bounds up to
    ``bound_max``: its candidate blocks' rows."""
    return min(bound_max, REINDEX_CHUNKS * CHUNK)


def trees(kind, bound_max):
    """The (bound, seg) of each ``kind`` tree a build for bounds up to
    ``bound_max`` runs: the columns', and for the selection a REINDEX row's
    (a row ranking its candidates' columns too: a candidate producer's, a
    prefiltering one's)."""
    if kind != "sel":
        return ((bound_max, SEG),)
    return ((bound_max, SEG), (reindex_bound(bound_max), REINDEX_SEG))


def region_levels(kind, bound_max):
    """Levels with a ``kind`` region: those below some tree's top level."""
    return max(top_level(kind, b, s) for b, s in trees(kind, bound_max))


def region_slots(kind, level, bound_max):
    """Lists a token's ``level`` region holds: the most of the trees that put
    lists at that level (a tree's top level puts none)."""
    return max(
        list_slots(kind, level, b, s)
        for b, s in trees(kind, bound_max)
        if level < top_level(kind, b, s)
    )
