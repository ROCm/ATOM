# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2a's indexer scores on the FP4 index plane: 8-row pages in the mqa_rowgroup
layout (aiter ``pa_mqa_logits_fp4_rowgroup``, page 8), E2M1 keys with an E8M0
per 32 dims, E2M1 queries with theirs. The logits and block maxima land where
``index_score``'s do (``ilog`` / ``ibmax``, then the ISF flags), so the
selection trees are shared.

    kv  [pages, 4 (key % 4), 4 (K chunk), 2 (key // 4 % 2), 16 B]
    ks  [pages, 4 (K chunk), 8 (key)] E8M0

With ``index_mfma``, keys/scales instead use OPUS 64-row groups, addressed
from the same logical 8-row page IDs. The query and arithmetic stay the same.

    iq  [S, HEADS, DIM / 2] E2M1, iqs [S, 4 (K chunk), 16 (head % 16), 4
        (head // 16, padded)] E8M0, iw [S, HEADS] f32

A task is a piece -- up to WALK_ROWS adjacent tokens on one page table -- and
a run of chunks, a CTA's: a FULL layer's from the step's plan
(``step_meta._walk_plan``, one descriptor a CTA in ``iplan``), a REINDEX
layer's (a token a piece, ``index_plan.reindex_split``) from the CTA index
alone.
The CTA stages the piece's query rows in LDS and its waves walk the task's
64-key steps side by side, DEPTH steps of keys in flight. A wave scores every
row of the piece off each key load (one 16x16x128 scaled MFMA per row, head
tile and key tile); which key a tile's column holds is ``_col_key``'s (on the
page-8 plane lane (g, l) of tile nt holds key 4 l + nt, so its page is looked
up once a step and its four tiles' scales are one dword; on the FP4_MFMA
plane a tile is two blocks' rows, its loads whole lines). Two permlane32
swaps and a permlane16 swap leave lane (g, l) with tile g's column l's logit
(``_lane_key``): one dword store a row covers the step. The model's
arithmetic: relu(q . k) times the head's weight, the lane's heads in one fma
chain, then the swaps -- the mqa_rowgroup kernel's logits bit for bit but
where its relu as x + |x| against half the weight differs (a subnormal half
weight, an infinite q . k).
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T, as_ir_value

from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.kernels.index_query import (
    await_queries,
    step_queried,
)
from atom.mono.device.kernargs import stage_args
from atom.mono.device.key_walk import WalkModel, pair_split, walk
from atom.mono.device.mx import FP4, mfma_scaled
from atom.mono.device.ops import (
    CM_DEV,
    butterflies,
    butterfly,
    byte_perm,
    global_load,
    ld_i32,
    permlane_swap,
    pin_v,
    rsrc,
    swizzle,
    traced,
)

# the DeepSeek V4 indexer's pieces (atom.mono.dsa_indexer), shared with
# the standalone indexer
from atom.mono.dsa_indexer.score_fp4 import (
    DEPTH,
    FLT_MAX,
    M32_SPLIT,
    M_TILES,
    NEG,
    PAGE,
    PAGE_BYTES,
    PAGE_SCALES,
    Q_WORDS,
    QS_WORDS,
    REINDEX_TASK_CHUNKS,
    ROW_WAVES,
    ROW_WORDS,
    _epi32,
    _keys_kc3,
    _kvs_kc3,
    _lds_barrier,
    _mf32,
    _rows32,
    _swap_add,
    _vop,
)
from atom.mono.dsa_indexer.score_fp4 import _block_maxima as _block_maxima32
from atom.mono.plan.arith import sel
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.trace import enter_stage

# a row in LDS (words): its E2M1 query, its E8M0 scales (iqs), its weights;
# the rows, then their bounds
BOUNDS_AT = ip.WALK_ROWS * ROW_WORDS
ROWS_LDS_WORDS = BOUNDS_AT + ip.WALK_ROWS
# a SIMD pair's waves' relative time a step, side by side (issue goes to the
# older wave first), over a power of two (``key_walk.pair_split``: a shift,
# no division)
OLDER_STEP, YOUNGER_STEP = 7, 9
N_KV = 5  # a step's key buffer: four tiles and their scales


def sload4(addr):
    """Four words at a wave-uniform address, a scalar load (the constant
    address space): the scalar cache's round trip, not the vector memory's."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(addr)).result
    v = fx.Vector(llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result)
    return [fx.Int32(v[k]) for k in range(4)]


# the kernel arguments this stage reads (of K2a's many: reading them all at
# once asks for more SGPRs than there are), read at its start
# (``kernargs.stage_args``, ``run_scores4``)
SCORE4_ARGS = (
    "iq", "iqs", "iw", "plane", "pscale", "iplan", "itab", "itab_stride",
    "itab_len", "ibatch", "ishift", "ibound", "ilog", "lstride", "ilift", "iprod",
    "ibmax", "bstride",
)  # fmt: skip


def _stage_args(c):
    """The kernel arguments this stage may read: ``SCORE4_ARGS`` alone, so a
    read of any other fails while tracing rather than going unread up front."""
    return {name: c["args"][name] for name in SCORE4_ARGS}


def _lane_lg(tid):
    """The lane's (l, g) = (lane % 16, lane // 16), each one instruction on the
    thread id: LLVM recomputes it at a use instead of holding it, a VGPR the
    walk needs, from the stage's start to its end (a spill at 256 VGPRs)."""
    return tid & 15, (tid >> 4) & 3


# A step's 64 keys over the MFMA's 4 tiles of 16 columns. Which key tile t's
# column n holds (``_col_key``) is free -- a column's dot products are its
# own, the head reduction's order the same for every column -- and it fixes
# the rest: the key loads (``_keys``), the key lane (l, g)'s logits are of
# after the head reduction (tile g's column l: ``_lane_key``), that key's
# block (``_lane_block``) and the block reductions. The page-8 plane: key
# 4 n + t (lane (l, g) ends with key 4 l + g). The FP4_MFMA plane: key
# 16 t + n -- a tile's columns are 2 blocks' 8 rows, so a key load (its
# 16-byte chunk of a block's 128 B line, a line a (block, g)) fills whole
# lines, 8 an instruction.
MFMA_TILE_KEYS = 16


def _col_key(c, t, n, base=0):
    """The key MFMA tile t's column n holds, past ``base`` (a step's first
    key, added first: the sum's order every use's)."""
    if const_expr(c["index_mfma"]):
        return base + t * MFMA_TILE_KEYS + n
    return base + n * 4 + t


def _lane_key(c, l, g, base=0):
    """The key lane (l, g)'s logits are of after the head reduction: tile
    g's column l (``_step_logits``'s swaps), past ``base``."""
    return _col_key(c, g, l, base)


def _page_block(c, l):
    """The block (of a step) whose page lane l looks up (``_page``): the
    page-8 plane's tiles read l // 2's; on the FP4_MFMA plane block b sits at
    lane (b & 1) << 3 | (b >> 1) << 1, so tile t's column l (block 2 t + l //
    PAGE) finds its page at lane (l & PAGE) | 2 t: one swizzle a tile
    (``_mfma_keys``)."""
    if const_expr(c["index_mfma"]):
        return ((l >> 1) & 3) << 1 | (l >> 3) & 1
    return l // 2


def _lane_block(c, l, g):
    """``_lane_key(c, l, g) // PAGE``, one shift on either plane."""
    if const_expr(c["index_mfma"]):
        return g * (MFMA_TILE_KEYS // PAGE) + l // PAGE
    return l // 2


@traced
def _stage_rows(c, lead, span, first_keys=None):
    """The piece's rows into LDS, read once a CTA (every wave reading its own
    copy put the CTA's waves on the same lines at once): thread u <
    ROW_WORDS / 4 of the waves that hold one reads 16 B of each row's query,
    scale and weight words, and the rows' bounds (0 past the span); only those
    waves (the others' copies queued ahead of their own key reads in the CU's
    memory pipeline). ``first_keys`` (a walk's ``init``, when issued before
    the barrier) go out between those reads and their stores: a store waits on
    its read. Reads, keys and stores in one branch (a store behind it let LLVM
    sink the reads past the keys)."""
    a, tid = _stage_args(c), c["tid"]
    # the layer kernel: the rows' queries from this launch's K1
    await_queries(c, lead, span, ip.WALK_ROWS)
    lds = c["sel_lds"]["keys"]
    q_units, qs_units = ip.HEADS * ip.DIM // 32, ip.HEADS * 2 // 4
    # (the branches' result: a value of its type first)
    zero4 = fx.Vector.filled(4, 0, fx.Int32)
    init = ([zero4] * 4 + [fx.Int32(0)]) * DEPTH + [fx.Int32(0)] * DEPTH
    if tid < ROW_WAVES * 64:
        u = fx.min(tid, ROW_WORDS // 4 - 1)
        got = []
        for r in range_constexpr(ip.WALK_ROWS):
            tok = lead + fx.min(fx.Int32(r), span - 1)
            byte = (u < q_units).select(
                a["iq"] + fx.Int64(tok * (q_units * 16) + u * 16),
                (u < q_units + qs_units).select(
                    a["iqs"] + fx.Int64(tok * (qs_units * 16) + (u - q_units) * 16),
                    a["iw"]
                    + fx.Int64(tok * (ip.HEADS * 4) + (u - q_units - qs_units) * 16),
                ),
            )
            got.append(
                fx.ptr_load(
                    fx.inttoptr(
                        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), byte
                    ),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
        bounds = [
            (fx.Int32(r) < span).select(
                ld_i32(a["ibound"], lead + fx.min(fx.Int32(r), span - 1)), fx.Int32(0)
            )
            for r in range(ip.WALK_ROWS)
        ]
        if const_expr(first_keys is not None):
            init = first_keys()
        for r in range_constexpr(ip.WALK_ROWS):
            fx.ptr_store(got[r], lds + (r * ROW_WORDS + u * 4))
        for r in range_constexpr(ip.WALK_ROWS):
            fx.ptr_store(bounds[r], lds + (BOUNDS_AT + r))
    elif const_expr(first_keys is not None):
        init = first_keys()
    return init


def _rows(c, rows):
    """The piece's first ``rows`` rows as a wave holds them, from LDS:
    (bound, query operands [mi], scale dword, weights [mi][e]) a row;
    rows past the span repeat its last and write nothing (bound 0)."""
    lds = c["sel_lds"]["keys"]
    l, g = _lane_lg(c["tid"])
    v4 = fx.Vector.make_type(4, fx.Int32)
    out = []
    for r in range_constexpr(rows):
        row = lds + r * ROW_WORDS
        bound = fx.Int32(fx.ptr_load(lds + (BOUNDS_AT + r)))
        q = [
            fx.Vector(fx.ptr_load(row + ((mi * 16 + l) * 16 + g * 4), result_type=v4))
            for mi in range(M_TILES)
        ]
        qs = fx.Int32(fx.ptr_load(row + (Q_WORDS + g * 16 + l)))
        w = []
        for mi in range_constexpr(M_TILES):
            w4 = fx.Vector(
                fx.ptr_load(
                    row + (Q_WORDS + QS_WORDS + mi * 16 + g * 4), result_type=v4
                )
            ).bitcast(fx.Float32)
            w.append([w4[e] for e in range(4)])
        out.append((bound, q, qs, w))
    return out


def _page(c, trow, st):
    """This lane's page of step st: block ``_page_block``'s, off table row
    ``trow``, whose entries name 2 ** ishift pages each (a request's PAGE
    table; a REINDEX token's candidates, ishift 0)."""
    if const_expr(_m32(c)):
        return _page32(c, trow, st)
    a, l = _stage_args(c), _lane_lg(c["tid"])[0]
    shift = a["ishift"]
    blk = fx.min(
        st * (ip.STEP // PAGE) + _page_block(c, l), (a["itab_len"] << shift) - 1
    )
    entry = ld_i32(a["itab"], trow * a["itab_stride"] + (blk >> shift))
    return (entry << shift) | (blk & ((fx.Int32(1) << shift) - 1))


def _keys(c, page, nt, tiles=None):
    """A step's four key tiles (16 B a lane each: the K block g of tile t's
    column l key, ``_col_key``) and their scales (a dword, tile t's byte t);
    ``nt``: nontemporal, for keys no other wave reads (a piece's rows all on
    one wave) -- not a REINDEX row's candidate pages, its request's other
    rows' too. ``page``: this lane's (``_page``); ``tiles``: its tiles'
    pages if swizzled ahead (``_tile_pages``)."""
    if const_expr(_m32(c)):
        return _keys32(c, page, nt)
    a = _stage_args(c)
    l, g = _lane_lg(c["tid"])
    if const_expr(c["index_mfma"]):
        return _mfma_keys(c, _tile_pages(c, page) if tiles is None else tiles, nt)
    # 64-bit addresses: a pool past 4 GiB is out of a buffer offset's reach
    page = fx.Int64(page)
    kvs = fx.Int32(
        global_load(a["pscale"] + page * PAGE_SCALES + fx.Int64(g * 8 + (l % 2) * 4))
    )
    base = a["plane"] + page * PAGE_BYTES + fx.Int64(g * 32 + (l % 2) * 16)
    kv = [fx.Vector(global_load(base + t * 128, 4, nt)) for t in range(4)]
    return kv, kvs


def _tile_pages(c, page):
    """On the FP4_MFMA plane, tile t's page for this lane (block 2 t + l //
    PAGE's, ``_col_key``) off ``page`` (``_page``'s): the lanes (l & PAGE) |
    2 t hold it (``_page_block``), one swizzle a tile -- bit 4 (g's low bit)
    kept, the swizzle works within 32 lanes. None on the page-8 plane."""
    if const_expr(not c["index_mfma"]):
        return None
    return [swizzle(page, 0b11000, 2 * t) for t in range(4)]


def _mfma_keys(c, pages, nt):
    """``_keys`` on the FP4_MFMA plane, ``pages`` the tiles' (``_tile_pages``).
    A logical page names eight rows inside a 64-row OPUS group: K block g of
    its row r is 16 B at group * 4096 + g * 1024 + (page % 8) * 128 + r * 16,
    its E8M0 byte g // 2 * 2 + row // 32 of the word at group * 256 + (g % 2)
    * 128 + (row % 32) * 4 (row = (page % 8) * 8 + r). Tile t's column l is
    key ``_col_key`` -- block 2 t + l // PAGE's row l % PAGE -- so a tile's
    lanes read 8 whole lines. Pages are >= 0 (the block-table writers'
    checks): a group's 64-bit offset off one shift, the rest disjoint bit
    fields of one 32-bit word; the scale bytes picked two words a
    ``byte_perm``."""
    a = _stage_args(c)
    l, g = _lane_lg(c["tid"])
    r = l % PAGE
    key_lane = g * 1024 + r * 16  # bits 4..6, 10..11; (page % 8) * 128: 7..9
    scale_lane = (g % 2) * 128 + r * 4  # bits 2..4, 7; (page % 4) * 32: 5..6
    kv, words, halves = [], [], []
    for p in pages:
        group = fx.Int64(p >> 3)
        kv.append(
            fx.Vector(
                global_load(
                    a["plane"] + (group << 12) + fx.Int64(((p & 7) << 7) | key_lane),
                    4, nt,
                )
            )
        )  # fmt: skip
        words.append(
            fx.Int32(
                global_load(
                    a["pscale"] + (group << 8) + fx.Int64(((p & 3) << 5) | scale_lane)
                )
            )
        )
        # the high half of a group's rows (row // 32) picks the word's byte
        halves.append((p >> 2) & 1)
    # tile t's byte g // 2 * 2 + its half, at byte t: two tiles' bytes a
    # ``byte_perm`` (0..3 the low word's, 4..7 the high one's, 0x0c zero)
    first = g // 2 * 2
    sel = first | (first + 4) << 8 | 0x0C0C0000
    lo = byte_perm(words[1], words[0], sel + halves[0] + (halves[1] << 8))
    hi = byte_perm(words[3], words[2], sel + halves[2] + (halves[3] << 8))
    return kv, lo | (hi << 16)


def _first_keys(c, pages, nt):
    """The first DEPTH steps' keys, then the next DEPTH's pages: a walk's
    ``init``."""
    init = []
    for first in range_constexpr(DEPTH):
        first_kv, first_kvs = _keys(c, pages[first], nt)
        init += first_kv + [first_kvs]
    return init + pages[DEPTH:]


def _logit_windows(c, lead, span, rows):
    """Where a walk's logits go (``_put_logits``). A build without the
    prefilter: a buffer a row, its bound's columns (a column past it
    dropped). A prefiltering build's, whose larger kernel leaves the walk no
    SGPRs for six: one buffer over the piece's ``span`` rows (a row past it
    dropped), a row's columns past its bound -- inside its piece's last
    scored step -- written too: no reader takes them (a row's lists rank
    its bound's columns; one within its candidates none past its bound,
    ``index_plan.candidate_bound``)."""
    a = _stage_args(c)
    if const_expr(not c["index_prefilter"]):
        return [
            rsrc(
                a["ilog"] + fx.Int64(lead + r) * fx.Int64(a["lstride"]) * 4,
                rows[r][0] * fx.Int32(4),
            )
            for r in range(len(rows))
        ]
    return rsrc(
        a["ilog"] + fx.Int64(lead) * fx.Int64(a["lstride"]) * 4,
        a["lstride"] * span * 4,
    )


def _put_logits(c, logits, r, key, logit):
    """Row r's logit of column ``key`` into ``_logit_windows``' ``logits``."""
    if const_expr(isinstance(logits, list)):
        bo.buffer_store(logit, logits[r], key, cache_modifier=CM_DEV)
    else:
        at = key + _stage_args(c)["lstride"] * r
        bo.buffer_store(logit, logits, at, cache_modifier=CM_DEV)


def _weighted(acc, w):
    """One (row, key tile)'s logit before the swaps: relu of each head's
    q . k times the head's weight, the lane's heads in one fma chain."""
    total = None
    for mi in range_constexpr(M_TILES):
        for e in range_constexpr(4):
            # the compiler's relu: its MFMA read gets LLVM's wait states,
            # which an asm does not
            t = fx.Float32(acc[mi][e]).maximumf(fx.Float32(0.0))
            total = (
                _vop("v_mul_f32 $0, $1, $2", t, w[mi][e])
                if total is None
                else _vop("v_fma_f32 $0, $1, $2, $3", t, w[mi][e], total)
            )
    return total


def _step_lanes(c):
    """What a step computes before its rows (``WalkModel.prologue``): the
    lane's (l, g) and the MFMAs' zero accumulator."""
    l, g = _lane_lg(c["tid"])
    return l, g, fx.Vector.filled(4, 0.0, fx.Float32)


def _burst(lanes, row, kv, kvs):
    """A row's scaled FP4 MFMAs over a step's four key tiles, a tile's
    results per head tile (``WalkModel.burst``)."""
    _, q, qs, _ = row
    return [
        [
            mfma_scaled(q[mi], kv[nt], lanes[2], qs, kvs, FP4, FP4, mi, nt)
            for mi in range(M_TILES)
        ]
        for nt in range(4)
    ]


@traced
def _step_logits(c, lead, logits, blocks, lanes, rows, per_row, st):
    """Step st's logits of every row from its tiles' chains
    (``WalkModel.finish``), and block maxima on a candidate producer
    (``blocks``: a prefiltering build's piece's ``_block_mode``, None in a
    build without the prefilter)."""
    a = _stage_args(c)
    l, g, _ = lanes
    key = _lane_key(c, l, g, st * ip.STEP)
    totals = []
    for r in range_constexpr(len(rows)):
        p = per_row[r]
        lo = _swap_add(32, p[0], p[2])
        hi = _swap_add(32, p[1], p[3])
        totals.append(_swap_add(16, lo, hi))
        _put_logits(c, logits, r, key, totals[r])
    if const_expr(blocks is None):
        if a["iprod"] != 0:
            _block_maxima(c, lead, rows, totals, key, st)
    else:
        # one branch a step, as without the prefilter: the piece's blocks
        # (``_block_mode``) decide which
        if blocks != NO_BLOCKS:
            if blocks == BLOCK_MAXIMA:
                _block_maxima(c, lead, rows, totals, key, st)
            else:
                _block_keys(c, lead, rows, totals, key, st)


# what a walk's steps write past the logits (``_block_mode``)
NO_BLOCKS, BLOCK_MAXIMA, BLOCK_KEYS = 0, 1, 2


def _block_mode(c, rows, keys):
    """What a prefiltering build's walk writes past its piece's logits, read
    once a piece: a candidate producer's block maxima (``_block_maxima``),
    on a prefiltering step (``keys``) a piece reaching past TOPK blocks its
    block keys (``_block_keys``), else nothing."""
    longest = rows[0][0]
    for r in range_constexpr(1, len(rows)):
        longest = fx.max(longest, rows[r][0])
    mode = sel(_stage_args(c)["iprod"] != 0, Int32(BLOCK_MAXIMA), Int32(NO_BLOCKS))
    return (keys & ip.prefilters(longest)).select(Int32(BLOCK_KEYS), mode)


def _sortable(bits):
    """Float bits ``bits`` as an Int32 whose signed order is the selection's
    (``select.order_key``'s unsigned one: a negative value's magnitude bits
    flipped, NaN and the infinities ranked as the select ranks them, -0
    below +0). Its own inverse."""
    return bits ^ (bits < 0).select(Int32(0x7FFFFFFF), Int32(0))


def _swap_max_i(off, x, y):
    """``_swap_max`` of ``_sortable`` keys."""
    a, b = permlane_swap(off, x, y)
    return fx.max(a, b)


@traced
def _block_keys(c, lead, rows, totals, key, st):
    """A prefiltering FULL row's block maxima of step st
    (``index_plan.prefilters``): each 8-key block's best visible logit under
    the selection's order (``_sortable``), nothing ignored, capped or pinned --
    what keeps the prefilter's selection the whole row's. The lanes and the
    reductions as ``_block_maxima``'s, on the keys."""
    a = _stage_args(c)
    l, g = _lane_lg(pin_v(c["tid"]))
    lowest = Int32(-(1 << 31))
    vals = [
        (key < rows[r][0]).select(_sortable(totals[r].bitcast(Int32)), lowest)
        for r in range(len(rows))
    ]
    if const_expr(c["index_mfma"]):
        best, row, bound, blk, holds = _column_blocks(c, rows, vals, st)
        if holds & (blk < ip.blocks(bound)):
            bo.buffer_store(
                _sortable(best), rsrc(a["ibmax"]), (lead + row) * a["bstride"] + blk,
                cache_modifier=CM_DEV,
            )  # fmt: skip
        return
    if const_expr(len(rows) == ip.WALK_ROWS):
        h01, h23, h45 = (_swap_max_i(32, vals[i], vals[i + 1]) for i in (0, 2, 4))
        packed = [_swap_max_i(16, h01, h23), _swap_max_i(16, h45, h45)]
        quarter_rows = ((0, 2, 1, 3), (4, 4, 5, 5))
    else:
        packed = [butterfly(v, (16, 32), fx.max) for v in vals]
        quarter_rows = tuple((r,) * 4 for r in range(len(rows)))
    blk = st * (ip.STEP // PAGE) + _lane_block(c, l, g)
    for k in range_constexpr(len(packed)):
        best = _sortable(butterfly(packed[k], (1,), fx.max))
        row = fx.Int32(quarter_rows[k][0])
        bound = rows[quarter_rows[k][0]][0]
        for q in range_constexpr(1, 4):
            here = g == q
            row = here.select(fx.Int32(quarter_rows[k][q]), row)
            bound = here.select(rows[quarter_rows[k][q]][0], bound)
        first = None
        for q in range_constexpr(4):
            if const_expr(quarter_rows[k][q] not in quarter_rows[k][:q]):
                first = (g == q) if first is None else first | (g == q)
        if first & (l % 2 == 0) & (blk < ip.blocks(bound)):
            bo.buffer_store(
                best, rsrc(a["ibmax"]), (lead + row) * a["bstride"] + blk,
                cache_modifier=CM_DEV,
            )  # fmt: skip


def _column_blocks(c, rows, vals, st):
    """The FP4_MFMA plane's blocks (``_col_key``): a block is 8 consecutive
    lanes of one g, so each row's ``vals`` are reduced over them (offsets 1,
    2, 4, every row's side by side) and lane l % PAGE == r keeps row r's --
    one store a step for every row. Returns (that value, its row, the row's
    bound, the lane's block of step st, whether the lane keeps a row)."""
    l, g = _lane_lg(pin_v(c["tid"]))
    best = butterflies(vals, (1, 2, 4), fx.max)
    row = l % PAGE
    value, bound = best[0], rows[0][0]
    for r in range_constexpr(1, len(rows)):
        here = row == r
        value = here.select(best[r], value)
        bound = here.select(rows[r][0], bound)
    blk = st * (ip.STEP // PAGE) + _lane_block(c, l, g)
    return value, row, bound, blk, row < len(rows)


def _swap_max(off, x, y):
    """max of x and y across a permlane{32,16} swap: two rows' halves (or
    quarters) reduced by one swap, each landing in its own lanes."""
    a, b = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return fx.max(a.bitcast(fx.Float32), b.bitcast(fx.Float32))


@traced
def _block_maxima(c, lead, rows, totals, key, st):
    """Each row's best visible logit of each 8-key block of step st (NaN
    ignored, capped at the largest finite, a row's newest block +inf), on a
    candidate producer. Block b is lanes l = 2 b, 2 b + 1 of every group g:
    the rows are reduced over g two at a time -- a permlane32 swap leaves a
    pair in the wave's two halves, a permlane16 swap two pairs in its four
    quarters -- then over l's low bit, 7 cross-lane ops for 6 rows (each
    row alone: 18)."""
    a = _stage_args(c)
    # afresh a step: the store's row term is invariant over the walk, and
    # hoisted it is a VGPR held through every step
    l, g = _lane_lg(pin_v(c["tid"]))
    vals = []
    for r in range_constexpr(len(rows)):
        best = fx.Float32(fx.isnan(totals[r]).select(fx.Float32(NEG), totals[r]))
        vals.append(fx.Float32((key < rows[r][0]).select(best, fx.Float32(NEG))))
    if const_expr(c["index_mfma"]):
        best, row, bound, blk, holds = _column_blocks(c, rows, vals, st)
        blocks = ip.blocks(bound)
        best = fx.min(best, fx.Float32(FLT_MAX))
        best = fx.Float32((blk == blocks - 1).select(fx.Float32(float("inf")), best))
        if holds & (blk < blocks):
            bo.buffer_store(
                best, rsrc(a["ibmax"]), (lead + row) * a["bstride"] + blk,
                cache_modifier=CM_DEV,
            )  # fmt: skip
        return
    if const_expr(len(rows) == ip.WALK_ROWS):
        h01, h23, h45 = (_swap_max(32, vals[i], vals[i + 1]) for i in (0, 2, 4))
        # quarter q (lanes 16 q ..) of packed[k] holds row quarter_rows[k][q]
        packed = [_swap_max(16, h01, h23), _swap_max(16, h45, h45)]
        quarter_rows = ((0, 2, 1, 3), (4, 4, 5, 5))
    else:
        packed = [butterfly(v, (16, 32), fx.max) for v in vals]
        quarter_rows = tuple((r,) * 4 for r in range(len(rows)))
    blk = st * (ip.STEP // PAGE) + _lane_block(c, l, g)
    for k in range_constexpr(len(packed)):
        best = fx.min(butterfly(packed[k], (1,), fx.max), fx.Float32(FLT_MAX))
        row = fx.Int32(quarter_rows[k][0])
        bound = rows[quarter_rows[k][0]][0]
        for q in range_constexpr(1, 4):
            here = g == q
            row = here.select(fx.Int32(quarter_rows[k][q]), row)
            bound = here.select(rows[quarter_rows[k][q]][0], bound)
        blocks = ip.blocks(bound)
        best = fx.Float32((blk == blocks - 1).select(fx.Float32(float("inf")), best))
        # a row twice in `packed[k]` is stored from its first quarter only
        first = None
        for q in range_constexpr(4):
            if const_expr(quarter_rows[k][q] not in quarter_rows[k][:q]):
                first = (g == q) if first is None else first | (g == q)
        if first & (l % 2 == 0) & (blk < blocks):
            bo.buffer_store(
                best, rsrc(a["ibmax"]), (lead + row) * a["bstride"] + blk,
                cache_modifier=CM_DEV,
            )  # fmt: skip


# ---- the walk on 32x32x64 MFMAs, the standalone indexer's
# (``dsa_indexer.score_fp4``: its rows, key loads, MFMAs, epilogue and block
# maxima): a row's step is 2 n-tiles of 32 keys x 2 k-tiles of 64 dims, all 32
# heads in one MFMA, key L of a step in lane L after the n-tiles' sum. Here
# its pages, its logits' stores and the walk's loop (``key_walk.walk``'s).


def _m32(c):
    """The FP4 scorer on 32x32x64 MFMAs: on the FP4_MFMA plane without the
    prefilter (its block keys read the 16x16 walk's lanes)."""
    return c["index_mfma"] and not c["index_prefilter"]


def _page32(c, trow, st):
    """``_page`` with lane b (b < 8) holding block b of step st (the
    standalone keys' ``lane_gather``)."""
    a = _stage_args(c)
    shift = a["ishift"]
    blk = fx.min(st * (ip.STEP // PAGE) + (c["tid"] & 7), (a["itab_len"] << shift) - 1)
    entry = ld_i32(a["itab"], trow * a["itab_stride"] + (blk >> shift))
    return (entry << shift) | (blk & ((fx.Int32(1) << shift) - 1))


def _keys32(c, pv, nt):
    """A step's keys as 32x32x64 B operands and their scale dword
    (``_keys_kc3``, ``_kvs_kc3``)."""
    got = _keys_kc3(c, pv, nt)
    return got[:4], _kvs_kc3(got[4:6], got[6])


@traced
def _step32(c, lead, logits, rows, kv, kvs, st, after_mfmas):
    """Step st of every row on 32x32x64 MFMAs: items (row, n-tile) row-major,
    item k's two MFMAs around item k - 1's epilogue; a row done, its n-tiles'
    sums meet in one permlane32 swap (key L in lane L) and are stored."""
    a, lane = _stage_args(c), c["lane"]
    zero = fx.Vector.filled(16, 0.0, fx.Float32)
    n_items = 2 * len(rows)
    key = st * ip.STEP + lane
    totals = [None] * len(rows)
    parts = [[None, None] for _ in range(len(rows))]
    rocdl.s_setprio(1)
    prev = _mf32(rows, 0, 1, kv, kvs, _mf32(rows, 0, 0, kv, kvs, zero))
    rocdl.s_setprio(0)
    rocdl.sched_barrier(0)
    after_mfmas()
    rocdl.sched_barrier(0)
    for it in range_constexpr(1, n_items + 1):
        last = it == n_items
        rocdl.sched_barrier(0)
        if const_expr(not last):
            first = _mf32(rows, it, 0, kv, kvs, zero)
        rocdl.sched_barrier(0)
        pr, pj = (it - 1) // 2, (it - 1) % 2
        p = _epi32(rows, pr, prev, None, 0, M32_SPLIT)
        rocdl.sched_barrier(0)
        cur = None
        if const_expr(not last):
            cur = _mf32(rows, it, 1, kv, kvs, first)
        rocdl.sched_barrier(0)
        parts[pr][pj] = _epi32(rows, pr, prev, p, M32_SPLIT, 16)
        if const_expr(pj == 1):
            totals[pr] = _swap_add(32, parts[pr][0], parts[pr][1])
            _put_logits(c, logits, pr, key, totals[pr])
        prev = cur
    if a["iprod"] != 0:
        _block_maxima32(c, lead, rows, totals, key, st)


M32_BUFFER = 5  # a step's carried words: 4 key vectors, their scale dword


@traced
def _walk32(c, lead, span, trow, count, step_of, init, rows_n):
    """``_walk`` on 32x32x64 MFMAs (``key_walk.walk``'s loop, DEPTH steps of
    keys in flight, ``_keys32`` buffers)."""
    rows = _rows32(c, rows_n, bounds_at=BOUNDS_AT)
    logits = _logit_windows(c, lead, span, rows)
    depth, buffer = DEPTH, M32_BUFFER
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    trips = count // depth
    for j, state in range(0, fx.Int64(trips), 1, init=init):
        k0 = fx.Int32(j) * depth
        pages_in = [state[depth * buffer + i] for i in range(depth)]
        bufs, pages = [], []
        for i in range_constexpr(depth):
            k = k0 + i

            def refill(i=i, k=k, pages_in=pages_in, bufs=bufs, pages=pages):
                page = (k + depth < count).select(pages_in[i], fx.Int32(0))
                kv, kvs = _keys32(c, page, rows_n > 1)
                bufs.append(kv + [kvs])
                pages.append(_page32(c, trow, step_of(k + 2 * depth)))

            mine = [state[i * buffer + e] for e in range(buffer)]
            _step32(c, lead, logits, rows, mine[:4], mine[4], step_of(k), refill)
        out = []
        for b in bufs:
            out += b
        carried = yield out + pages

    tail = count - trips * depth
    for i in range_constexpr(depth - 1):
        if fx.Int32(i) < tail:
            mine = [carried[i * buffer + e] for e in range(buffer)]
            _step32(
                c, lead, logits, rows, mine[:4], mine[4], step_of(trips * depth + i),
                lambda: None,
            )  # fmt: skip


@traced
def _walk(c, lead, span, trow, count, step_of, init, rows_n, keys):
    """This wave's ``count`` steps ``step_of(k)`` of the piece's first
    ``rows_n`` rows (``span`` of them its own), off the keys ``init`` holds in
    flight: DEPTH buffers, each refilled with the keys DEPTH steps on right
    after its step's MFMAs; pages a trip further ahead. ``keys``:
    ``stage_iscore4``'s."""
    if const_expr(_m32(c)):
        _walk32(c, lead, span, trow, count, step_of, init, rows_n)
        return
    rows = _rows(c, rows_n)
    logits = _logit_windows(c, lead, span, rows)
    blocks = None if keys is None else _block_mode(c, rows, keys)
    model = WalkModel(
        depth=DEPTH,
        tiles=4,
        buffer=N_KV,
        prologue=_step_lanes,
        burst=_burst,
        combine=lambda acc, row: _weighted(acc, row[3]),
        finish=lambda lanes, rows, per_row, st: _step_logits(
            c, lead, logits, blocks, lanes, rows, per_row, st
        ),
        # the refill's tiles' pages swizzled ahead of the step's MFMAs
        # (``_tile_pages``); the page-8 plane has none
        early=(lambda page: _tile_pages(c, page)) if c["index_mfma"] else None,
        load=lambda page, early: _keys(c, page, rows_n > 1, early),
        page=lambda k: _page(c, trow, step_of(k)),
    )
    walk(c, model, rows, count, step_of, init)


@traced
def stage_iscore4(c, lead, span, ch0, ch1, max_chunks, rows, keys=None):
    """Chunks [ch0, ch1) of the ``span`` tokens from ``lead`` (a piece), each
    wave holding ``rows`` (a build constant: WALK_ROWS, or 1 for a REINDEX
    token); then one drain and the (token, chunk) flags. ``keys``: whether
    the step's prefiltering rows' block keys are written (``_block_keys``;
    None: never).

    A piece of WALK_ROWS issues its first keys after the rows' barrier (before
    it, the younger wave of each SIMD pair waited 1.8 us to issue its own
    behind the older one's); a REINDEX token's go out before it."""
    tid, wave = c["tid"], c["wave"]
    s_lo = ch0 * (ip.CHUNK // ip.STEP)
    nt = rows > 1

    # a SIMD's two waves (w, w + WAVES / 2) split one stream of every
    # (WAVES / 2)-th step (``key_walk.pair_split``)
    pair, older = wave % (WAVES // 2), wave < WAVES // 2
    n_pair = ch1 * (ip.CHUNK // ip.STEP) - s_lo - pair
    n_pair = (n_pair > 0).select((n_pair + WAVES // 2 - 1) // (WAVES // 2), 0)
    split = pair_split(n_pair, OLDER_STEP, YOUNGER_STEP, DEPTH)
    first = older.select(fx.Int32(0), split)

    def step_of(k):
        return s_lo + pair + (first + k) * (WAVES // 2)

    # the table row: a REINDEX token's own, a FULL piece's request's
    if const_expr(rows > 1):
        trow = fx.max(ld_i32(_stage_args(c)["ibatch"], lead), 0)
    else:
        trow = lead
    pages = [_page(c, trow, step_of(fx.Int32(k))) for k in range(2 * DEPTH)]
    if const_expr(rows > 1):
        _stage_rows(c, lead, span)
        _lds_barrier()
        init = _first_keys(c, pages, nt)
    else:
        init = _stage_rows(c, lead, span, lambda: _first_keys(c, pages, nt))
        _lds_barrier()
    lds = c["sel_lds"]["keys"]
    bounds = [fx.Int32(fx.ptr_load(lds + (BOUNDS_AT + r))) for r in range(ip.WALK_ROWS)]
    # steps up to the rows' last scored chunk, from the bounds in LDS: the
    # first reads went out before them, on the chunks alone
    top = ip.score_chunks(bounds[0])
    for r in range_constexpr(1, ip.WALK_ROWS):
        top = fx.max(top, ip.score_chunks(bounds[r]))
    rem = fx.min(ch1, top) * (ip.CHUNK // ip.STEP) - s_lo - pair
    steps = (rem > 0).select((rem + WAVES // 2 - 1) // (WAVES // 2), fx.Int32(0))
    count = older.select(fx.min(split, steps), fx.max(steps - split, 0))
    if count > 0:
        _walk(c, lead, span, trow, count, step_of, init, rows, keys)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    n = ch1 - ch0
    for r in range_constexpr(ip.WALK_ROWS):
        for m in range(tid, n, THREADS):
            # (a row past the span has bound 0: nothing written)
            if ip.chunk_written(bounds[r], ch0 + m):
                c["put"](c["isf"], (lead + r) * max_chunks + ch0 + m, 1)


@traced
def await_new_keys(c, reached=None):
    """A compressing layer kernel: this launch's new index keys in the plane
    (every compress plan row's CRDY, a lane each; the compressor writes them
    through) before a walk reads it. ``reached``: whether the walk's chunks
    reach them (``new_keys_reached``; None: assumed)."""
    fresh = c.get("cp_ratio")
    if const_expr(fresh):
        live = c["cp_ncap"] > 0
        if const_expr(reached is not None):
            live = live & reached
        if live:
            c["k1_poll"]([(c["crdy"], fx.min(c["lane"], c["cp_ncap"] - 1), 1)])


def new_keys_reached(c, lead, span, ch1):
    """Whether a FULL piece's walk up to chunk ``ch1`` reaches a column this
    launch's compressor writes: a request's new entries start at its first
    step position // ratio (``attention._selected_row``), at most S // ratio +
    1 columns before the piece's largest bound (its rows ``lead`` .. ``lead +
    span`` are one request's, within S positions of each other); 0 for a build
    without a compressor. Read before the stage: tested inside it, the walk's
    page addresses stayed live across the CRDY poll and spilled."""
    ratio = c.get("cp_ratio")
    if const_expr(not ratio):
        return fx.Int32(0) > 0
    bound = _stage_args(c)["ibound"]
    top = ld_i32(bound, lead)
    for r in range_constexpr(1, ip.WALK_ROWS):
        top = fx.max(top, ld_i32(bound, lead + fx.min(fx.Int32(r), span - 1)))
    return ch1 * ip.CHUNK > top - (c["S"] // ratio + 2)


@traced
def run_scores4(c, t0, n, bid, max_chunks):
    """The FP4 score stage over rows t0 .. t0 + n: this CTA's task, if any. A
    FULL layer's comes from the step's plan (``iplan``: (lead, span, ch0, ch1)
    a CTA, span 0 for none; laid out over the same rows); a REINDEX layer's
    from the CTA index alone (``index_plan.reindex_split``): the walk stops at
    a token's bound, read with the first keys. Its arguments are read here,
    on a view of ``c`` (``kernargs.stage_args``): none held from the
    kernel's entry for it, none past it."""
    c = c | {}
    stage_args(c, SCORE4_ARGS)
    a = _stage_args(c)
    enter_stage("k2a.iscore")
    if a["ilift"] != 0:
        # a step that scores no row writes no chunk (``ip.chunk_written``), and
        # in the layer kernel its rows have no queries to wait for (K1's
        # ``step_queried``): the same test, so no walk waits on them
        per = ip.reindex_split(n, BLOCKS, REINDEX_TASK_CHUNKS)
        if (bid < n * per) & step_queried(c):
            ch0, ch1 = ip.reindex_chunks(bid % per, per)
            await_new_keys(c)
            stage_iscore4(c, t0 + bid // per, fx.Int32(1), ch0, ch1, max_chunks, 1)
    else:
        task = sload4(a["iplan"] + fx.Int64(bid) * 16)
        # a prefiltering build's FULL layer: block keys on a step that
        # prefilters (a candidate producer's are ``_block_maxima``)
        keys = None
        if const_expr(c["index_prefilter"]):
            keys = (a["iprod"] == 0) & step_prefilters(c)
        if task[1] > 0:
            # this launch's new keys only where the piece's chunks reach them
            await_new_keys(c, new_keys_reached(c, task[0], task[1], task[3]))
            stage_iscore4(
                c, task[0], task[1], task[2], task[3], max_chunks, ip.WALK_ROWS,
                keys,
            )  # fmt: skip


def step_prefilters(c):
    """Does a prefiltering build's FULL layer rank this step's rows
    prefiltered (``index_plan.prefilter_step``: word ``PREFILTER_WORD`` of
    the step plan's share row of step row 0, ``index_plan.prefilter_at``)? A
    scalar load."""
    share0 = sload4(c["args"]["iplan"] + fx.Int64(ip.share_row(BLOCKS, 0) * 16))
    return share0[ip.PREFILTER_WORD] != 0
