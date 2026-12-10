# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2a's indexer scores on the FP4 index plane: 8-row pages in the row-group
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
layer's (a token a piece, ``plan.reindex_split``) from the CTA index
alone.
The CTA stages the piece's query rows in LDS and its waves walk the task's
64-key steps side by side, DEPTH steps of keys in flight. A wave scores every
row of the piece off each key load (one 16x16x128 scaled MFMA per row, head
tile and key tile); lane (g, l) of tile nt holds key 4 l + nt, so its page is
looked up once a step and its four tiles' scales are one dword. Two
permlane32 swaps and a permlane16 swap leave lane (g, l) with key 4 l + g's
logit: one dword store a row covers the step. The row-group kernel's
arithmetic, step for step (relu as x + |x| against half the weight, the
lane's heads in one fma chain, then the swaps): its logits bit for bit.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, T, as_ir_value

from atom.mono.device.mx import FP4, mfma_scaled, mfma_scaled32
from atom.mono.device.ops import (
    CM_DEV,
    butterfly,
    global_load,
    lane_gather,
    ld_i32,
    permlane_swap,
    read_lane_i32,
    rsrc,
    traced,
    uniform,
    wave_incl_scan,
)
from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer.lanes import wave_max
from atom.mono.dsa_indexer.tp_work import row_work
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.trace import enter_stage

# shared with the V4.1 layer kernels' fused indexer
PAGE = ip.BLOCK_ROWS

PAGE_BYTES = PAGE * ip.DIM // 2

PAGE_SCALES = PAGE * ip.DIM // 32

M_TILES = ip.HEADS // 16

Q_WORDS, QS_WORDS = ip.HEADS * ip.DIM // 8, ip.HEADS * 2
ROW_WORDS = Q_WORDS + QS_WORDS + ip.HEADS

# waves whose threads hold the rows' words
ROW_WAVES = -(-ROW_WORDS // (4 * 64))

DEPTH = 2  # steps of keys a wave has in flight

# a REINDEX task's fewest chunks: a step a wave
REINDEX_TASK_CHUNKS = WAVES * ip.STEP // ip.CHUNK

NEG = float("-inf")

FLT_MAX = 3.4028234663852886e38


def _vop(asm, *args):
    """One unpacked f32 op in asm: the SLP vectorizer would pair it into a
    packed op, which does not co-issue in an MFMA's shadow. Its operands must
    be VALU results: LLVM inserts no MFMA -> VALU wait states before an asm."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(x).ir_value() for x in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


# the kernel arguments this stage reads (of K2a's many: reading them all at
# once asks for more SGPRs than there are)
STAGE_ARGS = (
    "iq", "iqs", "iw", "plane", "pscale", "iplan", "itab", "itab_stride",
    "itab_len", "ibatch", "ishift", "ibound", "ilog", "lstride", "ilift", "iprod",
    "ibmax", "bstride",
)  # fmt: skip


def _stage_args(c):
    """The kernel arguments this stage may read: ``STAGE_ARGS`` alone, so a
    read of any other fails while tracing rather than going unread up front."""
    return {name: c["args"][name] for name in STAGE_ARGS}


def _read_all(args):
    """The stage's kernel arguments read here: LLVM loads one where it is first
    used, so the walk's first reads would wait on a scalar-load trip."""
    vals = [as_ir_value(v) for v in args if not isinstance(v, int)]
    llvm.inline_asm(
        T.i32, vals, "s_mov_b32 $0, 0", "=s" + ",s" * len(vals),
        has_side_effects=True,
    )  # fmt: skip


def _swap_add(off, x, y):
    a, b = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return _vop("v_add_f32 $0, $1, $2", a.bitcast(fx.Float32), b.bitcast(fx.Float32))


def _lds_barrier():
    """A barrier for an LDS hand-off only: ``gpu.barrier`` would also wait on
    the walk's first reads, issued ahead of it to overlap it."""
    llvm.fence(llvm.AtomicOrdering.release, syncscope="workgroup")
    rocdl.s_barrier()
    llvm.fence(llvm.AtomicOrdering.acquire, syncscope="workgroup")


# a row in LDS (words): its E2M1 query, its E8M0 scales (iqs), its weights;
# the rows, then their bounds
BOUNDS_AT = ip.WALK_ROWS * ROW_WORDS
OLDER_SHARE = 55  # percent of a SIMD pair's steps the older wave walks


def _depth(c):
    return c.get("score_depth", DEPTH)


def _single_row_full(c):
    return c.get("single_row_full", False)


def _sload4(addr):
    """Four words at a wave-uniform address, a scalar load (the constant
    address space): the scalar cache's round trip, not the vector memory's."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(addr)).result
    v = fx.Vector(llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result)
    return [fx.Int32(v[k]) for k in range(4)]


def load_query_rows(a, u, lead, span, rows_n):
    """``_stage_rows``' reads: 16 B unit ``u`` of each of the piece's first
    ``rows_n`` rows' query, scale and weight words (row r token lead + min(r,
    span - 1)), and the rows' bounds (0 past the span). Shared with the V4.1
    fused indexer, whose pieces are NARROW_WALK_ROWS."""
    q_units, qs_units = ip.HEADS * ip.DIM // 32, ip.HEADS * 2 // 4
    got = []
    for r in range_constexpr(rows_n):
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
        for r in range(rows_n)
    ]
    return got, bounds


@traced
def _stage_rows(c, lead, span, first_keys=None, rows_n=ip.WALK_ROWS):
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
    query_ready = c.get("query_ready", False)
    query_parts = c.get("query_parts", 1)
    if const_expr(query_ready):
        for u in range(tid, span * ip.HEADS * query_parts, THREADS):
            c["poll"]([(c["qready"], lead * ip.HEADS * query_parts + u, 1)])
        if const_expr(c.get("split_weights", False)):
            for u in range(tid, span * ip.HEADS, THREADS):
                c["poll"]([(c["iwready"], lead * ip.HEADS + u, 1)])
        gpu.barrier()
    depth = _depth(c)
    lds = c["sel_lds"]["keys"]
    # (the branches' result: a value of its type first)
    zero4 = fx.Vector.filled(4, 0, fx.Int32)
    init = ([zero4] * 4 + [fx.Int32(0)]) * depth + [fx.Int32(0)] * depth
    if const_expr(_l1(c)):
        init = ([zero4] * 4 + [fx.Int32(0)] * 5) * depth + [fx.Int32(0)] * depth
    if tid < ROW_WAVES * 64:
        u = fx.min(tid, ROW_WORDS // 4 - 1)
        got, bounds = load_query_rows(a, u, lead, span, rows_n)
        if const_expr(first_keys is not None):
            init = first_keys()
        for r in range_constexpr(rows_n):
            fx.ptr_store(got[r], lds + (r * ROW_WORDS + u * 4))
        for r in range_constexpr(rows_n):
            fx.ptr_store(bounds[r], lds + (BOUNDS_AT + r))
    elif const_expr(first_keys is not None):
        init = first_keys()
    return init


def _rows(c, rows):
    """The piece's first ``rows`` rows as a wave holds them, from LDS:
    (bound, query operands [mi], scale dword, (weight register, slot base)) a
    row; rows past the span repeat its last and write nothing (bound 0). Lane
    (g, l) holds slot l of its row pair's weight register -- row 2 p + l // 8,
    head (l // 4 % 2) x 16 + g x 4 + l % 4, half its weight -- for the terms'
    DPP broadcast (``_term``)."""
    if c.get("wide_score", False):
        return query_row(c)
    lane, lds = c["lane"], c["sel_lds"]["keys"]
    l, g = lane % 16, lane // 16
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
        out.append((bound, q, qs))
    head = ((l // 4) % 2) * 16 + g * 4 + l % 4
    regs = []
    for p in range_constexpr(-(-rows // 2)):
        rr = fx.min(2 * p + l // 8, rows - 1)
        wv = fx.Float32(
            fx.Int32(
                fx.ptr_load(lds + (rr * ROW_WORDS + Q_WORDS + QS_WORDS + head))
            ).bitcast(fx.Float32)
        )
        regs.append(wv * fx.Float32(0.5))
    return [(b, q, qs, (regs[r // 2], (r % 2) * 8)) for r, (b, q, qs) in enumerate(out)]


def _dpp_mul(w, t, slot):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(w).ir_value(), fx.Float32(t).ir_value()],
            f"v_mul_f32_dpp $0, $1, $2 row_newbcast:{slot} row_mask:0xf bank_mask:0xf",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _dpp_fmac(w, t, acc, slot):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [
                fx.Float32(w).ir_value(),
                fx.Float32(t).ir_value(),
                fx.Float32(acc).ir_value(),
            ],
            f"v_fmac_f32_dpp $0, $1, $2 row_newbcast:{slot} row_mask:0xf bank_mask:0xf",
            "=v,v,v,0",
            has_side_effects=False,
        )
    )


def _term(c, row, x, mi, e, total):
    """One (head, key) term of a row's chain: relu as x + |x| against half the
    weight (the row-group kernel's, in its order), the weight a DPP broadcast
    of its slot in the row pair's register (``_rows``)."""
    x = fx.Float32(x)
    t = x + fx.Float32(fmath.absf(x))
    reg, base = row[3]
    slot = base + mi * 4 + e
    return _dpp_mul(reg, t, slot) if total is None else _dpp_fmac(reg, t, total, slot)


def _l1(c):
    """A one-row walk (``wide_score``): raw table entries and raw scale words in
    flight (the single-row walk at the end of this module)."""
    return c.get("wide_score", False)


def _l1_load(c, page, nt):

    return load_keys_raw(c, page, nt)


def _l1_raw(c, trow, st):

    return key_page_raw(c, trow, st)


def _l1_fin(c, raw, st):

    return key_page_fin(c, raw, st)


@traced
def _walk_l1(c, lead, trow, count, step_of, init, rows, outs, rows_n):
    """``_walk`` (any depth) on raw entries and raw scale words."""
    depth = _depth(c)
    nk = KC2_N
    trips = count // depth
    for j, state in range(0, fx.Int64(trips), 1, init=init):
        k0 = fx.Int32(j) * depth
        raws_in = [state[depth * nk + i] for i in range(depth)]
        bufs, raws = [], []
        for i in range_constexpr(depth):
            k = k0 + i

            def refill(i=i, k=k, raws_in=raws_in, bufs=bufs, raws=raws):
                page = (k + depth < count).select(
                    _l1_fin(c, raws_in[i], step_of(k + depth)), fx.Int32(0)
                )
                bufs.append(_l1_load(c, page, rows_n > 1))
                raws.append(_l1_raw(c, trow, step_of(k + 2 * depth)))

            mine = [state[i * nk + e] for e in range(nk)]
            kvs = _kvs_kc2(mine[4:8], mine[8])
            _step(c, lead, rows, outs, mine[:4], kvs, step_of(k), refill)
        out = []
        for b in bufs:
            out += b
        carried = yield out + raws
    tail = count - trips * depth
    for i in range_constexpr(depth - 1):
        if fx.Int32(i) < tail:
            mine = [carried[i * nk + e] for e in range(nk)]
            kvs = _kvs_kc2(mine[4:8], mine[8])
            _step(
                c, lead, rows, outs, mine[:4], kvs, step_of(trips * depth + i),
                lambda: None,
            )  # fmt: skip


def _keys(c, page, nt):
    """A step's four key tiles (16 B a lane each) and their scales (a dword),
    the 16-row layout's reader (the walks read ``_keys_kc2``'s; the layout
    test probes this one); ``nt``: nontemporal."""
    a, lane = _stage_args(c), c["lane"]
    l, g = lane % 16, lane // 16
    # 64-bit addresses: a pool past 4 GiB is out of a buffer offset's reach
    page = fx.Int64(page)
    if const_expr(c["index_mfma"]):
        # A logical page names eight rows inside a 64-row OPUS group.
        group = page // 8
        row = (page % 8) * 8 + fx.Int64((l % 2) * 4)
        base = a["plane"] + group * 4096 + fx.Int64(g * 1024) + row * 16
        kv = [fx.Vector(global_load(base + t * 16, 4, nt)) for t in range(4)]
        scale_base = (
            a["pscale"] + group * 256 + fx.Int64((g % 2) * 128) + (row % 32) * 4
        )
        byte = fx.Int32(g // 2 * 2) + fx.Int32(row // 32)
        kvs = fx.Int32(0)
        for t in range_constexpr(4):
            word = fx.Int32(global_load(scale_base + t * 4))
            kvs = kvs | (((word >> (byte * 8)) & 255) << (t * 8))
        return kv, kvs
    kvs = fx.Int32(
        global_load(a["pscale"] + page * PAGE_SCALES + fx.Int64(g * 8 + (l % 2) * 4))
    )
    base = a["plane"] + page * PAGE_BYTES + fx.Int64(g * 32 + (l % 2) * 16)
    kv = [fx.Vector(global_load(base + t * 128, 4, nt)) for t in range(4)]
    return kv, kvs


def _first_keys(c, pages, nt):
    """A one-row walk's ``init``: the first DEPTH steps' keys off ``pages``
    (raw entries of steps 0 .. 2 depth - 1), then the next DEPTH's entries."""
    init = []
    depth = _depth(c)
    for first in range_constexpr(depth):
        init += _l1_load(c, _l1_fin(c, pages[first], c["l1_step_of"](first)), nt)
    return init + pages[depth:]


KC2_N = 9  # a step's state: 4 key tiles, 4 scale words, their packed shifts


def _keys_kc2(c, pv, nt):
    """The step's loads off the lanes' pages ``pv``: tile t's lane (g, l)
    page from lane 2 t + l // 8; every load out before any is used."""
    a, lane = _stage_args(c), c["lane"]
    l, g = lane % 16, lane // 16
    kb, sb, shifts = [], [], fx.Int32(0)
    for t in range_constexpr(4):
        page = lane_gather(pv, 2 * t + l // 8)
        page = fx.Int64(page)
        group = page // 8
        row = (page % 8) * 8 + fx.Int64(l % 8)
        kb.append(a["plane"] + group * 4096 + fx.Int64(g * 1024) + row * 16)
        sb.append(a["pscale"] + group * 256 + fx.Int64((g % 2) * 128) + (row % 32) * 4)
        byte = fx.Int32(g // 2 * 2) + fx.Int32(row // 32)
        shifts = shifts | (byte << (t * 8))
    words = [fx.Int32(global_load(x)) for x in sb]
    kv = [fx.Vector(global_load(x, 4, nt)) for x in kb]
    return kv + words + [shifts]


def _kvs_kc2(words, shifts):
    kvs = fx.Int32(0)
    for t in range_constexpr(4):
        byte = (shifts >> (t * 8)) & 255
        kvs = kvs | (((words[t] >> (byte * 8)) & 255) << (t * 8))
    return kvs


def _lz_blk(c, st):
    """The block whose page this lane looks up for step st."""
    a = _stage_args(c)
    lane = c["lane"]
    sub_blk = lane % 8
    return fx.min(st * (ip.STEP // PAGE) + sub_blk, (a["itab_len"] << a["ishift"]) - 1)


def _lz_raw(c, trow, st):
    a = _stage_args(c)
    return ld_i32(a["itab"], trow * a["itab_stride"] + (_lz_blk(c, st) >> a["ishift"]))


def _lz_page(c, raw, st):
    a = _stage_args(c)
    shift = a["ishift"]
    return (raw << shift) | (_lz_blk(c, st) & ((fx.Int32(1) << shift) - 1))


def _lz_keys(c, page, nt):
    """A step's loads off the lanes' pages: [4 key tiles, 4 scale words, packed
    byte shifts] (``_keys_kc2``); [4 key operands, 2 scale words, row halves]
    on 32x32 MFMAs (``_keys_kc3``)."""
    if const_expr(_m32(c)):
        return _keys_kc3(c, page, nt)
    return _keys_kc2(c, page, nt)


def _m32(c):
    return c.get("mfma32", False) and not c.get("wide_score", False)


KC3_N = 7  # a 32x32 step's state: 4 key operands, 2 scale words, row halves


def _keys_kc3(c, pv, nt):
    """The step's loads, lane (g, i) = (lane // 32, lane % 32): n-tile j's key
    32 j + i (its page from lane 4 j + i // 8), k-tile kt's D block kt x 2 + g
    (OPUS's B operand); a scale word an n-tile (byte kt x 2 + the row's half of
    its 64-row group) and the halves packed (bit j)."""
    a, lane = _stage_args(c), c["lane"]
    i, g = lane % 32, lane // 32
    kb, sb, halves = [], [], fx.Int32(0)
    for j in range_constexpr(2):
        page = fx.Int64(lane_gather(pv, 4 * j + i // 8))
        group = page // 8
        row = (page % 8) * 8 + fx.Int64(i % 8)
        for kt in range_constexpr(2):
            kb.append(
                a["plane"] + group * 4096 + fx.Int64((kt * 2 + g) * 1024) + row * 16
            )
        sb.append(a["pscale"] + group * 256 + fx.Int64(g * 128) + (row % 32) * 4)
        halves = halves | (fx.Int32(row // 32) << j)
    words = [fx.Int32(global_load(x)) for x in sb]
    kv = [fx.Vector(global_load(x, 4, nt)) for x in kb]
    return kv + words + [halves]


def _kvs_kc3(words, halves):
    """The lane's key-scale dword: byte kt x 2 + j, n-tile j's for k-tile kt."""
    kvs = fx.Int32(0)
    for j in range_constexpr(2):
        h = (halves >> j) & 1
        for kt in range_constexpr(2):
            kvs = kvs | (((words[j] >> ((h + kt * 2) * 8)) & 255) << ((kt * 2 + j) * 8))
    return kvs


def _rows32(c, rows, bounds_at=BOUNDS_AT):
    """``_rows`` for 32x32 MFMAs, lane (g, i): k-tile kt's query operand (head
    i, D block kt x 2 + g), its scale dword (byte kt), and the row's weight
    register -- lane 16 k + s holds half the weight of head (s // 4) x 8 +
    (k // 2) x 4 + s % 4, the C row of slot s of its lane group (OPUS's).
    ``bounds_at``: the rows' bounds' LDS word (a fused indexer's pieces are
    of its own WALK_ROWS)."""
    lane, lds = c["lane"], c["sel_lds"]["keys"]
    i, g = lane % 32, lane // 32
    s = lane % 16
    w_head = (s // 4) * 8 + g * 4 + s % 4
    v4 = fx.Vector.make_type(4, fx.Int32)
    out = []
    for r in range_constexpr(rows):
        row = lds + r * ROW_WORDS
        bound = fx.Int32(fx.ptr_load(lds + (bounds_at + r)))
        q = [
            fx.Vector(fx.ptr_load(row + (i * 16 + (kt * 2 + g) * 4), result_type=v4))
            for kt in range(2)
        ]
        sh = (i // 16) * 8
        w0 = fx.Int32(fx.ptr_load(row + (Q_WORDS + g * 16 + i % 16)))
        w1 = fx.Int32(fx.ptr_load(row + (Q_WORDS + (2 + g) * 16 + i % 16)))
        qs = ((w0 >> sh) & 255) | (((w1 >> sh) & 255) << 8)
        wv = fx.Float32(
            fx.Int32(fx.ptr_load(row + (Q_WORDS + QS_WORDS + w_head))).bitcast(
                fx.Float32
            )
        )
        out.append((bound, q, qs, wv * fx.Float32(0.5)))
    return out


M32_SPLIT = 4  # heads before an item's second MFMA


def _epi32(rows, r, acc, part, q0, q1):
    """Heads [q0, q1) of a row's n-tile chain: relu as x + |x| against half the
    weight, the slot's weight a DPP broadcast."""
    w = rows[r][3]
    for qi in range_constexpr(q0, q1):
        x = fx.Float32(acc[qi])
        t = x + fx.Float32(fmath.absf(x))
        part = _dpp_mul(w, t, qi) if qi == 0 else _dpp_fmac(w, t, part, qi)
    return part


def _mf32(rows, it, kt, kv, kvs, acc):
    """Item ``it`` = (row, n-tile) row-major's MFMA of k-tile kt."""
    r, j = it // 2, it % 2
    _, q, qs, _w = rows[r]
    return mfma_scaled32(q[kt], kv[j * 2 + kt], acc, qs, kvs, FP4, FP4, kt, kt * 2 + j)


def _first32(rows, kv, kvs):
    zero = fx.Vector.filled(16, 0.0, fx.Float32)
    return _mf32(rows, 0, 1, kv, kvs, _mf32(rows, 0, 0, kv, kvs, zero))


@traced
def _step32(c, lead, rows, outs, kv, kvs, st, after_mfmas, acc0, nxt):
    """``_step`` on 32x32x64 MFMAs: items (row, n-tile) row-major, item 0's
    accumulator ``acc0`` done before; item k's two MFMAs around item k - 1's
    epilogue, the last item's around the next step's item 0 (``nxt()``: its
    keys and scales, the refill's; None past the walk's last step), whose
    accumulator is returned. A row done, its n-tiles' sums meet in one
    permlane32 swap (key L in lane L) and are stored."""
    a, lane = _stage_args(c), c["lane"]
    zero = fx.Vector.filled(16, 0.0, fx.Float32)
    R = len(rows)
    n_items = 2 * R
    key = st * ip.STEP + lane
    totals = [None] * R
    parts = [[None, None] for _ in range(R)]
    prev = acc0
    out = None
    for it in range_constexpr(1, n_items + 1):
        cur = None
        last = it == n_items
        if const_expr(last):
            nk = nxt()
        rocdl.sched_barrier(0)
        if const_expr(not last):
            first = _mf32(rows, it, 0, kv, kvs, zero)
        elif const_expr(nk is not None):
            first = _mf32(rows, 0, 0, nk[0], nk[1], zero)
        if const_expr(it == 1):
            rocdl.sched_barrier(0)
            after_mfmas()
        rocdl.sched_barrier(0)
        pr, pj = (it - 1) // 2, (it - 1) % 2
        p = _epi32(rows, pr, prev, None, 0, M32_SPLIT)
        rocdl.sched_barrier(0)
        if const_expr(not last):
            cur = _mf32(rows, it, 1, kv, kvs, first)
        elif const_expr(nk is not None):
            out = _mf32(rows, 0, 1, nk[0], nk[1], first)
        rocdl.sched_barrier(0)
        parts[pr][pj] = _epi32(rows, pr, prev, p, M32_SPLIT, 16)
        if const_expr(pj == 1):
            totals[pr] = _swap_add(32, parts[pr][0], parts[pr][1])
            bo.buffer_store(totals[pr], outs[pr], key, cache_modifier=CM_DEV)
        prev = cur
    if a["iprod"] != 0:
        _block_maxima(c, lead, rows, totals, key, st)
    return out


@traced
def _walk_lean1_lazy32(c, lead, trow, count, step_of, init, rows, outs, rows_n):
    acc0 = _first32(rows, init[:4], _kvs_kc3(init[4:6], init[6]))
    for j, state in range(0, fx.Int64(count - 1), 1, init=init + [acc0]):
        k = fx.Int32(j)
        raw_in = state[KC3_N]
        bufs, raws = [], []

        def refill(k=k, raw_in=raw_in, bufs=bufs, raws=raws):
            page = _lz_page(c, raw_in, step_of(k + 1))
            bufs.append(_keys_kc3(c, page, rows_n > 1))
            raws.append(_lz_raw(c, trow, step_of(k + 2)))

        def nxt(bufs=bufs):
            nb = bufs[0]
            return nb[:4], _kvs_kc3(nb[4:6], nb[6])

        mine = [state[e] for e in range(KC3_N)]
        kvs = _kvs_kc3(mine[4:6], mine[6])
        acc_next = _step32(
            c, lead, rows, outs, mine[:4], kvs, step_of(k), refill,
            state[KC3_N + 1], nxt,
        )  # fmt: skip
        carried = yield bufs[0] + raws + [acc_next]
    mine = [carried[e] for e in range(KC3_N)]
    kvs = _kvs_kc3(mine[4:6], mine[6])
    _step32(
        c, lead, rows, outs, mine[:4], kvs, step_of(count - 1), lambda: None,
        carried[KC3_N + 1], lambda: None,
    )  # fmt: skip


@traced
def _walk_lean1_lazy(c, lead, trow, count, step_of, init, rows, outs, rows_n):
    for j, state in range(0, fx.Int64(count - 1), 1, init=init):
        k = fx.Int32(j)
        raw_in = state[KC2_N]
        bufs, raws = [], []

        def refill(k=k, raw_in=raw_in, bufs=bufs, raws=raws):
            page = _lz_page(c, raw_in, step_of(k + 1))
            bufs.append(_lz_keys(c, page, rows_n > 1))
            raws.append(_lz_raw(c, trow, step_of(k + 2)))

        mine = [state[e] for e in range(KC2_N)]
        kvs = _kvs_kc2(mine[4:8], mine[8])
        _step(c, lead, rows, outs, mine[:4], kvs, step_of(k), refill)
        carried = yield bufs[0] + raws
    mine = [carried[e] for e in range(KC2_N)]
    kvs = _kvs_kc2(mine[4:8], mine[8])
    _step(c, lead, rows, outs, mine[:4], kvs, step_of(count - 1), lambda: None)


@traced
def _step(c, lead, rows, outs, kv, kvs, st, after_mfmas):
    """Step st's logits of every row (and block maxima on a candidate
    producer); ``after_mfmas`` once its keys are read."""
    if const_expr(c.get("wide_score", False)):
        score_step(c, lead, rows, outs, kv, kvs, st, after_mfmas)
        return
    a, lane = _stage_args(c), c["lane"]
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    per_tile = _tiles(c, rows, kv, kvs, zero, after_mfmas)
    # lane i holds key st x 64 + i (the contiguous tiles' layout)
    key = st * ip.STEP + lane
    totals = []
    for r in range_constexpr(len(rows)):
        p = [per_tile[nt][r] for nt in range(4)]
        lo = _swap_add(32, p[0], p[2])
        hi = _swap_add(32, p[1], p[3])
        totals.append(_swap_add(16, lo, hi))
        bo.buffer_store(totals[r], outs[r], key, cache_modifier=CM_DEV)
    if a["iprod"] != 0:
        _block_maxima(c, lead, rows, totals, key, st)


def _tiles(c, rows, kv, kvs, zero, after_mfmas):
    """The four key tiles' per-row sums by ``_term``, each tile's MFMAs
    interleaved with the previous tile's terms; the next step's keys issued
    right after the first tile's MFMAs (``after_mfmas``)."""
    R = len(rows)

    def mf(nt, r, mi):
        _, q, qs, _w = rows[r]
        return mfma_scaled(q[mi], kv[nt], zero, qs, kvs, FP4, FP4, mi, nt)

    # a tile's terms, the rows' chains alternated (each in mi, e order)
    order = [(r, mi, e) for mi in range(M_TILES) for e in range(4) for r in range(R)]
    per_tile = []
    pairs = [(r, mi) for r in range(R) for mi in range(M_TILES)]
    per = -(-len(order) // len(pairs))
    accs = [[mf(0, r, mi) for mi in range(M_TILES)] for r in range(R)]
    rocdl.sched_barrier(0)
    after_mfmas()
    rocdl.sched_barrier(0)
    for nt in range_constexpr(1, 5):
        prev = accs
        sums = [None] * R
        ti = 0
        if const_expr(nt < 4):
            accs = [[None] * M_TILES for _ in range(R)]
            for r2, mi2 in pairs:
                rocdl.sched_barrier(0)
                accs[r2][mi2] = mf(nt, r2, mi2)
                for _ in range_constexpr(per):
                    if const_expr(ti < len(order)):
                        r, mi, e = order[ti]
                        sums[r] = _term(c, rows[r], prev[r][mi][e], mi, e, sums[r])
                        ti += 1
            rocdl.sched_barrier(0)
        while ti < len(order):
            r, mi, e = order[ti]
            sums[r] = _term(c, rows[r], prev[r][mi][e], mi, e, sums[r])
            ti += 1
        per_tile.append(sums)
    return per_tile


@traced
def _block_maxima(c, lead, rows, totals, key, st):
    """Each row's best visible logit of each 8-key block of step st (NaN
    ignored, capped at the largest finite, a row's newest block +inf), on a
    candidate producer. Lane i holds key st x 64 + i: block st x 8 + i // 8
    is 8 adjacent lanes (a max over xor 1, 2, 4)."""
    a, lane = _stage_args(c), c["lane"]
    blk = st * (ip.STEP // PAGE) + lane // 8
    for r in range_constexpr(len(rows)):
        v = fx.Float32(fx.isnan(totals[r]).select(fx.Float32(NEG), totals[r]))
        v = fx.Float32((key < rows[r][0]).select(v, fx.Float32(NEG)))
        best = fx.min(butterfly(v, (1, 2, 4), fx.max), fx.Float32(FLT_MAX))
        blocks = ip.blocks(rows[r][0])
        best = fx.Float32((blk == blocks - 1).select(fx.Float32(float("inf")), best))
        if (lane % 8 == 0) & (blk < blocks):
            bo.buffer_store(
                best, rsrc(a["ibmax"]), (lead + r) * a["bstride"] + blk,
                cache_modifier=CM_DEV,
            )  # fmt: skip


@traced
def _walk(c, lead, trow, count, step_of, init, rows_n):
    """This wave's ``count`` steps ``step_of(k)`` of the piece's first
    ``rows_n`` rows, off the keys ``init`` holds in flight: a one-row walk
    (``_walk_l1``) or a multi-row one (``_walk_lean1_lazy``)."""
    a = _stage_args(c)
    rows = (
        _rows32(c, rows_n) if const_expr(_m32(c) and not _l1(c)) else _rows(c, rows_n)
    )
    # a row's window: its bound, so columns past it are dropped
    outs = [
        rsrc(
            a["ilog"] + fx.Int64(lead + r) * fx.Int64(a["lstride"]) * 4,
            rows[r][0] * fx.Int32(4),
        )
        for r in range(rows_n)
    ]
    if const_expr(_l1(c)):
        _walk_l1(c, lead, trow, count, step_of, init, rows, outs, rows_n)
        return
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    assert _depth(c) == 1 and c["index_mfma"]
    if const_expr(_m32(c)):
        _walk_lean1_lazy32(c, lead, trow, count, step_of, init, rows, outs, rows_n)
        return
    _walk_lean1_lazy(c, lead, trow, count, step_of, init, rows, outs, rows_n)


@traced
def stage_iscore4(c, lead, span, ch0, ch1, max_chunks, rows):
    """Chunks [ch0, ch1) of the ``span`` tokens from ``lead`` (a piece), each
    wave holding ``rows`` (a build constant: WALK_ROWS, or 1 for a REINDEX
    token); then one drain and the (token, chunk) flags.

    A piece of WALK_ROWS issues its first keys after the rows' barrier (before
    it, the younger wave of each SIMD pair waited 1.8 us to issue its own
    behind the older one's); a REINDEX token's go out before it."""
    wave = c["wave"]
    depth = _depth(c)
    s_lo = ch0 * (ip.CHUNK // ip.STEP)
    nt = rows > 1

    # a SIMD's two waves (w, w + WAVES / 2) split one stream of every
    # (WAVES / 2)-th step, the older taking OLDER_SHARE of it: issue goes to
    # the older wave first, and on equal shares it finished ~11% ahead
    pair, older = wave % (WAVES // 2), wave < WAVES // 2
    n_pair = ch1 * (ip.CHUNK // ip.STEP) - s_lo - pair
    n_pair = (n_pair > 0).select((n_pair + WAVES // 2 - 1) // (WAVES // 2), 0)
    split = n_pair * OLDER_SHARE // 100
    first = older.select(fx.Int32(0), split)

    def step_of(k):
        return s_lo + pair + (first + k) * (WAVES // 2)

    # the table row: a REINDEX token's own, a FULL piece's request's; a shared
    # REINDEX piece's last row's (``_scores_reindex_shared``)
    trow = lead
    if const_expr(rows > 1):  # noqa: SIM114
        trow = fx.max(ld_i32(_stage_args(c)["ibatch"], lead), 0)
    elif _stage_args(c)["ilift"] == 0:
        trow = fx.max(ld_i32(_stage_args(c)["ibatch"], lead), 0)
    else:
        trow = lead
    if const_expr(rows > 1 and c.get("piece_last_row", False)):
        trow = lead + span - 1
    if const_expr(rows > 1):
        raws = [_lz_raw(c, trow, step_of(fx.Int32(k))) for k in range(2)]
        _stage_rows(c, lead, span, rows_n=rows)
        _lds_barrier()
        init = _lz_keys(c, _lz_page(c, raws[0], step_of(fx.Int32(0))), nt) + [raws[1]]
    else:
        pages = [_l1_raw(c, trow, step_of(fx.Int32(k))) for k in range(2 * depth)]
        c = {**c, "l1_step_of": lambda k: step_of(fx.Int32(k))}
        init = _stage_rows(
            c, lead, span, lambda: _first_keys(c, pages, nt), rows_n=rows
        )
        _lds_barrier()
    lds = c["sel_lds"]["keys"]
    bounds = [fx.Int32(fx.ptr_load(lds + (BOUNDS_AT + r))) for r in range(rows)]
    # steps up to the rows' last scored chunk, from the bounds in LDS: the
    # first reads went out before them, on the chunks alone
    top = ip.score_chunks(bounds[0])
    for r in range_constexpr(1, rows):
        top = fx.max(top, ip.score_chunks(bounds[r]))
    rem = fx.min(ch1, top) * (ip.CHUNK // ip.STEP) - s_lo - pair
    steps = (rem > 0).select((rem + WAVES // 2 - 1) // (WAVES // 2), fx.Int32(0))
    count = older.select(fx.min(split, steps), fx.max(steps - split, 0))
    if count > 0:
        _walk(c, lead, trow, count, step_of, init, rows)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    _chunk_flags(c, lead, bounds, ch0, ch1, max_chunks, rows)


@traced
def _chunk_flags(c, lead, bounds, ch0, ch1, max_chunks, rows):
    """The (token, chunk) flags of a scored piece."""
    n = ch1 - ch0
    for r in range_constexpr(rows):
        for m in range(c["tid"], n, THREADS):
            # (a row past the span has bound 0: nothing written)
            if ip.chunk_written(bounds[r], ch0 + m):
                c["put"](c["isf"], (lead + r) * max_chunks + ch0 + m, 1)


@traced
def run_scores4(c, t0, n, bid, max_chunks):
    """The FP4 score stage over rows t0 .. t0 + n: this CTA's task, if any. A
    FULL layer's comes from the step's plan (``iplan``: (lead, span, ch0, ch1)
    a CTA, span 0 for none; laid out over the same rows); a REINDEX layer's
    from the CTA index alone (``plan.reindex_split``): the walk stops at
    a token's bound, read with the first keys."""
    a = _stage_args(c)
    one_row = {
        **c,
        "score_depth": c.get("single_row_depth", _depth(c)),
        "wide_score": c.get("wide_single_row_score", False),
    }
    _read_all(a.values())
    enter_stage("k2a.iscore")
    if const_expr(c.get("world", 1) > 1):
        _scores_tp(c, one_row, bid, max_chunks)
    else:
        _scores_local(c, one_row, t0, n, bid, max_chunks)


def _scores_local(c, one_row, t0, n, bid, max_chunks):
    if const_expr(c.get("reindex_share", False) and n >= ip.NARROW_WALK_ROWS):
        return _scores_local_shared(c, one_row, t0, n, bid, max_chunks)
    return _scores_local_rows(c, one_row, t0, n, bid, max_chunks)


def _scores_local_rows(c, one_row, t0, n, bid, max_chunks):
    if n > 64:
        return _scores_local_wide(c, one_row, t0, n, bid, max_chunks)
    return _scores_local_one(c, one_row, t0, n, bid, max_chunks)


@traced
def _scores_local_shared(c, one_row, t0, n, bid, max_chunks):
    """A REINDEX step whose candidate lists are each token's every visible
    block (fewer than TOPK_BLOCKS kept: the block top-k took them all,
    ascending) has, within a request, one candidate table its rows are
    prefixes of: the request's last row's. Such a step is scored as FULL is,
    WALK_ROWS rows a key load (``_scores_reindex_shared``); any other step the
    one-row walks. Decided on the device for the whole step: every CTA reads
    the same rows. Same columns, same per-row arithmetic: bit for bit."""
    a = _stage_args(c)
    # pieces of NARROW_WALK_ROWS (qlen 6) first, then of WALK_ROWS (qlen 8);
    # a qlen-6 step reads only the first check, as before
    narrow = (a["ilift"] != 0) & _shared_ok(c, t0, n, ip.NARROW_WALK_ROWS)
    if narrow:
        _scores_reindex_shared(c, t0, n, bid, max_chunks, ip.NARROW_WALK_ROWS)
    if ~narrow:
        wide = (a["ilift"] != 0) & _shared_ok(c, t0, n, ip.WALK_ROWS)
        if wide:
            _scores_reindex_shared(c, t0, n, bid, max_chunks, ip.WALK_ROWS)
        if ~wide:
            _scores_local_rows(c, one_row, t0, n, bid, max_chunks)


@traced
def _shared_ok(c, t0, n, w):
    """Can this REINDEX step's rows share their pieces' key loads? Rows
    t0 .. t0 + n in pieces of ``w``: one request a piece, every row's
    bound within its piece's last row's, and every row's candidates fewer than
    TOPK_BLOCKS (its block top-k kept every visible block, ascending: the
    tables of a piece are prefixes of its last's). Wave-uniform."""
    a = _stage_args(c)
    cand = c["args"]["icand"]
    lane = c["lane"]
    bad = fx.Int32(0)
    for tile in range_constexpr(-(-n // 64)):
        r = fx.min(lane + 64 * tile, n - 1)
        lead = (r // w) * w
        last = fx.min(lead + (w - 1), n - 1)
        b = ld_i32(a["ibatch"], t0 + r)
        bl = ld_i32(a["ibatch"], t0 + lead)
        bound = ld_i32(a["ibound"], t0 + r)
        blast = ld_i32(a["ibound"], t0 + last)
        tail = ld_i32(cand, (t0 + r) * ip.TOPK_BLOCKS + (ip.TOPK_BLOCKS - 1))
        ok = (b == bl) & (bound <= blast) & ((tail < 0) | (bound <= 0))
        bad = fx.max(bad, ok.select(fx.Int32(0), fx.Int32(1)))
    return uniform(wave_max(bad)) == 0


@traced
def _scores_reindex_shared(c, t0, n, bid, max_chunks, w):
    """Pieces of ``w`` rows, BLOCKS // pieces CTAs a piece: CTA (task) v
    scores part v % per of piece v // per in one stage call (each call costs a
    query poll, staging, first keys, drain and flags), a multi-row walk off
    the piece's last row's candidate table."""
    a = _stage_args(c)
    pieces = -(-n // w)
    assert pieces <= BLOCKS
    per = BLOCKS // pieces
    v = _xbid(bid)
    piece = v // per
    part = v % per
    if v < pieces * per:
        lead = piece * w
        span = fx.min(fx.Int32(w), n - lead)
        k = ip.score_chunks(ld_i32(a["ibound"], t0 + lead + span - 1))
        ch0 = part * k // per
        ch1 = (part + 1) * k // per
        if ch1 > ch0:
            stage_iscore4(
                {**c, "piece_last_row": True}, t0 + lead, span, ch0, ch1, max_chunks, w
            )


@traced
def _scores_local_wide(c, one_row, t0, n, bid, max_chunks):
    a = _stage_args(c)
    if a["ilift"] != 0:
        _scores_reindex_wide(c, one_row, t0, n, bid, max_chunks)
    else:
        _scores_full(c, one_row, bid, max_chunks)


@traced
def _scores_local_one(c, one_row, t0, n, bid, max_chunks):
    a = _stage_args(c)
    if a["ilift"] != 0:
        per = ip.reindex_split(n, BLOCKS, REINDEX_TASK_CHUNKS)
        if bid < n * per:
            ch0, ch1 = ip.reindex_chunks(bid % per, per)
            stage_iscore4(
                one_row, t0 + bid // per, fx.Int32(1), ch0, ch1, max_chunks, 1
            )
    else:
        _scores_full(c, one_row, bid, max_chunks)


def _xbid(bid):
    """The task index of CTA ``bid``, XCD-major (CTA b runs on XCD b % 8):
    adjacent tasks -- a row's or a piece's chunks -- share an XCD's L2."""
    return (bid % 8) * (BLOCKS // 8) + bid // 8


@traced
def _scores_reindex_wide(c, one_row, t0, n, bid, max_chunks):
    """REINDEX rows t0 .. t0 + n past one wave: each row's scored chunks laid
    end to end (lane l holds rows l, l + 64, ...; the tiles' scans carried),
    split evenly over the CTAs (at least REINDEX_TASK_CHUNKS a task); a CTA
    walks the rows its range [lo, hi) crosses, from the row holding lo."""
    a = _stage_args(c)
    lane = c["lane"]
    tiles = -(-n // 64)
    carry = fx.Int32(0)
    rs, starts, ends = [], [], []
    for tile in range_constexpr(tiles):
        r = lane + 64 * tile
        k = (r < n).select(
            ip.score_chunks(ld_i32(a["ibound"], t0 + fx.min(r, n - 1))), fx.Int32(0)
        )
        end = wave_incl_scan(k, lane) + carry
        rs.append(r)
        starts.append(end - k)
        ends.append(end)
        carry = uniform(read_lane_i32(end, 63))
    total = carry
    per = fx.max((total + BLOCKS - 1) // BLOCKS, fx.Int32(REINDEX_TASK_CHUNKS))
    lo = _xbid(bid) * per
    hi = fx.min(lo + per, total)
    row = fx.Int32(-1)
    at = fx.Int32(-1)
    for tile in range_constexpr(tiles):
        hit = (lo >= starts[tile]) & (lo < ends[tile])
        row = fx.max(row, uniform(wave_max(hit.select(rs[tile], fx.Int32(-1)))))
        at = fx.max(at, uniform(wave_max(hit.select(starts[tile], fx.Int32(-1)))))
    while lo < hi:
        k = ip.score_chunks(ld_i32(a["ibound"], t0 + row))
        ch1 = fx.min(hi - at, k)
        if ch1 > lo - at:
            stage_iscore4(one_row, t0 + row, fx.Int32(1), lo - at, ch1, max_chunks, 1)
        lo = at + ch1
        at = at + k
        row = row + 1


@traced
def _scores_tp(c, one_row, bid, max_chunks):
    if c["args"]["ilift"] != 0:
        _run_tp_reindex(one_row, bid, max_chunks)
    else:
        _scores_full(c, one_row, bid, max_chunks)


@traced
def _scores_full(c, one_row, bid, max_chunks):
    a = _stage_args(c)
    if const_expr(
        c.get("build_world", 1) == 1 and c.get("full_only", False) and c["S"] > BLOCKS
    ):
        # the rank-local FULL binary's two descriptors a CTA (plan rows
        # BLOCKS + bid and 2 BLOCKS + bid)
        for q in range(1, 3, 1):
            _score_task(
                c,
                one_row,
                _sload4(a["iplan"] + fx.Int64(bid + q * BLOCKS) * 16),
                max_chunks,
            )
    else:
        _score_task(c, one_row, _sload4(a["iplan"] + fx.Int64(bid) * 16), max_chunks)


@traced
def _score_task(c, one_row, task, max_chunks):
    if task[1] > 0:
        if const_expr(_single_row_full(c)):
            # qlen=1 pieces need one query's MFMAs, not five repeated
            # padding rows. Keep the multi-row walk for speculative rows.
            if task[1] == 1:
                stage_iscore4(
                    one_row, task[0], task[1], task[2], task[3], max_chunks, 1
                )
            else:
                _score_piece(c, task, max_chunks)
        else:
            _score_piece(c, task, max_chunks)


@traced
def _score_piece(c, task, max_chunks):
    """A multi-row piece: the narrow walk for up to NARROW_WALK_ROWS rows (a
    qlen-6 piece, its instructions as before), the WALK_ROWS walk past them."""
    if task[1] <= ip.NARROW_WALK_ROWS:
        stage_iscore4(
            c, task[0], task[1], task[2], task[3], max_chunks, ip.NARROW_WALK_ROWS
        )
    else:
        stage_iscore4(c, task[0], task[1], task[2], task[3], max_chunks, ip.WALK_ROWS)


@traced
def _run_tp_reindex(c, bid, max_chunks):
    bid = _xbid(bid)
    per = fx.max(BLOCKS // fx.max(c["ix_active_rows"], 1), 1)
    if const_expr("ix_active_tiles" in c):
        row = fx.Int32(-1)
        for tile in range_constexpr(len(c["ix_active_tiles"])):
            r, active, prefix = c["ix_active_tiles"][tile]
            hit = active & (prefix == bid // per)
            row = fx.max(row, uniform(wave_max(hit.select(r, fx.Int32(-1)))))
    else:
        hit = c["ix_active"] & (c["ix_active_prefix"] == bid // per)
        row = uniform(wave_max(hit.select(c["lane"], fx.Int32(-1))))
    if (row >= 0) & (bid < c["ix_active_rows"] * per):
        _mode, _owner, first, count = row_work(c, row)
        chunks = ip.chunks(count)
        ch0 = first // ip.CHUNK + (bid % per) * chunks // per
        ch1 = first // ip.CHUNK + (bid % per + 1) * chunks // per
        if ch1 > ch0:
            stage_iscore4(c, row, fx.Int32(1), ch0, ch1, max_chunks, 1)


# ---- from the former ``score_fp4_single_row`` module
# One-row FP4 scoring with all 32 heads in one MFMA matrix.


def query_row(c):
    lane, lds = c["lane"], c["sel_lds"]["keys"]
    head, group = lane % 32, lane // 32
    v4 = fx.Vector.make_type(4, fx.Int32)
    q, scale = [], fx.Int32(0)
    for step in range(2):
        kg = step * 2 + group
        q.append(fx.Vector(fx.ptr_load(lds + head * 16 + kg * 4, result_type=v4)))
        code = fx.Int32(fx.ptr_load(lds + Q_WORDS + kg * 16 + head % 16))
        scale = scale | (((code >> ((head // 16) * 8)) & 255) << (step * 8))
    weights = []
    for part in range(2):
        values = []
        for mi in range(2):
            first = group * 4 + part * 8 + mi * 16
            word = fx.Vector(
                fx.ptr_load(lds + Q_WORDS + QS_WORDS + first, result_type=v4)
            ).bitcast(fx.Float32)
            values.extend([word[e] * fx.Float32(0.5) for e in range(4)])
        weights.append(values)
    return [(fx.Int32(fx.ptr_load(lds + BOUNDS_AT)), q, scale, weights)]


def load_keys_raw(c, page, nt):
    """A step's key loads with the scale codes not yet extracted: [4 key
    vectors, 4 scale words, packed byte shifts] (``score_fp4._kvs_kc2``
    extracts them)."""
    a, lane = _stage_args(c), c["lane"]
    l, g = lane % 32, lane // 32
    page = fx.Int64(page)
    vaddr, saddr, shifts = [], [], fx.Int32(0)
    for tile in range(2):
        row = (l % 4) * 2 + tile
        for step in range(2):
            kg = step * 2 + g
            idx = tile * 2 + step
            if c["index_mfma"]:
                physical_row = (page % 8) * 8 + fx.Int64(row)
                vaddr.append(
                    a["plane"]
                    + (page // 8) * 4096
                    + fx.Int64(kg * 1024)
                    + physical_row * 16
                )
                saddr.append(
                    a["pscale"]
                    + (page // 8) * 256
                    + fx.Int64((kg % 2) * 128)
                    + (physical_row % 32) * 4
                )
                byte = fx.Int32(kg // 2 * 2) + fx.Int32(physical_row // 32)
            else:
                vaddr.append(
                    a["plane"]
                    + page * 512
                    + fx.Int64(kg * 32 + (row // 4) * 16 + (row % 4) * 128)
                )
                sb = a["pscale"] + page * 32 + fx.Int64(kg * 8 + row)
                saddr.append(sb & fx.Int64(-4))
                byte = fx.Int32(sb & fx.Int64(3))
            shifts = shifts | (byte << (idx * 8))
    if c["index_mfma"]:
        # a step's two scale words (tile 0 / 1: rows r, r + 1 of one 32-row
        # run, r even) are adjacent, and both K steps read the same word of a
        # tile: one 8-byte load instead of four (the same words)
        w2 = fx.Vector(global_load(saddr[0], 2))
        words = [fx.Int32(w2[0]), fx.Int32(w2[0]), fx.Int32(w2[1]), fx.Int32(w2[1])]
    else:
        words = [fx.Int32(global_load(x)) for x in saddr]
    values = [fx.Vector(global_load(x, 4, nt)) for x in vaddr]
    return values + words + [shifts]


def key_page_raw(c, trow, st):
    a, l = _stage_args(c), c["lane"] % 32
    shift = a["ishift"]
    blk = fx.min(st * (ip.STEP // ip.BLOCK_ROWS) + l // 4, (a["itab_len"] << shift) - 1)
    return ld_i32(a["itab"], trow * a["itab_stride"] + (blk >> shift))


def key_page_fin(c, raw, st):
    a, l = _stage_args(c), c["lane"] % 32
    shift = a["ishift"]
    blk = fx.min(st * (ip.STEP // ip.BLOCK_ROWS) + l // 4, (a["itab_len"] << shift) - 1)
    return (raw << shift) | (blk & ((fx.Int32(1) << shift) - 1))


@traced
def score_step(c, lead, rows, outs, kv, kvs, st, after_mfmas):
    a, lane = _stage_args(c), c["lane"]
    bound, query, qscale, weights = rows[0]
    totals = []
    for tile in range_constexpr(2):
        rocdl.s_setprio(1)
        acc = fx.Vector.filled(16, 0.0, fx.Float32)
        for step in range_constexpr(2):
            acc = fx.Vector(
                rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                    T.vec(16, T.f32),
                    [
                        query[step],
                        kv[tile * 2 + step],
                        acc,
                        FP4,
                        FP4,
                        step,
                        qscale,
                        tile * 2 + step,
                        kvs,
                    ],
                )
            )
        rocdl.s_setprio(0)
        if tile == 1:
            rocdl.sched_barrier(0)
            after_mfmas()
            rocdl.sched_barrier(0)
        partials = []
        for part in range_constexpr(2):
            total = None
            for mi in range_constexpr(2):
                for e in range_constexpr(4):
                    x = fx.Float32(acc[part * 4 + mi * 8 + e])
                    relu2 = x + fx.Float32(fmath.absf(x))
                    w = weights[part][mi * 4 + e]
                    total = (
                        relu2 * w
                        if total is None
                        else fx.Float32(fmath.fma(relu2, w, total))
                    )
            partials.append(total)
        totals.append(partials[0] + partials[1])
    total = _swap_add(32, totals[0], totals[1])
    key = st * ip.STEP + (lane % 32) * 2 + lane // 32
    bo.buffer_store(total, outs[0], key, cache_modifier=CM_DEV)
    if a["iprod"] != 0:
        best = fx.Float32(fx.isnan(total).select(fx.Float32(NEG), total))
        best = (key < bound).select(best, fx.Float32(NEG))
        best = fx.min(butterfly(best, (32, 1, 2), fx.max), fx.Float32(FLT_MAX))
        block = st * (ip.STEP // ip.BLOCK_ROWS) + (lane % 32) // 4
        blocks = ip.blocks(bound)
        best = (block == blocks - 1).select(fx.Float32(float("inf")), best)
        if (lane // 32 == 0) & (lane % 4 == 0) & (block < blocks):
            bo.buffer_store(
                best,
                rsrc(a["ibmax"]),
                lead * a["bstride"] + block,
                cache_modifier=CM_DEV,
            )
