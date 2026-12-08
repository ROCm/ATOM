# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A wide step's Top512 of one row by one CTA, streaming the row's logits.

Three radix passes over the row in global memory (the same 12 / 12 / 8-bit
digits, prefix and tie bookkeeping as ``topk_fast.lds_topk_fast``) find the
k-th key and how many of its ties win; a counting pass and a gathering pass
over contiguous per-thread ranges then place the winners in ascending index
order (the ties: the lowest indices) -- the tree's final list exactly.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from atom.mono.device.ops import (
    ld_dev,
    ld_i32,
    read_lane_i32,
    traced,
    wave_incl_scan,
)
from atom.mono.device.select import u32_lt
from atom.mono.dsa_indexer.standalone import plan as ip
from atom.mono.dsa_indexer.standalone.score import (
    _final,
    _hist_store,
    _publish_all,
    _selected_rows,
    _wait_chunks,
)
from atom.mono.dsa_indexer.standalone.topk import order_key
from atom.mono.dsa_indexer.standalone.topk_fast import lds_topk_fast
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES

QUAD = 4

# candidates the LDS select takes (16 a thread)
CAP = 8192
# quads a thread has in flight before it uses the first
UNROLL = 8


def _src(c, kind):
    """The values a ``kind`` selection ranks: the logits or the block maxima."""
    a = c["args"]
    return (a["ilog"], a["lstride"]) if kind == "sel" else (a["ibmax"], a["bstride"])


@traced
def _radix(c, kind, n, row_at, passes, prefix, mask, need, done):
    """``lds_topk_fast``'s passes ``passes`` (of its 12 / 12 / 8-bit digits) from
    the state (prefix, mask, need, done), each a stream over the row's live keys
    under the prefix so far: the state after, and the k-th's bin's count."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    hist, buf = c["sel_lds"]["hist"], c["sel_lds"]["buf"]
    src = _src(c, kind)[0]
    cnt = Int32(0)
    for pi in range_constexpr(len(passes)):
        p = passes[pi]
        bits, shift = ((12, 20), (12, 8), (8, 0))[p]
        bin_mask = (1 << bits) - 1
        bins = 1 << bits
        if ~done:
            for r in range_constexpr(-(-bins // THREADS)):
                if tid + r * THREADS < bins:
                    fx.ptr_store(Int32(0), hist + tid + r * THREADS)
            gpu.barrier()
            for i0 in range(tid * QUAD, n, THREADS * QUAD * UNROLL):
                # every quad's load out before the first is used
                vs = [
                    fx.Vector(
                        ld_dev(
                            src,
                            row_at + (fx.min(i0 + u * THREADS * QUAD, n - 1) & ~3),
                            QUAD,
                        )
                    )
                    for u in range(UNROLL)
                ]
                for u in range_constexpr(UNROLL):
                    i = i0 + u * THREADS * QUAD
                    for e in range_constexpr(QUAD):
                        kv = order_key(fx.Int32(vs[u][e]))
                        if (i + e < n) & ((kv & mask) == prefix):
                            fx.llvm.atomic_add(
                                hist + ((kv >> shift) & bin_mask),
                                Int32(1),
                                syncscope="workgroup",
                            )
            gpu.barrier()
            per_bin = max(1, bins // THREADS)
            counts = [
                (per_bin * tid + q < bins).select(
                    fx.ptr_load(hist + fx.max(bins - 1 - (per_bin * tid + q), 0)),
                    Int32(0),
                )
                for q in range(per_bin)
            ]
            mine = counts[0]
            for q in range_constexpr(1, per_bin):
                mine = mine + counts[q]
            incl = wave_incl_scan(mine, lane)
            if lane == 63:
                fx.ptr_store(incl, buf + wave)
            gpu.barrier()
            above = incl - mine
            for w in range_constexpr(WAVES - 1):
                above = above + (w < wave).select(fx.ptr_load(buf + w), Int32(0))
            for q in range_constexpr(per_bin):
                hit = (above < need) & (need <= above + counts[q])
                if hit:
                    fx.ptr_store(bins - 1 - (per_bin * tid + q), buf + WAVES + 1)
                    fx.ptr_store(need - above, buf + WAVES)
                    fx.ptr_store(counts[q], buf + WAVES + 2)
                above = above + counts[q]
            gpu.barrier()
            need = fx.ptr_load(buf + WAVES)
            prefix = prefix | (fx.ptr_load(buf + WAVES + 1) << shift)
            mask_here = bin_mask << shift
            mask = mask | Int32(
                mask_here - (1 << 32) if mask_here >= (1 << 31) else mask_here
            )
            cnt = fx.ptr_load(buf + WAVES + 2)
            done = cnt == need
            gpu.barrier()
    return prefix, mask, need, done, cnt


def _trip_loads(c, kind, n, row_at, j):
    """Trip j's GU quads a lane (``_gather_cand``'s layout; addresses
    clamped into the row, so a trip past it re-reads its last line)."""
    lane, wave = c["lane"], c["wave"]
    src = _src(c, kind)[0]
    sub = 64 * QUAD
    wblk = sub * GU
    w0 = j * (wblk * WAVES) + wave * wblk
    return [
        fx.Vector(
            ld_dev(src, row_at + (fx.min(w0 + u * sub + lane * QUAD, n - 1) & ~3), QUAD)
        )
        for u in range(GU)
    ]


@traced
def _gather_cand(c, kind, n, row_at, b1, first=None):
    """The row's keys whose top digit is >= ``b1`` (every winner, the k-th's bin
    included), ascending, into LDS: their fp32 bits at keys + p, their
    indices at keys + CAP + p. One coalesced pass, scanned as ``_gather``;
    the next trip's loads go out before a trip is scanned (``first``: trip
    0's, issued by the caller ahead of the sample)."""
    lane, wave = c["lane"], c["wave"]
    buf = c["sel_lds"]["buf"]
    keys = c["sel_lds"]["keys"]
    sub = 64 * QUAD
    wblk = sub * GU
    tile = wblk * WAVES
    trips = (n + tile - 1) // tile
    if first is None:
        first = _trip_loads(c, kind, n, row_at, fx.Int32(0))
    if const_expr(not GATHER_PF):
        first = []
    init = [Int32(0)] + list(first)
    for j, st in range(0, fx.Int64(trips), 1, init=init):
        before = st[0]
        vs = (
            [fx.Vector(st[1 + u]) for u in range(GU)]
            if const_expr(GATHER_PF)
            else _trip_loads(c, kind, n, row_at, fx.Int32(j))
        )
        nxt = (
            _trip_loads(c, kind, n, row_at, fx.Int32(j) + 1)
            if const_expr(GATHER_PF)
            else []
        )
        w0 = fx.Int32(j) * tile + wave * wblk
        sels, excls, runs = [], [], []
        run = Int32(0)
        for u in range_constexpr(GU):
            i_u = w0 + u * sub + lane * QUAD
            s_u = []
            m = Int32(0)
            for e in range_constexpr(QUAD):
                kv = order_key(fx.Int32(vs[u][e]))
                hit = (i_u + e < n) & (((kv >> 20) & 0xFFF) >= b1)
                s_u.append(hit)
                m = m + hit.select(1, 0)
            incl = wave_incl_scan(m, lane)
            sels.append(s_u)
            excls.append(incl - m)
            runs.append(run)
            run = run + read_lane_i32(incl, 63)
        gpu.barrier()
        if lane == 0:
            fx.ptr_store(run, buf + wave)
        gpu.barrier()
        base = before
        total = Int32(0)
        for w in range_constexpr(WAVES):
            cw = fx.ptr_load(buf + w)
            base = base + (w < wave).select(cw, Int32(0))
            total = total + cw
        for u in range_constexpr(GU):
            at = base + runs[u] + excls[u]
            for e in range_constexpr(QUAD):
                # (past CAP only counted: the caller falls back on an overflow)
                if sels[u][e] & (at < CAP):
                    fx.ptr_store(fx.Int32(vs[u][e]), keys + at)
                    fx.ptr_store(w0 + u * sub + lane * QUAD + e, keys + CAP + at)
                at = at + sels[u][e].select(1, 0)
        moved = yield [before + total] + nxt
    gpu.barrier()
    return moved[0] if isinstance(moved, (list, tuple)) else moved


# the sampled threshold: 32 contiguous keys of every 512 (1/16 of the lines);
# the bin kept is where the sample's count above reaches SAMPLE_MARGIN x k scaled
SAMPLE_RUN, SAMPLE_PERIOD, SAMPLE_MARGIN = 32, 512, 2.5
SAMPLE_UNROLL = 4
# the in-block burst (blocks a thread), the gather's next-trip prefetch, and its
# quads a lane a trip (4 with the prefetch: 8 spill the producer at 256 VGPRs)
SIB_BURST, GATHER_PF, GU = 4, 1, 4


@traced
def _sample_digit(c, kind, n, row_at, k):
    """A conservative top digit for the row's k-th key from a 1/16 sample: the
    highest bin whose sample count at or above it reaches SAMPLE_MARGIN x k x
    1/16 (0: every key, when the sample never does)."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    hist, buf = c["sel_lds"]["hist"], c["sel_lds"]["buf"]
    src = _src(c, kind)[0]
    bins = 4096
    for r in range_constexpr(bins // THREADS):
        fx.ptr_store(Int32(0), hist + tid + r * THREADS)
    if tid == 0:
        fx.ptr_store(Int32(0), buf + WAVES + 1)
    gpu.barrier()
    quads = SAMPLE_RUN // QUAD
    blocks = (n + SAMPLE_PERIOD - 1) // SAMPLE_PERIOD
    total_q = blocks * quads
    # SAMPLE_UNROLL quads a thread out before the first is counted
    for q0 in range(tid, total_q, THREADS * SAMPLE_UNROLL):
        qs = [q0 + u * THREADS for u in range(SAMPLE_UNROLL)]
        ii = [(q // quads) * SAMPLE_PERIOD + (q % quads) * QUAD for q in qs]
        vs = [
            fx.Vector(ld_dev(src, row_at + (fx.min(i, n - 1) & ~3), QUAD)) for i in ii
        ]
        for u in range_constexpr(SAMPLE_UNROLL):
            for e in range_constexpr(QUAD):
                if (qs[u] < total_q) & (ii[u] + e < n):
                    kv = order_key(fx.Int32(vs[u][e]))
                    fx.llvm.atomic_add(
                        hist + ((kv >> 20) & 0xFFF), Int32(1), syncscope="workgroup"
                    )
    gpu.barrier()
    need = Int32(int(SAMPLE_MARGIN * k * SAMPLE_RUN / SAMPLE_PERIOD))
    per_bin = bins // THREADS
    counts = [
        fx.ptr_load(hist + (bins - 1 - (per_bin * tid + q))) for q in range(per_bin)
    ]
    mine = counts[0]
    for q in range_constexpr(1, per_bin):
        mine = mine + counts[q]
    incl = wave_incl_scan(mine, lane)
    if lane == 63:
        fx.ptr_store(incl, buf + wave)
    gpu.barrier()
    above = incl - mine
    for w in range_constexpr(WAVES - 1):
        above = above + (w < wave).select(fx.ptr_load(buf + w), Int32(0))
    for q in range_constexpr(per_bin):
        if (above < need) & (need <= above + counts[q]):
            fx.ptr_store(bins - 1 - (per_bin * tid + q), buf + WAVES + 1)
        above = above + counts[q]
    gpu.barrier()
    d = fx.ptr_load(buf + WAVES + 1)
    gpu.barrier()
    return d


@traced
def _lds_select(c, kind, m):
    """Top-k of the ``m`` (<= CAP) gathered candidates by ``lds_topk_fast``
    (their order: ascending index, so its ties rule is the row's), the winners'
    row indices into the final slots."""
    tid = c["tid"]
    k = ip.KINDS[kind]
    keys, hist = c["sel_lds"]["keys"], c["sel_lds"]["hist"]
    fin = keys + 2 * CAP

    def load(q, i):
        return [fx.Int32(fx.ptr_load(keys + i + e)) for e in range(QUAD)]

    def emit(pos, d, i, rows, value_bits=None):
        if d is None:
            fx.ptr_store(Int32(-1), hist + pos)
        else:
            fx.ptr_store(i, hist + pos)

    # a small candidate set (the step's build world one) takes the 4-a-thread
    # select
    if const_expr(c.get("build_world", 1) == 1):
        small = m <= 4 * THREADS
        if small:
            lds_topk_fast(
                m,
                k,
                load,
                emit,
                c["sel_lds"],
                tid,
                4,
                emit_key=True,
                store_index=_hist_store(hist, k),
                final_flag=True,
            )
        if ~small:
            lds_topk_fast(
                m,
                k,
                load,
                emit,
                c["sel_lds"],
                tid,
                CAP // THREADS,
                emit_key=True,
                store_index=_hist_store(hist, k),
                final_flag=True,
            )
    else:
        lds_topk_fast(
            m,
            k,
            load,
            emit,
            c["sel_lds"],
            tid,
            CAP // THREADS,
            emit_key=True,
            store_index=_hist_store(hist, k),
            final_flag=True,
        )
    for r in range_constexpr(-(-k // THREADS)):
        pos = tid + r * THREADS
        if pos < k:
            ci = fx.ptr_load(hist + pos)
            fx.ptr_store(
                (ci >= 0).select(fx.ptr_load(keys + CAP + fx.max(ci, 0)), Int32(-1)),
                fin + pos,
            )
    gpu.barrier()


@traced
def _gather(c, kind, n, row_at, prefix, need):
    """The winners' indices, ascending, into the final slots: a key above
    ``prefix``, or equal to it among the first ``need`` such. One coalesced
    pass a tile, its (gt, eq) counts scanned and carried."""
    lane, wave = c["lane"], c["wave"]
    buf = c["sel_lds"]["buf"]
    out = c["sel_lds"]["keys"] + 2 * CAP
    src = _src(c, kind)[0]
    sub = 64 * QUAD  # a wave's coalesced sub-block: lane l its keys 4 l ..
    wblk = sub * UNROLL  # a wave's contiguous block in a tile
    tile = wblk * WAVES
    trips = (n + tile - 1) // tile
    zero2 = [Int32(0), Int32(0)]
    # one coalesced pass a tile; the keys stay in registers while the tile's
    # (gt, eq) counts are scanned: lanes within a sub-block, sub-blocks within
    # the wave, waves within the tile, tiles carried
    for j, st in range(0, fx.Int64(trips), 1, init=zero2):
        g_before, q_before = st[0], st[1]
        w0 = fx.Int32(j) * tile + wave * wblk
        vs = [
            fx.Vector(
                ld_dev(
                    src, row_at + (fx.min(w0 + u * sub + lane * QUAD, n - 1) & ~3), QUAD
                )
            )
            for u in range(UNROLL)
        ]
        gts, eqs, excls, g_runs, q_runs = [], [], [], [], []
        g_wave, q_wave = Int32(0), Int32(0)
        for u in range_constexpr(UNROLL):
            i_u = w0 + u * sub + lane * QUAD
            g_u, e_u = [], []
            g, q = Int32(0), Int32(0)
            for e in range_constexpr(QUAD):
                kv = order_key(fx.Int32(vs[u][e]))
                live = i_u + e < n
                gt = live & u32_lt(prefix, kv)
                eq = live & (kv == prefix)
                g_u.append(gt)
                e_u.append(eq)
                g = g + gt.select(1, 0)
                q = q + eq.select(1, 0)
            packed = g | (q << 16)
            incl = wave_incl_scan(packed, lane)
            total = read_lane_i32(incl, 63)
            gts.append(g_u)
            eqs.append(e_u)
            excls.append(incl - packed)
            g_runs.append(g_wave)
            q_runs.append(q_wave)
            g_wave = g_wave + (total & 0xFFFF)
            q_wave = q_wave + ((total >> 16) & 0xFFFF)
        gpu.barrier()
        if lane == 0:
            fx.ptr_store(g_wave, buf + wave)
            fx.ptr_store(q_wave, buf + WAVES + wave)
        gpu.barrier()
        g_base, q_base = g_before, q_before
        g_tile, q_tile = Int32(0), Int32(0)
        for w in range_constexpr(WAVES):
            gw = fx.ptr_load(buf + w)
            qw = fx.ptr_load(buf + WAVES + w)
            g_base = g_base + (w < wave).select(gw, Int32(0))
            q_base = q_base + (w < wave).select(qw, Int32(0))
            g_tile = g_tile + gw
            q_tile = q_tile + qw
        for u in range_constexpr(UNROLL):
            gb = g_base + g_runs[u] + (excls[u] & 0xFFFF)
            qb = q_base + q_runs[u] + ((excls[u] >> 16) & 0xFFFF)
            for e in range_constexpr(QUAD):
                wins = gts[u][e] | (eqs[u][e] & (qb < need))
                if wins:
                    fx.ptr_store(
                        w0 + u * sub + lane * QUAD + e, out + (gb + fx.min(qb, need))
                    )
                gb = gb + gts[u][e].select(1, 0)
                qb = qb + eqs[u][e].select(1, 0)
        # (a loop-carried yield: FlyDSL's rewriter keys the loop state on it)
        placed = yield [g_before + g_tile, q_before + q_tile]  # noqa: F841
    gpu.barrier()


@traced
def stage_sel_in_blocks(c, t, raw):
    """Row t's Top512 within the candidate blocks this CTA just picked for it
    (``stage_row_stream(..., "blk")``: ascending block ids in the final slots):
    every Top512 key lies in a kept block -- a block holding one scores at least
    the k-th, fewer than k blocks score above it, and both keep the lowest
    index first on ties -- so the selection is the whole row's (ROCm/ATOM#3838).
    The kept blocks' logits, side by side in LDS (the row's newest, partial
    block always kept and last), go through ``lds_topk_fast``; a winner's
    column is its block's id x 8 plus its place in the block."""
    tid = c["tid"]
    k = ip.TOPK
    keys, hist = c["sel_lds"]["keys"], c["sel_lds"]["hist"]
    blocks = keys + 2 * CAP
    a = c["args"]
    raw = fx.max(raw, 0)
    nb = ip.blocks(raw)
    m = fx.min(nb, ip.TOPK_BLOCKS)
    row_at = t * a["lstride"]
    if raw > k:
        # every block's loads out at once (a thread's blocks, then their logits)
        per = -(-ip.TOPK_BLOCKS // THREADS)
        for r0 in range_constexpr(0, per, SIB_BURST):
            bs = [tid + r * THREADS for r in range(r0, min(per, r0 + SIB_BURST))]
            cols = [fx.ptr_load(blocks + fx.min(b, m - 1)) * ip.BLOCK_ROWS for b in bs]
            los = [fx.Vector(ld_dev(a["ilog"], row_at + col, QUAD)) for col in cols]
            his = [
                fx.Vector(ld_dev(a["ilog"], row_at + col + QUAD, QUAD)) for col in cols
            ]
            for r in range_constexpr(len(bs)):
                b = bs[r]
                if b < m:
                    for e in range_constexpr(QUAD):
                        fx.ptr_store(fx.Int32(los[r][e]), keys + b * ip.BLOCK_ROWS + e)
                        fx.ptr_store(
                            fx.Int32(his[r][e]), keys + b * ip.BLOCK_ROWS + QUAD + e
                        )
        gpu.barrier()

        def load(q, i):
            return [fx.Int32(fx.ptr_load(keys + i + e)) for e in range(QUAD)]

        def emit(pos, d, i, rows, value_bits=None):
            if d is None:
                fx.ptr_store(Int32(-1), hist + pos)
            else:
                fx.ptr_store(i, hist + pos)

        # the last kept block is the row's newest: its columns past the bound last
        lds_topk_fast(
            m * ip.BLOCK_ROWS - (nb * ip.BLOCK_ROWS - raw),
            k,
            load,
            emit,
            c["sel_lds"],
            tid,
            ip.TOPK_BLOCKS * ip.BLOCK_ROWS // THREADS,
            emit_key=True,
            store_index=_hist_store(hist, k),
            final_flag=True,
        )
    for r in range_constexpr(-(-k // THREADS)):
        pos = tid + r * THREADS
        if pos < k:
            ci = fx.ptr_load(hist + pos)
            ident = (raw > k).select(
                (ci >= 0).select(
                    fx.ptr_load(blocks + fx.max(ci, 0) // ip.BLOCK_ROWS) * ip.BLOCK_ROWS
                    + fx.max(ci, 0) % ip.BLOCK_ROWS,
                    fx.Int32(-1),
                ),
                (pos < raw).select(pos, fx.Int32(-1)),
            )
            _final(c, "sel", t, pos, ident, _selected_rows(c, t, ident))
    gpu.barrier()
    _publish_all(c, "irdy", t)


@traced
def stage_row_stream(c, t, raw, max_chunks, kind="sel"):
    """Row t's ``kind`` selection (``raw`` its column bound): Top512 of its
    logits into the selection outputs and its IRDY, or Top2048 of its block
    maxima into the candidate blocks -- by this CTA alone."""
    tid = c["tid"]
    k = ip.KINDS[kind]
    # bits and indices of up to CAP candidates, then the final slots
    assert c["select_seg"] >= 2 * CAP + k, "row stream needs an 18K selection LDS"
    idx = c["sel_lds"]["keys"] + 2 * CAP
    raw = fx.max(raw, 0)
    n = ip.kind_bound(kind, raw)
    row_at = t * _src(c, kind)[1]
    _wait_chunks(c, t, max_chunks, fx.Int32(0), ip.score_chunks(raw), 2)
    if n > k:
        # one pass: the keys at or above a sampled top digit; exact whenever at
        # least k of them (the k-th, and every tie of it, then has that digit
        # or more) and no more than CAP
        first = _trip_loads(c, kind, n, row_at, fx.Int32(0))
        d_est = _sample_digit(c, kind, n, row_at, k)
        got = _gather_cand(c, kind, n, row_at, d_est, first)
        fast = (got >= k) & (got <= CAP)
        if fast:
            _lds_select(c, kind, got)
        if ~fast:
            prefix, mask, need, done, cnt = _radix(
                c,
                kind,
                n,
                row_at,
                (0,),
                Int32(0),
                Int32(0),
                Int32(k),
                fx.Boolean(False),
            )
            # every key in or above the k-th's top-digit bin: few enough for LDS?
            if (k - need) + cnt <= CAP:
                _gather_cand(c, kind, n, row_at, (prefix >> 20) & 0xFFF)
                _lds_select(c, kind, (k - need) + cnt)
            else:
                p2, _m2, need2, _d2, _c2 = _radix(
                    c, kind, n, row_at, (1, 2), prefix, mask, need, done
                )
                _gather(c, kind, n, row_at, p2, need2)
    for r in range_constexpr(-(-k // THREADS)):
        pos = tid + r * THREADS
        if pos < k:
            ident = (n > k).select(
                fx.ptr_load(idx + pos), (pos < n).select(pos, fx.Int32(-1))
            )
            if const_expr(kind == "sel"):
                _final(c, "sel", t, pos, ident, _selected_rows(c, t, ident))
            else:
                _final(c, "blk", t, pos, ident)
                # the final slots ``stage_sel_in_blocks`` reads the kept blocks
                # from: a row of at most k blocks keeps them all, which the
                # selection above never wrote there
                fx.ptr_store(ident, idx + pos)
    gpu.barrier()
    if const_expr(kind == "sel"):
        _publish_all(c, "irdy", t)


@traced
def _half_top(c, n, row_at):
    """The exact Top512 of the n (> 2 x 512) logits from ``row_at``: their
    columns relative to it in the final slots (keys + 2 CAP), ascending."""
    k = ip.TOPK
    first = _trip_loads(c, "sel", n, row_at, fx.Int32(0))
    d_est = _sample_digit(c, "sel", n, row_at, k)
    got = _gather_cand(c, "sel", n, row_at, d_est, first)
    fast = (got >= k) & (got <= CAP)
    if fast:
        _lds_select(c, "sel", got)
    if ~fast:
        prefix, mask, need, done, cnt = _radix(
            c, "sel", n, row_at, (0,), Int32(0), Int32(0), Int32(k), fx.Boolean(False)
        )
        if (k - need) + cnt <= CAP:
            _gather_cand(c, "sel", n, row_at, (prefix >> 20) & 0xFFF)
            _lds_select(c, "sel", (k - need) + cnt)
        else:
            p2, _m2, need2, _d2, _c2 = _radix(
                c, "sel", n, row_at, (1, 2), prefix, mask, need, done
            )
            _gather(c, "sel", n, row_at, p2, need2)


@traced
def _split_ok_body(c, t, raw, h, max_chunks):
    """Row t, half h (0: first, merges; 1: second, compacts and flags)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import rocdl

    from atom.mono.device.ops import rsrc

    tid = c["tid"]
    k = ip.TOPK
    a = c["args"]
    keys = c["sel_lds"]["keys"]
    fin = keys + 2 * CAP
    n = raw
    mid = (n // 2) & ~63
    _wait_chunks(c, t, max_chunks, fx.Int32(0), ip.score_chunks(raw), 2)
    s0 = (h == 1).select(mid, fx.Int32(0))
    nh = (h == 1).select(n - mid, mid)
    row0 = t * a["lstride"]
    _half_top(c, nh, row0 + s0)
    rel = fx.Int32(fx.ptr_load(fin + fx.min(tid, k - 1)))
    v = fx.Int32(ld_dev(a["ilog"], row0 + s0 + fx.max(rel, 0)))
    gpu.barrier()
    flag = (c["isf"], t * max_chunks + (max_chunks - 1), 1)
    if h == 1:
        if tid < k:
            bo.buffer_store(v, rsrc(a["ilog"]), row0 + s0 + tid, cache_modifier=16)
            bo.buffer_store(
                s0 + rel, rsrc(a["ilog"]), row0 + s0 + k + tid, cache_modifier=16
            )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["isf"], t * max_chunks + (max_chunks - 1), 1)
    if h == 0:
        if tid < k:
            fx.ptr_store(v, keys + tid)
            fx.ptr_store(rel, keys + CAP + tid)
        c["poll"]([flag])
        if tid < k:
            pv = fx.Int32(ld_dev(a["ilog"], row0 + mid + tid))
            pc = fx.Int32(ld_dev(a["ilog"], row0 + mid + k + tid))
            fx.ptr_store(pv, keys + k + tid)
            fx.ptr_store(pc, keys + CAP + k + tid)
        gpu.barrier()
        _lds_select(c, "sel", fx.Int32(2 * k))
        for r in range_constexpr(-(-k // THREADS)):
            pos = tid + r * THREADS
            if pos < k:
                ident = fx.ptr_load(fin + pos)
                _final(c, "sel", t, pos, ident, _selected_rows(c, t, ident))
        gpu.barrier()
        _publish_all(c, "irdy", t)


@traced
def stage_row_split(c, s, bid, max_chunks):
    """FULL rows of a step of <= BLOCKS / 2 rows, two CTAs a row (see the
    module's notes); a row the split cannot take: CTA 2t alone, as before."""
    k = ip.TOPK
    t = bid // 2
    h = bid % 2
    live = bid < 2 * s
    tt = fx.min(t, s - 1)
    raw = fx.max(ld_i32(c["args"]["ibound"], tt), 0)
    ok = (raw > 4 * k) & (ip.score_chunks(raw) < max_chunks)
    if live & ok:
        _split_ok_body(c, tt, raw, h, max_chunks)
    if live & ~ok & (h == 0):
        stage_row_stream(c, tt, raw, max_chunks)


@traced
def _part_body(c, t, raw, p, parts, max_chunks):
    """Part p of ``parts`` of row t (``stage_row_parts``): its exact Top512;
    part 0 waits for the others' and merges them."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import rocdl

    from atom.mono.device.ops import rsrc

    tid = c["tid"]
    k = ip.TOPK
    a = c["args"]
    keys = c["sel_lds"]["keys"]
    fin = keys + 2 * CAP
    n = raw
    _wait_chunks(c, t, max_chunks, fx.Int32(0), ip.score_chunks(raw), 2)
    s0 = ((n * p) // parts) & ~63
    s1 = (p == parts - 1).select(n, ((n * (p + 1)) // parts) & ~63)
    row0 = t * a["lstride"]
    _half_top(c, s1 - s0, row0 + s0)
    rel = fx.Int32(fx.ptr_load(fin + fx.min(tid, k - 1)))
    v = fx.Int32(ld_dev(a["ilog"], row0 + s0 + fx.max(rel, 0)))
    gpu.barrier()
    if p != 0:
        if tid < k:
            bo.buffer_store(v, rsrc(a["ilog"]), row0 + s0 + tid, cache_modifier=16)
            bo.buffer_store(
                s0 + rel, rsrc(a["ilog"]), row0 + s0 + k + tid, cache_modifier=16
            )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["isf"], t * max_chunks + (max_chunks - p), 1)
    if p == 0:
        if tid < k:
            fx.ptr_store(v, keys + tid)
            fx.ptr_store(rel, keys + CAP + tid)
        if tid < parts - 1:
            c["poll"]([(c["isf"], t * max_chunks + (max_chunks - 1 - tid), 1)])
        gpu.barrier()
        for q in range_constexpr(1, parts):
            sq = ((n * q) // parts) & ~63
            if tid < k:
                pv = fx.Int32(ld_dev(a["ilog"], row0 + sq + tid))
                pc = fx.Int32(ld_dev(a["ilog"], row0 + sq + k + tid))
                fx.ptr_store(pv, keys + q * k + tid)
                fx.ptr_store(pc, keys + CAP + q * k + tid)
        gpu.barrier()
        _lds_select(c, "sel", fx.Int32(parts * k))
        for r in range_constexpr(-(-k // THREADS)):
            pos = tid + r * THREADS
            if pos < k:
                ident = fx.ptr_load(fin + pos)
                _final(c, "sel", t, pos, ident, _selected_rows(c, t, ident))
        gpu.barrier()
        _publish_all(c, "irdy", t)


@traced
def stage_row_parts(c, s, bid, max_chunks):
    """FULL rows BLOCKS .. s - 1 of a step past BLOCKS rows (their first
    BLOCKS one CTA a row, ``stage_row_stream``): ``parts`` CTAs a row; a row
    the parts cannot take (short, or no spare flag slots): its part 0 alone."""
    k = ip.TOPK
    extra = s - BLOCKS
    assert 0 < extra <= BLOCKS // 2, (s, BLOCKS)
    parts = min(BLOCKS // extra, CAP // k)
    t = BLOCKS + bid // parts
    p = bid % parts
    live = bid < extra * parts
    tt = fx.min(t, s - 1)
    raw = fx.max(ld_i32(c["args"]["ibound"], tt), 0)
    ok = (raw > parts * (2 * k + 128)) & (ip.score_chunks(raw) + parts <= max_chunks)
    if live & ok:
        _part_body(c, tt, raw, p, parts, max_chunks)
    if live & ~ok & (p == 0):
        stage_row_stream(c, tt, raw, max_chunks)


@traced
def _row_part(c, s, t, p, parts, max_chunks):
    """Part p of ``parts`` of row t: ``_part_body``, or (a row the parts cannot
    take: short, or no spare flag slots) its part 0 streams it alone."""
    k = ip.TOPK
    tt = fx.min(t, s - 1)
    raw = fx.max(ld_i32(c["args"]["ibound"], tt), 0)
    ok = (raw > parts * (2 * k + 128)) & (ip.score_chunks(raw) + parts <= max_chunks)
    if ok:
        _part_body(c, tt, raw, p, parts, max_chunks)
    if ~ok & (p == 0):
        stage_row_stream(c, tt, raw, max_chunks)


@traced
def stage_row_multi(c, s, bid, max_chunks):
    """FULL rows of a step of <= BLOCKS / 2 rows over every CTA: rows below
    BLOCKS % s take BLOCKS // s + 1 parts, the rest BLOCKS // s (at most
    CAP / k a row)."""
    k = ip.TOPK
    cap = CAP // k
    base = min(BLOCKS // s, cap)
    extra = BLOCKS % s if base < cap else 0
    big = base + 1
    edge = extra * big
    if const_expr(extra > 0):  # noqa: SIM102 -- a build constant around a device test
        if bid < edge:
            _row_part(c, s, bid // big, bid % big, big, max_chunks)
    rest = bid - edge
    if (rest >= 0) & (extra + rest // base < s):
        _row_part(c, s, extra + rest // base, rest % base, base, max_chunks)


@traced
def _part_top(c, kind, n, row_at):
    """``_half_top`` for any kind: the exact top-k (``ip.KINDS[kind]``) of the n
    values from ``row_at``, their columns relative to it in the final slots."""
    k = ip.KINDS[kind]
    first = _trip_loads(c, kind, n, row_at, fx.Int32(0))
    d_est = _sample_digit(c, kind, n, row_at, k)
    got = _gather_cand(c, kind, n, row_at, d_est, first)
    fast = (got >= k) & (got <= CAP)
    if fast:
        _lds_select(c, kind, got)
    if ~fast:
        prefix, mask, need, done, cnt = _radix(
            c, kind, n, row_at, (0,), Int32(0), Int32(0), Int32(k), fx.Boolean(False)
        )
        if (k - need) + cnt <= CAP:
            _gather_cand(c, kind, n, row_at, (prefix >> 20) & 0xFFF)
            _lds_select(c, kind, (k - need) + cnt)
        else:
            p2, _m2, need2, _d2, _c2 = _radix(
                c, kind, n, row_at, (1, 2), prefix, mask, need, done
            )
            _gather(c, kind, n, row_at, p2, need2)


@traced
def _blk_part_body(c, t, raw, p, parts, max_chunks):
    """Part p of ``parts`` of producer row t: its range's Top2048 of the block
    maxima; parts past 0 leave (value, column) pairs over their own range's
    first 2 x 2048 maxima and flag; part 0 merges, writes the candidate blocks
    and selects the row's Top512 in them."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import rocdl

    from atom.mono.device.ops import rsrc

    tid = c["tid"]
    k = ip.KINDS["blk"]
    per = k // THREADS
    a = c["args"]
    keys = c["sel_lds"]["keys"]
    fin = keys + 2 * CAP
    n = ip.kind_bound("blk", raw)
    _wait_chunks(c, t, max_chunks, fx.Int32(0), ip.score_chunks(raw), 2)
    s0 = ((n * p) // parts) & ~63
    s1 = (p == parts - 1).select(n, ((n * (p + 1)) // parts) & ~63)
    row0 = t * a["bstride"]
    _part_top(c, "blk", s1 - s0, row0 + s0)
    rels = [fx.Int32(fx.ptr_load(fin + tid + r * THREADS)) for r in range(per)]
    vs = [fx.Int32(ld_dev(a["ibmax"], row0 + s0 + fx.max(rel, 0))) for rel in rels]
    gpu.barrier()
    if p != 0:
        for r in range_constexpr(per):
            i = tid + r * THREADS
            bo.buffer_store(vs[r], rsrc(a["ibmax"]), row0 + s0 + i, cache_modifier=16)
            bo.buffer_store(
                s0 + rels[r], rsrc(a["ibmax"]), row0 + s0 + k + i, cache_modifier=16
            )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["isf"], t * max_chunks + (max_chunks - p), 1)
    if p == 0:
        for r in range_constexpr(per):
            i = tid + r * THREADS
            fx.ptr_store(vs[r], keys + i)
            fx.ptr_store(rels[r], keys + CAP + i)
        if tid < parts - 1:
            c["poll"]([(c["isf"], t * max_chunks + (max_chunks - 1 - tid), 1)])
        gpu.barrier()
        for q in range_constexpr(1, parts):
            sq = ((n * q) // parts) & ~63
            for r in range_constexpr(per):
                i = tid + r * THREADS
                pv = fx.Int32(ld_dev(a["ibmax"], row0 + sq + i))
                pc = fx.Int32(ld_dev(a["ibmax"], row0 + sq + k + i))
                fx.ptr_store(pv, keys + q * k + i)
                fx.ptr_store(pc, keys + CAP + q * k + i)
        gpu.barrier()
        _lds_select(c, "blk", fx.Int32(parts * k))
        for r in range_constexpr(per):
            pos = tid + r * THREADS
            _final(c, "blk", t, pos, fx.ptr_load(fin + pos))
        gpu.barrier()
        stage_sel_in_blocks(c, t, raw)


@traced
def _prod_part(c, s, t, p, parts, max_chunks):
    """Part p of ``parts`` of producer row t, or (a row the parts cannot take)
    its part 0 alone: the one-CTA block stream, then the Top512 in blocks."""
    k = ip.KINDS["blk"]
    tt = fx.min(t, s - 1)
    raw = fx.max(ld_i32(c["args"]["ibound"], tt), 0)
    n = ip.kind_bound("blk", raw)
    ok = (n > parts * (2 * k + 128)) & (ip.score_chunks(raw) + parts <= max_chunks)
    if const_expr(parts > 1):
        if ok:
            _blk_part_body(c, tt, raw, p, parts, max_chunks)
        if ~ok & (p == 0):
            stage_row_stream(c, tt, raw, max_chunks, "blk")
            stage_sel_in_blocks(c, tt, raw)
    else:
        stage_row_stream(c, tt, raw, max_chunks, "blk")
        stage_sel_in_blocks(c, tt, raw)


@traced
def stage_prod_multi(c, s, bid, max_chunks):
    """A producer step of <= BLOCKS rows over every CTA: rows below BLOCKS % s
    take BLOCKS // s + 1 parts, the rest BLOCKS // s (at most CAP / 2048)."""
    cap = CAP // ip.KINDS["blk"]
    base = min(BLOCKS // s, cap)
    extra = BLOCKS % s if base < cap else 0
    big = base + 1
    edge = extra * big
    if const_expr(extra > 0):  # noqa: SIM102 -- a build constant around a device test
        if bid < edge:
            _prod_part(c, s, bid // big, bid % big, big, max_chunks)
    rest = bid - edge
    if (rest >= 0) & (extra + rest // base < s):
        _prod_part(c, s, extra + rest // base, rest % base, base, max_chunks)
