# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The 16 highest-scored blocks of every selector row, one wave a row (gfx1250; host side: ``../block_topk.py``).

aiter's ``topk_per_row_small_k`` gives a wave32 row a workgroup of 256 to 512 lanes, which meet at barriers. A
row of a few hundred to a few thousand scores fits one wave:

* it is read in windows of ``strips`` x 128 columns, lane l holding columns 128 s + 4 l to 128 s + 4 l + 3;
* a window's candidates are the keys at or above both a lower bound of its 16th largest lane maximum (16 lanes
  hold such a key, so the row's 16 best are among them) and the 16th key of the windows before it. They are
  compacted into LDS, 20 to 30 of them for usual scores, and each lane ranks two against all;
* more candidates than ``CAP`` (a sorted or a heavily tied row) are cut exactly: a bit search for the window's 16th
  key, then for the column from which the keys tied with it are taken.

Order: the fp32 score (-0 is 0; a NaN sorts by its bits), then the larger column. So a row's selection is one set,
whatever else the call holds. The first ``init`` and then the last ``local`` live columns come before any score.

``by_chunk`` takes the set aiter's ``topk_per_row_small_k`` takes instead. That one looks at the 16 best of 32 chunks,
chunk ``c`` the columns with ``col // 4 % 32 == c``, by their largest key; where more chunks tie at the 16th of those
than it has places left, the higher ones are out, with the keys they hold at the tie. A lane here reads one such chunk,
so its largest key says whether that happened to the row (about one row in 10,000), and the row is then selected again
without the lanes left out.

With ``emit`` the wave also writes its row of the sparse attention's block table, as ATOM's
``_emit_sparse_block_table_kernel`` does from the ids: the pages of the full blocks in rank order, then that of the
block the query itself is in (the only one it sees a part of), 0 for the rest, and the tokens they hold.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl._mlir.dialects import llvm as _llvm_ops
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

TOPK = 16
BLOCK_TOKENS = 128
MAX_REQUESTS = 32  # requests ``emit`` looks a row up among: one compare a lane
WAVE = 32
CAP = 2 * WAVE  # candidates a window ranks: two a lane
_RANK = 8  # candidates read at once while ranking
_INT_MIN = -(1 << 31)
# Keys of the forced columns: the two largest finite floats, above any score.
_KEY_INIT, _KEY_LOCAL = 0x7F7FFFFF, 0x7F7FFFFE
_BOUND_BITS = 16  # leading bits of the 16th lane maximum that bound the candidates
_COL_BITS = 16  # column ids the exact cut searches
#: Window sizes (x 128 columns): the narrowest that holds the row, else windows of the widest.
WINDOW_STRIPS = (2, 4, 6, 8, 10, 12)


def window_strips(width: int) -> int:
    return next((s for s in WINDOW_STRIPS if width <= s * 128), WINDOW_STRIPS[-1])


def _ballot(c):
    return fx.Int32(fx.rocdl.ballot(T.i32, c))


def _popcount(m):
    return fx.Int32(fx.math.ctpop(m))


def _below(m):
    """The set bits of a wave mask below this lane."""
    return fx.Int32(
        _rocdl_ops.mbcnt_lo(T.i32, fx.as_ir_value(m), fx.as_ir_value(fx.Int32(0)))
    )


def _one(c):
    return c.select(fx.Int32(1), fx.Int32(0))


def _broadcast(v, mask):
    """``v`` of the one lane in ``mask``, to the wave; 0 for an empty mask."""
    s = fx.Int32(0)
    for b in range(4):
        bit = _ballot((v & fx.Int32(1 << b)) != fx.Int32(0)) & mask
        s = s + (bit != fx.Int32(0)).select(fx.Int32(1 << b), fx.Int32(0))
    return s


def _here(v):
    """``v`` through an empty instruction: what is made of it is made behind this point. The column ids, made ahead
    of a window's keys, would hold a register a key all along."""
    return fx.Int32(
        _llvm_ops.inline_asm(T.i32, [v.ir_value()], "", "=v,0", has_side_effects=True)
    )


def _signed(bits):
    """The Python int32 of a 32-bit pattern."""
    return bits - (1 << 32) if bits >> 31 else bits


def make_block_topk(*, strips: int, has_init: bool, emit: bool):
    """Build the launch for windows of ``strips`` x 128 columns; ``has_init`` compiles the leading forced columns
    in, ``emit`` the block-table row. Returns a ``flyc.jit`` ``run``, one workgroup (= wave) a row.
    """
    ncols = strips * 4  # columns a lane holds of a window
    count_bits = ncols.bit_length()
    trash = (
        CAP + _RANK
    )  # a discard slot a lane follows the candidates and the ranking's pad
    kname = f"block_topk_k{TOPK}_w{strips * 128}{'_init' if has_init else ''}{'_emit' if emit else ''}"

    @flyc.kernel(name=kname, known_block_size=[WAVE, 1, 1])
    def block_topk(
        addr_score: fx.Int64,
        row_bytes: fx.Int64,
        width: fx.Int32,
        addr_len: fx.Int64,
        n_init: fx.Int32,
        n_local: fx.Int32,
        by_chunk: fx.Int32,
        addr_out: fx.Int64,
        out_bytes: fx.Int64,
        addr_start: fx.Int64,
        addr_prefix: fx.Int64,
        n_req: fx.Int32,
        n_query: fx.Int32,
        addr_table: fx.Int64,
        table_bytes: fx.Int64,
        page_mul: fx.Int32,
        n_heads: fx.Int32,
        addr_pages: fx.Int64,
        pages_bytes: fx.Int64,
        addr_ctx: fx.Int64,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        row = fx.Int64(fx.Int32(fx.block_idx.x))
        lds = fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.SharedAllocator(static=True).allocate(2 * (trash + WAVE) * 4)._ptr,
        )

        def put(i, col, key):
            fx.ptr_store(col, lds + i * fx.Int32(2))
            fx.ptr_store(key, lds + (i * fx.Int32(2) + fx.Int32(1)))

        def get(i):
            col = fx.Int32(lds[i * fx.Int32(2)])
            return col, fx.Int32(lds[i * fx.Int32(2) + fx.Int32(1)])

        def order(col, key):
            """(key, column) as one int64, compared signed."""
            low = fx.Int64(col) & fx.Int64(0xFFFFFFFF)
            return (fx.Int64(key) << fx.Int64(32)) | low

        def wave_sum(c):
            """The wave's sum of a count of at most ``ncols`` a lane."""
            s = fx.Int32(0)
            for b in range_constexpr(count_bits):
                bit = (c & fx.Int32(1 << b)) != fx.Int32(0)
                s = s + (_popcount(_ballot(bit)) << fx.Int32(b))
            return s

        rs_len = create_buffer_resource_from_addr(
            addr_len + row * fx.Int64(4), num_records_bytes=4
        )
        n_len = fx.Int32(
            buffer_load(rs_len, fx.Int32(0), vec_width=1, dtype=T.i32, is_scalar=True)
        )
        nlive = (n_len < width).select(n_len, width)
        nlive = (nlive > fx.Int32(0)).select(nlive, fx.Int32(0))
        local = (n_local < nlive).select(n_local, nlive)
        end = nlive - local  # the scored columns are [init, end)
        init = (n_init < end).select(n_init, end)
        # whole vectors: a load across the bound would lose columns inside it
        rs_score = create_buffer_resource_from_addr(
            addr_score + row * row_bytes,
            num_records_bytes=fx.Int64((width + fx.Int32(3)) & fx.Int32(-4))
            * fx.Int64(4),
        )
        rs_out = create_buffer_resource_from_addr(
            addr_out + row * out_bytes, num_records_bytes=TOPK * 4
        )

        # the forced columns are the first candidates
        nrun = local + init

        def put_forced():
            is_local = lane < local
            put(
                lane,
                is_local.select(
                    nlive - fx.Int32(1) - lane, init - fx.Int32(1) - (lane - local)
                ),
                is_local.select(fx.Int32(_KEY_LOCAL), fx.Int32(_KEY_INIT)),
            )

        if lane < nrun:
            put_forced()
        # whether the lane's chunk holds one of them: the local ones' vectors of four, then the leading ones'
        first = end >> fx.Int32(2)
        pinned = (local > fx.Int32(0)) & (
            ((lane - first) & fx.Int32(WAVE - 1))
            <= ((nlive - fx.Int32(1)) >> fx.Int32(2)) - first
        )
        if const_expr(has_init):
            pinned = pinned | (lane < ((init + fx.Int32(3)) >> fx.Int32(2)))
        prev16 = fx.Int32(_INT_MIN + 1)  # a dead column's key is INT_MIN
        base = fx.Int32(0)
        last = fx.Int32(0)
        best = fx.Int32(_INT_MIN)  # the lane's largest key of the row
        gone = fx.Int32(0)  # the lane's chunk is left out: in a row's second pass
        passes = fx.Int32(0)
        key16 = fx.Int32(0)
        while last == fx.Int32(0):
            packs = []
            for s in range_constexpr(strips):
                strip = base + fx.Int32(128 * s)
                packs.append(
                    Vec(
                        buffer_load(
                            rs_score,
                            strip + lane * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            mask=strip < nlive,
                        )
                    )
                )
            col0 = base + lane * fx.Int32(4)
            left = (gone == fx.Int32(0)).select(end - col0, fx.Int32(0))
            keys = []
            for s in range_constexpr(strips):
                for j in range_constexpr(4):
                    bits = fx.Int32(packs[s][j])
                    sign = bits >> fx.Int32(31)  # 0 or -1; the key is +- the magnitude
                    key = ((bits & fx.Int32(0x7FFFFFFF)) ^ sign) - sign
                    live = fx.Int32(128 * s + j) < left
                    if const_expr(has_init):
                        live = live & (col0 + fx.Int32(128 * s + j) >= init)
                    keys.append(live.select(key, fx.Int32(_INT_MIN)))
            top = keys[0]
            for i in range_constexpr(1, ncols):
                top = (keys[i] > top).select(keys[i], top)
            best = (top > best).select(top, best)

            # the leading bits of the 16th largest lane maximum, as an unsigned pattern
            bound = fx.Int32(0)
            for d in range_constexpr(_BOUND_BITS):
                t = bound | fx.Int32(_signed(1 << (31 - d)))
                n = _popcount(_ballot(top >= (t ^ fx.Int32(_INT_MIN))))
                bound = (n >= fx.Int32(TOPK)).select(t, bound)
            cut = bound ^ fx.Int32(_INT_MIN)
            cut = (cut > prev16).select(cut, prev16)
            cut_col = fx.Int32(0)
            kept = fx.Int32(0)
            for i in range_constexpr(ncols):
                kept = kept + _one(keys[i] >= cut)
            total = nrun + wave_sum(kept)
            if total > fx.Int32(CAP):
                # the window's exact 16th key ...
                at0 = _here(col0)
                pattern = fx.Int32(0)
                b = fx.Int32(31)
                while b >= fx.Int32(0):
                    t = pattern | (fx.Int32(1) << b)
                    c = fx.Int32(0)
                    for i in range_constexpr(ncols):
                        c = c + _one(keys[i] >= (t ^ fx.Int32(_INT_MIN)))
                    pattern = (wave_sum(c) >= fx.Int32(TOPK)).select(t, pattern)
                    b = b - fx.Int32(1)
                cut = pattern ^ fx.Int32(_INT_MIN)
                c = fx.Int32(0)
                for i in range_constexpr(ncols):
                    c = c + _one(keys[i] > cut)
                # ... and the first column taken among the keys equal to it
                need = fx.Int32(TOPK) - wave_sum(c)
                b = fx.Int32(_COL_BITS - 1)
                while b >= fx.Int32(0):
                    t = cut_col | (fx.Int32(1) << b)
                    c = fx.Int32(0)
                    for i in range_constexpr(ncols):
                        col = at0 + fx.Int32(128 * (i // 4) + i % 4)
                        c = c + _one((keys[i] == cut) & (col >= t))
                    cut_col = (wave_sum(c) >= need).select(t, cut_col)
                    b = b - fx.Int32(1)
                kept = fx.Int32(0)
                for i in range_constexpr(ncols):
                    col = at0 + fx.Int32(128 * (i // 4) + i % 4)
                    kept = kept + _one(
                        (keys[i] > cut) | ((keys[i] == cut) & (col >= cut_col))
                    )
                total = nrun + wave_sum(kept)

            # compaction: a lane's kept keys follow those of the lanes below it
            pos = nrun
            for b in range_constexpr(count_bits):
                bit = (kept & fx.Int32(1 << b)) != fx.Int32(0)
                pos = pos + (_below(_ballot(bit)) << fx.Int32(b))
            at0 = _here(col0)
            for i in range_constexpr(ncols):
                col = at0 + fx.Int32(128 * (i // 4) + i % 4)
                keep = (keys[i] > cut) | ((keys[i] == cut) & (col >= cut_col))
                put(keep.select(pos, fx.Int32(trash) + lane), col, keys[i])
                pos = pos + _one(keep)
            if lane < fx.Int32(_RANK):
                put(total + lane, fx.Int32(0), fx.Int32(_INT_MIN))
            fx.gpu.barrier()  # one wave: orders its LDS accesses, waits for nobody

            col_a, key_a = get(lane)
            col_b, key_b = get(lane + fx.Int32(WAVE))
            mine_a, mine_b = order(col_a, key_a), order(col_b, key_b)
            rank_a = fx.Int32(0)
            rank_b = fx.Int32(0)
            for g in range_constexpr(CAP // _RANK):
                if total > fx.Int32(_RANK * g):
                    others = []
                    for i in range_constexpr(_RANK):
                        others.append(get(fx.Int32(_RANK * g + i)))
                    for i in range_constexpr(_RANK):
                        o = order(others[i][0], others[i][1])
                        rank_a = rank_a + _one(o > mine_a)
                        rank_b = rank_b + _one(o > mine_b)
            wins_a = (lane < total) & (rank_a < fx.Int32(TOPK))
            wins_b = (lane + fx.Int32(WAVE) < total) & (rank_b < fx.Int32(TOPK))
            base = base + fx.Int32(strips * 128)
            again = fx.Int32(0)
            if (base >= nlive) & (passes < by_chunk):
                # Of the chunks that reach the row's 16th key, 16 or fewer: none of them was left out.
                last_a = wins_a & (rank_a == fx.Int32(TOPK - 1))
                last_b = wins_b & (rank_b == fx.Int32(TOPK - 1))
                at = _ballot(last_a | last_b)
                key16 = fx.Int32(
                    fx.rocdl.readlane(
                        T.i32,
                        last_a.select(key_a, key_b),
                        fx.Int32(fx.math.cttz(at)) & fx.Int32(WAVE - 1),
                    )
                )
                reach = _popcount(_ballot(pinned | (best >= key16)))
                again = _one((at != fx.Int32(0)) & (reach > fx.Int32(TOPK)))
            if again != fx.Int32(0):
                over = _popcount(_ballot(pinned | (best > key16)))
                level = (best == key16) & ~pinned
                gone = _one(level & (_below(_ballot(level)) >= fx.Int32(TOPK) - over))
                passes = fx.Int32(1)
                base = fx.Int32(0)
                best = fx.Int32(_INT_MIN)
                nrun = local + init
                prev16 = fx.Int32(_INT_MIN + 1)
                if lane < nrun:
                    put_forced()
            elif base >= nlive:
                buffer_store(col_a, rs_out, rank_a, mask=wins_a)
                buffer_store(col_b, rs_out, rank_b, mask=wins_b)
                pad = (lane >= total) & (lane < fx.Int32(TOPK))
                buffer_store(fx.Int32(-1), rs_out, lane, mask=pad)
                if const_expr(emit):
                    # the row's query, its request and the tokens the query may attend
                    head = fx.Int32(row) // n_query
                    query = fx.Int32(row) - head * n_query
                    rs_start = create_buffer_resource_from_addr(
                        addr_start, num_records_bytes=fx.Int64(n_req) * fx.Int64(4) + 4
                    )
                    ends = fx.Int32(
                        buffer_load(
                            rs_start, lane + fx.Int32(1), vec_width=1, dtype=T.i32
                        )
                    )
                    req = _popcount(_ballot((lane < n_req) & (ends <= query)))
                    if req < n_req:
                        rs_prefix = create_buffer_resource_from_addr(
                            addr_prefix, num_records_bytes=fx.Int64(n_req) * fx.Int64(4)
                        )
                        start = fx.Int32(
                            buffer_load(rs_start, req, vec_width=1, is_scalar=True)
                        )
                        prefix = fx.Int32(
                            buffer_load(rs_prefix, req, vec_width=1, is_scalar=True)
                        )
                        causal = prefix + query - start + fx.Int32(1)
                        causal = (causal > fx.Int32(0)).select(causal, fx.Int32(0))
                        # the query's own block goes last: its rank, 16 where not selected
                        own = nlive - fx.Int32(1)
                        own_a, own_b = wins_a & (col_a == own), wins_b & (col_b == own)
                        at_a, at_b = _ballot(own_a), _ballot(own_b)
                        rank_own = _broadcast(rank_a, at_a) + _broadcast(rank_b, at_b)
                        found = (at_a | at_b) != fx.Int32(0)
                        rank_own = found.select(rank_own, fx.Int32(TOPK))
                        chosen = (total < fx.Int32(TOPK)).select(total, fx.Int32(TOPK))
                        n_full = chosen - _one(found)
                        slot_a = own_a.select(n_full, rank_a - _one(rank_a > rank_own))
                        slot_b = own_b.select(n_full, rank_b - _one(rank_b > rank_own))
                        rs_table = create_buffer_resource_from_addr(
                            addr_table + fx.Int64(req) * table_bytes,
                            num_records_bytes=fx.Int64(width) * fx.Int64(4),
                        )
                        page_a = fx.Int32(
                            buffer_load(
                                rs_table, col_a, vec_width=1, dtype=T.i32, mask=wins_a
                            )
                        )
                        page_b = fx.Int32(
                            buffer_load(
                                rs_table, col_b, vec_width=1, dtype=T.i32, mask=wins_b
                            )
                        )
                        out_row = query * n_heads + head
                        rs_pages = create_buffer_resource_from_addr(
                            addr_pages + fx.Int64(out_row) * pages_bytes,
                            num_records_bytes=TOPK * 4,
                        )
                        buffer_store(
                            page_a * page_mul + head, rs_pages, slot_a, mask=wins_a
                        )
                        buffer_store(
                            page_b * page_mul + head, rs_pages, slot_b, mask=wins_b
                        )
                        rest = (lane >= chosen) & (lane < fx.Int32(TOPK))
                        buffer_store(fx.Int32(0), rs_pages, lane, mask=rest)
                        tokens = chosen * fx.Int32(BLOCK_TOKENS)
                        tokens = found.select(
                            n_full * fx.Int32(BLOCK_TOKENS)
                            + causal
                            - own * fx.Int32(BLOCK_TOKENS),
                            (tokens < causal).select(tokens, causal),
                        )
                        rs_ctx = create_buffer_resource_from_addr(
                            addr_ctx + fx.Int64(out_row) * fx.Int64(4),
                            num_records_bytes=4,
                        )
                        buffer_store(tokens, rs_ctx, lane, mask=lane == fx.Int32(0))
                last = fx.Int32(1)
            else:
                # the running 16, best first, lead the next window's candidates
                fx.gpu.barrier()
                if wins_a:
                    put(rank_a, col_a, key_a)
                if wins_b:
                    put(rank_b, col_b, key_b)
                fx.gpu.barrier()
                full = total >= fx.Int32(TOPK)
                nrun = full.select(fx.Int32(TOPK), total)
                key16 = fx.Int32(lds[fx.Int32(2 * TOPK - 1)])
                prev16 = full.select(key16, fx.Int32(_INT_MIN + 1))

    @flyc.jit
    def run(
        addr_score: fx.Int64,
        row_bytes: fx.Int64,
        width: fx.Int32,
        addr_len: fx.Int64,
        n_init: fx.Int32,
        n_local: fx.Int32,
        by_chunk: fx.Int32,
        addr_out: fx.Int64,
        out_bytes: fx.Int64,
        addr_start: fx.Int64,
        addr_prefix: fx.Int64,
        n_req: fx.Int32,
        n_query: fx.Int32,
        addr_table: fx.Int64,
        table_bytes: fx.Int64,
        page_mul: fx.Int32,
        n_heads: fx.Int32,
        addr_pages: fx.Int64,
        pages_bytes: fx.Int64,
        addr_ctx: fx.Int64,
        n_rows: fx.Int32,
        stream: fx.Stream,
    ):
        block_topk(
            addr_score,
            row_bytes,
            width,
            addr_len,
            n_init,
            n_local,
            by_chunk,
            addr_out,
            out_bytes,
            addr_start,
            addr_prefix,
            n_req,
            n_query,
            addr_table,
            table_bytes,
            page_mul,
            n_heads,
            addr_pages,
            pages_bytes,
            addr_ctx,
        ).launch(grid=(n_rows, 1, 1), block=[WAVE, 1, 1], stream=stream)

    return run
