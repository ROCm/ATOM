# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A CTA's exact top-k of up to ``LDS_KEYS`` fp32 values, the answer of aiter's
``top_k_per_row_decode(stable=True)``: ranked by the fp32 bits' u32 order key
(-0 below +0, negative NaN below -inf, positive NaN above +inf), ties to the lowest index, emitted ascending by
index, -1 padded. P0.7 pinned the key and the tie rule against aiter;
``lds_topk_timing.py CHECK=1`` (skill mono-indexer) pins this routine against
that rule on ties, +-0, NaN and +-inf at every edge n.

Thread i holds ``per_thread`` consecutive indices from i x per_thread, as
keys in LDS, so thread order is index order and one block scan places the
winners. Four 8-bit radix passes find the k-th key; integer counts, so the
answer does not depend on arrival order.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from atom.mono.device.ops import (
    block_excl_scan,
    popcount,
    traced,
    uniform,
    wave_incl_scan,
)
from atom.mono.device.select import INT_MIN, u32_lt
from atom.mono.dsa_indexer.v4.lanes import wave_max
from atom.mono.plan.execution import THREADS, WAVES

PER_THREAD = 64  # the largest a CTA's LDS takes alone: 32768 keys
LDS_KEYS = THREADS * PER_THREAD


def order_key(bits):
    """u32 order key of fp32 bits, held in an Int32."""
    return (bits < 0).select(~bits, bits | INT_MIN)


def key_bits(key):
    """The fp32 bits ``order_key`` came from."""
    return (key < 0).select(key ^ INT_MIN, ~key)


# a histogram: 256 bins, then a dummy bin a lane: a key outside the pass's
# prefix counts there, so the adds need no branch and no two lanes share one
HIST_WORDS = 256 + 64


def lds_words(per_thread: int = PER_THREAD, fast_hist=False) -> dict[str, int]:
    """The LDS the routine needs, in 32-bit words."""
    return {
        "keys": THREADS * per_thread,
        "hist": 4096 if fast_hist else 3 * HIST_WORDS,
        "buf": WAVES + 3 if fast_hist else WAVES,
    }


def _no_extra():
    return None


@traced
def _legacy_lds_topk(
    n, k, load, emit, lds, tid, per_thread=PER_THREAD, after_keys=None
):
    """Top ``k`` of ``n`` <= THREADS x per_thread values, given a quad at a
    time: ``load(q, i)`` -> the 4 values (fp32 bits as Int32) at indices i ..
    i + 3, for i = per_thread tid + 4 q clamped to the quad holding index n - 1
    (values past n are read but never counted) -> ``emit(pos, d, i, extra)`` by
    the thread holding each winner (index i = per_thread tid + d), pos its
    place ascending, and ``emit(pos, None, -1, extra)`` for pos in [min(n, k),
    k). The keys stay in ``lds["keys"]`` (``key_bits`` of one is its value).
    Barriers included; every thread of the CTA calls it. ``extra`` is what
    ``after_keys()`` returns (None without it), called once the keys are in,
    before the passes: loads it issues overlap the passes without holding up
    the keys' own (the load counter is in order)."""
    lane, wave = tid % 64, tid // 64
    keys, hist, buf = lds["keys"], lds["hist"], lds["buf"]
    base = tid * per_thread
    # quads past the last value's re-read it: in the row, never counted
    last = fx.max(n - 1, 0) & ~3
    kv = []
    for q in range_constexpr(per_thread // 4):
        quad = load(q, fx.min(base + 4 * q, last))
        for e in range_constexpr(4):
            kv.append(order_key(quad[e]))
            fx.ptr_store(kv[-1], keys + (base + 4 * q + e))
    for r in range_constexpr((2 * HIST_WORDS + THREADS - 1) // THREADS):
        if tid + THREADS * r < 2 * HIST_WORDS:  # histograms 0 and 1
            fx.ptr_store(Int32(0), hist + (tid + THREADS * r))
    gpu.barrier()
    extra = (after_keys or _no_extra)()
    prefix = Int32(0)
    mask = Int32(0)
    need = Int32(k)
    n = fx.max(n, 0)
    # n <= k takes every key: no k-th to find
    if n > k:
        # three histograms in rotation: pass p counts into p % 3 and clears
        # (p + 2) % 3, which every wave finished reading before this pass's barrier
        for p in range_constexpr(4):
            shift = 24 - 8 * p
            h = hist + (p % 3) * HIST_WORDS
            dummy = 256 + lane
            if const_expr(p == 0):
                # a thread's keys are consecutive and logits share their top byte:
                # a run of one bin goes in as one add at its end (the others add 0
                # to the lane's own dummy bin), not an add a key on one hot bin
                run_bin, run = Int32(dummy), Int32(0)
                for d in range_constexpr(per_thread):
                    bin_ = (base + d < n).select((kv[d] >> shift) & 255, dummy)
                    same = bin_ == run_bin
                    fx.llvm.atomic_add(
                        h + same.select(dummy, run_bin), same.select(0, run),
                        syncscope="workgroup",
                    )  # fmt: skip
                    run = same.select(run + 1, 1)
                    run_bin = bin_
                fx.llvm.atomic_add(h + run_bin, run, syncscope="workgroup")
            else:
                for d in range_constexpr(per_thread):
                    key = kv[d]
                    counted = (base + d < n) & ((key & mask) == prefix)
                    bin_ = counted.select((key >> shift) & 255, dummy)
                    fx.llvm.atomic_add(h + bin_, Int32(1), syncscope="workgroup")
            gpu.barrier()
            if (p + 2 < 4) & (tid < HIST_WORDS):
                fx.ptr_store(Int32(0), hist + ((p + 2) % 3) * HIST_WORDS + tid)
            # lane l: bins 255 - 4 l - q, highest first
            cs = [fx.ptr_load(h + (255 - 4 * lane - q)) for q in range(4)]
            s4 = cs[0] + cs[1] + cs[2] + cs[3]
            before = wave_incl_scan(s4, lane) - s4
            found = Int32(-1)
            for q in range_constexpr(4):
                hit = (before < need) & (need <= before + cs[q])
                found = hit.select(
                    ((255 - 4 * lane - q) << 16) | (need - before), found
                )
                before = before + cs[q]
            found = wave_max(found)
            prefix = prefix | (((found >> 16) & 255) << shift)
            mask = mask | Int32(
                (255 << shift) - (1 << 32) if shift == 24 else 255 << shift
            )
            need = found & 0xFFFF
    take_all = n <= k
    # winners: keys above the k-th, then its ties lowest index first; one scan of
    # (above, ties) packed in 16-bit halves gives both prefixes
    gts = [(base + d < n) & u32_lt(prefix, kv[d]) for d in range(per_thread)]
    eqs = [(base + d < n) & (kv[d] == prefix) for d in range(per_thread)]
    above, ties = Int32(0), Int32(0)
    for d in range_constexpr(per_thread):
        above = above + gts[d].select(1, 0)
        ties = ties + eqs[d].select(1, 0)
    packed, _ = block_excl_scan(above | (ties << 16), lane, wave, buf)
    ab = packed & 0xFFFF
    tb = packed >> 16
    for d in range_constexpr(per_thread):
        i = base + d
        gt, tie = gts[d], eqs[d]
        win = (i < n) & (take_all | gt | (tie & (tb < need)))
        at = take_all.select(i, ab + fx.min(tb, need))
        if win:
            emit(at, d, i, extra)
        ab = ab + gt.select(1, 0)
        tb = tb + tie.select(1, 0)
    n_out = fx.min(n, k)
    for r in range_constexpr((k + THREADS - 1) // THREADS):
        pos = tid + THREADS * r
        if (pos >= n_out) & (pos < k):
            emit(pos, None, Int32(-1), extra)
    gpu.barrier()


def lds_topk(
    n,
    k,
    load,
    emit,
    lds,
    tid,
    per_thread=PER_THREAD,
    after_keys=None,
    fast_hist=False,
    emit_key=False,
    store_index=None,
    need_bits=False,
    final_flag=True,
):
    if fast_hist:
        return lds_topk_fast(
            n,
            k,
            load,
            emit,
            lds,
            tid,
            per_thread,
            after_keys,
            emit_key,
            store_index=store_index,
            need_bits=need_bits,
            final_flag=final_flag,
        )
    assert store_index is None, "the sparse emit needs the fast selection"
    return _legacy_lds_topk(n, k, load, emit, lds, tid, per_thread, after_keys)


# ---- from the former ``topk_fast`` module
# Local three-digit radix selection, keeping stable ascending index output.

# bits a mask word holds in the sparse emit: below the sign bit, so the
# lowest-bit arithmetic never overflows a signed word
MASK_BITS = 31


def key_offset(i):
    """Spread consecutive per-thread key groups across LDS banks."""
    return i ^ ((i >> 5) & 31)


@traced
def _sparse_emit(
    kv,
    base,
    n,
    prefix,
    need,
    per_thread,
    lane,
    wave,
    buf,
    store_index,
    keys=None,
    need_bits=False,
    final_flag=True,
):
    """The winners' index-ordered positions, as the dense emit places them, from
    per-thread masks: a thread's winners take consecutive positions from its
    exclusive scan, so only its set bits are visited (about one a thread for
    Top512 of 16K) instead of every key. ``store_index(pos, i, bits, final)``
    per winner; ``need_bits``: its value bits, from the keys kept in LDS."""
    words = -(-per_thread // MASK_BITS)
    gts = [Int32(0)] * words
    eqs = [Int32(0)] * words
    for d in range_constexpr(per_thread):
        live = base + d < n
        w, bit = d // MASK_BITS, Int32(1 << (d % MASK_BITS))
        gts[w] = gts[w] | (live & u32_lt(prefix, kv[d])).select(bit, Int32(0))
        eqs[w] = eqs[w] | (live & (kv[d] == prefix)).select(bit, Int32(0))
    above, ties = Int32(0), Int32(0)
    for w in range_constexpr(words):
        above = above + popcount(gts[w])
        ties = ties + popcount(eqs[w])
    packed, _ = block_excl_scan(above | (ties << 16), lane, wave, buf)
    ab, tb = packed & 0xFFFF, (packed >> 16) & 0xFFFF
    # this thread's ties taken: its first ones, while the k-th's need lasts
    take = fx.max(fx.min(need - tb, ties), Int32(0))
    pos0 = ab + fx.min(tb, need)
    unions = [gts[w] | eqs[w] for w in range(words)]
    count = Int32(0)
    for w in range_constexpr(words):
        count = count + popcount(unions[w])
    trips = uniform(wave_max(count))
    init = unions + [pos0, Int32(0)]
    for _j, st in range(0, fx.Int64(trips), 1, init=init):
        masks = [st[w] for w in range(words)]
        at, seen = st[words], st[words + 1]
        # the lowest word with a bit left, and its lowest bit
        word = Int32(words)
        cur = Int32(0)
        for w in range_constexpr(words - 1, -1, -1):
            here = masks[w] != 0
            word = here.select(Int32(w), word)
            cur = here.select(masks[w], cur)
        low = cur & (Int32(0) - cur)
        d = word * MASK_BITS + popcount(low - 1)
        is_tie = Int32(0)
        for w in range_constexpr(words):
            is_tie = is_tie | (word == w).select(eqs[w] & low, Int32(0))
        has = cur != 0
        tie = is_tie != 0
        wins = has & (~tie | (seen < take))
        if wins:
            bits = (
                key_bits(fx.ptr_load(keys + key_offset(base + d)))
                if need_bits
                else Int32(0)
            )
            store_index(at, base + d, bits, final_flag)
        nxt = [
            (word == w).select(masks[w] & (masks[w] - 1), masks[w])
            for w in range(words)
        ]
        res = yield nxt + [wins.select(at + 1, at), (has & tie).select(seen + 1, seen)]
    _ = res


@traced
def lds_topk_fast(
    n,
    k,
    load,
    emit,
    lds,
    tid,
    per_thread,
    after_keys=None,
    emit_key=False,
    store_index=None,
    need_bits=False,
    final_flag=True,
):
    lane, wave = tid % 64, tid // 64
    keys, hist, buf = lds["keys"], lds["hist"], lds["buf"]
    base = tid * per_thread
    last_quad = fx.max(n - 1, 0) & ~3
    # the sparse emit of a list that may go on up the tree reads its winners'
    # values back from LDS
    keep_keys = store_index is not None and need_bits
    kv = []
    for q in range_constexpr(per_thread // 4):
        quad = load(q, fx.min(base + 4 * q, last_quad))
        for e in range_constexpr(4):
            kv.append(order_key(quad[e]))
            if const_expr(not emit_key or keep_keys):
                fx.ptr_store(kv[-1], keys + key_offset(base + 4 * q + e))
    if tid == 0:
        fx.ptr_store(Int32(k), buf + WAVES)
    gpu.barrier()
    extra = None if after_keys is None else after_keys()
    prefix, mask, need = Int32(0), Int32(0), Int32(k)
    done = fx.Boolean(False)
    n = fx.max(n, 0)
    if n > k:
        for p in range_constexpr(3):
            bits, shift = ((12, 20), (12, 8), (8, 0))[p]
            bin_mask = (1 << bits) - 1
            bins = 1 << bits
            if ~done:
                for r in range_constexpr(-(-bins // THREADS)):
                    if tid + r * THREADS < bins:
                        fx.ptr_store(Int32(0), hist + tid + r * THREADS)
                gpu.barrier()
                if const_expr(p == 0):
                    run = Int32(0)
                    for d in range_constexpr(per_thread):
                        digit = (kv[d] >> shift) & bin_mask
                        live = base + d < n
                        run = run + live.select(1, 0)
                        end_run = live
                        if const_expr(d + 1 < per_thread):
                            end_run = end_run & (
                                (base + d + 1 >= n)
                                | (((kv[d + 1] >> shift) & bin_mask) != digit)
                            )
                        if end_run:
                            fx.llvm.atomic_add(hist + digit, run, syncscope="workgroup")
                        run = end_run.select(0, run)
                else:
                    for d in range_constexpr(per_thread):
                        if (base + d < n) & ((kv[d] & mask) == prefix):
                            fx.llvm.atomic_add(
                                hist + ((kv[d] >> shift) & bin_mask),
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
                done = fx.ptr_load(buf + WAVES + 2) == need
    if n <= k:
        # Every live value wins in index order; no cross-wave scan is needed.
        for d in range_constexpr(per_thread):
            i = base + d
            if i < n:
                if const_expr(emit_key):
                    emit(i, d, i, extra, key_bits(kv[d]))
                else:
                    emit(i, d, i, extra)
    else:
        _emit_winners(
            kv,
            base,
            n,
            prefix,
            need,
            per_thread,
            lane,
            wave,
            buf,
            store_index,
            emit,
            extra,
            emit_key,
            keys,
            keep_keys,
            final_flag,
        )
    n_out = fx.min(n, k)
    for r in range_constexpr((k + THREADS - 1) // THREADS):
        pos = tid + THREADS * r
        if (pos >= n_out) & (pos < k):
            emit(pos, None, Int32(-1), extra)
    gpu.barrier()


@traced
def _emit_winners(
    kv,
    base,
    n,
    prefix,
    need,
    per_thread,
    lane,
    wave,
    buf,
    store_index,
    emit,
    extra,
    emit_key,
    keys=None,
    need_bits=False,
    final_flag=True,
):
    if const_expr(store_index is not None):
        _sparse_emit(
            kv,
            base,
            n,
            prefix,
            need,
            per_thread,
            lane,
            wave,
            buf,
            store_index,
            keys,
            need_bits,
            final_flag,
        )
    else:
        above_count, ties = Int32(0), Int32(0)
        for d in range_constexpr(per_thread):
            above_count = above_count + ((base + d < n) & u32_lt(prefix, kv[d])).select(
                1, 0
            )
            ties = ties + ((base + d < n) & (kv[d] == prefix)).select(1, 0)
        packed, _ = block_excl_scan(above_count | (ties << 16), lane, wave, buf)
        ab, tb = packed & 0xFFFF, (packed >> 16) & 0xFFFF
        for d in range_constexpr(per_thread):
            i = base + d
            gt = (i < n) & u32_lt(prefix, kv[d])
            tie = (i < n) & (kv[d] == prefix)
            if (i < n) & (gt | (tie & (tb < need))):
                at = ab + fx.min(tb, need)
                if const_expr(emit_key):
                    emit(at, d, i, extra, key_bits(kv[d]))
                else:
                    emit(at, d, i, extra)
            ab = ab + gt.select(1, 0)
            tb = tb + tie.select(1, 0)


@traced
def lds_topk_fast_pair(ns, k, loads, ldss, tid, per_thread, store_indexes):
    """``lds_topk_fast`` of two final lists at once, each over every thread with
    its own LDS ``hist`` / ``buf`` (``ldss``), the winners' indices placed by
    ``store_indexes`` (the sparse emit). A pass runs while either list needs
    it; a list past its last pass (or of at most k values) skips its work but
    keeps the barriers, so both lists keep one control flow."""
    lane, wave = tid % 64, tid // 64
    base = tid * per_thread
    kvs = []
    for x in range_constexpr(2):
        last_quad = fx.max(ns[x] - 1, 0) & ~3
        kv = []
        for q in range_constexpr(per_thread // 4):
            quad = loads[x](q, fx.min(base + 4 * q, last_quad))
            for e in range_constexpr(4):
                kv.append(order_key(quad[e]))
        kvs.append(kv)
    hists = [ldss[x]["hist"] for x in range(2)]
    bufs = [ldss[x]["buf"] for x in range(2)]
    if tid == 0:
        for x in range_constexpr(2):
            fx.ptr_store(Int32(k), bufs[x] + WAVES)
    gpu.barrier()
    n0, n1 = fx.max(ns[0], 0), fx.max(ns[1], 0)
    nn = [n0, n1]
    prefix0, prefix1 = Int32(0), Int32(0)
    mask0, mask1 = Int32(0), Int32(0)
    need0, need1 = Int32(k), Int32(k)
    done0, done1 = n0 <= k, n1 <= k
    for p in range_constexpr(3):
        bits, shift = ((12, 20), (12, 8), (8, 0))[p]
        bin_mask = (1 << bits) - 1
        bins = 1 << bits
        act0, act1 = ~done0, ~done1
        if act0 | act1:
            acts = [act0, act1]
            prefixes, masks, needs = [prefix0, prefix1], [mask0, mask1], [need0, need1]
            for x in range_constexpr(2):
                for r in range_constexpr(-(-bins // THREADS)):
                    if tid + r * THREADS < bins:
                        fx.ptr_store(Int32(0), hists[x] + tid + r * THREADS)
            gpu.barrier()
            for x in range_constexpr(2):
                kv, n, hist = kvs[x], nn[x], hists[x]
                if const_expr(p == 0):
                    run = Int32(0)
                    for d in range_constexpr(per_thread):
                        digit = (kv[d] >> shift) & bin_mask
                        live = base + d < n
                        run = run + live.select(1, 0)
                        end_run = live
                        if const_expr(d + 1 < per_thread):
                            end_run = end_run & (
                                (base + d + 1 >= n)
                                | (((kv[d + 1] >> shift) & bin_mask) != digit)
                            )
                        if end_run & acts[x]:
                            fx.llvm.atomic_add(hist + digit, run, syncscope="workgroup")
                        run = end_run.select(0, run)
                else:
                    for d in range_constexpr(per_thread):
                        if (
                            acts[x]
                            & (base + d < n)
                            & ((kv[d] & masks[x]) == prefixes[x])
                        ):
                            fx.llvm.atomic_add(
                                hist + ((kv[d] >> shift) & bin_mask),
                                Int32(1),
                                syncscope="workgroup",
                            )
            gpu.barrier()
            per_bin = max(1, bins // THREADS)
            all_counts, incls, mines = [], [], []
            for x in range_constexpr(2):
                counts = [
                    (per_bin * tid + q < bins).select(
                        fx.ptr_load(
                            hists[x] + fx.max(bins - 1 - (per_bin * tid + q), 0)
                        ),
                        Int32(0),
                    )
                    for q in range(per_bin)
                ]
                mine = counts[0]
                for q in range_constexpr(1, per_bin):
                    mine = mine + counts[q]
                incl = wave_incl_scan(mine, lane)
                if lane == 63:
                    fx.ptr_store(incl, bufs[x] + wave)
                all_counts.append(counts)
                incls.append(incl)
                mines.append(mine)
            gpu.barrier()
            for x in range_constexpr(2):
                counts, buf = all_counts[x], bufs[x]
                above = incls[x] - mines[x]
                for w in range_constexpr(WAVES - 1):
                    above = above + (w < wave).select(fx.ptr_load(buf + w), Int32(0))
                for q in range_constexpr(per_bin):
                    hit = (above < needs[x]) & (needs[x] <= above + counts[q])
                    if hit & acts[x]:
                        fx.ptr_store(bins - 1 - (per_bin * tid + q), buf + WAVES + 1)
                        fx.ptr_store(needs[x] - above, buf + WAVES)
                        fx.ptr_store(counts[q], buf + WAVES + 2)
                    above = above + counts[q]
            gpu.barrier()
            mask_here = bin_mask << shift
            mword = Int32(
                mask_here - (1 << 32) if mask_here >= (1 << 31) else mask_here
            )
            new = []
            for x in range_constexpr(2):
                buf = bufs[x]
                nd = fx.ptr_load(buf + WAVES)
                pf = prefixes[x] | (fx.ptr_load(buf + WAVES + 1) << shift)
                cnt = fx.ptr_load(buf + WAVES + 2)
                new.append(
                    (
                        acts[x].select(pf, prefixes[x]),
                        acts[x].select(masks[x] | mword, masks[x]),
                        acts[x].select(nd, needs[x]),
                        acts[x].select(cnt == nd, ~acts[x]),
                    )
                )
            prefix0 = new[0][0]
            mask0 = new[0][1]
            need0 = new[0][2]
            done0 = done0 | new[0][3]
            prefix1 = new[1][0]
            mask1 = new[1][1]
            need1 = new[1][2]
            done1 = done1 | new[1][3]
    prefixes, needs = [prefix0, prefix1], [need0, need1]
    for x in range_constexpr(2):
        _sparse_emit(
            kvs[x],
            base,
            nn[x],
            prefixes[x],
            needs[x],
            per_thread,
            lane,
            wave,
            bufs[x],
            store_indexes[x],
        )
    for x in range_constexpr(2):
        n_out = fx.min(nn[x], k)
        for r in range_constexpr((k + THREADS - 1) // THREADS):
            pos = tid + THREADS * r
            if (pos >= n_out) & (pos < k):
                fx.ptr_store(Int32(-1), hists[x] + pos)
    gpu.barrier()
