# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An exact top-k for a small k, by counting: entry e of an LDS array is a
signed 64-bit sort key (a 32-bit key high, the entry's id low: key, then id,
descending), and an entry's rank is the count of entries that beat it -- no
order of arrival enters, so every CTA and rank agrees.

Counting every entry against every other is VALU-bound (one 64-bit compare an
entry pair). Past a few hundred entries, a floor first narrows the field to
the entries that can still be among the top k, and only those are counted
against each other. Two forms of the narrowing:

- a CTA's entries: ``group_floor`` and ``compact`` (barriers, an LDS slot
  counter);
- one wave's entries (an MoE route: a few hundred router logits, a few a
  lane): ``wave_floor`` and ``wave_compact`` (butterflies and ballots, no
  barrier), with ``wave_kth`` for the case of too many candidates.

A larger k (an indexer's top 512 of up to ``LDS_KEYS`` values) by radix passes
over the u32 order keys: ``lds_topk`` (keys in LDS) and ``radix_select`` /
``radix_slot`` (keys in registers).
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    ballot,
    block_excl_scan,
    butterfly,
    lanes_below,
    pin_v,
    popcount,
    traced,
    uniform,
    wave_incl_scan,
    wave_prefix_dpp,
)
from atom.mono.plan.execution import THREADS, WAVES

INT_MIN = -(2**31)

KEY_LEAST = INT_MIN  # the 32-bit key of a dead entry: below every live one


def u32_lt(a, b):
    """a < b as unsigned 32-bit keys held in Int32s (FlyDSL's integer
    compares are signed): both sign bits flipped, compared signed."""
    return (a ^ fx.Int32(INT_MIN)) < (b ^ fx.Int32(INT_MIN))


def u32_gt(a, b):
    """a > b as unsigned 32-bit keys held in Int32s (``u32_lt``)."""
    return u32_lt(b, a)


def order_key(bits):
    """u32 order key of fp32 bits, held in an Int32."""
    return (bits < 0).select(~bits, bits | INT_MIN)


def key_bits(key):
    """The fp32 bits ``order_key`` came from."""
    return (key < 0).select(key ^ INT_MIN, ~key)


BATCH = 16  # entries every lane reads a round of ``count_beaten``


def put_key(keys, e, key, idx, live):
    """Entry e of ``keys`` (an Int32 LDS pointer, two words an entry: id, key);
    a dead one the least, beating nothing. -> this entry's 64-bit sort key."""
    fx.ptr_store(live.select(idx, fx.Int32(0)), keys + 2 * e)
    fx.ptr_store(live.select(key, fx.Int32(KEY_LEAST)), keys + (2 * e + 1))
    return (fx.Int64(key) << 32) | fx.Int64(idx)


def entry_key(keys, e):
    """Entry e's 64-bit sort key, as ``put_key`` returned it."""
    idx = fx.ptr_load(keys + 2 * e)
    key = fx.ptr_load(keys + (2 * e + 1))
    return (fx.Int64(key) << 32) | fx.Int64(idx)


@traced
def count_beaten(keys, mines, m):
    """For each of up to two 64-bit sort keys ``mines``, how many of the first
    m entries of ``keys`` beat it. Entries up to m rounded up to BATCH must
    hold ``put_key``'s (a dead one beats nothing). Every lane reads the same
    entry (an LDS broadcast), BATCH a round so the reads overlap, and a
    compare is one instruction; the counts share one register, 16 bits each,
    so the dynamic loop carries one value."""
    assert len(mines) <= 2, "two 16-bit counts a register"
    v4i = fx.Vector.make_type(4, fx.Int32)
    packed = fx.Int32(0)
    for j0 in range(0, m, BATCH):
        j0 = fx.Int32(j0)
        pairs = [
            fx.Vector(fx.ptr_load(keys + (2 * j0 + 4 * q), result_type=v4i)).bitcast(
                fx.Int64
            )
            for q in range(BATCH // 2)
        ]
        for q in range_constexpr(BATCH // 2):
            for e in range_constexpr(2):
                other = fx.Int64(pairs[q][e])
                for i, mine in enumerate(mines):
                    packed = packed + (other > mine).select(1 << (16 * i), 0)
    return [(packed >> (16 * i)) & 0xFFFF for i in range(len(mines))]


@traced
def group_floor(keys32, k, red, lane, wave):
    """A lower bound of the k-th largest of the CTA's 32-bit keys (each
    thread's ``keys32``, dead ones ``KEY_LEAST``): k disjoint groups -- the
    entries of the lanes with one ``lane % k`` -- each group's largest key, the
    least of those; k distinct entries are at least it. Live entries packed
    from entry 0 (k of them at least) leave no group empty: a group of
    contiguous lanes would hold only dead ones past the live, and its least key
    makes the floor no floor. ``red``: WAVES * k + 1 words of LDS. Barriers
    included."""
    assert k in (1, 2, 4, 8, 16, 32, 64), k
    top = keys32[0]
    for v in keys32[1:]:
        top = fx.max(top, v)
    top = butterfly(top, tuple(o for o in (32, 16, 8, 4, 2, 1) if o >= k), fx.max)
    if lane < k:
        fx.ptr_store(top, red + (wave * k + lane))
    gpu.barrier()
    if (wave == 0) & (lane < k):
        g = fx.ptr_load(red + lane)
        for w in range_constexpr(1, WAVES):
            g = fx.max(g, fx.ptr_load(red + (w * k + lane)))
        g = butterfly(g, tuple(o for o in (32, 16, 8, 4, 2, 1) if o < k), fx.min)
        if lane == 0:
            fx.ptr_store(g, red + WAVES * k)
    gpu.barrier()
    return fx.ptr_load(red + WAVES * k)


@traced
def compact(cand, counter, cap, entries, floor):
    """The entries of ``entries`` ((key32, id, live) a thread) that can be in
    the top k -- live, key at least ``floor`` (ties kept: a superset) -- to
    ``cand`` as ``put_key`` entries, an LDS slot each from ``counter`` (zeroed,
    and ``cand`` filled with dead entries, before the barrier ``group_floor``
    holds). Slots past ``cap`` are dropped; the caller reads the count after a
    barrier and counts every entry instead when it is past ``cap``."""
    for key, idx, live in entries:
        if live & (key >= floor):
            slot = fx.llvm.atomic_add(counter, fx.Int32(1), syncscope="workgroup")
            if slot < cap:
                put_key(cand, slot, key, idx, live)


# ---------------------------------------------------------------- one wave
# A wave's entries: each lane holds a list of 32-bit keys (signed order), entry
# i of lane l is the wave's entry l + 64 i, which is also its tie order.


def f32_key(v):
    """An order-preserving signed 32-bit key of an f32 (larger float, larger
    key): a negative float's magnitude bits flipped."""
    b = v.bitcast(fx.Int32)
    return (b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b)


def wave_floor(keys32, k):
    """A lower bound of the k-th largest of the wave's keys: the k disjoint
    groups of lanes with one ``lane % k``, each group's largest, the least of
    those. No LDS, no barrier."""
    assert k in (1, 2, 4, 8, 16, 32, 64), k
    top = keys32[0]
    for v in keys32[1:]:
        top = fx.max(top, v)
    top = butterfly(top, tuple(o for o in (32, 16, 8, 4, 2, 1) if o >= k), fx.max)
    return butterfly(top, tuple(o for o in (32, 16, 8, 4, 2, 1) if o < k), fx.min)


@traced
def wave_compact(cand, cap, entries, lane, carry=()):
    """The wave's ``entries`` ((selected, key32, id) each) that are selected,
    to ``cand`` as ``put_key`` entries in entry order (a ballot prefix a list
    position: no atomics), the first ``cap`` of them; ``carry``: (LDS pointer,
    one value an entry) pairs stored at each entry's slot too. Then BATCH dead
    entries past the last stored one, the most ``count_beaten`` reads past it
    (``cand`` holds 2 (cap + BATCH) words). -> how many were selected (all,
    past ``cap`` too: the caller decides what that means)."""
    n = fx.Int32(0)
    for i in range_constexpr(len(entries)):
        sel, key, idx = entries[i]
        bal = ballot(sel)
        slot = n + lanes_below(bal, lane)
        if sel & (slot < cap):
            put_key(cand, slot, key, idx, sel)
            for j in range_constexpr(len(carry)):
                fx.ptr_store(carry[j][1][i], carry[j][0] + slot)
        n = n + popcount(bal)
    if lane < BATCH:
        e = fx.min(n, cap) + lane
        fx.ptr_store(fx.Int32(0), cand + 2 * e)
        fx.ptr_store(fx.Int32(KEY_LEAST), cand + (2 * e + 1))
    return n


@traced
def wave_kth(keys32, k, lane):
    """Exactly the k largest of the wave's keys, equal keys the lower entry
    first: the k-th largest by a 32-step bit search of ballot counts, then a
    mask an entry (as ``keys32``). For the case of too many candidates for
    ``wave_floor`` to narrow (many equal keys)."""
    per = len(keys32)
    keys = [fx.Uint32(v ^ fx.Int32(INT_MIN)) for v in keys32]

    def count_ge(th):
        n = fx.Int32(0)
        for i in range_constexpr(per):
            n = n + popcount(ballot(keys[i] >= th))
        return n

    th = fx.Uint32(0)
    for bit in range_constexpr(31, -1, -1):
        trial = th | fx.Uint32(1 << bit)
        th = (count_ge(trial) >= k).select(trial, th)
    n_gt = fx.Int32(0)
    for i in range_constexpr(per):
        n_gt = n_gt + popcount(ballot(keys[i] > th))
    need = fx.Int32(k) - n_gt
    eq_before = fx.Int32(0)
    sels = []
    for i in range_constexpr(per):
        eqb = ballot(keys[i] == th)
        eq_rank = eq_before + lanes_below(eqb, lane)
        sels.append((keys[i] > th) | ((keys[i] == th) & (eq_rank < need)))
        eq_before = eq_before + popcount(eqb)
    return sels


# ------------------------------------------------------------------ LDS top-k
# A CTA's exact top-k of up to ``LDS_KEYS`` fp32 values, the answer of aiter's
# ``top_k_per_row_decode(stable=True)``: ranked by the fp32 bits' u32 order key
# (-0 below +0, NaN above +inf), ties to the lowest index, emitted ascending by
# index, -1 padded, on ties, +-0, NaN and +-inf at every edge n. Thread i
# holds ``per_thread`` consecutive indices from i x per_thread, as keys in LDS,
# so thread order is index order and one block scan places the winners. Four
# 8-bit radix passes find the k-th key; integer counts, so the answer does not
# depend on arrival order.
PER_THREAD = 64  # the largest a CTA's LDS takes alone: 32768 keys
LDS_KEYS = THREADS * PER_THREAD


# a histogram: 256 bins, then a dummy bin a lane: a key outside the pass's
# prefix counts there, so the adds need no branch and no two lanes share one
HIST_WORDS = 256 + 64


def lds_topk_words(per_thread: int = PER_THREAD) -> dict[str, int]:
    """The LDS ``lds_topk`` needs, in 32-bit words."""
    return {"keys": THREADS * per_thread, "hist": 3 * HIST_WORDS, "buf": WAVES}


def _emitter(emit, after_keys):
    """``emit`` as ``lds_topk`` calls it: as given, or with what
    ``after_keys()`` returns as a last argument."""
    if after_keys is None:
        return emit
    extra = after_keys()
    return lambda pos, d, i: emit(pos, d, i, extra)


@traced
def lds_topk(
    n,
    k,
    load,
    emit,
    lds,
    tid,
    per_thread=PER_THREAD,
    after_keys=None,
    reduce=lane_max,
):
    """Top ``k`` of ``n`` <= THREADS x per_thread values, given a quad at a
    time: ``load(q, i)`` -> the 4 values (fp32 bits as Int32) at indices i ..
    i + 3, for i = per_thread tid + 4 q clamped to the quad holding index n - 1
    (values past n are read but never counted) -> ``emit(pos, d, i)`` by the
    thread holding each winner (index i = per_thread tid + d), pos its place
    ascending, and ``emit(pos, None, -1)`` for pos in [min(n, k), k). The keys
    stay in ``lds["keys"]`` (``key_bits`` of one is its value); ``lds["hist"]``
    is free once it returns. Barriers included; every thread of the CTA calls
    it.

    ``after_keys``: called once the keys are in, before the passes (loads it
    issues overlap the passes without holding up the keys' own: the load
    counter is in order); what it returns is ``emit``'s last argument then.
    ``reduce``: the lane max of the passes (``lane_max``: a whole wave);
    a caller inside a divergent branch passes an exec-mask-safe one."""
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
    emit = _emitter(emit, after_keys)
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
                        h + same.select(dummy, run_bin),
                        same.select(0, run),
                        syncscope="workgroup",
                    )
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
            found = reduce(found)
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
            emit(at, d, i)
        ab = ab + gt.select(1, 0)
        tb = tb + tie.select(1, 0)
    n_out = fx.min(n, k)
    for r in range_constexpr((k + THREADS - 1) // THREADS):
        pos = tid + THREADS * r
        if (pos >= n_out) & (pos < k):
            emit(pos, None, Int32(-1))
    gpu.barrier()


# ---------------------------------------------------------------- radix select
# The same answer as ``lds_topk``, in order: keys in registers only, 8-bit
# passes over the u32 order key that
# end at the first pass whose digit's keys are all taken (the passes below
# decide nothing), the winners into slots by one CTA prefix sum in place order.
BINS = 256
COPIES = 8  # pass 0's histograms: lane l adds into copy l % COPIES
H0_STRIDE = BINS + 4  # the copies 4 words apart in bank
PASSES = 4


def _layout(k: int) -> dict[str, int]:
    """Word offsets of ``radix_select``'s LDS for top ``k``."""
    hist = COPIES * H0_STRIDE  # passes 1 ..: a histogram each
    cnt = hist + (PASSES - 1) * BINS  # the waves' prefix-sum totals
    slots = cnt + WAVES  # a winner a slot: (place, key)
    junk = slots + 2 * k  # a word a lane: the uncounted keys' adds
    return {"hist": hist, "cnt": cnt, "slots": slots, "junk": junk, "words": junk + 64}


def select_words(k: int) -> int:
    """The LDS words ``radix_select`` needs for top ``k``."""
    return _layout(k)["words"]


def lds4(ptr, off):
    """The four LDS words from word ``off`` of ``ptr``, one 16-byte load."""
    v = fx.Vector(fx.ptr_load(ptr + off, result_type=fx.Vector.make_type(4, Int32)))
    return [v[e] for e in range(4)]


def _count(lds, hoff, keys, base, n, lane, prefix, mask, shift, copies, junk):
    """Count the keys at places base .. below n matching ``prefix`` under the
    static ``mask`` by their digit at ``shift`` (``copies`` > 1: lane l's
    copy), then the barrier. A key that does not count adds to its lane's junk
    word: no branch a key, no two lanes on one word."""
    if const_expr(copies > 1):
        hoff = hoff + (lane % copies) * H0_STRIDE
    for e in range_constexpr(len(keys)):
        u = pin_v(keys[e])  # the masks rebuilt a pass, not held across passes
        m = (base + e) < n
        if const_expr(mask != 0):
            m = m & ((u & Int32(_signed(mask))) == prefix)
        at = m.select(hoff + ((u >> shift) & 255), junk + lane)
        fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
    gpu.barrier()


def _signed(m: int) -> int:
    return m - (1 << 32) if m >= 1 << 31 else m


def _digit(h, lane, copies, remain):
    """From histogram ``h`` (the sum of its ``copies``): the digit holding the
    ``remain``-th largest counted key, one uniform word ``hit << 25 | whole <<
    24 | digit << 16 | remain'`` (``remain'`` still to take in the digit,
    ``whole`` 1 if that is all of its keys; 0: fewer than ``remain`` counted)."""
    v = lds4(h, 252 - 4 * lane)
    for c in range_constexpr(1, copies):
        w = lds4(h + c * H0_STRIDE, 252 - 4 * lane)
        v = [a + b for a, b in zip(v, w)]
    cnt = [v[3], v[2], v[1], v[0]]  # digits 255 - 4 l .. 252 - 4 l
    tot = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3])
    above = wave_prefix_dpp(tot) - tot
    pick = Int32(0)
    for j in range_constexpr(4):
        here = (above < remain) & (above + cnt[j] >= remain)
        whole = (above + cnt[j] == remain).select(Int32(1 << 24), Int32(0))
        word = Int32(1 << 25) | whole | ((255 - 4 * lane - j) << 16) | (remain - above)
        pick = here.select(word, pick)
        above = above + cnt[j]
    return fx.Int32(lane_max(fx.Uint32(pick)))  # one lane at most holds the digit


@traced
def _cta_prefix(v, lane, wave, cnt):
    """(exclusive prefix of ``v`` in thread order, CTA total): one barrier. ``cnt``
    (WAVES words) is ``radix_select``'s own, read last before its ending
    barrier, so no barrier is needed before the waves' totals land there."""
    incl = wave_prefix_dpp(v)
    if lane == 63:
        fx.ptr_store(incl, cnt + wave)
    gpu.barrier()
    before = Int32(0)
    total = Int32(0)
    for w in range_constexpr(WAVES):
        c = fx.ptr_load(cnt + w)
        before = before + (wave > w).select(c, Int32(0))
        total = total + c
    return before + incl - v, total


@traced
def radix_select(lds, tid, keys, base, n, k):
    """The best min(k, n) of the CTA's order keys (thread ``tid``'s ``keys``
    at places ``base`` .., below ``n``; places in thread order, so ties go to
    the lower place) into LDS slots 0 .. n_out in place order; returns
    ``n_out`` (uniform). Every thread calls it; ``lds``: ``select_words(k)``
    words. Ends with a barrier (slots readable, ``radix_slot``)."""
    lay = _layout(k)
    tid = pin_v(tid)
    lane = tid % 64
    wave = uniform(tid // 64)
    for i in range_constexpr(-(-lay["cnt"] // THREADS)):
        if tid + i * THREADS < lay["cnt"]:
            fx.ptr_store(Int32(0), lds + (tid + i * THREADS))
    gpu.barrier()
    prefix, remain, live = Int32(0), Int32(k), Int32(1)
    mask = 0
    for p in range_constexpr(PASSES):
        shift = 24 - 8 * p
        copies = COPIES if p == 0 else 1
        hoff = 0 if p == 0 else lay["hist"] + BINS * (p - 1)
        if live != 0:
            _count(
                lds, hoff, keys, base, n, lane, prefix, mask, shift, copies, lay["junk"]
            )
            got = _digit(lds + hoff, lane, copies, remain)
            prefix = prefix | (((got >> 16) & 255) << shift)
            remain = (((got >> 25) & 1) != 0).select(got & 0xFFFF, remain)
            # none hit (fewer than k keys): prefix 0 keeps them all
            live = ((got >> 25) & 1) & (((got >> 24) & 1) ^ 1)
        mask = mask | (0xFF << shift)
    # a key above the k-th's prefix, or equal to it and among the first
    # ``remain`` such in place order: one prefix sum of the two counts
    # (16-bit halves: fewer than 2^16 keys a CTA)
    assert len(keys) * THREADS < 1 << 16
    count = Int32(0)
    for e in range_constexpr(len(keys)):
        ok = (base + e) < n
        gt = (ok & u32_lt(prefix, keys[e])).select(Int32(1), Int32(0))
        count = count + gt + (ok & (keys[e] == prefix)).select(Int32(1 << 16), Int32(0))
    before, total = _cta_prefix(count, lane, wave, lds + lay["cnt"])
    ab, tb = before & 0xFFFF, (before >> 16) & 0xFFFF
    for e in range_constexpr(len(keys)):
        u = pin_v(keys[e])  # the masks again, not held across the scan
        ok = (base + e) < n
        gt = ok & u32_lt(prefix, u)
        tie = ok & (u == prefix)
        if gt | (tie & (tb < remain)):
            fx.ptr_store(
                fx.Vector.from_elements([base + e, u], Int32),
                lds + (lay["slots"] + 2 * (ab + fx.min(tb, remain))),
            )
        ab = ab + gt.select(Int32(1), Int32(0))
        tb = tb + tie.select(Int32(1), Int32(0))
    gpu.barrier()
    return (total & 0xFFFF) + fx.min((total >> 16) & 0xFFFF, remain)


@traced
def radix_slot(lds, place, n_out, k):
    """Slot ``place`` of ``radix_select``: (order key, place), (0, -1) past
    ``n_out``."""
    lay = _layout(k)
    v = fx.Vector(
        fx.ptr_load(
            lds + (lay["slots"] + 2 * fx.min(place, k - 1)),
            result_type=fx.Vector.make_type(2, Int32),
        )
    )
    have = place < n_out
    return have.select(v[1], Int32(0)), have.select(v[0], Int32(-1))
