# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tagged mailbox: hand-offs between the CTAs of one GPU (device scope) and
between GPUs (system scope), every address a named region (``Addr``) recorded
when the kernel is traced (``atom.mono.plan``)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from atom.mono.device.ops import (
    LaneTableAddr,
    ballot,
    bf16_pair,
    memrealtime,
    rsrc,
    traced,
    vector_memory_landed,
)
from atom.mono.device.target import CachePolicy, cache_policy
from atom.mono.plan.layout import (
    DIAG_WORDS,
    EPOCH_MASK,
    NUMA_RUN,
    STATIC_TAG_BITS,
    dual_word,
)
from atom.mono.plan.trace import Space, note
from atom.mono.polling import POLL_SLEEP_UNITS

POLL_MAX = 12  # mailbox specs polled per batch (bounds live registers)


@traced
def _spin(load_all, pending):
    """Re-issue ``load_all`` until ``pending`` clears; a side-effecting op in the
    loop keeps the loads from being hoisted."""
    v = load_all()
    while pending(v):
        rocdl.s_sleep(POLL_SLEEP_UNITS)
        v = load_all()
    return v


@traced
def _spin_first(load_all, pending, between):
    """``_spin`` with ``between()`` (other loads) issued after the first pass
    and before its check: vmcnt counts in issue order, so the first check
    waits for the first pass alone, not for ``between``'s loads. The first
    check stays out of the retry loop (a loop phi of a load still in flight
    waits for every load). -> (values, ``between()``'s result)."""
    v = load_all()
    # side-effecting empty asm on both sides of ``between``: the scheduler
    # moves no load across it (it hoisted the weights above the first pass)
    llvm.InlineAsmOp(None, [], "", "", has_side_effects=True)
    extra = between()
    llvm.InlineAsmOp(None, [], "", "", has_side_effects=True)
    if pending(v):
        v = _spin(load_all, pending)
    return v, extra


@traced
def sleep_ticks(ticks: int):
    """Wait ``ticks`` of s_memrealtime (100 MHz): a harness's injected delay,
    to hold a race's window open (never in a production build)."""
    t0 = memrealtime()
    while memrealtime() - t0 < ticks:
        rocdl.s_sleep(1)


# a debug build's mailbox wait gives up after this long (100 MHz ticks: 10 s)
DIAG_TICKS = 10 * 100_000_000


@traced
def _spin_bounded(load_all, pending, diag, region_id, index, tag):
    """``_spin`` giving up after DIAG_TICKS: the CTA's record in ``diag`` names the
    wait (the runner raises with it after the step), and the kernel runs on."""
    t0 = memrealtime()
    v = load_all()
    late = fx.Int32(0)
    while pending(v) & (late == 0):
        rocdl.s_sleep(POLL_SLEEP_UNITS)
        v = load_all()
        late = (memrealtime() - t0 > DIAG_TICKS).select(fx.Int32(1), fx.Int32(0))
    if late != 0:
        bid = fx.block_idx.x
        # the CTA's first give-up of the step: the later ones wait on its fallout
        seen = bo.buffer_load(
            rsrc(diag),
            bid * DIAG_WORDS,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=cache_policy(CachePolicy.SYSTEM),
        )
        if fx.Int32(seen) == 0:
            at = fx.Int32(memrealtime() & 0x7FFFFFFF)
            record = [1, region_id, index, tag, v[1], bid, at, 0]
            for h in range_constexpr(2):  # 16 B a store
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [fx.Int32(w) for w in record[4 * h : 4 * h + 4]], fx.Int32
                    ),
                    rsrc(diag),
                    bid * DIAG_WORDS + 4 * h,
                    cache_modifier=cache_policy(CachePolicy.SYSTEM),
                )
    return v


@dataclass(frozen=True)
class Addr:
    """A mailbox region's address: the region's name and space, recorded when the
    kernel is traced (``atom.mono.plan``), and where it lies -- byte ``offset``
    (a multiple of 4) past the buffer ``base``. A hand-off addresses the buffer
    and adds the offset to its word index, so every region of one buffer shares
    one buffer resource and none holds a 64-bit address of its own in SGPRs.
    ``ranks``: how many ranks put pairs into the region (``PeerLayout``; a
    scratch region's one), which sets the hand-off's scope
    (``cache_modifier``)."""

    region: str
    space: Space
    base: object
    offset: object = 0
    # a dual region's (``dreg``): the word offset of the copy this CTA reads
    copy: object = None
    ranks: int = 1

    @property
    def cache_modifier(self):
        """The hand-off's store / load cache policy: system scope for a peer
        region more than one rank puts into, device scope for any other
        (`target.cache_policy`)."""
        across_ranks = self.space is Space.PEER and self.ranks > 1
        return cache_policy(CachePolicy.SYSTEM if across_ranks else CachePolicy.DEVICE)

    @property
    def value(self):
        """The region's address, for a caller that takes a raw pointer."""
        if const_expr(isinstance(self.offset, int) and self.offset == 0):
            return self.base
        return self.base + fx.Int64(self.offset)

    def words(self):
        """``offset`` in 32-bit words: a hand-off's index is from it."""
        if const_expr(isinstance(self.offset, int)):
            assert self.offset % 4 == 0, f"{self.region}: offset {self.offset}"
            return self.offset // 4
        return fx.Int32(self.offset // 4)

    def at(self, word):
        """The region's 32-bit word ``word`` as an index from ``base``: a plain
        access takes ``rsrc(base)`` and this (one buffer resource a buffer)."""
        return word + self.words()

    def limit(self, nbytes):
        """A buffer resource's bound (bytes from ``base``) that ends ``nbytes``
        into the region, as one of the region alone would."""
        return self.offset + nbytes

    def read_base(self):
        """This address with a lane-table base (``LaneTableAddr``) read here
        into SGPRs, before a branch whose accesses would otherwise read a table
        written over under the branch's partial exec mask (the mono LM
        head's fans)."""
        if const_expr(isinstance(self.base, LaneTableAddr)):
            return replace(self, base=self.base.address())
        return self


def sreg(base, offset, region):
    """Scratch region ``region`` at byte ``offset`` of ``base``."""
    return Addr(region, Space.SCRATCH, base, offset)


def dreg(base, offset, region, copy):
    """Scratch region ``region`` kept in two copies (``plan.layout.dual_layout``)
    at byte ``offset`` of ``base``: a put writes both, a poll reads the one at
    word offset ``copy`` (``device.numa.local_copy``)."""
    return Addr(region, Space.SCRATCH, base, offset, copy=copy)


def preg(base, layout, region):
    """Peer-symmetric region ``region`` of a rank's buffer ``base``, where and
    by how many ranks it is put into as ``layout`` (``PeerLayout``) says."""
    return Addr(
        region, Space.PEER, base, layout.offset(region), ranks=layout.ranks(region)
    )


def shift(a, delta):
    """``a`` moved by ``delta`` bytes (a traced or Python integer), same region."""
    assert (
        a.copy is None
    ), f"{a.region}: a dual region's copies are laid out from its start"
    return Addr(a.region, a.space, a.base, a.offset + delta, ranks=a.ranks)


@dataclass(frozen=True)
class Quad:
    """Pairs 2 q and 2 q + 1 of a region: a two-pair access, 16-byte aligned
    by construction -- the only one a dual region takes (two pairs from an
    odd one cross into the other copy at a run's end)."""

    q: object


def _word(a, i, pairs):
    """The first word of ``pairs`` pairs from ``i`` (a pair index, or a
    ``Quad``) in region ``a``; a dual region's several only by a ``Quad``."""
    if isinstance(i, Quad):
        assert pairs == 2, f"{a.region}: a Quad is two pairs"
        return fx.Int32(i.q) * 4
    assert (
        a.copy is None or pairs == 1
    ), f"{a.region}: a dual region's {pairs}-pair access takes a Quad"
    return fx.Int32(i) * 2


def _pair_word(a, i, pairs=1):
    """The first word of ``pairs`` pairs from ``i`` (``_word``) in the copy
    of region ``a`` this CTA reads, from its buffer's ``base``."""
    w = _word(a, i, pairs)
    return (w if a.copy is None else dual_word(w) + a.copy) + a.words()


def _noted(a, kind, epoch=None):
    """Region ``a``'s access recorded (``epoch``: whether the mailbox's tag
    carries the step's epoch); its buffer's base (``Addr.words`` the region's
    place in it)."""
    note(a.region, a.space, kind, epoch)
    return a.base


class Mailbox:
    """Tagged-pair hand-off between CTAs (device scope) and GPUs (system scope).

    Every 32-bit value is stored next to this launch's tag; a consumer
    polls the payload until all tags match, so a hand-off costs one round trip
    (no store drain, no separate flag). The static tag is ``layer + 1``: it
    tells the layers of one step apart. Either the runner zeroes every
    mailbox at a step's start (``StepMailboxes.begin_step``), so a pair from
    an earlier step never carries a live tag, or (``epoch``, the step's count
    as the step begin wrote it) the tag carries the step's epoch past its
    static bits, and a pair an earlier step left carries another -- the step
    begin zeroes the mailboxes only where the epoch wraps. A launch that no
    step begin zeroes for tags its pairs with its own launch's tag instead
    (``of_launch``). Every address is an ``Addr``, which picks the scope
    (``Addr.cache_modifier``).
    """

    def __init__(self, layer, diag=None, region_ids=None, epoch=None):
        """``diag`` (a debug build): the address of the per-CTA wait records, every
        wait bounded (``_spin_bounded``); ``region_ids``: region name -> the id a
        record names it by; ``epoch`` (traced Int32): the step's epoch, into
        the tag past ``STATIC_TAG_BITS`` (``static_tag``: the tag without
        it)."""
        self.static_tag = layer + 1
        assert (
            epoch is None
            or not isinstance(layer, int)
            or (0 < self.static_tag < 1 << STATIC_TAG_BITS)
        ), f"static tag {self.static_tag} past {STATIC_TAG_BITS} bits"
        self.epoch = epoch
        self.tag = (
            self.static_tag
            if epoch is None
            else fx.Int32(self.static_tag)
            | ((fx.Int32(epoch) & EPOCH_MASK) << STATIC_TAG_BITS)
        )
        self.diag = diag
        self.region_ids = region_ids or {}

    def _noted(self, a, kind):
        return _noted(a, kind, self.epoch is not None)

    @classmethod
    def of_launch(cls, tag, diag=None, region_ids=None) -> Mailbox:
        """The mailbox of a launch tagged ``tag`` (traced Int32, nonzero, a
        different one every launch and the same on every rank): a pair an
        earlier launch left never carries it, so nothing zeroes its regions
        between launches. A region a peer pushes into is the caller's to keep
        apart from the one the peer's previous launch may still be read from."""
        return cls(tag - 1, diag, region_ids)

    def _store(self, a, w, vec):
        """``vec`` at word ``w`` of region ``a``: a dual region's both copies,
        each a 16-byte-aligned store inside one run."""
        r, cm = rsrc(self._noted(a, "put")), a.cache_modifier
        if const_expr(a.copy is None):
            bo.buffer_store(vec, r, w + a.words(), cache_modifier=cm)
        else:
            at = dual_word(w) + a.words()
            bo.buffer_store(vec, r, at, cache_modifier=cm)
            bo.buffer_store(vec, r, at + NUMA_RUN // 4, cache_modifier=cm)

    def put(self, a, i, v):
        bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
        self._store(a, i * 2, fx.Vector.from_elements([bits, self.tag], fx.Int32))

    def put_bf(self, a, i, vs):
        """Elements i .. i+len(vs) (2 or 4, i aligned) as packed bf16 pairs,
        one store; a dual region's 4 from ``Quad`` q (elements 4 q ..)."""
        pairs = len(vs) // 2
        words = []
        for j in range_constexpr(pairs):
            words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), self.tag]
        if isinstance(i, Quad):
            at = _word(a, i, pairs)
        else:
            assert a.copy is None or pairs == 1, f"{a.region}: 4 elements take a Quad"
            at = i
        self._store(a, at, fx.Vector.from_elements(words, fx.Int32))

    def put_words(self, a, i, words):
        """Raw 32-bit words (1 or 2) at pairs i.. as (word, tag); a dual
        region's two at ``Quad`` i. Integer payloads (fp8 words) must come this
        way: through an f32 value a NaN bit pattern is not kept."""
        vals = []
        for w in words:
            vals += [fx.Int32(w), self.tag]
        at = _word(a, i, len(words))
        self._store(a, at, fx.Vector.from_elements(vals, fx.Int32))

    def put_coded(self, a, i, word, code):
        """Raw 32-bit ``word`` at pair i as (word, tag | code << 16): a 16-bit
        ``code`` in the tag's high half, taken with the word by one
        ``poll_coded`` (no second pair, no second wait). The tag must fit 16
        bits: a layer's (``layer + 1``, with the step's epoch past
        ``STATIC_TAG_BITS``: ``STATIC_TAG_BITS + EPOCH_BITS`` = 16), not a
        launch counter's."""
        vals = [fx.Int32(word), fx.Int32(self.tag) | (code << 16)]
        self._store(a, _word(a, i, 1), fx.Vector.from_elements(vals, fx.Int32))

    def spin(self, a, index, load_all, pending, between=None):
        """Re-issue ``load_all`` until ``pending`` clears: a wait in region
        ``a`` (its word ``index``), bounded and named in a debug build's
        report like every pair's (``poll``). A wait on plain words (counts
        that say themselves when they are in) comes this way too. With
        ``between``: its loads issued after the first pass, before the first
        check (``_spin_first``; a debug build issues them after the wait) ->
        (values, its result)."""
        if const_expr(between is not None and self.diag is None):
            return _spin_first(load_all, pending, between)
        v = self.intrinsic_spin(a, index, load_all, pending)
        if const_expr(between is not None):
            return v, between()
        return v

    def intrinsic_spin(self, a, index, load_all, pending):
        """``spin`` without ``between`` (whose first pass ``_spin_first``
        holds apart by an asm): the wait alone -> the values; ``spin`` waits
        by it. The lossless sampling's kernels take it, so none of them reads
        ``spin``."""
        if const_expr(self.diag is None):
            return _spin(load_all, pending)
        rid = self.region_ids.get(a.region, -1)
        # the record names the wait by the static tag (``static_tag``)
        return _spin_bounded(load_all, pending, self.diag, rid, index, self.static_tag)

    def poll_coded(self, specs):
        """``poll`` of ``specs`` in one batch, pairs ``put_coded`` stored: stale
        while any tag's low half is not this launch's tag. -> each spec's values
        and its first pair's code. The stale test ORs every tag's XOR with the
        launch's in VGPRs and compares once (``poll``'s compare a tag, a lane
        mask each, would hold a large batch's SGPRs)."""
        cms = [a.cache_modifier for a, _, _ in specs]
        bases = [self._noted(a, "poll") for a, _, _ in specs]
        tag = self.tag

        def load_all():
            words = []
            for b, cm, (a, i, n) in zip(bases, cms, specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(b),
                        _pair_word(a, i, n),
                        vec_width=2 * n,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * n for _, _, n in specs)

        def pending(v):
            acc = v[1] ^ tag
            for e in range_constexpr(3, nw, 2):
                acc = acc | (v[e] ^ tag)
            return (acc & 0xFFFF) != 0

        first = specs[0][1]
        first = first.q * 2 if isinstance(first, Quad) else first
        v = self.spin(specs[0][0], first, load_all, pending)
        outs, e = [], 0
        for _, _, n in specs:
            outs.append(([v[e + 2 * q] for q in range(n)], v[e + 1] >> 16))
            e += 2 * n
        return outs

    def poll(self, specs, batch=POLL_MAX, between=None):
        """Batched poll of pairs ``specs`` = [(Addr, pair index, npairs in {1, 2})
        [+ live]], each loaded at its own region's scope; two pairs of a dual
        region at a ``Quad`` (``_word``). ``live`` (traced): whether the spec's
        pairs are awaited -- one never written this launch is loaded, not
        waited on, its words the caller's to ignore.

        All pairs are re-loaded together while any tag is stale, so a batch costs
        one round trip after its last producer lands. Returns the value words;
        with ``between`` (one batch) also its result, its loads issued after the
        first pass (``spin``)."""
        assert between is None or 0 < len(specs) <= batch
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch) + self.poll(specs[batch:], batch)
        lives = [spec[3] if len(spec) > 3 else None for spec in specs]
        specs = [spec[:3] for spec in specs]
        cms = [a.cache_modifier for a, _, _ in specs]
        bases = [self._noted(a, "poll") for a, _, _ in specs]
        tag = self.tag

        def load_all():
            words = []
            for b, cm, (a, i, n) in zip(bases, cms, specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(b),
                        _pair_word(a, i, n),
                        vec_width=2 * n,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * n for _, _, n in specs)
        word_lives = [live for (_, _, n), live in zip(specs, lives) for _ in range(n)]

        def stale(v, e):
            live = word_lives[e // 2]
            return v[e] != tag if live is None else (v[e] != tag) & live

        def pending(v):
            bad = stale(v, 1)
            for e in range_constexpr(3, nw, 2):
                bad = bad | stale(v, e)
            return bad

        first = specs[0][1]
        first = first.q * 2 if isinstance(first, Quad) else first
        v = self.spin(specs[0][0], first, load_all, pending, between)
        if const_expr(between is not None):
            v, extra = v
        outs, e = [], 0
        for _, _, n in specs:
            outs.append([v[e + 2 * q] for q in range(n)])
            e += 2 * n
        if const_expr(between is not None):
            return outs, extra
        return outs

    def put_raw(self, a, i, lo, hi):
        """Pair i as two raw words in one 8 B store, ``hi`` carrying its own tag
        bits (a packed pair: ``poll_raw``)."""
        bo.buffer_store(
            fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32),
            rsrc(self._noted(a, "put")),
            i * 2 + a.words(),
            cache_modifier=a.cache_modifier,
        )

    def poll_raw(self, specs, live):
        """Packed pairs ``specs`` = [(Addr, pair index)] (at most POLL_MAX),
        re-loaded together until ``live(hi)`` holds for every one: [(lo, hi)]."""
        assert len(specs) <= POLL_MAX
        cms = [a.cache_modifier for a, _ in specs]
        bases = [self._noted(a, "poll") for a, _ in specs]
        offs = [a.words() for a, _ in specs]

        def load_all():
            words = []
            for b, cm, o, (_, i) in zip(bases, cms, offs, specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(b),
                        fx.Int32(i) * 2 + o,
                        vec_width=2,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[0], w[1]]
            return fx.Vector.from_elements(words, fx.Int32)

        def pending(v):
            bad = ~live(v[1])
            for e in range_constexpr(3, 2 * len(specs), 2):
                bad = bad | ~live(v[e])
            return bad

        v = self.spin(specs[0][0], specs[0][1], load_all, pending)
        return [(v[2 * k], v[2 * k + 1]) for k in range(len(specs))]

    def each_lane_poll(self, a, index, live, pairs=1):
        """Up to a wave's lanes' worth of mailboxes awaited as one, for the
        caller's own wait: each lane's ``pairs`` pairs (1 or 2) from pair
        ``index`` (traced, the lane's own) of region ``a``, one load a lane,
        pending while a lane where ``live`` holds lacks this launch's tag in
        any of them (a ballot, so the wait is the wave's whatever the
        count); a lane not ``live`` loads its pairs, never waited on.
        Nothing a mailbox stays in scalar registers, as ``poll``'s specs do.
        -> ``(load_all, pending)``, the caller's to spin on: ``load_all()``
        loads the lane's pairs, ``pending(pairs)`` says whether to load
        again."""
        base = self._noted(a, "poll")
        at, cm, tag = _pair_word(a, index, pairs), a.cache_modifier, self.tag

        def load_all():
            return fx.Vector(
                bo.buffer_load(
                    rsrc(base),
                    at,
                    vec_width=2 * pairs,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )

        def pending(v):
            stale = v[1] != tag
            for e in range_constexpr(3, 2 * pairs, 2):
                stale = stale | (v[e] != tag)
            return ballot(stale & live) != 0

        return load_all, pending


@traced
def publish(put, a, i, v, who):
    """This CTA's plain stores made readable by every CTA, then (thread ``who``)
    the mailbox pair (``a``, i) := v. The stores are drained first: a flag may
    not overtake the data it announces, and a workgroup-scope release fence does
    not wait for them (LLVM's AMDGPU memory model omits vmcnt outside tgsplit
    mode: the workgroup's waves share one CU, the readers here do not)."""
    vector_memory_landed()
    gpu.barrier()
    if who:
        put(a, i, v)
