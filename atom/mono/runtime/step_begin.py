# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A step's beginning (``DESIGN_v3`` I1), one launch: every mailbox buffer
zeroed (with an epoch word, only where it wraps, below), then the peer fence --
no rank pushes a step's first pair into a peer's buffer before that peer has
zeroed it.

A TP collective between the zeroing and the first push is no fence: aiter's
custom all-reduce skips the communication in a graph capture's warmup forward.
So each rank writes its step epoch into its slot at every rank's buffer tail
(never zeroed; the epoch only grows) and waits until all of its own slots reach
it. The waits are FlyDSL's: Triton 3.7 compiled this poll into a loop whose one
reloading lane was masked off, a fence that could spin for ever.

With an epoch word (``step_begin``'s ``epoch``) the zeroing goes where the
epoch wraps (the first step, then every ``EPOCH_MASK`` + 1): a pair a step
left matches no later step's tag before the next zeroing. The step's epoch is
written into the rank's own peer data, its mailboxes carry it in their tags
(``device.sync.Mailbox``), and only the words no tag guards (task counters)
are zeroed every step. The fence stays:
a rank pushes a step's first pair only once every rank finished the step
before, so none overwrites a pair a slower rank still reads. Such a step
zeroes no peer data, so it announces its epoch without waiting for its CTAs;
every step keeps its epoch for the next only once every CTA read it.
"""

import functools
import itertools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from atom.mono.device.ops import (
    CM_DEV,
    CM_SYS,
    ballot,
    kernel_symbol,
    launcher,
    memrealtime,
    rsrc,
    traced,
)
from atom.mono.device.ranks import peer_bases
from atom.mono.device.sync import DIAG_TICKS
from atom.mono.plan.build_key import key_tuple, source_digest
from atom.mono.plan.execution import BLOCKS, THREADS
from atom.mono.plan.layout import EPOCH_MASK
from atom.mono.polling import POLL_SLEEP_UNITS
from atom.model_ops import ext_kernels

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(globals(), "ops.flydsl.kernels.tensor_shim", "_run_compiled")

_CURRENT_STREAM = fx.Stream(None)

# int64 epoch slots at a peer buffer's tail, one a source rank
FENCE_SLOTS = 8
FENCE_BYTES = FENCE_SLOTS * 8
# the scratch ranges a step zeroes, at most (its peer data besides): a
# runner's buffers whole, or the parts of them its step's width uses
MAX_SCRATCH = 4
# the ranges an epoch-tagged step zeroes every step (``step_begin``'s
# ``epoch``): the words no tag guards
EVERY_STEP = 3
# a lane zeroes 16 B a store: every buffer's size is a multiple
ZERO_ALIGN = 16
# the step begin's own int64 words (``state``): its epoch, a debug build's
# missing ranks, then an int32 flag a CTA (the epoch it zeroed its peer data at)
EPOCH, MISSING = 0, 1
ARRIVED = MISSING + FENCE_SLOTS
STATE_WORDS = ARRIVED + BLOCKS // 2
# a wave reads every CTA's flag in one load
assert BLOCKS == 4 * 64


def _ld64(buf, i, cm=0):
    """Int64 ``i`` of buffer resource ``buf``."""
    w = fx.Vector(
        bo.buffer_load(buf, i * 2, vec_width=2, dtype=T.i32, cache_modifier=cm)
    )
    return (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))


def _words(v):
    return fx.Vector.from_elements(
        [fx.Int32(v & 0xFFFFFFFF), fx.Int32(v >> 32)], fx.Int32
    )


@traced
def _zero(base, nbytes, first, stride, cm=0):
    """``nbytes`` at ``base`` zeroed, 16 B a store, the grid's lanes from
    ``first`` by ``stride``."""
    zero = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
    i = first
    n = fx.Int32(nbytes >> 4)
    while i < n:
        bo.buffer_store(zero, rsrc(base), i * 4, cache_modifier=cm)
        i = i + stride


@traced
def _wait_arrived(state, e):
    """Until every other CTA flagged epoch ``e`` (lane l: CTAs 4 l ..)."""
    lane = fx.thread_idx.x
    want = fx.Int32(e & 0xFFFFFFFF)

    def late():
        w = fx.Vector(
            bo.buffer_load(
                rsrc(state), ARRIVED * 2 + lane * 4, vec_width=4, dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )  # fmt: skip
        bad = fx.Boolean(False)
        for q in range_constexpr(4):
            cta = lane * 4 + q
            bad = bad | ((cta != 0) & (w[q] != want))
        return ballot(bad) != 0

    while late():
        rocdl.s_sleep(POLL_SLEEP_UNITS)


@traced
def _keep_epoch(state, e):
    """Epoch ``e`` kept for the next step; the caller waited for every other
    CTA's flag first (each flags after reading the kept one: none reads ``e``
    in its place)."""
    if fx.thread_idx.x == 0:
        bo.buffer_store(_words(e), rsrc(state), EPOCH * 2)


@traced
def _fence(bases, fence_off, rank, state, e, tp, debug):
    """Epoch ``e`` into this rank's slot at every rank (``bases``: the
    kernel's `device.ranks.PeerBases`, loaded where it starts, so no push
    waits on a load of its address -- which would wait on the push before
    it), then this rank's slots polled (lane p: source rank p's) until every
    one reaches it. A debug build gives up after DIAG_TICKS, a rank that never
    arrived leaving its last epoch seen + 1 in its MISSING word."""
    tid = fx.thread_idx.x
    if tid == 0:
        for p in range_constexpr(tp):
            bo.buffer_store(
                _words(e), rsrc(bases[p] + fence_off), rank * 2, cache_modifier=CM_SYS
            )
    own = rsrc(bases[rank] + fence_off)
    src = fx.min(tid, tp - 1)

    def seen_now():
        return _ld64(own, src, CM_SYS)

    seen = seen_now()
    if const_expr(not debug):
        while ballot(seen < e) != 0:
            rocdl.s_sleep(POLL_SLEEP_UNITS)
            seen = seen_now()
    else:
        t0 = memrealtime()
        late = fx.Int32(0)
        while (ballot(seen < e) != 0) & (late == 0):
            rocdl.s_sleep(POLL_SLEEP_UNITS)
            seen = seen_now()
            late = (memrealtime() - t0 > DIAG_TICKS).select(fx.Int32(1), fx.Int32(0))
        if (tid < tp) & (seen < e):
            bo.buffer_store(_words(seen + 1), rsrc(state), (MISSING + tid) * 2)


@traced
def fence_step(bases, fence_off, rank, state, e, tp, debug, zeroed, announce=None):
    """CTA 0's wave 0 opening step ``e`` with every rank (``bases``: the
    kernel's `device.ranks.PeerBases`). Where the step zeroed
    peer data (``zeroed``) every CTA's flag comes first, so the epoch goes out
    (``announce``, then the fence) only past their zeroing; else the fence
    goes at once and the CTAs meet past it -- one meet either way. The epoch
    is kept for the next step only past it (each CTA flags after reading the
    kept one: none reads ``e`` in its place). ``zeroed`` a Python bool where
    the build knows it (only that meet is emitted), else the step's flag."""
    late = (not zeroed) if isinstance(zeroed, bool) else ~zeroed
    if zeroed:
        _wait_arrived(state, e)
    if announce is not None:
        announce()
    _fence(bases, fence_off, rank, state, e, tp, debug)
    if late:
        _wait_arrived(state, e)
    _keep_epoch(state, e)


@dataclass(frozen=True)
class StepBeginBuild:
    tp: int
    debug: bool


@functools.cache
def _build(key: StepBeginBuild):
    tp, debug = key.tp, key.debug
    assert 1 <= tp <= FENCE_SLOTS
    keyed = key_tuple(key, source_digest("mono"))

    name = kernel_symbol("mono_step_begin", tp=tp, debug=int(debug))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def step_begin(
        s0: Int64, n0: Int64, s1: Int64, n1: Int64, s2: Int64, n2: Int64,
        s3: Int64, n3: Int64, peers: Int64, peer_n: Int64, fence_off: Int64,
        rank: Int32, state: Int64, a0: Int64, m0: Int64, a1: Int64, m1: Int64,
        a2: Int64, m2: Int64, epoch_off: Int64,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane0, stride = bid * THREADS + tid, BLOCKS * THREADS
        # every rank's base loaded once, here: no store below waits on a load
        # of its own address
        bases = peer_bases(peers, tp)
        own = bases[rank]
        # this step's epoch: CTA 0 stores it only once every CTA flagged
        e = _ld64(rsrc(state), EPOCH) + 1
        # an epoch word (``epoch_off`` >= 0): the mailboxes' tags carry the
        # epoch, so the peer data and scratch ranges are zeroed only where it
        # wraps: the first step (nothing zeroed them yet) and every
        # ``EPOCH_MASK`` + 1 steps on; a0 .. a2, words no tag guards
        # (counters), every step
        wraps = (fx.Int32((e - 1) & 0xFFFFFFFF) & EPOCH_MASK) == 0
        whole = (epoch_off < 0) | wraps
        zero_n = lambda n: whole.select(n, fx.Int64(0))
        # the peer data first (``peer_n`` of it: what the step uses), at system
        # scope: in memory before the epoch announces it to a peer
        _zero(own, zero_n(peer_n), lane0, stride, CM_SYS)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if (bid != 0) & (tid == 0):
            bo.buffer_store(
                fx.Int32(e & 0xFFFFFFFF), rsrc(state), ARRIVED * 2 + bid,
                cache_modifier=CM_DEV,
            )  # fmt: skip
        # CTA 0's wave 0 fences (every lane polling: wave-uniform loops) while
        # the others zero the scratch, this rank's alone
        if (bid == 0) & (tid < 64):

            def epoch_word():
                # the step's kernels read it at their start: past every CTA's
                # zeroing where the step zeroes the peer data, else at once
                if (tid == 0) & (epoch_off >= 0):
                    bo.buffer_store(
                        fx.Int32(e & 0xFFFFFFFF),
                        rsrc(own + epoch_off), 0,
                        cache_modifier=CM_DEV,
                    )  # fmt: skip

            fence_step(bases, fence_off, rank, state, e, tp, debug, whole, epoch_word)
        _zero(s0, zero_n(n0), lane0, stride)
        _zero(s1, zero_n(n1), lane0, stride)
        _zero(s2, zero_n(n2), lane0, stride)
        _zero(s3, zero_n(n3), lane0, stride)
        _zero(a0, m0, lane0, stride)
        _zero(a1, m1, lane0, stride)
        _zero(a2, m2, lane0, stride)

    @launcher(name)
    def launch(
        s0: Int64, n0: Int64, s1: Int64, n1: Int64, s2: Int64, n2: Int64,
        s3: Int64, n3: Int64, peers: Int64, peer_n: Int64, fence_off: Int64,
        rank: Int32, state: Int64, a0: Int64, m0: Int64, a1: Int64, m1: Int64,
        a2: Int64, m2: Int64, epoch_off: Int64, stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        step_begin(
            s0, n0, s1, n1, s2, n2, s3, n3, peers, peer_n, fence_off, rank, state,
            a0, m0, a1, m1, a2, m2, epoch_off,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


def check_clear(peer_at, peer_bytes, peer_n, ranges, epoch_off, every) -> None:
    """A step begin's clear (``step_begin``) against the peer data at
    ``peer_at`` (``peer_bytes`` of it): the peer bytes it zeroes within the
    data, at most ``MAX_SCRATCH`` scratch ranges and ``EVERY_STEP`` every-step
    ranges, each whole ``ZERO_ALIGN`` units; the epoch word (``epoch_off``,
    -1: none) whole inside the data; the every-step ranges apart from each
    other and outside the peer data (its epoch word and every peer region,
    which only the epoch's wrap zeroes)."""
    assert len(ranges) <= MAX_SCRATCH and len(every) <= EVERY_STEP
    assert 0 <= peer_n <= peer_bytes, (peer_n, peer_bytes)
    sizes = [peer_n] + [n for _, n in ranges + every]
    assert all(n % ZERO_ALIGN == 0 for n in sizes), sizes
    if epoch_off < 0:
        return
    assert epoch_off % 4 == 0 and epoch_off + 4 <= peer_bytes, (epoch_off, peer_bytes)
    spans = sorted(every)
    for (a, n), (b, _) in itertools.pairwise(spans):
        assert a + n <= b, f"every-step ranges overlap at {b:#x}"
    for a, n in spans:
        assert (
            a + n <= peer_at or a >= peer_at + peer_bytes
        ), f"every-step range {a:#x}+{n} inside the peer data"


def step_begin(
    scratch, peers, state: torch.Tensor, debug: bool, extents=None, epoch=None
) -> None:
    """Zero the scratch and the data region of ``peers`` (a ``PeerBuffer``),
    then the fence: one launch on the current stream (a graph records it).
    ``scratch``: tensors zeroed whole; ``extents``: instead, (the peer data's
    bytes to zero from its start, [(address, bytes), ..] of scratch ranges) --
    what a step of one width uses, every range it may find a stale pair in.
    At most MAX_SCRATCH ranges. ``state``: STATE_WORDS int64, zero at first.

    ``epoch``: (the epoch word's byte offset in the peer data, [(address,
    bytes), ..] of at most EVERY_STEP ranges): the step's epoch written there
    for the step's mailboxes' tags (``device.sync.Mailbox``'s ``epoch``), the
    extents zeroed only where the epoch wraps -- then they must be every
    range any width may leave a pair in -- and the given ranges (the words
    no tag guards) every step."""
    if extents is None:
        extents = (peers.bytes.nbytes, [(b.data_ptr(), b.nbytes) for b in scratch])
    peer_n, ranges = extents
    epoch_off, every = (-1, []) if epoch is None else epoch
    check_clear(
        peers.bytes.data_ptr(), peers.bytes.nbytes, peer_n, ranges, epoch_off, every
    )
    args = []
    for at, n in ranges:
        args += [at, n]
    args += [0, 0] * (MAX_SCRATCH - len(ranges))
    tail = []
    for at, n in every:
        tail += [at, n]
    tail += [0, 0] * (EVERY_STEP - len(every))
    _run_compiled(
        _build(StepBeginBuild(peers.addresses.numel(), debug)),
        *args,
        peers.addresses.data_ptr(),
        peer_n,
        # the peer data's size is its fence slots' offset
        peers.bytes.nbytes,
        peers.rank,
        state.data_ptr(),
        *tail,
        epoch_off,
        torch.cuda.current_stream(),
    )
