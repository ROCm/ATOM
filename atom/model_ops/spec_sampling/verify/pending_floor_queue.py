# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How a filtered renorm launch hands its pending slots on to the chain
launch's CTAs, which count their floors and finish them
(`pending_floor_helper_ctas`): one queue in `queue_parts` parts, a count
each, each slot's done word, each request's count of its slots not yet
finished, and each coarse unit's claim.

Every slot CTA of a filtered renorm decides its slot; a pending one queues
itself in part ``slot % parts`` (`queue_if_pending_and_signal`: that part's
count's next value its position in the part, any order). The parts spread
the pending CTAs' count atomics over as many words, each on its own line:
the atomics on one word take their turns one after another, so a word takes
a part's share of the pending slots, as many parts as a wave has lanes (a
part's count a lane, `queued_part_counts`). Part ``k`` is ``queue[k *
queue_part_capacity, k * queue_part_capacity + count_k)``
(`queue_part_capacity`). A CTA of the chain launch past the renorm reads the
counts whole (the launch boundary is the renorm's every decision, so they
hold for the whole launch, read again alike): whether any slot is queued
(`any_queued`), and the parts' entries in a row, an entry's part found by
one ballot over the counts' running sums (`queued_ends`, `queue_entry`).

Each slot CTA also sets its slot's done word
(`queue_if_pending_and_signal`): `RENORMED` for a slot it finished, 0 for a
pending one, which the floor units raise by the tiles they fine count, the
fine run making it whole finishing the slot, its outputs stored at device
scope (`store_pending`). A request CTA of the chain reads its slots' words
with their outputs; a word other than `RENORMED` was pending, whatever it
reads now, so the outputs read with it may predate its finish. No CTA waits for a
finish: the request CTA adds its pending slots to its request's word of
`FloorSync.num_unfinished_slots`, each finisher subtracts its slot once its
outputs have landed, one add each (`add_unfinished_slots`), and the one add
that brings the word back to zero -- the request CTA's where every finish
came first, else the last finisher's -- runs the request's chain, its
caches invalidated first so the finishers' outputs read afresh. Each
request's adds sum to zero: its word is zero again past the launch,
whatever the next launch's batch. A finisher leaves its units for its add
at once (`pending_floor_helper_ctas.run_floor_units`), the chain of a
request it closes run there, between its units, so no unit waits on a
chain and no chain on another CTA.

Each coarse unit has a claim word (`FloorSync.coarse_claims`), the one
record of which CTA counts it: a CTA counting the unit swaps the launch's
tag in (`queue.claim_unit`, the claims read and compared by `queue`'s
`load_unit_claims` / `first_unheld`), and only the one whose swap read
another value adds its counts. A coarse unit is held where it is claimed,
or where its ticket is taken: a CTA takes a ticket only to run its unit at
once (`pending_floor_helper_ctas`), so the take count (`load_taken_count`)
says which ticketed units are running. A fine unit waits for its slot's
coarse count only once every coarse unit of the slot is held, claiming and
counting any that is not itself (`wait_for_count_or_unheld`), so a wait is
only ever on a unit a running CTA holds, and a held unit is never counted
by another (only one no CTA holds yet is, its later runner then finding it
claimed). The tag is the host's count of the filtered launches plus one
(`FilteredLaunchCount`), so no launch zeroes a claim: a word holding an
earlier launch's tag is unclaimed.

Nothing a slot's floor or finish computes depends on its part or its place
in it: each reads and writes its slot's own words, so the bits are the same
in any arrival order.

The counts of one launch are a sync set (`FloorSync`): two sets, a filtered
launch counting in one while slot 0's CTA zeroes the other, which the next
filtered launch counts in (the host alternates them by its count's
parity, `FilteredLaunchCount`), so the chain launch past one reads its
counts before the next zeroes them (stream order), and no CTA of the
zeroing launch reads the set it zeroes. A set also holds the chain launch's
take count, its CTAs' tickets (`TAKEN_COUNT_WORD`), in the first queue
part's line beside its count, zeroed with them.

A hand-off read within the launch that wrote it (the units' counts, the
claims) is read at device scope, past the per-XCD L2 that may hold an
earlier launch's line; one read past a launch boundary (the renorm's queue,
done words and the next launch's zeroed set) is a plain access
(`hand_off.HandOffAccess`). A finished slot's outputs are the one
exception: the request's chain reads them as plain loads, past the acquire
of the add that closed the request.
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.verify.layout import (
    PENDING_RECORD_HEAD,
    THREADS,
    PendingRecord,
    Region,
    pending_record_words,
    q_entries_per_thread_for,
)
from atom.mono.device.hand_off import (
    ACROSS_LAUNCHES,
    WITHIN_LAUNCH,
    HandOffAccess,
    load_for,
    load_hand_off,
    load_hand_off_at,
    load_word_run,
    store_for,
    word_runs,
    words_as_f32,
)
from atom.mono.device.ops import (
    ballot,
    keep_issued,
    ld_i32,
    popcount,
    readlane,
    rsrc,
    traced,
    uniform,
    vector_memory_landed,
    wave_of,
    wave_prefix_dpp,
)
from atom.mono.device.pointers import g_ptr
from atom.mono.device.queue import first_unheld, load_unit_claims
from atom.mono.device.sync import _spin
from atom.mono.plan.layout import CACHE_LINE

# A queue part's count words (`FloorSync`): each on its own cache line.
_CACHE_LINE_WORDS = CACHE_LINE // 4
#: A slot's done word where the renorm launch finished it (module doc).
RENORMED = -1
#: The word of a sync set counting the chain launch's tickets (module doc;
#: `pending_floor_helper_ctas`): the second of the first queue part's line
#: (`queued_count_word`), zeroed with the counts
#: (`queue_if_pending_and_signal`).
TAKEN_COUNT_WORD = 1


def queue_parts(wave_size: int) -> int:
    """The queue's parts on a target of ``wave_size`` lanes (module doc): a
    count line each, a lane of a wave each; a sync set's lines
    (`FloorSync`)."""
    return wave_size


class FilteredLaunch(NamedTuple):
    """A filtered launch's place in its scratch's count
    (`FilteredLaunchCount.take`)."""

    #: The sync set it counts in (module doc); the next launch's the other.
    sync_set: int
    #: The tag its CTAs claim its coarse units with (`queue.claim_unit`):
    #: nonzero, and no earlier launch's.
    launch_tag: int


#: An unfiltered launch's stand-in: it reads no sync set and claims nothing.
UNFILTERED_LAUNCH = FilteredLaunch(0, 0)


class FilteredLaunchCount:
    """The filtered launches on a scratch so far (module doc): the host's
    count, held with the sync sets' scratch by its owner, moved on by each.

    Invariant: the verify runs eagerly, and each filtered launch takes the
    count once (`take`, which refuses a graph capture)."""

    def __init__(self) -> None:
        self._count = 0

    def take(self) -> FilteredLaunch:
        """This launch's sync set, the count's parity, and its tag, the count
        plus one; the next launch takes the next count. A graph replay would
        keep the captured ones, so a capture is refused."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a filtered renorm launch takes its sync set and tag from the "
                "host each launch: it cannot be captured into a CUDA graph"
            )
        count = self._count
        self._count = count + 1
        return FilteredLaunch(count & 1, count + 1)


class FloorSync(NamedTuple):
    """The launches' sync words (module doc): the sync sets, each queue
    part's count and the take count, a set a launch (which one,
    `FilteredLaunchCount`), each zeroed by one launch for the next; each
    request's slots not yet finished, back at zero past each chain launch;
    and the coarse units' claims, never zeroed past the first time, a
    launch's own tag telling its claims apart. All zero at first
    (`zero_floor_sync`)."""

    words: torch.Tensor  # [2, queue_parts * _CACHE_LINE_WORDS] int32
    #: [num_slots] int32: a request's pending slots its request CTA added
    #: less those finished (`add_unfinished_slots`), a word a request: a
    #: verify's requests, at most its slots, take the leading words.
    num_unfinished_slots: torch.Tensor
    #: [num_slots * num_tiles] int64: a coarse unit's claim, the tag of the
    #: launch that last claimed it (`queue.claim_unit`), a word a unit of
    #: a launch's coarse phase in its order: a slot's units at most its
    #: tiles.
    coarse_claims: torch.Tensor


def floor_sync(wave_size: int, num_slots: int, num_tiles: int) -> FloorSync:
    """The sync words of verifies of up to ``num_slots`` slots of
    ``num_tiles`` tiles on a target of ``wave_size`` lanes."""
    words = queue_parts(wave_size) * _CACHE_LINE_WORDS
    return FloorSync(
        Region((2, words), torch.int32),
        Region((num_slots,), torch.int32),
        Region((num_slots * num_tiles,), torch.int64),
    )


def zero_floor_sync(sync: FloorSync) -> None:
    """The sync words of a new scratch zeroed, once (module doc): no
    launch's tag is zero, so every coarse unit starts unclaimed."""
    sync.words.zero_()
    sync.num_unfinished_slots.zero_()
    sync.coarse_claims.zero_()


def queue_part_capacity(num_slots, num_queue_parts):
    """The entries a queue part has room for: every slot of one part's
    residue among ``num_slots`` (host ints or device values alike)."""
    return (num_slots + num_queue_parts - 1) // num_queue_parts


def queue_words(num_slots: int, wave_size: int) -> int:
    """The queue's words for ``num_slots`` slots in the parts of a target
    of ``wave_size`` lanes (`queue_parts`)."""
    num_queue_parts = queue_parts(wave_size)
    return num_queue_parts * queue_part_capacity(num_slots, num_queue_parts)


def queued_count_word(part):
    """The word of a sync set counting the slots queue part ``part`` holds."""
    return part * _CACHE_LINE_WORDS


def sync_sets(sync: FloorSync, taken: int) -> tuple[int, int]:
    """A filtered launch's sync set ``taken`` (`FilteredLaunch.sync_set`) and
    the next launch's, as addresses (module doc)."""
    return sync.words[taken].data_ptr(), sync.words[1 - taken].data_ptr()


# Functions, not methods: a kernel's method call on a local inside a dynamic
# if makes FlyDSL carry the local through the if as its state.
def load_pending_i32(access: HandOffAccess, ptr, i):
    """Word ``i`` of a pending hand-off at the reader's scope."""
    return Int32(load_for(access, rsrc(ptr), i, 1))


def load_pending_f32(access: HandOffAccess, ptr, i):
    """Read one fp32 value at word index ``i``. In-launch reads load an i32 at
    the reader's scope and bitcast it, preserving the stored bits."""
    if access == ACROSS_LAUNCHES:
        return Float32(load_for(access, rsrc(ptr), i, 1, dtype=T.f32))
    return load_pending_i32(access, ptr, i).bitcast(Float32)


def store_pending(access: HandOffAccess, v, ptr, i):
    """Word ``i`` of a hand-off written as ``access`` says (``v`` a vector:
    its words from ``i`` on)."""
    store_for(access, v, rsrc(ptr), i)


def _record_logits(ptr, at):
    """The thread-independent byte address past the record header."""
    return ptr + Int64(at + PENDING_RECORD_HEAD) * 4


@traced
def store_pending_slot(
    slot,
    m,
    record: dict,
    logits,
    work,
    num_q_candidates: int,
    tid,
    access,
    queue_pending: bool,
):
    """Publish the slot maximum and record using the finish reader's
    access. Only queued slots also initialize the coarse floor counters."""
    at = slot * pending_record_words(num_q_candidates)
    if tid == 0:
        store_pending(access, m, work["row_max_out"], slot)
        for field, v in record.items():
            store_pending(access, v, work["pending_record"], at + field)
        if const_expr(queue_pending):
            store_pending(access, Int32(0), work["coarse_done"], slot)
    logits_at = _record_logits(work["pending_record"], at)
    first = tid * len(logits)
    for e, width in word_runs(len(logits)):
        if const_expr(width == 1):
            store_pending(access, logits[e], logits_at, first + e)
        else:
            words = fx.Vector.from_elements(logits[e : e + width])
            store_pending(access, words, logits_at, first + e)
    if const_expr(queue_pending):
        k = slot * THREADS + tid
        store_pending(access, Int32(0), work["coarse_count"], k)
        store_pending(access, Int32(0), work["coarse_mass"], 2 * k)
        store_pending(access, Int32(0), work["coarse_mass"], 2 * k + 1)


def load_pending_record(access: HandOffAccess, ptr, slot, num_q_candidates: int, tid):
    """Read the record header and this thread's logits at the same scope."""
    at = slot * pending_record_words(num_q_candidates)
    head = {field: load_pending_i32(access, ptr, at + field) for field in PendingRecord}
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    logits = load_word_run(
        access,
        rsrc(_record_logits(ptr, at)),
        tid * q_entries_per_thread,
        q_entries_per_thread,
    )
    return head, words_as_f32(logits)


def compiler_fence_after_wait():
    """The hand-off loads past a point that saw their writers' arrival (a
    wait's end, or `signal_arrival`'s count) kept after it: a compiler
    fence, the loads being device scope (`load_pending_i32`), so no cache
    needs invalidating."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


@traced
def signal_arrival(addr, tid, flag, count):
    """This CTA's hand-offs (`hand_off.store_hand_off` stores, device-scope
    atomics) landed, then ``count`` added at ``addr`` (thread 0): -> the
    count before it, in every thread. Every wave waits for its own stores
    before the barrier: the count may not overtake them (`sync.publish`);
    no cache is written back, the stores went past it. The count is
    uniform: a branch on it is a scalar branch, barriers past it in no
    divergent region. For a CTA that needs to know whether it arrived last
    (it then finishes what the count closes); one that does not posts its
    arrival (`post_arrival`)."""
    vector_memory_landed()
    gpu.barrier()
    if tid == 0:
        fx.ptr_store(
            fx.llvm.atomic_add(g_ptr(addr), Int32(count), syncscope="agent"), flag
        )
    gpu.barrier()
    return uniform(fx.ptr_load(flag))


@traced
def post_arrival(addr, tid, count=1):
    """`signal_arrival` without the count before it: the same hand-offs
    landed past the same barrier, then ``count`` added at ``addr`` (thread
    0) by an atomic whose result no thread waits for. A reader of the
    count sees it as it would `signal_arrival`'s."""
    vector_memory_landed()
    gpu.barrier()
    if tid == 0:
        fx.llvm.atomic_add(g_ptr(addr), Int32(count), syncscope="agent")


def was_pending(done_word):
    """Whether a slot's done word, as read at any point of the chain launch,
    says the renorm left the slot pending (module doc)."""
    return done_word != RENORMED


def _request_word(num_unfinished_slots, request):
    """Request ``request``'s word of `FloorSync.num_unfinished_slots` (at
    device address ``num_unfinished_slots``)."""
    return num_unfinished_slots + Int64(request) * 4


def _acquire_finishes():
    """The finishers' device-scope stores read afresh past this point: this
    CTA's caches invalidated (an agent-scope acquire), so no line an earlier
    load of the launch brought in is read again (module doc)."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")


@traced
def add_unfinished_slots(num_unfinished_slots, request, num_slots, tid, flag):
    """``num_slots`` added to request ``request``'s word (thread 0; module
    doc): a request CTA's pending slots, or -1, a finisher's slot taken off
    once its outputs have landed (`pending_floor_helper_ctas.run_floor_units`
    leaves its units with them landed, before this add). -> whether the add
    brought the word back to zero, in every thread through LDS ``flag``: this
    CTA then runs the request's chain, past `_acquire_finishes`. The add
    waits on nothing issued before it: the caller's reads of what no CTA of
    the launch writes go out first, their round trips beside its own."""
    if tid == 0:
        fx.ptr_store(
            fx.llvm.atomic_add(
                g_ptr(_request_word(num_unfinished_slots, request)),
                Int32(num_slots),
                syncscope="agent",
            ),
            flag,
        )
    gpu.barrier()
    closes = uniform(fx.ptr_load(flag)) + num_slots == 0
    if closes:
        _acquire_finishes()
    return closes


def load_taken_count(sync):
    """The launch's take count (`TAKEN_COUNT_WORD` of the sync set at device
    address ``sync``): the tickets taken so far, every one of them a CTA's
    running unit (`pending_floor_helper_ctas`). Read as a hand-off of the
    launch (`WITHIN_LAUNCH`), issued where called."""
    return Int32(load_hand_off(WITHIN_LAUNCH, rsrc(sync), TAKEN_COUNT_WORD, 1))


@traced
def wait_for_count_or_unheld(addr, want, unit_claims, launch_tag, tickets, tid, flag):
    """A fine unit's wait (module doc): -> the index, among its slot's
    coarse units, of the first no CTA holds (`queue.first_unheld`), in every
    thread through LDS ``flag``, for the caller to claim and count; else -1,
    every thread past
    the point where the count at ``addr`` reaches ``want`` (thread 0 polls),
    the counted CTAs' hand-offs then read by `load_pending_i32` within the
    launch. ``unit_claims``: `queue.load_unit_claims`' ``(coarse_claims,
    first_unit, num_units, num_tiles)``, the slot's units, at most its
    tiles; ``tickets``: ``(num_own_units, sync)``, the units past the
    helpers' own a ticket each and the sync set holding their take count
    (`load_taken_count`).

    The first wave alone reads and compares the claims, thread 0's first
    poll issued past them before either is waited on, so a slot whose units
    are held costs the wait no extra round trip. The take count, a word
    every other CTA takes tickets from, is read by that wave alone and only
    where the first unclaimed unit is a ticket's (a helper's own is unheld
    outright, and past a ticket's unit every unit of the slot is a
    ticket's): read that late it can only find more units held, each
    running all the same (`pending_floor_helper_ctas`).

    Every wave's loads issued before the wait have landed when it returns:
    each wave waits for its own before the barrier (as `signal_arrival`),
    the first wave's already landed under its waits on the claims and the
    poll, the others' waiting there on the first wave's round trips anyway.
    Whatever the caller runs next -- the unit returned, or its own count --
    inherits no load in flight."""
    coarse_claims, first_unit, num_units, num_tiles = unit_claims
    num_own_units, sync = tickets
    if tid < wave_of(None):
        claims = load_unit_claims(coarse_claims, first_unit, num_units, num_tiles, tid)
        keep_issued()
        count = Int32(0)
        if tid == 0:
            count = load_hand_off_at(WITHIN_LAUNCH, addr)
        keep_issued()
        unheld = first_unheld(claims, launch_tag)
        if (unheld >= 0) & (first_unit + unheld >= num_own_units):
            unheld = first_unheld(
                claims, launch_tag, (num_own_units, load_taken_count(sync))
            )
        if tid == 0:
            if (unheld < 0) & (count < want):
                _spin(lambda: load_hand_off_at(WITHIN_LAUNCH, addr), lambda c: c < want)
            fx.ptr_store(unheld, flag)
    vector_memory_landed()
    gpu.barrier()
    first = uniform(fx.ptr_load(flag))
    if first < 0:
        compiler_fence_after_wait()
    return first


@traced
def queue_if_pending_and_signal(
    sync, sync_next, queue, done, pending, slot, queue_layout, tid
):
    """A slot CTA's last step (module doc): a pending slot queued in its
    part (``queue_layout``: the queue's parts, `queue_parts`, and each
    part's `queue_part_capacity`), the slot's ``done`` word set (0 pending,
    else `RENORMED`); slot 0's also zeroes the next launch's set, its counts
    and its take count. Each is read past the launch boundary alone, so each
    is a plain store (`ACROSS_LAUNCHES`)."""
    num_queue_parts, entries_per_queue_part = queue_layout
    if slot == 0:
        if tid < num_queue_parts:
            store_pending(ACROSS_LAUNCHES, Int32(0), sync_next, queued_count_word(tid))
        if tid == 0:
            store_pending(ACROSS_LAUNCHES, Int32(0), sync_next, TAKEN_COUNT_WORD)
    if tid == 0:
        if pending != 0:
            part = slot % num_queue_parts
            queued_index = fx.llvm.atomic_add(
                g_ptr(sync + queued_count_word(part) * 4), Int32(1), syncscope="agent"
            )
            store_pending(
                ACROSS_LAUNCHES,
                slot,
                queue,
                part * entries_per_queue_part + queued_index,
            )
        store_pending(
            ACROSS_LAUNCHES,
            (pending != 0).select(Int32(0), Int32(RENORMED)),
            done,
            slot,
        )


def queued_part_counts(sync, num_queue_parts: int, tid):
    """The parts' counts of the renorm launch past which this one runs, read
    across the launch boundary (module doc), issued and not yet used: lane
    ``k`` of a wave holds part ``k``'s, the lanes past the parts none."""
    lane = tid % wave_of(None)
    count = ld_i32(sync, queued_count_word(fx.min(lane, num_queue_parts - 1)))
    return (lane < num_queue_parts).select(count, Int32(0))


def any_queued(queued_counts):
    """Whether the renorm launch queued any slot (``queued_counts``:
    `queued_part_counts`'), uniform."""
    return ballot(queued_counts != 0) != 0


def queued_ends(queued_counts):
    """The parts' counts (``queued_counts``: `queued_part_counts`') summed in
    part order: lane ``k`` of a wave holds the entries of parts 0 to ``k``,
    the lanes past the parts every part's."""
    return wave_prefix_dpp(queued_counts)


def queue_entry(queued_part_ends, queued_index, entries_per_queue_part):
    """Where the ``queued_index``-th of the queued slots, the parts' entries
    in a row, lies in the queue (``queued_part_ends``: `queued_ends`';
    ``entries_per_queue_part``: `queue_part_capacity`'s): its part the
    lanes whose entries end at or before it, one ballot."""
    part = popcount(ballot(queued_part_ends <= queued_index))
    first = (part > 0).select(readlane(queued_part_ends, fx.max(part - 1, 0)), Int32(0))
    return part * entries_per_queue_part + queued_index - first
