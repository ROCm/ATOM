# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How a filtered renorm launch hands its pending slots on to the chain
launch's helper CTAs, which count their floors and finish them
(`pending_floor_helper_ctas`): one queue in `queue_parts` parts, a count
each, and each slot's done word.

Every slot CTA of a filtered renorm decides its slot; a pending one queues
itself in part ``slot % parts`` (`queue_if_pending_and_signal`: that part's
count's next value its position in the part, any order). The parts spread
the pending CTAs' count atomics over as many words, each on its own line:
the atomics on one word take their turns one after another, so a word takes
a part's share of the pending slots, as many parts as a wave has lanes (a
part's count a lane, `queued_ends`). Part ``k`` is ``queue[k *
queue_part_capacity, k * queue_part_capacity + count_k)``
(`queue_part_capacity`). The chain launch past the renorm reads the counts
whole (the launch boundary is the renorm's every decision), a helper the
parts' entries in a row, an entry's part found by one ballot over the
counts' running sums (`queue_entry`).

Each slot CTA also sets its slot's done word
(`queue_if_pending_and_signal`): `RENORMED` for a slot it finished, 0 for a
pending one, which the helpers raise by its tiles fine counted, then the one
finishing the slot to `slot_finished` once its outputs, stored at device
scope (`store_pending`), have landed (`post_arrival`). A request CTA of the chain reads its slots'
words with their outputs; a word other than `RENORMED` was pending,
whatever it reads now, so the outputs read with it may predate its finish:
the CTA waits for `slot_finished`, then reads them again past its own
caches (`wait_slots_done`).

Nothing a slot's floor or finish computes depends on its part or its place
in it: each reads and writes its slot's own words, so the bits are the same
in any arrival order.

The counts of one launch are a sync set (`FloorSync`): two sets, a filtered
launch counting in one while slot 0's CTA zeroes the other, which the next
filtered launch counts in (the host alternates them, `LaunchParity`), so the
chain launch past one reads its counts before the next zeroes them (stream
order), and no CTA of the zeroing launch reads the set it zeroes. A set also
holds the chain launch's takes: a count a phase of the helpers' units
(`taken_count_word`), each in a queue part's line beside its count, zeroed
with them.

A hand-off read within the launch that wrote it (the helpers' counts) is
read at device scope, past the per-XCD L2 that may hold an earlier launch's
line; one read past a launch boundary (the renorm's queue, done words and
the next launch's zeroed set) is a plain access (`hand_off.HandOffAccess`).
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    WITHIN_LAUNCH,
    HandOffAccess,
    store_hand_off,
)
from atom.model_ops.spec_sampling.verify.layout import Region
from atom.mono.device.lane_max import lane_min
from atom.mono.device.ops import (
    ballot,
    ld_dev,
    ld_f32,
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
from atom.mono.device.queue import word
from atom.mono.device.sync import _spin
from atom.mono.plan.layout import CACHE_LINE

# A queue part's count words (`FloorSync`): each on its own cache line.
_CACHE_LINE_WORDS = CACHE_LINE // 4
#: A slot's done word where the renorm launch finished it (module doc).
RENORMED = -1


def queue_parts(wave_size: int) -> int:
    """The queue's parts on a target of ``wave_size`` lanes (module doc): a
    count line each, a lane of a wave each; a sync set's lines
    (`FloorSync`)."""
    return wave_size


def slot_finished(num_tiles):
    """A pending slot's done word once its outputs are written (module doc):
    past its ``num_tiles`` fine-counted tiles, which its word counts first
    (`pending_floor_helper_ctas`)."""
    return num_tiles + 1


class LaunchParity:
    """Which of the two sync sets the next filtered launch on a scratch
    counts in (module doc): the host's one bit, held with the sync sets'
    scratch by its owner, flipped by each.

    Invariant: the verify runs eagerly, and each filtered launch flips the
    bit once (`take`, which refuses a graph capture)."""

    def __init__(self) -> None:
        self._next = 0

    def take(self) -> int:
        """This launch's set; the next launch takes the other. A graph replay
        would keep the captured set, so a capture is refused."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a filtered renorm launch takes its sync set from the host "
                "each launch: it cannot be captured into a CUDA graph"
            )
        taken = self._next
        self._next = 1 - taken
        return taken


class FloorSync(NamedTuple):
    """The launches' sync sets (module doc): each queue part's count, a set
    a launch (which one, `LaunchParity`); zero at first (`zero_floor_sync`),
    then each launch's for the next."""

    words: torch.Tensor  # [2, queue_parts * _CACHE_LINE_WORDS] int32


def floor_sync(wave_size: int) -> FloorSync:
    """The sync sets' region on a target of ``wave_size`` lanes."""
    words = queue_parts(wave_size) * _CACHE_LINE_WORDS
    return FloorSync(Region((2, words), torch.int32))


def zero_floor_sync(sync: FloorSync) -> None:
    """The sync sets of a new scratch zeroed, once (module doc)."""
    sync.words.zero_()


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


def taken_count_word(is_fine: bool):
    """The word of a sync set counting the helpers' takes of a phase's units
    (coarse, or fine where ``is_fine``; module doc): the second of a queue
    part's line, each phase on its own, zeroed with the counts
    (`queue_if_pending_and_signal`)."""
    return queued_count_word(int(is_fine)) + 1


def sync_sets(sync: FloorSync, taken: int) -> tuple[int, int]:
    """A filtered launch's sync set ``taken`` (`LaunchParity.take`) and the
    next launch's, as addresses (module doc)."""
    return sync.words[taken].data_ptr(), sync.words[1 - taken].data_ptr()


def _within_launch(access: HandOffAccess) -> bool:
    """Whether a floor hand-off ``access`` is read by CTAs of its writer's
    launch, else past a launch boundary; a floor's never crosses ranks."""
    assert access in (WITHIN_LAUNCH, ACROSS_LAUNCHES), access
    return access == WITHIN_LAUNCH


# Functions, not methods: a kernel's method call on a local inside a dynamic
# if makes FlyDSL carry the local through the if as its state.
def load_pending_i32(access: HandOffAccess, ptr, i):
    """Word ``i`` of a hand-off, read as ``access`` says: one another CTA of
    the launch stored (`store_pending`) at device scope, past this XCD's L2,
    which may hold the word from an earlier launch."""
    if _within_launch(access):
        return Int32(ld_dev(ptr, i))
    return ld_i32(ptr, i)


def load_pending_f32(access: HandOffAccess, ptr, i):
    """`load_pending_i32` of an fp32 word."""
    if _within_launch(access):
        return Int32(ld_dev(ptr, i)).bitcast(Float32)
    return ld_f32(ptr, i)


def store_pending(access: HandOffAccess, v, ptr, i):
    """Word ``i`` of a hand-off written as ``access`` says."""
    if _within_launch(access):
        store_hand_off(access, v, rsrc(ptr), i)
    else:
        bo.buffer_store(v, rsrc(ptr), i)


def _poll(addr):
    """The i32 at device address ``addr``, a relaxed agent-scope load: never
    hoisted out of a retry loop."""
    return fx.generic_load(
        word(addr), memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent"
    )


def compiler_fence_after_wait():
    """The hand-off loads past a point that saw their writers' arrival (a
    wait's end, or `signal_arrival`'s count) kept after it: a compiler
    fence, the loads being device scope (`load_pending_i32`), so no cache
    needs invalidating."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


@traced
def wait_for_count(addr, want, tid):
    """Every thread past the point where the count at ``addr`` reaches
    ``want`` (thread 0 polls); the counted CTAs' hand-offs then read by
    `load_pending_i32` within the launch."""
    if tid == 0:
        _spin(lambda: Int32(_poll(addr)), lambda count: count < want)
    gpu.barrier()
    compiler_fence_after_wait()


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


def _least_done(addrs, waits, finished):
    """A lane's least done word over its waited slots, ``finished`` where
    it waits on none."""
    least = Int32(finished)
    for addr, wait in zip(addrs, waits):
        least = fx.min(least, wait.select(Int32(_poll(addr)), Int32(finished)))
    return least


@traced
def wait_slots_done(done, slots, waits, finished, tid):
    """Every thread past the point where each waited slot's done word
    reaches ``finished`` (`slot_finished`): ``slots`` and ``waits`` lists
    over the groups of a wave's lanes
    (`chain_speculative_sampling_from_renorm.slot_lanes`), each lane of wave
    0 polling its slot of every group where that group's ``waits`` holds.
    Its finisher's device-scope stores then read afresh: this CTA's caches
    invalidated (an agent-scope acquire), so no line an earlier load of the
    launch brought in is read again (module doc)."""
    if tid < wave_of(None):
        addrs = [done + Int64(s) * 4 for s in slots]
        _spin(
            lambda: _least_done(addrs, waits, finished),
            lambda least: lane_min(least) < finished,
        )
    gpu.barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")


@traced
def queue_if_pending_and_signal(
    sync, sync_next, queue, done, pending, slot, queue_layout, tid
):
    """A slot CTA's last step (module doc): a pending slot queued in its
    part (``queue_layout``: the queue's parts, `queue_parts`, and each
    part's `queue_part_capacity`), the slot's ``done`` word set (0 pending,
    else `RENORMED`); slot 0's also zeroes the next launch's set, its counts
    and takes. Each is read past the launch boundary alone, so each is a
    plain store (`ACROSS_LAUNCHES`)."""
    num_queue_parts, entries_per_queue_part = queue_layout
    if slot == 0:
        if tid < num_queue_parts:
            store_pending(ACROSS_LAUNCHES, Int32(0), sync_next, queued_count_word(tid))
        for is_fine in (False, True):
            if tid == int(is_fine):
                store_pending(
                    ACROSS_LAUNCHES, Int32(0), sync_next, taken_count_word(is_fine)
                )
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


def queued_ends(sync, num_queue_parts: int, tid):
    """The parts' counts of the renorm launch past which this one runs, read
    across the launch boundary, summed in part order: lane ``k`` of a wave
    holds the entries of parts 0 to ``k``, the lanes past the parts every
    part's."""
    lane = tid % wave_of(None)
    count = ld_i32(sync, queued_count_word(fx.min(lane, num_queue_parts - 1)))
    return wave_prefix_dpp((lane < num_queue_parts).select(count, Int32(0)))


def queue_entry(queued_part_ends, queued_index, entries_per_queue_part):
    """Where the ``queued_index``-th of the queued slots, the parts' entries
    in a row, lies in the queue (``queued_part_ends``: `queued_ends`';
    ``entries_per_queue_part``: `queue_part_capacity`'s): its part the
    lanes whose entries end at or before it, one ballot."""
    part = popcount(ballot(queued_part_ends <= queued_index))
    first = (part > 0).select(readlane(queued_part_ends, fx.max(part - 1, 0)), Int32(0))
    return part * entries_per_queue_part + queued_index - first
