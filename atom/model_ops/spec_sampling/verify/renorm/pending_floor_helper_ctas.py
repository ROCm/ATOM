# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The chain launch's floor units: every CTA of a filtered verify's chain
launch -- a request CTA past its requests, a helper CTA at once -- counts
the floors of the slots the renorm launch queued (`pending_floor_queue`;
the counts `floor_bin_counts`') and finishes them.

A CTA reads the queue's counts past the renorm's launch boundary
(`read_queued_counts`, `pending_floor_queue.queued_part_counts`), none
queued leaving at once (`pending_floor_queue.any_queued`), then runs units
one at a time until none is left: every queued slot's coarse
counts, then their fine counts, each phase slot by slot (the queue's entry,
then its tiles), a unit as many of a slot's tiles as the phase's tiles over
the helpers, one to `MAX_RUN_TILES` (`tiles_per_unit`: few queued tiles
spread over every helper, many taken a few at once). Helper ``h`` holds
unit ``h`` of each phase where the phase has one; every unit past the
helpers is taken by a ticket, one atomic add to the launch's sync set's
take count (`pending_floor_queue.TAKEN_COUNT_WORD`): the coarse units'
tickets first, the fine units' past them (`run_floor_units`). A CTA takes a
ticket only to run its unit at once: past its own units, and past its add
and chain where its last unit finished a slot, so a taken ticket is always
a running unit (which the fine units' waits rely on,
`pending_floor_queue.wait_for_count_or_unheld`). It takes a first ticket
where its index in the launch is below the number of tickets, and another
past each ticket's unit while its last was not the last ticket: with no
more units than helpers, none is taken. A CTA that is ahead takes more, so every
CU's CTAs end together whatever order they were dispatched in or how fast
each runs beside the others; which CTA counts a tile changes none of its
sums (the coarse ones integer adds, the fine ones stored a tile).

A unit runs a slot's tiles together: the slot's logits, max and its
request's ``log2(e) / T`` read once, the coarse bins summed over the run in
LDS and added once, the floor bin found once, and a run announced once (the
slot's ``coarse_done`` and ``done`` raised by its tiles, the renorm's
`top_k_top_p_renorm_from_tile_stats._queue_pending_slot` and
`pending_floor_queue.queue_if_pending_and_signal` having zeroed them); a
fine run reads its slot's max, Z (its record's, `layout.PendingRecord`),
filters and logits before it waits for the slot's coarse count to be whole.
The fine run that makes a slot's fine count whole finishes the slot
(``finish``: `top_k_top_p_renorm_from_tile_stats.finish_pending_slot`,
from the slot's record, its floor counts and its stored q), no further
wait between the count and the finish; its CTA then leaves its units with
the slot's outputs landed (`run_floor_units`), for the chain kernel to take
the slot off its request's unfinished slots and run the request's chain
where it was the last (`pending_floor_queue.add_unfinished_slots`), then
goes on with them, nothing of them held across the chain.

The one wait, a fine unit's on its slot's coarse count, is on CTAs that
are running. A coarse unit's counts are added by the one CTA that claims
it (`queue.claim_unit`) -- its helper, its ticket's taker, or the CTA of a
fine unit of its slot that found no CTA holding it -- each counting the
unit at once, waiting on nothing. A fine unit waits only once every coarse
unit of its slot is held (claimed, or its ticket taken, so running); where
one is not, the CTA counts that one first, then runs the fine unit again
(`pending_floor_queue.wait_for_count_or_unheld`). So no wait depends on
which CTAs of the launch are resident or in what order they were
dispatched (`layout.chain_grid` sizes the grid for speed alone). A
coarse unit's claim is swapped in before its slot is read, the slot read's
one wait covering both round trips; the claim is read past the unit's last
tile.
"""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, as_ir_value

from atom.model_ops.spec_sampling.hand_off import ACROSS_LAUNCHES
from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    request_filter_words,
    request_span_words,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import (
    HIST_WORDS,
    KEYS_PER_BIN,
    MAX_RUN_TILES,
    FilterArgs,
    FineOut,
    FloorBinOut,
    accumulate_coarse_counts,
    coarse_bins,
    coarse_totals,
    find_floor_bin,
    fine_bins,
    load_coarse_bin,
    reduce_scratch_words,
    slot_bounds,
    store_fine_counts,
    store_floor_bin,
    tile_below_bin,
    zero_hist,
)
from atom.model_ops.spec_sampling.verify.layout import (
    THREADS,
    PendingRecord,
    cta_waves,
    mass_frac_bits,
)
from atom.model_ops.spec_sampling.verify.logits import (
    max_key,
    slot_span_and_logits_base_from_words,
    tile_read,
    tile_words,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    TAKEN_COUNT_WORD,
    compiler_fence_after_wait,
    load_pending_f32,
    load_pending_i32,
    post_arrival,
    queue_entry,
    queue_part_capacity,
    queue_parts,
    queued_ends,
    queued_part_counts,
    signal_arrival,
    wait_for_count_or_unheld,
)
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import (
    HELPER_COARSE_ARGS,
    HELPER_FINE_ARGS,
    HELPER_LOOP_ARGS,
    logits_args,
)
from atom.mono.device.ops import (
    keep_issued,
    ld_f32,
    pin_tid,
    readlane,
    traced,
    uniform,
    uniform_f32,
    vector_memory_landed,
    wave_of,
)
from atom.mono.device.pointers import scalar_load
from atom.mono.device.queue import claim_unit, take_shared, word

#: Waves a SIMD a build with helpers is compiled to hold (its VGPRs capped
#: to them, where its LDS holds as many): its CTAs a CU at most
#: (`layout.chain_grid` takes the build's own).
HELPER_OCCUPANCY = 3
#: Tiles of a coarse run whose loads are in flight together.
COARSE_TILES_PER_READ_GROUP = 4
#: Tiles of a fine run whose loads are in flight together.
FINE_TILES_PER_READ_GROUP = 2
#: The chain launch's own arguments a CTA's units read beside the renorm's
#: (`kernel_args.HELPER_LOOP_ARGS`): its batch size, the coarse units'
#: claims and the launch's tag (`pending_floor_queue.FloorSync`,
#: `pending_floor_queue.FilteredLaunch`).
FLOOR_UNIT_ARGS = ("batch_size", "coarse_claims", "launch_tag")


@functools.cache
def helper_smem(wave_size: int):
    """A helper's LDS beside the renorm's own (`renorm_smem`), which its
    finish uses, on a target of ``wave_size`` lanes."""

    @fx.struct
    class HelperSmem:
        #: A fine tile's ids a bin (`floor_bin_counts.HIST_WORDS`).
        fine_counts: fx.Array[Int32, HIST_WORDS, 16]
        #: A coarse run's ids and mass a bin, packed
        #: (`floor_bin_counts.coarse_bins`).
        coarse_counts: fx.Array[Int64, HIST_WORDS, 16]
        #: The floor bin's scans (`floor_bin_counts.reduce_scratch_words`).
        red: fx.Array[Int32, reduce_scratch_words(wave_size), 16]
        #: Each wave's p above the floor bin.
        above: fx.Array[Float32, cta_waves(wave_size), 16]
        #: An announcement's and a take's flag
        #: (`pending_floor_queue.signal_arrival`, `queue.take_shared`), each
        #: written past a barrier after the last one's reads.
        flag: fx.Array[Int32, 1, 16]
        #: Whether a coarse unit's claim is this CTA's, for every thread
        #: (`_count_coarse_bins_for_slot`). Unlike ``flag``, written before
        #: the barrier its readers pass, with no barrier first: a word of
        #: its own, whose last readers are past the unit's first barrier.
        claim: fx.Array[Int32, 1, 16]
        #: A fine unit's first coarse unit no CTA holds, for every thread
        #: (`pending_floor_queue.wait_for_count_or_unheld`), written as
        #: ``claim`` is, with no barrier first: its previous readers have
        #: passed a unit's barriers since.
        unheld: fx.Array[Int32, 1, 16]

    return HelperSmem


class HelperLds(NamedTuple):
    """A helper's LDS (`helper_smem`) as pointers."""

    fine_counts: object
    coarse_counts: object
    red: object
    above: object
    flag: object
    claim: object
    unheld: object


def helper_lds(sm) -> HelperLds:
    """``sm``, a `helper_smem` allocated, as pointers."""
    return HelperLds(
        sm.fine_counts.ptr,
        sm.coarse_counts.ptr,
        sm.red.ptr,
        sm.above.ptr,
        sm.flag.ptr,
        sm.claim.ptr,
        sm.unheld.ptr,
    )


class HelperBuild(NamedTuple):
    """A helper's build constants and its thread."""

    slots_per_req: int
    geometry: object
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    #: The thread index, pinned again at the start of each unit and of the
    #: units' loop (`_with_pinned_thread`).
    tid: object
    #: The logits' format (`layout.LogitFormat`), a 16-bit one: the counts'.
    fmt: object
    #: A pending slot's record's words (`layout.pending_record_words`).
    record_words: int


def _with_pinned_thread(build: HelperBuild) -> HelperBuild:
    """``build`` with its thread pinned here (`ops.pin_tid`): the lane math
    on it built where it is used, none hoisted out of the loop around it --
    the floor units' and the chains' between them (`run_floor_units`)."""
    return build._replace(tid=pin_tid(build.tid, THREADS))


def tiles_per_unit(num_queued_slots, num_tiles, num_helpers):
    """Tiles a unit holds when ``num_queued_slots`` slots of ``num_tiles``
    tiles are shared by ``num_helpers`` helpers: a phase's tiles over the
    helpers, at least one, at most `MAX_RUN_TILES` (a unit one run) --
    every helper a unit while the tiles are few, a unit's take and
    announcement spread over more tiles while they are many."""
    each = (num_queued_slots * num_tiles + num_helpers - 1) // num_helpers
    return fx.min(fx.max(each, Int32(1)), Int32(MAX_RUN_TILES))


def _group_reads(
    base,
    tile,
    tile_in_run,
    num_run_tiles,
    tiles_per_read_group: int,
    build: HelperBuild,
    vocab_shard_stride,
    vocab_size,
):
    """The loads of a run's tiles ``tile_in_run .. tile_in_run +
    tiles_per_read_group - 1`` issued together: each ``(read, words,
    live)``, a tile past the run's ``num_run_tiles`` (not live) reading the
    run's last tile again."""
    reads = []
    for g in range_constexpr(tiles_per_read_group):
        read_tile = tile + fx.min(tile_in_run + g, num_run_tiles - 1)
        read = tile_read(
            base, read_tile, build.geometry, vocab_shard_stride, vocab_size, build.fmt
        )
        reads.append(
            (
                read,
                tile_words(read, build.tid, build.fmt)[0],
                tile_in_run + g < num_run_tiles,
            )
        )
    # no tile's loads sunk into the branch that reads them (`tile_below_bin`'s)
    keep_issued()
    return reads


def _issued_together(*values):
    """``values``, each a load's per-lane word issued and not yet read, back
    through one empty asm that takes them all, each output tied to its
    input: every reader of any of them comes past the issue of every one,
    one wait for them all -- a data dependence, which instruction selection
    and the scheduler keep, a reverted schedule too, where a load's reader
    could otherwise sit between two loads (the second's round trip after the
    first's). Unlike `keep_issued`, a memory clobber no memory operation
    crosses, it adds these data edges alone."""
    operands = [as_ir_value(v) for v in values]
    count = len(operands)
    tied = llvm.inline_asm(
        llvm.StructType.get_literal([v.type for v in operands]),
        operands,
        "",
        ",".join(["=v"] * count + [str(i) for i in range(count)]),
    )
    return tuple(
        type(v)(llvm.extractvalue(operand.type, tied, [i]))
        for i, (v, operand) in enumerate(zip(values, operands))
    )


@traced
def _count_coarse_bins_for_slot(
    lds: HelperLds, slot, tile, num_run_tiles, args, claim, build: HelperBuild
):
    """Tiles ``tile .. tile + num_run_tiles - 1`` of a slot's coarse count, their ids
    added to the same LDS bins (zeroed once, no barrier between the tiles),
    summed over the copies once and added to the slot's where the unit's
    claim is this CTA's (module doc): -> whether it was, in every thread.
    ``args``: `HELPER_COARSE_ARGS` by name (or more); ``claim``: thread 0's
    word before its swap (`queue.claim_unit`) and the launch's tag. The
    slot's request's span words, the slot's max and the request's
    temperature are issued together (`_issued_together`)."""
    claimed_before, launch_tag = claim
    tid = build.tid
    hist = lds.coarse_counts
    req_idx = slot // build.slots_per_req
    issued = (
        *request_span_words(args["cu_num_draft_tokens"], req_idx),
        load_pending_f32(ACROSS_LAUNCHES, args["row_max_out"], slot),
        ld_f32(args["temperatures"], req_idx),
    )
    # Zeroed before the tie: no reader of the words precedes these stores,
    # so they issue under a round trip.
    zero_hist(hist, tid, Int64(0))
    below, end, row_max, temperature = _issued_together(*issued)
    _, base = slot_span_and_logits_base_from_words(
        slot, (below, end), logits_args(args), build.slots_per_req, build.fmt
    )
    m = uniform_f32(row_max)
    scale = exp2_scale(uniform_f32(temperature))
    top = max_key(m, build.fmt)
    frac_bits = mass_frac_bits(build.geometry.vocab_size)
    gpu.barrier()
    tile_in_run = Int32(0)
    while tile_in_run < num_run_tiles:
        for read, words, live in _group_reads(
            base,
            tile,
            tile_in_run,
            num_run_tiles,
            COARSE_TILES_PER_READ_GROUP,
            build,
            args["vocab_shard_stride"],
            args["vocab_size"],
        ):
            # A tile past the run adds nothing: not visited.
            if live:
                coarse_bins(hist, read, words, top, m, scale, tid, build.fmt, frac_bits)
        tile_in_run = tile_in_run + COARSE_TILES_PER_READ_GROUP
    if tid == 0:
        fx.ptr_store(
            (claimed_before != launch_tag).select(Int32(1), Int32(0)), lds.claim
        )
    gpu.barrier()
    claimed = uniform(fx.ptr_load(lds.claim)) != 0
    n, mass = coarse_totals(hist, tid)
    if claimed:
        accumulate_coarse_counts(
            slot, n, mass, args["coarse_count"], args["coarse_mass"], tid
        )
    return claimed


class _FineInputs(NamedTuple):
    """A fine unit's reads of its slot and its request (`_fine_inputs`),
    none waiting on the slot's coarse count."""

    row_max: object
    temperature: object
    z_f: object
    #: The slot's request's filter words (`request_filter_words`), its
    #: bounds made of them past the wait (`slot_bounds`).
    filter_words: object
    #: The slot's request's span words (`request_span_words`), the slot's
    #: token's first logit's address made of them past the wait
    #: (`slot_span_and_logits_base_from_words`).
    span_words: object


def _fine_inputs(slot, args, build: HelperBuild) -> _FineInputs:
    """A fine unit's `_FineInputs`, ``args`` `HELPER_FINE_ARGS` by name:
    read before the unit waits for the slot's coarse count, so its wait
    covers their round trips; made uniform past it."""
    req_idx = slot // build.slots_per_req
    filters = FilterArgs(*(args[n] for n in FilterArgs._fields))
    return _FineInputs(
        load_pending_f32(ACROSS_LAUNCHES, args["row_max_out"], slot),
        ld_f32(args["temperatures"], req_idx),
        load_pending_f32(
            ACROSS_LAUNCHES,
            args["pending_record"],
            slot * build.record_words + PendingRecord.Z,
        ),
        request_filter_words(
            req_idx, *filters, build.has_per_req_top_k, build.has_per_req_top_p
        ),
        request_span_words(args["cu_num_draft_tokens"], req_idx),
    )


@traced
def _count_fine_bins_for_slot(
    lds: HelperLds,
    slot,
    tile,
    num_run_tiles,
    args,
    inputs: _FineInputs,
    build: HelperBuild,
):
    """Tiles ``tile .. tile + num_run_tiles - 1`` of a slot's fine count
    past its whole coarse count, the floor bin found once
    (`find_floor_bin`), ``args`` `HELPER_FINE_ARGS` by name, ``inputs`` its
    `_fine_inputs`; the run holding tile 0 stores the floor bin and the ids
    above it."""
    tid = build.tid
    lane = tid % wave_of(None)
    wave = tid // wave_of(None)
    hist = lds.fine_counts
    coarse_bin = load_coarse_bin(slot, args["coarse_count"], args["coarse_mass"], tid)
    _, base = slot_span_and_logits_base_from_words(
        slot, inputs.span_words, logits_args(args), build.slots_per_req, build.fmt
    )
    top_k, top_p = slot_bounds(inputs.filter_words)
    row_max = uniform_f32(inputs.row_max)
    scale = exp2_scale(uniform_f32(inputs.temperature))
    top = max_key(row_max, build.fmt)
    floor_bin, n_at, m_at = find_floor_bin(
        top,
        top_k,
        top_p,
        uniform_f32(inputs.z_f),
        coarse_bin,
        lds.red,
        (tid, lane, wave),
        build.geometry.vocab_size,
    )
    if (tile == 0) & (tid == floor_bin):
        out = FloorBinOut(
            args["floor_bin_ptr"], args["n_above_ptr"], args["mass_above_ptr"]
        )
        store_floor_bin(floor_bin, n_at, m_at, out, slot)
    lo = floor_bin * KEYS_PER_BIN
    first = slot * build.geometry.num_tiles + tile
    fine_out = FineOut(args["survivor_mass_out"], args["counts_ptr"])
    tile_in_run = Int32(0)
    while tile_in_run < num_run_tiles:
        # Each tile's max beside its loads: a tile wholly below the floor bin
        # is not visited (`tile_below_bin`). Written by an earlier launch and
        # uniform, so an s_load: no VGPR the tiles' loads wait to reuse.
        tile_maxes = [
            scalar_load(
                args["tile_max_ptr"]
                + Int64(first + fx.min(tile_in_run + g, num_run_tiles - 1)) * 4,
                Float32,
            )
            for g in range_constexpr(FINE_TILES_PER_READ_GROUP)
        ]
        for g, (read, words, live) in enumerate(
            _group_reads(
                base,
                tile,
                tile_in_run,
                num_run_tiles,
                FINE_TILES_PER_READ_GROUP,
                build,
                args["vocab_shard_stride"],
                args["vocab_size"],
            )
        ):
            zero_hist(hist, tid, Int32(0))
            gpu.barrier()
            counted = live & ~tile_below_bin(tile_maxes[g], top, lo, build.fmt)
            fine_bins(
                hist,
                lds.above,
                read,
                words,
                counted,
                lo,
                top,
                row_max,
                scale,
                tid,
                build.fmt,
            )
            if live:
                store_fine_counts(
                    hist, lds.above, fine_out, first + tile_in_run + g, tid
                )
            # The counts and sums read before the next tile writes them.
            gpu.barrier()
        tile_in_run = tile_in_run + FINE_TILES_PER_READ_GROUP


class _FloorUnits(NamedTuple):
    """A launch's floor units (`_floor_units`): a phase's units every queued
    slot's tiles, `tiles_per_unit` a unit, slot by slot (a slot's last unit
    takes its remaining tiles)."""

    #: The queue parts' running entry counts (`queued_ends`).
    queued_part_ends: object
    #: A queue part's entries (`pending_floor_queue.queue_part_capacity`).
    entries_per_queue_part: object
    units_per_slot: object
    tiles_in_unit: object
    #: A phase's units, every queued slot's.
    num_phase_units: object


@traced
def _coarse_unit(
    lds: HelperLds, unit, units: _FloorUnits, loop_args, args, build: HelperBuild
):
    """Coarse unit ``unit`` of `_floor_units` ``units``: its claim swapped
    (`queue.claim_unit`) before its slot is read, the slot's read waiting
    for both; its slot's tiles coarse counted, then, where the claim is this
    CTA's, its slot's coarse count raised by them; ``args``:
    `HELPER_COARSE_ARGS` by name (or more)."""
    build = _with_pinned_thread(build)
    launch_tag = loop_args["launch_tag"]
    claimed_before = Int64(0)
    if build.tid == 0:
        claimed_before = claim_unit(loop_args["coarse_claims"], unit, launch_tag)
    slot, tile, num_run_tiles = _phase_unit(unit, units, loop_args, build)
    claim = (claimed_before, launch_tag)
    if _count_coarse_bins_for_slot(lds, slot, tile, num_run_tiles, args, claim, build):
        post_arrival(
            loop_args["coarse_done"] + Int64(slot) * 4, build.tid, num_run_tiles
        )


@traced
def _fine_unit(
    lds: HelperLds,
    unit,
    units: _FloorUnits,
    num_own_units,
    loop_args,
    read_args,
    finish,
    build: HelperBuild,
):
    """Fine unit ``unit`` of `_floor_units` ``units``: past its slot's
    whole coarse count, its tiles fine counted; the run that makes the
    slot's fine count whole finishes the slot (``finish(slot)``). Where it
    finds a coarse unit of the slot no CTA holds (claimed, or its ticket
    taken: the units past ``num_own_units`` a ticket each) it counts
    nothing, the caller to count that unit, then run this one again (module
    doc), its inputs, unread, landed within the wait. -> ``(the unheld
    coarse unit, -1 for none; whether this run finished the slot; the
    slot)``."""
    build = _with_pinned_thread(build)
    tid = build.tid
    num_tiles = build.geometry.num_tiles
    units_per_slot = units.units_per_slot
    slot, tile, num_run_tiles = _phase_unit(unit, units, loop_args, build)
    args = read_args(HELPER_FINE_ARGS)
    inputs = _fine_inputs(slot, args, build)
    first_unit = unit // units_per_slot * units_per_slot
    unheld = wait_for_count_or_unheld(
        loop_args["coarse_done"] + Int64(slot) * 4,
        num_tiles,
        (loop_args["coarse_claims"], first_unit, units_per_slot, num_tiles),
        loop_args["launch_tag"],
        (num_own_units, loop_args["sync"]),
        tid,
        lds.unheld,
    )
    finishes = Int32(0)
    if unheld < 0:
        _count_fine_bins_for_slot(lds, slot, tile, num_run_tiles, args, inputs, build)
        done_at = loop_args["done"] + Int64(slot) * 4
        arrived = signal_arrival(done_at, tid, lds.flag, num_run_tiles)
        if arrived + num_run_tiles == num_tiles:
            finishes = Int32(1)
            compiler_fence_after_wait()
            finish(slot)
    return (unheld < 0).select(Int32(-1), first_unit + unheld), finishes, slot


def _floor_units(
    num_slots, num_helpers, queued_counts, build: HelperBuild
) -> _FloorUnits:
    """The launch's units (module doc), from the queue's counts the CTA read
    past the renorm's launch boundary (``queued_counts``:
    `read_queued_counts`').

    ``num_slots``: the renorm launch's slots, which size each queue part
    (`pending_floor_queue.queue_part_capacity`); ``num_helpers``: the
    launch's helper CTAs."""
    wave_size = wave_of(None)
    num_queue_parts = queue_parts(wave_size)
    num_tiles = build.geometry.num_tiles
    queued_part_ends = queued_ends(queued_counts)
    num_queued_slots = readlane(queued_part_ends, wave_size - 1)
    tiles_in_unit = tiles_per_unit(num_queued_slots, num_tiles, num_helpers)
    units_per_slot = (num_tiles + tiles_in_unit - 1) // tiles_in_unit
    return _FloorUnits(
        queued_part_ends,
        queue_part_capacity(num_slots, num_queue_parts),
        units_per_slot,
        tiles_in_unit,
        num_queued_slots * units_per_slot,
    )


def read_queued_counts(read_args, build: HelperBuild):
    """The renorm launch's queue counts, read past its launch boundary
    (`pending_floor_queue.queued_part_counts`: issued here, not yet used),
    which hold for the whole launch, so a CTA reads them again where it
    holds none. ``read_args``: `run_floor_units`'."""
    sync = read_args(("sync",))["sync"]
    return queued_part_counts(sync, queue_parts(wave_of(None)), build.tid)


#: A CTA's ticket before any is taken (`run_floor_units`): its own units
#: ahead, or past them.
OWN_UNITS_AHEAD = -1
PAST_OWN_UNITS = -2


def floor_start():
    """A CTA's ``(ticket, take_next)`` before its first `run_floor_units`: its
    own units ahead, no ticket yet and one to take past them."""
    return Int32(OWN_UNITS_AHEAD), Int32(1)


@traced
def run_floor_units(
    lds: HelperLds,
    cta,
    num_request_ctas,
    read_args,
    finish,
    floor_state,
    build: HelperBuild,
):
    """CTA ``cta``'s floor units (module doc) from ``floor_state`` on until
    it finishes a slot or none is left, the launch's first
    ``num_request_ctas`` CTAs its request CTAs and the rest its helpers. ->
    ``(the request of the slot it finished, -1 for none; ticket; take_next;
    whether a unit may be left)``, the slot's outputs landed: the caller
    takes the slot off its request's unfinished slots, runs the request's
    chain where it was the last (`pending_floor_queue.add_unfinished_slots`),
    then calls again where a unit may be left.

    ``floor_state``: ``(queued_counts, ticket, take_next)``: the launch's
    queue counts (`read_queued_counts`'), and the CTA's last ticket
    (`OWN_UNITS_AHEAD` / `PAST_OWN_UNITS` before it took one) and whether it
    was run, the next unit then taking another (`floor_start`'s at first,
    then what the last call returned). The arguments
    (``read_args(names)``: the renorm's, `kernel_args`, and
    `FLOOR_UNIT_ARGS`, read where it is called) and the units
    (`_floor_units`) are made again at each call, so the chain run between
    holds none of them."""
    queued_counts, ticket, take_next = floor_state
    build = _with_pinned_thread(build)
    tid = build.tid
    num_ctas = fx.grid_dim.x
    num_helpers = num_ctas - num_request_ctas
    helper = cta - num_request_ctas
    loop_args = read_args((*HELPER_LOOP_ARGS, *FLOOR_UNIT_ARGS))
    units = _floor_units(
        loop_args["batch_size"] * build.slots_per_req,
        num_helpers,
        queued_counts,
        build,
    )
    # Helper h's own units h; the units past the helpers' a ticket each,
    # the coarse ones' first.
    num_phase_units = units.num_phase_units
    num_own_units = fx.min(num_helpers, num_phase_units)
    num_ticketed_units = num_phase_units - num_own_units
    num_tickets = 2 * num_ticketed_units
    taken = word(loop_args["sync"] + TAKEN_COUNT_WORD * 4)
    # A first call's own units (`floor_start`'s ticket); a later call's are
    # past.
    has_own_unit = (
        (ticket == OWN_UNITS_AHEAD) & (helper >= 0) & (helper < num_own_units)
    ).select(Int32(1), Int32(0))
    has_own_coarse_unit = has_own_unit
    has_own_fine_unit = has_own_unit
    rescue = Int32(-1)
    finished = Int32(-1)
    # A fine unit an iteration, the coarse units before it in a loop of
    # their own: the CTA's own, its tickets' (every ticket taken at that
    # loop's top, a fine one ending it) and the one its fine unit found no
    # CTA holding -- the coarse count, the take and the fine count each one
    # call site. A ticket is taken only past the CTA's own units, to be run
    # at once (module doc). No take before a loop: the compiler merges one
    # with the same take at the loop's end, the loop then entered at two
    # blocks and every value in it divergent.
    while (finished < 0) & _may_hold_fine_unit(
        has_own_fine_unit,
        ticket,
        take_next,
        _may_take(ticket, cta, num_tickets),
        num_tickets,
    ):
        picked = Int32(1)
        while picked != 0:
            unit = rescue
            picked = (rescue >= 0).select(Int32(1), Int32(0))
            if rescue < 0:
                unit = helper
                picked = has_own_coarse_unit
                if (has_own_coarse_unit == 0) & (has_own_fine_unit == 0):
                    if take_next != 0:
                        ticket = _take_ticket(
                            lds,
                            taken,
                            _may_take(ticket, cta, num_tickets),
                            num_tickets,
                            tid,
                        )
                    unit = num_own_units + ticket
                    # A coarse ticket run, a fine one run by the fine unit.
                    picked = (ticket < num_ticketed_units).select(Int32(1), Int32(0))
                    take_next = picked
                has_own_coarse_unit = Int32(0)
            rescue = Int32(-1)
            if picked != 0:
                _coarse_unit(
                    lds, unit, units, loop_args, read_args(HELPER_COARSE_ARGS), build
                )
        if (has_own_fine_unit != 0) | (
            (ticket >= num_ticketed_units) & (ticket < num_tickets)
        ):
            unit = helper
            if has_own_fine_unit == 0:
                unit = num_own_units + ticket - num_ticketed_units
            rescue, finishes, slot = _fine_unit(
                lds, unit, units, num_own_units, loop_args, read_args, finish, build
            )
            if rescue < 0:
                # Its ticket run, the next unit taking another; past the own
                # unit, no ticket taken yet.
                take_next = (has_own_fine_unit == 0).select(Int32(1), take_next)
                ticket = (has_own_fine_unit != 0).select(Int32(PAST_OWN_UNITS), ticket)
                has_own_fine_unit = Int32(0)
                finished = (finishes != 0).select(slot // build.slots_per_req, finished)
    # A finished slot's outputs landed, every wave's, before its request's
    # count takes it off (the caller's add), and the units' LDS free before
    # the caller's chain.
    vector_memory_landed()
    gpu.barrier()
    has_units = _may_hold_fine_unit(
        has_own_fine_unit,
        ticket,
        take_next,
        _may_take(ticket, cta, num_tickets),
        num_tickets,
    )
    return finished, ticket, take_next, has_units.select(Int32(1), Int32(0))


def _may_take(ticket, cta, num_tickets):
    """Whether CTA ``cta``, its last ticket ``ticket`` (`floor_start`), may
    take one of the launch's ``num_tickets`` tickets (module doc): its first
    where its index in the launch is below them, another while its last was
    not the last."""
    return ((ticket < 0) & (cta < num_tickets)) | (
        (ticket >= 0) & (ticket + 1 < num_tickets)
    )


def _may_hold_fine_unit(has_own_fine_unit, ticket, take_next, may_take, num_tickets):
    """Whether a CTA may have a fine unit left (`run_floor_units`): its
    own, the ticket it holds, or one it may take (``may_take``,
    `_may_take`'s)."""
    holds = (take_next == 0) & (ticket < num_tickets)
    return (has_own_fine_unit != 0) | holds | ((take_next != 0) & may_take)


@traced
def _take_ticket(lds: HelperLds, taken, may_take, num_tickets, tid):
    """The next ticket (module doc), one take of the launch's take count
    ``taken`` for the whole CTA (`queue.take_shared`), where ``may_take``;
    else ``num_tickets``. A ticket at or past ``num_tickets`` is none: every
    one is out."""
    ticket = num_tickets
    if may_take:
        ticket = uniform(take_shared(taken, lds.flag, tid))
    return ticket


def _phase_unit(unit, units: _FloorUnits, loop_args, build: HelperBuild):
    """Unit ``unit`` of a phase (module doc) of `_floor_units` ``units``:
    -> ``(slot, tile, num_run_tiles)``, its queued slot and its tiles."""
    queued_part_ends, entries_per_queue_part, units_per_slot, tiles_in_unit, _ = units
    num_tiles = build.geometry.num_tiles
    queued_slot = unit // units_per_slot
    tile = (unit - queued_slot * units_per_slot) * tiles_in_unit
    num_run_tiles = fx.min(tiles_in_unit, num_tiles - tile)
    entry = queue_entry(queued_part_ends, queued_slot, entries_per_queue_part)
    slot = uniform(load_pending_i32(ACROSS_LAUNCHES, loop_args["queue"], entry))
    return slot, tile, num_run_tiles
