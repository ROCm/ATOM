# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The chain launch's helper CTAs: past its request CTAs, a filtered
verify's, they count the floors of the slots the renorm launch queued
(`pending_floor_queue`; the counts `floor_bin_counts`') and finish them,
while the request CTAs reading those slots wait
(`pending_floor_queue.wait_slots_done`).

A helper reads the queue's counts past the renorm's launch boundary
(`pending_floor_queue.queued_ends`), none queued leaving at once, then
runs the two phases' units one at a time until none is left: every queued
slot's coarse counts, then their fine counts, each phase slot by slot (the
queue's entry, then its tiles), a unit as many of a slot's tiles as the
phase's tiles over the helpers, one to `MAX_RUN_TILES` (`tiles_per_unit`:
few queued tiles spread over every helper, many taken a few at once).
Helper ``h``'s first unit of a phase is unit ``h``, a helper past the
phase's units running none; the units past the helpers' are taken, each
by one atomic add to its phase's word of the launch's sync set
(`pending_floor_queue.taken_count_word`), unit ``num_helpers`` plus the count
it returns, a phase with no more units than helpers taking none. A CTA
that is ahead takes more, so
every CU's helpers end the phase together whatever order they were
dispatched in or how fast each runs beside the others; which helper counts
a tile changes none of its sums (the coarse ones integer adds, the fine
ones stored a tile). A helper takes fine units only once the coarse ones
are all taken, so every coarse unit is held by a running CTA before any
waits on a coarse count. A unit runs a slot's tiles together: the slot's
logits, max and its request's
``log2(e) / T`` read once, the coarse bins summed over the run in LDS and
added once, the floor bin found once, and a run announced once (the slot's
``coarse_done`` and ``done`` raised by its tiles, the renorm's
`top_k_top_p_renorm_from_tile_stats._queue_pending_slot` and
`pending_floor_queue.queue_if_pending_and_signal` having zeroed them); a
fine run reads its slot's max, Z (its record's, `layout.PendingRecord`),
filters and logits before it waits for the slot's coarse count to be whole.
The fine run that makes a slot's fine count whole finishes the slot
(``finish``: `top_k_top_p_renorm_from_tile_stats.finish_pending_slot`,
from the slot's record, its floor counts and its stored q) and raises
its done word past it (`pending_floor_queue.post_arrival`), no further
wait between the count and the finish.

No wait depends on the order the CTAs are dispatched in (`layout.chain_grid`:
every CTA of the launch resident at once, the request CTAs fewer than the
requests where those would not leave the helpers' reserve).
"""

import functools
from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.hand_off import ACROSS_LAUNCHES
from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    request_exp2_scale,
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
    PendingRecord,
    cta_waves,
    mass_frac_bits,
)
from atom.model_ops.spec_sampling.verify.logits import (
    max_key,
    slot_span_and_logits_base,
    tile_read,
    tile_words,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    compiler_fence_after_wait,
    load_pending_f32,
    load_pending_i32,
    post_arrival,
    queue_entry,
    queue_part_capacity,
    queue_parts,
    queued_ends,
    signal_arrival,
    taken_count_word,
    wait_for_count,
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
    readlane,
    traced,
    uniform,
    uniform_f32,
    wave_of,
)
from atom.mono.device.pointers import scalar_load
from atom.mono.device.queue import take_shared, word

#: Waves a SIMD a build with helpers is compiled to hold (its VGPRs capped
#: to them, where its LDS holds as many): its CTAs a CU at most
#: (`layout.chain_grid` takes the build's own).
HELPER_OCCUPANCY = 3
#: Tiles of a coarse run whose loads are in flight together.
COARSE_TILES_PER_READ_GROUP = 4
#: Tiles of a fine run whose loads are in flight together.
FINE_TILES_PER_READ_GROUP = 2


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
        #: (`pending_floor_queue.signal_arrival`, `queue.take_shared`).
        flag: fx.Array[Int32, 1, 16]

    return HelperSmem


class HelperLds(NamedTuple):
    """A helper's LDS (`helper_smem`) as pointers."""

    fine_counts: object
    coarse_counts: object
    red: object
    above: object
    flag: object


def helper_lds(sm) -> HelperLds:
    """``sm``, a `helper_smem` allocated, as pointers."""
    return HelperLds(
        sm.fine_counts.ptr,
        sm.coarse_counts.ptr,
        sm.red.ptr,
        sm.above.ptr,
        sm.flag.ptr,
    )


class HelperBuild(NamedTuple):
    """A helper's build constants and its thread."""

    slots_per_req: int
    geometry: object
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    tid: object
    #: The logits' format (`layout.LogitFormat`), a 16-bit one: the counts'.
    fmt: object
    #: A pending slot's record's words (`layout.pending_record_words`).
    record_words: int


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


@traced
def _count_coarse_bins_for_slot(
    lds: HelperLds, slot, tile, num_run_tiles, args, build: HelperBuild
):
    """Tiles ``tile .. tile + num_run_tiles - 1`` of a slot's coarse count, their ids
    added to the same LDS bins (zeroed once, no barrier between the tiles),
    summed over the copies once and added to the slot's; ``args``
    `HELPER_COARSE_ARGS` by name."""
    tid = build.tid
    hist = lds.coarse_counts
    (req_idx, *_), base = slot_span_and_logits_base(
        slot,
        args["cu_num_draft_tokens"],
        logits_args(args),
        build.slots_per_req,
        build.fmt,
    )
    m = uniform_f32(load_pending_f32(ACROSS_LAUNCHES, args["row_max_out"], slot))
    scale = request_exp2_scale(args["temperatures"], req_idx)
    top = max_key(m, build.fmt)
    frac_bits = mass_frac_bits(build.geometry.vocab_size)
    zero_hist(hist, tid, Int64(0))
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
    gpu.barrier()
    n, mass = coarse_totals(hist, tid)
    accumulate_coarse_counts(
        slot, n, mass, args["coarse_count"], args["coarse_mass"], tid
    )


class _FineInputs(NamedTuple):
    """A fine unit's reads of its slot and its request (`_fine_inputs`),
    none waiting on the slot's coarse count."""

    row_max: object
    temperature: object
    z_f: object
    top_k: object
    top_p: object
    #: The slot's token's first logit's address (`slot_span_and_logits_base`).
    base: object


def _fine_inputs(slot, args, build: HelperBuild) -> _FineInputs:
    """A fine unit's `_FineInputs`, ``args`` `HELPER_FINE_ARGS` by name:
    read before the unit waits for the slot's coarse count, so its wait
    covers their round trips; made uniform past it."""
    req_idx = slot // build.slots_per_req
    filters = FilterArgs(*(args[n] for n in FilterArgs._fields))
    top_k, top_p = slot_bounds(
        req_idx, filters, build.has_per_req_top_k, build.has_per_req_top_p
    )
    _, base = slot_span_and_logits_base(
        slot,
        args["cu_num_draft_tokens"],
        logits_args(args),
        build.slots_per_req,
        build.fmt,
    )
    return _FineInputs(
        load_pending_f32(ACROSS_LAUNCHES, args["row_max_out"], slot),
        ld_f32(args["temperatures"], req_idx),
        load_pending_f32(
            ACROSS_LAUNCHES,
            args["pending_record"],
            slot * build.record_words + PendingRecord.Z,
        ),
        top_k,
        top_p,
        base,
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
    row_max = uniform_f32(inputs.row_max)
    scale = exp2_scale(uniform_f32(inputs.temperature))
    top = max_key(row_max, build.fmt)
    floor_bin, n_at, m_at = find_floor_bin(
        top,
        inputs.top_k,
        inputs.top_p,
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
                inputs.base,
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


def _coarse_unit(
    lds: HelperLds, slot, tile, num_run_tiles, loop_args, read_args, build: HelperBuild
):
    """A coarse unit: ``slot``'s ``num_run_tiles`` tiles from ``tile``
    coarse counted, then its coarse count raised by them."""
    _count_coarse_bins_for_slot(
        lds, slot, tile, num_run_tiles, read_args(HELPER_COARSE_ARGS), build
    )
    post_arrival(loop_args["coarse_done"] + Int64(slot) * 4, build.tid, num_run_tiles)


@traced
def _fine_unit(
    lds: HelperLds,
    slot,
    tile,
    num_run_tiles,
    loop_args,
    read_args,
    finish,
    build: HelperBuild,
):
    """A fine unit: past ``slot``'s whole coarse count, its
    ``num_run_tiles`` tiles from ``tile`` fine counted; the run that makes
    its fine count whole finishes the slot (``finish``) and raises its done
    word past it."""
    tid = build.tid
    num_tiles = build.geometry.num_tiles
    args = read_args(HELPER_FINE_ARGS)
    inputs = _fine_inputs(slot, args, build)
    wait_for_count(loop_args["coarse_done"] + Int64(slot) * 4, num_tiles, tid)
    _count_fine_bins_for_slot(lds, slot, tile, num_run_tiles, args, inputs, build)
    done_at = loop_args["done"] + Int64(slot) * 4
    if (
        signal_arrival(done_at, tid, lds.flag, num_run_tiles) + num_run_tiles
        == num_tiles
    ):
        compiler_fence_after_wait()
        finish(slot)
        post_arrival(done_at, tid)


@traced
def run_floor_helper_cta(
    lds: HelperLds,
    num_slots,
    helper,
    num_helpers,
    read_args,
    finish,
    build: HelperBuild,
):
    """A helper CTA's part of the launch (module doc): every queued slot's
    coarse and fine counts its units hold, and ``finish(slot)`` of each
    slot whose fine count it completes, its done word raised past it.

    ``num_slots``: the renorm launch's slots, which size each queue part
    (`pending_floor_queue.queue_part_capacity`); ``helper``: this helper,
    of the launch's ``num_helpers`` helper CTAs (`tiles_per_unit`);
    ``read_args(names)``: the renorm's arguments by name (`kernel_args`),
    ``names`` read where it is called."""
    tid = build.tid
    wave_size = wave_of(None)
    num_queue_parts = queue_parts(wave_size)
    num_tiles = build.geometry.num_tiles
    loop_args = read_args(HELPER_LOOP_ARGS)
    queue = loop_args["queue"]
    queued_part_ends = queued_ends(loop_args["sync"], num_queue_parts, tid)
    num_queued_slots = readlane(queued_part_ends, wave_size - 1)
    entries_per_queue_part = queue_part_capacity(num_slots, num_queue_parts)
    # A phase's units: every queued slot's tiles, `tiles_per_unit` a unit,
    # slot by slot; a slot's last unit takes its remaining tiles.
    tiles_in_unit = tiles_per_unit(num_queued_slots, num_tiles, num_helpers)
    units_per_slot = (num_tiles + tiles_in_unit - 1) // tiles_in_unit
    num_phase_units = num_queued_slots * units_per_slot
    for is_fine in (False, True):
        taken = word(loop_args["sync"] + taken_count_word(is_fine) * 4)
        # Unit ``helper`` is this helper's own; the units past the helpers'
        # are taken, ``num_helpers`` plus the phase's take count.
        unit = helper
        while unit < num_phase_units:
            queued_slot = unit // units_per_slot
            tile = (unit - queued_slot * units_per_slot) * tiles_in_unit
            num_run_tiles = fx.min(tiles_in_unit, num_tiles - tile)
            entry = queue_entry(queued_part_ends, queued_slot, entries_per_queue_part)
            slot = uniform(load_pending_i32(ACROSS_LAUNCHES, queue, entry))
            if const_expr(is_fine):
                _fine_unit(
                    lds,
                    slot,
                    tile,
                    num_run_tiles,
                    loop_args,
                    read_args,
                    finish,
                    build,
                )
            else:
                _coarse_unit(
                    lds, slot, tile, num_run_tiles, loop_args, read_args, build
                )
            unit = num_phase_units
            if num_helpers < num_phase_units:
                unit = num_helpers + uniform(take_shared(taken, lds.flag, tid))
