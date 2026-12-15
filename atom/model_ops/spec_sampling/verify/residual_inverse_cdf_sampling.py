# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The chain's one sample at the position a request stops at
(`chain_speculative_sampling_from_renorm`, `sample_residual_or_bonus_token`):
the rejected position's residual ``relu(w p_f - q)``, or the bonus
position's p_f, by inverse CDF on one uniform. Regions in a fixed order: the
stored ids (ascending), then every other id by tile, a tile by its
survivors' mass less its stored ids', and inside the tile by id. Only that
tile is read again. Before it: the sample position's stored entries
(`sparse_q_store.load_q_candidate_row`, the chain's
`mask_q_candidates_past_count`) and the positions' tile masses staged in LDS
(the chain's `_load_tile_survivor_masses`, `_stage_tile_masses_in_lds`), or
past a wave's lanes of positions the sample position's read once it is known
(`_tile_masses_at_sample_position`).

The arithmetic is the inverse CDF's as written: fp32 where a value is a
probability, fp64 for the running masses a target is compared against, the
same products fused (``fma``). A residual on the stored ids is summed on
the residual grid (`residual_mass`), exactly; any other sum over many terms
runs in a fixed order (a thread's own terms, then the wave's prefix, then
the waves'), so a request's sample depends on its own inputs alone."""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Float64, Int32, Int64

from atom.model_ops.spec_sampling.verify.layout import (
    IDS_PER_THREAD,
    NO_ID,
    WAVE_TILES,
    WAVES,
    LogitFormat,
    fold_groups,
    group_span,
    group_tile,
    tile_groups,
)
from atom.model_ops.spec_sampling.verify.logits import (
    load_words,
    logit_bits_to_f32,
    logit_key,
    shard_resource,
    tile_vocab_shard_and_offset,
    unpack_logit_bits,
)
from atom.model_ops.spec_sampling.verify.residual_mass import (
    block_exclusive_prefix_f64,
    readlane_f64,
    relu,
    round_down_to_residual_grid,
    wave_inclusive_prefix_f64,
    wave_sum_grid_values,
)
from atom.mono.device.lane_max import lane_max, lane_min
from atom.mono.device.ops import hw_exp2, traced, uniform
from atom.mono.device.stamps import stamp

# A thread's `IDS_PER_THREAD` stored-id bits lie in one word of the tile's
# bitmap.
assert 32 % IDS_PER_THREAD == 0, IDS_PER_THREAD


def _load_tile_logits(
    token_logits_base,
    vocab_shard,
    vocab_shard_stride,
    vocab_id_in_shard,
    vocab_shard_size: int,
    fmt: LogitFormat,
):
    """`IDS_PER_THREAD` logits of ``fmt`` of a token from id
    ``vocab_id_in_shard`` of ``vocab_shard`` as words
    (`logits.unpack_logit_bits`); ids at or past the shard's
    ``vocab_shard_size`` are masked by their position
    (`logits.shard_resource`)."""
    vocab_shard_base = token_logits_base
    if const_expr(not isinstance(vocab_shard, int)):
        vocab_shard_base = (
            token_logits_base
            + Int64(vocab_shard) * Int64(vocab_shard_stride) * fmt.bytes
        )
    resource = shard_resource(vocab_shard_base, vocab_shard_size, fmt)
    return load_words(
        resource, vocab_id_in_shard, IDS_PER_THREAD // fmt.ids_per_word, fmt
    )


@traced
def _block_min_first_max_last(first_last_ptr, first, last, lane, wave):
    """The CTA's ``(min first, max last)`` of each thread's ``first`` /
    ``last``; ``first_last_ptr`` needs 2 WAVES words."""
    wave_first = lane_min(first)
    wave_last = lane_max(last)
    if lane == 0:
        fx.ptr_store(wave_first, first_last_ptr + wave)
        fx.ptr_store(wave_last, first_last_ptr + WAVES + wave)
    gpu.barrier()
    f = fx.ptr_load(first_last_ptr)
    lst = fx.ptr_load(first_last_ptr + WAVES)
    for v in range_constexpr(1, WAVES):
        f = fx.min(f, fx.ptr_load(first_last_ptr + v))
        lst = fx.max(lst, fx.ptr_load(first_last_ptr + WAVES + v))
    return f, lst


def _inverse_cdf_id(first_passing, last_with_mass):
    """Inverse CDF over one region: the first id with mass whose running mass
    passes the target (a running sum rounds unevenly across ids of no mass,
    so one of them is never a pick); past the end (rounding) the last id with
    mass; -1 if none."""
    return ((first_passing < NO_ID) & (first_passing <= last_with_mass)).select(
        first_passing, last_with_mass
    )


@traced
def _sum_residual_on_q_candidates(lds, residual, weight, ctx):
    """The sample position's residual mass ``relu(w p_f - q)`` over its
    stored ids (``residual`` as `mask_q_candidates_past_count` gives it), on
    the residual grid over the CTA; ``lds.wave_residual_sums`` holds the
    waves' sums."""
    lane, wave, q_entries_per_thread = ctx
    own = Float64(0.0)
    for e in range_constexpr(q_entries_per_thread):
        own = own + round_down_to_residual_grid(residual(weight, e))
    (sums,) = wave_sum_grid_values([own])
    if lane == 0:
        fx.ptr_store(sums.bitcast(Int64), lds.wave_residual_sums.ptr + wave)
    gpu.barrier()
    total = Float64(0.0)
    for v in range_constexpr(WAVES):
        total = total + fx.ptr_load(lds.wave_residual_sums.ptr + v).bitcast(Float64)
    return total


@traced
def _inverse_cdf_on_q_candidates(lds, q_candidates, weight, target_mass, ctx):
    """The pick among the sample position's stored ids (`_inverse_cdf_id`;
    ``q_candidates`` as `mask_q_candidates_past_count` leaves them) by the
    running sums of their residual ``relu(w p_f - q)`` in entry order, on the
    residual grid the sample's mass on them was summed on: the target lands
    among them exactly where it lies below that mass."""
    ids, residual = q_candidates
    lane, wave, q_entries_per_thread = ctx
    gaps = []
    own = Float64(0.0)
    for e in range_constexpr(q_entries_per_thread):
        gaps.append(round_down_to_residual_grid(residual(weight, e)))
        own = own + gaps[e]
    run = block_exclusive_prefix_f64(lds.wave_totals.ptr, own, lane, wave)
    first = Int32(NO_ID)
    last = Int32(-1)
    passes = []
    for e in range_constexpr(q_entries_per_thread):
        run = run + gaps[e]
        passes.append((run > target_mass) & (gaps[e] > 0.0))
    for e in range_constexpr(q_entries_per_thread - 1, -1, -1):
        first = passes[e].select(ids[e], first)
    for e in range_constexpr(q_entries_per_thread):
        last = (gaps[e] > 0.0).select(ids[e], last)
    f, lst = _block_min_first_max_last(lds.first_last.ptr, first, last, lane, wave)
    return _inverse_cdf_id(f, lst)


def _group_prefix(masses):
    """Each group's inclusive prefix of ``masses`` (fp64, a group each) in
    tile order: a group's wave prefix past the groups' totals before it."""
    cums = []
    for g, mass in enumerate(masses):
        cum = wave_inclusive_prefix_f64(mass)
        if g > 0:
            cum = cum + readlane_f64(cums[g - 1], WAVE_TILES - 1)
        cums.append(cum)
    return cums


def _in_group(values, tile):
    """``(the value of ``tile``'s group, its lane)`` of per-group lane
    ``values``, ``tile`` wave uniform: the one value and the tile itself for
    a token's logits of one group."""
    if len(values) == 1:
        return values[0], tile
    held = values[0]
    group = tile // WAVE_TILES
    for g in range(1, len(values)):
        held = (group == g).select(values[g], held)
    return held, tile - group * WAVE_TILES


@traced
def _locate_tile(
    survivor_mass,
    survivor_mass_on_q_candidates,
    mark_q_candidates,
    num_tiles: int,
    target_mass,
    lane,
):
    """``(the tile the rest's target lands in, the mass of the tiles before
    it)``, lane c holding tile c of each group (the chain's
    `_tile_masses_at_sample_position`); tile -1 for none."""
    span = group_span(num_tiles)
    masses = []
    for g in range_constexpr(tile_groups(num_tiles)):
        mass_off_q_candidates = survivor_mass[g] - mark_q_candidates.select(
            survivor_mass_on_q_candidates[g], Float32(0.0)
        )
        mass = Float64(relu(mass_off_q_candidates))
        masses.append((group_tile(lane, g) < num_tiles).select(mass, Float64(0.0)))
    cums = _group_prefix(masses)
    tiles = [group_tile(lane, g) for g in range(len(masses))]
    passed = [
        ((c > target_mass) & (t < span)).select(t, Int32(NO_ID))
        for c, t in zip(cums, tiles)
    ]
    first = lane_min(fold_groups(fx.min, passed))
    with_mass = [(m > 0.0).select(t, Int32(-1)) for m, t in zip(masses, tiles)]
    last = lane_max(fold_groups(fx.max, with_mass))
    tile = uniform(_inverse_cdf_id(first, last))
    mass_before_tile = Float64(0.0)
    if tile >= 0:
        excl, at = _in_group([c - m for c, m in zip(cums, masses)], tile)
        mass_before_tile = readlane_f64(excl, at)
    return tile, mass_before_tile


@traced
def _mark_q_candidates_in_tile_bitmap(
    lds, ids, count, tile, tid, q_entries_per_thread: int
):
    """The sample position's stored ids in ``tile`` (``(first id, ids)``)
    into its LDS bitmap (an id a bit from the first, zeroed by the chain's
    `_stage_tile_masses_in_lds`), read after the next barrier. A bit past the
    shard's end is never read. An entry off the tile issues no atomic:
    same-word LDS atomics serialize."""
    tile_first, tile_ids = tile
    for k in range_constexpr(q_entries_per_thread):
        at = ids[k] - tile_first
        if (tid * q_entries_per_thread + k < count) & (at >= 0) & (at < tile_ids):
            fx.llvm.atomic_or(
                lds.candidate_bitmap.ptr + (at >> 5),
                Int32(1) << (at & 31),
                syncscope="workgroup",
            )


def _tile_survivor_masses(
    packed_logits,
    candidate_bits,
    ids_left_in_vocab_shard,
    token_params,
    fmt: LogitFormat,
):
    """A thread's `IDS_PER_THREAD` ids of a tile from their
    ``packed_logits`` (logits of ``fmt``): their p numerators where they
    survive (``ids_left_in_vocab_shard`` ids left in the shard) and are not
    stored ids (bit i of ``candidate_bits``)."""
    m, scale, floor_key = token_params
    bits = unpack_logit_bits(packed_logits, fmt)
    masses = []
    for i in range_constexpr(IDS_PER_THREAD):
        on = (ids_left_in_vocab_shard > i) & (((candidate_bits >> i) & 1) == 0)
        kept = on & (logit_key(bits[i], fmt) >= floor_key)
        p = hw_exp2((logit_bits_to_f32(bits[i], fmt) - m) * scale)
        masses.append(kept.select(p, Float32(0.0)))
    return masses


#: Above the ratio of a thread's last running sum to its
#: ``mass_before_thread + thread_mass`` (`_first_passing_and_last_with_mass`),
#: with room to spare: 2 `IDS_PER_THREAD` roundings of 2**-53 each.
_RUNNING_SUM_ROUNDING_BOUND = 1.0 + 2.0**-40


@traced
def _first_passing_and_last_with_mass(
    masses, mass_before_thread, thread_mass, target_mass
):
    """``(first, last)`` of a thread's ids ``masses`` (fp32, none negative):
    the first whose running mass, ``mass_before_thread`` plus its ``masses``
    one at a time in fp64, passes ``target_mass`` with mass of its own
    (`IDS_PER_THREAD` for none), and the last with mass (-1 for none). Only a
    thread whose sums can straddle the target adds them: from
    ``mass_before_thread`` past it, the first with mass passes; with
    ``(mass_before_thread + thread_mass) * _RUNNING_SUM_ROUNDING_BOUND`` not
    past it (``thread_mass`` the same terms summed from 0), none does, every
    running sum being at most that bound (a sum of fp32 masses is never an
    fp64 subnormal). NaN takes the sums."""
    first_mass = Int32(IDS_PER_THREAD)
    last_at = Int32(-1)
    for i in range_constexpr(IDS_PER_THREAD - 1, -1, -1):
        first_mass = (masses[i] > 0.0).select(Int32(i), first_mass)
    for i in range_constexpr(IDS_PER_THREAD):
        last_at = (masses[i] > 0.0).select(Int32(i), last_at)
    past = mass_before_thread > target_mass
    first_at = past.select(first_mass, Int32(IDS_PER_THREAD))
    below = (mass_before_thread + thread_mass) * Float64(
        _RUNNING_SUM_ROUNDING_BOUND
    ) <= target_mass
    if ~past & ~below:
        run = mass_before_thread
        at = Int32(IDS_PER_THREAD)
        for i in range_constexpr(IDS_PER_THREAD):
            run = run + Float64(masses[i])
            passes = (at == IDS_PER_THREAD) & (run > target_mass) & (masses[i] > 0.0)
            at = passes.select(Int32(i), at)
        first_at = at
    return first_at, last_at


@traced
def _inverse_cdf_in_tile(
    lds, token_logits, tile, target_mass, q_candidates, ctx, timeline_ctx
):
    """Inverse CDF inside one tile over its survivors not among the stored
    ids: the id where their running mass passes ``target_mass``; past the end
    (rounding) the last of them with mass. A thread holds `IDS_PER_THREAD`
    ids, one half word of the tile's bitmap. Its logits go out first; with
    ``mark_q_candidates`` every thread then marks its stored ``ids`` below
    ``count`` in the tile (`_mark_q_candidates_in_tile_bitmap`), one barrier
    before the bitmap is read."""
    token_logits_base, vocab_shard_stride, m, scale, floor_key = token_logits
    ids, count, mark_q_candidates = q_candidates
    tid, lane, wave, q_entries_per_thread, geometry, fmt = ctx
    vocab_shard, local, tile_first = tile_vocab_shard_and_offset(tile, geometry)
    first_id = tile_first + tid * IDS_PER_THREAD
    packed_logits = _load_tile_logits(
        token_logits_base,
        vocab_shard,
        vocab_shard_stride,
        local + tid * IDS_PER_THREAD,
        geometry.vocab_shard_size,
        fmt,
    )
    if mark_q_candidates:
        _mark_q_candidates_in_tile_bitmap(
            lds, ids, count, (tile_first, geometry.tile), tid, q_entries_per_thread
        )
        gpu.barrier()
    stamp(*timeline_ctx, 6)
    candidate_bits = Int32(0)
    if mark_q_candidates:
        bit = tid * IDS_PER_THREAD
        candidate_bits = fx.ptr_load(lds.candidate_bitmap.ptr + (bit >> 5)) >> (
            bit & 31
        )
    ids_left_in_vocab_shard = geometry.vocab_shard_size - (local + tid * IDS_PER_THREAD)
    masses = _tile_survivor_masses(
        packed_logits,
        candidate_bits,
        ids_left_in_vocab_shard,
        (m, scale, floor_key),
        fmt,
    )
    thread_mass = Float64(0.0)
    for i in range_constexpr(IDS_PER_THREAD):
        thread_mass = thread_mass + Float64(masses[i])
    mass_before_thread = block_exclusive_prefix_f64(
        lds.wave_totals.ptr, thread_mass, lane, wave
    )
    first_at, last_at = _first_passing_and_last_with_mass(
        masses, mass_before_thread, thread_mass, target_mass
    )
    first = (first_at < IDS_PER_THREAD).select(first_id + first_at, Int32(NO_ID))
    last = (last_at >= 0).select(first_id + last_at, Int32(-1))
    f, lst = _block_min_first_max_last(lds.first_last.ptr, first, last, lane, wave)
    return _inverse_cdf_id(f, lst)


@traced
def sample_residual_or_bonus_token(
    lds,
    accept_weight,
    position_values,
    q_candidates,
    sample_uniform,
    ctx,
    timeline_ctx,
):
    """One inverse-CDF sample at the sample position on the uniform
    ``sample_uniform`` from ``relu(w p_f - q)``, q the position's stored q on
    its stored ids (else 0), or from p_f should that hold no mass: the stored
    ids first, then every other id by tile. -1 when nothing at all has mass
    (rounding). The residual mass on the stored ids,
    ``residual_on_q_candidates``, is the block rule's where it
    ``residual_on_q_candidates_summed`` it (past the first position), else
    summed here over the sample position's token
    (`_sum_residual_on_q_candidates`); either is a sum of the same grid
    values."""
    (
        p_f_on_q_candidates,
        row_max,
        inv_z_f,
        floor_key,
        scale,
        residual_on_q_candidates,
        residual_on_q_candidates_summed,
    ) = position_values
    (
        survivor_mass,
        survivor_mass_on_q_candidates,
        (ids, residual, count),
        token_logits,
    ) = q_candidates
    tid, lane, wave, q_entries_per_thread, geometry, fmt = ctx
    weight = accept_weight
    has_q_candidates = count > 0
    if ~residual_on_q_candidates_summed:
        residual_on_q_candidates = _sum_residual_on_q_candidates(
            lds, residual, weight, (lane, wave, q_entries_per_thread)
        )
    p_f_on_q_candidates_or_zero = has_q_candidates.select(
        p_f_on_q_candidates, Float32(0.0)
    )
    residual_mass_off_q_candidates = weight * relu(
        Float32(1.0) - p_f_on_q_candidates_or_zero
    )
    residual_on_q_candidates = has_q_candidates.select(
        residual_on_q_candidates, Float64(0.0)
    )
    total = residual_on_q_candidates + Float64(residual_mass_off_q_candidates)
    # No residual mass (p_f == q wherever it rejected): sample from p_f itself.
    residual_is_empty = ~(total > 0.0)
    mark_q_candidates = has_q_candidates & ~residual_is_empty
    residual_on_q_candidates = residual_is_empty.select(
        Float64(0.0), residual_on_q_candidates
    )
    weight = residual_is_empty.select(Float32(1.0), weight)
    target_mass = sample_uniform * residual_is_empty.select(Float64(1.0), total)
    # The rest's target in p's numerator's units: p_f = numerator * inv.
    target_mass_off_q_candidates = (
        (target_mass - residual_on_q_candidates) / Float64(weight)
    ) / Float64(inv_z_f)
    tile, mass_before_tile = _locate_tile(
        survivor_mass,
        survivor_mass_on_q_candidates,
        mark_q_candidates,
        geometry.tiles,
        target_mass_off_q_candidates,
        lane,
    )
    stamp(*timeline_ctx, 5)
    sampled_id = Int32(-1)
    if (target_mass < residual_on_q_candidates) | (tile < 0):
        if has_q_candidates:
            sampled_id = _inverse_cdf_on_q_candidates(
                lds,
                (ids, residual),
                weight,
                target_mass,
                (lane, wave, q_entries_per_thread),
            )
    else:
        sampled_id = _inverse_cdf_in_tile(
            lds,
            (*token_logits, row_max, scale, floor_key),
            tile,
            target_mass_off_q_candidates - mass_before_tile,
            (ids, count, mark_q_candidates),
            (tid, lane, wave, q_entries_per_thread, geometry, fmt),
            timeline_ctx,
        )
    return sampled_id
