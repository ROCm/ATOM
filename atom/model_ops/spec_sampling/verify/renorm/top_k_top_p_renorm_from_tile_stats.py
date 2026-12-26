# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Top-k / top-p renormalization from the tile statistics (`ratio_verify`'s
second launch): a slot's p_f -- ``softmax(logits / T)`` cut to `Sampler`'s
top-k / top-p floor -- from what `softmax_tile_stats_from_logits` left each
of its tiles, one CTA a slot (request ``req_idx``'s token ``slot_in_req``
is slot ``req_idx * slots_per_req + slot_in_req``), every token of every
request at once.

A slot's p_f, as `chain_speculative_sampling_from_renorm` reads it:

1. Its statistics, every wave alike, lane c holding tile c of each group
   of a wave's lanes (`group_tile`, a group a register): raw
   max m, the lowest id at it, ``Z = sum_c tile_exp_sum_c exp2((tile_max_c
   - m) log2(e) / T)`` -- the groups folded in a lane, then DPP reductions,
   no barrier. A slot whose max is not
   finite or that read a NaN is unsound: 1 / Z_f reads 0 (p_f is 0 on it),
   and the chain samples its max.
2. A filtered slot's floor: `sampling_request.survives` run down its keys
   from its max over exact fixed-point prefix sums of ``count * p(key)``
   (`floor_bin_counts.mass_unit`), a thread two keys, one
   `block_excl_scans` of the count and three 21-bit parts of the mass.
   Survival is monotone, so the one thread where it ends holds the
   survivors' mass. The keys are each tile's
   window of key counts laid onto the slot's (a tile's key ``d`` is the
   slot's ``d + slot key - tile key``). A slot whose floor lies below the
   window (flat logits, such as the bonus token's past rejected drafts) is
   pending: it is queued (`pending_floor_queue`) with its record
   (`layout.PendingRecord`: what the slot CTA holds of it, none of it
   waiting on the floor), all its keys are counted by the chain launch's
   floor units (`pending_floor_helper_ctas`), and the same floor runs down
   the one coarse bin it lies in, past that count's ids above the bin,
   finishing the slot (`finish_pending_slot`, by the floor unit that makes
   its count whole: the record, the floor counts and the stored q's ids and
   probabilities its only reads).
3. Each tile's survivors' mass, reduced across the lanes by
   `lane_reduce_scatter` a group at a time, then across the waves. A slot
   past one group loads its keys again for each group it reads them in
   (`_SlotKeyCounts`): a thread holds one group's key words at a time.
4. A draft slot's p_f(x), q(x) among its stored q, p_f at every stored id,
   and each tile's share of its survivors' mass held by stored ids, summed
   over the tile's own stored ids as its mass is (no difference of running
   sums to cancel; `q_candidates`).

Every sum is of integers or in one fixed order: a slot's outputs do not
depend on the rest of the batch.

A slot's renorm (`renorm_slot`) and a pending slot's finish
(`finish_pending_slot`) are stages a kernel calls with its token logits'
reader (``token_logits_of``, `logits.StepTokenLogits`' methods) and the
access of each hand-off around them (`RenormAccess`): this launch and the
chain launch's floor units with `RATIO_VERIFY_LAUNCHES`; the mono LM head's
slot CTA (`atom/mono/lm_head/ratio.py`) over its TP peers' statistics,
awaited past its own reads (``await_tile_stats``, which hands the stored
q's logits over the ranks first: `atom/mono/lm_head/ratio_q_logits.py`),
finishing its pending slot itself.

This file runs past the 800-line guideline on purpose: the slot CTA's
stages and `finish_pending_slot` share one build, kernargs and `_finish`.
Standalone verification finishes pending slots in the chain's floor units.
The fused head finishes them in its slot CTAs. Both call the same finish
stage with the reader scope of the consuming chain.
"""

import enum
import functools
import operator
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Float64, Int32, Int64, T

from atom.model_ops.spec_sampling.sampling_filter import reads_window_counts
from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    filter_bounds,
    request_filter,
    survives,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import (
    COUNTED_KEY_BITS,
    KEYS_PER_BIN,
    FilterArgs,
    FloorWork,
    join_mass_limbs,
    mass_unit,
    split_mass_limbs,
)
from atom.model_ops.spec_sampling.verify.launch_keys import (
    StepValues,
    VerifyArg,
    renorm_symbol,
    step_args,
)
from atom.model_ops.spec_sampling.verify.layout import (
    NO_ID,
    THREADS,
    TILE,
    WINDOW,
    LogitFormat,
    PendingRecord,
    Region,
    at_group,
    cta_waves,
    fold_groups,
    group_tile,
    group_tiles,
    mass_frac_bits,
    q_entries_per_thread_for,
    tile_groups,
    tile_reduce_lanes,
    wave_tile_words,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitShards,
    is_nan_bits,
    key_logit,
    load_index_entry,
    max_key,
    slot_span_and_logits_base,
    step_token_logits,
    uniform_logit_where,
    verify_token_index,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    FloorSync,
    load_pending_f32,
    load_pending_i32,
    load_pending_record,
    queue_if_pending_and_signal,
    queue_part_capacity,
    queue_parts,
    store_pending,
    store_pending_slot,
    sync_sets,
)
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import (
    ANNOUNCE_ARGS,
    FILTER_ARGS,
    FLOOR_ARGS,
    PENDING_FINISH_ARGS,
    PENDING_QUEUE_ARGS,
    PENDING_RECORD_ARGS,
    Q_ARGS,
    Q_READ_ARGS,
    RENORM_OUTPUT_ARGS,
    SLOT_INPUT_ARGS,
    logits_args,
)
from atom.model_ops.spec_sampling.verify.renorm.q_candidates import (
    QCandidates,
    gather_q_candidate_logits,
    issue_q_candidate_loads,
    issued_q_candidate_words,
    load_q_candidate_words,
    load_q_row_base,
    p_at_q_candidates,
    park_q_candidate_ids,
    parked_q_candidate_words,
    recorded_q_candidates,
    recorded_q_row,
)
from atom.model_ops.spec_sampling.verify.softmax_tile_stats_from_logits import (
    NEG_INF,
    TileStats,
)
from atom.mono.device.halves import hi_u, lo_u
from atom.mono.device.hand_off import (
    ACROSS_LAUNCHES,
    WITHIN_LAUNCH,
    HandOffAccess,
    load_for,
)
from atom.mono.device.kernargs import arg_fields, read_stage_args
from atom.mono.device.lane_max import intrinsic_lane_max, lane_min
from atom.mono.device.ops import (
    block_excl_scans,
    dpp_pin_tid,
    hw_exp2,
    i64_of,
    i64_words,
    keep_issued,
    lane_reduce_scatter,
    launcher,
    ld_f32,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_below,
    uniform_f32,
    wave_of,
    wave_offsets,
    wave_sum,
)
from atom.mono.runtime import launch_replay
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.sampling_params import SAMPLER_EPS

#: Bits of a scanned mass part (`floor_bin_counts.split_mass_limbs`): 256
#: threads' sums of two keys' parts stay below 2^31.
_SCAN_LIMB_BITS = 21
_SCAN_LIMBS = 3
#: Packed key words (`load_window_key_counts`) summed as words before their
#: halves part: a tile counts at most `TILE` ids under a key, so this many
#: words' low halves add without carrying into the high. The floor holds no
#: key's unpacked halves across its scan.
_PACKED_COUNT_WORDS_WITHOUT_CARRY = 0xFFFF // TILE
# a key's count in a tile fits its int16 half; a group's low halves fit 16 bits
assert TILE <= 0x7FFF and _PACKED_COUNT_WORDS_WITHOUT_CARRY * TILE <= 0xFFFF, (
    TILE,
    _PACKED_COUNT_WORDS_WITHOUT_CARRY,
)
# a thread's two keys cover a coarse bin, the window holds one
assert 2 * THREADS >= KEYS_PER_BIN and WINDOW >= KEYS_PER_BIN, (
    THREADS,
    WINDOW,
    KEYS_PER_BIN,
)
_CURRENT_STREAM = fx.Stream(None)


class RenormedProbs(NamedTuple):
    """What the renorm leaves each slot, the chain's input."""

    row_max: torch.Tensor  # (num_slots,) fp32: raw max
    inv_z_f: torch.Tensor  # (num_slots,) fp32: 1 / Z_f, 0 on an unsound slot
    floor_key: torch.Tensor  # (num_slots,) int32: the lowest key p_f keeps
    argmax: torch.Tensor  # (num_slots,) int32: the max's lowest id
    draft_token: torch.Tensor  # (num_slots,) int32: a draft slot's draft
    px: torch.Tensor  # (num_slots,) fp32: p_f(x)
    qx: torch.Tensor  # (num_slots,) fp32: q(x)
    # (num_slots,) fp32: p_f summed over the stored ids
    p_f_on_q_candidates: torch.Tensor
    # (num_slots, num_tiles) fp32: a tile's survivors' mass
    survivor_mass: torch.Tensor
    # (num_slots, num_tiles) fp32: the stored ids' share
    survivor_mass_on_q_candidates: torch.Tensor
    # (num_slots, num_q_candidates) fp32: p_f at each stored id
    p_at_q_candidates: torch.Tensor
    # (num_slots,) int32: a draft slot's stored ids, else 0
    q_candidate_count: torch.Tensor


def renormed_probs(
    num_slots: int, num_tiles: int, num_q_candidates: int
) -> RenormedProbs:
    """The regions of ``num_slots`` slots over ``num_tiles`` tiles."""
    f32, i32 = torch.float32, torch.int32
    per = Region((num_slots,), f32)
    return RenormedProbs(
        per,
        per,
        Region((num_slots,), i32),
        Region((num_slots,), i32),
        Region((num_slots,), i32),
        per,
        per,
        per,
        Region((num_slots, num_tiles), f32),
        Region((num_slots, num_tiles), f32),
        Region((num_slots, num_q_candidates), f32),
        Region((num_slots,), i32),
    )


class _SlotTileStats(NamedTuple):
    """Lane c's tile c of each group as loaded (`_load_tile_stats`), the
    lists a group each: whether the tile is the slot's, its raw max, the
    lowest id at it and its ``sum exp``."""

    on: list
    tile_max: list
    tile_argmax: list
    tile_exp_sum: list


def _load_tile_stats(
    stats, slot, num_tiles: int, lane, access: HandOffAccess
) -> _SlotTileStats:
    """Lane c's tile c of each group (`layout.group_tile`, none past
    ``num_tiles``), every wave alike, its three statistics loaded at once,
    read as ``access`` says: their addresses are the slot's alone, so they
    go out before its span is read and nothing waits on them past it."""
    tile_max_ptr, tile_argmax_ptr, tile_exp_sum_ptr = stats
    on, slot_tile = [], []
    wave_size = wave_of(None)
    for g in range(tile_groups(num_tiles, wave_size)):
        tile = group_tile(lane, g, wave_size)
        on.append(tile < num_tiles)
        slot_tile.append(slot * num_tiles + fx.min(tile, num_tiles - 1))
    return _SlotTileStats(
        on,
        [load_pending_f32(access, tile_max_ptr, c) for c in slot_tile],
        [load_pending_i32(access, tile_argmax_ptr, c) for c in slot_tile],
        [load_pending_f32(access, tile_exp_sum_ptr, c) for c in slot_tile],
    )


def _tile_stats(loaded: _SlotTileStats, scale):
    """A slot's statistics from its tiles' (`_load_tile_stats`): ``(the
    lane's tiles' maxes, m, argmax, sound, Z, the lane's tiles' shares of
    Z)``, the lists a group each."""
    on = loaded.on
    tile_max = [o.select(t, Float32(NEG_INF)) for o, t in zip(on, loaded.tile_max)]
    m = intrinsic_lane_max(fold_groups(fx.max, tile_max))
    at = [
        ((t == m) & o).select(a, Int32(NO_ID))
        for t, o, a in zip(tile_max, on, loaded.tile_argmax)
    ]
    low = lane_min(fold_groups(fx.min, at))
    # No max above -inf: id 0, as torch.argmax answers.
    argmax = (low == NO_ID).select(Int32(0), low)
    exp_sum = [o.select(e, Float32(0.0)) for o, e in zip(on, loaded.tile_exp_sum)]
    shift = (m == NEG_INF).select(Float32(0.0), m)
    share = [
        (t > NEG_INF).select(e * hw_exp2((t - shift) * scale), Float32(0.0))
        for t, e in zip(tile_max, exp_sum)
    ]
    z = wave_sum(fold_groups(operator.add, share))
    nan = [is_nan_bits(e.bitcast(Int32)).select(Int32(1), Int32(0)) for e in exp_sum]
    clean = intrinsic_lane_max(fold_groups(fx.max, nan)) == 0
    sound = (m > NEG_INF) & (m < float("inf")) & (z > 0.0) & clean
    return tile_max, m, argmax, sound, z, share


def _count_pair(resource, at, access: HandOffAccess):
    """The int16 counts ``at`` and ``at + 1`` as one word, the first low: a
    load of two halves wherever ``at`` falls, read as ``access`` says."""
    v = fx.Vector(load_for(access, resource, at, 2, dtype=T.i16))
    return v.bitcast(Int32)[0]


class _SlotKeyCounts(NamedTuple):
    """A thread's two keys of each of a slot's tiles, a word a tile
    (`load_window_key_counts`, `_load_coarse_bin_key_counts`), a group of
    tiles at a time (`group`): loaded once and held for a slot of one group;
    past it loaded again where each group is read, so a thread holds one
    group's words at a time."""

    #: ``load(g)``: group g's words.
    load: object
    num_tiles: int
    #: The words of a slot of one group, loaded once.
    held: list | None

    @property
    def groups(self) -> int:
        return tile_groups(self.num_tiles, wave_of(None))

    def group(self, g: int) -> list:
        return self.held if self.held is not None else self.load(g)


def _slot_key_counts(load, num_tiles: int) -> _SlotKeyCounts:
    held = load(0) if tile_groups(num_tiles, wave_of(None)) == 1 else None
    return _SlotKeyCounts(load, num_tiles, held)


def _window_src(tid, top, tile_key, fmt: LogitFormat):
    """The tile's window position of the slot's key ``2 tid`` below
    ``top``: ``2 tid - (top - tile key)``. A 32-bit tile key further below
    than the window reaches lies past it (-2), compared as keys: the
    distance of keys far apart passes an Int32."""
    if fmt.key_bits == 32:
        near = tile_key > top - 2 * THREADS
        return near.select(2 * tid - (top - tile_key), Int32(-2))
    return 2 * tid - (top - tile_key)


class WindowRead(enum.Enum):
    """How a wave aligns its tiles' 16-bit count pairs with the row window."""

    TILE_MAX = enum.auto()
    OFFSET = enum.auto()
    OFFSET_SHIFT = enum.auto()


def load_window_key_counts(
    counts,
    tile_max,
    top,
    tid,
    build,
    read,
    window_read: WindowRead,
) -> _SlotKeyCounts:
    """Keys 2 tid and 2 tid + 1 below ``top`` of each tile's window (its own
    max key down, int16 counts) laid onto the slot's: the slot's key d is the
    tile's ``d - (top - tile key)``, ``tile_max`` the lane's tiles' maxes (a
    group each). A word a tile, the first key's count low and the second's
    high, 0 past the tile's window. ``read``: whether the counts are read
    (uniform) and the access they are read by. Issued either way, through a
    resource of no extent (no access, every word 0) where not read."""
    num_tiles = build.geometry.num_tiles
    fmt = build.fmt
    is_read, access = read
    broadcast_offsets = window_read is not WindowRead.TILE_MAX
    r = rsrc(counts, is_read.select(Int64(num_tiles * WINDOW * 2), Int64(0)))
    wave_size = wave_of(None)

    def load(g):
        if broadcast_offsets:
            # One conversion per tile lane. A 16-bit key distance fits in int32.
            assert fmt.key_bits == 16
            offsets = top - max_key(tile_max[g], fmt)
        keys = []
        for c in range_constexpr(group_tiles(num_tiles, g, wave_size)):
            if broadcast_offsets:
                src = 2 * tid - readlane(offsets, c)
            else:
                tile_key = max_key(readlane(tile_max[g], c), fmt)
                src = _window_src(tid, top, tile_key, fmt)
            at = group_tile(c, g, wave_size) * WINDOW + fx.max(src, 0)
            w = _count_pair(r, at, access)
            if window_read is WindowRead.OFFSET_SHIFT:
                # Move the sign bit to bit 4 of the shift count. Only src=-1
                # keeps the first count in the high half of the word.
                shifted = w << ((src >> 27) & 16)
                keys.append((src >= -1).select(shifted, 0))
            else:
                keys.append((src >= 0).select(w, (src == -1).select(w << 16, 0)))
        return keys

    return _slot_key_counts(load, num_tiles)


def _load_coarse_bin_key_counts(counts, tid, num_tiles: int, access) -> _SlotKeyCounts:
    """Keys 2 tid and 2 tid + 1 of the floor's coarse bin, from each tile's
    count of it (`floor_bin_counts.store_fine_counts`, its top key first, in the
    tile's window counts, read by ``access``): a word a tile as
    `load_window_key_counts`', 0 past the bin. A tile's word ``at`` of its
    window: the tile the load's scalar offset, ``at`` the vector one every
    tile's load shares (every word within the resource, so the scalar part
    the bounds check leaves out reads as it would)."""
    r = rsrc(counts, num_tiles * WINDOW * 2)
    inside = 2 * tid < KEYS_PER_BIN
    at = fx.min(tid, KEYS_PER_BIN // 2 - 1)
    wave_size = wave_of(None)

    def load(g):
        # Every load of the group issued before any word is used: a use
        # between two loads holds the second until the first returns.
        words = [
            Int32(
                load_for(
                    access,
                    r,
                    at,
                    1,
                    soffset_bytes=group_tile(c, g, wave_size) * (WINDOW // 2) * 4,
                )
            )
            for c in range_constexpr(group_tiles(num_tiles, g, wave_size))
        ]
        return [inside.select(w, 0) for w in words]

    return _slot_key_counts(load, num_tiles)


def _load_floor_counts(
    f, counts_ptr, slot, num_tiles: int, threads, access: HandOffAccess
):
    """A pending slot's floor counts as its floor units left them (``f``
    `FLOOR_BIN_ARGS` by name), read as ``access`` says, every load issued
    before any is used: -> ``(floor bin, (ids, mass) above it, its key
    counts (`_load_coarse_bin_key_counts`), this lane's tiles' survivors'
    mass above the bin, a group each)``. ``threads``: the thread and its
    lane."""
    tid, lane = threads
    words = [
        load_pending_i32(access, f["floor_bin_ptr"], slot),
        load_pending_i32(access, f["n_above_ptr"], slot),
        load_pending_i32(access, f["mass_above_ptr"], 2 * slot),
        load_pending_i32(access, f["mass_above_ptr"], 2 * slot + 1),
    ]
    counts = counts_ptr + Int64(slot) * (num_tiles * WINDOW * 2)
    keys = _load_coarse_bin_key_counts(counts, tid, num_tiles, access)
    wave_size = wave_of(None)
    tile_mass = [
        load_pending_f32(
            access,
            f["survivor_mass_out"],
            slot * num_tiles + fx.min(group_tile(lane, g, wave_size), num_tiles - 1),
        )
        for g in range(tile_groups(num_tiles, wave_size))
    ]
    floor_bin, n_above, m_lo, m_hi = (uniform(w) for w in words)
    return floor_bin, (n_above, i64_of(m_lo, m_hi)), keys, tile_mass


def _key_prob_and_mass_fixed(n, d, top, m, scale, fmt: LogitFormat, frac_bits: int):
    """Key ``top - d``'s ``(unit, mass)``: its p in fixed point of
    ``frac_bits`` fraction bits (`floor_bin_counts.mass_unit`,
    0 for an empty key) and ``n`` times it."""
    p = hw_exp2((key_logit(top - d - fmt.key_offset, fmt) - m) * scale)
    unit = (n > 0).select(mass_unit(p, frac_bits), Int64(0))
    return unit, Int64(n) * unit


def _key_is_dropped(n_above, m_above, bounds):
    """Not `survives`, for a key past the first."""
    return (n_above >= bounds.top_k) | (m_above.to(Float64) >= bounds.top_p_mass)


@traced
def _run_filter_down_keys(
    sm, keys: _SlotKeyCounts, top, m, scale, bounds, above, ctx, fmt
):
    """This thread's two keys of the floor's run down from ``top``, past
    ``above`` = (ids, mass) above it: leaves in LDS the wave's lowest kept
    key and, from the thread where survival ends, the survivors' mass and
    whether a filled key lies past them. -> ``(each key's kept p as fp32,
    the keys' ids)``. ``ctx``: the thread, its lane and wave, and the
    mass's fraction bits."""
    tid, lane, wave, frac_bits = ctx
    n_off, m_off = above
    d0 = 2 * tid
    n0 = Int32(0)
    n1 = Int32(0)
    for group in range_constexpr(keys.groups):
        words = keys.group(group)
        for g in range_constexpr(0, len(words), _PACKED_COUNT_WORDS_WITHOUT_CARRY):
            s = words[g]
            for w in words[g + 1 : g + _PACKED_COUNT_WORDS_WITHOUT_CARRY]:
                s = s + w
            n0 = n0 + lo_u(s)
            n1 = n1 + hi_u(s)
    u0, mass0 = _key_prob_and_mass_fixed(n0, d0, top, m, scale, fmt, frac_bits)
    u1, mass1 = _key_prob_and_mass_fixed(n1, d0, top - 1, m, scale, fmt, frac_bits)
    scans = block_excl_scans(
        [n0 + n1] + split_mass_limbs(mass0 + mass1, _SCAN_LIMB_BITS, _SCAN_LIMBS),
        lane,
        wave,
        sm.scan.ptr,
        cta_waves(wave_of(None)),
    )
    n_scan, total = scans[0]
    n_at = n_off + n_scan
    m_at = m_off + join_mass_limbs([s for s, _ in scans[1:]], _SCAN_LIMB_BITS)
    # the top key always survives
    a0 = survives(n_at, m_at, bounds) | (d0 == 0)
    a1 = survives(n_at + n0, m_at + mass0, bounds)
    end0 = a0 & _key_is_dropped(n_at + n0, m_at + mass0, bounds)
    end1 = a1 & (
        (tid == THREADS - 1)
        | _key_is_dropped(n_at + n0 + n1, m_at + mass0 + mass1, bounds)
    )
    if end0 | end1:
        survivors = end0.select(m_at + mass0, m_at + mass0 + mass1)
        upto = end0.select(n_scan + n0, n_scan + n0 + n1)
        lo, hi = i64_words(survivors)
        fx.ptr_store(lo, sm.ends.ptr)
        fx.ptr_store(hi, sm.ends.ptr + 1)
        fx.ptr_store((total > upto).select(Int32(1), Int32(0)), sm.ends.ptr + 2)
    kept0 = (n0 > 0) & a0
    kept1 = (n1 > 0) & a1
    floor_d = intrinsic_lane_max(
        (kept0 | kept1).select(d0 | kept1.select(Int32(1), Int32(0)), Int32(-1))
    )
    if lane == 0:
        fx.ptr_store(floor_d, sm.top.ptr + wave)
    unit = float(2.0**-frac_bits)
    return (
        kept0.select(u0.to(Float32) * unit, Float32(0.0)),
        kept1.select(u1.to(Float32) * unit, Float32(0.0)),
        total,
    )


def _tile_survivor_mass_leaf(keys, kept_p0, kept_p1, c):
    """Tile c's survivors' mass over a thread's two keys (0 past the tiles):
    a `lane_reduce_scatter` leaf, traced where the halving takes it."""
    if c >= len(keys):
        return Float32(0.0)
    return lo_u(keys[c]).to(Float32) * kept_p0 + hi_u(keys[c]).to(Float32) * kept_p1


@traced
def _store_wave_tile_survivor_mass(
    sm, keys: _SlotKeyCounts, kept_p0, kept_p1, lane, wave
):
    """Each tile's survivors' mass over this wave's keys, into LDS
    (`layout.wave_tile_words`), a group of tiles at a time."""
    lanes = tile_reduce_lanes(keys.num_tiles, wave_of(None))
    narrowest_first = tuple(reversed(wave_offsets()))
    for g in range_constexpr(keys.groups):
        mass = functools.partial(
            _tile_survivor_mass_leaf, keys.group(g), kept_p0, kept_p1
        )
        total, at = lane_reduce_scatter(mass, lanes, narrowest_first, lane)
        if lane < lanes:
            fx.ptr_store(total, at_group(sm.tile_mass.ptr, g) + wave * lanes + at)


@traced
def _find_floor(sm, keys: _SlotKeyCounts, top, m, scale, bounds, above, ctx, fmt):
    """The floor down ``keys`` (`_run_filter_down_keys`, ``ctx`` its):
    ``(floor key, 1 / Z_f, this lane's tiles' survivors' mass among the keys
    (a group each), whether a filled key lies past the survivors, the keys'
    ids)``."""
    _, lane, wave, frac_bits = ctx
    kept_p0, kept_p1, total = _run_filter_down_keys(
        sm, keys, top, m, scale, bounds, above, ctx, fmt
    )
    _store_wave_tile_survivor_mass(sm, keys, kept_p0, kept_p1, lane, wave)
    gpu.barrier()
    groups = keys.groups
    wave_size = wave_of(None)
    lanes = tile_reduce_lanes(keys.num_tiles, wave_size)
    floor_d = fx.ptr_load(sm.top.ptr)
    survivor_mass = [Float32(0.0) for _ in range(groups)]
    for w in range_constexpr(cta_waves(wave_size)):
        floor_d = fx.max(floor_d, fx.ptr_load(sm.top.ptr + w))
        for g in range_constexpr(groups):
            survivor_mass[g] = survivor_mass[g] + fx.ptr_load(
                at_group(sm.tile_mass.ptr, g) + w * lanes + fx.min(lane, lanes - 1)
            )
    survivors = i64_of(fx.ptr_load(sm.ends.ptr), fx.ptr_load(sm.ends.ptr + 1))
    inv_z_f = Float32(Float64(float(2**frac_bits)) / survivors.to(Float64))
    past = fx.ptr_load(sm.ends.ptr + 2) != 0
    return top - floor_d, inv_z_f, survivor_mass, past, total


def _gather_q_and_draft_logit(
    q_loads, draft, token_logits, q_ctx, is_filtered: bool = False
):
    """A slot's stored q's logits (`q_candidates.gather_q_candidate_logits`,
    ``q_ctx`` and ``is_filtered`` its) and its draft id x's, issued once
    their words land (``q_loads``; ``draft`` x's input entry and whether the
    slot drafts): -> ``(its QCandidates, x, x's logit)``. x's logit is read
    on a draft slot alone, so a slot without one waits on no access of its
    own; all of them kept issued here, read where p_f(x), p_at or the record
    takes them."""
    x_entry, is_draft = draft
    loaded = gather_q_candidate_logits(q_loads, token_logits, q_ctx, is_filtered)
    x = uniform(x_entry)
    lx = uniform_logit_where(token_logits, x, is_draft, q_ctx[-2], q_ctx[-1])
    keep_issued()
    return loaded, x, lx


@traced
def _store_draft_token(x, is_draft, tid, out):
    """A draft slot's draft id x into ``out``: its pointer, the slot and
    the access it is stored by."""
    ptr, slot, access = out
    if is_draft & (tid == 0):
        store_pending(access, x, ptr, slot)


@traced
def _finish(
    sm, span, draft, stats, out, q, loaded: QCandidates, ctx, access: HandOffAccess
):
    """Store a sampled slot's p_f and, for a draft slot, p_f(x), q(x) and
    its stored q's (module doc, items 3 and 4): ``draft`` its draft id x
    and x's logit, ``q`` its stored ids and probabilities
    (`issued_q_candidate_words`, a pending slot's `load_q_candidate_words`) and
    p_at, ``loaded`` its `QCandidates`;
    ``out`` `RENORM_OUTPUT_ARGS`' by name, stored as ``access`` says (the
    chain's reader can be a later launch, a request CTA in the chain
    launch or the fused head's verdict after RENORMED)."""
    slot_in_req, num_draft_tokens, slot = span
    x, lx = draft
    m, scale, inv_z_f, floor_key, survivor_mass = stats
    tid = ctx[0]
    geometry, fmt = ctx[-2:]
    num_tiles = geometry.num_tiles
    if tid == 0:
        store_pending(access, m, out["row_max_out"], slot)
        store_pending(access, inv_z_f, out["inv_z_f_out"], slot)
        store_pending(access, floor_key, out["floor_key_out"], slot)
        store_pending(access, loaded.q_count, out["q_candidate_count_out"], slot)
    _store_slot_tile_values(
        survivor_mass, out["survivor_mass_out"], slot, num_tiles, tid, access
    )
    px = Float32(0.0)
    qx = Float32(0.0)
    p_f_on_q_candidates = Float32(0.0)
    stored_share = [Float32(0.0) for _ in range(tile_groups(num_tiles, wave_of(None)))]
    if slot_in_req < num_draft_tokens:
        lx = uniform_f32(lx)
        kept = (max_key(lx, fmt) >= floor_key) & (inv_z_f > 0.0)
        px = kept.select(hw_exp2((lx - m) * scale) * inv_z_f, Float32(0.0))
        if loaded.has_q:
            qx, p_f_on_q_candidates, stored_share = p_at_q_candidates(
                sm,
                q,
                loaded,
                x,
                (m, scale, inv_z_f, floor_key, slot),
                ctx,
                access,
            )
    if tid == 0:
        store_pending(access, px, out["px_out"], slot)
        store_pending(access, qx, out["qx_out"], slot)
        store_pending(access, p_f_on_q_candidates, out["p_f_on_q_candidates_out"], slot)
    _store_slot_tile_values(
        stored_share,
        out["survivor_mass_on_q_candidates_out"],
        slot,
        num_tiles,
        tid,
        access,
    )


@traced
def _store_slot_tile_values(
    values, ptr, slot, num_tiles: int, tid, access: HandOffAccess
):
    """A slot's per-tile ``values`` (a lane its tile of each group) stored
    at ``ptr``'s ``[num_slots, num_tiles]`` row, by the first wave, as
    ``access`` says."""
    wave_size = wave_of(None)
    for g in range_constexpr(tile_groups(num_tiles, wave_size)):
        if tid < group_tiles(num_tiles, g, wave_size):
            tile = group_tile(tid, g, wave_size)
            store_pending(access, values[g], ptr, slot * num_tiles + tile)


def _pending_hand_off_args(queue_pending: bool) -> tuple:
    """Only the queued floor units need zeroed coarse bins and a done word."""
    return PENDING_QUEUE_ARGS if queue_pending else PENDING_RECORD_ARGS


class RenormAccess(NamedTuple):
    """How a slot's renorm (`renorm_slot`) and a pending slot's finish
    (`finish_pending_slot`) reach the hand-offs around them, each by its
    reader's `hand_off.HandOffAccess`; a finish's outputs are always read in
    its own launch (`WITHIN_LAUNCH`)."""

    #: The tile statistics and window counts the slot reads.
    tile_stats: HandOffAccess
    #: The slot's outputs (`_finish`, its argmax and draft id), the chain's.
    outputs: HandOffAccess
    #: A pending slot's max and record: its renorm's stores, its finish's
    #: loads.
    pending_record: HandOffAccess
    #: A pending slot's floor counts, its finish's loads.
    floor_counts: HandOffAccess


#: `ratio_verify`'s launches: the statistics and the renorm's outputs and
#: pending records read past a launch boundary, the floor counts in the
#: chain launch that counts them.
RATIO_VERIFY_LAUNCHES = RenormAccess(
    ACROSS_LAUNCHES, ACROSS_LAUNCHES, ACROSS_LAUNCHES, WITHIN_LAUNCH
)


class RenormBuildParams(NamedTuple):
    """A renorm build's constants (`renorm_build_params`), its build key:
    `launch_keys.renorm_symbol`'s parameters in their order."""

    slots_per_req: int
    geometry: LogitShards
    num_q_candidates: int
    filtered: bool
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    num_index_entry_words: int
    fmt: LogitFormat

    @property
    def q_entries_per_thread(self) -> int:
        """Stored q ids a thread (`layout.q_entries_per_thread_for`)."""
        return q_entries_per_thread_for(self.num_q_candidates)


def _finish_slot(
    sm, launch, span, draft, stats, q, build: RenormBuildParams, ctx, access
):
    """A sampled slot's outputs not pending (`_finish`), stored as
    ``access`` says, its output arguments read here off ``launch``'s kernel:
    ``q`` its stored ids and probabilities and its `QCandidates`."""
    slot, kernel, vocab_size = launch
    slot_in_req, num_draft_tokens = span
    (ids, probs), loaded = q
    tid, lane, wave, _ = ctx
    outputs = read_stage_args(kernel, (*RENORM_OUTPUT_ARGS, "p_at_q_candidates_out"))
    _finish(
        sm,
        (slot_in_req, num_draft_tokens, slot),
        draft,
        stats,
        outputs,
        (ids, probs, outputs["p_at_q_candidates_out"]),
        loaded,
        (
            tid,
            lane,
            wave,
            build.num_q_candidates,
            build.q_entries_per_thread,
            vocab_size,
            build.geometry,
            build.fmt,
        ),
        access,
    )


def _stamp_gathered_logits(stamp):
    """Optional consumer hook immediately after issuing the gathered reads."""
    if const_expr(stamp is not None):
        stamp()


def _gather_parked_q_and_draft(sm, q_loads, draft, q, out):
    """A slot's stored q's ids parked in ``sm`` once they land (its
    probabilities copied there as issued), then its logits and x's gathered
    (`_gather_q_and_draft_logit`; ``q`` the token's logits and the gather's
    context), x stored to ``out`` on a draft slot (`_store_draft_token`'s):
    -> ``(its QCandidates, x, x's logit)``."""
    token_logits, q_ctx = q
    _, is_draft = draft
    tid = q_ctx[0]
    park_q_candidate_ids(sm, tid, q_loads.ids)
    # parked ahead of the gather, its addresses computed and issued past it
    keep_issued()
    loaded, x, lx = _gather_q_and_draft_logit(
        q_loads, draft, token_logits, q_ctx, is_filtered=True
    )
    _store_draft_token(x, is_draft, tid, out)
    return loaded, x, lx


@traced
def _renorm_filtered_slot(
    sm, launch, tiles, span, draft, q, build, ctx, stamp, window_read
):
    """A filtered build's slot past its tile statistics (``tiles``, with
    whether it samples): a sampled slot's window counts issued first, the
    stored q's logits and x's past them, parked under its floor; a greedy
    slot's x stored alone. ``launch``: the slot, the kernel's context, its
    slot arguments, `RenormAccess` and ``queue_pending`` from `renorm_slot`. ->
    whether the slot is pending."""
    slot, kernel, slot_args, access, queue_pending = launch
    tile_max, m, sound, z, share, scale, sampled = tiles
    slot_in_req, num_draft_tokens, temp, top_k, top_p = span
    q_loads, token_logits, q_ctx = q
    tid = ctx[0]
    fmt = build.fmt
    vocab_size = slot_args["vocab_size"]
    num_tiles = build.geometry.num_tiles
    out = (slot_args["draft_token_out"], slot, access.outputs)
    pending = Int32(0)
    if sampled:
        floor_key = Int32(fmt.no_floor)
        inv_z_f = Float32(0.0)
        survivor_mass = share
        top = max_key(m, fmt)
        bounds = filter_bounds(top_k, top_p, z, ctx[-1])
        counts = slot_args["counts_ptr"] + Int64(slot) * (num_tiles * WINDOW * 2)
        # the window counts issued before the q's gather waits on its words,
        # the gather landing under the floor; issued whatever the slot, so no
        # branch's merge holds them
        is_read = reads_window_counts(temp, sound, top_k, top_p, vocab_size)
        is_floored = uniform(is_read.select(Int32(1), Int32(0))) != 0
        keys = load_window_key_counts(
            counts,
            tile_max,
            top,
            tid,
            build,
            (is_floored, access.tile_stats),
            window_read,
        )
        keep_issued()
        # the scheduler moves nothing across: no read of the q's words (its
        # count's readfirstlane among them) hoisted ahead of the counts
        rocdl.sched_barrier(0)
        loaded, x, lx = _gather_parked_q_and_draft(
            sm, q_loads, draft, (token_logits, q_ctx), out
        )
        if is_floored:
            floor_key, inv_z_f, survivor_mass, past, total = _find_floor(
                sm, keys, top, m, scale, bounds, (Int32(0), Int64(0)), ctx, fmt
            )
            pending = ((~past) & (total < vocab_size)).select(Int32(1), Int32(0))
        else:
            # 1 / Z where no floor sets 1 / Z_f, off the floored path
            inv_z_f = sound.select(Float32(1.0) / z, Float32(0.0))
        _stamp_gathered_logits(stamp)
        if pending != 0:
            record = {
                PendingRecord.Z: z,
                PendingRecord.SCALE: scale,
                PendingRecord.TOP_K: top_k,
                PendingRecord.TOP_P: top_p,
                PendingRecord.DRAFTS: num_draft_tokens,
                PendingRecord.DRAFT: x,
                PendingRecord.DRAFT_LOGIT: lx,
                PendingRecord.Q_ROW: recorded_q_row(loaded),
                PendingRecord.Q_COUNT: loaded.q_count,
            }
            store_pending_slot(
                slot,
                m,
                record,
                loaded.logits,
                read_stage_args(kernel, _pending_hand_off_args(queue_pending)),
                build.num_q_candidates,
                tid,
                access.pending_record,
                queue_pending,
            )
        if pending == 0:
            _finish_slot(
                sm,
                (slot, kernel, vocab_size),
                (slot_in_req, num_draft_tokens),
                (x, lx),
                (m, scale, inv_z_f, floor_key, survivor_mass),
                (parked_q_candidate_words(sm, tid, build.q_entries_per_thread), loaded),
                build,
                ctx,
                access.outputs,
            )
    else:
        x_entry, is_draft = draft
        _store_draft_token(uniform(x_entry), is_draft, tid, out)
    return pending


@traced
def renorm_slot(
    sm,
    slot,
    kernel,
    build: RenormBuildParams,
    token_logits_of,
    access: RenormAccess,
    *,
    queue_pending: bool,
    await_tile_stats=None,
    stamp=None,
    window_read: WindowRead = WindowRead.TILE_MAX,
):
    """One slot's renorm (module doc) from its tile statistics, a pending
    slot's stored with its record for what finishes it
    (`finish_pending_slot`): the chain launch's floor units when
    ``queue_pending`` is true, otherwise the slot's own CTA. Each part reads
    its arguments from the kernel context at its start (`renorm_context`,
    `kernargs.read_stage_args`); ``sm`` a `renorm_smem` allocated. The
    slot's token logits read through ``token_logits_of(base, args)`` (a
    reader of `logits.StepTokenLogits`' methods, ``base`` its token's
    `logits.token_logits_base`, ``args`` the arguments read by name), its
    hand-offs reached as ``access`` says. ``await_tile_stats(q_loads,
    token_logits)``: the wait for its tile statistics where their writers
    run in the same launch (the mono LM head's TP peers, whose logits they
    announce too), past the slot's reads of its own (its span, request,
    draft id and stored q), given its stored q as issued
    (`issue_q_candidate_loads`) and its token logits' reader, whose reads of
    the stored q's logits the wait may prepare (the mono LM head's hand
    them over its ranks); None: they come from an earlier launch, read
    first. If supplied, ``stamp()`` observes the first gathered logits read.
    ``window_read`` selects the tile maximum or a precomputed key offset
    for the window counts (`WindowRead`).
    -> whether the slot is pending."""
    tid = fx.thread_idx.x
    lane = tid % wave_of(None)
    wave = uniform_below(tid // wave_of(None), cta_waves(wave_of(None)))
    frac_bits = mass_frac_bits(build.geometry.vocab_size)
    ctx = (tid, lane, wave, frac_bits)
    has_per_req_filters = (build.has_per_req_top_k, build.has_per_req_top_p)
    # a filtered build's floor arguments with the head's: one wait for both
    slot_args = read_stage_args(
        kernel, (*SLOT_INPUT_ARGS, *(FLOOR_ARGS if build.filtered else ()))
    )
    vocab_size = slot_args["vocab_size"]
    num_tiles = build.geometry.num_tiles
    fmt = build.fmt
    tile_stats = (
        slot_args["tile_max_ptr"],
        slot_args["tile_argmax_ptr"],
        slot_args["tile_exp_sum_ptr"],
    )
    # What the slot and its request alone locate, issued before the span:
    # nothing of it waits on cu_num_draft_tokens.
    handed = None
    if const_expr(await_tile_stats is None):
        handed = _load_tile_stats(tile_stats, slot, num_tiles, lane, access.tile_stats)
    temp = uniform_f32(ld_f32(slot_args["temperatures"], slot // build.slots_per_req))
    q_row_base = load_q_row_base(slot_args["q_row_base"], slot // build.slots_per_req)
    if const_expr(build.filtered):
        # the request's bounds too: the window counts' issue waits on
        # nothing past these
        top_k, top_p = request_filter(
            slot // build.slots_per_req,
            *FilterArgs(*(slot_args[k] for k in FILTER_ARGS)),
            *has_per_req_filters,
        )
    # ... and kept issued here: none of them sinks into the branch that reads
    # them, past the waits for the stored q and the draft id
    keep_issued()
    (req_idx, slot_in_req, start, num_draft_tokens), base = slot_span_and_logits_base(
        slot,
        slot_args["cu_num_draft_tokens"],
        logits_args(slot_args),
        build.slots_per_req,
        fmt,
    )
    # The draft id x read with the stored q, whatever the slot (one without a
    # draft reads entry 0's id, which nothing past it reads): no branch holds
    # it, and it is waited on past the q's issue, so its wait follows none of
    # the q's loads.
    is_draft = slot_in_req < num_draft_tokens
    x_entry = load_index_entry(
        slot_args["input_ids"],
        is_draft.select(
            verify_token_index(slot_in_req, req_idx, start, num_draft_tokens) + 1,
            Int32(0),
        ),
        build.num_index_entry_words,
    )
    # The stored q issued whole before the statistics: nothing of it waits on
    # them or the floor.
    early = read_stage_args(kernel, (*Q_READ_ARGS, "vocab_shard_stride"))
    token_logits = token_logits_of(base, early)
    q_ctx = (tid, build.num_q_candidates, build.q_entries_per_thread)
    q_loads = issue_q_candidate_loads(
        tuple(early[k] for k in Q_READ_ARGS),
        (q_row_base, slot_in_req, num_draft_tokens),
        q_ctx,
        sm.q_probs_park if build.filtered else None,
    )
    q_ctx = (*q_ctx, vocab_size, build.geometry, fmt)
    if const_expr(await_tile_stats is not None):
        # the statistics, and the logits the gather reads, past their
        # announcement: every read of the slot's own issued before it
        await_tile_stats(q_loads, token_logits)
        handed = _load_tile_stats(tile_stats, slot, num_tiles, lane, access.tile_stats)
    if const_expr(build.filtered):
        # gathered past the window counts' issue (below)
        keep_issued()
        gathered = None
    else:
        # gathered as soon as the q words land, under the statistics
        gathered = _gather_q_and_draft_logit(
            q_loads, (x_entry, is_draft), token_logits, q_ctx
        )
    pending = Int32(0)
    if slot_in_req <= num_draft_tokens:
        scale = exp2_scale(temp)
        if const_expr(not build.filtered):
            loaded, x, lx = gathered
            q_candidate_words = issued_q_candidate_words(q_loads)
            draft_token_out = (slot_args["draft_token_out"], slot, access.outputs)
            _store_draft_token(x, is_draft, tid, draft_token_out)
        sampled = temp > SAMPLER_EPS
        tile_max, m, argmax, sound, z, share = _tile_stats(handed, scale)
        if tid == 0:
            store_pending(access.outputs, argmax, slot_args["argmax_out"], slot)
        if const_expr(build.filtered):
            pending = _renorm_filtered_slot(
                sm,
                (slot, kernel, slot_args, access, queue_pending),
                (tile_max, m, sound, z, share, scale, sampled),
                (slot_in_req, num_draft_tokens, temp, top_k, top_p),
                (x_entry, is_draft),
                (q_loads, token_logits, q_ctx),
                build,
                ctx,
                stamp,
                window_read,
            )
        else:
            if sampled:
                floor_key = Int32(fmt.no_floor)
                inv_z_f = sound.select(Float32(1.0) / z, Float32(0.0))
                survivor_mass = share
                _stamp_gathered_logits(stamp)
                _finish_slot(
                    sm,
                    (slot, kernel, vocab_size),
                    (slot_in_req, num_draft_tokens),
                    (x, lx),
                    (m, scale, inv_z_f, floor_key, survivor_mass),
                    (q_candidate_words, loaded),
                    build,
                    ctx,
                    access.outputs,
                )
    return pending


@traced
def finish_pending_slot(sm, slot, kernel, build: RenormBuildParams, access):
    """A pending slot's finish once its floor counts are whole, by the last
    standalone floor unit or by the slot CTA on each head rank. Its record
    (`layout.PendingRecord`: what its slot CTA held of it when it queued
    it), its max and its floor counts are read in one batch, as ``access`` (a
    `RenormAccess`) says, its stored q's ids and probabilities (the q
    store's inputs) as soon as the record says where they lie, then the
    floor down its coarse bin and the slot's outputs (`_finish`), as
    `renorm_slot` stores them where the floor lies in the window, read in
    the finish's own launch. ``kernel``: `renorm_context`'s; ``sm`` a
    `renorm_smem` allocated."""
    # Pinned: the finish's lane math built here, none hoisted out of the
    # floor units' loop around it.
    tid = dpp_pin_tid(fx.thread_idx.x, THREADS)
    lane = tid % wave_of(None)
    wave = uniform_below(tid // wave_of(None), cta_waves(wave_of(None)))
    vocab_size = build.geometry.vocab_size
    frac_bits = mass_frac_bits(vocab_size)
    num_tiles = build.geometry.num_tiles
    fmt = build.fmt
    f = read_stage_args(kernel, PENDING_FINISH_ARGS)
    head, logits = load_pending_record(
        access.pending_record, f["pending_record"], slot, build.num_q_candidates, tid
    )
    m = load_pending_f32(access.pending_record, f["row_max_out"], slot)
    floor_bin, above, keys, tile_mass = _load_floor_counts(
        f, f["counts_ptr"], slot, num_tiles, (tid, lane), access.floor_counts
    )
    record = {field: uniform(w) for field, w in head.items()}
    loaded = recorded_q_candidates(
        record[PendingRecord.Q_ROW],
        record[PendingRecord.Q_COUNT],
        logits,
        tid,
        build.num_q_candidates,
        build.q_entries_per_thread,
    )
    outputs = read_stage_args(kernel, (*RENORM_OUTPUT_ARGS, *Q_ARGS))
    ids, probs = load_q_candidate_words(
        outputs["q_ids"],
        outputs["q_probs"],
        loaded,
        build.q_entries_per_thread,
        build.num_q_candidates,
    )
    z = record[PendingRecord.Z].bitcast(Float32)
    scale = record[PendingRecord.SCALE].bitcast(Float32)
    top_p = record[PendingRecord.TOP_P].bitcast(Float32)
    bounds = filter_bounds(record[PendingRecord.TOP_K], top_p, z, frac_bits)
    m = uniform_f32(m)
    floor_key, inv_z_f, bin_mass, _, _ = _find_floor(
        sm,
        keys,
        max_key(m, fmt) - floor_bin * KEYS_PER_BIN,
        m,
        scale,
        bounds,
        above,
        (tid, lane, wave, frac_bits),
        fmt,
    )
    slot_in_req = slot - (slot // build.slots_per_req) * build.slots_per_req
    _finish(
        sm,
        (slot_in_req, record[PendingRecord.DRAFTS], slot),
        (
            record[PendingRecord.DRAFT],
            record[PendingRecord.DRAFT_LOGIT].bitcast(Float32),
        ),
        (m, scale, inv_z_f, floor_key, [t + s for t, s in zip(tile_mass, bin_mass)]),
        outputs,
        (ids, probs, outputs["p_at_q_candidates_out"]),
        loaded,
        (
            tid,
            lane,
            wave,
            build.num_q_candidates,
            build.q_entries_per_thread,
            vocab_size,
            build.geometry,
            fmt,
        ),
        WITHIN_LAUNCH,
    )


@functools.cache
def renorm_smem(geometry: LogitShards, wave_size: int, q_park_words: int = 0):
    """A slot's renorm's LDS (`renorm_slot`'s and `finish_pending_slot`'s
    ``sm``), over ``geometry``'s tiles, on a target of ``wave_size`` lanes;
    ``q_park_words`` > 0 (a filtered renorm launch's): the stored q's ids
    and probabilities parked across the floor
    (`q_candidates.park_q_candidate_ids`, `issue_q_candidate_loads`'
    ``probs_park``)."""
    tile_words = wave_tile_words(geometry.num_tiles, wave_size)
    num_waves = cta_waves(wave_size)

    @fx.struct
    class Smem:
        scan: fx.Array[Int32, 4 * num_waves, 16]
        top: fx.Array[Int32, num_waves, 16]
        ends: fx.Array[Int32, 4, 16]
        tile_mass: fx.Array[Float32, tile_words, 16]
        share: fx.Array[Float32, tile_words, 16]
        p_f_total: fx.Array[Float32, num_waves, 16]
        qx_total: fx.Array[Float32, num_waves, 16]
        if q_park_words:
            q_ids_park: fx.Array[Int32, q_park_words, 16]
            q_probs_park: fx.Array[Float32, q_park_words, 16]

    return Smem


def renorm_context(fields, params, named, c: RenormBuildParams) -> dict:
    """A kernel's context for `renorm_slot` and `finish_pending_slot`
    (`kernargs.read_stage_args`): the
    renorm's arguments by name (``named``: each one of the kernel's
    ``params``, by its own name, ``fields`` their places in its segment,
    `kernargs.arg_fields`), those a build ``c`` fixes fixed, so no stage
    reads them; read where each stage starts in a filtered build, kept as
    parameters in an unfiltered one (one stage)."""
    args = dict(named)
    if c.geometry.num_vocab_shards == 1:
        # One shard: no stride to read (`tile_read`, `logit_offset`).
        args["vocab_shard_stride"] = 0
    # Each filter's one form the build reads (`request_filter`): a load
    # nothing reads still waits ahead of the next one into its registers.
    args["top_k_val" if c.has_per_req_top_k else "top_k_ptr"] = 0
    args["top_p_val" if c.has_per_req_top_p else "top_p_ptr"] = 0
    if not c.filtered:
        return {"args": args}
    return {"args": args, "arg_fields": arg_fields(fields, params, args)}


def renorm_build_params(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    num_index_entry_words: int,
    fmt: LogitFormat,
) -> RenormBuildParams:
    """A renorm build's constants: the renorm launch's (`_build`) and the
    chain and fused head's finish from floor counts. Filtered verification
    needs a 16-bit logit format for the floor counts."""
    assert not filtered or fmt.key_bits == COUNTED_KEY_BITS, (filtered, fmt)
    return RenormBuildParams(
        slots_per_req,
        geometry,
        num_q_candidates,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        num_index_entry_words,
        fmt,
    )


@functools.cache
def _build(build: RenormBuildParams):
    """The renorm of every slot, a CTA each; filtered, its pending slots
    queued (`pending_floor_queue`, in `queue_parts` parts) for the chain
    launch's floor units (`pending_floor_helper_ctas`)."""
    wave_size = wave_of(None)
    parts = queue_parts(wave_size)
    q_park_words = THREADS * build.q_entries_per_thread if build.filtered else 0
    Smem = renorm_smem(build.geometry, wave_size, q_park_words)
    name = renorm_symbol(*build)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def renorm(
        logits: Int64,
        logits_stride: Int32,
        cu_num_draft_tokens: Int64,
        input_ids: Int64,
        temperatures: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_ptr: Int64,
        tile_argmax_ptr: Int64,
        tile_exp_sum_ptr: Int64,
        counts_ptr: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        q_row_base: Int64,
        row_max_out: Int64,
        inv_z_f_out: Int64,
        floor_key_out: Int64,
        argmax_out: Int64,
        draft_token_out: Int64,
        px_out: Int64,
        qx_out: Int64,
        p_f_on_q_candidates_out: Int64,
        survivor_mass_out: Int64,
        survivor_mass_on_q_candidates_out: Int64,
        p_at_q_candidates_out: Int64,
        q_candidate_count_out: Int64,
        pending_record: Int64,
        coarse_count: Int64,
        coarse_mass: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        sync_next: Int64,
        vocab_size: Int32,
        vocab_shard_stride: Int32,
    ):
        # Every argument by name, before any other local; each stage's read
        # at its start (`kernargs.read_stage_args`).
        got = locals()
        fields = kernarg_fields(python_signature(renorm))
        params = {n: got[n] for n in fields}
        kernel = renorm_context(fields, params, params, build)
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        pending = renorm_slot(
            sm,
            bid,
            kernel,
            build,
            step_token_logits,
            RATIO_VERIFY_LAUNCHES,
            queue_pending=True,
        )
        if const_expr(build.filtered):
            announce_args = read_stage_args(kernel, ANNOUNCE_ARGS)
            queue_if_pending_and_signal(
                announce_args["sync"],
                announce_args["sync_next"],
                announce_args["queue"],
                announce_args["done"],
                pending,
                bid,
                (parts, queue_part_capacity(fx.grid_dim.x, parts)),
                tid,
            )

    @launcher(name)
    def launch(
        logits: Int64,
        logits_stride: Int32,
        cu_num_draft_tokens: Int64,
        input_ids: Int64,
        temperatures: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_ptr: Int64,
        tile_argmax_ptr: Int64,
        tile_exp_sum_ptr: Int64,
        counts_ptr: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        q_row_base: Int64,
        row_max_out: Int64,
        inv_z_f_out: Int64,
        floor_key_out: Int64,
        argmax_out: Int64,
        draft_token_out: Int64,
        px_out: Int64,
        qx_out: Int64,
        p_f_on_q_candidates_out: Int64,
        survivor_mass_out: Int64,
        survivor_mass_on_q_candidates_out: Int64,
        p_at_q_candidates_out: Int64,
        q_candidate_count_out: Int64,
        pending_record: Int64,
        coarse_count: Int64,
        coarse_mass: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        sync_next: Int64,
        vocab_size: Int32,
        vocab_shard_stride: Int32,
        num_slots: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        renorm(
            logits,
            logits_stride,
            cu_num_draft_tokens,
            input_ids,
            temperatures,
            top_k_ptr,
            top_k_val,
            top_p_ptr,
            top_p_val,
            tile_max_ptr,
            tile_argmax_ptr,
            tile_exp_sum_ptr,
            counts_ptr,
            q_ids,
            q_probs,
            q_meta,
            q_row_base,
            row_max_out,
            inv_z_f_out,
            floor_key_out,
            argmax_out,
            draft_token_out,
            px_out,
            qx_out,
            p_f_on_q_candidates_out,
            survivor_mass_out,
            survivor_mass_on_q_candidates_out,
            p_at_q_candidates_out,
            q_candidate_count_out,
            pending_record,
            coarse_count,
            coarse_mass,
            queue,
            coarse_done,
            done,
            sync,
            sync_next,
            vocab_size,
            vocab_shard_stride,
        ).launch(grid=(num_slots,), block=(THREADS,), stream=stream)

    return launch


class RenormRegions(NamedTuple):
    """The regions a renorm launch reads and writes: the tile statistics it
    renorms from, its own outputs, the pending slots' floor work and the
    launch's sync words (set ``sync_set``, `FilteredLaunch.sync_set`; unread
    unfiltered)."""

    stats: TileStats
    renorm: RenormedProbs
    floor: FloorWork
    floor_sync: FloorSync
    sync_set: int


class RenormBuild(NamedTuple):
    """What a renorm launch is built for beyond its logits: the step's
    filters (`sampling_filter.RequestFilters`), its input ids' words
    (`launch_keys.index_entry_words`), the q store's ``num_q_candidates``
    and ``slots_per_req``."""

    filters: object
    num_index_entry_words: int
    num_q_candidates: int
    slots_per_req: int


def renorm_key(layout: LogitLayout, build: RenormBuild) -> RenormBuildParams:
    """The renorm build key (`renorm_build_params`) of a verify's logits
    (``layout``) and ``build``: the renorm launch's, and that of the chain
    launch's finish."""
    filters = build.filters
    return renorm_build_params(
        build.slots_per_req,
        layout.geometry,
        build.num_q_candidates,
        filters.filtered,
        filters.has_per_req_top_k,
        filters.has_per_req_top_p,
        build.num_index_entry_words,
        layout.fmt,
    )


def hand_off_regions(floor: FloorWork) -> tuple:
    """The `FloorWork` regions the renorm launch writes, in its arguments'
    order: its pending slots' hand-off and every slot's done word."""
    return (
        floor.record,
        floor.coarse_count,
        floor.coarse_mass,
        floor.queue,
        floor.coarse_done,
        floor.done,
    )


def top_k_top_p_renorm_from_tile_stats(
    layout: LogitLayout,
    values: StepValues,
    build: RenormBuild,
    regions: RenormRegions,
    num_slots: int,
) -> None:
    """Renorm the batch's ``num_slots`` slots from their tile statistics
    into ``regions.renorm``; filtered, a pending slot (module doc, item 2)
    is queued through ``regions.floor`` for the chain launch's floor units
    (`pending_floor_helper_ctas`), which find its floor and finish it.
    ``layout`` the logits' and ``values`` the step's (`ratio_verify`)."""
    geometry = layout.geometry
    launch = _build(renorm_key(layout, build))
    arg = VerifyArg
    launch_replay.launch(
        launch,
        *step_args(values, arg.LOGITS),
        layout.logits_stride,
        *step_args(
            values,
            arg.CU_NUM_DRAFT_TOKENS,
            arg.INPUT_IDS,
            arg.TEMPERATURES,
            arg.TOP_K_PTR,
            arg.TOP_K_VAL,
            arg.TOP_P_PTR,
            arg.TOP_P_VAL,
        ),
        *(t.data_ptr() for t in regions.stats),
        *step_args(values, arg.Q_IDS, arg.Q_PROBS, arg.Q_META, arg.Q_ROW_BASE),
        *(t.data_ptr() for t in regions.renorm),
        *(t.data_ptr() for t in hand_off_regions(regions.floor)),
        # A filtered launch's sync set and the next's; an unfiltered one
        # reads none.
        *sync_sets(regions.floor_sync, regions.sync_set),
        geometry.vocab_size,
        *step_args(values, arg.VOCAB_SHARD_STRIDE),
        num_slots,
        torch.cuda.current_stream(),
    )
