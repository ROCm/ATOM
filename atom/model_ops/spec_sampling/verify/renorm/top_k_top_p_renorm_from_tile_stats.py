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
   of `layout.WAVE_TILES` (`group_tile`, a group a register): raw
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
   helper CTAs (`pending_floor_helper_ctas`), and the same floor runs down
   the one coarse bin it lies in, past that count's ids above the bin,
   finishing the slot (`finish_pending_slot`, by a helper once its count is
   whole: the record, the floor counts and the stored q's ids and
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

This file runs past the 800-line guideline on purpose: the slot CTA's
stages and a pending slot's finish (`finish_pending_slot`, which the chain
launch's helpers run) share one build, one kernarg table and `_finish`, and
splitting them would spread the stages of one kernel over several files.
"""

import functools
import operator
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Float64, Int32, Int64, T

from atom.model_ops.spec_sampling.sampling_filter import any_filter_enabled
from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    filter_bounds,
    request_filter,
    survives,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import (
    COUNTED_KEY_BITS,
    WIDTH,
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
    PENDING_RECORD_HEAD,
    THREADS,
    TILE,
    WAVES,
    WINDOW,
    LogitFormat,
    PendingRecord,
    Region,
    at_group,
    fold_groups,
    group_tile,
    group_tiles,
    mass_frac_bits,
    pending_record_words,
    q_entries_per_thread_for,
    tile_groups,
    tile_reduce_lanes,
    wave_tile_words,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitShards,
    index_entry,
    key_logit,
    logit_offset,
    logit_type,
    max_key,
    slot_span_and_logits_base,
    verify_token_index,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    ACROSS_LAUNCHES,
    QUEUE_PARTS,
    WITHIN_LAUNCH,
    FloorSync,
    load_pending_f32,
    load_pending_i32,
    queue_if_pending_and_signal,
    queue_part_capacity,
    store_pending,
    sync_sets,
)
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import (
    ANNOUNCE_ARGS,
    FILTER_ARGS,
    FLOOR_ARGS,
    PENDING_FINISH_ARGS,
    PENDING_QUEUE_ARGS,
    Q_ARGS,
    Q_READ_ARGS,
    RENORM_OUTPUT_ARGS,
    SLOT_INPUT_ARGS,
    logits_args,
    read_stage_args,
)
from atom.model_ops.spec_sampling.verify.renorm.q_candidates import (
    QCandidates,
    load_q_candidate_words,
    load_q_candidates,
    p_at_q_candidates,
    park_q_candidate_words,
    parked_q_candidate_words,
    recorded_q_candidates,
    recorded_q_row,
)
from atom.model_ops.spec_sampling.verify.softmax_tile_stats_from_logits import (
    NEG_INF,
    TileStats,
)
from atom.mono.device.halves import hi_u, lo_u
from atom.mono.device.kernargs import arg_fields
from atom.mono.device.lane_max import lane_max, lane_min
from atom.mono.device.ops import (
    block_excl_scans,
    hw_exp2,
    i64_of,
    i64_words,
    lane_reduce_scatter,
    launcher,
    ld_f32,
    ld_i32,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_f32,
    wave_sum,
)
from atom.mono.runtime import launch_replay
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.sampling_params import SAMPLER_EPS

#: Bits of a scanned mass part (`floor_bin_counts.split_mass_limbs`): 256
#: threads' sums of two keys' parts stay below 2^31.
_SCAN_LIMB_BITS = 21
_SCAN_LIMBS = 3
#: Packed key words (`_load_window_key_counts`) summed as words before their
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
assert 2 * THREADS >= WIDTH and WINDOW >= WIDTH, (THREADS, WINDOW, WIDTH)
_CURRENT_STREAM = fx.Stream(None)


class RenormedProbs(NamedTuple):
    """What the renorm leaves each slot, the chain's input."""

    row_max: torch.Tensor  # [num_slots] fp32: raw max
    inv_z_f: torch.Tensor  # [num_slots] fp32: 1 / Z_f, 0 on an unsound slot
    floor_key: torch.Tensor  # [num_slots] int32: the lowest key p_f keeps
    argmax: torch.Tensor  # [num_slots] int32: the max's lowest id
    draft_token: torch.Tensor  # [num_slots] int32: a draft slot's draft
    px: torch.Tensor  # [num_slots] fp32: p_f(x)
    qx: torch.Tensor  # [num_slots] fp32: q(x)
    # [num_slots] fp32: p_f summed over the stored ids
    p_f_on_q_candidates: torch.Tensor
    # [num_slots, num_tiles] fp32: a tile's survivors' mass
    survivor_mass: torch.Tensor
    # [num_slots, num_tiles] fp32: the stored ids' share
    survivor_mass_on_q_candidates: torch.Tensor
    # [num_slots, num_q_candidates] fp32: p_f at each stored id
    p_at_q_candidates: torch.Tensor
    # [num_slots] int32: a draft slot's stored ids, else 0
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


def _is_nan(x):
    return (x.bitcast(Int32) & 0x7FFFFFFF) > 0x7F800000


class _SlotTileStats(NamedTuple):
    """Lane c's tile c of each group as loaded (`_load_tile_stats`), the
    lists a group each: whether the tile is the slot's, its raw max, the
    lowest id at it and its ``sum exp``."""

    on: list
    tile_max: list
    tile_argmax: list
    tile_exp_sum: list


def _load_tile_stats(stats, slot, num_tiles: int, lane) -> _SlotTileStats:
    """Lane c's tile c of each group (`layout.group_tile`, none past
    ``num_tiles``), every wave alike, its three statistics loaded at once:
    their addresses are the slot's alone, so they go out before its span
    is read and nothing waits on them past it."""
    tile_max_ptr, tile_argmax_ptr, tile_exp_sum_ptr = stats
    on, slot_tile = [], []
    for g in range(tile_groups(num_tiles)):
        tile = group_tile(lane, g)
        on.append(tile < num_tiles)
        slot_tile.append(slot * num_tiles + fx.min(tile, num_tiles - 1))
    return _SlotTileStats(
        on,
        [ld_f32(tile_max_ptr, c) for c in slot_tile],
        [ld_i32(tile_argmax_ptr, c) for c in slot_tile],
        [ld_f32(tile_exp_sum_ptr, c) for c in slot_tile],
    )


def _tile_stats(loaded: _SlotTileStats, scale):
    """A slot's statistics from its tiles' (`_load_tile_stats`): ``(the
    lane's tiles' maxes, m, argmax, sound, Z, the lane's tiles' shares of
    Z)``, the lists a group each."""
    on = loaded.on
    tile_max = [o.select(t, Float32(NEG_INF)) for o, t in zip(on, loaded.tile_max)]
    m = lane_max(fold_groups(fx.max, tile_max))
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
    nan = [_is_nan(e).select(Int32(1), Int32(0)) for e in exp_sum]
    clean = lane_max(fold_groups(fx.max, nan)) == 0
    sound = (m > NEG_INF) & (m < float("inf")) & (z > 0.0) & clean
    return tile_max, m, argmax, sound, z, share


def _count_pair(r, at):
    """The int16 counts ``at`` and ``at + 1`` as one word, the first low: a
    load of two halves wherever ``at`` falls."""
    v = fx.Vector(bo.buffer_load(r, at, vec_width=2, dtype=T.i16))
    return v.bitcast(Int32)[0]


class _SlotKeyCounts(NamedTuple):
    """A thread's two keys of each of a slot's tiles, a word a tile
    (`_load_window_key_counts`, `_load_coarse_bin_key_counts`), a group of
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
        return tile_groups(self.num_tiles)

    def group(self, g: int) -> list:
        return self.held if self.held is not None else self.load(g)


def _slot_key_counts(load, num_tiles: int) -> _SlotKeyCounts:
    held = load(0) if tile_groups(num_tiles) == 1 else None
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


def _load_window_key_counts(
    counts, tile_max, top, tid, num_tiles: int, fmt: LogitFormat
) -> _SlotKeyCounts:
    """Keys 2 tid and 2 tid + 1 below ``top`` of each tile's window (its own
    max key down, int16 counts) laid onto the slot's: the slot's key d is the
    tile's ``d - (top - tile key)``, ``tile_max`` the lane's tiles' maxes (a
    group each). A word a tile, the first key's count low and the second's
    high, 0 past the tile's window."""
    r = rsrc(counts, num_tiles * WINDOW * 2)

    def load(g):
        keys = []
        for c in range_constexpr(group_tiles(num_tiles, g)):
            tile_key = max_key(readlane(tile_max[g], c), fmt)
            src = _window_src(tid, top, tile_key, fmt)
            w = _count_pair(r, group_tile(c, g) * WINDOW + fx.max(src, 0))
            keys.append((src >= 0).select(w, (src == -1).select(w << 16, 0)))
        return keys

    return _slot_key_counts(load, num_tiles)


def _load_coarse_bin_key_counts(counts, tid, num_tiles: int, access) -> _SlotKeyCounts:
    """Keys 2 tid and 2 tid + 1 of the floor's coarse bin, from each tile's
    count of it (`floor_bin_counts.store_fine_counts`, its top key first, in the
    tile's window counts, read by ``access``): a word a tile as
    `_load_window_key_counts`', 0 past the bin."""
    r = rsrc(counts, num_tiles * WINDOW * 2)
    inside = 2 * tid < WIDTH
    at = fx.min(tid, WIDTH // 2 - 1)

    def load(g):
        # Every load of the group issued before any word is used: a use
        # between two loads holds the second until the first returns.
        words = [
            Int32(
                bo.buffer_load(
                    r,
                    group_tile(c, g) * (WINDOW // 2) + at,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=access.cache,
                )
            )
            for c in range_constexpr(group_tiles(num_tiles, g))
        ]
        return [inside.select(w, 0) for w in words]

    return _slot_key_counts(load, num_tiles)


def _load_floor_counts(f, counts_ptr, slot, num_tiles: int, threads):
    """A pending slot's floor counts as its helpers left them (``f``
    `FLOOR_BIN_ARGS` by name), every load issued before any is used: ->
    ``(floor bin, (ids, mass) above it, its key counts
    (`_load_coarse_bin_key_counts`), this lane's tiles' survivors' mass above
    the bin, a group each)``. ``threads``: the thread and its lane."""
    tid, lane = threads
    access = WITHIN_LAUNCH
    words = [
        load_pending_i32(access, f["floor_bin_ptr"], slot),
        load_pending_i32(access, f["n_above_ptr"], slot),
        load_pending_i32(access, f["m_above_ptr"], 2 * slot),
        load_pending_i32(access, f["m_above_ptr"], 2 * slot + 1),
    ]
    counts = counts_ptr + Int64(slot) * (num_tiles * WINDOW * 2)
    keys = _load_coarse_bin_key_counts(counts, tid, num_tiles, access)
    tile_mass = [
        load_pending_f32(
            access,
            f["survivor_mass_out"],
            slot * num_tiles + fx.min(group_tile(lane, g), num_tiles - 1),
        )
        for g in range(tile_groups(num_tiles))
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


def _key_is_kept(n_above, m_above, d, bounds):
    """Does key d survive with ``n_above`` ids of ``m_above`` above it
    (`survives`)? The top key always does."""
    return survives(n_above, m_above, bounds) | (d == 0)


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
    u1, mass1 = _key_prob_and_mass_fixed(n1, d0 + 1, top, m, scale, fmt, frac_bits)
    scans = block_excl_scans(
        [n0 + n1] + split_mass_limbs(mass0 + mass1, _SCAN_LIMB_BITS, _SCAN_LIMBS),
        lane,
        wave,
        sm.scan.ptr,
        WAVES,
    )
    n_scan, total = scans[0]
    n_at = n_off + n_scan
    m_at = m_off + join_mass_limbs([s for s, _ in scans[1:]], _SCAN_LIMB_BITS)
    a0 = _key_is_kept(n_at, m_at, d0, bounds)
    a1 = _key_is_kept(n_at + n0, m_at + mass0, d0 + 1, bounds)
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
    floor_d = lane_max(kept1.select(d0 + 1, kept0.select(d0, Int32(-1))))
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
    lanes = tile_reduce_lanes(keys.num_tiles)
    for g in range_constexpr(keys.groups):
        mass = functools.partial(
            _tile_survivor_mass_leaf, keys.group(g), kept_p0, kept_p1
        )
        total, at = lane_reduce_scatter(mass, lanes, (1, 2, 4, 8, 16, 32), lane)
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
    lanes = tile_reduce_lanes(keys.num_tiles)
    floor_d = fx.ptr_load(sm.top.ptr)
    survivor_mass = [Float32(0.0) for _ in range(groups)]
    for w in range_constexpr(WAVES):
        floor_d = fx.max(floor_d, fx.ptr_load(sm.top.ptr + w))
        for g in range_constexpr(groups):
            survivor_mass[g] = survivor_mass[g] + fx.ptr_load(
                at_group(sm.tile_mass.ptr, g) + w * lanes + fx.min(lane, lanes - 1)
            )
    survivors = i64_of(fx.ptr_load(sm.ends.ptr), fx.ptr_load(sm.ends.ptr + 1))
    inv_z_f = Float32(Float64(float(2**frac_bits)) / survivors.to(Float64))
    past = fx.ptr_load(sm.ends.ptr + 2) != 0
    return top - floor_d, inv_z_f, survivor_mass, past, total


def _logit_at(token_logits, token_id, geometry, fmt: LogitFormat):
    """``token_id``'s logit of ``fmt`` as f32, ``token_logits`` its token's
    ``(first logit's address, vocab shard stride)``
    (`logits.logit_offset`)."""
    base, vocab_shard_stride = token_logits
    dtype = logit_type(fmt)
    if const_expr(geometry.num_vocab_shards == 1):
        return ld_f32(base, token_id, dtype)
    at = logit_offset(token_id, geometry, vocab_shard_stride) * fmt.bytes
    return ld_f32(base + at, 0, dtype)


@traced
def _finish(sm, span, draft, stats, out, q, loaded: QCandidates, ctx):
    """Store a sampled slot's p_f and, for a draft slot, p_f(x), q(x) and
    its stored q's (module doc, items 3 and 4): ``draft`` its draft id x
    and x's logit, ``q`` its stored ids and probabilities
    (`load_q_candidates`, a pending slot's `load_q_candidate_words`) and
    p_at, ``loaded`` its `QCandidates`;
    ``out`` `RENORM_OUTPUT_ARGS`' by name."""
    slot_in_req, num_draft_tokens, slot = span
    x, lx = draft
    m, scale, inv_z_f, floor_key, survivor_mass = stats
    tid = ctx[0]
    geometry, fmt = ctx[-2:]
    num_tiles = geometry.tiles
    if tid == 0:
        bo.buffer_store(m, rsrc(out["row_max_out"]), slot)
        bo.buffer_store(inv_z_f, rsrc(out["inv_z_f_out"]), slot)
        bo.buffer_store(floor_key, rsrc(out["floor_key_out"]), slot)
        bo.buffer_store(loaded.count, rsrc(out["q_candidate_count_out"]), slot)
    _store_slot_tile_values(
        survivor_mass, out["survivor_mass_out"], slot, num_tiles, tid
    )
    px = Float32(0.0)
    qx = Float32(0.0)
    p_f_on_q_candidates = Float32(0.0)
    stored_share = [Float32(0.0) for _ in range(tile_groups(num_tiles))]
    if slot_in_req < num_draft_tokens:
        lx = uniform_f32(lx)
        kept = (max_key(lx, fmt) >= floor_key) & (inv_z_f > 0.0)
        px = kept.select(hw_exp2((lx - m) * scale) * inv_z_f, Float32(0.0))
        has_q = loaded.has
        if has_q:
            qx, p_f_on_q_candidates, stored_share = p_at_q_candidates(
                sm,
                q,
                loaded,
                x,
                (m, scale, inv_z_f, floor_key, slot),
                ctx,
            )
    if tid == 0:
        bo.buffer_store(px, rsrc(out["px_out"]), slot)
        bo.buffer_store(qx, rsrc(out["qx_out"]), slot)
        bo.buffer_store(p_f_on_q_candidates, rsrc(out["p_f_on_q_candidates_out"]), slot)
    _store_slot_tile_values(
        stored_share, out["survivor_mass_on_q_candidates_out"], slot, num_tiles, tid
    )


@traced
def _store_slot_tile_values(values, ptr, slot, num_tiles: int, tid):
    """A slot's per-tile ``values`` (a lane its tile of each group) stored
    at ``ptr``'s ``[num_slots, num_tiles]`` row, by the first wave."""
    for g in range_constexpr(tile_groups(num_tiles)):
        if tid < group_tiles(num_tiles, g):
            bo.buffer_store(values[g], rsrc(ptr), slot * num_tiles + group_tile(tid, g))


@traced
def _queue_pending_slot(
    slot, m, record: dict, logits, work, num_q_candidates: int, tid
):
    """A pending slot's hand-off to the chain launch's helpers
    (`pending_floor_helper_ctas`, ``work``: `PENDING_QUEUE_ARGS` by name),
    read past this launch's boundary: its max, its record (``record`` its
    head's words by field, `layout.PendingRecord`; ``logits`` this thread's
    share of its stored q's), its tiles coarse counted and its coarse bins
    zeroed (one a thread)."""
    access = ACROSS_LAUNCHES
    at = slot * pending_record_words(num_q_candidates)
    if tid == 0:
        store_pending(access, m, work["row_max_out"], slot)
        for field, v in record.items():
            store_pending(access, v, work["pending_record"], at + field)
        store_pending(access, Int32(0), work["coarse_done"], slot)
    first = at + PENDING_RECORD_HEAD + tid * len(logits)
    for e in range_constexpr(len(logits)):
        store_pending(access, logits[e], work["pending_record"], first + e)
    k = slot * THREADS + tid
    store_pending(access, Int32(0), work["coarse_count"], k)
    store_pending(access, Int32(0), work["coarse_mass"], 2 * k)
    store_pending(access, Int32(0), work["coarse_mass"], 2 * k + 1)


class RenormBuildParams(NamedTuple):
    """A renorm build's constants (`renorm_build_params`;
    ``q_entries_per_thread`` q ids a thread)."""

    slots_per_req: int
    geometry: LogitShards
    num_q_candidates: int
    q_entries_per_thread: int
    filtered: bool
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    id_words: int
    fmt: LogitFormat


def _q_words_past_floor(sm, tid, q_words, c: RenormBuildParams):
    """A slot's stored q's ids and probabilities where its outputs use them:
    a filtered build's from the LDS park they waited out the floor in, an
    unfiltered one's (no floor) as loaded."""
    if const_expr(c.filtered):
        return parked_q_candidate_words(sm, tid, c.q_entries_per_thread)
    return q_words


@traced
def renorm_slot(sm, slot, kernel, c: RenormBuildParams):
    """One slot's renorm (module doc) from its tile statistics, a pending
    slot's queued with its record for the chain launch's helpers to finish
    (`finish_pending_slot`); each part's arguments read at its start off the
    kernel's context (``kernel``: `renorm_context`'s,
    `kernel_args.read_stage_args`); ``sm`` a `renorm_smem` allocated. ->
    whether the slot is pending."""
    tid = fx.thread_idx.x
    lane = tid % 64
    wave = tid // 64
    frac_bits = mass_frac_bits(c.geometry.vocab_size)
    ctx = (tid, lane, wave, frac_bits)
    has_per_req_filters = (c.has_per_req_top_k, c.has_per_req_top_p)
    # a filtered build's floor arguments with the head's: one wait for both
    v = read_stage_args(kernel, (*SLOT_INPUT_ARGS, *(FLOOR_ARGS if c.filtered else ())))
    vocab_size = v["vocab_size"]
    num_tiles = c.geometry.tiles
    fmt = c.fmt
    # What the slot and its request alone locate, issued before the span:
    # nothing of it waits on cu_num_draft_tokens.
    handed = _load_tile_stats(
        (v["tile_max_ptr"], v["tile_argmax_ptr"], v["tile_exp_sum_ptr"]),
        slot,
        num_tiles,
        lane,
    )
    temp = uniform_f32(ld_f32(v["temperatures"], slot // c.slots_per_req))
    (req_idx, slot_in_req, start, num_draft_tokens), base = slot_span_and_logits_base(
        slot, v["cu_num_draft_tokens"], logits_args(v), c.slots_per_req, fmt
    )
    # The stored q read whole before the statistics: nothing of it waits on
    # them or the floor.
    early = read_stage_args(kernel, (*Q_READ_ARGS, "vocab_shard_stride"))
    loaded, q_words = load_q_candidates(
        tuple(early[k] for k in Q_READ_ARGS),
        (req_idx, slot_in_req, num_draft_tokens),
        (base, early["vocab_shard_stride"]),
        (
            tid,
            c.num_q_candidates,
            c.q_entries_per_thread,
            vocab_size,
            c.geometry,
            fmt,
        ),
    )
    if const_expr(c.filtered):
        park_q_candidate_words(sm, tid, q_words)
    pending = Int32(0)
    if slot_in_req <= num_draft_tokens:
        scale = exp2_scale(temp)
        x = Int32(0)
        # x's logit read as soon as x is: nothing waits on it before p_f(x).
        lx = Float32(0.0)
        if slot_in_req < num_draft_tokens:
            x = index_entry(
                v["input_ids"],
                verify_token_index(slot_in_req, req_idx, start, num_draft_tokens) + 1,
                c.id_words,
            )
            lx = _logit_at((base, early["vocab_shard_stride"]), x, c.geometry, fmt)
            if tid == 0:
                bo.buffer_store(x, rsrc(v["draft_token_out"]), slot)
        sampled = temp > SAMPLER_EPS
        tile_max, m, argmax, sound, z, share = _tile_stats(handed, scale)
        if tid == 0:
            bo.buffer_store(argmax, rsrc(v["argmax_out"]), slot)
        if sampled:
            floor_key = Int32(fmt.no_floor)
            inv_z_f = sound.select(Float32(1.0) / z, Float32(0.0))
            survivor_mass = share
            top = max_key(m, fmt)
            if const_expr(c.filtered):
                filters = FilterArgs(*(v[k] for k in FILTER_ARGS))
                top_k, top_p = request_filter(req_idx, *filters, *has_per_req_filters)
                on = any_filter_enabled(top_k, top_p, vocab_size)
                bounds = filter_bounds(top_k, top_p, z, frac_bits)
                counts = v["counts_ptr"] + Int64(slot) * (num_tiles * WINDOW * 2)
                if sound & on:
                    floor_key, inv_z_f, survivor_mass, past, total = _find_floor(
                        sm,
                        _load_window_key_counts(
                            counts, tile_max, top, tid, num_tiles, fmt
                        ),
                        top,
                        m,
                        scale,
                        bounds,
                        (Int32(0), Int64(0)),
                        ctx,
                        fmt,
                    )
                    pending = ((~past) & (total < vocab_size)).select(
                        Int32(1), Int32(0)
                    )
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
                        PendingRecord.Q_COUNT: loaded.count,
                    }
                    _queue_pending_slot(
                        slot,
                        m,
                        record,
                        loaded.logits,
                        read_stage_args(kernel, PENDING_QUEUE_ARGS),
                        c.num_q_candidates,
                        tid,
                    )
            if pending == 0:
                o = read_stage_args(
                    kernel, (*RENORM_OUTPUT_ARGS, "p_at_q_candidates_out")
                )
                ids, probs = _q_words_past_floor(sm, tid, q_words, c)
                _finish(
                    sm,
                    (slot_in_req, num_draft_tokens, slot),
                    (x, lx),
                    (m, scale, inv_z_f, floor_key, survivor_mass),
                    o,
                    (ids, probs, o["p_at_q_candidates_out"]),
                    loaded,
                    (
                        tid,
                        lane,
                        wave,
                        c.num_q_candidates,
                        c.q_entries_per_thread,
                        vocab_size,
                        c.geometry,
                        fmt,
                    ),
                )
    return pending


@traced
def finish_pending_slot(sm, slot, kernel, c: RenormBuildParams):
    """A pending slot's finish once its floor counts are whole, by the chain
    launch's helper that completes them (`pending_floor_helper_ctas`): its
    record (`layout.PendingRecord`: what its slot CTA held of it when it
    queued it), its max and its floor counts read in one batch, its stored
    q's ids and probabilities (the q store's inputs) as soon as the record
    says where they lie, then the floor down its coarse bin and the slot's
    outputs (`_finish`), as `renorm_slot` stores them where the floor lies
    in the window. ``kernel``: `renorm_context`'s; ``sm`` a `renorm_smem`
    allocated."""
    tid = fx.thread_idx.x
    lane = tid % 64
    wave = tid // 64
    vocab_size = c.geometry.vocab_size
    frac_bits = mass_frac_bits(vocab_size)
    num_tiles = c.geometry.tiles
    fmt = c.fmt
    access = ACROSS_LAUNCHES
    f = read_stage_args(kernel, PENDING_FINISH_ARGS)
    at = slot * pending_record_words(c.num_q_candidates)
    head = {
        field: load_pending_i32(access, f["pending_record"], at + field)
        for field in PendingRecord
    }
    first = at + PENDING_RECORD_HEAD + tid * c.q_entries_per_thread
    logits = [
        load_pending_f32(access, f["pending_record"], first + e)
        for e in range_constexpr(c.q_entries_per_thread)
    ]
    m = load_pending_f32(access, f["row_max_out"], slot)
    floor_bin, above, keys, tile_mass = _load_floor_counts(
        f, f["counts_ptr"], slot, num_tiles, (tid, lane)
    )
    r = {field: uniform(w) for field, w in head.items()}
    loaded = recorded_q_candidates(
        r[PendingRecord.Q_ROW],
        r[PendingRecord.Q_COUNT],
        logits,
        tid,
        c.num_q_candidates,
        c.q_entries_per_thread,
    )
    o = read_stage_args(kernel, (*RENORM_OUTPUT_ARGS, *Q_ARGS))
    ids, probs = load_q_candidate_words(
        o["q_ids"], o["q_probs"], loaded, c.q_entries_per_thread, c.num_q_candidates
    )
    z = r[PendingRecord.Z].bitcast(Float32)
    scale = r[PendingRecord.SCALE].bitcast(Float32)
    top_p = r[PendingRecord.TOP_P].bitcast(Float32)
    bounds = filter_bounds(r[PendingRecord.TOP_K], top_p, z, frac_bits)
    m = uniform_f32(m)
    floor_key, inv_z_f, bin_mass, _, _ = _find_floor(
        sm,
        keys,
        max_key(m, fmt) - floor_bin * WIDTH,
        m,
        scale,
        bounds,
        above,
        (tid, lane, wave, frac_bits),
        fmt,
    )
    slot_in_req = slot - (slot // c.slots_per_req) * c.slots_per_req
    _finish(
        sm,
        (slot_in_req, r[PendingRecord.DRAFTS], slot),
        (r[PendingRecord.DRAFT], r[PendingRecord.DRAFT_LOGIT].bitcast(Float32)),
        (m, scale, inv_z_f, floor_key, [t + s for t, s in zip(tile_mass, bin_mass)]),
        o,
        (ids, probs, o["p_at_q_candidates_out"]),
        loaded,
        (
            tid,
            lane,
            wave,
            c.num_q_candidates,
            c.q_entries_per_thread,
            vocab_size,
            c.geometry,
            fmt,
        ),
    )


@functools.cache
def renorm_smem(geometry: LogitShards, q_park_words: int = 0):
    """A slot's renorm's LDS (`renorm_slot`'s and `finish_pending_slot`'s
    ``sm``), over ``geometry``'s tiles; ``q_park_words`` > 0 (a filtered
    renorm launch's): the stored q's ids and probabilities parked across
    the floor (`q_candidates.park_q_candidate_words`)."""
    tile_words = wave_tile_words(geometry.tiles)

    @fx.struct
    class Smem:
        scan: fx.Array[Int32, 4 * WAVES, 16]
        top: fx.Array[Int32, WAVES, 16]
        ends: fx.Array[Int32, 4, 16]
        tile_mass: fx.Array[Float32, tile_words, 16]
        share: fx.Array[Float32, tile_words, 16]
        f_tot: fx.Array[Float32, WAVES, 16]
        q_tot: fx.Array[Float32, WAVES, 16]
        if q_park_words:
            q_ids_park: fx.Array[Int32, q_park_words, 16]
            q_probs_park: fx.Array[Float32, q_park_words, 16]

    return Smem


def renorm_context(fields, params, named, c: RenormBuildParams) -> dict:
    """A kernel's context for `renorm_slot` and `finish_pending_slot`
    (`kernel_args.read_stage_args`): the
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
    id_words: int,
    fmt: LogitFormat,
) -> RenormBuildParams:
    """A renorm build's constants: the renorm launch's (`_build`) and the
    chain launch's finish from floor counts. ``fmt``: the logits' format
    (`layout.LogitFormat`); a filtered verify's, a 16-bit one, the floor
    counts'."""
    assert not filtered or fmt.key_bits == COUNTED_KEY_BITS, (filtered, fmt)
    return RenormBuildParams(
        slots_per_req,
        geometry,
        num_q_candidates,
        q_entries_per_thread_for(num_q_candidates),
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        id_words,
        fmt,
    )


@functools.cache
def _build(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    id_words: int,
    fmt: LogitFormat,
):
    """The renorm of every slot, a CTA each; filtered, its pending slots
    queued (`pending_floor_queue`, in `QUEUE_PARTS` parts) for the chain
    launch's helpers (`pending_floor_helper_ctas`)."""
    key = (
        slots_per_req,
        geometry,
        num_q_candidates,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        id_words,
        fmt,
    )
    c = renorm_build_params(*key)
    parts = QUEUE_PARTS
    Smem = renorm_smem(geometry, THREADS * c.q_entries_per_thread if c.filtered else 0)
    name = renorm_symbol(*key)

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
        # at its start (`kernel_args.read_stage_args`).
        got = locals()
        fields = kernarg_fields(python_signature(renorm))
        params = {n: got[n] for n in fields}
        kernel = renorm_context(fields, params, params, c)
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        pending = renorm_slot(sm, bid, kernel, c)
        if const_expr(c.filtered):
            a = read_stage_args(kernel, ANNOUNCE_ARGS)
            queue_if_pending_and_signal(
                a["sync"],
                a["sync_next"],
                a["queue"],
                a["done"],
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
    launch's sync words (set ``sync_set``, `LaunchParity.take`'s; unread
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
    id_words: int
    num_q_candidates: int
    slots_per_req: int


def renorm_key(layout: LogitLayout, build: RenormBuild) -> tuple:
    """The renorm build key (`renorm_build_params`' parameters) of a
    verify's logits (``layout``) and ``build``: the renorm launch's, and
    that of the chain launch's finish."""
    filters = build.filters
    return (
        build.slots_per_req,
        layout.geometry,
        build.num_q_candidates,
        filters.filtered,
        filters.has_per_req_top_k,
        filters.has_per_req_top_p,
        build.id_words,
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
    is queued through ``regions.floor`` for the chain launch's helpers
    (`pending_floor_helper_ctas`), which find its floor and finish it.
    ``layout`` the logits' and ``values`` the step's (`ratio_verify`)."""
    geometry = layout.geometry
    launch = _build(*renorm_key(layout, build))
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
