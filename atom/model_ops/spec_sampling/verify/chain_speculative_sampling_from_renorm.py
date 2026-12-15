# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Chain speculative sampling from the renormalized target probabilities
(`ratio_verify`'s last launch), a FlyDSL kernel: one CTA a request, from what
`top_k_top_p_renorm_from_tile_stats` left its draft and bonus positions.
This module holds the kernel, its token and block rules and its launch; its
stages:

1. The verdict, a position a lane of every wave (`slot_lanes`: past a
   wave's lanes of positions, in groups of them): exact match against the
   argmax on a greedy request (`first_greedy_mismatch`); else
   ``u q(x) < p_f(x)`` for each draft x, token by token
   (`first_rejected_draft`) or, with ``block_verification``, as one block
   (`block_verify`).
2. One sample at the position the request stops at
   (`residual_inverse_cdf_sampling`): the rejected position's residual
   ``relu(w p_f - q)``, or the bonus position's p_f, by inverse CDF on one
   uniform, the stored ids first, then the one tile it lands in. The
   residual mass on the stored ids is the block rule's past the first
   position, else summed over the sample position's stored ids before the
   tile is picked.
3. The rejection sampler's outputs: the accepted drafts, the sample, a -1
   tail, and the verify outcome (accepted drafts, rejected, anchor token).

A filtered launch also counts the floors of the slots the renorm left
pending and finishes them (`renorm.pending_floor_helper_ctas`): helper CTAs
past the request CTAs, every CTA resident at once, a request CTA taking the
requests the request CTAs apart where the requests do not all fit beside
the helpers (`layout.chain_grid`), reading the renorm's arguments under its
own names (`renorm.kernel_args`, the chain's outputs of the renorm under theirs,
`_RENORM_NAMES`). A request CTA reads its slots' done words with their
outputs; one that was pending it waits for, then reads its outputs again
(`pending_floor_queue`).

The stages share the fp64 mass arithmetic of `residual_mass`; a request's
outputs depend on its own inputs alone.

Uniforms come from one stream a step shared by every request (`philox_uniform`):
Philox4x32-10 keyed by (the step, the stream) and counted by the request's
noise stream id (its fan-out sibling index) times `NOISE_STREAM_STRIDE` plus
the position in the request, 53 bits a uniform. No batch index enters, so a
request samples alike whatever else the batch holds.

The block rule (``block_verification``): Sun et al. 2024, "Block
Verification Accelerates Speculative Decoding", over a request's drafts as
one block (`block_verify`), a position a lane (`slot_lanes`). Its residual
masses are summed on the residual grid (`residual_mass`), so the sample's
sums over the same stored ids are sums of the same values. Where the
positions are one group of a wave's lanes the drafts are unrolled; past it
they are walked by loops over the positions and the slot batches, so no lane
mask is held from one position to the next.

The file runs past the 800-line soft ceiling: the token rule, the block rule
and the per-position lane values (`slot_lanes`) have the chain kernel as
their one reader, so they stay beside it rather than in modules of their own.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float32, Float64, Int32, Int64

from atom.model_ops.spec_sampling.sampling_request import exp2_scale, request_span
from atom.model_ops.spec_sampling.sparse_q_store import (
    load_q_candidate_row,
    q_or_zero_if_invalid,
)
from atom.model_ops.spec_sampling.verify.launch_keys import (
    StepValues,
    VerifyArg,
    chain_speculative_sampling_symbol,
    step_args,
)
from atom.model_ops.spec_sampling.verify.layout import (
    NO_ID,
    THREADS,
    TILE,
    WAVES,
    LogitFormat,
    chain_grid,
    group_tile,
    pending_record_words,
    q_entries_per_thread_for,
    tile_groups,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitsArgs,
    LogitShards,
    token_logits_base,
    verify_token_index,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    RENORMED,
    slot_finished,
    sync_sets,
    wait_slots_done,
    was_pending,
)
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import (
    RENORM_FINISH_ARGS,
    read_stage_args,
)
from atom.model_ops.spec_sampling.verify.renorm.pending_floor_helper_ctas import (
    HELPER_OCCUPANCY,
    HELPER_TIMELINE_STAMPS,
    HelperBuild,
    HelperSmem,
    helper_lds,
    run_floor_helper_cta,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    RenormBuild,
    RenormBuildParams,
    RenormedProbs,
    RenormRegions,
    finish_pending_slot,
    renorm_build_params,
    renorm_context,
    renorm_smem,
)
from atom.model_ops.spec_sampling.verify.residual_inverse_cdf_sampling import (
    sample_residual_or_bonus_token,
)
from atom.model_ops.spec_sampling.verify.residual_mass import (
    readlane_f64,
    relu,
    residual_f32,
    residual_on_grid,
    wave_sum_grid_values,
)
from atom.mono.device.lane_max import lane_max, lane_min
from atom.mono.device.ops import (
    WAVE64,
    i64_words,
    launcher,
    ld_f32,
    ld_i32,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_f32,
)
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.runtime import launch_replay
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu
from atom.sampling_params import SAMPLER_EPS

#: A timeline build's stage stamps a request: begin, the token rule's stop,
#: the accept test's, the block rule's, the masses staged, the tile pick,
#: the stored ids marked, the sample, end.
TIMELINE_STAMPS = 9
_CURRENT_STREAM = fx.Stream(None)
#: The renorm's outputs the chain reads, by the renorm's names (its
#: helpers', `kernel_args`) -> the chain's own; every other renorm name a
#: helper reads is the chain's too.
_RENORM_NAMES = {
    "row_max_out": "row_max_ptr",
    "inv_z_f_out": "inv_z_f_ptr",
    "floor_key_out": "floor_key_ptr",
    "argmax_out": "argmax_ptr",
    "draft_token_out": "draft_token_ptr",
    "px_out": "px_ptr",
    "qx_out": "qx_ptr",
    "p_f_on_q_candidates_out": "p_f_on_q_candidates_ptr",
    "survivor_mass_out": "survivor_mass_ptr",
    "survivor_mass_on_q_candidates_out": "survivor_mass_on_q_candidates_ptr",
    "p_at_q_candidates_out": "p_at_q_candidates_ptr",
}
#: Philox key words of the two uniforms a step: (the step, the stream); the
#: draft's noise is stream 0, so no two consumers share a stream.
ACCEPT_TEST_STREAM = 1
RESIDUAL_SAMPLE_STREAM = 2
#: A request's positions a noise stream id: the counter's stride.
NOISE_STREAM_STRIDE = 65536
_PHILOX_MULTIPLIER_A = 0xD2511F53
_PHILOX_MULTIPLIER_B = 0xCD9E8D57
_PHILOX_KEY_BUMP_A = 0x9E3779B9
_PHILOX_KEY_BUMP_B = 0xBB67AE85
_PHILOX_ROUNDS = 10


def _as_int32_constant(word: int) -> int:
    """A 32-bit word as the Int32 constant of its bits."""
    return word - (1 << 32) if word >> 31 else word


def _mul_wide(a, factor: int):
    """``(high, low)`` words of the 64-bit product of the unsigned word ``a``
    and ``factor``."""
    lo, hi = i64_words((Int64(a) & 0xFFFFFFFF) * Int64(factor))
    return hi, lo


def _philox(c0, c1, k0, k1):
    """Philox4x32-10 of counter (c0, c1, 0, 0) under key (k0, k1), as
    `triton.language.randint4x` -> its first two words."""
    c2 = Int32(0)
    c3 = Int32(0)
    for _ in range_constexpr(_PHILOX_ROUNDS):
        hi_b, lo_b = _mul_wide(c2, _PHILOX_MULTIPLIER_B)
        hi_a, lo_a = _mul_wide(c0, _PHILOX_MULTIPLIER_A)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = k0 + _as_int32_constant(_PHILOX_KEY_BUMP_A)
        k1 = k1 + _as_int32_constant(_PHILOX_KEY_BUMP_B)
    return c0, c1


def philox_uniform(step, purpose: int, offset):
    """A uniform in [0, 1) with 53 random bits at Philox counter ``offset``
    (Int64) under key (``step``, ``purpose``): the first word's top 27 bits
    over the second's top 26."""
    lo, hi = i64_words(offset)
    a, b = _philox(lo, hi, step, Int32(purpose))
    bits = (Int64((a >> 5) & 0x7FFFFFF) << 26) | Int64((b >> 6) & 0x3FFFFFF)
    return bits.to(Float64) * float(2.0**-53)


def slot_lanes(lane, slots_per_req: int) -> list:
    """A request's ``slots_per_req`` positions a lane each, in groups of a
    wave's lanes: lane l holds position ``g * 64 + l`` of each group g. A
    per-position value is a list over the groups, this the position each
    lane holds in each."""
    groups = -(-slots_per_req // WAVE64)
    return [lane] + [lane + WAVE64 * g for g in range(1, groups)]


def slot_at(values, at):
    """A per-position value (`slot_lanes`) at position ``at``: a position
    the build fixes read from its group's lane, a wave-uniform one by
    `slot_readlane`."""
    if not isinstance(at, int):
        return slot_readlane(values, at)
    return readlane(values[at // WAVE64], at % WAVE64)


def _group_pick(read, values, at):
    """``read(group value, lane)`` of the wave-uniform position ``at``: each
    group's lane read (typed as the value), then its group's taken."""
    if len(values) == 1:
        return read(values[0], at)
    lane = at % WAVE64
    held = read(values[0], lane)
    for g in range(1, len(values)):
        held = (at >= WAVE64 * g).select(read(values[g], lane), held)
    return held


def slot_readlane(values, at):
    """A per-position value (`slot_lanes`) at the wave-uniform position
    ``at``."""
    return _group_pick(readlane, values, at)


def slot_readlane_f64(values, at):
    """`slot_readlane` of an fp64."""
    return _group_pick(readlane_f64, values, at)


def put_slot(values, positions, at, value, when=None, before: int = 0):
    """A per-position value (``positions``: `slot_lanes`) with position
    ``at - before``'s lane (``positions + before == at``) taking ``value``
    (where ``when``), the other lanes as they were: only its group's where
    the build fixes ``at``, each group's where ``at`` is wave-uniform."""

    def put(g):
        take = (positions[g] + before == at) if before else (positions[g] == at)
        if when is not None:
            take = take & when
        return take.select(value, values[g])

    if not isinstance(at, int):
        return [put(g) for g in range(len(values))]
    g = (at - before) // WAVE64
    return values[:g] + [put(g)] + values[g + 1 :]


def slot_min(values):
    """The minimum of an Int32 per-position value over every position,
    uniform."""
    v = values[0]
    for w in values[1:]:
        v = fx.min(v, w)
    return lane_min(v)


def slot_max(values):
    """The maximum of an Int32 per-position value over every position,
    uniform."""
    v = values[0]
    for w in values[1:]:
        v = fx.max(v, w)
    return lane_max(v)


def first_greedy_mismatch(draft, x, argmax, positions, num_draft_tokens):
    """The position a greedy request stops at: its first draft off the
    argmax, ``num_draft_tokens`` if none (per-position values, ``positions``
    `slot_lanes`'; ``draft`` below ``num_draft_tokens``)."""
    stops = [
        (d & (xs != a)).select(rs, num_draft_tokens)
        for d, xs, a, rs in zip(draft, x, argmax, positions)
    ]
    return slot_min(stops)


def first_rejected_draft(draft, px, qx, accept_uniform, positions, num_draft_tokens):
    """The position a sampled request stops at token by token: its first
    draft x failing ``u q(x) < p_f(x)`` (``u`` its ``accept_uniform``), a q
    of 0 failing; ``num_draft_tokens`` if none (per-position values as
    `first_greedy_mismatch`'s)."""
    stops = []
    for d, p, q, us, rs in zip(draft, px, qx, accept_uniform, positions):
        accept = (q > 0.0) & (us * Float64(q) < Float64(p))
        stops.append((d & ~accept).select(rs, num_draft_tokens))
    return slot_min(stops)


#: The draft slots' words a thread holds at once in the block rule (a slot's
#: stored ids, q and p_f at them, ``3 q_entries_per_thread``): past it the
#: slots are read and summed a batch at a time (`slot_batches`).
SLOT_BATCH_WORDS = 96


def slot_batches(slots_per_req: int, q_entries_per_thread: int) -> list:
    """The draft slots the block rule sums (1 .. ``slots_per_req`` - 2, each
    the residual of the draft before it), in batches of at most
    `SLOT_BATCH_WORDS` words a thread; one batch, empty, where there is no
    such slot."""
    per = max(1, SLOT_BATCH_WORDS // (3 * q_entries_per_thread))
    slot_indices = list(range(1, slots_per_req - 1))
    return [slot_indices[i : i + per] for i in range(0, len(slot_indices), per)] or [[]]


def mass_words(slots_per_req: int, q_entries_per_thread: int) -> int:
    """The Int64 words ``lds.block_residual_sums`` takes: the waves' sums of
    each slot of a batch, two batches' places in turn where there are several
    (a batch's sums written while the batch before is still read)."""
    batches = slot_batches(slots_per_req, q_entries_per_thread)
    if len(batches) <= 1:
        return max(slots_per_req - 2, 1) * WAVES
    return 2 * len(batches[0]) * WAVES


def _slot_live(j, ends: int):
    """Whether draft slot ``j`` is one: always where the build fixes ``j``;
    a wave-uniform ``j`` (the batch loop's) below ``ends``."""
    if isinstance(j, int):
        return None
    return j < ends


def _draft_slot(src, j):
    """Draft slot ``j``'s stored entries as `load_q_candidate_row` loads
    them, read only by the threads holding entries below the slot's count, a
    slot past the drafts or a request without q by none."""
    (
        q_store_ptrs,
        q_base,
        first_slot,
        num_draft_tokens,
        q_candidate_count,
        tid,
        q_entries_per_thread,
        num_q_candidates,
        ends,
    ) = src
    q_row = q_base + fx.min(j, fx.max(num_draft_tokens - 1, 0))
    slot = first_slot + j
    thread_has_entries = tid * q_entries_per_thread < slot_at(q_candidate_count, j)
    is_live = _slot_live(j, ends)
    if is_live is not None:
        thread_has_entries = thread_has_entries & is_live
    return load_q_candidate_row(
        q_store_ptrs,
        q_row,
        slot,
        thread_has_entries,
        (tid, q_entries_per_thread, num_q_candidates),
    )


def _first_batch(src, batches, groups: int) -> list:
    """The first batch's draft slots, read ahead of the q check where the
    positions are one group; the batch loop past it reads each batch in
    turn."""
    if groups > 1:
        return []
    return [_draft_slot(src, j) for j in batches[0]]


def _weight_step(weight, weight_at_slot, src, positions, i):
    """Draft i's weight w_{i+1} = min(w_i p(x_i) / q(x_i), 1) (0 at a q of
    0), kept where draft i is one, and put on position i."""
    qx, ratio, num_draft_tokens = src
    q_i = slot_at(qx, i)
    step = weight * slot_at(ratio, i)
    next_weight = (q_i > 0.0).select(
        (step < 1.0).select(step, Float32(1.0)), Float32(0.0)
    )
    is_live = num_draft_tokens > i
    weight = is_live.select(next_weight, weight)
    return weight, put_slot(weight_at_slot, positions, i, weight, is_live)


@traced
def _chain_weights(num_draft_tokens, ratio, qx, positions, slots_per_req):
    """Each position's weight w_r, a scalar chain over the drafts from w_0 =
    1: unrolled over one group's positions, a loop over the positions past
    it."""
    weight = Float32(1.0)
    weight_at_slot = [Float32(0.0) for _ in positions]
    if const_expr(len(positions) == 1):
        for i in range_constexpr(slots_per_req - 1):
            weight, weight_at_slot = _weight_step(
                weight, weight_at_slot, (qx, ratio, num_draft_tokens), positions, i
            )
    else:
        for i in range(Int32(0), Int32(slots_per_req - 1)):
            weight, weight_at_slot = _weight_step(
                weight, weight_at_slot, (qx, ratio, num_draft_tokens), positions, i
            )
        # A loop's results come out as plain values: typed again.
        weight_at_slot = [Float32(x) for x in weight_at_slot]
    return weight_at_slot


@traced
def _slot_batch(lds, state, batch, slot_values, ctx):
    """One batch of draft slots (``batch``: the slots as loaded, their
    indices, the place their sums take in ``lds.block_residual_sums``):
    draft j's residual mass at w_{j-1}, its gap summed on the residual grid
    in one exchange, then the mass off its stored ids; ``state`` (each
    position's next draft's mass, its own draft's mass on its stored ids)
    with the batch's put."""
    next_residual_mass, residual_on_q_candidates = state
    loaded, slot_indices, place = batch
    weight_at_slot, q_candidate_count, p_f_on_q_candidates = slot_values
    tid, lane, wave, q_entries_per_thread, positions, ends = ctx
    residual_sums = []
    for i in range_constexpr(len(slot_indices)):
        j = slot_indices[i]
        _, slot_q, slot_p_at = loaded[i]
        w_prev = slot_at(weight_at_slot, j - 1)
        count = slot_at(q_candidate_count, j)
        own = Float64(0.0)
        for e in range_constexpr(q_entries_per_thread):
            gap = residual_on_grid(
                w_prev, slot_p_at[e], q_or_zero_if_invalid(slot_q[e])
            )
            own = own + (tid * q_entries_per_thread + e < count).select(
                gap, Float64(0.0)
            )
        residual_sums.append(own)
    residual_sums = wave_sum_grid_values(residual_sums)
    if lane == 0:
        for i in range_constexpr(len(residual_sums)):
            at = (place + i) * WAVES + wave
            fx.ptr_store(
                residual_sums[i].bitcast(Int64), lds.block_residual_sums.ptr + at
            )
    gpu.barrier()
    for i in range_constexpr(len(slot_indices)):
        j = slot_indices[i]
        draft_residual_on_q_candidates = Float64(0.0)
        for v in range_constexpr(WAVES):
            at = (place + i) * WAVES + v
            draft_residual_on_q_candidates = draft_residual_on_q_candidates + (
                fx.ptr_load(lds.block_residual_sums.ptr + at).bitcast(Float64)
            )
        p_off_q_candidates = relu(Float32(1.0) - slot_at(p_f_on_q_candidates, j))
        mass = fmath.fma(
            slot_at(weight_at_slot, j - 1),
            p_off_q_candidates,
            draft_residual_on_q_candidates.to(Float32),
        )
        is_live = _slot_live(j, ends)
        next_residual_mass = put_slot(
            next_residual_mass, positions, j, mass, is_live, before=1
        )
        residual_on_q_candidates = put_slot(
            residual_on_q_candidates,
            positions,
            j,
            draft_residual_on_q_candidates,
            is_live,
        )
    return next_residual_mass, residual_on_q_candidates


@traced
def _batch_loop(lds, state, load_slot, slot_values, ctx):
    """`_slot_batch` over every batch of `slot_batches`, a loop over them,
    each batch's slots read in its turn (slots past the drafts hold
    nothing)."""
    next_residual_mass, residual_on_q_candidates = state
    tid, lane, wave, slots_per_req, q_entries_per_thread, positions = ctx
    batches = slot_batches(slots_per_req, q_entries_per_thread)
    per = len(batches[0])
    for k in range(Int32(0), Int32(len(batches))):
        slot_indices = [k * per + (1 + i) for i in range(per)]
        next_residual_mass, residual_on_q_candidates = _slot_batch(
            lds,
            (next_residual_mass, residual_on_q_candidates),
            ([load_slot(j) for j in slot_indices], slot_indices, (k % 2) * per),
            slot_values,
            (tid, lane, wave, q_entries_per_thread, positions, slots_per_req - 1),
        )
    # A loop's results come out as plain values: typed again.
    return [Float32(x) for x in next_residual_mass], [
        Float64(x) for x in residual_on_q_candidates
    ]


@traced
def _block_weights_and_stop_probs(
    lds, num_draft_tokens, px, qx, p_f_on_q_candidates, q_candidate_count, slots, ctx
):
    """Each position's ``(w_r, h_r, residual mass on its position's stored
    ids)``, the stop `block_accepted_prefix` takes from them. With w_0 = 1
    and w_i = min(w_{i-1} p(x_i) / q(x_i), 1), draft i is a stopping point
    with probability h_i = R_i / (R_i + 1 - w_i), R_i = sum_v relu(w_i
    p_{i+1}(v) - q_{i+1}(v)) the next position's residual mass (q is 0 off
    its stored ids, so read only there), and h = w at the last draft. The
    request keeps its first tau = max{i : u_i <= h_i} drafts (0 if none)
    and, short of the whole block, resamples position tau from relu(w_tau p
    - q).

    The weights take no uniform, so they come first, a scalar chain; then
    every draft's residual mass at the previous draft's weight on the
    residual grid (`residual_mass`), a batch of slots' sums in one exchange
    (`slot_batches`), position j's draft j's on its stored ids returned
    beside ``(tau, w_tau)``. ``slots``: the first batch's slots as loaded
    where read ahead (`_first_batch`), and the loader of a slot
    (`_draft_slot`): each draft slot's (stored ids, q, p_f at them), 0 in a
    thread holding no entry below the slot's count. Every value per
    position (`slot_lanes`)."""
    tid, lane, wave, slots_per_req, q_entries_per_thread = ctx
    first_slots, load_slot = slots
    positions = slot_lanes(lane, slots_per_req)
    # A q of 0 is not the distribution x was sampled from: the block ends.
    ratio = [p / (q > 0.0).select(q, Float32(1.0)) for p, q in zip(px, qx)]
    weight_at_slot = _chain_weights(
        num_draft_tokens, ratio, qx, positions, slots_per_req
    )
    batches = slot_batches(slots_per_req, q_entries_per_thread)
    next_residual_mass = [Float32(0.0) for _ in positions]
    residual_on_q_candidates = [Float64(0.0) for _ in positions]
    slot_values = (weight_at_slot, q_candidate_count, p_f_on_q_candidates)
    if const_expr(len(positions) == 1):
        for k in range_constexpr(len(batches)):
            # Where the batch's sums sit: two places in turn past one batch.
            place = (k % 2) * len(batches[0])
            loaded = first_slots
            if const_expr(k > 0):
                loaded = [load_slot(j) for j in batches[k]]
            next_residual_mass, residual_on_q_candidates = _slot_batch(
                lds,
                (next_residual_mass, residual_on_q_candidates),
                (loaded, batches[k], place),
                slot_values,
                (
                    tid,
                    lane,
                    wave,
                    q_entries_per_thread,
                    positions,
                    slots_per_req - 1,
                ),
            )
    else:
        next_residual_mass, residual_on_q_candidates = _batch_loop(
            lds,
            (next_residual_mass, residual_on_q_candidates),
            load_slot,
            slot_values,
            (tid, lane, wave, slots_per_req, q_entries_per_thread, positions),
        )
    stop_prob_at_slot = []
    for rs, wr, mn in zip(positions, weight_at_slot, next_residual_mass):
        denom = (mn + 1.0) - wr
        hr = (denom > 0.0).select(
            mn / (denom > 0.0).select(denom, Float32(1.0)), Float32(1.0)
        )
        stop_prob_at_slot.append((rs + 1 < num_draft_tokens).select(hr, wr))
    return weight_at_slot, stop_prob_at_slot, residual_on_q_candidates


@traced
def block_accepted_prefix(
    weight_at_slot, stop_prob_at_slot, accept_uniform, positions, num_draft_tokens
):
    """The block rule's ``(tau, w_tau)`` from
    `_block_weights_and_stop_probs`' ``w`` and ``h`` and each position's
    uniform ``u`` (``accept_uniform``; per-position values, ``positions``
    `slot_lanes`')."""
    keeps = []
    for rs, us, hs in zip(positions, accept_uniform, stop_prob_at_slot):
        keep = (rs < num_draft_tokens) & (us <= Float64(hs))
        keeps.append(keep.select(rs + 1, Int32(0)))
    tau = slot_max(keeps)
    w_tau = Float32(1.0)
    if tau > 0:
        w_tau = slot_readlane(weight_at_slot, tau - 1)
    return tau, w_tau


@traced
def block_verify(lds, q_store_ptrs, position_values, token_rule_result, ctx):
    """The block rule's ``(sample position, weight, each position's residual
    mass on its stored ids)`` for a request with q; the token rule's
    ``token_rule_result`` without q. The draft slots (`_draft_slot`) of its
    first batch (`slot_batches`) are read before it knows whether it has q
    where the positions are one group (`_first_batch`).
    ``lds.block_residual_sums`` holds the waves' sums of a batch's drafts
    (`mass_words`)."""
    q_ids, q_probs, p_at_ptr, q_base, first_slot = q_store_ptrs
    (
        num_draft_tokens,
        px,
        qx,
        p_f_on_q_candidates,
        accept_uniform,
        q_candidate_count,
    ) = position_values
    sample_position, weight, residual_on_q_candidates = token_rule_result
    tid, lane, wave, slots_per_req, q_entries_per_thread, num_q_candidates = ctx
    positions = slot_lanes(lane, slots_per_req)
    src = (
        (q_ids, q_probs, p_at_ptr),
        q_base,
        first_slot,
        num_draft_tokens,
        q_candidate_count,
        tid,
        q_entries_per_thread,
        num_q_candidates,
        slots_per_req - 1,
    )
    first_slots = _first_batch(
        src, slot_batches(slots_per_req, q_entries_per_thread), len(positions)
    )
    if q_base >= 0:
        weight_at_slot, stop_prob_at_slot, residual_on_q_candidates_per_draft = (
            _block_weights_and_stop_probs(
                lds,
                num_draft_tokens,
                px,
                qx,
                p_f_on_q_candidates,
                q_candidate_count,
                (first_slots, functools.partial(_draft_slot, src)),
                (tid, lane, wave, slots_per_req, q_entries_per_thread),
            )
        )
        residual_on_q_candidates = [
            (rs > 0).select(d, o)
            for rs, d, o in zip(
                positions,
                residual_on_q_candidates_per_draft,
                residual_on_q_candidates,
            )
        ]
        sample_position, weight = block_accepted_prefix(
            weight_at_slot,
            stop_prob_at_slot,
            accept_uniform,
            positions,
            num_draft_tokens,
        )
    return sample_position, weight, residual_on_q_candidates


def mask_q_candidates_past_count(
    q_candidate_row, count, tid, q_entries_per_thread: int
):
    """The sample position's q row entries below its ``count`` (`NO_ID` / 0
    past it, a q that is not a probability 0, `q_or_zero_if_invalid`):
    ``(ids, residual)``, ``residual(w, e)`` entry e's fp32 ``relu(w p_f -
    q)``."""
    slot_ids, slot_q, slot_p_at = q_candidate_row
    ids, q, p_at_ids = [], [], []
    for e in range_constexpr(q_entries_per_thread):
        in_count = tid * q_entries_per_thread + e < count
        ids.append(in_count.select(slot_ids[e], Int32(NO_ID)))
        q.append(in_count.select(q_or_zero_if_invalid(slot_q[e]), Float32(0.0)))
        p_at_ids.append(in_count.select(slot_p_at[e], Float32(0.0)))
    return ids, lambda w, e: residual_f32(w, p_at_ids[e], q[e])


@traced
def _load_tile_survivor_masses(src, first, slot_tiles: int, tid):
    """The request's ``slot_tiles`` (position, tile) entries of the
    survivors' and the stored mass from ``first``, a thread entry ``tid``
    and every `THREADS` on: ``[(survivors', stored)]``
    (`_stage_tile_masses_in_lds` puts them in LDS)."""
    survivor_mass_ptr, survivor_mass_on_q_candidates_ptr = src
    masses = []
    for i in range_constexpr((slot_tiles + THREADS - 1) // THREADS):
        at = first + fx.min(tid + i * THREADS, slot_tiles - 1)
        masses.append(
            (
                ld_f32(survivor_mass_ptr, at),
                ld_f32(survivor_mass_on_q_candidates_ptr, at),
            )
        )
    return masses


@traced
def _stage_tile_masses_in_lds(lds, masses, slot_tiles: int, mark_words: int, tid):
    """`_load_tile_survivor_masses`' entries into LDS, and the stored-id
    bitmap's ``mark_words`` zeroed; a barrier after it before any read."""
    for i in range_constexpr(len(masses)):
        at = tid + i * THREADS
        if at < slot_tiles:
            fx.ptr_store(masses[i][0], lds.survivor_mass.ptr + at)
            fx.ptr_store(masses[i][1], lds.survivor_mass_on_q_candidates.ptr + at)
    for i in range_constexpr((mark_words + THREADS - 1) // THREADS):
        at = tid + i * THREADS
        if at < mark_words:
            fx.ptr_store(Int32(0), lds.candidate_bitmap.ptr + at)


def _tile_masses_at_sample_position(
    lds, masses_src, sample_position, num_tiles: int, lane
):
    """The sample position's ``(survivors', stored)`` masses, lane c holding
    tile c of each group (`layout.group_tile`, 0 past the tiles), a list a
    group each: from LDS where ``masses_src`` says
    `_stage_tile_masses_in_lds` put every position's slot tiles (``(staged,
    (the masses' pointers, the request's first slot tile))``), else read
    from global memory now the sample position is known."""
    staged, (survivor_mass_ptr, survivor_mass_on_q_candidates_ptr, first) = masses_src
    none = Float32(0.0)
    survivor_mass, survivor_mass_on_q_candidates = [], []
    for g in range(tile_groups(num_tiles)):
        tile = group_tile(lane, g)
        slot_tile = sample_position * num_tiles + fx.min(tile, num_tiles - 1)
        on_tile = tile < num_tiles
        if staged:
            survivor = fx.ptr_load(lds.survivor_mass.ptr + slot_tile)
            on_q_candidates = fx.ptr_load(
                lds.survivor_mass_on_q_candidates.ptr + slot_tile
            )
        else:
            survivor = ld_f32(survivor_mass_ptr, first + slot_tile)
            on_q_candidates = ld_f32(
                survivor_mass_on_q_candidates_ptr, first + slot_tile
            )
        survivor_mass.append(on_tile.select(survivor, none))
        survivor_mass_on_q_candidates.append(on_tile.select(on_q_candidates, none))
    return survivor_mass, survivor_mass_on_q_candidates


class _ChainBuild(NamedTuple):
    """A chain build's constants (`_build`'s); ``finish`` the renorm's
    under which its helpers finish the pending slots, None unfiltered."""

    slots_per_req: int
    geometry: LogitShards
    num_q_candidates: int
    block_verification: bool
    timeline: bool
    fmt: LogitFormat
    finish: RenormBuildParams | None


def _request_args(params, c: _ChainBuild) -> dict:
    """The arguments each request of a filtered build reads (`_request`'s):
    the kernel's ``params`` by name, those the build ``c`` never reads
    fixed, so no request reads them."""
    args = dict(params)
    if c.geometry.num_vocab_shards == 1:
        # One shard: no stride to read (`tile_read`, `logit_offset`).
        args["vocab_shard_stride"] = 0
    if not c.timeline:
        args["timeline_ptr"] = 0
    return args


def _staged_slot_tiles(slots_per_req: int, num_tiles: int) -> int:
    """The (position, tile) mass entries a request stages in LDS before its
    sample position is known: every position's while the positions fit a
    wave's lanes, else none, the sample position's read once it is
    (`_tile_masses_at_sample_position`)."""
    return slots_per_req * num_tiles if slots_per_req <= WAVE64 else 0


def _slot_loads(args, slot):
    """Each position's scalars as stored, ``args`` the chain's arguments by
    name, each a list over the groups of a wave's lanes (`slot_lanes`):
    ``(x, argmax, p_f(x), q(x), p_f on the stored ids, 1 / Z_f, max,
    floor)``, every load issued before any is used (`_slot_values`)."""
    return tuple(
        [load(args[name], s) for s in slot]
        for load, name in (
            (ld_i32, "draft_token_ptr"),
            (ld_i32, "argmax_ptr"),
            (ld_f32, "px_ptr"),
            (ld_f32, "qx_ptr"),
            (ld_f32, "p_f_on_q_candidates_ptr"),
            (ld_f32, "inv_z_f_ptr"),
            (ld_f32, "row_max_ptr"),
            (ld_i32, "floor_key_ptr"),
        )
    )


def _slot_values(loads, is_draft_position, is_live_position):
    """`_slot_loads`' scalars, a draft's past the request's drafts and a
    live position's past its live ones read as none."""
    x, argmax, px, qx, p_f_on_q_candidates, inv_z_f, m, floor_key = loads

    def each(values, live, none):
        return [v.select(value, none) for v, value in zip(live, values)]

    return (
        each(x, is_draft_position, Int32(-1)),
        each(argmax, is_live_position, Int32(0)),
        each(px, is_draft_position, Float32(0.0)),
        each(qx, is_draft_position, Float32(0.0)),
        each(p_f_on_q_candidates, is_draft_position, Float32(0.0)),
        each(inv_z_f, is_live_position, Float32(0.0)),
        m,
        floor_key,
    )


@traced
def _request(lds, args, c: _ChainBuild, request):
    """Request ``request``'s chain (module doc), ``args`` the kernel's
    arguments by name (`_request_args`, else its parameters alone), read
    once at the kernel's entry, none per request; filtered, past its slots'
    finishes."""
    slots_per_req = c.slots_per_req
    num_q_candidates = c.num_q_candidates
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    geometry = c.geometry
    num_tiles = geometry.tiles
    # The sampled tile's stored-id bitmap, an id a bit
    # (`residual_inverse_cdf_sampling`).
    mark_words = geometry.tile // 32
    slot_tiles = _staged_slot_tiles(slots_per_req, num_tiles)
    tid = fx.thread_idx.x
    lane = tid % 64
    wave = tid // 64
    timeline_ctx = (c.timeline, lds.stamps.ptr, tid)
    stamp_begin(c.timeline, lds.stamps.ptr, tid, TIMELINE_STAMPS)
    # Every read that needs only the request goes out before any is used (a
    # use between two loads holds the second until the first returns): its
    # span first, which every position's choice below waits on (vmcnt
    # retires in issue order), then the request's own scalars, each
    # position's scalars and done word, a position a lane (`slot_lanes`:
    # each value below a list over the groups of a wave's lanes), and,
    # staged, every position's tile masses.
    first_draft_token, draft_count = request_span(args["cu_num_draft_tokens"], request)
    position = slot_lanes(lane, slots_per_req)
    slot = [request * slots_per_req + fx.min(rs, slots_per_req - 1) for rs in position]
    temp = ld_f32(args["temperatures"], request)
    q_base = ld_i32(args["q_row_base"], request)
    noise_stream_id = ld_i32(args["noise_stream_ids"], request)
    if const_expr(c.finish is not None):
        done = [ld_i32(args["done"], s) for s in slot]
    slot_loads = _slot_loads(args, slot)
    masses = []
    masses_src = (
        args["survivor_mass_ptr"],
        args["survivor_mass_on_q_candidates_ptr"],
    )
    masses_src += (request * slots_per_req * num_tiles,)
    if const_expr(slot_tiles > 0):
        masses = _load_tile_survivor_masses(
            masses_src[:2], masses_src[2], slot_tiles, tid
        )
    q_ids = args["q_ids"]
    q_probs = args["q_probs"]
    p_at_q_candidates_ptr = args["p_at_q_candidates_ptr"]
    temp = uniform_f32(temp)
    scale = exp2_scale(temp)
    q_base = uniform(q_base)
    noise_stream_offset = Int64(uniform(noise_stream_id)) * NOISE_STREAM_STRIDE
    is_draft_position = [rs < draft_count for rs in position]
    is_live_position = [rs <= draft_count for rs in position]
    x, argmax, px, qx, p_f_on_q_candidates, inv_z_f, m, floor_key = _slot_values(
        slot_loads, is_draft_position, is_live_position
    )
    residual_on_q_candidates = [Float64(0.0) for _ in position]
    if const_expr(c.finish is not None):
        # A position the renorm left pending: its outputs read again once its
        # finisher wrote them (`pending_floor_queue`), its masses staged then.
        restaged = Int32(0)
        waits = [
            was_pending(v.select(d, Int32(RENORMED)))
            for v, d in zip(is_live_position, done)
        ]
        if slot_max([w.select(Int32(1), Int32(0)) for w in waits]) != 0:
            wait_slots_done(args["done"], slot, waits, slot_finished(num_tiles), tid)
            slot_loads = _slot_loads(args, slot)
            if const_expr(slot_tiles > 0):
                again = _load_tile_survivor_masses(
                    masses_src[:2], masses_src[2], slot_tiles, tid
                )
            x, argmax, px, qx, p_f_on_q_candidates, inv_z_f, m, floor_key = (
                _slot_values(slot_loads, is_draft_position, is_live_position)
            )
            if const_expr(slot_tiles > 0):
                _stage_tile_masses_in_lds(lds, again, slot_tiles, mark_words, tid)
                restaged = Int32(1)
    sample_position = first_greedy_mismatch(
        is_draft_position, x, argmax, position, draft_count
    )
    token = slot_readlane(argmax, sample_position)
    stamp(*timeline_ctx, 1)
    if temp > SAMPLER_EPS:
        # A request without a live q reads q as 0: its first draft is
        # rejected and the residual is p_f itself.
        has_q = q_base >= 0
        q_candidate_count = [Int32(0) for _ in position]
        if has_q:
            q_slot = [
                q_base + fx.min(rs, fx.max(draft_count - 1, 0)) for rs in position
            ]
            stored_counts = [ld_i32(args["q_meta"], 2 * qs) for qs in q_slot]
            q_candidate_count = [
                d.select(fx.min(fx.max(n, 0), num_q_candidates), Int32(0))
                for d, n in zip(is_draft_position, stored_counts)
            ]
        accept_uniform = [
            philox_uniform(
                args["step"], ACCEPT_TEST_STREAM, noise_stream_offset + Int64(rs)
            )
            for rs in position
        ]
        # Each position's residual uniform, read at the sample position.
        residual_uniform = [
            philox_uniform(
                args["step"], RESIDUAL_SAMPLE_STREAM, noise_stream_offset + Int64(rs)
            )
            for rs in position
        ]
        sample_position = first_rejected_draft(
            is_draft_position, px, qx, accept_uniform, position, draft_count
        )
        stamp(*timeline_ctx, 2)
        weight = Float32(1.0)
        # Whether the block rule summed the sample position's residual
        # mass (every draft past the first); else the sample sums it.
        residual_on_q_candidates_summed = fx.Boolean(False)
        if const_expr(c.block_verification):
            sample_position, weight, residual_on_q_candidates = block_verify(
                lds,
                (
                    q_ids,
                    q_probs,
                    p_at_q_candidates_ptr,
                    q_base,
                    request * slots_per_req,
                ),
                (
                    draft_count,
                    px,
                    qx,
                    p_f_on_q_candidates,
                    accept_uniform,
                    q_candidate_count,
                ),
                (sample_position, weight, residual_on_q_candidates),
                (
                    tid,
                    lane,
                    wave,
                    slots_per_req,
                    q_entries_per_thread,
                    num_q_candidates,
                ),
            )
        # A scalar sample position keeps its q row's buffer resources
        # scalar: no load is wrapped in a readfirstlane loop.
        sample_position = uniform(sample_position)
        sample_uniform = slot_readlane_f64(residual_uniform, sample_position)
        if const_expr(c.block_verification):
            residual_on_q_candidates_summed = sample_position > 0
        stamp(*timeline_ctx, 3)
        # The sample position's q, its entries below its count.
        count = (sample_position < draft_count).select(
            slot_readlane(q_candidate_count, sample_position), Int32(0)
        )
        q_candidate_row = load_q_candidate_row(
            (q_ids, q_probs, p_at_q_candidates_ptr),
            q_base + sample_position,
            request * slots_per_req + sample_position,
            has_q & (tid * q_entries_per_thread < count),
            (tid, q_entries_per_thread, num_q_candidates),
        )
        if const_expr(c.finish is None):
            _stage_tile_masses_in_lds(lds, masses, slot_tiles, mark_words, tid)
        else:
            if restaged == 0:
                _stage_tile_masses_in_lds(lds, masses, slot_tiles, mark_words, tid)
        gpu.barrier()
        stamp(*timeline_ctx, 4)
        # The sample at the position it stops at, where that position is
        # sound.
        sample_inv_z_f = uniform_f32(slot_readlane(inv_z_f, sample_position))
        token = slot_readlane(argmax, sample_position)
        if sample_inv_z_f > 0.0:
            q_candidates = mask_q_candidates_past_count(
                q_candidate_row, count, tid, q_entries_per_thread
            )
            survivor_mass, survivor_mass_on_q_candidates = (
                _tile_masses_at_sample_position(
                    lds, (slot_tiles > 0, masses_src), sample_position, num_tiles, lane
                )
            )
            base = token_logits_base(
                LogitsArgs(args["logits"], args["logits_stride"]),
                verify_token_index(
                    sample_position, request, first_draft_token, draft_count
                ),
                c.fmt,
            )
            sampled_id = sample_residual_or_bonus_token(
                lds,
                weight,
                (
                    slot_readlane(p_f_on_q_candidates, sample_position),
                    uniform_f32(slot_readlane(m, sample_position)),
                    sample_inv_z_f,
                    uniform(slot_readlane(floor_key, sample_position)),
                    scale,
                    slot_readlane_f64(residual_on_q_candidates, sample_position),
                    residual_on_q_candidates_summed,
                ),
                (
                    survivor_mass,
                    survivor_mass_on_q_candidates,
                    (*q_candidates, count),
                    (base, args["vocab_shard_stride"]),
                ),
                sample_uniform,
                (tid, lane, wave, q_entries_per_thread, geometry, c.fmt),
                timeline_ctx,
            )
            stamp(*timeline_ctx, 7)
            token = (sampled_id < 0).select(token, sampled_id)
    for g in range_constexpr(len(position)):
        if (wave == 0) & (position[g] < slots_per_req):
            tail = (position[g] == sample_position).select(token, Int32(-1))
            out = (position[g] < sample_position).select(x[g], tail)
            bo.buffer_store(
                out,
                rsrc(args["output_token_ids"]),
                request * slots_per_req + position[g],
            )
    if tid == 0:
        anchor = verify_token_index(0, request, first_draft_token, draft_count)
        r_v = rsrc(args["verify_outcome"])
        batch_size = args["batch_size"]
        bo.buffer_store(sample_position, r_v, request)
        bo.buffer_store(slots_per_req - 1 - sample_position, r_v, batch_size + request)
        bo.buffer_store(anchor + sample_position, r_v, 2 * batch_size + request)
    stamp(*timeline_ctx, 8)
    stamp_flush(
        c.timeline,
        lds.stamps.ptr,
        args["timeline_ptr"],
        tid,
        request,
        TIMELINE_STAMPS,
    )


@functools.cache
def _build(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    block_verification: bool,
    timeline: bool,
    fmt: LogitFormat,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    id_words: int,
):
    """The chain of every request, a CTA each (filtered, the requests a
    request CTA takes, `chain_grid`), over logits of ``fmt``;
    ``filtered``, past them the helper CTAs that count the pending slots'
    floors and finish them under the renorm build of ``filtered`` ..
    ``id_words`` (`renorm_build_params`)."""
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    # The sampled tile's stored-id bitmap, an id a bit
    # (`residual_inverse_cdf_sampling`).
    mark_words = geometry.tile // 32
    slot_tiles = max(_staged_slot_tiles(slots_per_req, geometry.tiles), 1)
    finish = None
    if filtered:
        finish = renorm_build_params(
            slots_per_req,
            geometry,
            num_q_candidates,
            filtered,
            has_per_req_top_k,
            has_per_req_top_p,
            id_words,
            fmt,
        )
    c = _ChainBuild(
        slots_per_req,
        geometry,
        num_q_candidates,
        block_verification,
        timeline,
        fmt,
        finish,
    )

    @fx.struct
    class Smem:
        block_residual_sums: fx.Array[
            Int64, mass_words(slots_per_req, q_entries_per_thread), 16
        ]
        wave_totals: fx.Array[Int64, WAVES, 16]
        wave_residual_sums: fx.Array[Int64, WAVES, 16]
        first_last: fx.Array[Int32, 2 * WAVES, 16]
        candidate_bitmap: fx.Array[Int32, mark_words, 16]
        survivor_mass: fx.Array[Float32, slot_tiles, 16]
        survivor_mass_on_q_candidates: fx.Array[Float32, slot_tiles, 16]
        stamps: fx.Array[Int64, TIMELINE_STAMPS if timeline else 1, 16]

    @fx.struct
    class HelperSide:
        renorm: renorm_smem(geometry)
        helper: HelperSmem
        if timeline:
            stamps: fx.Array[Int64, HELPER_TIMELINE_STAMPS, 16]

    # A CTA is a request's or a helper, never both: their LDS one place.
    @fx.union
    class SplitSmem:
        request: Smem
        helper: HelperSide

    name = chain_speculative_sampling_symbol(
        slots_per_req,
        geometry.num_vocab_shards,
        geometry.vocab_shard_size,
        num_q_candidates,
        block_verification,
        timeline,
        fmt,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        id_words,
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def chain_speculative_sampling_kernel(
        output_token_ids: Int64,
        verify_outcome: Int64,
        cu_num_draft_tokens: Int64,
        logits: Int64,
        logits_stride: Int32,
        temperatures: Int64,
        noise_stream_ids: Int64,
        row_max_ptr: Int64,
        inv_z_f_ptr: Int64,
        floor_key_ptr: Int64,
        argmax_ptr: Int64,
        draft_token_ptr: Int64,
        px_ptr: Int64,
        qx_ptr: Int64,
        p_f_on_q_candidates_ptr: Int64,
        survivor_mass_ptr: Int64,
        survivor_mass_on_q_candidates_ptr: Int64,
        p_at_q_candidates_ptr: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        q_row_base: Int64,
        vocab_shard_stride: Int32,
        step: Int32,
        batch_size: Int32,
        timeline_ptr: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_ptr: Int64,
        counts_ptr: Int64,
        q_candidate_count_out: Int64,
        pending_record: Int64,
        coarse_count: Int64,
        coarse_mass: Int64,
        floor_bin_ptr: Int64,
        n_above_ptr: Int64,
        m_above_ptr: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        vocab_size: Int32,
        request_ctas: Int32,
    ):
        # Every argument by name, before any other local.
        got = locals()
        fields = kernarg_fields(python_signature(chain_speculative_sampling_kernel))
        params = {n: got[n] for n in fields}
        alloc = fx.SharedAllocator()
        if const_expr(finish is None):
            _request(alloc.allocate(Smem).peek(), params, c, fx.block_idx.x)
        else:
            split = alloc.allocate(SplitSmem)
            renorm_lds = split.helper.renorm.peek()
            helper_smem = split.helper.helper.peek()
            cta = fx.block_idx.x
            if cta < request_ctas:
                # The requests ``request_ctas`` apart (`chain_grid`), the
                # LDS of one free once every wave is past it; the arguments
                # read once at the entry, the loop only using them.
                request_args = _request_args(params, c)
                request = cta
                while request < batch_size:
                    _request(split.request.peek(), request_args, c, request)
                    request = request + request_ctas
                    if request < batch_size:
                        gpu.barrier()
            else:
                helper = cta - request_ctas
                named = {n: params[_RENORM_NAMES.get(n, n)] for n in RENORM_FINISH_ARGS}
                kernel = renorm_context(fields, params, named, finish)
                run_floor_helper_cta(
                    helper_lds(helper_smem),
                    batch_size * slots_per_req,
                    helper,
                    fx.grid_dim.x - request_ctas,
                    lambda names: read_stage_args(kernel, names),
                    lambda s: finish_pending_slot(renorm_lds, s, kernel, finish),
                    HelperBuild(
                        slots_per_req,
                        geometry,
                        has_per_req_top_k,
                        has_per_req_top_p,
                        fx.thread_idx.x,
                        fmt,
                        pending_record_words(finish.num_q_candidates),
                        (
                            timeline,
                            split.helper.peek().stamps.ptr if timeline else None,
                            timeline_ptr,
                            batch_size + helper,
                            TIMELINE_STAMPS,
                        ),
                    ),
                )

    @launcher(name)
    def launch(
        output_token_ids: Int64,
        verify_outcome: Int64,
        cu_num_draft_tokens: Int64,
        logits: Int64,
        logits_stride: Int32,
        temperatures: Int64,
        noise_stream_ids: Int64,
        row_max_ptr: Int64,
        inv_z_f_ptr: Int64,
        floor_key_ptr: Int64,
        argmax_ptr: Int64,
        draft_token_ptr: Int64,
        px_ptr: Int64,
        qx_ptr: Int64,
        p_f_on_q_candidates_ptr: Int64,
        survivor_mass_ptr: Int64,
        survivor_mass_on_q_candidates_ptr: Int64,
        p_at_q_candidates_ptr: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        q_row_base: Int64,
        vocab_shard_stride: Int32,
        step: Int32,
        batch_size: Int32,
        timeline_ptr: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        tile_max_ptr: Int64,
        counts_ptr: Int64,
        q_candidate_count_out: Int64,
        pending_record: Int64,
        coarse_count: Int64,
        coarse_mass: Int64,
        floor_bin_ptr: Int64,
        n_above_ptr: Int64,
        m_above_ptr: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        vocab_size: Int32,
        request_ctas: Int32,
        helpers: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        chain_speculative_sampling_kernel(
            output_token_ids,
            verify_outcome,
            cu_num_draft_tokens,
            logits,
            logits_stride,
            temperatures,
            noise_stream_ids,
            row_max_ptr,
            inv_z_f_ptr,
            floor_key_ptr,
            argmax_ptr,
            draft_token_ptr,
            px_ptr,
            qx_ptr,
            p_f_on_q_candidates_ptr,
            survivor_mass_ptr,
            survivor_mass_on_q_candidates_ptr,
            p_at_q_candidates_ptr,
            q_ids,
            q_probs,
            q_meta,
            q_row_base,
            vocab_shard_stride,
            step,
            batch_size,
            timeline_ptr,
            top_k_ptr,
            top_k_val,
            top_p_ptr,
            top_p_val,
            tile_max_ptr,
            counts_ptr,
            q_candidate_count_out,
            pending_record,
            coarse_count,
            coarse_mass,
            floor_bin_ptr,
            n_above_ptr,
            m_above_ptr,
            queue,
            coarse_done,
            done,
            sync,
            vocab_size,
            request_ctas,
        ).launch(grid=(request_ctas + helpers,), block=(THREADS,), stream=stream)

    if filtered:
        launch.compile_hints["waves_per_eu"] = HELPER_OCCUPANCY
    return launch


def renormed_probs_kernel_args(renorm: RenormedProbs) -> tuple:
    """The `RenormedProbs` fields the chain reads, in its arguments' order:
    named, so a field the renorm adds for another reader moves none of
    them."""
    return (
        renorm.row_max,
        renorm.inv_z_f,
        renorm.floor_key,
        renorm.argmax,
        renorm.draft_token,
        renorm.px,
        renorm.qx,
        renorm.p_f_on_q_candidates,
        renorm.survivor_mass,
        renorm.survivor_mass_on_q_candidates,
        renorm.p_at_q_candidates,
    )


def step_as_int32(step: int) -> int:
    """``step`` as the launch takes it (an int32 of its low 32 bits)."""
    assert 0 <= step < 1 << 32, step
    return step - (1 << 32) if step >> 31 else step


def chain_speculative_sampling_from_renorm(
    layout: LogitLayout,
    values: StepValues,
    build: RenormBuild,
    regions: RenormRegions,
    batch_size: int,
    block_verification: bool,
    timeline: torch.Tensor | None = None,
    helpers: int | None = None,
) -> None:
    """Launch the chain over the batch's ``batch_size`` requests (module
    doc), from the renorm's ``regions`` (``build`` its build), into the
    step's output tensors; ``layout`` the logits' and ``values`` the step's
    (`ratio_verify`). Filtered, `chain_grid`'s request CTAs and its helpers,
    or ``helpers`` of them (a test's). ``timeline`` (debug): a timeline
    build, each request's `TIMELINE_STAMPS` stage stamps into it, then each
    helper's `HELPER_TIMELINE_STAMPS` (`pending_floor_helper_ctas`), int64
    ``[num_ctas, TIMELINE_STAMPS]``, a row a request, then a row a helper."""
    geometry = layout.geometry
    slots_per_req = build.slots_per_req
    num_q_candidates = build.num_q_candidates
    filtered = build.filters.filtered
    assert timeline is None or timeline.shape[1:] == (TIMELINE_STAMPS,), timeline.shape
    assert geometry.tile == TILE, geometry
    if batch_size == 0:
        return
    # The finish's renorm build beyond the chain's own key: none compiled in
    # unfiltered.
    filters = build.filters
    finish = (
        filters.filtered,
        filters.has_per_req_top_k,
        filters.has_per_req_top_p,
        build.id_words,
    )
    launch = _build(
        slots_per_req,
        geometry,
        num_q_candidates,
        block_verification,
        timeline is not None,
        layout.fmt,
        *(finish if filtered else (False, False, False, 0)),
    )
    arg = VerifyArg
    args = (
        *step_args(
            values,
            arg.OUTPUT_TOKEN_IDS,
            arg.VERIFY_OUTCOME,
            arg.CU_NUM_DRAFT_TOKENS,
            arg.LOGITS,
        ),
        layout.logits_stride,
        *step_args(values, arg.TEMPERATURES, arg.NOISE_STREAM_IDS),
        *(t.data_ptr() for t in renormed_probs_kernel_args(regions.renorm)),
        *step_args(values, arg.Q_IDS, arg.Q_PROBS, arg.Q_META, arg.Q_ROW_BASE),
        *step_args(values, arg.VOCAB_SHARD_STRIDE, arg.STEP),
        batch_size,
        0 if timeline is None else timeline.data_ptr(),
        *step_args(
            values,
            arg.TOP_K_PTR,
            arg.TOP_K_VAL,
            arg.TOP_P_PTR,
            arg.TOP_P_VAL,
        ),
        regions.stats.tile_max.data_ptr(),
        regions.stats.counts.data_ptr(),
        regions.renorm.q_candidate_count.data_ptr(),
        *(t.data_ptr() for t in regions.floor),
        # The renorm launch's sync set: an unfiltered one reads none.
        sync_sets(regions.floor_sync, regions.sync_set)[0],
        geometry.vocab_size,
    )
    stream = torch.cuda.current_stream()
    request_ctas = batch_size
    if not filtered:
        helpers = 0
    else:
        # The build's CTAs a CU, compiled with no helpers.
        ctas_per_cu = launcher_ctas_per_cu(
            launch, (*launch_replay.plain_values(args), 0, 0, stream)
        )
        request_ctas, most = chain_grid(
            batch_size,
            batch_size * slots_per_req,
            geometry.tiles,
            ctas_per_cu,
            compute_units(layout.device),
        )
        helpers = most if helpers is None else helpers
        assert 0 < helpers <= most, (helpers, most)
    assert timeline is None or len(timeline) >= batch_size + helpers, len(timeline)
    launch_replay.launch(launch, *args, request_ctas, helpers, stream)
