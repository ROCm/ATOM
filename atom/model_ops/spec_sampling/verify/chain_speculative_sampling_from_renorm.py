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
   (`block_verify`). A build under forced acceptance (``synthetic_rates``)
   stops every request, greedy or sampled, at its first draft whose accept
   uniform is not below its position's rate (`first_forced_rejection`),
   the block rule's weight and residual taken there; the rest is the same.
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
past the request CTAs, a request CTA taking the requests the request CTAs
apart where the requests outnumber them (`layout.chain_grid`), then the
floor units with the helpers, reading the renorm's arguments under its own
names (`renorm.kernel_args`, the chain's outputs of the renorm under
theirs, `RENORM_NAMES`). No CTA waits for a finish
(`pending_floor_queue`): a request CTA reads its slots' done words with
their outputs and, where one was pending, adds its pending slots to its
request's count, and each CTA that finishes one of them takes it off; the
add that brings the count to zero runs the chain, there, between the
CTA's units (`_run_filtered_cta`), a request CTA's where every slot was
finished first. Each chain reads its arguments at its start
(`CHAIN_ARGS`), none held across the units, and a CTA reads what no CTA
of the launch writes before its add (`_request_loads`).

The stages share the fp64 mass arithmetic of `residual_mass`; a request's
outputs depend on its own inputs alone.

A request chain no slot of which is left pending is a stage a kernel calls
with its token logits' reader (`chain_request`, its LDS `chain_smem`): this
launch's unfiltered build with `logits.step_token_logits`, and the mono LM
head's ratio build (`lm_head.ratio`), whose slot CTAs finish their pending
slots themselves and whose chain waits in the launch for its slots'
renorms.

Uniforms come from a Philox stream a request (`philox_uniform`):
Philox4x32-10 keyed by (the step, the purpose) and counted by (the position
in the request, 0, the request's noise stream id's low word, its high
word), 53 bits a uniform. The id is the request's own, unique among the
live requests (`RatioVerifyInputs.noise_stream_ids`), and no batch index
enters: a request samples alike whatever else the batch holds, and no two
requests of a step share a uniform.

The block rule (``block_verification``): Sun et al. 2024, "Block
Verification Accelerates Speculative Decoding", over a request's drafts as
one block (`block_verify`), a position a lane (`slot_lanes`). Its residual
masses are summed on the residual grid (`residual_mass`), so the sample's
sums over the same stored ids are sums of the same values. Where the
positions are one group of a wave's lanes the drafts are unrolled; past it
they are walked by loops over the positions and the slot batches, so no lane
mask is held from one position to the next.

The file runs past the 800-line soft ceiling: the token rule, the block rule
and the per-position lane values (`slot_lanes`) have the request's chain as
their one reader, so they stay beside it rather than in modules of their own.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float32, Float64, Int32, Int64, T

from atom.model_ops.spec_sampling.sampling_request import (
    exp2_scale,
    request_span_from_words,
    request_span_words,
)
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
    LogitFormat,
    chain_grid,
    cta_waves,
    fold_groups,
    group_pick,
    group_tile,
    pending_record_words,
    q_entries_per_thread_for,
    tile_groups,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitsArgs,
    LogitShards,
    step_token_logits,
    token_logits_base,
    verify_token_index,
    vocab_shard_stride_arg,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    add_unfinished_slots,
    any_queued,
    sync_sets,
    was_pending,
)
from atom.model_ops.spec_sampling.verify.renorm.kernel_args import RENORM_FINISH_ARGS
from atom.model_ops.spec_sampling.verify.renorm.pending_floor_helper_ctas import (
    FLOOR_UNIT_ARGS,
    HELPER_OCCUPANCY,
    HelperBuild,
    floor_start,
    helper_lds,
    helper_smem,
    read_queued_counts,
    run_floor_units,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    RATIO_VERIFY_LAUNCHES,
    RenormBuild,
    RenormBuildParams,
    RenormedProbs,
    RenormRegions,
    finish_pending_slot,
    renorm_build_params,
    renorm_context,
    renorm_key,
    renorm_smem,
)
from atom.model_ops.spec_sampling.verify.residual_inverse_cdf_sampling import (
    sample_residual_or_bonus_token,
)
from atom.model_ops.spec_sampling.verify.residual_mass import (
    cta_residual_sums,
    readlane_f64,
    relu,
    residual_f32,
    round_down_to_residual_grid,
)
from atom.mono.device.kernargs import arg_fields, read_stage_args
from atom.mono.device.lane_max import intrinsic_lane_max, lane_min
from atom.mono.device.ops import (
    ballot,
    dpp_pin_tid,
    launcher,
    ld_f32,
    ld_i32,
    popcount,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_below,
    uniform_f32,
    wave_of,
)
from atom.mono.device.race import philox4x32
from atom.mono.runtime import launch_replay
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu
from atom.sampling_params import SAMPLER_EPS

_CURRENT_STREAM = fx.Stream(None)
#: The renorm's outputs the chain reads, by the renorm's names (its floor
#: units', `kernel_args`) -> the chain's own; every other renorm name a
#: floor unit reads is the chain's too. The mono LM head's ratio build
#: names its request chain's arguments by them too (`lm_head.ratio`).
RENORM_NAMES = {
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
#: A request's chain's arguments (`chain_request`'s ``args``, `_request_loads`,
#: `_request_chain`), read at the chain's start (`kernargs.stage_args`).
REQUEST_CHAIN_ARGS = (
    "output_token_ids",
    "verify_outcome",
    "cu_num_draft_tokens",
    "logits",
    "logits_stride",
    "temperatures",
    "noise_stream_ids",
    "row_max_ptr",
    "inv_z_f_ptr",
    "floor_key_ptr",
    "argmax_ptr",
    "draft_token_ptr",
    "px_ptr",
    "qx_ptr",
    "p_f_on_q_candidates_ptr",
    "survivor_mass_ptr",
    "survivor_mass_on_q_candidates_ptr",
    "p_at_q_candidates_ptr",
    "q_ids",
    "q_probs",
    "q_meta",
    "q_row_base",
    "vocab_shard_stride",
    "step",
    "batch_size",
)
#: A filtered build's request's arguments, read at each chain's start: the
#: chain's and its slots' done words and unfinished counts
#: (`_request_chain`'s ``pending``), none held from the kernel's entry, nor
#: across a CTA's floor units.
CHAIN_ARGS = (*REQUEST_CHAIN_ARGS, "done", "num_unfinished_slots")
#: A filtered launch's wave priorities (``s_setprio``), its floor units'
#: and its chains': a SIMD issues a unit's wave ahead of a chain's, so a
#: chain takes the issue cycles the units beside it leave, not those of a
#: slot's finish, which a request's chain runs after.
UNIT_PRIORITY = 1
CHAIN_PRIORITY = 0
#: Philox key words of the two uniforms a step: (the step, the purpose);
#: the draft's noise is purpose 0, and the race verify's accept coins and
#: residual race are purposes 3 and 4 (`race_plan.ACCEPT_PURPOSE`,
#: `race_plan.RESIDUAL_PURPOSE`), so no two consumers share a key.
ACCEPT_TEST_PURPOSE = 1
RESIDUAL_SAMPLE_PURPOSE = 2


def philox_uniform(step, purpose: int, position, noise_stream_id):
    """A uniform in [0, 1) with 53 random bits at Philox counter
    (``position``, 0, ``noise_stream_id``'s low word, its high word) under
    key (``step``, ``purpose``): the first word's top 27 bits over the
    second's top 26. ``noise_stream_id``: an int64 id's (low, high) words
    (`_noise_stream_id_words`). Distinct (id, position, purpose, step)
    are distinct (counter, key), so no two share their uniform."""
    id_low, id_high = noise_stream_id
    a, b = philox4x32(position, Int32(0), step, Int32(purpose), id_low, id_high)
    bits = (Int64((a >> 5) & 0x7FFFFFF) << 26) | Int64((b >> 6) & 0x3FFFFFF)
    return bits.to(Float64) * float(2.0**-53)


def _noise_stream_id_words(noise_stream_ids, request):
    """Request ``request``'s noise stream id, an int64 of
    ``noise_stream_ids``, as its (low, high) words: one 8-byte load."""
    words = fx.Vector(
        bo.buffer_load(rsrc(noise_stream_ids), 2 * request, vec_width=2, dtype=T.i32)
    )
    return words[0], words[1]


def slot_lanes(lane, slots_per_req: int) -> list:
    """A request's ``slots_per_req`` positions a lane each, in groups of a
    wave's lanes: lane l holds position ``g * wave_size + l`` of each group
    g (`layout.group_tile`). A per-position value is a list over the groups,
    this the position each lane holds in each."""
    wave_size = wave_of(None)
    return [
        group_tile(lane, g, wave_size)
        for g in range(tile_groups(slots_per_req, wave_size))
    ]


def slot_at(values, at):
    """A per-position value (`slot_lanes`) at position ``at``: a position
    the build fixes read from its group's lane, a wave-uniform one by
    `slot_readlane`."""
    if not isinstance(at, int):
        return slot_readlane(values, at)
    wave_size = wave_of(None)
    return readlane(values[at // wave_size], at % wave_size)


def slot_readlane(values, at):
    """A per-position value (`slot_lanes`) at the wave-uniform position
    ``at``."""
    return group_pick(readlane, values, at, wave_of(None))


def slot_readlane_f64(values, at):
    """`slot_readlane` of an fp64."""
    return group_pick(readlane_f64, values, at, wave_of(None))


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
    g = (at - before) // wave_of(None)
    return values[:g] + [put(g)] + values[g + 1 :]


def slot_min(values):
    """The minimum of an Int32 per-position value over every position,
    uniform."""
    return lane_min(fold_groups(fx.min, values))


def slot_max(values):
    """The maximum of an Int32 per-position value over every position,
    uniform."""
    return intrinsic_lane_max(fold_groups(fx.max, values))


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


def first_forced_rejection(
    draft, accept_uniform, positions, num_draft_tokens, synthetic_rates
):
    """The position a request stops at under forced acceptance, whatever its
    sampling: its first draft whose ``accept_uniform`` is not below its
    position's conditional rate (``synthetic_rates``, the build's; a
    position past them keeps nothing); ``num_draft_tokens`` if none
    (per-position values as `first_greedy_mismatch`'s)."""
    stops = []
    for d, us, rs in zip(draft, accept_uniform, positions):
        rate = Float64(0.0)
        for i, value in enumerate(synthetic_rates):
            rate = (rs == i).select(Float64(value), rate)
        stops.append((d & ~(us < rate)).select(rs, num_draft_tokens))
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
    slots_per_batch = max(1, SLOT_BATCH_WORDS // (3 * q_entries_per_thread))
    slot_indices = list(range(1, slots_per_req - 1))
    return [
        slot_indices[i : i + slots_per_batch]
        for i in range(0, len(slot_indices), slots_per_batch)
    ] or [[]]


def num_block_residual_sum_words(slots_per_req: int, q_entries_per_thread: int) -> int:
    """The Int64 words ``lds.block_residual_sums`` takes: the waves' sums of
    each slot of a batch, two batches' places in turn where there are several
    (a batch's sums written while the batch before is still read)."""
    batches = slot_batches(slots_per_req, q_entries_per_thread)
    num_waves = cta_waves(wave_of(None))
    if len(batches) <= 1:
        return max(slots_per_req - 2, 1) * num_waves
    return 2 * len(batches[0]) * num_waves


def _slot_live(j, num_draft_slots: int):
    """Whether draft slot ``j`` is one: always where the build fixes ``j``;
    a wave-uniform ``j`` (the batch loop's) below ``num_draft_slots``."""
    if isinstance(j, int):
        return None
    return j < num_draft_slots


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
        num_draft_slots,
    ) = src
    q_row = q_base + fx.min(j, fx.max(num_draft_tokens - 1, 0))
    slot = first_slot + j
    thread_has_entries = tid * q_entries_per_thread < slot_at(q_candidate_count, j)
    is_live = _slot_live(j, num_draft_slots)
    if is_live is not None:
        thread_has_entries = thread_has_entries & is_live
    return load_q_candidate_row(
        q_store_ptrs,
        q_row,
        slot,
        thread_has_entries,
        (tid, q_entries_per_thread, num_q_candidates),
    )


def _first_batch(src, batches, num_groups: int) -> list:
    """The first batch's draft slots, read ahead of the q check where the
    positions are one group; the batch loop past it reads each batch in
    turn."""
    if num_groups > 1:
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
    tid, lane, wave, q_entries_per_thread, positions, num_draft_slots = ctx
    gaps = []
    for i in range_constexpr(len(slot_indices)):
        j = slot_indices[i]
        _, gap = mask_q_candidates_past_count(
            loaded[i], slot_at(q_candidate_count, j), tid, q_entries_per_thread
        )
        w_prev = slot_at(weight_at_slot, j - 1)
        gaps.append(lambda e, gap=gap, w_prev=w_prev: gap(w_prev, e))
    residual_sums = cta_residual_sums(
        lds.block_residual_sums.ptr,
        place,
        gaps,
        q_entries_per_thread,
        lane,
        wave,
    )
    for i in range_constexpr(len(slot_indices)):
        j = slot_indices[i]
        draft_residual_on_q_candidates = residual_sums[i]
        p_off_q_candidates = relu(Float32(1.0) - slot_at(p_f_on_q_candidates, j))
        mass = fmath.fma(
            slot_at(weight_at_slot, j - 1),
            p_off_q_candidates,
            draft_residual_on_q_candidates.to(Float32),
        )
        is_live = _slot_live(j, num_draft_slots)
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
    slots_per_batch = len(batches[0])
    for k in range(Int32(0), Int32(len(batches))):
        slot_indices = [k * slots_per_batch + (1 + i) for i in range(slots_per_batch)]
        next_residual_mass, residual_on_q_candidates = _slot_batch(
            lds,
            (next_residual_mass, residual_on_q_candidates),
            (
                [load_slot(j) for j in slot_indices],
                slot_indices,
                (k % 2) * slots_per_batch,
            ),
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
    weight_at_slot,
    stop_prob_at_slot,
    accept_uniform,
    positions,
    num_draft_tokens,
    forced_stop=None,
):
    """The block rule's ``(tau, w_tau)`` from
    `_block_weights_and_stop_probs`' ``w`` and ``h`` and each position's
    uniform ``u`` (``accept_uniform``; per-position values, ``positions``
    `slot_lanes`'); under forced acceptance ``tau`` is ``forced_stop``
    (`first_forced_rejection`) and only ``w_tau`` is the rule's."""
    if const_expr(forced_stop is not None):
        tau = forced_stop
    else:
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
def block_verify(
    lds, q_store_ptrs, position_values, token_rule_result, ctx, is_forced=False
):
    """The block rule's ``(sample position, weight, each position's residual
    mass on its stored ids)`` for a request with q; the token rule's
    ``token_rule_result`` without q. ``is_forced`` (forced acceptance): the
    sample position stays ``token_rule_result``'s, the forced one
    (`first_forced_rejection`), the weight and residual masses the block
    rule's there. The draft slots (`_draft_slot`) of its
    first batch (`slot_batches`) are read before it knows whether it has q
    where the positions are one group (`_first_batch`).
    ``lds.block_residual_sums`` holds the waves' sums of a batch's drafts
    (`num_block_residual_sum_words`)."""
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
    forced_stop = None
    if const_expr(is_forced):
        forced_stop = sample_position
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
            forced_stop,
        )
    return sample_position, weight, residual_on_q_candidates


def mask_q_candidates_past_count(
    q_candidate_row, count, tid, q_entries_per_thread: int
):
    """The sample position's q row entries below its ``count`` (`NO_ID` / 0
    past it, a q that is not a probability 0, `q_or_zero_if_invalid`):
    ``(ids, gap)``, ``gap(w, e)`` entry e's ``relu(w p_f - q)`` on the
    residual grid (`round_down_to_residual_grid`), 0 past the count: q
    there +inf, ``relu(w p - inf)`` 0 whatever ``w p``, so the count is
    taken here and no lane mask lives on to the sums)."""
    slot_ids, slot_q, slot_p_at = q_candidate_row
    entries_in_count = count - tid * q_entries_per_thread
    ids, q = [], []
    for e in range_constexpr(q_entries_per_thread):
        in_count = entries_in_count > e
        ids.append(in_count.select(slot_ids[e], Int32(NO_ID)))
        q.append(
            in_count.select(q_or_zero_if_invalid(slot_q[e]), Float32(float("inf")))
        )

    def gap(w, e):
        return round_down_to_residual_grid(residual_f32(w, slot_p_at[e], q[e]))

    return ids, gap


@traced
def _load_tile_survivor_masses(src, first, slot_tiles: int, tid):
    """The request's ``slot_tiles`` (position, tile) entries of the
    survivors' and the stored mass from ``first``, a thread entry ``tid``
    and every `THREADS` on: ``[(survivors', stored)]``
    (`_stage_tile_masses_in_lds` puts them in LDS). Entry ``first + min(tid
    + i THREADS, slot_tiles - 1)``: its request's part the load's scalar
    offset, the thread's (``tid``, clamped on the last of them) the vector
    one."""
    masses = []
    for i in range_constexpr(_tile_mass_entries_per_thread(slot_tiles)):
        lane_entry = fx.min(tid, slot_tiles - 1 - i * THREADS)
        entry_bytes = (first + i * THREADS) * 4
        masses.append(
            tuple(
                fx.Float32(
                    bo.buffer_load(
                        rsrc(ptr),
                        lane_entry,
                        vec_width=1,
                        dtype=T.f32,
                        soffset_bytes=entry_bytes,
                    )
                )
                for ptr in src
            )
        )
    return masses


def _tile_mass_entries_per_thread(slot_tiles: int) -> int:
    """A thread's entries of `_load_tile_survivor_masses`."""
    return (slot_tiles + THREADS - 1) // THREADS


def _unread_tile_masses(slot_tiles: int):
    """`_load_tile_survivor_masses`' entries where a CTA reads them only
    past its add (`_request_chain`): zeros, replaced before any is used."""
    return [
        (Float32(0.0), Float32(0.0))
        for _ in range(_tile_mass_entries_per_thread(slot_tiles))
    ]


@traced
def _stage_tile_masses_in_lds(lds, masses, slot_tiles: int, num_bitmap_words: int, tid):
    """`_load_tile_survivor_masses`' entries into LDS, and the stored-id
    bitmap's ``num_bitmap_words`` zeroed; a barrier after it before any
    read."""
    for i in range_constexpr(len(masses)):
        at = tid + i * THREADS
        if at < slot_tiles:
            fx.ptr_store(masses[i][0], lds.survivor_mass.ptr + at)
            fx.ptr_store(masses[i][1], lds.survivor_mass_on_q_candidates.ptr + at)
    for i in range_constexpr((num_bitmap_words + THREADS - 1) // THREADS):
        at = tid + i * THREADS
        if at < num_bitmap_words:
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
    wave_size = wave_of(None)
    for g in range(tile_groups(num_tiles, wave_size)):
        tile = group_tile(lane, g, wave_size)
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


class ChainBuild(NamedTuple):
    """A chain build's constants (`_build`'s, `chain_request`'s); ``finish``
    the renorm's under which its floor units finish the pending slots, None
    unfiltered. Under forced acceptance ``synthetic_rates`` supplies the
    conditional rates for `first_forced_rejection`."""

    slots_per_req: int
    geometry: LogitShards
    num_q_candidates: int
    block_verification: bool
    fmt: LogitFormat
    finish: RenormBuildParams | None
    synthetic_rates: tuple[float, ...] | None = None


def _request_args(params, build: ChainBuild) -> dict:
    """The arguments each request of a filtered build reads
    (`_request_loads`', `_request_chain`'s): the kernel's ``params`` by
    name, those the build never reads fixed, so no request reads them."""
    args = dict(params)
    args["vocab_shard_stride"] = vocab_shard_stride_arg(
        build.geometry, params["vocab_shard_stride"]
    )
    return args


def _staged_slot_tiles(slots_per_req: int, num_tiles: int) -> int:
    """The (position, tile) mass entries a request stages in LDS before its
    sample position is known: every position's while the positions fit a
    wave's lanes, else none, the sample position's read once it is
    (`_tile_masses_at_sample_position`)."""
    return slots_per_req * num_tiles if slots_per_req <= wave_of(None) else 0


#: Renorm publishes these scalars before the standalone chain starts or
#: before the head signals RENORMED. A pending finish leaves them unchanged.
#: ``(x, argmax)``.
_SLOT_INPUTS = ((ld_i32, "draft_token_ptr"), (ld_i32, "argmax_ptr"))
#: Outputs of finish_pending_slot in the standalone chain or head slot CTA.
#: Each (load, argument) pair reads one of p_f(x), q(x), p_f on stored ids,
#: 1 / Z_f, max and floor.
_SLOT_OUTPUTS = (
    (ld_f32, "px_ptr"),
    (ld_f32, "qx_ptr"),
    (ld_f32, "p_f_on_q_candidates_ptr"),
    (ld_f32, "inv_z_f_ptr"),
    (ld_f32, "row_max_ptr"),
    (ld_i32, "floor_key_ptr"),
)


def _slot_loads(args, slot, fields):
    """Each position's scalars ``fields`` (`_SLOT_INPUTS`, `_SLOT_OUTPUTS`)
    as stored, ``args`` the chain's arguments by name, each a list over the
    groups of a wave's lanes (`slot_lanes`), every load issued before any is
    used (`_slot_values`)."""
    return tuple([load(args[name], s) for s in slot] for load, name in fields)


def _unread_slot_outputs(slot):
    """`_SLOT_OUTPUTS`' scalars where a CTA reads them only past its add
    (`_request_chain`): zeros of their types, replaced before any is used."""
    return tuple(
        [Int32(0) if load is ld_i32 else Float32(0.0) for _ in slot]
        for load, _ in _SLOT_OUTPUTS
    )


def _slot_values(loads, is_draft_position, is_live_position):
    """`_slot_loads`' scalars, a draft's past the request's drafts and a
    live position's past its live ones read as none."""
    x, argmax, px, qx, p_f_on_q_candidates, inv_z_f, row_max, floor_key = loads

    def each(values, live, none):
        return [v.select(value, none) for v, value in zip(live, values)]

    return (
        each(x, is_draft_position, Int32(-1)),
        each(argmax, is_live_position, Int32(0)),
        each(px, is_draft_position, Float32(0.0)),
        each(qx, is_draft_position, Float32(0.0)),
        each(p_f_on_q_candidates, is_draft_position, Float32(0.0)),
        each(inv_z_f, is_live_position, Float32(0.0)),
        row_max,
        floor_key,
    )


class _RequestLoads(NamedTuple):
    """A request's loads ahead of its add, issued and none yet used
    (`_request_loads`), and the thread that issued them."""

    #: The thread's index, `ops.dpp_pin_tid`'s where filtered.
    tid: object
    #: Its span words (`request_span_words`).
    span_words: tuple
    #: Each lane's positions (`slot_lanes`).
    position: list
    #: Its scalars: temperature, q row base and noise stream id words.
    scalars: tuple
    #: Each lane's slot.
    slot: list
    #: `_slot_loads`' `_SLOT_INPUTS` and `_SLOT_OUTPUTS`.
    slot_inputs: tuple
    slot_outputs: tuple
    #: The staged positions' tile masses (`_load_tile_survivor_masses`).
    masses: list
    #: Filtered, each slot's done word; None unfiltered. A finisher reads
    #: none of them, nor the outputs and masses: zeros.
    done: object
    #: `_verdict_inputs`' where made ahead of the request's renorms' wait;
    #: None where `_chain` makes them.
    verdict_inputs: object


class _VerdictInputs(NamedTuple):
    """What a sampled request's verdict reads that no CTA of the launch
    writes (`_verdict_inputs`), each a list over the groups of a wave's
    lanes (`slot_lanes`)."""

    #: Each position's accept-test and residual-sample uniforms
    #: (`philox_uniform`).
    accept_uniform: list
    residual_uniform: list
    #: Each draft position's stored q's entries; 0 elsewhere, and where the
    #: request stores none.
    q_candidate_count: list


def _position_uniforms(args, purpose, position, noise_stream_id):
    """One independent draw per request position for this purpose and step."""
    return [
        philox_uniform(args["step"], purpose, rs, noise_stream_id) for rs in position
    ]


def _candidate_counts(args, base, position, num_drafts, live, capacity):
    """Read a safe row even for the bonus lanes, masking all inactive counts."""
    slots = [base + fx.min(rs, fx.max(num_drafts - 1, 0)) for rs in position]
    counts = [ld_i32(args["q_meta"], 2 * slot) for slot in slots]
    return [
        active.select(fx.min(fx.max(n, 0), capacity), Int32(0))
        for active, n in zip(live, counts)
    ]


def _verdict_inputs(args, build: ChainBuild, request, loads) -> _VerdictInputs:
    """`_VerdictInputs` of request ``request`` from its loads (``loads``:
    `_request_loads`' span words, positions and scalars), its q's counts
    issued here: `_chain` makes the same where it samples, this ahead of a
    wait for its renorms (`_request_loads`)."""
    span_words, position, scalars = loads
    num_draft_tokens = request_span_from_words(span_words, request)[1]
    _, q_base, id_low, id_high = scalars
    q_base = uniform(q_base)
    noise_stream_id = (uniform(id_low), uniform(id_high))
    has_q = q_base >= 0
    live = [(rs < num_draft_tokens) & has_q for rs in position]
    q_candidate_count = _candidate_counts(
        args,
        has_q.select(q_base, Int32(0)),
        position,
        num_draft_tokens,
        live,
        build.num_q_candidates,
    )
    return _VerdictInputs(
        _position_uniforms(args, ACCEPT_TEST_PURPOSE, position, noise_stream_id),
        _position_uniforms(args, RESIDUAL_SAMPLE_PURPOSE, position, noise_stream_id),
        q_candidate_count,
    )


class _RequestReads(NamedTuple):
    """What `_chain` reads of a request (`_request_reads`)."""

    #: (first draft token, draft tokens): `request_span_from_words`'.
    span: tuple
    #: Each lane's positions (`slot_lanes`), and which are drafts.
    position: list
    is_draft_position: list
    #: `_slot_values`' scalars.
    slot_values: tuple
    #: The staged positions' tile masses (`_load_tile_survivor_masses`).
    masses: list
    #: Filtered, whether those masses are in LDS already: read again past a
    #: finish (`_request_chain`); None unfiltered.
    is_restaged: object
    temperature: object
    scale: object
    q_base: object
    #: Its noise stream id's (low, high) words (`philox_uniform`).
    noise_stream_id: tuple
    #: `_RequestLoads.verdict_inputs`.
    verdict_inputs: object


def slot_count(flags):
    """The number of positions where a per-position Boolean (`slot_lanes`)
    holds, wave uniform."""
    count = Int32(0)
    for flag in flags:
        count = count + popcount(ballot(flag))
    return count


@traced
def _request_loads(
    args, build: ChainBuild, request, has_finished_slot=None, await_renorms=None
):
    """Request ``request``'s loads ahead of its add (`_RequestLoads`),
    ``args`` the kernel's arguments by name: filtered, `CHAIN_ARGS` read at
    the chain's start (`_run_filtered_cta`); else its parameters alone, read
    once at the kernel's entry.

    The span, temperature, q base and noise stream are request inputs.
    The head can prepare its verdict inputs from them before waiting for
    RENORMED. Draft, argmax and per-position outputs load after the wait.
    The standalone chain starts after renorm. For queued floors the finisher
    reads published values after its acquire in `_request_chain`."""
    slots_per_req = build.slots_per_req
    num_tiles = build.geometry.num_tiles
    slot_tiles = _staged_slot_tiles(slots_per_req, num_tiles)
    tid = fx.thread_idx.x
    if const_expr(build.finish is not None):
        # The chain shares a loop with the floor units (`_run_filtered_cta`):
        # its lane math built here, not hoisted out of the loop and held
        # across the units.
        tid = dpp_pin_tid(tid, THREADS)
    lane = tid % wave_of(None)
    span_words = request_span_words(args["cu_num_draft_tokens"], request)
    position = slot_lanes(lane, slots_per_req)
    slot = [request * slots_per_req + fx.min(rs, slots_per_req - 1) for rs in position]
    scalars = (
        ld_f32(args["temperatures"], request),
        ld_i32(args["q_row_base"], request),
        *_noise_stream_id_words(args["noise_stream_ids"], request),
    )
    verdict_inputs = None
    if const_expr(await_renorms is not None):
        verdict_inputs = _verdict_inputs(
            args, build, request, (span_words, position, scalars)
        )
        await_renorms()
    slot_inputs = _slot_loads(args, slot, _SLOT_INPUTS)
    survivor_mass_ptrs = (
        args["survivor_mass_ptr"],
        args["survivor_mass_on_q_candidates_ptr"],
    )
    first_slot_tile = request * slots_per_req * num_tiles
    if const_expr(build.finish is None):
        done = None
        slot_outputs = _slot_loads(args, slot, _SLOT_OUTPUTS)
        masses = []
        if const_expr(slot_tiles > 0):
            masses = _load_tile_survivor_masses(
                survivor_mass_ptrs, first_slot_tile, slot_tiles, tid
            )
    else:
        done = [Int32(0) for _ in slot]
        slot_outputs = _unread_slot_outputs(slot)
        masses = _unread_tile_masses(slot_tiles)
        if has_finished_slot == 0:
            done = [ld_i32(args["done"], s) for s in slot]
            slot_outputs = _slot_loads(args, slot, _SLOT_OUTPUTS)
            if const_expr(slot_tiles > 0):
                masses = _load_tile_survivor_masses(
                    survivor_mass_ptrs, first_slot_tile, slot_tiles, tid
                )
    return _RequestLoads(
        tid,
        span_words,
        position,
        scalars,
        slot,
        slot_inputs,
        slot_outputs,
        masses,
        done,
        verdict_inputs,
    )


@traced
def _request_chain(
    lds,
    args,
    build: ChainBuild,
    request,
    loads: _RequestLoads,
    token_logits_of,
    pending=None,
    stamp=None,
):
    """Request ``request``'s chain (`_chain`) from its loads (``loads``:
    `_request_loads`' of the same ``args``), its token logits read through
    ``token_logits_of`` (`chain_request`'s), a timeline's points through
    ``stamp`` (`chain_request`'s, where ``build.finish`` is None).

    Filtered, ``pending`` is ``(has_finished_slot, flag)``. Where
    ``has_finished_slot`` (nonzero) this CTA finished one of the request's
    pending slots, its outputs landed (`run_floor_units`), and takes it off
    the request's count; else it is the request CTA, which counts the slots
    its done words say were pending and, where one was, adds them to the
    count. The CTA whose add brings the count to zero runs the chain,
    reading the finished outputs again past its acquire
    (`pending_floor_queue.add_unfinished_slots`, through LDS ``flag``), as
    does a request CTA none of whose slots was pending."""
    tid = loads.tid
    if const_expr(build.finish is None):
        _chain(
            lds,
            args,
            build,
            request,
            tid,
            _request_reads(request, loads, loads.slot_outputs, None),
            token_logits_of,
            stamp,
        )
    else:
        has_finished_slot, flag = pending
        slots_per_req = build.slots_per_req
        num_tiles = build.geometry.num_tiles
        # The sampled tile's stored-id bitmap, an id a bit
        # (`residual_inverse_cdf_sampling`).
        num_bitmap_words = TILE // 32
        slot_tiles = _staged_slot_tiles(slots_per_req, num_tiles)
        span_words = loads.span_words
        position = loads.position
        slot = loads.slot
        done = loads.done
        slot_outputs = loads.slot_outputs
        num_slots = Int32(-1)
        if has_finished_slot == 0:
            num_draft_tokens = request_span_from_words(span_words, request)[1]
            # The positions the renorm left pending (`pending_floor_queue`).
            num_slots = slot_count(
                [
                    (rs <= num_draft_tokens) & was_pending(d)
                    for rs, d in zip(position, done)
                ]
            )
        is_restaged = Int32(0)
        runs = Int32(1)
        if num_slots != 0:
            runs = Int32(0)
            if add_unfinished_slots(
                args["num_unfinished_slots"], request, num_slots, tid, flag
            ):
                runs = Int32(1)
                # Every finish's outputs read again, in one round.
                slot_outputs = _slot_loads(args, slot, _SLOT_OUTPUTS)
                if const_expr(slot_tiles > 0):
                    again = _load_tile_survivor_masses(
                        (
                            args["survivor_mass_ptr"],
                            args["survivor_mass_on_q_candidates_ptr"],
                        ),
                        request * slots_per_req * num_tiles,
                        slot_tiles,
                        tid,
                    )
                    _stage_tile_masses_in_lds(
                        lds, again, slot_tiles, num_bitmap_words, tid
                    )
                    is_restaged = Int32(1)
        if runs != 0:
            _chain(
                lds,
                args,
                build,
                request,
                tid,
                _request_reads(request, loads, slot_outputs, is_restaged),
                token_logits_of,
            )


def _request_reads(
    request, loads: _RequestLoads, slot_outputs, is_restaged
) -> _RequestReads:
    """What `_chain` reads of request ``request`` from its loads (``loads``:
    `_request_loads`'), ``slot_outputs`` its positions' outputs: the
    loads', or filtered, read again past a finish (`_request_chain`). The
    span is made uniform here, past every load issued."""
    position = loads.position
    span = request_span_from_words(loads.span_words, request)
    is_draft_position = [rs < span[1] for rs in position]
    is_live_position = [rs <= span[1] for rs in position]
    temperature, q_base, id_low, id_high = loads.scalars
    temperature = uniform_f32(temperature)
    return _RequestReads(
        span,
        position,
        is_draft_position,
        _slot_values(
            loads.slot_inputs + slot_outputs, is_draft_position, is_live_position
        ),
        loads.masses,
        is_restaged,
        temperature,
        exp2_scale(temperature),
        uniform(q_base),
        (uniform(id_low), uniform(id_high)),
        loads.verdict_inputs,
    )


@traced
def _chain(
    lds,
    args,
    build: ChainBuild,
    request,
    tid,
    reads: _RequestReads,
    token_logits_of,
    stamp=None,
):
    """Request ``request``'s chain (module doc) from what it reads of the
    request (``reads``: `_request_reads`'), ``tid`` the thread index
    `_request_loads` took: the verdict, the sample at the position it stops
    at (its token logits read through ``token_logits_of``, `chain_request`'s),
    and the outputs; ``stamp``: `chain_request`'s."""
    slots_per_req = build.slots_per_req
    num_q_candidates = build.num_q_candidates
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    geometry = build.geometry
    num_tiles = geometry.num_tiles
    num_bitmap_words = TILE // 32
    slot_tiles = _staged_slot_tiles(slots_per_req, num_tiles)
    lane = tid % wave_of(None)
    wave = uniform_below(tid // wave_of(None), cta_waves(wave_of(None)))
    first_draft_token, num_draft_tokens = reads.span
    position = reads.position
    is_draft_position = reads.is_draft_position
    x, argmax, px, qx, p_f_on_q_candidates, inv_z_f, row_max, floor_key = (
        reads.slot_values
    )
    masses = reads.masses
    is_restaged = reads.is_restaged
    temperature = reads.temperature
    scale = reads.scale
    q_base = reads.q_base
    verdict_inputs = reads.verdict_inputs
    survivor_mass_ptrs = (
        args["survivor_mass_ptr"],
        args["survivor_mass_on_q_candidates_ptr"],
    )
    first_slot_tile = request * slots_per_req * num_tiles
    q_ids = args["q_ids"]
    q_probs = args["q_probs"]
    p_at_q_candidates_ptr = args["p_at_q_candidates_ptr"]
    residual_on_q_candidates = [Float64(0.0) for _ in position]
    synthetic_rates = build.synthetic_rates
    is_forced = synthetic_rates is not None
    if const_expr(is_forced):
        # Forced acceptance: every request, greedy or sampled, keeps its
        # drafts while each position's accept uniform is below its rate; the
        # rest of the verify runs as it would.
        # (Its own name: the sampled branch below assigns ``accept_uniform``
        # under a dynamic if, which a value from here could not feed.)
        if const_expr(verdict_inputs is None):
            forced_uniform = _position_uniforms(
                args, ACCEPT_TEST_PURPOSE, position, reads.noise_stream_id
            )
        else:
            forced_uniform = verdict_inputs.accept_uniform
        sample_position = first_forced_rejection(
            is_draft_position,
            forced_uniform,
            position,
            num_draft_tokens,
            synthetic_rates,
        )
    else:
        sample_position = first_greedy_mismatch(
            is_draft_position, x, argmax, position, num_draft_tokens
        )
    token = slot_readlane(argmax, sample_position)
    if temperature > SAMPLER_EPS:
        # A request without a live q reads q as 0: its first draft is
        # rejected and the residual is p_f itself.
        has_q = q_base >= 0
        if const_expr(verdict_inputs is None):
            q_candidate_count = [Int32(0) for _ in position]
            if has_q:
                q_candidate_count = _candidate_counts(
                    args,
                    q_base,
                    position,
                    num_draft_tokens,
                    is_draft_position,
                    num_q_candidates,
                )
            if const_expr(is_forced):
                accept_uniform = forced_uniform
            else:
                accept_uniform = _position_uniforms(
                    args, ACCEPT_TEST_PURPOSE, position, reads.noise_stream_id
                )
            residual_uniform = _position_uniforms(
                args, RESIDUAL_SAMPLE_PURPOSE, position, reads.noise_stream_id
            )
        else:
            accept_uniform = verdict_inputs.accept_uniform
            residual_uniform = verdict_inputs.residual_uniform
            q_candidate_count = verdict_inputs.q_candidate_count
        if const_expr(not is_forced):
            sample_position = first_rejected_draft(
                is_draft_position, px, qx, accept_uniform, position, num_draft_tokens
            )
        weight = Float32(1.0)
        # Whether the block rule summed the sample position's residual
        # mass (every draft past the first); else the sample sums it.
        residual_on_q_candidates_summed = fx.Boolean(False)
        if const_expr(build.block_verification):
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
                    num_draft_tokens,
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
                is_forced,
            )
        # A scalar sample position keeps its q row's buffer resources
        # scalar: no load is wrapped in a readfirstlane loop.
        sample_position = uniform(sample_position)
        sample_uniform = slot_readlane_f64(residual_uniform, sample_position)
        if const_expr(build.block_verification):
            residual_on_q_candidates_summed = sample_position > 0
        # The sample position's q, its entries below its count.
        count = (sample_position < num_draft_tokens).select(
            slot_readlane(q_candidate_count, sample_position), Int32(0)
        )
        q_candidate_row = load_q_candidate_row(
            (q_ids, q_probs, p_at_q_candidates_ptr),
            q_base + sample_position,
            request * slots_per_req + sample_position,
            has_q & (tid * q_entries_per_thread < count),
            (tid, q_entries_per_thread, num_q_candidates),
        )
        if const_expr(build.finish is None):
            _stage_tile_masses_in_lds(lds, masses, slot_tiles, num_bitmap_words, tid)
        else:
            if is_restaged == 0:
                _stage_tile_masses_in_lds(
                    lds, masses, slot_tiles, num_bitmap_words, tid
                )
        gpu.barrier()
        if const_expr(stamp is not None):
            stamp()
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
                    lds,
                    (slot_tiles > 0, (*survivor_mass_ptrs, first_slot_tile)),
                    sample_position,
                    num_tiles,
                    lane,
                )
            )
            base = token_logits_base(
                LogitsArgs(args["logits"], args["logits_stride"]),
                verify_token_index(
                    sample_position, request, first_draft_token, num_draft_tokens
                ),
                build.fmt,
            )
            sampled_id = sample_residual_or_bonus_token(
                lds,
                weight,
                (
                    slot_readlane(p_f_on_q_candidates, sample_position),
                    uniform_f32(slot_readlane(row_max, sample_position)),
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
                    token_logits_of(base, args),
                ),
                sample_uniform,
                (tid, lane, wave, q_entries_per_thread, geometry, build.fmt),
            )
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
        anchor = verify_token_index(0, request, first_draft_token, num_draft_tokens)
        verify_outcome_rsrc = rsrc(args["verify_outcome"])
        batch_size = args["batch_size"]
        bo.buffer_store(sample_position, verify_outcome_rsrc, request)
        bo.buffer_store(
            slots_per_req - 1 - sample_position,
            verify_outcome_rsrc,
            batch_size + request,
        )
        bo.buffer_store(
            anchor + sample_position, verify_outcome_rsrc, 2 * batch_size + request
        )


def chain_request(
    lds,
    args,
    build: ChainBuild,
    request,
    token_logits_of,
    await_renorms=None,
    stamp=None,
):
    """Request ``request``'s chain (module doc) where no slot is left
    pending (``build.finish`` None), ``args`` the arguments by name
    (`REQUEST_CHAIN_ARGS`), ``lds`` a `chain_smem` allocated, its token
    logits read through ``token_logits_of(base, args)`` (a reader of
    `logits.StepTokenLogits`' methods, ``base`` the sample position's
    `logits.token_logits_base`). Its slots' renorm outputs are read with
    plain loads: past the launch boundary here; where the renorms run in the
    same launch (the mono LM head's), past ``await_renorms()``, the wait for
    them and an acquire that invalidates this CU's cache, which runs past
    the request's own reads (``_request_loads``). Optional ``stamp()`` runs
    between deciding a sampled request's verdict and drawing its token."""
    assert build.finish is None, build
    loads = _request_loads(args, build, request, None, await_renorms)
    _request_chain(lds, args, build, request, loads, token_logits_of, None, stamp)


@traced
def _run_filtered_cta(
    split,
    num_request_ctas,
    read_chain_args,
    build: ChainBuild,
    read_args,
    finish,
    helper_build: HelperBuild,
):
    """A filtered launch's CTA (module doc), its LDS ``split``. A request
    CTA first runs its requests, ``num_request_ctas`` apart
    (`layout.chain_grid`); then every CTA runs floor units
    (`renorm.pending_floor_helper_ctas.run_floor_units`) where the renorm
    queued a slot. The units return at each slot the CTA finishes; the CTA
    takes the slot off its request's count (`_request_chain`), runs the
    request's chain where the slot was its last, and goes back to the
    units. One loop runs every chain, so it is compiled once. Between two
    calls of the units the CTA holds only their state (``ticket``,
    ``take_next``) and the queue's counts (`read_queued_counts`), read where
    no load waits on them: a helper CTA's at its start, a request CTA's
    behind each request's loads (`_request_loads`), their round trip hidden
    under the chain. No unit waits on a chain and no chain on another CTA,
    so none waits on one that is not running. ``read_chain_args()``: the
    chain's arguments by name, read where it is called (`CHAIN_ARGS`);
    ``read_args`` / ``finish``: the units' reads of the launch's arguments
    by name and their slot finish (`finish_pending_slot`). Its waves run at
    `UNIT_PRIORITY`, and at `CHAIN_PRIORITY` from a chain's start to its
    end."""
    rocdl.s_setprio(UNIT_PRIORITY)
    cta = fx.block_idx.x
    request_side = split.request.peek()
    lds = helper_lds(split.helper.helper)
    request = (cta < num_request_ctas).select(cta, Int32(-1))
    has_finished_slot = Int32(0)
    queued_counts = Int32(0)
    if request < 0:
        queued_counts = read_queued_counts(read_args, helper_build)
    ticket, take_next = floor_start()
    has_units = Int32(1)
    while (request >= 0) | (has_units != 0):
        if request >= 0:
            rocdl.s_setprio(CHAIN_PRIORITY)
            args = read_chain_args()
            loads = _request_loads(args, build, request, has_finished_slot)
            queued_counts = read_queued_counts(read_args, helper_build)
            _request_chain(
                request_side.chain,
                args,
                build,
                request,
                loads,
                step_token_logits,
                (has_finished_slot, request_side.flag.ptr),
            )
            following = request + num_request_ctas
            request = (
                (has_finished_slot == 0) & (following < args["batch_size"])
            ).select(following, Int32(-1))
            # No units where the renorm queued none: the CTA leaves at once.
            has_units = ((has_units != 0) & any_queued(queued_counts)).select(
                Int32(1), Int32(0)
            )
            if (request >= 0) | (has_units != 0):
                # The request's LDS free once every wave is past it.
                gpu.barrier()
            rocdl.s_setprio(UNIT_PRIORITY)
        else:
            request, ticket, take_next, has_units = run_floor_units(
                lds,
                cta,
                num_request_ctas,
                read_args,
                finish,
                (queued_counts, ticket, take_next),
                helper_build,
            )
            has_finished_slot = Int32(1)


@functools.cache
def chain_smem(
    slots_per_req: int, num_tiles: int, num_q_candidates: int, wave_size: int
):
    """A request's chain's LDS (`chain_request`'s ``lds``) over
    ``num_tiles`` tiles, on a target of ``wave_size`` lanes."""
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    # The sampled tile's stored-id bitmap, an id a bit
    # (`residual_inverse_cdf_sampling`).
    num_bitmap_words = TILE // 32
    num_staged_mass_words = max(_staged_slot_tiles(slots_per_req, num_tiles), 1)
    num_waves = cta_waves(wave_size)

    @fx.struct
    class Smem:
        block_residual_sums: fx.Array[
            Int64,
            num_block_residual_sum_words(slots_per_req, q_entries_per_thread),
            16,
        ]
        wave_totals: fx.Array[Float64, num_waves, 16]
        wave_residual_sums: fx.Array[Int64, num_waves, 16]
        first_last: fx.Array[Int32, 2 * num_waves, 16]
        candidate_bitmap: fx.Array[Int32, num_bitmap_words, 16]
        survivor_mass: fx.Array[Float32, num_staged_mass_words, 16]
        survivor_mass_on_q_candidates: fx.Array[Float32, num_staged_mass_words, 16]

    return Smem


@functools.cache
def _build(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    block_verification: bool,
    fmt: LogitFormat,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    num_index_entry_words: int,
    synthetic_rates: tuple[float, ...] | None = None,
):
    """The chain of every request, a CTA each (filtered, the requests a
    request CTA takes, `chain_grid`), over logits of ``fmt``;
    ``filtered``, past them the helper CTAs, and every CTA, a request CTA
    past its requests, counts the pending slots' floors and finishes them
    under the renorm build of ``filtered`` .. ``num_index_entry_words``
    (`renorm_build_params`), running the chain of each request whose last
    pending slot it finished (`_run_filtered_cta`). Under forced acceptance
    ``synthetic_rates`` determines each request's accepted count."""
    finish = None
    if filtered:
        finish = renorm_build_params(
            slots_per_req,
            geometry,
            num_q_candidates,
            filtered,
            has_per_req_top_k,
            has_per_req_top_p,
            num_index_entry_words,
            fmt,
        )
    build = ChainBuild(
        slots_per_req,
        geometry,
        num_q_candidates,
        block_verification,
        fmt,
        finish,
        synthetic_rates,
    )
    Smem = chain_smem(
        slots_per_req, geometry.num_tiles, num_q_candidates, wave_of(None)
    )

    @fx.struct
    class RequestSide:
        chain: Smem
        #: The flag of a CTA's add to its request's unfinished slots
        #: (`pending_floor_queue.add_unfinished_slots`): apart from
        #: ``chain``, so the chain that may follow writes none of it.
        flag: fx.Array[Int32, 1, 16]

    @fx.struct
    class HelperSide:
        renorm: renorm_smem(geometry, wave_of(None))
        helper: helper_smem(wave_of(None))

    # A CTA runs a request's chain or a floor unit at a time, a barrier
    # between: their LDS one place.
    @fx.union
    class SplitSmem:
        request: RequestSide
        helper: HelperSide

    name = chain_speculative_sampling_symbol(
        slots_per_req,
        geometry,
        num_q_candidates,
        block_verification,
        fmt,
        filtered,
        has_per_req_top_k,
        has_per_req_top_p,
        num_index_entry_words,
        synthetic_rates,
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
        mass_above_ptr: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        num_unfinished_slots: Int64,
        coarse_claims: Int64,
        launch_tag: Int64,
        vocab_size: Int32,
        num_request_ctas: Int32,
    ):
        # Every argument by name, before any other local.
        got = locals()
        fields = kernarg_fields(python_signature(chain_speculative_sampling_kernel))
        params = {n: got[n] for n in fields}
        alloc = fx.SharedAllocator()
        if const_expr(finish is None):
            lds = alloc.allocate(Smem).peek()
            chain_request(lds, params, build, fx.block_idx.x, step_token_logits)
        else:
            split = alloc.allocate(SplitSmem)
            renorm_lds = split.helper.renorm.peek()
            # The floor units' arguments by the renorm's names, each the
            # chain's parameter of that name or of its `RENORM_NAMES` one,
            # and the chain's own (`FLOOR_UNIT_ARGS`).
            named = {
                n: params[RENORM_NAMES.get(n, n)]
                for n in (*RENORM_FINISH_ARGS, *FLOOR_UNIT_ARGS)
            }
            kernel = renorm_context(fields, params, named, finish)
            request_args = _request_args(params, build)
            chain = {
                "args": request_args,
                "arg_fields": arg_fields(fields, params, request_args),
            }
            _run_filtered_cta(
                split,
                params["num_request_ctas"],
                lambda: read_stage_args(chain, CHAIN_ARGS),
                build,
                lambda names: read_stage_args(kernel, names),
                lambda s: finish_pending_slot(
                    renorm_lds, s, kernel, finish, RATIO_VERIFY_LAUNCHES
                ),
                HelperBuild(
                    slots_per_req,
                    geometry,
                    has_per_req_top_k,
                    has_per_req_top_p,
                    fx.thread_idx.x,
                    fmt,
                    pending_record_words(finish.num_q_candidates),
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
        mass_above_ptr: Int64,
        queue: Int64,
        coarse_done: Int64,
        done: Int64,
        sync: Int64,
        num_unfinished_slots: Int64,
        coarse_claims: Int64,
        launch_tag: Int64,
        vocab_size: Int32,
        num_request_ctas: Int32,
        num_helper_ctas: Int32,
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
            mass_above_ptr,
            queue,
            coarse_done,
            done,
            sync,
            num_unfinished_slots,
            coarse_claims,
            launch_tag,
            vocab_size,
            num_request_ctas,
        ).launch(
            grid=(num_request_ctas + num_helper_ctas,), block=(THREADS,), stream=stream
        )

    if filtered:
        launch.compile_hints["waves_per_eu"] = HELPER_OCCUPANCY
    return launch


def _renormed_probs_kernel_args(renorm: RenormedProbs) -> tuple:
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
    num_helper_ctas: int | None = None,
    synthetic_rates: tuple[float, ...] | None = None,
) -> None:
    """Launch the chain over the batch's ``batch_size`` requests (module
    doc), from the renorm's ``regions`` (``build`` its build), into the
    step's output tensors; ``layout`` the logits' and ``values`` the step's
    (`ratio_verify`). Filtered, `chain_grid`'s request CTAs and its helper
    CTAs, or ``num_helper_ctas`` of them (a test's: any number past 0, no
    CTA waiting on one that is not running). ``synthetic_rates``: forced
    acceptance's conditional rate of each draft position, compiled into the
    build (`first_forced_rejection`), or None."""
    geometry = layout.geometry
    slots_per_req = build.slots_per_req
    num_q_candidates = build.num_q_candidates
    filtered = build.filters.filtered
    assert geometry.tile_size == TILE, geometry
    if synthetic_rates is not None:
        synthetic_rates = tuple(float(rate) for rate in synthetic_rates)
        assert len(synthetic_rates) == slots_per_req - 1, (
            synthetic_rates,
            slots_per_req,
        )
    if batch_size == 0:
        return
    # The finish's renorm build beyond the chain's own key: none compiled in
    # unfiltered.
    finish = (False, False, False, 0)
    if filtered:
        renorm = renorm_build_params(*renorm_key(layout, build))
        finish = (
            renorm.filtered,
            renorm.has_per_req_top_k,
            renorm.has_per_req_top_p,
            renorm.num_index_entry_words,
        )
    launch = _build(
        slots_per_req,
        geometry,
        num_q_candidates,
        block_verification,
        layout.fmt,
        *finish,
        synthetic_rates,
    )
    args = (
        *step_args(
            values,
            VerifyArg.OUTPUT_TOKEN_IDS,
            VerifyArg.VERIFY_OUTCOME,
            VerifyArg.CU_NUM_DRAFT_TOKENS,
            VerifyArg.LOGITS,
        ),
        layout.logits_stride,
        *step_args(values, VerifyArg.TEMPERATURES, VerifyArg.NOISE_STREAM_IDS),
        *(t.data_ptr() for t in _renormed_probs_kernel_args(regions.renorm)),
        *step_args(
            values,
            VerifyArg.Q_IDS,
            VerifyArg.Q_PROBS,
            VerifyArg.Q_META,
            VerifyArg.Q_ROW_BASE,
        ),
        *step_args(values, VerifyArg.VOCAB_SHARD_STRIDE, VerifyArg.STEP),
        batch_size,
        *step_args(
            values,
            VerifyArg.TOP_K_PTR,
            VerifyArg.TOP_K_VAL,
            VerifyArg.TOP_P_PTR,
            VerifyArg.TOP_P_VAL,
        ),
        regions.stats.tile_max.data_ptr(),
        regions.stats.counts.data_ptr(),
        regions.renorm.q_candidate_count.data_ptr(),
        *(t.data_ptr() for t in regions.floor),
        # The renorm launch's sync set, the requests' counts, the coarse
        # units' claims and the launch's tag: an unfiltered launch reads none.
        sync_sets(regions.floor_sync, regions.sync_set)[0],
        regions.floor_sync.num_unfinished_slots.data_ptr(),
        regions.floor_sync.coarse_claims.data_ptr(),
        *step_args(values, VerifyArg.LAUNCH_TAG),
        geometry.vocab_size,
    )
    stream = torch.cuda.current_stream()
    num_request_ctas = batch_size
    if not filtered:
        num_helper_ctas = 0
    else:
        # The build's CTAs a CU, compiled with no helpers.
        ctas_per_cu = launcher_ctas_per_cu(
            launch, (*launch_replay.plain_values(args), 0, 0, stream)
        )
        num_request_ctas, grid_helper_ctas = chain_grid(
            batch_size,
            batch_size * slots_per_req,
            geometry.num_tiles,
            ctas_per_cu,
            compute_units(layout.device),
        )
        if num_helper_ctas is None:
            num_helper_ctas = grid_helper_ctas
        assert num_helper_ctas > 0, num_helper_ctas
    launch_replay.launch(launch, *args, num_request_ctas, num_helper_ctas, stream)
