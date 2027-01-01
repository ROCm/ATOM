# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Dense Race stages for standalone and fused verification. Each wave
handles 256-id stripes. Every width reduces the same 64 stripe records,
even when a CTA loops. One wave per slot pushes the shard result, one per
request combines ranks. No wait depends on an unscheduled CTA.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    slot_at,
    slot_lanes,
    slot_readlane,
)
from atom.model_ops.spec_sampling.verify.layout import BF16
from atom.model_ops.spec_sampling.verify.logits import logit_bits_to_f32, logit_key
from atom.model_ops.spec_sampling.verify.race_plan import (
    ACCEPT_PURPOSE,
    IDS_PER_LANE,
    IDS_PER_STRIPE,
    RACE_STRIPES,
    RACE_WORDS,
    RESIDUAL_PURPOSE,
    STRIPE_LANES,
    WAVES_PER_CTA,
    stripe_passes,
)
from atom.mono.device.hand_off import (
    ACROSS_LAUNCHES,
    WITHIN_LAUNCH,
    load_for,
)
from atom.mono.device.kernargs import read_stage_args
from atom.mono.device.ops import (
    LOG2E,
    hw_exp2,
    hw_log2,
    lane_gather,
    ld_f32,
    ld_i32,
    rsrc,
    traced,
    uniform,
    uniform_f32,
    wave_of,
    xshfl,
)
from atom.mono.device.race import philox4x32, split_word
from atom.mono.device.ranks import rank_bases
from atom.sampling_params import SAMPLER_EPS

_DECIDE_ARGS = (
    "sym",
    "step",
    "noise_stream_ids",
    "px_ptr",
    "qx_ptr",
    "draft_token_ptr",
    "inv_z_f_ptr",
    "argmax_ptr",
    "output_token_ids",
    "verify_outcome",
)


def raced(base, temperature):
    """Exactly the requests with a dense draft and non-greedy sampling."""
    return (base >= 0) & (temperature > SAMPLER_EPS)


def _stream(got, request):
    words = fx.Vector(
        bo.buffer_load(
            rsrc(got["noise_stream_ids"]), request * 2, vec_width=2, dtype=T.i32
        )
    )
    return words[0], words[1]


def _word(got, stream, purpose, position, gid):
    return philox4x32(gid, position, got["step"], Int32(purpose), *stream)[0]


def _noise(word):
    """Log2 of the exponential in race_oracle._exp1, retaining all 32 bits."""
    high, v = split_word(word)
    small = v * (1.0 + v * (0.5 + v * (1.0 / 3.0)))
    e = -hw_log2(high.select(1.0 - v, v)) * (1.0 / LOG2E)
    return hw_log2((high & (v < 0.00390625)).select(small, e))


def _next(w, px, qx):
    return (qx > 0.0).select(fx.min(w * px / qx, Float32(1.0)), Float32(0.0))


def _weights(got, first, slots_per_req, lane):
    pos = fx.min(lane, Int32(slots_per_req - 2))
    return ld_f32(got["px_ptr"], first + pos), ld_f32(got["qx_ptr"], first + pos)


@traced
def _prefix_weight(got, first, slots_per_req, pos, lane):
    weights = [
        _weights(got, first, slots_per_req, i)
        for i in slot_lanes(lane, slots_per_req - 1)
    ]
    ps, qs = zip(*weights)
    w = Float32(1.0)
    if const_expr(slots_per_req <= wave_of(None)):
        for j in range_constexpr(slots_per_req - 1):
            w = (pos > j).select(_next(w, slot_at(ps, j), slot_at(qs, j)), w)
    else:
        for j in range(Int32(0), Int32(slots_per_req - 1)):
            w = (pos > j).select(_next(w, slot_at(ps, j), slot_at(qs, j)), w)
    return Float32(w)


def _winner(k, x, other, y):
    take = (other > k) | ((other == k) & (y < x))
    return take.select(other, k), take.select(y, x)


def _merge(left, right):
    mass, k, x, f, y = left
    m, ki, xi, fi, yi = right
    k, x = _winner(k, x, ki, xi)
    f, y = _winner(f, y, fi, yi)
    return mass + m, k, x, f, y


def _reduce(record, offsets):
    mass, k, x, f, y = record
    for d in offsets:
        mass = mass + xshfl(mass, d)
        k, x = _winner(k, x, xshfl(k, d), xshfl(x, d))
        f, y = _winner(f, y, xshfl(f, d), xshfl(y, d))
    return mass, k, x, f, y


def _payload(record, lane):
    """One lane per tagged word, score then id for both races, then mass."""
    mass, k, x, f, y = record
    best = (lane == 0).select(k.bitcast(Int32), x)
    fallback = (lane == 2).select(f.bitcast(Int32), y)
    return (lane == 4).select(mass.bitcast(Int32), (lane < 2).select(best, fallback))


def _poll(mailbox, region, index):
    at = index * RACE_WORDS
    best, fallback, mass = mailbox.poll(
        [(region, at, 2), (region, at + 2, 2), (region, at + 4, 1)]
    )
    return (
        mass[0].bitcast(Float32),
        best[0].bitcast(Float32),
        best[1],
        fallback[0].bitcast(Float32),
        fallback[1],
    )


def _draft(ctx, got, q_row, params, seg, start=0, logit_shard=0, logit_shard_size=None):
    """The draft and noise are independent of the target renorm."""
    key = ctx["key"]
    if logit_shard_size is None:
        logit_shard_size = key.vocab_shard_size
    pos, stream, temp, dm, dz = params
    in_shard_off = seg * IDS_PER_STRIPE + (ctx["lane"] + start) * IDS_PER_LANE
    local_id = logit_shard * logit_shard_size + in_shard_off
    q_col = fx.min(local_id, Int32(key.vocab_shard_size - IDS_PER_LANE))
    p_col = fx.min(in_shard_off, Int32(logit_shard_size - IDS_PER_LANE))
    dl = fx.Vector(
        bo.buffer_load(rsrc(q_row), q_col, vec_width=IDS_PER_LANE, dtype=T.f32)
    )
    terms = []
    for i in range(IDS_PER_LANE):
        q = hw_exp2(((dl[i] - dm) / temp - dz) * LOG2E)
        q = (pos < key.ratio.slots_per_req - 1).select(q, Float32(0.0))
        gid = ctx["first"] + local_id + i
        terms.append((q, gid, _noise(_word(got, stream, RESIDUAL_PURPOSE, pos, gid))))
    return in_shard_off, p_col, terms


def _stripe(key, p_row, params, draft, access, logit_shard_size=None):
    if logit_shard_size is None:
        logit_shard_size = key.vocab_shard_size
    temp, w, m, inv, floor = params
    off, col, terms = draft
    lg = fx.Vector(load_for(access, rsrc(p_row), col // 2, IDS_PER_LANE // 2))
    mass = Float32(0.0)
    k, f = Float32(float("-inf")), Float32(float("-inf"))
    x, y = Int32(2147483647), Int32(2147483647)
    for i in range(IDS_PER_LANE):
        bits = (lg[i // 2] >> (16 * (i % 2))) & 65535
        logit = logit_bits_to_f32(bits, BF16)
        live = (off + i < logit_shard_size) & (logit_key(bits, BF16) >= floor)
        p = live.select(hw_exp2((logit - m) * (LOG2E / temp)) * inv, Float32(0.0))
        q, gid, noise = terms[i]
        r = fx.max(w * p - q, Float32(0.0))
        mass = mass + r
        k, x = _winner(k, x, hw_log2(r) - noise, gid)
        f, y = _winner(f, y, hw_log2(p) - noise, gid)
    return mass, k, x, f, y


@traced
def _stripe_record(ctx, got, q_row, params, stripe, p_row, target, draft):
    key = ctx["key"]
    access = ACROSS_LAUNCHES if ctx["standalone"] else WITHIN_LAUNCH
    num_logit_shards = getattr(key, "num_logit_shards", 1)
    logit_shard_size = key.vocab_shard_size // num_logit_shards
    passes = stripe_passes(logit_shard_size)
    wave = wave_of(None)
    if const_expr(num_logit_shards == 1 and passes == 1):
        record = _stripe(key, p_row, target, draft, access, logit_shard_size)
        # Preserve the wave64 addition tree. XOR 32 pairs the lane's two
        # four-id records on wave32, before the in-wave exchanges.
        if wave < STRIPE_LANES:
            high = _draft(ctx, got, q_row, params, stripe, wave, 0, logit_shard_size)
            record = _merge(
                record, _stripe(key, p_row, target, high, access, logit_shard_size)
            )
        return _reduce(record, tuple(d for d in (32, 16, 8, 4, 2, 1) if d < wave))

    # Multi-pass (e.g. TP4 32320 -> 2 passes, DEP8 contiguous 129280 -> 8 passes)
    # and/or multi-shard DP all2all target logits (e.g. DEP8 8x16160).
    mass = Float32(0.0)
    k = Float32(float("-inf"))
    x = Int32(2147483647)
    f = Float32(float("-inf"))
    y = Int32(2147483647)
    for s in range(Int32(0), Int32(num_logit_shards)):
        p_s = (
            p_row
            if const_expr(num_logit_shards == 1)
            else p_row + Int64(s) * got["logit_shard_stride_bytes"]
        )
        for sub in range(Int32(0), Int32(passes)):
            seg = stripe * passes + sub
            low = _draft(ctx, got, q_row, params, seg, 0, s, logit_shard_size)
            part = _stripe(key, p_s, target, low, access, logit_shard_size)
            if wave < STRIPE_LANES:
                high = _draft(ctx, got, q_row, params, seg, wave, s, logit_shard_size)
                part = _merge(
                    part, _stripe(key, p_s, target, high, access, logit_shard_size)
                )
            mass, k, x, f, y = _merge((mass, k, x, f, y), part)
    return _reduce((mass, k, x, f, y), tuple(d for d in (32, 16, 8, 4, 2, 1) if d < wave))


def _slot_record(ctx, src, index):
    # The slot tree first combines four adjacent stripes, then XORs 32.
    low = _poll(ctx["mailbox"], src, index)
    wave = wave_of(None)
    if wave == RACE_STRIPES:
        return _reduce(low, (2, 1, 32, 16, 8, 4))
    high = _poll(ctx["mailbox"], src, index + wave)
    pairs = _merge(_reduce(low, (2, 1)), _reduce(high, (2, 1)))
    return _reduce(pairs, (16, 8, 4))


@traced
def scan_slot(ctx, got, request, slot, base, temp, ctas_per_slot: int, p_row):
    key, buffers = ctx["key"], ctx["buffers"]
    slots_per_req = key.ratio.slots_per_req
    first = request * slots_per_req
    pos = slot - first
    lane = ctx["lane"]
    worker = (ctx["t"] % ctas_per_slot) * WAVES_PER_CTA + ctx["wave"]
    row = base + fx.min(pos, Int32(slots_per_req - 2))
    dm = uniform_f32(ld_f32(got["race_stats"], row * 2))
    dz = uniform_f32(ld_f32(got["race_stats"], row * 2 + 1))
    stream = _stream(got, request)
    q_row = got["race_logits"] + Int64(row) * (key.vocab_shard_size * 4)
    params = (pos, stream, temp, dm, dz)
    num_logit_shards = getattr(key, "num_logit_shards", 1)
    logit_shard_size = key.vocab_shard_size // num_logit_shards
    passes = stripe_passes(logit_shard_size)
    single_seg = num_logit_shards == 1 and passes == 1
    rounds = RACE_STRIPES // (ctas_per_slot * WAVES_PER_CTA)
    if const_expr(rounds == 1 and single_seg):
        early = _draft(ctx, got, q_row, params, worker, 0, 0, logit_shard_size)
    if const_expr(not ctx["standalone"]):
        ctx["await_target"](ctx, got, first, slots_per_req)
    w = Float32(1.0)
    if const_expr(key.ratio.block_verification):
        w = _prefix_weight(got, first, slots_per_req, pos, lane)
    m = uniform_f32(ld_f32(got["row_max_ptr"], slot))
    inv = uniform_f32(ld_f32(got["inv_z_f_ptr"], slot))
    floor = uniform(ld_i32(got["floor_key_ptr"], slot))
    target = (temp, w, m, inv, floor)
    dst = ctx["race_flag"](buffers, "race_part_ready", got["sym"])
    offset = ctx["offset"]
    for j in range(Int32(0), Int32(rounds)):
        stripe = worker + j * (ctas_per_slot * WAVES_PER_CTA)
        if const_expr(not single_seg):
            draft = None
        elif const_expr(rounds == 1):
            draft = early
        else:
            draft = _draft(ctx, got, q_row, params, stripe, 0, 0, logit_shard_size)
        part = _stripe_record(ctx, got, q_row, params, stripe, p_row, target, draft)
        if lane < 5:
            at = ((slot - offset) * RACE_STRIPES + stripe) * RACE_WORDS + lane
            ctx["mailbox"].put(dst, at, _payload(part, lane))


@traced
def publish_slot(ctx, kernel, slot):
    key, buffers = ctx["key"], ctx["buffers"]
    got = read_stage_args(kernel, ("sym", "peers"))
    lane = ctx["lane"]
    slot = slot - ctx["offset"]
    index = slot * RACE_STRIPES + lane
    record = _slot_record(
        ctx, ctx["race_flag"](buffers, "race_part_ready", got["sym"]), index
    )
    bases = rank_bases(got["peers"], key.tp_size)
    at = slot * key.tp_size + ctx["rank"]
    if lane < 5:
        payload = _payload(record, lane)
        for i in range_constexpr(key.tp_size):
            ctx["mailbox"].put(
                ctx["race_flag"](buffers, "race_ready", bases[i]),
                at * RACE_WORDS + lane,
                payload,
            )


def _inputs(got, build, first, lane):
    slots_per_req = build.slots_per_req
    stream = _stream(got, first // slots_per_req)
    inputs = []
    for pos in slot_lanes(lane, slots_per_req - 1):
        word = _word(got, stream, ACCEPT_PURPOSE, pos, Int32(0))
        coins = (word < 0).select(word ^ Int32(-1), word).to(Float32) * 4.6566127342e-10
        ps, qs = _weights(got, first, slots_per_req, pos)
        inputs.append((coins, ps, qs))
    return inputs


def _accept_step(build, state, stride, inputs, j):
    tau, w = state
    coins, ps, qs, rates, masses = inputs
    u = slot_at(coins, j)
    if build.synthetic_rates is not None:
        rate = slot_at(rates, j) if rates else Float32(build.synthetic_rates[j])
        keep = (tau == j) & (u < rate)
    elif build.block_verification:
        w = _next(w, slot_at(ps, j), slot_at(qs, j))
        h = w
        last = build.slots_per_req - 2
        if not isinstance(j, int) or j < last:
            mass = slot_at(masses, (j + 1) * stride)
            d = mass + 1.0 - w
            h = (d > 0.0).select(mass / d, Float32(1.0))
            if not isinstance(j, int):
                h = (j == last).select(w, h)
        keep = u <= h
    else:
        px, qx = slot_at(ps, j), slot_at(qs, j)
        keep = (tau == j) & (qx > 0.0) & (u * qx < px)
    return keep.select(Int32(j + 1), tau), w


@traced
def _accept(got, build, records, stride, inputs, standalone, lane):
    slots_per_req = build.slots_per_req
    coins, ps, qs = zip(*inputs)
    rates = []
    if const_expr(standalone and build.synthetic_rates is not None):
        rates = [
            ld_f32(got["rates"], fx.min(pos, Int32(slots_per_req - 2)))
            for pos in slot_lanes(lane, slots_per_req - 1)
        ]
    values = (coins, ps, qs, rates, [record[0] for record in records])
    tau = Int32(0)
    w = Float32(1.0)
    # Match the chain's scalar loop for rows spanning multiple lane groups.
    if const_expr(slots_per_req <= wave_of(None)):
        for j in range_constexpr(slots_per_req - 1):
            tau, w = _accept_step(build, (tau, w), stride, values, j)
    else:
        for j in range(Int32(0), Int32(slots_per_req - 1)):
            tau, w = _accept_step(build, (tau, w), stride, values, j)
    return Int32(tau)


def _rank_records(ctx, ready, first, slots_per_req, tp_size):
    lane = ctx["lane"]
    wave = wave_of(None)
    if slots_per_req * tp_size <= wave:
        pos = fx.min(lane // tp_size, Int32(slots_per_req - 1))
        index = (first + pos) * tp_size + lane % tp_size
        record = _poll(ctx["mailbox"], ready, index)
        masses = Float32(0.0)
        for i in range(tp_size):
            masses = masses + lane_gather(
                record[0].bitcast(Int32), pos * tp_size + i
            ).bitcast(Float32)
        _, k, x, f, y = _reduce(record, tuple(d for d in (4, 2, 1) if d < tp_size))
        return [(masses, k, x, f, y)], tp_size

    # One lane per position. Sum ranks in rank order in both layouts.
    records = []
    for pos in slot_lanes(lane, slots_per_req):
        index = (first + fx.min(pos, Int32(slots_per_req - 1))) * tp_size
        record = _poll(ctx["mailbox"], ready, index)
        for i in range(1, tp_size):
            record = _merge(record, _poll(ctx["mailbox"], ready, index + i))
        records.append(record)
    return records, 1


def _selected(records, chosen):
    mass, k, x, f, y = zip(*records)
    residual = slot_readlane(mass, chosen) > 0.0
    token = residual.select(slot_readlane(x, chosen), slot_readlane(y, chosen))
    best = residual.select(slot_readlane(k, chosen), slot_readlane(f, chosen))
    return token, best


@traced
def decide_request(ctx, kernel, request):
    key, buffers = ctx["key"], ctx["buffers"]
    names = _DECIDE_ARGS
    if const_expr(ctx["standalone"]):
        names = names + ("batch_size", "out_stride")
        if const_expr(key.ratio.synthetic_rates is not None):
            names = names + ("rates",)
    got = read_stage_args(kernel, names)
    slots_per_req = key.ratio.slots_per_req
    first = request * slots_per_req
    lane = ctx["lane"]
    # In the head, issue the independent draws before waiting on remote slots.
    if const_expr(not ctx["standalone"]):
        inputs = _inputs(got, key.ratio, first, lane)
    ready = ctx["race_flag"](buffers, "race_ready", got["sym"])
    records, stride = _rank_records(
        ctx, ready, first - ctx["offset"], slots_per_req, key.tp_size
    )
    if const_expr(ctx["standalone"]):
        inputs = _inputs(got, key.ratio, first, lane)
    tau = _accept(got, key.ratio, records, stride, inputs, ctx["standalone"], lane)
    token, best = _selected(records, tau * stride)
    inv = ld_f32(got["inv_z_f_ptr"], first + tau)
    argmax = ld_i32(got["argmax_ptr"], first + tau)
    token = ((inv <= 0.0) | (best == Float32(float("-inf")))).select(argmax, token)
    out_stride = got["out_stride"] if ctx["standalone"] else slots_per_req
    for pos in slot_lanes(lane, slots_per_req):
        if pos < slots_per_req:
            draft = ld_i32(
                got["draft_token_ptr"], first + fx.min(pos, Int32(slots_per_req - 2))
            )
            tail = (pos == tau).select(token, Int32(-1))
            bo.buffer_store(
                (pos < tau).select(draft, tail),
                rsrc(got["output_token_ids"]),
                request * out_stride + pos,
            )
    if lane == 0:
        status = rsrc(got["verify_outcome"])
        batch_size = key.num_tokens // slots_per_req
        anchor = first
        if const_expr(ctx["standalone"]):
            batch_size = got["batch_size"]
            anchor = ld_i32(got["verify_outcome"], 2 * batch_size + request) - ld_i32(
                got["verify_outcome"], request
            )
        bo.buffer_store(tau, status, request)
        bo.buffer_store(slots_per_req - 1 - tau, status, batch_size + request)
        bo.buffer_store(anchor + tau, status, 2 * batch_size + request)


@traced
def finish_slot(ctx, kernel, request, slot, ctas_per_slot):
    """The first CTA publishes the slot. Its second wave decides at slot zero."""
    if ctx["t"] % ctas_per_slot == 0:
        if ctx["wave"] == 0:
            publish_slot(ctx, kernel, slot)
        if (ctx["wave"] == 1) & (slot % ctx["key"].ratio.slots_per_req == 0):
            decide_request(ctx, kernel, request)
