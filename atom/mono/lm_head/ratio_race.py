# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Head-specific synchronization for the shared dense Race stages."""

import flydsl.expr as fx
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.verify import race_stages as race
from atom.model_ops.spec_sampling.verify.race_plan import WAVES_PER_CTA
from atom.model_ops.spec_sampling.verify.renorm.q_candidates import load_q_row_base
from atom.mono.device.kernargs import read_stage_args
from atom.mono.device.ops import ld_f32, traced, uniform, uniform_f32
from atom.mono.lm_head.ratio_hand_offs import await_flags, flag, plain_copy
from atom.mono.lm_head.ratio_plan import LOGIT_FORMAT

_PASS_ARGS = (
    "sym",
    "temperatures",
    "race_row_base",
    "race_logits",
    "race_stats",
    "noise_stream_ids",
    "step",
    "px_ptr",
    "qx_ptr",
    "row_max_ptr",
    "inv_z_f_ptr",
    "floor_key_ptr",
)


def _await_target(ctx, got, first, slots_per_req):
    await_renorms(ctx, got["sym"], first, slots_per_req)


def await_renorms(ctx, sym, first, slots_per_req):
    lane = ctx["lane"]
    await_flags(
        ctx["mailbox"],
        flag(ctx["buffers"], "renormed", sym),
        first + fx.min(lane, Int32(slots_per_req - 1)),
        lane < slots_per_req,
    )
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")


def race_context(ctx):
    return {
        "key": ctx["key"],
        "lane": ctx["lane"],
        "wave": ctx["wave"],
        "t": ctx["t"],
        "first": ctx["first"],
        "rank": ctx["rank"],
        "mailbox": ctx["mailbox"],
        "buffers": ctx["buffers"],
        "standalone": False,
        "race_flag": flag,
        "await_target": _await_target,
        "offset": 0,
    }


def scan_slot(ctx, got, request, slot, base, temp, ctas_per_slot):
    p_row = plain_copy(ctx["buffers"], "lg", got["sym"]) + Int64(
        slot * (ctx["key"].vocab_shard_size * LOGIT_FORMAT.bytes)
    )
    race.scan_slot(
        race_context(ctx),
        got,
        request,
        slot,
        base,
        temp,
        ctas_per_slot,
        p_row,
    )


@traced
def dense_verdict(ctx, kernel, ctas_per_slot: int):
    """The first four waves remain live after both hand-over and renorm."""
    key = ctx["key"]
    if (ctx["t"] < key.num_tokens * ctas_per_slot) & (ctx["wave"] < WAVES_PER_CTA):
        slot = ctx["t"] // ctas_per_slot
        request = slot // key.ratio.slots_per_req
        got = read_stage_args(kernel, _PASS_ARGS)
        base = uniform(load_q_row_base(got["race_row_base"], request))
        temp = uniform_f32(ld_f32(got["temperatures"], request))
        if race.raced(base, temp):
            scan_slot(ctx, got, request, slot, base, temp, ctas_per_slot)
            race.finish_slot(race_context(ctx), kernel, request, slot, ctas_per_slot)
