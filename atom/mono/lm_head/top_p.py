# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A top-p token's sampling in the LM head launch (``kernel``): the token's
``helpers`` CTAs (CTA t: helper t // num_tokens of token t % num_tokens,
helper 0 the token's lead), each over its slice of the token's logits
(``top_p_logits``), first by the token's largest logits
(``top_p_candidates``), and where its top-p set reaches past them, every rank
alike, by the two-level scan (``top_p_scan``). The lead puts the token's id
into ``ids``; the pick leaves the token alone."""

import flydsl.expr as fx
from flydsl.expr import gpu

from atom.mono.device.ops import LOG2E, hw_rcp, traced, uniform_f32
from atom.mono.lm_head import top_p_candidates, top_p_scan
from atom.mono.lm_head import top_p_logits as tl


@traced
def sample_slot(ctx):
    """CTA t < num_tokens x helpers: its part of token t % num_tokens's
    sampling, where the token samples within its top-p
    (``top_p_logits.samples_top_p``)."""
    p = ctx["key"]
    r, j = ctx["t"] % p.num_tokens, ctx["t"] // p.num_tokens
    # the CTA's branch: one value for every thread
    t, top_p = (uniform_f32(v) for v in tl.row_sampling(ctx, r))
    if tl.samples_top_p(t, top_p, p.greedy_eps):
        gpu.barrier()  # the rank reduction's LDS readers past it
        cr = fx.Float32(LOG2E) * hw_rcp(t)
        span = tl.slice_span(p, j)
        decided = top_p_candidates.sample_from_candidates(ctx, r, j, cr, top_p, span)
        if ~decided:
            top_p_scan.scan_sample(ctx, r, j, cr, top_p, span)
