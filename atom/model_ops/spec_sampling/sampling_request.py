# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What every FlyDSL sampling kernel reads of request req_idx: its draft tokens
(`request_span`), its top-k / top-p (`request_filter`, `is_filtered`, and
the survival rule over them, `filter_bounds` / `survives`, by
`sampling_filter`'s rules) and the exp2 scale of its temperature
(`exp2_scale`, `request_exp2_scale`). No kernel reads
``cu_num_draft_tokens`` or a raw top-k / top-p itself, tests survival
another way, nor divides by a temperature another way: a pass that writes
for a request and one that reads it read it alike."""

import math
from typing import NamedTuple

import flydsl.expr as fx
import numpy as np
from flydsl.expr.typing import Float32, Float64, Int32

from atom.model_ops.spec_sampling.sampling_filter import (
    TOP_K_DISABLED,
    any_filter_enabled,
    top_k_enabled,
    top_p_enabled,
)
from atom.mono.device.ops import ld_f32, ld_i32, uniform, uniform_f32
from atom.sampling_params import SAMPLER_EPS

#: log2(e) rounded to fp32: ``exp(x / T)`` is ``exp2(x * LOG2E_F32 / T)``.
LOG2E_F32 = float(np.float32(math.log2(math.e)))


def exp2_scale(temperature):
    """The exp2 scale of softmax(logits / ``temperature``): fp32 `LOG2E_F32`
    over the fp32 temperature, one correctly rounded division, the same bits
    in every kernel that takes it. A greedy token's (``temperature`` at most
    `SAMPLER_EPS`) divides by 1 instead, a finite scale no result reads."""
    return Float32(LOG2E_F32) / (temperature > SAMPLER_EPS).select(
        temperature, Float32(1.0)
    )


def request_exp2_scale(temperatures, req_idx):
    """Request req_idx's `exp2_scale`, its temperature read off
    ``temperatures``, wave uniform."""
    return exp2_scale(uniform_f32(ld_f32(temperatures, req_idx)))


def request_span(cu_num_draft_tokens, req_idx):
    """``(start, n)`` of request req_idx, its first draft token and its
    drafts, wave uniform. Both cu entries are read at once, the lower at
    ``req_idx - 1`` clamped to 0 (the first request's read and dropped):
    neither load waits on the other, and neither, apart or merged, reads
    below the tensor."""
    below = ld_i32(cu_num_draft_tokens, fx.max(req_idx - 1, 0))
    end = ld_i32(cu_num_draft_tokens, req_idx)
    start = (req_idx > 0).select(uniform(below), Int32(0))
    return start, uniform(end) - start


def request_filter(
    req_idx,
    top_k_ptr,
    top_k_val,
    top_p_ptr,
    top_p_val,
    has_per_req_top_k,
    has_per_req_top_p,
):
    """Request req_idx's ``(top_k, top_p)``, its own entry or the batch's one
    value (`sampling_filter.RequestFilters.kernel_args`), off as no bound: a
    top-k as `TOP_K_DISABLED`, a top-p as inf."""
    top_k = ld_i32(top_k_ptr, req_idx) if has_per_req_top_k else top_k_val
    top_p = ld_f32(top_p_ptr, req_idx) if has_per_req_top_p else top_p_val
    return (
        top_k_enabled(top_k).select(top_k, Int32(TOP_K_DISABLED)),
        top_p_enabled(top_p).select(top_p, Float32(float("inf"))),
    )


def is_filtered(temperature, top_k, top_p, vocab_size):
    """Does a request of bounds ``(top_k, top_p)`` (`request_filter`)
    filter? A greedy token never does."""
    return (temperature > SAMPLER_EPS) & any_filter_enabled(top_k, top_p, vocab_size)


class FilterBounds(NamedTuple):
    """A request's filter as `survives` reads it."""

    #: Its top-k (`request_filter`: `TOP_K_DISABLED` when off).
    top_k: object
    #: Its top-p of the token's Z in `integer_mass`'s fixed point, fp64
    #: (inf when off).
    top_p_mass: object


def filter_bounds(top_k, top_p, z, frac_bits: int):
    """`FilterBounds` of a request's ``(top_k, top_p)`` (`request_filter`)
    over a token of softmax sum ``z``, its mass of ``frac_bits`` fraction bits
    (`verify.layout.mass_frac_bits`)."""
    return FilterBounds(top_k, Float64(top_p) * Float64(z) * float(2**frac_bits))


def survives(n_above, mass_above, bounds: FilterBounds):
    """`sampling_filter`'s rule: does a key survive with ``n_above`` ids of
    fixed-point mass ``mass_above`` (Int64) strictly above it? Fewer than
    top-k of them and less than top-p of the mass."""
    return (n_above < bounds.top_k) & (Float64(mass_above) < bounds.top_p_mass)
