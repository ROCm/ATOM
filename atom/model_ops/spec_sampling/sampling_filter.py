# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A batch's top-k / top-p as the ratio verify's kernels read them.

The ratio verify serves a filtered request `Sampler`'s p_f. aiter's rule: id t
survives iff fewer than top_k ids score strictly above it and their p sums to
less than top_p, both over the unfiltered p; a tie group survives or falls
whole. So the survivors are every id at or above one logit, the token's floor,
which the renorm finds from the tile statistics' key counts
(`top_k_top_p_renorm_from_tile_stats`, the survival test
`sampling_request.survives`) or, for a
floor below them, from two counts of all the token's keys
(`floor_bin_counts`). It agrees with aiter to fp32 rounding, not
bit for bit: it ranks by logit, aiter by fp32 p, which can tie logits under one
fp32 ulp of ``max - logit / T`` apart (about ``exp(-max)`` of mass each), and
top-p compares a sum to top_p. `Sampler.keep_top_k_ties` keeps the bonus
sample's tie groups whole too.

A top-k of 0 or below is off, and so is a top-p of 1 or above, as
`SamplingParams` has it; aiter's ``mass above < 1`` may also drop a tail whose
mass above rounds to 1 (around 1e-6 of mass), which no sum in another order
would reproduce. A greedy token never filters: it is exact match.
"""

from typing import NamedTuple

import torch

#: The bound an off top-k reads as: none.
TOP_K_DISABLED = 2**31 - 1


def top_k_enabled(top_k):
    """Does ``top_k`` bound? 0 and below are off, as `SamplingParams` has
    them. With `top_p_enabled` and `any_filter_enabled` the one reading of a
    request's filters: plain operators, so the host and every FlyDSL kernel
    (`sampling_request`) call these same functions."""
    return top_k > 0


def top_p_enabled(top_p):
    """Does ``top_p`` bound? 1 and above are off."""
    return top_p < 1.0


def any_filter_enabled(top_k, top_p, vocab_size):
    """Does a request filter? Over its bounds as read (an off top-k
    `TOP_K_DISABLED`, an off top-p inf): a top-k below the vocab or a top-p
    below 1."""
    return (top_k < vocab_size) | top_p_enabled(top_p)


class RequestFilters(NamedTuple):
    """A batch's ``(top_ks, top_ps)`` as the filter kernels read them."""

    #: ``(top_k_ptr, top_k_val, top_p_ptr, top_p_val)``, as the kernels take
    #: them: each request's own entry, or the batch's one value.
    kernel_args: tuple
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    #: Does the batch hand over any filter at all?
    filtered: bool


def request_filters(
    top_ks: int | torch.Tensor | None,
    top_ps: float | torch.Tensor | None,
    batch_size: int,
) -> RequestFilters:
    """How a batch filters. ``top_ks``/``top_ps`` are what `Sampler` is
    given: None (no filters), one value for the batch, or one per
    request, a top-k of -1 meaning none."""
    has_per_req_top_k = isinstance(top_ks, torch.Tensor)
    has_per_req_top_p = isinstance(top_ps, torch.Tensor)
    for name, per_req_values in (("top_ks", top_ks), ("top_ps", top_ps)):
        assert not isinstance(per_req_values, torch.Tensor) or per_req_values.shape == (
            batch_size,
        ), f"{name} is per request: {tuple(per_req_values.shape)} for {batch_size}"
    request_filter = (
        top_ks.to(torch.int32).contiguous() if has_per_req_top_k else None,
        0 if has_per_req_top_k or top_ks is None else int(top_ks),
        top_ps.to(torch.float32).contiguous() if has_per_req_top_p else None,
        # Above 1 is no top-p.
        2.0 if has_per_req_top_p or top_ps is None else float(top_ps),
    )
    return RequestFilters(
        request_filter,
        has_per_req_top_k,
        has_per_req_top_p,
        filtered=top_ks is not None or top_ps is not None,
    )
