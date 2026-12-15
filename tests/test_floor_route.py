# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who counts a verify's pending floors (`floor_route`): no route without a
filter, the chain launch's helper CTAs with one; and that launch's request
CTAs and helpers (`chain_grid`). No GPU."""

import pytest

from atom.model_ops.spec_sampling.verify.layout import (
    FloorRoute,
    chain_grid,
    floor_route,
)


def test_an_unfiltered_verify_has_no_floor_to_count():
    assert floor_route(False) is FloorRoute.UNFILTERED


def test_a_filtered_verify_counts_by_the_chain_launchs_helpers():
    assert floor_route(True) is FloorRoute.CHAIN_HELPERS


def _served(request_ctas, batch_size):
    """How many times each request is served by the chain kernel's request
    CTAs: CTA ``c`` takes ``c``, ``c + request_ctas``, ... below
    ``batch_size``."""
    served = [0] * batch_size
    for cta in range(request_ctas):
        for req_idx in range(cta, batch_size, request_ctas):
            served[req_idx] += 1
    return served


@pytest.mark.parametrize(
    "num_compute_units, ctas_per_cu",
    [
        (1, 2),
        (8, 2),
        (80, 3),
        (256, 3),
        (304, 4),
        (256, 1),
        (2, 1),
        (3, 1),
        (7, 1),
    ],
)
@pytest.mark.parametrize("slots_per_req, num_tiles", [(1, 1), (6, 2), (6, 5), (65, 9)])
def test_a_chain_launch_of_any_batch_is_resident_at_once_and_serves_each_request_once(
    num_compute_units, ctas_per_cu, slots_per_req, num_tiles
):
    """Every wait in the launch is on a CTA of the same launch (a request
    CTA's on a helper's finish, a helper's on other helpers' coarse units),
    so it ends only if every CTA holds a place at once: the request CTAs and
    the helpers never outnumber the device's places, at any batch, from one
    request to many times the places, whether a CU holds one CTA of the
    build (gfx942's 64 KiB LDS) or several. Each request is served exactly
    once, by at least one request CTA beside at least one helper; a batch
    that fits beside the helpers' reserve (a helper a CU, at most half the
    places) keeps a request CTA a request; the helpers take at least the
    reserve (or every tile, if fewer), and none is added past the smallest
    units' count (a tile each)."""
    places = num_compute_units * ctas_per_cu
    reserve = min(num_compute_units, places // 2)
    left = places - reserve
    for batch_size in sorted({1, 2, left - 1, left, left + 1, places, 3 * places + 7}):
        if batch_size < 1:
            continue
        units = batch_size * slots_per_req * num_tiles
        request_ctas, helpers = chain_grid(
            batch_size,
            batch_size * slots_per_req,
            num_tiles,
            ctas_per_cu,
            num_compute_units,
        )
        assert request_ctas + helpers <= places, batch_size
        assert request_ctas >= 1 and helpers >= 1, batch_size
        assert _served(request_ctas, batch_size) == [1] * batch_size
        assert helpers == min(places - request_ctas, units)
        assert helpers >= min(reserve, units)
        assert request_ctas == min(batch_size, left)


def test_a_device_of_one_place_has_no_place_for_both_kinds():
    """One place cannot hold a request CTA and a helper both: such a launch
    is refused rather than launched to wait on a CTA that cannot run."""
    with pytest.raises(AssertionError):
        chain_grid(1, 1, 1, 1, 1)
