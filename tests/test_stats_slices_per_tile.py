# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The stats launch's slices a tile (`slices_per_tile`): the share whose
launch `share_cost` holds the shortest, at V4.1's widths on an MI355X,
without a GPU; and how many bounds a batch hands over
(`active_bound_count`), the run cost it is asked at."""

import pytest
import torch

pytest.importorskip("triton")

from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.verify import (
    softmax_tile_stats_from_logits as stats,
)

SLOTS = 6
TILES = 32
NUM_COMPUTE_UNITS = 256
BOUND_COUNTS = (0, 1, 2)


def _resident(ctas_per_cu_at_one_share: int = 6):
    """CTAs held at once by share on 256 CUs: 8 a CU for the shared builds,
    ``ctas_per_cu_at_one_share`` for a wave of every run; the shares asked
    recorded."""
    asked = []

    def resident(share: int) -> int:
        asked.append(share)
        if share == 1:
            return NUM_COMPUTE_UNITS * ctas_per_cu_at_one_share
        return NUM_COMPUTE_UNITS * 8

    return resident, asked


@pytest.mark.parametrize(
    "requests, bound_count, share",
    [
        (1, 0, 4),
        (11, 0, 4),
        (11, 2, 4),
        (16, 0, 2),
        (16, 1, 4),
        (22, 0, 2),
        (22, 1, 2),
        (22, 2, 4),
        (32, 0, 1),
        (32, 1, 2),
        (32, 2, 2),
        (64, 0, 1),
        (64, 2, 2),
    ],
)
def test_share_by_width(requests, bound_count, share):
    resident, _ = _resident()
    slot_count = requests * SLOTS
    assert stats.slices_per_tile(slot_count, TILES, resident, bound_count) == share


def test_a_wave_of_every_run_held_more_at_once_takes_the_wide_end():
    """R32 unfiltered with the one-share build held 7 a CU (V4.1's h8): a
    round of it beats the shared build's one and a half."""
    resident, _ = _resident(ctas_per_cu_at_one_share=7)
    assert stats.slices_per_tile(32 * SLOTS, TILES, resident, 0) == 1


def test_a_sliver_of_a_second_round_keeps_the_widest_share():
    """A launch a CTA past one round of the widest share keeps it: the
    sliver costs less than a longer wave."""
    for bound_count in BOUND_COUNTS:
        resident, _ = _resident()
        held = NUM_COMPUTE_UNITS * 8 // TILES
        assert stats.slices_per_tile(held, TILES, resident, bound_count) == 4
        assert stats.slices_per_tile(held + 1, TILES, resident, bound_count) == 4


def test_a_bounded_wave_needs_more_rounds_to_halve():
    """Each bound a batch hands over makes a wave's runs cost more
    (`RUN_COST_BY_BOUND_COUNT`), so halving its share takes a longer tail of
    rounds: at 72 slots an unbounded launch halves, a bounded one keeps the
    widest; at R22 one bound halves, both keep the widest."""
    resident, _ = _resident()
    assert stats.slices_per_tile(72, TILES, resident, 0) == 2
    assert stats.slices_per_tile(72, TILES, resident, 1) == 4
    assert stats.slices_per_tile(22 * SLOTS, TILES, resident, 1) == 2
    assert stats.slices_per_tile(22 * SLOTS, TILES, resident, 2) == 4


def test_a_share_is_asked_only_where_it_may_win():
    """Within one round the widest share wins outright: no smaller share's
    build is asked for (and so compiled)."""
    resident, asked = _resident()
    assert stats.slices_per_tile(SLOTS, TILES, resident, 1) == 4
    assert asked == [4]


def test_a_tie_goes_to_the_fewer_rounds(monkeypatch):
    """Waves of every share alike in cost (no run cost) and every launch
    within a round: each share ties, the fewest rounds win."""
    monkeypatch.setattr(stats, "RUN_COST_BY_BOUND_COUNT", (0.0, 0.0, 0.0))
    resident, asked = _resident()
    assert stats.slices_per_tile(SLOTS, TILES, resident, 0) == 1
    assert asked == [4, 2, 1]


def test_cost_grows_with_rounds_past_the_first_only():
    for bound_count in BOUND_COUNTS:
        one = stats.share_cost(1.0, 2, bound_count)
        assert stats.share_cost(0.5, 2, bound_count) == one
        assert stats.share_cost(1.5, 2, bound_count) > one
        assert (
            stats.share_cost(1.0, 1, bound_count)
            > one
            > stats.share_cost(1.0, 4, bound_count)
        )


def test_run_cost_grows_with_the_bound_count():
    for share in (1, 2):
        costs = [stats.wave_cost(share, n) for n in BOUND_COUNTS]
        assert costs == sorted(set(costs))
    assert len({stats.wave_cost(4, n) for n in BOUND_COUNTS}) == 1


@pytest.mark.parametrize(
    "top_ks, top_ps, bound_count",
    [
        (None, None, 0),
        (-1, None, 0),
        (None, 1.0, 0),
        (50, None, 1),
        (None, 0.9, 1),
        (None, "rows", 1),
        ("rows", None, 1),
        (50, 0.9, 2),
        ("rows", "rows", 2),
    ],
)
def test_active_bound_count_of_a_batch(top_ks, top_ps, bound_count):
    """The batch's one value counts where it bounds; a per-request tensor
    counts whatever its entries hold (its rows are on the device)."""
    requests = 3
    if top_ks == "rows":
        top_ks = torch.tensor([-1, -1, -1], dtype=torch.int32)
    if top_ps == "rows":
        top_ps = torch.tensor([1.0, 1.0, 1.0])
    filters = request_filters(top_ks, top_ps, requests)
    assert stats.active_bound_count(filters) == bound_count
