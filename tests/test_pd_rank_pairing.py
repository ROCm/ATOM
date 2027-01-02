# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which prefill TP rank serves a decode TP rank, and which it releases for nobody."""

from collections import Counter

import pytest

from atom.kv_transfer.disaggregation.port_offset import (
    decode_ranks_served,
    paired_prefill_ranks,
)


@pytest.mark.parametrize(
    "p_tp, d_tp, pairs, served",
    [
        (2, 2, [(0, []), (1, [])], [1, 1]),
        (2, 4, [(0, []), (1, []), (0, []), (1, [])], [2, 2]),
        (2, 3, [(0, []), (1, []), (0, [])], [2, 1]),
        (2, 1, [(0, [1])], [1, 1]),
        (1, 2, [(0, []), (0, [])], [2]),
        (4, 2, [(0, [2]), (1, [3])], [1, 1, 1, 1]),
        (4, 1, [(0, [1, 2, 3])], [1, 1, 1, 1]),
        (3, 2, [(0, [2]), (1, [])], [1, 1, 1]),
    ],
)
def test_every_prefill_rank_hears_from_the_ranks_it_counts(p_tp, d_tp, pairs, served):
    found = [paired_prefill_ranks(rank, p_tp, d_tp) for rank in range(d_tp)]
    assert [(serving, list(unserved)) for serving, unserved in found] == pairs
    assert [decode_ranks_served(rank, p_tp, d_tp) for rank in range(p_tp)] == served
    releases = Counter(rank for serving, rest in found for rank in (serving, *rest))
    assert [releases[rank] for rank in range(p_tp)] == served
