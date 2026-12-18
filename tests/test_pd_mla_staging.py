# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Staged MLA sends to a DCP consumer: the plan covers exactly the token runs.

The producer's per-token path (one RDMA descriptor per 576-byte MLA token) is
the reference. The staged path gathers a DCP rank's tokens into destination
page order and sends one descriptor per run of adjacent destination pages.
Here the plan alone is checked against the per-token runs; driving the
Mooncake connector (it imports aiter), byte for byte, is
tests/compile_only/test_pd_mla_staging.py; the GPU gather,
tests/gpu/test_pd_mla_staging.py.
"""

import numpy as np
import pytest
from pd_mla_helpers import BLOCK_SIZE, _expand, _token_plan

from atom.kv_transfer.disaggregation.sharded_transfer import (
    build_dcp_shard_plan,
    pack_slots,
)

# ---------------------------------------------------------------------------
# pure planning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("interleave", [1, 2, 4])
@pytest.mark.parametrize("num_src", [1, 5, 13, 16])
def test_direct_descriptors_cover_exactly_the_token_runs(dcp_size, interleave, num_src):
    rng = np.random.default_rng(num_src)
    src_ids = rng.permutation(64)[:num_src]
    dst_pages = -(-num_src // dcp_size)
    dst_ids = rng.permutation(40)[:dst_pages]
    for rank in range(dcp_size):
        sharded = build_dcp_shard_plan(
            src_ids,
            block_size=BLOCK_SIZE,
            dcp_size=dcp_size,
            dcp_rank=rank,
            interleave_size=interleave,
        )
        run_src, run_dst, run_len = sharded.token_runs(dst_ids)
        plan = _token_plan(
            src_ids, dst_ids, dcp_size=dcp_size, dcp_rank=rank, interleave=interleave
        )
        # One slot holding every row from staging 0; 4-byte tokens to units.
        (items,) = plan.pack(1 << 40)
        st_src, st_dst, st_len = (
            np.array(part) // 4
            for part in plan.direct_descriptors(items, 0, lambda _: 1 << 40)
        )
        np.testing.assert_array_equal(
            _expand(st_dst, st_len), _expand(run_dst, run_len)
        )
        # Staged row k carries the source token the per-token run did.
        staged_rows = _expand(st_src, st_len)
        np.testing.assert_array_equal(
            plan.source_units[staged_rows], _expand(run_src, run_len)
        )


def test_pack_slots_fills_and_splits_regions():
    slots = pack_slots([10, 10, 20], num_units=5, slot_bytes=60, align=1)
    assert slots == [
        [(0, 0, 5, 0), (1, 0, 1, 50)],
        [(1, 1, 5, 0), (2, 0, 1, 40)],
        [(2, 1, 4, 0)],
        [(2, 4, 5, 0)],
    ]
    covered = {}
    for slot in slots:
        used = 0
        for region, start, stop, offset in slot:
            assert offset == used
            used += (stop - start) * [10, 10, 20][region]
            covered.setdefault(region, []).extend(range(start, stop))
        assert used <= 60
    assert covered == {r: list(range(5)) for r in range(3)}
    # Items from several regions share one slot when they fit.
    assert pack_slots([10, 10], 2, 40, 1) == [[(0, 0, 2, 0), (1, 0, 2, 20)]]
    with pytest.raises(ValueError, match="cannot hold"):
        pack_slots([100], 1, 50, 1)
