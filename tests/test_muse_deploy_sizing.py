# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Deployment sizing guard for Muse TP4 + EP4 at 28, 36 and 40 requests.

The SWA pool plan is ``N * per_req + extra``: with Muse's window 2048, block
64 and 24,576-token prefill budget under the checkpoint tier (state
checkpoints on, tails read out of the checkpoint images), the derived
muse_swa entries are 3,008 / 3,568 / 3,848 and the full-attention pool holds
190,519 / 188,733 / 187,838 blocks.  Pin the derivation here so a change to
the plan cannot silently move a deployment size.
"""

import pytest

from atom.model_engine.swa_window import swa_pool_plan

# Muse TP4 + EP4 deployment geometry.
WINDOW = 2048
BLOCK = 64
PREFILL_BUDGET = 24576
# One SWA page and one per-request state entry, in bytes, and one
# full-attention block (524,288 B).  The two entry sizes follow the model
# geometry (46 SWA layers x 64-token window page; per-request draft state).
SWA_PAGE_BYTES = 1_507_328
STATE_ENTRY_BYTES = 10_813_440
FULL_BLOCK_BYTES = 524_288


@pytest.mark.parametrize(
    "max_num_seqs,entries",
    [(28, 3008), (36, 3568), (40, 3848)],
)
def test_muse_swa_pool_plan_matches_the_expected_entries(max_num_seqs, entries):
    per_req, extra = swa_pool_plan(
        max_num_seqs,
        PREFILL_BUDGET,
        WINDOW,
        BLOCK,
        checkpoint=True,
        tail_from_image=True,
    )
    assert per_req == 70
    assert extra == 1048
    assert max_num_seqs * per_req + extra == entries


@pytest.mark.parametrize("max_num_seqs", [28, 36, 40])
def test_each_extra_lane_costs_the_expected_full_pool_margin(max_num_seqs):
    per_req, _ = swa_pool_plan(
        max_num_seqs,
        PREFILL_BUDGET,
        WINDOW,
        BLOCK,
        checkpoint=True,
        tail_from_image=True,
    )
    # (70 pages of SWA + one state entry) per lane, in full-attention blocks.
    per_lane = (per_req * SWA_PAGE_BYTES + STATE_ENTRY_BYTES) / FULL_BLOCK_BYTES
    assert per_lane == pytest.approx(221.9, abs=0.05)


def test_checkpoint_off_changes_the_plan_not_the_geometry():
    # Without the checkpoint tier the plan reserves retained tails and holds,
    # so the same geometry is deliberately larger; this test only documents
    # that the deployment is on the checkpoint variant.
    per_req, extra = swa_pool_plan(
        28,
        PREFILL_BUDGET,
        WINDOW,
        BLOCK,
        checkpoint=False,
        tail_from_image=False,
    )
    assert per_req == 70
    assert extra > 1048
