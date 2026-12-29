# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""I3 (DESIGN_v3 4.9) for the V4.1 mono indexer on the GPU: the walk plan the
device writes (``step_meta``) is the host plan (``mono/dsa_indexer/plan.py``).
The host-side plan tests are in tests/test_deepseek_v41_mono_index_plan.py."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_deepseek_v41_mono_index_plan import CTAS

from atom.mono.dsa_indexer import plan as ip


def device_step(rng, rows, position_max):
    """(owners, positions) of a decode step ``rows`` wide: requests of 1..9
    adjacent rows (a run past NARROW_WALK_ROWS splits) at random positions, then pad
    rows (batch id -1, position 0)."""
    owners, positions, request = [], [], 0
    while len(owners) < rows - rng.randrange(0, 4):
        length = min(rng.randrange(1, 10), rows - len(owners))
        start = rng.randrange(0, position_max)
        owners += [request] * length
        positions += range(start, start + length)
        request += 1
    pad = rows - len(owners)
    return owners + [-1] * pad, positions + [0] * pad


@pytest.mark.parametrize("position_max", [ip.TOPK, 64 * ip.CHUNK, 1 << 20])
def test_device_walk_plan_is_the_host_plan(position_max):
    """``step_meta``'s plan, the one the FP4 score stage reads, is
    ``fill_walk_plan``'s: every row, past the last task included."""
    from atom.models.deepseek_v41.mono.step_meta import KMETA, write_step_meta

    rng = random.Random(position_max)
    ratios = (1, 2)
    for rows in [1, 6, 7, 24, 47, 48] * 10:
        owners, positions = device_step(rng, rows, position_max)
        step = SimpleNamespace(
            batch_ids=torch.tensor(owners, dtype=torch.int32, device="cuda"),
            positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
            slots=torch.zeros(rows, dtype=torch.int32, device="cuda"),
            block_tables=torch.zeros(rows, 4, dtype=torch.int32, device="cuda"),
        )
        plans = {
            r: torch.full((CTAS + rows, 4), -9, dtype=torch.int32, device="cuda")
            for r in ratios
        }
        # a token-parallel step's rank plans its own rows (TP 4: rank 1's);
        # another splits its long FULL rows over TP 8 (a random rank's share)
        tok_par = rows % 4 == 0 and rng.random() < 0.5
        lo, n = (rows // 4, rows // 4) if tok_par else (0, rows)
        tp, rank = (1, 0) if tok_par else (8, rng.randrange(8))
        write_step_meta(
            step,
            SimpleNamespace(window_size=128),
            SimpleNamespace(slot_rows=256, ring_slots=134),
            torch.empty(rows, dtype=torch.int32, device="cuda"),
            torch.empty(rows, KMETA, dtype=torch.int32, device="cuda"),
            plans,
            (lo, n),
            tp,
            rank,
        )
        for ratio, plan in plans.items():
            bounds = ((np.asarray(positions) + 1) // ratio)[lo : lo + n]
            mine = np.asarray(owners, dtype=np.int32)[lo : lo + n]
            shares = ip.row_shares(bounds, mine, tp, ratio, rank)
            expected = np.full((CTAS + rows, 4), -9, dtype=np.int32)
            pieces = ip.walk_pieces(mine, walk_rows=ip.NARROW_WALK_ROWS)
            ip.fill_walk_plan(bounds, pieces, expected[:CTAS], shares[:2])
            expected[:CTAS][expected[:CTAS, 1] > 0, 0] += lo
            prefilter = ip.prefilter_step(bounds, CTAS)
            ip.fill_shares(shares, expected, lo, CTAS, prefilter)
            got = plan.cpu().numpy()[: CTAS + lo + n]
            assert got.tolist() == expected[: CTAS + lo + n].tolist(), (
                ratio,
                owners,
                positions,
                tp,
                rank,
            )
