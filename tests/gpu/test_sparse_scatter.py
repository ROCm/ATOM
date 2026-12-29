# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused TP routing and writes, including packed offsets and wrapping int16."""

import pytest
import torch

from atom.rollout.sparse_loader import Shard
from atom.rollout.sparse_scatter import scatter


@pytest.mark.parametrize("additive", [True, False])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("rank", range(4))
def test_fused_tp_scatter(dim, rank, additive):
    rows, cols = 64, 128
    n = rows * cols
    start = 17
    dest = torch.full((n // 4 + 2 * start,), 32767, dtype=torch.int16, device="cuda")
    expected = dest.clone()
    full = torch.full((n,), 32767, dtype=torch.int16, device="cuda")
    positions = torch.arange(1, n, 7, device="cuda")
    values = torch.arange(1, positions.numel() + 1, device="cuda").short()
    full[positions] = full[positions] + values if additive else values
    expected[start:-start] = full.view(rows, cols).chunk(4, dim)[rank].reshape(-1)
    stride = cols if dim else n
    width = stride // 4
    shard = Shard("packed", "v", dest.data_ptr(), stride, rank * width, width, start)
    scatter(dest, positions, values, shard, additive)
    assert torch.equal(dest, expected)
