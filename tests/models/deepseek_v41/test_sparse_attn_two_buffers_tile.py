# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The two-buffer draft attention's head tile follows the device's shared
memory: the 64-head tile from 100 rows on where it fits (MI355X, 160 KiB),
the 16-head tile where it does not (MI308X, 64 KiB)."""

import pytest

pytest.importorskip("triton")
from atom.model_ops import sparse_attn_two_buffers as two_buffers

D, K, BF16 = 512, 16, 2
MI308X, MI355X = 64 * 1024, 160 * 1024


def test_the_wide_tile_takes_what_triton_reports():
    assert two_buffers._tile_shared_bytes(64, D, K, BF16) == 83968


@pytest.mark.parametrize("rows", [1, 30, 99])
def test_below_the_wide_rows_every_device_takes_the_narrow_tile(rows):
    for lds in (MI308X, MI355X):
        assert two_buffers._head_tile(rows, D, K, BF16, lds) == two_buffers._NARROW


@pytest.mark.parametrize("rows", [100, 192, 384])
def test_the_wide_rows_take_the_tile_the_device_holds(rows):
    assert two_buffers._head_tile(rows, D, K, BF16, MI355X) == two_buffers._WIDE
    assert two_buffers._head_tile(rows, D, K, BF16, MI308X) == two_buffers._NARROW
