# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decode MoE prep slot-split gate.

Two workgroups a row up to SPLIT_MAX_ROWS (each owning half of the row's TOPK
slots); every longer decode batch keeps the one-workgroup build.  The split is
a build key, so the gate must be pure and stable.
"""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def prep():
    with atom_without_aiter() as load:
        yield load("atom.models.muse_moe_prep")


def test_split_gate(prep):
    assert prep.prep_split(1) == 2
    assert prep.prep_split(8) == 2
    assert prep.prep_split(24) == 2
    assert prep.prep_split(prep.SPLIT_MAX_ROWS) == 2
    assert prep.prep_split(prep.SPLIT_MAX_ROWS + 1) == 1
    assert prep.prep_split(256) == 1


def test_split_fits_the_decode_sort_block(prep):
    # the split only serves the 32-row sort-block variant
    assert prep.SPLIT_MAX_ROWS <= prep.DECODE_ROWS
    assert prep.sort_block(prep.SPLIT_MAX_ROWS) == prep.BM_SMALL
