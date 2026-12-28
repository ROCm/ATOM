# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Byte-exact PP/TP1 -> TP PAGE landing on a GPU harness: the strided gather and
the landing scatter run as kernels. The CPU harness and the checks themselves are
tests/test_mha_landing.py."""

import pytest
from test_mha_landing import (
    check_a_slot_one_destination_page_wide_stages_every_page,
    check_chunks_use_receive_global_page_offsets_and_sequences,
)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("cached", [0, 1])
def test_chunks_use_receive_global_page_offsets_and_sequences(rank, cached):
    check_chunks_use_receive_global_page_offsets_and_sequences(rank, cached, "cuda")


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("chunks", [False, True])
def test_a_slot_one_destination_page_wide_stages_every_page(rank, chunks):
    check_a_slot_one_destination_page_wide_stages_every_page(rank, chunks, "cuda")
