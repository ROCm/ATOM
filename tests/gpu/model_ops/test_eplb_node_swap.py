# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The "node_swap" placement policy over RCCL: the four ranks of
tests/test_eplb_node_swap.py, a GPU each, their expert launches captured in CUDA
graphs that read the weights and EPLB's tables by address."""

import pytest

from tests.test_eplb_node_swap import NUM_RANKS, serve_on_ranks


@pytest.mark.multi_gpu(NUM_RANKS)
def test_experts_move_between_replays_and_no_output_changes(monkeypatch, tmp_path):
    serve_on_ranks("cuda", monkeypatch, tmp_path)
