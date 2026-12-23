# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`flat_token_positions`: one draft position per token for any target runner.

An MRoPE target (Qwen3.8) publishes a [3, N] plane stack. Flattening it gave 3N
rows, which overran the draft's context buffers once a prefill batch passed a
third of ``max_num_batched_tokens`` (a 37,908-row write into a 32,768-row buffer
for a 12,636-token prefill).
"""

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def flat_token_positions():
    with atom_without_aiter() as load:
        yield load("atom.spec_decode.dspark_proposer").flat_token_positions


def test_flat_positions_pass_through(flat_token_positions):
    pos = torch.arange(7)
    assert torch.equal(flat_token_positions(pos), pos)


def test_a_retained_batch_dimension_is_flattened(flat_token_positions):
    pos = torch.arange(7).view(1, 7)
    assert torch.equal(flat_token_positions(pos), torch.arange(7))


def test_mrope_planes_give_one_row_per_token(flat_token_positions):
    n = 12636
    pos = torch.arange(n).expand(3, n).contiguous()
    out = flat_token_positions(pos)
    assert out.shape == (n,)
    assert torch.equal(out, torch.arange(n))
