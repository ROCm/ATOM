# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`draft_topk._topk`: the per-shard and merged top-k of the DFlash2 draft's
candidate selection, over aiter's `topk_select` with the arguments that keep each
TP rank's candidate set alike."""

import pytest
import torch

from atom.models.muse_spark import draft_topk

DEV = "cuda"
TOP_K = draft_topk.TOP_K


@pytest.mark.parametrize("rows, width", [(7, 25256), (196, 25256), (28, 128)])
def test_the_topk_is_the_k_largest_with_their_ids(rows, width):
    torch.manual_seed(0)
    x = torch.randn(rows, width, device=DEV)
    values, ids = draft_topk._topk(x, TOP_K)
    reference_values, reference_ids = torch.topk(x, TOP_K, dim=1)
    assert values.shape == ids.shape == (rows, TOP_K)
    assert torch.equal(
        torch.sort(ids.long(), dim=1).values, reference_ids.sort(1).values
    )
    assert torch.equal(values.sort(1, descending=True).values, reference_values)
    assert torch.equal(x.gather(1, ids.long()), values)


@pytest.mark.parametrize("width", [25256, 128])
def test_a_rows_candidate_set_does_not_depend_on_its_batch_position(width):
    """Equal logits at the k-th place, as bf16-rounded logits give: the set a
    row selects is the row's alone, so every TP rank holds the same candidates."""
    torch.manual_seed(1)
    num_rows = 256
    x = torch.randint(0, 6, (num_rows, width), device=DEV).float()
    x[:, :2] = 7.0
    _, ids = draft_topk._topk(x, TOP_K)
    selected = ids.long().sort(1).values
    for _ in range(8):
        _, again = draft_topk._topk(x, TOP_K)
        assert torch.equal(again.long().sort(1).values, selected)
    permutation = torch.randperm(num_rows, device=DEV)
    _, moved = draft_topk._topk(x[permutation].contiguous(), TOP_K)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(num_rows, device=DEV)
    assert torch.equal(moved.long().sort(1).values[inverse], selected)
