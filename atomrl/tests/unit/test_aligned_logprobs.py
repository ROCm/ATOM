# SPDX-License-Identifier: MIT
# Copyright (C) 2026 ATOM Project Contributors

"""The alignment scorer runs on CPU without loading the rollout GPU stack."""

import pytest
import torch
from atomrl.engine.alignment.logprobs import aligned_score_rows


@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("identity", [False, True])
@pytest.mark.parametrize("k", [0, 2])
def test_aligned_score_rows(shards, identity, k):
    flat = torch.tensor(
        [[2, 0, 4, 1], [1, 3, 0, 2], [3, 2, 1, 4]], dtype=torch.bfloat16
    )
    rows = None if identity else torch.tensor([2, 0, 2])
    ids = torch.tensor([3, 0, 2])
    values, candidates, ranks = aligned_score_rows(
        flat.view(3, shards, -1), rows, ids, k
    )

    selected = flat if identity else flat[rows]
    expected = selected.float().log_softmax(-1)
    sampled = expected.gather(1, ids[:, None])
    top, top_ids = expected.topk(k)
    torch.testing.assert_close(values, torch.cat([sampled, top], dim=1), atol=0, rtol=0)
    torch.testing.assert_close(candidates, top_ids.int())
    torch.testing.assert_close(ranks, (expected > sampled).sum(1).int() + 1)
