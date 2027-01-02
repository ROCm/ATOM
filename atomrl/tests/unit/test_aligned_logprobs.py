# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Install the alignment hook on ATOM and score through its CPU entry point."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from atomrl.engine.alignment.logprobs import _patch_score_rows, aligned_score_rows

from atom.model_engine import token_logprobs


@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("identity", [False, True])
@pytest.mark.parametrize("k", [0, 2])
def test_aligned_score_rows(shards, identity, k):
    flat = torch.tensor(
        [[2, 0, 4, 1], [1, 3, 0, 2], [3, 2, 1, 4]], dtype=torch.bfloat16
    )
    batch = SimpleNamespace(return_logprobs=[True] * 3, top_logprobs=[k] * 3)
    requests = torch.arange(3)
    rows = requests if identity else torch.tensor([2, 0, 2])
    plan = token_logprobs.LogprobRows(
        requests, rows, requests[:, None], identity=identity
    )
    ids = torch.tensor([3, 0, 2])

    # Restore the native scorer even if installation or scoring fails.
    with patch.object(token_logprobs, "_score_rows", token_logprobs._score_rows):
        _patch_score_rows(token_logprobs)
        assert token_logprobs._score_rows is aligned_score_rows
        values, candidates, ranks = token_logprobs.gather_token_logprobs(
            flat.view(3, shards, -1), ids, batch, rows=plan
        )

    expected = flat[rows].float().log_softmax(-1)
    sampled = expected.gather(1, ids[:, None])
    top, top_ids = expected.topk(k)
    torch.testing.assert_close(
        values[:, 0], torch.cat([sampled, top], dim=1), atol=0, rtol=0
    )
    torch.testing.assert_close(candidates[:, 0], top_ids.int())
    torch.testing.assert_close(ranks[:, 0], (expected > sampled).sum(1).int() + 1)
