# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_VERIFY_NEXT_IDS: the verify's launch writes the token that the runner
gathers from its emitted ids otherwise, and all else as without it."""

import pytest
import torch

from atom.model_ops import verify_ids


@pytest.mark.parametrize("rates", [None, (0.9, 0.8, 0.7, 0.6, 0.5)])
@pytest.mark.parametrize("requests", [1, 2, 7, 20])
def test_the_next_ids_are_the_last_emitted(monkeypatch, requests, rates):
    width = 6
    rng = torch.Generator().manual_seed(requests)
    seen = {}
    for on in (False, True):
        monkeypatch.setenv("ATOM_VERIFY_NEXT_IDS", str(int(on)))
        verifiers = verify_ids.IdVerifiers(width, "cuda", rates, None, None)
        rng.manual_seed(requests)
        out = []
        for _ in range(8):
            picks = torch.randint(0, 9, (requests * width,), generator=rng).int()
            ids = torch.randint(0, 9, (requests * width + 1,), generator=rng).int()
            same = torch.rand(requests * width, generator=rng) < 0.7
            ids[1:] = torch.where(same, picks, ids[1:])
            got = verifiers.of(requests * width).launch(picks.cuda(), ids.cuda())
            last = got.token_ids.gather(1, got.spec_status[0].view(-1, 1).long())
            assert (got.next_ids is not None) == on
            if on:
                assert torch.equal(got.next_ids, last.view(-1))
            out += [got.token_ids.clone(), got.spec_status.clone()]
        seen[on] = out
    assert all(torch.equal(a, b) for a, b in zip(seen[False], seen[True], strict=True))
