# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_VERIFY_NEXT_IDS: the verify's launch writes the token that the runner
gathers from its emitted ids otherwise, and all else as without it."""

import pytest
import torch

from atom.model_ops.verify_ids import IdVerifiers

WIDTH = 6  # five drafts and the bonus


@pytest.mark.parametrize("rates", [None, (0.9, 0.8, 0.7, 0.6, 0.5)])
def test_the_next_ids_are_the_last_emitted(monkeypatch, rates):
    made = []
    for switch in ("0", "1"):
        monkeypatch.setenv("ATOM_VERIFY_NEXT_IDS", switch)
        made.append(IdVerifiers(WIDTH, "cuda", rates, None, None))
        made[-1].prepare(20 * WIDTH)
    rng = torch.Generator().manual_seed(0)
    for requests in (1, 2, 7, 20) * 4:
        rows = requests * WIDTH
        picks, other = torch.randint(0, 9, (2, rows), generator=rng).int().cuda()
        right = (torch.rand(rows, generator=rng) < 0.7).cuda()
        # a row verifies the input after it
        inputs = torch.cat((other[:1], torch.where(right, picks, other)))
        off, on = (verifiers.of(rows).launch(picks, inputs) for verifiers in made)
        assert torch.equal(on.token_ids, off.token_ids)
        assert torch.equal(on.spec_status, off.spec_status)
        assert off.next_ids is None
        last = on.token_ids.gather(1, on.spec_status[0].view(-1, 1).long())
        assert torch.equal(on.next_ids, last.view(-1))
