# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`Sampler.verify_picks` on tokens the token constraints masked in place
(`TokenConstraints`): a token left with a few finite ids, or one, picks only
them, greedy as their lowest-id argmax, sampled by their softmax at the token's
temperature."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

#: Samples a sampled token is checked over.
SAMPLES = 3000
#: Chi-square critical values at p = 1e-6, by degrees of freedom.
CHI2_CRIT = {1: 23.93, 4: 33.38}


def _masked_logits(vocab_size, allowed_sets, generator):
    """bf16 logits -inf but at their allowed ids, which hold distinct logits
    within one of each other (every allowed id likely enough to count)."""
    masked = torch.full((len(allowed_sets), vocab_size), float("-inf"))
    for r, ids in enumerate(allowed_sets):
        order = torch.randperm(len(ids), generator=generator)
        masked[r, ids] = torch.linspace(-0.5, 0.5, len(ids))[order]
    return masked.to(torch.bfloat16).cuda()


@pytest.mark.parametrize("vocab_size", [4099, 129280])
def test_picks_on_masked_tokens_keep_to_the_allowed_ids(vocab_size):
    from atom.model_ops.sampler import Sampler
    from atom.sampling_params import SAMPLER_EPS

    g = torch.Generator().manual_seed(vocab_size)
    # Two requests, two drafts each: tokens 0 1 | 2 (bonus), 3 4 | 5 (bonus).
    allowed = [
        [vocab_size - 1],  # one id, the vocabulary's last
        [3, 17],
        [0, 5, 9, 4000, vocab_size - 2],
        [7],
        [1, 2],
        [11, 12, 13, 14, 15],
    ]
    logits = _masked_logits(vocab_size, allowed, g)
    target = torch.tensor([0, 1, 3, 4], dtype=torch.int64, device="cuda")
    bonus = torch.tensor([2, 5], dtype=torch.int64, device="cuda")
    cu = torch.tensor([2, 4], dtype=torch.int32, device="cuda")
    pick_order = [0, 1, 3, 4, 2, 5]  # verification tokens, then bonus tokens
    owner = [0, 0, 1, 1, 0, 1]
    sampler = Sampler()

    # Request 0 sampled, request 1 greedy.
    temps = torch.tensor([0.8, SAMPLER_EPS], device="cuda")
    counts = [dict.fromkeys(allowed[r], 0) for r in pick_order]
    for _ in range(SAMPLES):
        t_ids, b_ids = sampler.verify_picks(logits, target, bonus, cu, temps)
        for slot, pick in enumerate(torch.cat((t_ids, b_ids)).tolist()):
            assert pick in counts[slot], (slot, pick)
            counts[slot][pick] += 1

    for slot, r in enumerate(pick_order):
        x = logits[r].float().cpu()
        ids = allowed[r]
        if owner[slot] == 1:
            vals = x[ids]
            want = ids[int(torch.argmax(vals))]
            assert counts[slot][want] == SAMPLES, (slot, counts[slot])
            continue
        p = torch.softmax(x[ids] / 0.8, dim=0)
        seen = torch.tensor([counts[slot][i] for i in ids], dtype=torch.float64)
        if len(ids) == 1:
            assert seen.item() == SAMPLES
            continue
        expected = p.double() * SAMPLES
        chi2 = float(((seen - expected) ** 2 / expected).sum())
        assert chi2 < CHI2_CRIT[len(ids) - 1], (slot, chi2, seen, expected)
