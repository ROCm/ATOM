# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`Sampler` armed for lossless sampling (`Sampler.keep_ties`): its samples stay
in the verify's kept set and follow p_f, a tie group at the cut kept whole.

Statistical checks use fixed seeds and tolerances several standard errors
wide, so they are deterministic on a given platform and fail only on a real
bias. The properties that hold for every coin are asserted exactly.
"""

import pytest
import torch
from spec_lossless_reference import (
    DEV,
    assert_samples_are,
    renormed_rows,
    tied_rows,
)

from atom.model_ops.sampler import Sampler


@pytest.mark.parametrize(
    "top_k, top_p", [(30, None), (None, 0.7), (100, 0.6), (1000, 0.95)]
)
def test_samplers_samples_stay_in_the_kept_set_and_follow_p_f(top_k, top_p):
    """Against `Sampler` itself (its aiter kernels, not a re-derivation), on
    tied and untied tokens: Sampler's samples follow p_f. aiter has no top-p
    mask to compare sets with, so this is the top-p check against aiter
    itself."""
    torch.manual_seed(127)
    num_tokens, n, vocab_size = 4, 40000, 4000
    logits = tied_rows(num_tokens, vocab_size, 131).repeat_interleave(n, 0)
    temps = torch.full((num_tokens * n,), 0.8, device=DEV)
    ks = None if top_k is None else torch.full((num_tokens * n,), top_k, device=DEV)
    ps = None if top_p is None else torch.full((num_tokens * n,), top_p, device=DEV)
    ks = None if ks is None else ks.to(torch.int32)
    # No row is greedy, so `any_greedy=False`, as the runner passes for such a
    # batch (`model_runner._any_greedy`): no greedy argmax over the rows, which
    # here are more than aiter's topk_select launches at once (2 * 65535).
    samples = Sampler()(logits, temps, ks, ps, any_greedy=False)
    samples = samples.long().view(num_tokens, n)
    kept, p_f = renormed_rows(
        logits[::n],
        temps[:num_tokens],
        None if ks is None else ks[:num_tokens],
        None if ps is None else ps[:num_tokens],
    )[:2]
    for token in range(num_tokens):
        assert_samples_are(samples[token], kept[token], p_f[token].float())


def test_the_bonus_sample_keeps_a_top_k_tie_group_whole_at_the_real_vocab():
    """For a scalar top-k (small k, large vocab) with a top-p, aiter's joint
    op takes a top-k-first path that keeps exactly k ids, splitting the tie
    group at the cut. The ratio verify's p_f keeps the group whole, and so
    does every sample an armed `Sampler` makes (``keep_ties``): from the
    scalar the runner hands a uniform batch, and from a per-token k."""
    torch.manual_seed(163)
    n, vocab_size = 10000, 129280
    token_logits = ((torch.randn(vocab_size, device=DEV) * 12).round() / 4).to(
        torch.bfloat16
    )
    logits = token_logits.expand(n, -1).contiguous()
    temps = torch.full((n,), 0.8, device=DEV)
    kept, p_f = renormed_rows(logits[:1], temps[:1], 50, 0.95)[:2]
    p_f = p_f.float()
    assert kept[0].sum() > 50, "the cut is not inside a tie group"
    sampler = Sampler()
    per_token = torch.full((n,), 50, dtype=torch.int32, device=DEV)
    sampler.keep_ties(per_token)
    for top_k in (50, per_token):
        samples = sampler(logits, temps, top_k, 0.95).long()
        assert_samples_are(samples, kept[0], p_f[0])
