# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Target sampling law and ragged prefix selection for speculative decoding."""

import pytest
import torch
from spec_lossless_reference import STORE_NUM_Q_CANDIDATES

from atom.model_ops.rejection_sampler import rejection_sample
from atom.model_ops.sampler import Sampler
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    ratio_verify,
    ratio_verify_scratch,
)

ANCHOR = 7  # never a target below: a draft read from an anchor's slot is rejected


def verify_stream(draft_ids, num_draft_tokens):
    """The step's input ids for requests of ``num_draft_tokens`` drafts each --
    an anchor, then the request's drafts -- and the logits index verifying each
    draft (the token before it)."""
    ids, logits_indices, d = [], [], 0
    for num_drafts in num_draft_tokens:
        start = len(ids)
        ids.append(ANCHOR)
        ids.extend(draft_ids[d : d + num_drafts])
        logits_indices.extend(range(start, start + num_drafts))
        d += num_drafts
    return (
        torch.tensor(ids, device="cuda", dtype=torch.int32),
        torch.tensor(logits_indices, device="cuda", dtype=torch.int64),
    )


def bonus_rows(num_draft_tokens):
    """Each request's last token in `verify_stream`'s layout: anchor + drafts."""
    ends = (
        torch.tensor(num_draft_tokens, device="cuda", dtype=torch.int64)
        .add(1)
        .cumsum(0)
    )
    return ends - 1


def sample_ids(probabilities, num_tokens):
    """``num_tokens`` ids sampled from the two-token distribution
    ``probabilities``."""
    return (torch.rand(num_tokens, device="cuda") >= probabilities[0]).to(torch.int32)


def two_token_ratio(q, drafts, num_spec_steps, noise_stream_ids=None):
    """The ratio verify's inputs for ``q``: one stored row per draft, both
    ids, the drafted one at xslot, in the verify's narrowest store
    (`STORE_NUM_Q_CANDIDATES`, the slots past the two unread); q rows flat,
    request ``req_idx``'s starting at ``req_idx * num_spec_steps``;
    temperature 1, no filters. Every request its own noise stream (its index)
    unless ``noise_stream_ids`` says otherwise: the verify's uniforms are
    counted by stream and position, never by batch index, so requests
    sharing a step and a stream share their coins, and only distinct streams
    make the batch independent samples of the rule."""
    num_tokens = drafts.numel()
    batch_size = num_tokens // num_spec_steps
    store = SparseQStore.allocate(num_tokens, STORE_NUM_Q_CANDIDATES[0], "cuda")
    store.ids[:, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    store.probs[:, :2] = q
    store.meta.copy_(torch.stack((torch.full_like(drafts, 2), drafts), 1))
    return RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.arange(batch_size, device="cuda", dtype=torch.int32)
        * num_spec_steps,
        step=0,
        noise_stream_ids=(
            torch.arange(batch_size, device="cuda", dtype=torch.int64)
            if noise_stream_ids is None
            else noise_stream_ids
        ),
        temperatures=torch.ones(batch_size, device="cuda"),
        top_ks=None,
        top_ps=None,
        scratch=ratio_verify_scratch(
            batch_size, num_spec_steps, STORE_NUM_Q_CANDIDATES[0], "cuda"
        ),
    )


def two_token_ratio_accepted(
    probabilities, q, drafts, num_spec_steps, noise_stream_ids=None
):
    """Each request's accepted drafts by `ratio_verify`: requests of
    ``num_spec_steps`` drafts each in `verify_stream`'s layout drafting
    ``drafts`` from ``q``, every step token's logits (bf16, the verify's
    logits dtype) scoring ``probabilities`` over ids 0 and 1 of a vocab as
    wide as the store, every other id at -inf."""
    num_tokens = drafts.numel()
    batch_size = num_tokens // num_spec_steps
    ids, _ = verify_stream(drafts.tolist(), [num_spec_steps] * batch_size)
    cu = torch.arange(
        num_spec_steps,
        num_tokens + 1,
        num_spec_steps,
        device="cuda",
        dtype=torch.int32,
    )
    # one vocab shard: (num_tokens, num_vocab_shards, vocab_shard_size)
    logits = torch.full(
        (ids.numel(), 1, STORE_NUM_Q_CANDIDATES[0]),
        -torch.inf,
        device="cuda",
        dtype=torch.bfloat16,
    )
    logits[:, 0, :2] = probabilities.log()
    output = torch.empty(
        (batch_size, num_spec_steps + 1), dtype=torch.int32, device="cuda"
    )
    verify_outcome = torch.empty((3, batch_size), dtype=torch.int32, device="cuda")
    ratio_verify(
        output,
        verify_outcome,
        cu,
        ids,
        logits,
        two_token_ratio(q, drafts, num_spec_steps, noise_stream_ids),
        num_spec_steps,
    )
    return verify_outcome[0]


def two_token_batch(probabilities, drafts, num_spec_steps):
    """`rejection_sample` arguments for requests of ``num_spec_steps`` drafts
    each whose every verification token's logits score ``probabilities``,
    drafting ``drafts``.

    ``target_logits`` is raw LOGITS here -- `rejection_sample` builds
    `p = softmax(logits / T)` itself, because ATOM's unfiltered verify sample
    goes through a fused sampler that never forms probabilities to borrow.
    """
    num_tokens = drafts.numel()
    batch_size = num_tokens // num_spec_steps
    ids, logits_indices = verify_stream(drafts.tolist(), [num_spec_steps] * batch_size)
    return {
        "input_ids": ids,
        "target_logits_indices": logits_indices,
        "num_spec_steps": num_spec_steps,
        "cu_num_draft_tokens": torch.arange(
            num_spec_steps,
            num_tokens + 1,
            num_spec_steps,
            device="cuda",
            dtype=torch.int32,
        ),
        "target_logits": probabilities.log().expand(num_tokens, -1).contiguous(),
        "bonus_token_ids": torch.zeros(batch_size, device="cuda", dtype=torch.int32),
        "bonus_logits_indices": bonus_rows([num_spec_steps] * batch_size),
    }


def test_verification_parameters_follow_ragged_request_rows(monkeypatch):
    observed = {}

    def capture(self, logits, temperatures, top_ks, top_ps, **kwargs):
        observed.update(
            temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, **kwargs
        )
        return torch.zeros(logits.shape[0], dtype=torch.int32)

    monkeypatch.setattr(Sampler, "forward", capture)
    Sampler().sample_verification_tokens(
        torch.zeros(5, 8),
        torch.tensor([0, 2, 2, 5]),
        torch.tensor([0.5, 1.0, 1.5, 2.0]),
        torch.tensor([3]),
        torch.tensor([0.6, 0.7, 0.8, 0.9]),
    )
    assert observed["temperatures"].tolist() == [1, 1, 2, 2, 2]
    torch.testing.assert_close(
        observed["top_ps"], torch.tensor([0.7, 0.7, 0.9, 0.9, 0.9])
    )
    assert observed["top_ks"].tolist() == [3]
    assert observed["needs_independent_noise"] and not observed["all_greedy"]


def test_no_draft_rows_need_no_sampling(monkeypatch):
    monkeypatch.setattr(Sampler, "forward", lambda *a, **k: pytest.fail("empty sample"))
    sampled = Sampler().sample_verification_tokens(
        torch.empty(0, 8), torch.zeros(3, dtype=torch.int32), torch.ones(3), None, None
    )
    assert sampled.shape == (0,) and sampled.dtype == torch.int32


def test_single_request_temperature_expands_to_each_verification_row(monkeypatch):
    def capture(self, logits, temperatures, *args, **kwargs):
        assert temperatures.tolist() == [0.5] * 5
        return torch.zeros(5, dtype=torch.int32)

    monkeypatch.setattr(Sampler, "forward", capture)
    Sampler().sample_verification_tokens(
        torch.zeros(5, 8), torch.tensor([5]), torch.tensor([0.5]), None, None
    )


def test_stochastic_verification_preserves_conditional_target_distribution():
    torch.manual_seed(9348)
    n = 30000
    probabilities = torch.tensor(
        [[0.65, 0.25, 0.10], [0.20, 0.50, 0.30], [0.35, 0.05, 0.60]], device="cuda"
    )
    # The pinned AITER sampler launches 1024 four-element lanes; exercise its
    # supported vector layout while keeping only three tokens probabilistic.
    log_probs = torch.nn.functional.pad(probabilities.log(), (0, 4093), value=-1000)
    target_logits = log_probs[:2].repeat(n, 1).contiguous()
    cu = torch.arange(2, n * 2 + 1, 2, device="cuda", dtype=torch.int32)
    sampler = Sampler()
    temperatures = torch.ones(n, device="cuda")
    targets = sampler.sample_verification_tokens(
        target_logits, cu, temperatures, None, None
    )
    bonus = sampler(
        log_probs[2].expand(n, -1).contiguous(),
        temperatures,
        needs_independent_noise=True,
    )
    output, (accepted, _, _) = rejection_sample(
        *verify_stream([0] * (n * 2), [2] * n),
        2,
        cu,
        target_logits,
        bonus,
        bonus_rows([2] * n),
        target_token_ids=targets,
    )
    # A draft of [0, 0] exposes position j only when the preceding target samples
    # were zero. Each exposed row must retain its conditional target law.
    for j in range(3):
        visible = (output[:, :j] == 0).all(-1)
        values = output[visible, j].long()
        assert (values >= 0).all()
        measured = torch.bincount(values, minlength=3).float() / values.numel()
        torch.testing.assert_close(measured, probabilities[j], rtol=0, atol=0.025)
    expected_accepts = torch.where(
        output[:, 0] != 0, 0, torch.where(output[:, 1] != 0, 1, 2)
    )
    assert torch.equal(accepted, expected_accepts)


@pytest.mark.parametrize("top_k,top_p", [(2, 1.0), (-1, 0.8)])
def test_stochastic_verification_applies_target_filters(top_k, top_p):
    torch.manual_seed(3982)
    n = 20000
    probabilities = torch.tensor([0.5, 0.3, 0.15, 0.05], device="cuda")
    logits = probabilities.log().expand(n, -1).contiguous()
    ids = Sampler().sample_verification_tokens(
        logits,
        torch.arange(1, n + 1, device="cuda", dtype=torch.int32),
        torch.ones(n, device="cuda"),
        torch.tensor([top_k], device="cuda", dtype=torch.int32) if top_k > 0 else None,
        torch.tensor([top_p], device="cuda") if top_p < 1 else None,
    )
    # Both configurations retain the first two probabilities, renormalized.
    measured = torch.bincount(ids.long(), minlength=4).float() / n
    torch.testing.assert_close(
        measured, torch.tensor([0.625, 0.375, 0, 0], device="cuda"), rtol=0, atol=0.015
    )


@pytest.mark.parametrize("stochastic", [False, True])
def test_target_prefixes_cover_every_ragged_acceptance_length(stochastic):
    num_draft_tokens, accepts = [], []
    for num_drafts in range(6):
        for accepted in range(num_drafts + 1):
            num_draft_tokens.append(num_drafts)
            accepts.append(accepted)
    cu = (
        torch.tensor(num_draft_tokens, device="cuda", dtype=torch.int32).cumsum(0).int()
    )
    target_ids = []
    for num_drafts, accepted in zip(num_draft_tokens, accepts):
        target_ids.extend([0] * accepted + [1] * (num_drafts - accepted))
    targets = torch.tensor(target_ids, device="cuda", dtype=torch.int32)
    # Deliberately give every token's logits argmax=2. Stochastic verification
    # must consume the sampled target IDs, including the correction at rejection.
    logits = (
        torch.tensor([0.0, 0.0, 1.0], device="cuda")
        .expand(len(target_ids), -1)
        .contiguous()
    )
    bonus = torch.full((len(num_draft_tokens),), 3, device="cuda", dtype=torch.int32)
    if not stochastic:
        logits.scatter_(1, targets.long().unsqueeze(-1), 2)
    output, (counts, rejected, anchors) = rejection_sample(
        *verify_stream([0] * len(target_ids), num_draft_tokens),
        5,
        cu,
        logits,
        bonus,
        bonus_rows(num_draft_tokens),
        target_token_ids=targets if stochastic else None,
    )
    for i, (num_drafts, accepted) in enumerate(zip(num_draft_tokens, accepts)):
        expected = [0] * accepted + [3 if accepted == num_drafts else 1]
        expected += [-1] * (6 - len(expected))
        assert output[i].tolist() == expected
    assert counts.tolist() == accepts
    assert rejected.tolist() == [5 - a for a in accepts]
    # The undeferred runner's counts come from the row length.
    emitted = (output != -1).sum(1)
    assert torch.equal(emitted - 1, counts) and torch.equal(6 - emitted, rejected)
    # The anchor is the token the last emitted token was sampled at.
    starts = [
        sum(w + 1 for w in num_draft_tokens[:i]) for i in range(len(num_draft_tokens))
    ]
    assert anchors.tolist() == [s + a for s, a in zip(starts, accepts)]


@pytest.mark.parametrize("q0", (0.9, 0.7, 0.3))
def test_ratio_acceptance_accepts_at_least_as_often_as_exact_match(q0):
    """The PR's motivation, made testable: same drafts, same target, two rules.

    Exact match accepts a draft only when the target's own sample repeats it,
    `sum_x q(x) p(x)`; the ratio rule accepts `sum_x min(p(x), q(x))`, which is
    never smaller for any q. Both arms get the SAME sampled drafts, so this
    compares the accept rules alone -- it does not compare against the greedy
    proposal that ships today, which is a different and much stronger baseline.
    """
    torch.manual_seed(1783)
    n = 30000
    p = torch.tensor([0.7, 0.3], device="cuda")
    q = torch.tensor([q0, 1 - q0], device="cuda")
    drafts = sample_ids(q, n * 2)
    ratio_accepted = two_token_ratio_accepted(p, q, drafts, 2)
    # The same drafts against the target's own sample, which is what the default
    # path verifies by equality.
    _, (exact_accepted, _, _) = rejection_sample(
        **two_token_batch(p, drafts, 2), target_token_ids=sample_ids(p, n * 2)
    )
    ratio_rate = torch.minimum(p, q).sum().item()
    exact_rate = (p * q).sum().item()
    # Width 2 and both positions independent, so the mean accepted count is
    # `a + a**2` for a per-position acceptance of `a`.
    measured = torch.tensor(
        [ratio_accepted.float().mean().item(), exact_accepted.float().mean().item()]
    )
    torch.testing.assert_close(
        measured,
        torch.tensor([ratio_rate + ratio_rate**2, exact_rate + exact_rate**2]),
        rtol=0,
        atol=0.025,
    )
    assert measured[0] >= measured[1]


def test_copies_of_one_request_sample_apart_only_on_streams_apart():
    """Fan-out siblings of one prompt are copies of one request: alike in
    drafts, q, p and step. The verify's uniforms are counted by noise stream
    and position, never by batch index, so copies on one stream take one
    verdict, and only streams apart (each sibling its own sequence id,
    `RatioVerifyInputs.noise_stream_ids`) make them independent samples."""
    torch.manual_seed(1789)
    n = 4096
    p = torch.tensor([0.5, 0.5], device="cuda")
    q = torch.tensor([0.9, 0.1], device="cuda")
    drafts = torch.zeros(n, device="cuda", dtype=torch.int32)
    one_stream = torch.zeros(n, device="cuda", dtype=torch.int64)
    shared = two_token_ratio_accepted(p, q, drafts, 1, one_stream)
    assert shared.unique().numel() == 1
    apart = two_token_ratio_accepted(p, q, drafts, 1)
    # Accepted with probability p(0) / q(0) = 5/9 on each stream.
    torch.testing.assert_close(
        apart.float().mean(), torch.tensor(5 / 9, device="cuda"), rtol=0, atol=0.03
    )
