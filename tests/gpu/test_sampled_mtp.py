# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A sampled MTP draft on the GPU (`atom/models/sampled_mtp.py`): the q each
draft step stores is its logits', a greedy request's drafts are the greedy
head's, and two chained drafts verified by the probability ratio emit the
target's law."""

from types import SimpleNamespace

import pytest
import torch
from spec_lossless_reference import (
    DEV,
    empty_store,
    filtered_p,
    poisoned_work,
    verify,
    verify_batch,
)

from atom.models.dspark_draft import DraftSampling
from atom.models.sampled_mtp import SampledMTPDraft
from atom.sampling_params import SAMPLER_EPS

VOCAB_SIZE = 154_880  # GLM-5.3's


class Draft(SampledMTPDraft, torch.nn.Module):
    """A draft whose hidden states are its logits, armed as
    `DSparkLossless.bind_target` arms one."""

    def __init__(self, vocab_size, max_bs, k):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.build_zero_inputs(max_bs, DEV)
        table = self.zero_table
        self.draft_sampling = DraftSampling(
            q_store=empty_store(max_bs * k, min(1024, vocab_size)),
            q_row_base=torch.arange(max_bs, dtype=torch.int32, device=DEV) * k,
            seed=torch.tensor([5], dtype=torch.int32, device=DEV),
            position_stride=max_bs * vocab_size,
            work=poisoned_work(max_bs, vocab_size, table, table, torch.bfloat16),
            temperatures=torch.ones(max_bs, device=DEV),
            top_k=torch.full((max_bs,), -1, dtype=torch.int32, device=DEV),
            top_p=torch.ones(max_bs, device=DEV),
        )

    def compute_logits(self, hidden_states):
        return hidden_states[:, None]  # [N, 1, V], as the LM head lays them

    def ids(self, logits, position):
        out = torch.empty(len(logits), dtype=torch.int32, device=DEV)
        return self.sample_draft_ids(logits, position, out=out)


@pytest.mark.parametrize("vocab_size", [3000, VOCAB_SIZE])
@pytest.mark.parametrize("num_rows", [1, 16, 48])
def test_a_step_stores_its_own_logits_q(vocab_size, num_rows):
    """The zero table leaves the logits as they are: row ``base + position``
    holds softmax(logits / T) over the ids it keeps, at each request's own
    temperature, top-k and top-p."""
    torch.manual_seed(11)
    draft = Draft(vocab_size, 64, 2)
    s = draft.draft_sampling
    s.temperatures[::3], s.top_p[1::4], s.top_k[2::4] = 0.6, 0.5, 40
    logits = (torch.randn(num_rows, vocab_size, device=DEV) * 4).bfloat16()
    ids = draft.ids(logits, 1)
    for row in range(num_rows):
        n, slot = s.q_store.meta[2 * row + 1].tolist()
        kept = s.q_store.ids[2 * row + 1, :n].long()
        assert int(kept[slot]) == int(ids[row])
        want = torch.softmax(logits[row].double() / float(s.temperatures[row]), -1)
        want = want[kept] / want[kept].sum()
        got = s.q_store.probs[2 * row + 1, :n].double()
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-8)
        assert n <= 40 or row % 4 != 2
    assert bool((s.q_store.meta[::2] == -7).all())  # position 0's rows
    assert not draft.zero_table.any()


def test_a_request_without_a_q_row_drafts_the_lowest_argmax():
    """Greedy rows beside sampled ones, on heavily tied logits: the id
    `ParallelLMHead.compute_argmax_token` picks, and no q."""
    torch.manual_seed(12)
    n = 48
    draft = Draft(VOCAB_SIZE, 64, 2)
    s = draft.draft_sampling
    s.temperatures[::2], s.q_row_base[::2] = SAMPLER_EPS, -1
    logits = (torch.randn(n, VOCAB_SIZE, device=DEV) + 20).bfloat16()  # 0.125 apart
    top = logits.float().amax(-1, keepdim=True)
    assert int((logits.float() == top).sum(-1).max()) > 1
    ids = draft.ids(logits, 0)
    lowest = (logits.float() == top).int().argmax(-1)
    assert torch.equal(ids[::2].long(), lowest[::2])
    count = s.q_store.meta[::2, 0][:n]  # position 0's row of each request
    assert bool((count[::2] == -7).all()) and bool((count[1::2] > 0).all())


def _follows(ids, law) -> bool:
    """Whether ``ids`` [n] or [n, 2] follow ``law`` over them, by chi-square
    within 5 of its standard deviations; cells of under 5 expected are one."""
    flat = ids.long() if ids.dim() == 1 else ids[:, 0].long() * law.shape[1] + ids[:, 1]
    want = law.flatten() / law.sum() * len(ids)
    seen = torch.bincount(flat, minlength=want.numel()).double()
    if bool(seen[want == 0].any()):
        return False
    wide = want >= 5
    want = torch.cat((want[wide], want[~wide].sum()[None]))
    seen = torch.cat((seen[wide], seen[~wide].sum()[None]))
    chi2 = float(((seen - want) ** 2 / want.clamp_min(1)).sum())
    dof = want.numel() - 1
    return chi2 < dof + 5 * (2 * dof) ** 0.5


@pytest.mark.parametrize("top_k, top_p", [(-1, 1.0), (6, 1.0), (-1, 0.8), (6, 0.9)])
def test_two_chained_drafts_emit_the_targets_law(top_k, top_p):
    """60k copies of one request, two chained drafts far from the target: the
    first two emitted ids follow the target's joint law. The controls, a
    residual sampled from p and a stored q off by a factor, do not."""
    torch.manual_seed(13)
    n, vocab_size, temp = 60_000, 2048, 0.9
    live = torch.randperm(vocab_size, device=DEV)[:12]
    table = torch.full((vocab_size + 1, vocab_size), float("-inf"), device=DEV)
    table[:, live] = torch.randn(vocab_size + 1, 12, device=DEV)
    target = table.clone()
    target[:, live] += torch.randn(vocab_size + 1, 12, device=DEV)
    table, target = table.bfloat16(), target.bfloat16()
    law = filtered_p(target, temp, top_k, top_p).p_f  # row V: the first token's
    joint = law[vocab_size][:, None] * law[:vocab_size]

    draft = Draft(vocab_size, n, 2)
    s = draft.draft_sampling
    s.top_k.fill_(top_k)
    s.top_p.fill_(top_p)
    s.temperatures.fill_(temp)
    start = torch.full((n,), vocab_size, device=DEV)
    first = draft.ids(table[start], 0)
    second = draft.ids(table[first.long()], 1)
    args = verify_batch(
        torch.stack((first, second), 1).view(-1),
        2,
        torch.stack((target[start], target[first.long()]), 1).view(2 * n, vocab_size),
        s.temperatures,
        bonus=target[second.long()],
    )
    kwargs = {"q": s.q_store, "step": 5, "top_ks": s.top_k, "top_ps": s.top_p}
    out, (accepted, _, _) = verify(**args, **kwargs)
    share = torch.bincount(accepted, minlength=3).float() / n
    assert bool((share > 0.05).all()), share  # rejected at 1, at 2, and a bonus
    # past a rejection at 1 the request's next step samples the target
    fresh = torch.multinomial(law[out[:, 0].long()], 1)[:, 0]
    pair = torch.stack((out[:, 0], torch.where(accepted > 0, out[:, 1], fresh)), 1)
    assert _follows(pair, joint)

    from_p = torch.multinomial(law[vocab_size].expand(n, -1), 1)[:, 0]
    wrong = torch.where(accepted > 0, out[:, 0], from_p)
    assert _follows(out[:, 0], law[vocab_size])
    assert not _follows(wrong, law[vocab_size])
    s.q_store.probs.mul_(0.5)
    wrong, _ = verify(**args, **kwargs)
    assert not _follows(wrong[:, 0], law[vocab_size])


def test_a_recorded_step_replays_the_bits():
    torch.manual_seed(14)
    n = 48
    draft = Draft(VOCAB_SIZE, 64, 2)
    logits = (torch.randn(n, VOCAB_SIZE, device=DEV) * 3).bfloat16()
    out = torch.empty(n, dtype=torch.int32, device=DEV)
    tensors = (out, *draft.draft_sampling.q_store)
    draft.sample_draft_ids(logits, 1, out=out)
    eager = [t.clone() for t in tensors]
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        draft.sample_draft_ids(logits, 1, out=out)
        with torch.cuda.graph(graph, stream=stream):
            draft.sample_draft_ids(logits, 1, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    for t in tensors:
        t.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    for t, want in zip(tensors, eager, strict=True):
        assert torch.equal(t, want)
    # the step's seed is read on replay, not baked
    draft.draft_sampling.seed.add_(1)
    graph.replay()
    assert not torch.equal(out, eager[0])
