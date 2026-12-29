# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark DFlash2's candidate walk (`muse_spark.draft_walk.candidate_walk`): the
greedy path against the reference walk, and the sampled walk's draws and the
q it publishes (`SparseQStore`) against softmax(score / T) recomputed along
the path the kernel took."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.models.muse_spark.draft_walk import DRAFT_MIN_TEMPERATURE, candidate_walk

BATCH_SIZE, NUM_POSITIONS, TOP_K, RANK, VOCAB_SIZE = 4, 7, 16, 256, 1000
DEVICE = "cuda"


def _walk_inputs(seed: int):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE)

    candidate_ids = torch.stack(
        [
            torch.randperm(VOCAB_SIZE, generator=gen, device=DEVICE)[:TOP_K]
            for _ in range(BATCH_SIZE * NUM_POSITIONS)
        ]
    ).view(BATCH_SIZE, NUM_POSITIONS, TOP_K)
    unary_logits = randn(BATCH_SIZE, NUM_POSITIONS, TOP_K) * 4
    projected_hidden = (randn(BATCH_SIZE, NUM_POSITIONS, RANK) * 0.5).bfloat16()
    predecessor_codebook = (randn(VOCAB_SIZE, RANK) * 0.5).bfloat16()
    successor_codebook = (randn(VOCAB_SIZE, RANK) * 0.5).bfloat16()
    anchor_token_ids = torch.randint(
        0, VOCAB_SIZE, (BATCH_SIZE,), generator=gen, device=DEVICE
    )
    return (
        candidate_ids,
        unary_logits,
        projected_hidden,
        predecessor_codebook,
        successor_codebook,
        anchor_token_ids,
    )


def _scores(inputs, path):
    """Each position's candidate scores, the walk's predecessor taken from
    ``path`` ([batch, positions]): the reference walk's arithmetic (a bf16
    product, an fp32 dot)."""
    candidate_ids, unary_logits, projected_hidden, pred_cb, succ_cb, anchor = inputs
    predecessor = torch.cat([anchor[:, None], path[:, :-1]], dim=1)
    context = (pred_cb[predecessor] * projected_hidden).float()
    successor = succ_cb[candidate_ids].float()
    return unary_logits + torch.einsum("btr,btkr->btk", context, successor)


def _reference_greedy(inputs):
    """The walk position by position, the argmax of each position's scores."""
    candidate_ids, unary_logits, projected_hidden, pred_cb, succ_cb, anchor = inputs
    predecessor = anchor
    path = []
    for position in range(NUM_POSITIONS):
        context = (pred_cb[predecessor] * projected_hidden[:, position]).float()
        successor = succ_cb[candidate_ids[:, position]].float()
        scores = unary_logits[:, position] + torch.einsum(
            "br,bkr->bk", context, successor
        )
        best = scores.argmax(dim=-1, keepdim=True)
        predecessor = candidate_ids[:, position].gather(1, best)[:, 0]
        path.append(predecessor)
    return torch.stack(path, dim=1)


def _sampling(temperatures, top_k, q_row_base, step: int):
    max_bs = len(temperatures)
    store = SparseQStore.allocate(max_bs * 8, 64, DEVICE)
    store.ids.fill_(-7)
    store.probs.fill_(-7.0)
    store.meta.fill_(-7)
    return SimpleNamespace(
        q_store=store,
        temperatures=torch.tensor(temperatures, dtype=torch.float32, device=DEVICE),
        top_k=torch.tensor(top_k, dtype=torch.int32, device=DEVICE),
        q_row_base=torch.tensor(q_row_base, dtype=torch.int32, device=DEVICE),
        seed=torch.tensor([step], dtype=torch.int32, device=DEVICE),
    )


def test_greedy_walk_matches_the_reference():
    inputs = _walk_inputs(0)
    assert torch.equal(candidate_walk(*inputs), _reference_greedy(inputs))


def test_sampled_walk_publishes_its_q():
    inputs = _walk_inputs(1)
    candidate_ids = inputs[0]
    # rows: sampled at T=0.7, sampled at T=1.5, greedy (T at the floor) with a
    # destination, sampled T but no destination
    temperatures = [0.7, 1.5, 1e-10, 1.0]
    sampling = _sampling(temperatures, [-1, 64, -1, -1], [0, 8, 16, -1], step=3)
    path = candidate_walk(*inputs, sampling=sampling)

    greedy = _reference_greedy(inputs)
    assert torch.equal(path[2], greedy[2])
    assert torch.equal(path[3], greedy[3])
    scores = _scores(inputs, path)
    store = sampling.q_store
    for row, base in ((0, 0), (1, 8)):
        expected_q = torch.softmax(
            scores[row] / max(temperatures[row], DRAFT_MIN_TEMPERATURE), dim=-1
        )
        for position in range(NUM_POSITIONS):
            q_row = base + position
            ids = store.ids[q_row, :TOP_K]
            assert torch.all(ids[1:] > ids[:-1]), "ids ascending"
            order = candidate_ids[row, position].argsort()
            assert torch.equal(ids.long(), candidate_ids[row, position][order])
            torch.testing.assert_close(
                store.probs[q_row, :TOP_K],
                expected_q[position][order],
                rtol=1e-4,
                atol=1e-6,
            )
            count, pick_slot = store.meta[q_row].tolist()
            assert count == TOP_K
            assert ids[pick_slot].item() == path[row, position].item()
            assert store.ids[q_row, TOP_K].item() == -7, "nothing past the count"
    for position in range(NUM_POSITIONS):
        q_row = 16 + position
        assert store.meta[q_row].tolist() == [1, 0]
        assert store.ids[q_row, 0].item() == path[2, position].item()
        assert store.probs[q_row, 0].item() == 1.0
    assert torch.all(store.meta[24:] == -7), "a row without destination writes none"


@pytest.mark.parametrize("temperature", [0.5, 1.0])
def test_sampled_draws_follow_q(temperature):
    """One position's draws over many Philox steps against its q."""
    inputs = [t[:1, :1].contiguous() if t.dim() == 3 else t for t in _walk_inputs(2)]
    inputs[5] = inputs[5][:1]
    candidate_ids = inputs[0][0, 0]
    scores = _scores(inputs, torch.zeros(1, 1, dtype=torch.int64, device=DEVICE))
    q = torch.softmax(scores[0, 0] / temperature, dim=-1)
    num_draws = 4000
    counts = torch.zeros(TOP_K, device=DEVICE)
    sampling = _sampling([temperature], [-1], [0], step=0)
    for step in range(num_draws):
        sampling.seed.fill_(step)
        drawn = candidate_walk(*inputs, sampling=sampling)[0, 0]
        counts += (candidate_ids == drawn).float()
    assert counts.sum().item() == num_draws
    # Within 5 binomial standard deviations of every candidate's expectation.
    expected = q * num_draws
    tolerance = 5 * torch.sqrt(expected * (1 - q)) + 1
    assert torch.all((counts - expected).abs() <= tolerance), (counts, expected)
