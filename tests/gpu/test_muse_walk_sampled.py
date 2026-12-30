# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`_walk_sampled_kernel` as Triton compiles it, against the eager reference
`CandidateSelector.sample_path`: the drafted ids, the q rows published into the
`SparseQStore` (ids, probs, ``(K, xslot)``), a greedy or un-staged row writing
none, and a replay of the kernel in a HIP graph with new seeds. The CPU suite
(`tests/models/test_muse_dflash2_lossless.py`) runs the same body on the CPU
Triton emulator, where `tl.rand` is the eager function itself."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.models.muse_spark import draft_walk
from atom.models.muse_spark.dflash2 import CandidateSelector
from atom.sampling_params import SAMPLER_EPS

DEV = "cuda"
VOCAB_SIZE = 4096
HIDDEN_SIZE = 64
STATE_RANK = 32
TOP_K = 16
NUM_STEPS = 7
#: Sampled at T = 1, sampled at a lower T, greedy with a staged q row, greedy
#: with none, a pad row, and two more sampled.
TEMPERATURES = (1.0, 0.7, 0.0, 0.0, 1.0, 1.0, 0.25)
Q_ROW_BASE_OF_ROW = (0, 1, 2, -1, -1, 3, 4)
BATCH_SIZE = len(TEMPERATURES)
SENTINEL_ID = -7


def _selector():
    torch.manual_seed(0)
    selector = CandidateSelector(
        hidden_size=HIDDEN_SIZE,
        vocab_size=VOCAB_SIZE,
        state_rank=STATE_RANK,
        top_k=TOP_K,
        device=DEV,
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        selector.predecessor_codebook.normal_()
        selector.successor_codebook.normal_()
        selector.hidden_projection.weight.normal_(0, 0.1)
    return selector


def _inputs():
    torch.manual_seed(1)
    candidate_ids = torch.stack(
        [
            torch.randperm(VOCAB_SIZE, device=DEV)[:TOP_K]
            for _ in range(BATCH_SIZE * NUM_STEPS)
        ]
    ).view(BATCH_SIZE, NUM_STEPS, TOP_K)
    unary_logits = torch.randn(BATCH_SIZE, NUM_STEPS, TOP_K, device=DEV) * 2
    hidden_states = torch.randn(
        BATCH_SIZE, NUM_STEPS, HIDDEN_SIZE, device=DEV, dtype=torch.bfloat16
    )
    anchor_token_ids = torch.randint(
        0, VOCAB_SIZE, (BATCH_SIZE,), device=DEV, dtype=torch.int32
    )
    return candidate_ids, unary_logits, hidden_states, anchor_token_ids


def _store():
    store = SparseQStore.allocate(BATCH_SIZE * NUM_STEPS, TOP_K, DEV)
    store.ids.fill_(SENTINEL_ID)
    store.probs.fill_(-1.0)
    store.meta.fill_(-1)
    return store


def _sampling(store, seed):
    return SimpleNamespace(
        q_store=store,
        q_row_base=torch.tensor(
            [-1 if base < 0 else base * NUM_STEPS for base in Q_ROW_BASE_OF_ROW],
            dtype=torch.int32,
            device=DEV,
        ),
        temperatures=torch.tensor(TEMPERATURES, dtype=torch.float32, device=DEV),
        seed=torch.tensor([seed], dtype=torch.int32, device=DEV),
    )


def _kernel_walk(selector, inputs, sampling):
    candidate_ids, unary_logits, hidden_states, anchor_token_ids = inputs
    projected = selector.hidden_projection(
        hidden_states.reshape(BATCH_SIZE * NUM_STEPS, HIDDEN_SIZE)
    ).view(BATCH_SIZE, NUM_STEPS, STATE_RANK)
    return draft_walk.candidate_walk_sampled(
        candidate_ids,
        unary_logits,
        projected,
        selector.predecessor_codebook.data,
        selector.successor_codebook.data,
        anchor_token_ids,
        sampling.q_store,
        sampling.q_row_base,
        sampling.temperatures,
        sampling.seed,
    )


def _assert_same_walk(kernel_ids, kernel_store, reference_ids, reference_store):
    assert torch.equal(kernel_ids, reference_ids)
    assert torch.equal(kernel_store.ids, reference_store.ids)
    assert torch.equal(kernel_store.meta, reference_store.meta)
    torch.testing.assert_close(
        kernel_store.probs, reference_store.probs, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("seed", [3, 11, 1234567])
def test_the_compiled_walk_matches_the_eager_reference(seed):
    selector = _selector()
    inputs = _inputs()
    kernel_store, reference_store = _store(), _store()
    kernel_ids = _kernel_walk(selector, inputs, _sampling(kernel_store, seed))
    reference_ids = selector.sample_path(*inputs, _sampling(reference_store, seed))
    _assert_same_walk(kernel_ids, kernel_store, reference_ids, reference_store)
    # Only a sampled row with a staged q row publishes one: a greedy row, with
    # or without a staged row, and a pad row leave the store as it was.
    written = torch.zeros(BATCH_SIZE * NUM_STEPS, dtype=torch.bool)
    for temperature, base in zip(TEMPERATURES, Q_ROW_BASE_OF_ROW):
        if temperature > SAMPLER_EPS and base >= 0:
            written[base * NUM_STEPS : (base + 1) * NUM_STEPS] = True
    assert torch.equal(kernel_store.meta[:, 0].cpu() == TOP_K, written)
    assert (kernel_store.ids[~written.to(DEV)] == SENTINEL_ID).all()


def test_the_walk_replays_in_a_graph_with_new_seeds():
    selector = _selector()
    inputs = _inputs()
    store = _store()
    sampling = _sampling(store, 1)
    _kernel_walk(selector, inputs, sampling)  # compiles
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_ids = _kernel_walk(selector, inputs, sampling)
    for seed in (5, 6, 7):
        sampling.seed.fill_(seed)
        store.ids.fill_(SENTINEL_ID)
        store.probs.fill_(-1.0)
        store.meta.fill_(-1)
        graph.replay()
        reference_store = _store()
        reference_ids = selector.sample_path(*inputs, _sampling(reference_store, seed))
        _assert_same_walk(graph_ids, store, reference_ids, reference_store)
