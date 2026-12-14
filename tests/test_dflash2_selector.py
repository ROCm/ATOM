# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Focused contracts for the runtime-neutral DFlash2 selector."""

from __future__ import annotations

import pytest
import torch

from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.spec_decode import dflash2_selector as selector


def _sequential_edges(
    predecessor,
    successor,
    candidate_ids,
    unary_logits,
    hidden_projection,
    anchor_token_ids,
):
    batch, length, top_k = candidate_ids.shape
    result = torch.empty(batch, length, top_k, top_k)
    for row in range(batch):
        for step in range(length):
            previous_ids = (
                [int(anchor_token_ids[row])] * top_k
                if step == 0
                else candidate_ids[row, step - 1].tolist()
            )
            for previous_slot, previous_id in enumerate(previous_ids):
                for slot in range(top_k):
                    token_id = int(candidate_ids[row, step, slot])
                    result[row, step, previous_slot, slot] = unary_logits[
                        row, step, slot
                    ] + torch.sum(
                        predecessor[previous_id]
                        * hidden_projection[row, step]
                        * successor[token_id]
                    )
    return result


def _reference_path(ids, edges, *, greedy, uniforms=None, temperature=1.0):
    output_ids = torch.empty(ids.shape[:2], dtype=torch.long)
    output_slots = torch.empty_like(output_ids)
    temperatures = torch.as_tensor(temperature)
    for row in range(ids.shape[0]):
        previous_slot = 0
        for step in range(ids.shape[1]):
            logits = edges[row, step, previous_slot].float()
            if greedy:
                slot = int(logits.argmax())
            else:
                divisor = temperatures if temperatures.ndim == 0 else temperatures[row]
                probabilities = torch.softmax(logits / divisor, dim=-1)
                slot = int(
                    torch.searchsorted(
                        probabilities.cumsum(-1),
                        uniforms[row, step],
                        right=False,
                    )
                )
            output_slots[row, step] = slot
            output_ids[row, step] = ids[row, step, slot]
            previous_slot = slot
    return output_ids, output_slots


def _cpu_boundary(probabilities, _candidate_ids, _seeds, _positions, out):
    """Deterministic stand-in for the GPU exponential race."""
    thresholds = torch.full(
        (probabilities.shape[0], 1),
        0.61,
        dtype=probabilities.dtype,
        device=probabilities.device,
    )
    chosen = torch.searchsorted(
        probabilities.cumsum(-1), thresholds, right=False
    ).squeeze(-1)
    out.copy_(chosen.clamp_max(probabilities.shape[1] - 1).to(torch.int32))


def test_selector_lattice_matches_sequential_reference():
    torch.manual_seed(3)
    predecessor = torch.randn(23, 3)
    successor = torch.randn(23, 3)
    ids = torch.randint(0, 23, (2, 5, 4))
    unary = torch.randn(2, 5, 4)
    hidden = torch.randn(2, 5, 3)
    anchors = torch.tensor([2, 11])

    actual = selector.selector_edge_scores(
        predecessor, successor, ids, unary, hidden, anchors
    )
    expected = _sequential_edges(predecessor, successor, ids, unary, hidden, anchors)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("greedy", [True, False])
def test_selector_path_follows_selected_predecessor(greedy):
    torch.manual_seed(8)
    ids = torch.randint(0, 101, (3, 7, 5))
    edges = torch.randn(3, 7, 5, 5)
    uniforms = torch.rand(3, 7) * 0.999
    actual = selector.select_candidate_path(
        ids,
        edges,
        greedy=greedy,
        uniforms=None if greedy else uniforms,
    )
    expected = _reference_path(
        ids,
        edges,
        greedy=greedy,
        uniforms=None if greedy else uniforms,
    )
    torch.testing.assert_close(actual.token_ids, expected[0])
    torch.testing.assert_close(actual.candidate_slots, expected[1])


def test_selector_broadcasts_one_temperature_per_request():
    torch.manual_seed(12)
    ids = torch.randint(0, 101, (2, 7, 5))
    edges = torch.randn(2, 7, 5, 5)
    uniforms = torch.rand(2, 7) * 0.999
    temperatures = torch.tensor([0.5, 2.0])

    actual = selector.select_candidate_path(
        ids,
        edges,
        greedy=False,
        uniforms=uniforms,
        temperature=temperatures,
    )
    expected = _reference_path(
        ids,
        edges,
        greedy=False,
        uniforms=uniforms,
        temperature=temperatures,
    )
    torch.testing.assert_close(actual.token_ids, expected[0])
    torch.testing.assert_close(actual.candidate_slots, expected[1])


def test_philox_counters_include_request_position_and_token_identity():
    seeds = torch.tensor([7, 13], dtype=torch.int64)
    positions = torch.tensor([100, 200], dtype=torch.int64)
    token_ids = torch.tensor([[1, 9, 17], [1, 9, 17]], dtype=torch.int64)
    counters = selector.dflash2_philox_counters(seeds, positions, token_ids)

    assert counters.shape == token_ids.shape
    assert torch.unique(counters).numel() == counters.numel()
    torch.testing.assert_close(
        counters[:, 1] - counters[:, 0],
        torch.full((2,), 8, dtype=torch.int64),
    )


def test_sampling_binding_publishes_exact_sorted_sparse_q(monkeypatch):
    monkeypatch.setattr(selector, "_dflash2_philox_select", _cpu_boundary)
    batch, length, top_k = 2, 3, 4
    binding = selector.DFlash2SamplingBinding.allocate(
        batch=batch,
        length=length,
        top_k=top_k,
        device="cpu",
    )
    store = SparseQStore.allocate((1 + batch) * length, top_k, "cpu")
    binding.bind_sparse_q(store, torch.tensor([0, -1], dtype=torch.int32))
    binding.temperatures.copy_(torch.tensor([0.7, 1e-6]))
    binding.seeds.copy_(torch.tensor([101, 202], dtype=torch.int64))
    binding.positions.copy_(
        torch.arange(length).expand(batch, -1) + torch.tensor([[40], [80]])
    )
    candidate_ids = torch.arange(batch * length * top_k).view(batch, length, top_k)
    candidate_ids[:, :, [0, 1]] = candidate_ids[:, :, [1, 0]]
    edges = torch.randn(batch, length, top_k, top_k)

    path = binding.sample_and_publish(candidate_ids, edges)

    assert path.token_ids.dtype == torch.int32
    assert path.candidate_slots.dtype == torch.int32
    previous = 0
    for step in range(length):
        previous = int(edges[1, step, previous].argmax())
        assert int(path.token_ids[1, step]) == int(candidate_ids[1, step, previous])
        stored_n, emitted_slot = (int(value) for value in store.meta[step])
        assert stored_n == top_k
        assert torch.all(store.ids[step, 1:] > store.ids[step, :-1])
        torch.testing.assert_close(
            store.probs[step].sum(),
            torch.tensor(1.0),
            atol=1e-6,
            rtol=0,
        )
        assert int(store.ids[step, emitted_slot]) == int(path.token_ids[0, step])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")
def test_gpu_selector_duplicate_ids_keep_winning_slot():
    probabilities = torch.tensor(
        [[0.0, 0.1, 0.9, 0.0]],
        dtype=torch.float32,
        device="cuda",
    )
    candidate_ids = torch.tensor(
        [[7, 42, 42, 9]],
        dtype=torch.int64,
        device="cuda",
    )
    out = torch.empty(1, dtype=torch.int32, device="cuda")

    selector._dflash2_philox_select(
        probabilities,
        candidate_ids,
        torch.tensor([17], dtype=torch.int64, device="cuda"),
        torch.tensor([23], dtype=torch.int64, device="cuda"),
        out,
    )
    assert out.item() == 2

    binding = selector.DFlash2SamplingBinding.allocate(
        batch=1,
        length=1,
        top_k=4,
        device="cuda",
    )
    binding.temperatures.fill_(1.0)
    binding.seeds.fill_(17)
    binding.positions.fill_(23)
    edges = torch.full((1, 1, 4, 4), -100.0, device="cuda")
    edges[..., 1] = -5.0
    edges[..., 2] = 10.0
    path = binding.sample_and_publish(candidate_ids[:, None], edges)
    assert path.candidate_slots.item() == 2
    assert path.token_ids.item() == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")
def test_gpu_selector_path_supports_strided_edge_scores():
    candidate_ids = torch.arange(8, device="cuda").view(1, 2, 4)
    backing = torch.randn(1, 2, 4, 8, device="cuda")
    edge_scores = backing[..., ::2]
    assert edge_scores.stride(-1) == 2

    expected = selector.select_candidate_path(
        candidate_ids,
        edge_scores.contiguous(),
        greedy=True,
    )
    actual = selector.select_candidate_path(
        candidate_ids,
        edge_scores,
        greedy=True,
    )
    assert torch.equal(actual.token_ids, expected.token_ids)
    assert torch.equal(actual.candidate_slots, expected.candidate_slots)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")
@pytest.mark.parametrize("top_k", [4, 16, 32])
def test_gpu_sampled_path_publishes_graph_safe_sparse_q(top_k):
    batch, length = 5, 7
    binding = selector.DFlash2SamplingBinding.allocate(
        batch=batch,
        length=length,
        top_k=top_k,
        device="cuda",
    )
    store = SparseQStore.allocate((2 * batch) * length, top_k, "cuda")
    bases = torch.arange(batch, dtype=torch.int32, device="cuda") * length
    bases[1::2] = -1
    binding.bind_sparse_q(store, bases)
    binding.temperatures.copy_(torch.linspace(0.4, 1.6, batch, device="cuda"))
    binding.seeds.copy_(torch.arange(batch, device="cuda") * 17 + 5)
    binding.positions.copy_(
        torch.arange(length, device="cuda").expand(batch, -1)
        + torch.arange(batch, device="cuda")[:, None] * 100
    )
    generator = torch.Generator(device="cuda").manual_seed(top_k)
    candidates = torch.stack(
        [
            torch.randperm(
                10_000,
                generator=generator,
                device="cuda",
            )[: length * top_k]
            for _ in range(batch)
        ]
    ).view(batch, length, top_k)
    edges = torch.randn(
        batch,
        length,
        top_k,
        top_k,
        generator=generator,
        device="cuda",
    )

    path = binding.sample_and_publish(candidates, edges)
    torch.cuda.synchronize()

    assert path.token_ids.shape == (batch, length)
    assert torch.equal(binding.candidate_ids, candidates)
    torch.testing.assert_close(
        binding.probabilities.sum(-1),
        torch.ones(batch, length, device="cuda"),
        atol=1e-6,
        rtol=0,
    )
    for row in range(0, batch, 2):
        start = int(bases[row])
        published_ids = store.ids[start : start + length]
        assert torch.all(published_ids[:, 1:] > published_ids[:, :-1])
        emitted_slots = store.meta[start : start + length, 1].long()
        emitted = torch.gather(published_ids, 1, emitted_slots[:, None]).squeeze(1)
        assert torch.equal(emitted, path.token_ids[row])
