# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU launches of the native Qwen3.8 DFlash2 draft: its paged block
attention and block KV write, the candidate selector's Triton path and
Philox race, and the sparse-q publication and ratio verify they feed. The CPU
contracts are in tests/test_qwen38_dflash2.py."""

from __future__ import annotations

import importlib
import types

import pytest
import torch
from dflash2_reference import dflash2_philox_counters
from torch import nn


def _dflash2():
    return importlib.import_module("atom.models.dflash2.model")


def _attention():
    return importlib.import_module("atom.models.dflash2.attention")


def _selector():
    return importlib.import_module("atom.models.dflash2.selector")


@pytest.mark.parametrize("query_width", [2, 4, 8])
def test_gpu_paged_attention_matches_reference(query_width):
    mod = _attention()
    torch.manual_seed(29)
    device = "cuda"
    entry_tokens, context, window = 4, 10, 6
    kv_len = context + query_width
    table = torch.tensor([[2, 0, 4, 1, 3]], dtype=torch.int32, device=device)
    k_cache = torch.randn(5, entry_tokens, 1, 16, device=device, dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    query = torch.randn(query_width, 2, 16, device=device, dtype=torch.bfloat16)
    actual = mod.dflash2_paged_block_attention(
        query,
        k_cache,
        v_cache,
        table,
        torch.tensor([kv_len], dtype=torch.int32, device=device),
        torch.tensor([0, query_width], dtype=torch.int32, device=device),
        query_width,
        kv_len,
        torch.ones(1, dtype=torch.float32, device=device),
        torch.ones(1, dtype=torch.float32, device=device),
        entry_tokens,
        window,
    )

    positions = torch.arange(kv_len, device=device)
    entries = table[0, positions // entry_tokens].long()
    offsets = positions % entry_tokens
    logical_k = k_cache[entries, offsets, 0]
    logical_v = v_cache[entries, offsets, 0]
    expected = []
    for query_index in range(query_width):
        query_position = context + query_index
        allowed = [
            key_position
            for key_position in range(kv_len)
            if (
                context <= key_position < context + query_width
                or (
                    key_position < context
                    and key_position >= query_position - window + 1
                )
            )
        ]
        per_head = []
        for head in range(2):
            logits = (
                query[query_index, head].float() @ logical_k[allowed].float().T
            ) * (16**-0.5)
            per_head.append(logits.softmax(-1) @ logical_v[allowed].float())
        expected.append(torch.stack(per_head))
    torch.testing.assert_close(
        actual.float(), torch.stack(expected), rtol=2e-2, atol=2e-2
    )


def test_gpu_selector_duplicate_ids_keep_the_slot_with_the_winning_race_key():
    mod = _selector()
    probabilities = torch.tensor(
        [[0.0, 0.1, 0.9, 0.0]], dtype=torch.float32, device="cuda"
    )
    candidate_ids = torch.tensor([[7, 42, 42, 9]], dtype=torch.int64, device="cuda")
    out = torch.empty(1, dtype=torch.int32, device="cuda")

    mod._dflash2_philox_select(
        probabilities,
        candidate_ids,
        torch.tensor([17], dtype=torch.int64, device="cuda"),
        torch.tensor([23], dtype=torch.int64, device="cuda"),
        out,
    )

    assert out.item() == 2

    binding = mod.DFlash2SamplingBinding.allocate(
        batch=1, length=1, top_k=4, device="cuda"
    )
    binding.temperatures.fill_(1.0)
    binding.noise_stream_ids.fill_(17)
    binding.draw_counter_positions.fill_(23)
    edges = torch.full((1, 1, 4, 4), -100.0, device="cuda")
    edges[..., 1] = -5.0
    edges[..., 2] = 10.0
    path = binding.sample_and_publish(candidate_ids[:, None], edges)

    assert path.candidate_slots.item() == 2
    assert path.token_ids.item() == 42


def test_gpu_selector_path_supports_strided_edge_scores():
    mod = _selector()
    candidate_ids = torch.arange(8, device="cuda").view(1, 2, 4)
    backing = torch.randn(1, 2, 4, 8, device="cuda")
    edge_scores = backing[..., ::2]
    assert edge_scores.stride(-1) == 2

    expected = mod.select_candidate_path(
        candidate_ids, edge_scores.contiguous(), greedy=True
    )
    actual = mod.select_candidate_path(candidate_ids, edge_scores, greedy=True)

    assert torch.equal(actual.token_ids, expected.token_ids)
    assert torch.equal(actual.candidate_slots, expected.candidate_slots)


@pytest.mark.parametrize("num_draft", [1, 3, 7])
def test_gpu_block_write_preserves_context_anchor_and_matches_reference(num_draft):
    mod = _attention()
    torch.manual_seed(41 + num_draft)
    device = "cuda"
    query_rows, context_start = num_draft + 1, 2
    seq_len, entry_tokens, head_dim = context_start + 1 + query_rows, 4, 16
    num_entries = (seq_len + entry_tokens - 1) // entry_tokens
    k_cache = torch.randn(
        num_entries, entry_tokens, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    anchor_k = k_cache[0, context_start].clone()
    anchor_v = v_cache[0, context_start].clone()
    block_k = torch.randn(query_rows, head_dim, device=device, dtype=torch.bfloat16)
    block_v = torch.randn_like(block_k)
    block_positions = torch.arange(
        context_start + 1, seq_len, device=device, dtype=torch.int64
    )

    block_q = torch.randn(query_rows, 2 * head_dim, device=device, dtype=torch.bfloat16)

    # The block pass's write as serving runs it (`DFlash2Attention.forward`):
    # q/k norm and RoPE fused with the cache write; unit norm weights and an
    # identity rotation, so a row's K is its RMS-normalized self.
    attention = mod.DFlash2Attention.__new__(mod.DFlash2Attention)
    nn.Module.__init__(attention)
    attention.num_kv_heads = 1
    attention.head_dim = head_dim
    attention.block_size = query_rows
    ones = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    attention.q_norm = types.SimpleNamespace(weight=ones)
    attention.k_norm = types.SimpleNamespace(weight=ones)
    attention.qk_norm = types.SimpleNamespace(_eps=1e-6)
    attention.rotary_emb = types.SimpleNamespace(
        cos_cache=torch.ones(seq_len, head_dim // 2, device=device).bfloat16(),
        sin_cache=torch.zeros(seq_len, head_dim // 2, device=device).bfloat16(),
    )
    attention.kv = types.SimpleNamespace(
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=torch.ones(1, device=device),
        v_scale=torch.ones(1, device=device),
    )
    # Pages in order: a position is its own slot.
    query = attention.norm_rope_write(
        block_q, block_k, block_v, 0, 1, block_positions, block_positions
    ).view(query_rows, 2, head_dim)

    def rms_normalized(x):
        x = x.float().view(x.shape[0], -1, head_dim)
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(1)

    assert torch.equal(k_cache[0, context_start], anchor_k)
    assert torch.equal(v_cache[0, context_start], anchor_v)
    flat_k = k_cache.flatten(0, 1)
    flat_v = v_cache.flatten(0, 1)
    torch.testing.assert_close(
        flat_k[block_positions, 0].float(),
        rms_normalized(block_k),
        rtol=1.6e-2,
        atol=1.6e-2,
    )
    assert torch.equal(flat_v[block_positions, 0], block_v)
    torch.testing.assert_close(
        query.flatten(1).float(), rms_normalized(block_q), rtol=1.6e-2, atol=1.6e-2
    )

    actual = mod.dflash2_paged_block_attention(
        query,
        k_cache,
        v_cache,
        torch.arange(num_entries, device=device, dtype=torch.int32).view(1, -1),
        torch.tensor([seq_len], device=device, dtype=torch.int32),
        torch.tensor([0, query_rows], device=device, dtype=torch.int32),
        query_rows,
        seq_len,
        torch.ones(1, device=device),
        torch.ones(1, device=device),
        entry_tokens,
        128,
    )

    logical_k = flat_k[:seq_len, 0].float()
    logical_v = flat_v[:seq_len, 0].float()
    expected = []
    for row in query.float():
        per_head = []
        for head in row:
            logits = (head @ logical_k.T) * (head_dim**-0.5)
            per_head.append(logits.softmax(-1) @ logical_v)
        expected.append(torch.stack(per_head))
    torch.testing.assert_close(
        actual.float(), torch.stack(expected), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("top_k", [4, 32])
def test_gpu_sampling_storage_refreshes_on_hip_graph_replay(top_k):
    mod = _dflash2()
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    binding = mod.DFlash2SamplingBinding.allocate(
        batch=2,
        length=7,
        top_k=top_k,
        device="cuda",
    )
    store = SparseQStore.allocate(28, top_k, "cuda")
    binding.bind_sparse_q(store, torch.tensor([0, 7], dtype=torch.int32, device="cuda"))
    binding.temperatures.copy_(torch.tensor([0.5, 2.0], device="cuda"))
    binding.noise_stream_ids.copy_(
        torch.tensor([7, 11], dtype=torch.int64, device="cuda")
    )
    binding.draw_counter_positions.copy_(
        torch.arange(7, device="cuda").expand(2, -1)
        + torch.tensor([[10], [20]], device="cuda")
    )
    candidates = torch.arange(14 * top_k, device="cuda").view(2, 7, top_k)
    edges = torch.randn(2, 7, top_k, top_k, device="cuda")
    binding.sample_and_publish(candidates, edges)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        binding.sample_and_publish(candidates, edges)
    graph.replay()
    torch.cuda.synchronize()
    first_tokens = binding.token_ids.clone()
    first_q_ids = store.ids[:14].clone()

    candidates.add_(1000)
    edges.neg_()
    binding.noise_stream_ids.add_(17)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(binding.candidate_ids, candidates)
    assert torch.all(binding.token_ids >= 1000)
    assert not torch.equal(binding.token_ids, first_tokens)
    assert not torch.equal(store.ids[:14], first_q_ids)
    assert torch.all(store.meta[:14, 0] == top_k)
    for row in range(14):
        assert int(store.ids[row, store.meta[row, 1]]) == int(
            binding.token_ids.flatten()[row]
        )
    torch.testing.assert_close(
        binding.probabilities.sum(-1),
        torch.ones(2, 7, device="cuda"),
        atol=1e-6,
        rtol=0,
    )


def test_gpu_selector_draws_from_shared_philox_exponential_race():
    mod = _selector()
    from spec_lossless_reference import philox_exponential

    batch, length, top_k = 3, 7, 4
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=top_k, device="cuda"
    )
    binding.temperatures.copy_(torch.tensor([0.4, 0.9, 1.7], device="cuda"))
    binding.noise_stream_ids.copy_(torch.tensor([19, 41, 73], device="cuda"))
    binding.draw_counter_positions.copy_(
        torch.arange(length, device="cuda").expand(batch, -1)
        + torch.tensor([[100], [200], [300]], device="cuda")
    )
    candidate_ids = torch.tensor(
        [[7, 1, 5, 3], [2, 6, 0, 4], [1, 3, 7, 5]], device="cuda"
    )[:, None, :].expand(batch, length, top_k)
    torch.manual_seed(113)
    edges = torch.randn(batch, length, top_k, top_k, device="cuda")

    actual = binding.sample_and_publish(candidate_ids, edges)
    previous = torch.zeros(batch, dtype=torch.long, device="cuda")
    expected = torch.empty_like(actual.candidate_slots)
    rows = torch.arange(batch, device="cuda")
    for step in range(length):
        logits = edges[rows, step, previous].float()
        q = torch.softmax(logits / binding.temperatures[:, None], dim=-1)
        counters = dflash2_philox_counters(
            binding.noise_stream_ids,
            binding.draw_counter_positions[:, step],
            candidate_ids[:, step],
        )
        exponential = philox_exponential(mod.DFLASH2_DRAW_SEED, counters)
        slot = (q / exponential).argmax(-1)
        expected[:, step] = slot.to(torch.int32)
        previous = slot
    assert torch.equal(actual.candidate_slots, expected), (
        actual.candidate_slots.tolist(),
        expected.tolist(),
    )


def test_gpu_rejected_position_redrafts_with_the_same_noise():
    mod = _selector()
    from spec_lossless_reference import philox_uniform as triton_rand
    from spec_lossless_reference import verify, verify_batch

    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    batch, length, top_k = 8192, 2, 2
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=top_k, device="cuda"
    )
    binding.temperatures.fill_(1.0)
    binding.noise_stream_ids.copy_(torch.arange(batch, device="cuda") + 701)
    binding.draw_counter_positions.copy_(
        torch.tensor([901, 902], device="cuda").expand(batch, -1)
    )
    q_row_base = torch.arange(batch, dtype=torch.int32, device="cuda") * length
    store = SparseQStore.allocate(2 * batch * length, top_k, "cuda")
    binding.bind_sparse_q(store, q_row_base)
    candidates = torch.arange(top_k, device="cuda").expand(batch, length, top_k)
    edges = torch.empty(batch, length, top_k, top_k, device="cuda")
    edges[:, 0] = torch.tensor([0.5, 0.5], device="cuda").log()
    edges[:, 1, 0] = torch.tensor([0.9, 0.1], device="cuda").log()
    edges[:, 1, 1] = torch.tensor([0.2, 0.8], device="cuda").log()

    first = binding.sample_and_publish(candidates, edges)
    first_slots = first.candidate_slots.clone()
    first_tokens = first.token_ids.clone()
    counters = dflash2_philox_counters(
        binding.noise_stream_ids, binding.draw_counter_positions[:, 0], candidates[:, 0]
    )
    first_draw = triton_rand(mod.DFLASH2_DRAW_SEED, counters).clone()

    drafts = first_tokens.flatten()
    target_logits = torch.full(
        (batch * length, top_k), -torch.inf, dtype=torch.bfloat16, device="cuda"
    )
    target_logits.scatter_(1, (1 - drafts.long())[:, None], 0.0)
    args = verify_batch(
        drafts,
        length,
        target_logits,
        binding.temperatures,
        row_base=q_row_base,
    )
    verified, _ = verify(**args, q=store, step=51, block=False)
    assert torch.equal(verified[:, 0], 1 - first_tokens[:, 0])
    assert torch.all(verified[:, 1:] == -1)

    redraft_draw = triton_rand(
        mod.DFLASH2_DRAW_SEED,
        dflash2_philox_counters(
            binding.noise_stream_ids,
            binding.draw_counter_positions[:, 0],
            candidates[:, 0],
        ),
    )
    redraft = binding.sample_and_publish(candidates, edges)

    assert torch.equal(redraft_draw, first_draw)
    assert torch.equal(redraft.candidate_slots, first_slots)
    assert torch.equal(redraft.token_ids, first_tokens)
    for predecessor, expected in ((0, 0.1), (1, 0.8)):
        conditioned = (
            redraft.candidate_slots[:, 1][redraft.candidate_slots[:, 0] == predecessor]
            .float()
            .mean()
        )
        assert conditioned.item() == pytest.approx(expected, abs=0.025)


def _per_step_sample_and_publish(mod, binding, candidate_ids, edge_scores):
    """The per-step torch walk the fused GPU kernel replaces, on the GPU."""
    batch, length, top_k = candidate_ids.shape
    rows = torch.arange(batch, device=candidate_ids.device)
    previous = torch.zeros(batch, dtype=torch.long, device=candidate_ids.device)
    token_ids = torch.empty(batch, length, dtype=torch.int32, device="cuda")
    slots = torch.empty(batch, length, dtype=torch.int32, device="cuda")
    edge_logits = torch.empty(batch, length, top_k, device="cuda")
    probabilities = torch.empty(batch, length, top_k, device="cuda")
    ids, probs, meta = (t.clone() for t in binding.q_store)
    sampled = binding.q_row_base[:batch] >= 0
    for step in range(length):
        logits = edge_scores[rows, step, previous].float()
        edge_logits[:, step] = logits
        probabilities[:, step] = torch.softmax(
            logits / binding.temperatures[:batch, None], dim=-1
        )
        chosen = torch.empty(batch, dtype=torch.int32, device="cuda")
        mod._dflash2_philox_select(
            probabilities[:, step],
            candidate_ids[:, step],
            binding.noise_stream_ids[:batch],
            binding.draw_counter_positions[:batch, step],
            chosen,
        )
        chosen = torch.where(sampled, chosen.long(), logits.argmax(dim=-1))
        slots[:, step] = chosen.to(torch.int32)
        token_ids[:, step] = candidate_ids[rows, step, chosen].to(torch.int32)
        previous = chosen
        sorted_ids, order = torch.sort(candidate_ids[:, step], dim=-1)
        sorted_probs = torch.gather(probabilities[:, step], -1, order)
        emitted = token_ids[:, step, None].to(sorted_ids.dtype)
        sorted_slot = (sorted_ids == emitted).to(torch.int32).argmax(dim=-1)
        sink = binding.q_sink_base + rows * length + step
        q_rows = torch.where(sampled, binding.q_row_base[:batch] + step, sink).long()
        ids[q_rows] = sorted_ids.to(torch.int32)
        probs[q_rows] = sorted_probs
        meta[q_rows, 0] = torch.where(sampled, top_k, 0).to(torch.int32)
        meta[q_rows, 1] = sorted_slot.to(torch.int32)
    return token_ids, slots, edge_logits, probabilities, (ids, probs, meta)


@pytest.mark.parametrize("batch,top_k", [(1, 32), (5, 16), (64, 32)])
def test_gpu_fused_path_matches_per_step_walk(batch, top_k):
    mod = _selector()
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    length = 7
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch + 3, length=length, top_k=top_k, device="cuda"
    )
    store = SparseQStore.allocate((2 * (batch + 3) + batch + 3) * length, top_k, "cuda")
    store.ids.fill_(-7)
    store.probs.fill_(-7.0)
    store.meta.fill_(-7)
    q_row_base = torch.full((batch + 3,), -1, dtype=torch.int32, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(batch * 131 + top_k)
    live = torch.randperm(2 * batch, generator=generator, device="cuda")[:batch]
    q_row_base[:batch] = (live * length).to(torch.int32)
    q_row_base[1:batch:3] = -1
    binding.bind_sparse_q(store, q_row_base)
    binding.temperatures.copy_(
        torch.rand(batch + 3, generator=generator, device="cuda") * 1.5 + 0.2
    )
    binding.noise_stream_ids.copy_(
        torch.randint(0, 1 << 40, (batch + 3,), generator=generator, device="cuda")
    )
    binding.draw_counter_positions.copy_(
        torch.arange(length, device="cuda").expand(batch + 3, -1)
        + torch.randint(0, 9000, (batch + 3, 1), generator=generator, device="cuda")
    )
    vocab = 200_000
    candidate_ids = torch.stack(
        [
            torch.randperm(vocab, generator=generator, device="cuda")[: length * top_k]
            for _ in range(batch)
        ]
    ).view(batch, length, top_k)
    edges = (
        torch.randn(batch, length, top_k, top_k, generator=generator, device="cuda")
        * 3.0
    )
    expected = _per_step_sample_and_publish(mod, binding, candidate_ids, edges)

    path = binding.sample_and_publish(candidate_ids, edges)
    torch.cuda.synchronize()
    token_ids, slots, edge_logits, probabilities, (ids, probs, meta) = expected
    assert torch.equal(path.candidate_slots, slots)
    assert torch.equal(path.token_ids, token_ids)
    assert torch.equal(binding.candidate_ids[:batch], candidate_ids)
    assert torch.equal(binding.edge_logits[:batch], edge_logits)
    torch.testing.assert_close(
        binding.probabilities[:batch], probabilities, rtol=2e-6, atol=1e-7
    )
    assert torch.equal(store.ids, ids)
    assert torch.equal(store.meta, meta)
    torch.testing.assert_close(store.probs, probs, rtol=2e-6, atol=1e-7)

    greedy = mod.select_candidate_path(candidate_ids, edges, greedy=True)
    previous = torch.zeros(batch, dtype=torch.long, device="cuda")
    rows = torch.arange(batch, device="cuda")
    for step in range(length):
        chosen = edges[rows, step, previous].argmax(dim=-1)
        assert torch.equal(greedy.candidate_slots[:, step], chosen)
        assert torch.equal(greedy.token_ids[:, step], candidate_ids[rows, step, chosen])
        previous = chosen


def test_gpu_dflash2_ratio_matches_dense_sequential_reference_for_mixed_rows():
    mod = _dflash2()
    from spec_lossless_reference import (
        ratio_verify_reference,
        verify,
        verify_batch,
    )

    from atom.model_ops.sampler import SAMPLER_EPS
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    batch, length, vocab = 32, 3, 8
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=vocab, device="cuda"
    )
    q_row_base = torch.cat(
        (
            torch.tensor([-1], dtype=torch.int32, device="cuda"),
            torch.arange(batch - 1, dtype=torch.int32, device="cuda") * length,
        )
    )
    store = SparseQStore.allocate((2 * batch - 1) * length, vocab, "cuda")
    # The reference densifies every store row; rows nothing publishes must hold n = 0.
    store.meta.zero_()
    binding.bind_sparse_q(store, q_row_base)
    temperatures = torch.linspace(0.35, 1.8, batch, device="cuda")
    temperatures[0] = SAMPLER_EPS
    binding.temperatures.copy_(temperatures)
    binding.noise_stream_ids.copy_(torch.arange(batch, device="cuda") * 17 + 5)
    binding.draw_counter_positions.copy_(
        torch.arange(length, device="cuda").expand(batch, -1)
        + torch.arange(batch, device="cuda")[:, None] * 11
    )
    candidates = torch.arange(vocab, device="cuda").expand(batch, length, vocab)
    torch.manual_seed(127)
    edges = torch.randn(batch, length, vocab, vocab, device="cuda")
    drafts = binding.sample_and_publish(candidates, edges).token_ids.flatten()
    target_logits = torch.randn(
        batch * length, vocab, dtype=torch.bfloat16, device="cuda"
    )
    args = verify_batch(
        drafts,
        length,
        target_logits,
        temperatures,
        row_base=q_row_base,
    )
    actual_out, actual_verdict = verify(**args, q=store, step=37, block=False)
    expected_out, expected_verdict, undecided = ratio_verify_reference(
        args,
        store,
        37,
        block=False,
        noise_stream_ids=args["noise_stream_ids"],
    )
    decided = ~undecided
    torch.testing.assert_close(actual_out[decided], expected_out[decided])
    torch.testing.assert_close(actual_verdict[:, decided], expected_verdict[:, decided])
    assert int(decided.sum()) >= batch - 2


def test_gpu_dflash2_proposal_and_ratio_output_follow_target_distribution():
    mod = _dflash2()
    from spec_lossless_reference import verify, verify_batch

    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    batch, length, vocab = 4096, 2, 4
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=vocab, device="cuda"
    )
    q_row_base = torch.arange(batch, dtype=torch.int32, device="cuda") * length
    store = SparseQStore.allocate(2 * batch * length, vocab, "cuda")
    binding.bind_sparse_q(store, q_row_base)
    temperature = 0.8
    temperatures = torch.full((batch,), temperature, device="cuda")
    binding.temperatures.copy_(temperatures)
    binding.noise_stream_ids.copy_(torch.arange(batch, device="cuda") + 1009)
    binding.draw_counter_positions.copy_(
        torch.arange(length, device="cuda").expand(batch, -1) + 500
    )
    candidates = torch.arange(vocab, device="cuda").expand(batch, length, vocab)
    q_logits = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4], device="cuda"))
    edges = q_logits.expand(batch, length, vocab, vocab).contiguous()
    drafts = binding.sample_and_publish(candidates, edges).token_ids.flatten()

    target_p = torch.tensor([0.4, 0.3, 0.2, 0.1], device="cuda")
    target_logits = (target_p.log() * temperature).to(torch.bfloat16)
    args = verify_batch(
        drafts,
        length,
        target_logits.expand(batch * length, -1),
        temperatures,
        row_base=q_row_base,
    )
    out, _ = verify(**args, q=store, step=51, block=False)
    frequency = torch.bincount(out[:, 0].long(), minlength=vocab).float() / batch
    torch.testing.assert_close(frequency, target_p, rtol=0, atol=0.035)
