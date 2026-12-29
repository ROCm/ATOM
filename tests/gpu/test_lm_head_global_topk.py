# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU coverage for TP-global candidate selection."""

from __future__ import annotations

import importlib

import pytest
import torch
from dflash2_reference import local_topk as reference_local_topk
from dflash2_reference import (
    merge_gathered_topk as reference_merge_gathered_topk,
)
from torch import nn


def _head(embed_head, shard, *, rank, world, true_vocab):
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    nn.Module.__init__(head)
    head.tp_size = world
    head.tp_rank = rank
    head.num_embeddings = true_vocab
    head.num_embeddings_per_partition = shard.shape[-1]
    head.vocab_start_idx = rank * shard.shape[-1]
    head.vocab_end_idx = head.vocab_start_idx + shard.shape[-1]
    head.local_logits = lambda _hidden: shard
    return head


def test_global_topk_tp1_replays_in_stable_graph_storage():
    embed_head = importlib.import_module("atom.model_ops.embed_head")
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    nn.Module.__init__(head)
    head.tp_size = 1
    head.tp_rank = 0
    head.num_embeddings = 128
    head.num_embeddings_per_partition = 128
    head.vocab_start_idx = 0
    head.vocab_end_idx = 128
    logits = torch.randn(7, 128, dtype=torch.bfloat16, device="cuda")
    head.local_logits = lambda _hidden: logits
    hidden = torch.empty(7, 1, device="cuda")
    head.global_topk_candidates(hidden, 32)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, values = head.global_topk_candidates(hidden, 32)
    id_ptr, value_ptr = ids.data_ptr(), values.data_ptr()
    first = ids.clone()
    logits.neg_()
    graph.replay()
    torch.cuda.synchronize()
    assert ids.data_ptr() == id_ptr
    assert values.data_ptr() == value_ptr
    assert not torch.equal(ids, first)


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("top_k", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_vocab_topk_orders_by_logit_then_lowest_global_id(
    monkeypatch, world, top_k, dtype
):
    """Match stable full-vocabulary ordering without selecting padding."""
    embed_head = importlib.import_module("atom.model_ops.embed_head")
    vocab_topk = importlib.import_module("atom.model_ops.vocab_topk")
    torch.manual_seed(world * top_k)
    rows, width = 5, 2500
    true_vocab = world * width - 3
    full = torch.randn(rows, world * width, device="cuda").mul(4)
    for rank in range(world):
        full[:, rank * width + 4 : rank * width + 12] = 30
    full[:, true_vocab:] = 1e4
    full[1] = 7
    full[2] = -0.0
    full[2, ::7] = 0.0
    full = full.to(dtype)
    shards = [
        full[:, rank * width : (rank + 1) * width].contiguous() for rank in range(world)
    ]
    pairs = [
        vocab_topk.local_topk(shard, top_k, rank * width, true_vocab, True)
        for rank, shard in enumerate(shards)
    ]

    class Group:
        def all_gather(self, packed, *, dim, use_custom):
            assert dim == 0 and packed.shape == (rows, top_k, 2)
            assert packed.dtype == torch.float32
            return torch.cat(pairs, dim=0)

    monkeypatch.setattr(embed_head, "get_tp_group", lambda: Group())
    reference = full[:, :true_vocab].float()
    order = torch.argsort(reference, dim=-1, descending=True, stable=True)[:, :top_k]
    for rank, shard in enumerate(shards):
        head = _head(embed_head, shard, rank=rank, world=world, true_vocab=true_vocab)
        ids, values = head.global_topk_candidates(torch.empty(rows, 1), top_k)
        assert ids.dtype == torch.long and values.dtype == torch.float32
        assert torch.equal(ids, order)
        assert torch.equal(values, torch.gather(reference, -1, order))


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("top_k", [4, 16])
def test_gpu_vocab_topk_matches_the_cpu_reference_on_special_values(world, top_k):
    """The tests' CPU ordering (`dflash2_reference.local_topk` and
    `merge_gathered_topk`) is the kernels' on the same rows: NaN below -inf,
    ties by lowest id, -0.0 as 0.0, and padding excluded."""
    torch.manual_seed(world + top_k)
    rows, width = 6, 40
    true_vocab = world * width - 3
    full = torch.randn(rows, world * width).mul(2).round()  # many ties
    full[0, ::3] = torch.nan
    full[1, ::2] = -torch.inf
    full[1, 1::4] = torch.nan
    full[2] = -0.0
    full[2, ::5] = 0.0
    full[3] = torch.nan
    full[4, : world * width // 2] = -torch.inf
    full[:, true_vocab:] = 1e4
    shards = [full[:, r * width : (r + 1) * width].contiguous() for r in range(world)]

    def merged(local, merge, move):
        pairs = [
            local(move(shard), top_k, rank * width, true_vocab, True)
            for rank, shard in enumerate(shards)
        ]
        return merge(torch.cat(pairs, dim=0), world, top_k)

    expected_ids, expected_values = merged(
        reference_local_topk, reference_merge_gathered_topk, lambda shard: shard
    )
    vocab_topk = importlib.import_module("atom.model_ops.vocab_topk")
    ids, values = merged(
        vocab_topk.local_topk,
        vocab_topk.merge_gathered_topk,
        lambda shard: shard.cuda(),
    )

    assert torch.equal(ids.cpu(), expected_ids)
    torch.testing.assert_close(
        values.cpu(), expected_values, rtol=0, atol=0, equal_nan=True
    )
