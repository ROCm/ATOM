# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TP-global candidate selection without a full-vocabulary all-gather."""

from __future__ import annotations

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from tests.dflash2_reference import local_topk, merge_gathered_topk


def _stable_topk_select(
    values,
    k,
    *,
    tie=None,
    sorted=True,
    return_value=True,
    output_idx=None,
    **_kwargs,
):
    assert tie == "low"
    assert sorted is True
    assert return_value is True
    # As aiter: k > 1 is served on float32 only, and rows must be dense.
    assert values.dtype == torch.float32 or k == 1
    assert values.stride(-1) == 1
    order = torch.argsort(values, dim=-1, descending=True, stable=True)[..., :k]
    selected = torch.gather(values, -1, order)
    indices = order.to(torch.int32)
    if output_idx is not None:
        output_idx.copy_(indices)
        indices = output_idx
    return selected, indices


def _local_pack(shard, start, true_vocab, k):
    global_ids = torch.arange(
        start,
        start + shard.shape[-1],
        dtype=torch.int64,
        device=shard.device,
    )
    valid = global_ids < true_vocab
    masked = shard.float().masked_fill(~valid, -torch.inf)
    values, indices = _stable_topk_select(masked, k, tie="low")
    ids = indices.to(torch.int64) + start
    id_order = torch.argsort(ids, dim=-1)
    ids = torch.gather(ids, -1, id_order)
    values = torch.gather(values, -1, id_order)
    return torch.stack((values, ids.to(torch.int32).view(torch.float32)), dim=-1)


def _head(embed_head, shard, *, rank, world, true_vocab, group):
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


def _count_topk_select(monkeypatch, embed_head):
    calls = []

    def select(values, k, **kwargs):
        calls.append(tuple(values.shape))
        return _stable_topk_select(values, k, **kwargs)

    monkeypatch.setattr(embed_head, "topk_select", select)
    return calls


# tp1_max=0 sends TP1 through ``topk_select``, the branch that serves TP1 once
# rows x vocab passes ``_VOCAB_TOPK_TP1_MAX`` and owns the padding mask there.
@pytest.mark.parametrize("world,tp1_max", [(1, None), (1, 0), (2, None), (4, None)])
@pytest.mark.parametrize("top_k", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tp_global_topk_matches_full_reference_with_padding_ties_and_rows(
    monkeypatch, world, tp1_max, top_k, dtype
):
    with atom_under_stubs() as load:
        embed_head = load("atom.model_ops.embed_head")
    selects = _count_topk_select(monkeypatch, embed_head)
    if tp1_max is not None:
        monkeypatch.setattr(embed_head, "_VOCAB_TOPK_TP1_MAX", tp1_max)
    monkeypatch.setattr(embed_head, "local_topk", local_topk)
    monkeypatch.setattr(embed_head, "merge_gathered_topk", merge_gathered_topk)
    monkeypatch.setattr(embed_head.envs, "ATOM_USE_CUSTOM_ALL_GATHER", True)

    rows, local_width = 3, 40
    true_vocab = world * local_width - 3
    full = torch.arange(rows * world * local_width, dtype=torch.float32).view(
        rows, world * local_width
    )
    for rank in range(world):
        begin = rank * local_width + 4
        full[:, begin : begin + 4] = 1234
    # Ties span ranks and must resolve to the lowest exact global IDs.
    full[:, true_vocab:] = 1e9  # padded columns must never become candidates.
    full = full.to(dtype)
    shards = [
        full[:, rank * local_width : (rank + 1) * local_width].contiguous()
        for rank in range(world)
    ]
    packs = [
        _local_pack(shard, rank * local_width, true_vocab, top_k)
        for rank, shard in enumerate(shards)
    ]
    gathered_inputs = []

    class Group:
        def all_gather(self, packed, *, dim, use_custom):
            assert dim == 0
            assert use_custom is True
            assert packed.shape == (rows, top_k, 2)
            gathered_inputs.append(tuple(packed.shape))
            return torch.cat(packs, dim=0)

    group = Group()
    monkeypatch.setattr(embed_head, "get_tp_group", lambda: group)

    for rank, shard in enumerate(shards):
        head = _head(
            embed_head,
            shard,
            rank=rank,
            world=world,
            true_vocab=true_vocab,
            group=group,
        )
        ids, values = head.global_topk_candidates(torch.empty(rows, 1), top_k)
        reference = full[:, :true_vocab].float()
        ref_order = torch.argsort(reference, dim=-1, descending=True, stable=True)[
            :, :top_k
        ]
        ref_values = torch.gather(reference, -1, ref_order)
        assert ids.dtype == torch.long
        assert values.dtype == torch.float32
        torch.testing.assert_close(ids, ref_order)
        torch.testing.assert_close(values, ref_values)
        assert torch.all(ids < true_vocab)

    if world == 1:
        assert gathered_inputs == []
    else:
        assert gathered_inputs == [(rows, top_k, 2)] * world
    assert selects == ([(rows, local_width)] if tp1_max == 0 else [])


def test_minimax_shape_exchanges_candidates_not_full_vocab(monkeypatch):
    with atom_under_stubs() as load:
        embed_head = load("atom.model_ops.embed_head")
    monkeypatch.setattr(embed_head, "local_topk", local_topk)
    monkeypatch.setattr(embed_head, "merge_gathered_topk", merge_gathered_topk)
    monkeypatch.setattr(embed_head.envs, "ATOM_USE_CUSTOM_ALL_GATHER", True)

    rows, world, top_k, vocab = 56, 4, 32, 200064
    local_width = vocab // world
    shard = torch.randn(rows, local_width, dtype=torch.bfloat16)
    gathered = {}

    class Group:
        def all_gather(self, packed, *, dim, use_custom):
            gathered["shape"] = tuple(packed.shape)
            gathered["elements"] = packed.numel() * world
            gathered["bytes"] = packed.numel() * packed.element_size() * world
            return packed.repeat(world, 1, 1)

    monkeypatch.setattr(embed_head, "get_tp_group", lambda: Group())
    head = _head(
        embed_head,
        shard,
        rank=0,
        world=world,
        true_vocab=vocab,
        group=None,
    )
    ids, values = head.global_topk_candidates(torch.empty(rows, 1), top_k)
    assert ids.shape == values.shape == (rows, top_k)
    assert gathered["shape"] == (rows, top_k, 2)
    assert gathered["elements"] == rows * world * top_k * 2
    assert gathered["bytes"] == 57_344
    assert gathered["elements"] < rows * vocab // 100


@pytest.mark.parametrize("tp1_max", [None, 0])
def test_qwen_topk16_tp1_preserves_low_id_ties(monkeypatch, tp1_max):
    with atom_under_stubs() as load:
        embed_head = load("atom.model_ops.embed_head")
    selects = _count_topk_select(monkeypatch, embed_head)
    if tp1_max is not None:
        monkeypatch.setattr(embed_head, "_VOCAB_TOPK_TP1_MAX", tp1_max)
    monkeypatch.setattr(embed_head, "local_topk", local_topk)
    monkeypatch.setattr(embed_head, "merge_gathered_topk", merge_gathered_topk)
    shard = torch.zeros(7, 64, dtype=torch.bfloat16)
    shard[:, :20] = 5
    head = _head(
        embed_head,
        shard,
        rank=0,
        world=1,
        true_vocab=64,
        group=None,
    )
    ids, values = head.global_topk_candidates(torch.empty(7, 1), 16)
    torch.testing.assert_close(ids, torch.arange(16).expand(7, -1))
    assert values.dtype == torch.float32
    assert torch.all(values == 5)
    assert selects == ([(7, 64)] if tp1_max == 0 else [])
