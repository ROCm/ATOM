# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``peer_embedding.peer_embedding_fits``: whether a runner's group can read
its model's embedding as one gather from every rank's vocab shard. It decides
both the V4.1 mono runner's bind (``_bind_embedding``) and its preload's keys
(``runner_aot.runner_keys``), so each of its terms failing alone refuses."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            peer_embedding=load("atom.model_ops.peer_embedding"),
            embed_head=load("atom.model_ops.embed_head"),
        )


def _model(modules, tp_size=4, dtype=torch.bfloat16, vocab_parallel=True):
    """A loaded model whose embedding is a ``VocabParallelEmbedding`` over
    ``tp_size`` ranks (made without its TP group), or a plain one."""
    if vocab_parallel:
        kind = modules.embed_head.VocabParallelEmbedding
        embed = kind.__new__(kind)
        torch.nn.Module.__init__(embed)
        embed.weight = torch.nn.Parameter(
            torch.zeros(2, 4, dtype=dtype), requires_grad=False
        )
    else:
        embed = torch.nn.Embedding(8, 4, dtype=dtype)
    embed.tp_size = tp_size
    return SimpleNamespace(embed=embed)


def test_a_bf16_vocab_parallel_embedding_over_the_tp_ranks_fits(modules):
    assert modules.peer_embedding.peer_embedding_fits(_model(modules), 4, 1)


@pytest.mark.parametrize(
    "embedding, tp, dp",
    [
        ({"vocab_parallel": False}, 4, 1),
        ({"tp_size": 8}, 4, 1),  # sharded over ranks other than the runner's
        ({"tp_size": 1}, 1, 1),  # one rank: no peer to read
        ({}, 4, 2),
        ({"dtype": torch.float16}, 4, 1),
    ],
    ids=["not_vocab_parallel", "other_tp", "one_rank", "dp_attention", "fp16_rows"],
)
def test_each_term_alone_refuses(modules, embedding, tp, dp):
    model = _model(modules, **embedding)
    assert not modules.peer_embedding.peer_embedding_fits(model, tp, dp)
