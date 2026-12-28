# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""A token id outside the table reads a zero row through the masked Triton
embedding kernel (the motivation: tests/test_embedding_out_of_range_ids.py).

`embed_head` is imported inside the test: aiter probes the GPU arch at import,
so a module-level import would fail collection on a host without a visible
GPU."""

from types import SimpleNamespace

import torch


def test_tp1_reads_a_zero_row_for_an_id_outside_the_table(monkeypatch):
    from atom.model_ops import embed_head

    monkeypatch.setattr(
        embed_head,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    vocab, hidden = 1000, 7168
    embedding = embed_head.VocabParallelEmbedding(vocab, hidden)
    weight = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda")
    embedding.weight.data = weight
    ids = torch.tensor(
        [5, -1, vocab, 7, vocab + 1000, 0, vocab - 1], dtype=torch.int32, device="cuda"
    )

    out = embedding(ids)

    inside = (ids >= 0) & (ids < vocab)
    assert torch.equal(out[inside], weight[ids[inside].long()])
    assert not out[~inside].any()
