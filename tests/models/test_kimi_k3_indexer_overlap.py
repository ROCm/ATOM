# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A Kimi-K3 DSA layer's DCP prefill: the indexer runs its top-k all-gather and
owner filter on the model's side stream while the q path runs, and the sparse
MLA waits for them before its query gather. Here the MLA's join; the indexer's
side-stream exchange, which needs CUDA streams, is checked in
tests/gpu/models/test_kimi_k3_indexer_overlap.py."""

from types import MethodType, SimpleNamespace

import pytest
import torch
from kimi_k3_indexer_modules import stubbed_indexer_modules


@pytest.fixture
def modules():
    with stubbed_indexer_modules() as loaded:
        yield loaded


@pytest.mark.parametrize("use_qrep", [False, True])
def test_sparse_prefill_joins_the_exchange_before_its_query_gather(
    monkeypatch, use_qrep, modules
):
    calls = []
    attention_mla = modules.attention_mla
    AttentionMetaData = modules.AttentionMetaData
    monkeypatch.setattr(
        attention_mla,
        "dcp_all_gather_prefill_query_heads",
        lambda group, q, heads: calls.append("query gather") or q,
    )
    layer = SimpleNamespace(
        dcp_group=None,
        dcp_sparse_prefill_num_heads=8,
        dcp_prefill_merge_bf16_ok=True,
        _forward_prefill_mla=lambda *a, **k: calls.append("mla") or (None, None),
        _dcp_prefill_merge_out=lambda *a, **k: calls.append("merge"),
    )
    prefill = MethodType(attention_mla.MLAAttention._dcp_sparse_prefill, layer)
    md = AttentionMetaData()
    md.dcp_owned_counts = torch.zeros(4, dtype=torch.int32)
    md.index_exchange_done = SimpleNamespace(wait=lambda: calls.append("join"))
    gather = [] if use_qrep else ["query gather"]
    prefill(torch.zeros(4, 1), None, md, use_qrep=use_qrep)
    assert calls == ["join", *gather, "mla", "merge"]
    assert md.index_exchange_done is None
    calls.clear()
    prefill(torch.zeros(4, 1), None, md, use_qrep=use_qrep)
    assert calls == [*gather, "mla", "merge"]
