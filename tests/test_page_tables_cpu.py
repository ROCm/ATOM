# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MHA paged kernels read the builder's ``page_tables`` (kernel pages)
whenever it publishes one, and ``block_tables`` otherwise. With
``--block-size 64`` over 16-token pages the scheduler-block table points
each 64-token block at the wrong 16-token page; the expansion itself is
pinned under the interpreter in
tests/compile_only/test_page_tables_interpret.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def mha():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attention_mha")


def test_paged_kernels_read_page_tables_when_published(mha):
    blocks = torch.tensor([[1, 2]], dtype=torch.int32)
    pages = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.int32)
    pick = mha.PagedAttentionImpl._page_tables
    assert pick(SimpleNamespace(block_tables=blocks, page_tables=pages)) is pages
    assert pick(SimpleNamespace(block_tables=blocks)) is blocks
    assert pick(SimpleNamespace(block_tables=blocks, page_tables=None)) is blocks


class _Buf:
    def __init__(self, t):
        self.gpu = t

    def copy_to_gpu(self, n):
        return self.gpu[:n]


@pytest.fixture
def gdn():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.gdn_attn")


@pytest.mark.parametrize("ratio", [1, 4])
def test_gdn_decode_graph_is_captured_on_the_refreshed_page_tables(gdn, ratio):
    """The GDN builder builds its own capture metadata: a graph captured without
    `page_tables` would replay on the scheduler-block table that eager decode
    no longer reads."""
    bs, cols = 2, 8
    var = {
        name: _Buf(torch.zeros(64, dtype=torch.int32))
        for name in ("slot_mapping", "context_lens", "cu_seqlens_q", "kv_indptr")
    }
    var["kv_indices"] = _Buf(torch.zeros(64, dtype=torch.int32))
    var["block_tables"] = _Buf(torch.zeros((4, cols), dtype=torch.int32))
    var["positions"] = _Buf(torch.zeros(64, dtype=torch.int64))
    var["max_qlen"] = 1
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars=var, config=SimpleNamespace(max_model_len=cols * 64)
    )
    builder.block_size = 16
    builder._muse_page_tables = (
        torch.zeros((4, cols * ratio), dtype=torch.int32) if ratio > 1 else None
    )
    builder._build_gdn_capture_metadata = lambda n: None
    builder.refresh_flydsl_plan = lambda *a, **k: None

    meta, _ = builder.build_for_cudagraph_capture(bs)

    pages = getattr(meta, "page_tables", None)
    if ratio == 1:
        assert pages is None
    else:
        assert pages.data_ptr() == builder._muse_page_tables.data_ptr()
        assert tuple(pages.shape) == (bs, cols * ratio)
