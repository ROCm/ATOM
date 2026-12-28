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
