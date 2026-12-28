# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3.1's NVFP4 index page as the AITER attention builder allocates it:
one 9216-byte uint8 page, 128 wide. The pool, page and refusal tests that need
no GPU stack are in tests/test_minimax_m3_nvfp4_cache.py.
"""

import types

import pytest
import torch

from atom.model_ops.minimax_m3.nvfp4_pages import INDEX_PAGE_BYTES


def test_nvfp4_index_cache_is_one_9216_byte_uint8_page():
    from atom.model_ops.attentions import aiter_attention as mod

    b = object.__new__(mod.AiterAttentionMetadataBuilder)
    b.block_size = 128
    b._has_sparse_attention = True
    b.row_counts = lambda: {mod.INDEX_ROWS: 3}
    cfg = types.SimpleNamespace(
        index_cache_dtype="nvfp4",
        hf_config=types.SimpleNamespace(
            sparse_attention_config={"sparse_index_dim": 128}
        ),
    )
    b.model_runner = types.SimpleNamespace(config=cfg)
    assert b._index_cache_spec(128) == (
        3,
        (INDEX_PAGE_BYTES,),
        torch.uint8,
        (-1, INDEX_PAGE_BYTES),
    )
    with pytest.raises(ValueError, match="NVFP4 index cache is 128-wide"):
        b._index_cache_spec(256)
