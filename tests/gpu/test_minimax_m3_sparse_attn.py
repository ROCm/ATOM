# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Empty and fully masked blocks in MiniMax M3 Triton sparse attention."""

import pytest
import torch

from atom.model_ops.minimax_m3.sparse_attn import (
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)
from atom.plugin.sglang.attention_backend.minimax_m3_sparse import (
    minimax_m3_sparse_attn_decode_split_kv,
    minimax_m3_sparse_attn_split_kv,
)


def _i32(data):
    return torch.tensor(data, device="cuda", dtype=torch.int32)


def _inputs(rows):
    # Equal scores give a uniform mean. They are negative enough to underflow
    # if a masked first block incorrectly leaves a running maximum of zero.
    q = torch.ones((rows, 16, 128), device="cuda", dtype=torch.bfloat16)
    kv = q.new_full((2, 2, 128, 1, 128), -16.0)
    kv[0, 1].fill_(0.5)
    kv[1, 1].fill_(2.0)
    return q, kv, torch.full_like(q, float("nan"))


@pytest.mark.parametrize("split_kv", [False, True], ids=["packed", "split"])
def test_prefill_masked_blocks_and_empty_selection(split_kv):
    # Positions 124..128. Block 1 becomes visible only on the last row.
    q, kv, out = _inputs(5)
    topk = _i32([[[1, 0], [0, 1], [1, -1], [-1, -1], [1, -1]]])
    attend = minimax_m3_sparse_attn_split_kv if split_kv else minimax_m3_sparse_attn
    cache = (kv[:, 0], kv[:, 1]) if split_kv else (kv,)
    attend(
        q,
        *cache,
        topk,
        _i32([[0, 1]]),
        cu_seqlens_q=_i32([0, 5]),
        seq_lens=_i32([129]),
        prefix_lens=_i32([124]),
        max_query_len=5,
        num_kv_heads=1,
        sm_scale=q.shape[-1] ** -0.5,
        output=out,
    )
    expected = q.new_tensor([0.5, 0.5, 0.0, 0.0, 2.0])
    torch.testing.assert_close(out, expected[:, None, None].expand_as(out))


@pytest.mark.parametrize("split_kv", [False, True], ids=["packed", "split"])
def test_decode_empty_and_nonempty_chunks(split_kv):
    # Two chunks per row. The last row averages 128 values of 0.5 and 64 of 2.
    q, kv, out = _inputs(4)
    topk = _i32([[[-1, -1], [0, -1], [1, 0], [0, 1]]])
    attend = (
        minimax_m3_sparse_attn_decode_split_kv
        if split_kv
        else minimax_m3_sparse_attn_decode
    )
    cache = (kv[:, 0], kv[:, 1]) if split_kv else (kv,)
    attend(
        q,
        *cache,
        topk,
        _i32([[0, 1]] * 4),
        seq_lens=_i32([0, 128, 128, 192]),
        num_kv_heads=1,
        sm_scale=q.shape[-1] ** -0.5,
        output=out,
    )
    expected = q.new_tensor([0.0, 0.5, 0.5, 1.0])
    torch.testing.assert_close(out, expected[:, None, None].expand_as(out))
