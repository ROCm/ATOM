# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit and GPU parity tests for MI308X (80-CU gfx942) QSA decode tuning."""

import pytest
import torch

from atom.model_ops.qwen4_exp.ops import qsa


@pytest.mark.parametrize(
    "T, kv_heads, topk, num_cu, gfx, expected",
    [
        # MI308X (80 CU, gfx942) decode/verify sweet spot
        (64, 1, 2048, 80, "gfx942", 16),   # base_ctas=64 -> 16 (grid=1024)
        (128, 1, 2048, 80, "gfx942", 8),   # base_ctas=128 -> 8 (grid=1024)
        (128, 2, 2048, 80, "gfx942", 8),   # base_ctas=256 -> 8 (grid=2048)
        (256, 2, 2048, 80, "gfx942", 8),   # base_ctas=512 -> 8 (grid=4096)
        (512, 2, 2048, 80, "gfx942", 4),   # base_ctas=1024 -> 4 (grid=4096)
        # Small T<=16 or topk<1024 falls back to generic formula
        (4, 2, 2048, 80, "gfx942", 32),
        (128, 2, 512, 80, "gfx942", 1),
        # Non-MI308X GPUs (MI300X 304 CU, MI355X gfx950) keep generic formula
        (128, 2, 2048, 304, "gfx942", 4),
        (128, 2, 2048, 80, "gfx950", 1),
    ],
)
def test_kv_splits_heuristic_mi308x_and_others(
    monkeypatch, T, kv_heads, topk, num_cu, gfx, expected
):
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: gfx)
    assert qsa._kv_splits_heuristic(T, kv_heads, topk, num_cu=num_cu) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_qsa_sparse_paged_gqa_split_k_and_l1_parity():
    torch.manual_seed(0)
    device = "cuda"
    num_tokens, num_heads, kv_heads, head_dim = 32, 16, 2, 256
    page_size, num_pages, topk = 64, 64, 1024
    num_reqs = 8

    q = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    k_cache = torch.randn(num_pages, page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    v_cache = torch.randn(num_pages, page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(num_reqs, -1)
    token_to_request = torch.arange(num_tokens, dtype=torch.int32, device=device) % num_reqs
    # Valid logical positions within each request's 8*64=512 tokens, plus -1 padding
    valid_len = (num_pages // num_reqs) * page_size
    logical_indices = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=device)
    logical_indices[:, :valid_len] = torch.arange(valid_len, dtype=torch.int32, device=device)[None, :]
    scale = head_dim**-0.5

    out_split8 = qsa.qsa_sparse_paged_gqa(
        q, k_cache, v_cache, logical_indices, block_table, token_to_request, scale, kv_splits=8
    )
    out_split1 = qsa.qsa_sparse_paged_gqa(
        q, k_cache, v_cache, logical_indices, block_table, token_to_request, scale, kv_splits=1
    )
    torch.testing.assert_close(out_split8, out_split1, atol=1.5e-2, rtol=1.5e-2)
