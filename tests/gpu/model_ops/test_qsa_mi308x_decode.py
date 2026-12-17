# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU parity tests for MI308X (80-CU gfx942) QSA decode split-K and L1 KV caching."""

import torch

from atom.model_ops.qwen4_exp.ops import qsa


def test_qsa_sparse_paged_gqa_split_k_and_l1_parity(monkeypatch):
    """Compare automatic MI308X L1-on BF16 decode (128 rows -> split-K=8,
    2-warp config) against forced L1-off (split-K=1 and split-K=8) outputs."""
    torch.manual_seed(0)
    device = "cuda"
    num_tokens, num_heads, kv_heads, head_dim = 128, 16, 2, 256
    page_size, num_pages, topk = 64, 256, 1024
    num_reqs = 32
    q = (
        torch.randn(
            num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        * 0.2
    )
    k_cache = (
        torch.randn(
            num_pages,
            page_size,
            kv_heads,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    )
    v_cache = (
        torch.randn(
            num_pages,
            page_size,
            kv_heads,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        num_reqs, -1
    )
    token_to_request = (
        torch.arange(num_tokens, dtype=torch.int32, device=device) % num_reqs
    )
    valid_len = (num_pages // num_reqs) * page_size
    logical_indices = torch.full(
        (num_tokens, topk), -1, dtype=torch.int32, device=device
    )
    logical_indices[:, :valid_len] = torch.arange(
        valid_len, dtype=torch.int32, device=device
    )[None, :]
    scale = head_dim**-0.5

    recorded = []
    real_kernel = qsa._qsa_sparse_paged_gqa_kernel

    class _SpyKernel:
        def __getitem__(self, grid):
            launcher = real_kernel[grid]

            def _call(*args, **kwargs):
                recorded.append(
                    (kwargs["USE_L1_KV"], kwargs["KV_SPLITS"], kwargs["num_warps"])
                )
                return launcher(*args, **kwargs)

            return _call

    monkeypatch.setattr(qsa, "_qsa_sparse_paged_gqa_kernel", _SpyKernel())
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(qsa, "_is_gfx1250", lambda: False)

    # Automatic MI308X (80 CU, gfx942) BF16 decode: selects split-K=8, num_warps=2, L1-on
    monkeypatch.setattr(qsa, "get_cu_num", lambda: 80)
    out_l1_on_split8 = qsa.qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        scale,
        num_decode_requests=num_reqs,
    )
    # Forced L1-off: non-MI308X (304 CU, gfx942) BF16 decode
    monkeypatch.setattr(qsa, "get_cu_num", lambda: 304)
    out_l1_off_split8 = qsa.qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        scale,
        num_decode_requests=num_reqs,
        kv_splits=8,
    )
    out_l1_off_split1 = qsa.qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        scale,
        num_decode_requests=num_reqs,
        kv_splits=1,
    )

    assert recorded == [(True, 8, 2), (False, 8, 4), (False, 1, 4)]
    torch.testing.assert_close(
        out_l1_on_split8, out_l1_off_split8, atol=1.5e-2, rtol=1.5e-2
    )
    torch.testing.assert_close(
        out_l1_on_split8, out_l1_off_split1, atol=1.5e-2, rtol=1.5e-2
    )
