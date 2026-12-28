# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU parity tests for MI308X (80-CU gfx942) QSA decode split-K and L1 KV caching."""

import pytest
import torch

from atom.model_ops.qwen4_exp.ops import qsa


@pytest.mark.parametrize(
    "num_tokens, expected_splits",
    [(17, 16), (32, 16), (33, 8), (128, 8), (256, 8), (257, 4), (512, 4)],
)
def test_qsa_sparse_paged_gqa_split_k_and_l1_parity(
    monkeypatch, num_tokens, expected_splits
):
    """Exercise all split buckets, including small four-warp grids and masks.

    Compare automatic tuning with the same split count without L1, the generic
    occupancy count without L1, and unsplit attention on identical inputs.
    """
    torch.manual_seed(num_tokens)
    device = "cuda"
    num_heads, kv_heads, head_dim = 16, 2, 256
    page_size, topk = 64, 2048
    num_reqs = (num_tokens + 3) // 4
    num_pages = num_reqs * (topk // page_size)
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
    v_cache = torch.randn_like(k_cache) * 0.2
    block_table = (
        torch.randperm(num_pages, device=device).to(torch.int32).view(num_reqs, -1)
    )
    token_to_request = torch.arange(num_tokens, dtype=torch.int32, device=device) // 4
    token_to_request[-1] = -1
    logical_indices = (
        torch.arange(topk, dtype=torch.int32, device=device)
        .expand(num_tokens, -1)
        .contiguous()
    )
    # Empty rows/partitions and non-tile-aligned tails must reduce correctly.
    logical_indices[0] = -1
    logical_indices[1, 65:] = -1
    logical_indices[2, 1025:] = -1

    real_kernel = qsa._sparse_paged_gqa
    force_l1_off = False
    automatic_launches = 0

    class _CachePolicyKernel:
        def __getitem__(self, grid):
            launcher = real_kernel[grid]

            def _call(*args, **kwargs):
                nonlocal automatic_launches
                if not force_l1_off:
                    # Observe the actual auto-dispatch before any baseline override.
                    # Expected buckets are explicit above, not computed by the policy.
                    assert kwargs["USE_L1_KV"] is True
                    assert kwargs["KV_SPLITS"] == expected_splits
                    assert grid[2] == expected_splits
                    automatic_launches += 1
                if force_l1_off:
                    kwargs["USE_L1_KV"] = False
                return launcher(*args, **kwargs)

            return _call

    monkeypatch.setattr(qsa, "_sparse_paged_gqa", _CachePolicyKernel())
    # Exercise MI308X policy even when GPU CI uses another supported device.
    monkeypatch.setattr(qsa, "get_cu_num", lambda: 80)
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(qsa, "_is_gfx1250", lambda: False)

    def attention(kv_splits=None):
        return qsa.qsa_sparse_paged_gqa(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_request,
            num_decode_requests=num_reqs,
            kv_splits=kv_splits,
        )

    automatic = attention()
    assert automatic_launches == 1
    generic_splits = qsa._kv_splits_heuristic(num_tokens, kv_heads, topk)
    force_l1_off = True
    for splits in sorted({1, generic_splits, expected_splits}):
        baseline = attention(splits)
        torch.testing.assert_close(automatic, baseline, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(automatic[0], torch.zeros_like(automatic[0]))
    torch.testing.assert_close(automatic[-1], torch.zeros_like(automatic[-1]))
