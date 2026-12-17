# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU host tests for MI308X (80-CU gfx942) QSA decode tuning and gating."""

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qsa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


@pytest.mark.parametrize(
    "T, kv_heads, topk, num_cu, gfx, is_decode, kv_fp8, expected",
    [
        # MI308X (80 CU, gfx942) BF16 decode/verify sweet spot
        (64, 1, 2048, 80, "gfx942", True, False, 16),  # base_ctas=64 -> 16 (grid=1024)
        (128, 1, 2048, 80, "gfx942", True, False, 8),  # base_ctas=128 -> 8 (grid=1024)
        (128, 2, 2048, 80, "gfx942", True, False, 8),  # base_ctas=256 -> 8 (grid=2048)
        (256, 2, 2048, 80, "gfx942", True, False, 8),  # base_ctas=512 -> 8 (grid=4096)
        (512, 2, 2048, 80, "gfx942", True, False, 4),  # base_ctas=1024 -> 4 (grid=4096)
        # Small T<=16 or topk<1024 falls back to generic formula
        (4, 2, 2048, 80, "gfx942", True, False, 32),
        (128, 2, 512, 80, "gfx942", True, False, 1),
        # Prefill on MI308X keeps generic formula (avoids large partial_out allocation)
        (16384, 2, 2048, 80, "gfx942", False, False, 1),
        (128, 2, 2048, 80, "gfx942", False, False, 1),
        # FP8 KV decode on MI308X keeps generic formula
        (128, 2, 2048, 80, "gfx942", True, True, 1),
        # Non-MI308X GPUs (MI300X 304 CU, MI355X gfx950, gfx1250) keep generic formula
        (128, 2, 2048, 304, "gfx942", True, False, 4),
        (128, 2, 2048, 80, "gfx950", True, False, 1),
        (128, 2, 2048, 80, "gfx1250", True, False, 1),
    ],
)
def test_kv_splits_heuristic_mi308x_and_others(
    qsa, monkeypatch, T, kv_heads, topk, num_cu, gfx, is_decode, kv_fp8, expected
):
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: gfx)
    assert (
        qsa._kv_splits_heuristic(
            T,
            kv_heads,
            topk,
            num_cu=num_cu,
            is_decode=is_decode,
            kv_fp8=kv_fp8,
        )
        == expected
    )


@pytest.mark.parametrize(
    "num_cu, gfx, num_decode_requests, kv_fp8, expect_l1, expect_splits",
    [
        # MI308X BF16 decode/verify: L1 enabled and MI308X split-K=8
        (80, "gfx942", 8, False, True, 8),
        # Native prefill (num_decode_requests=None): L1 disabled and generic splits
        (80, "gfx942", None, False, False, 1),
        # FP8 KV decode: L1 disabled and generic splits
        (80, "gfx942", 8, True, False, 1),
        # MI300X (304 CU gfx942): L1 disabled and generic splits (304*4 // 256 = 4)
        (304, "gfx942", 8, False, False, 4),
        # MI355X (gfx950): L1 disabled and generic splits
        (80, "gfx950", 8, False, False, 1),
        # gfx1250 portable fallback: L1 disabled and generic splits
        (80, "gfx1250", 8, False, False, 1),
    ],
    ids=[
        "mi308x-bf16-decode",
        "mi308x-bf16-prefill",
        "mi308x-fp8-decode",
        "mi300x-bf16-decode",
        "mi355x-bf16-decode",
        "gfx1250-bf16-decode",
    ],
)
def test_qsa_sparse_paged_gqa_mi308x_launch_gating(
    qsa,
    monkeypatch,
    num_cu,
    gfx,
    num_decode_requests,
    kv_fp8,
    expect_l1,
    expect_splits,
):
    """Mock kernel launch to verify USE_L1_KV and KV_SPLITS gating."""
    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((grid, kwargs))

            return _launch

    monkeypatch.setattr(qsa, "_qsa_sparse_paged_gqa_kernel", _FakeKernel())
    monkeypatch.setattr(qsa, "reduce_split_k", lambda *a, **kw: None)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: num_cu)
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(qsa, "_is_gfx1250", lambda: False)
    monkeypatch.setattr(qsa, "FP8_DTYPE", torch.float8_e4m3fn)
    monkeypatch.setattr(
        qsa.triton,
        "next_power_of_2",
        lambda n: 1 << (max(int(n), 1) - 1).bit_length(),
    )

    tokens, heads, kv_heads, dim = 128, 16, 2, 256
    pages, page_size, topk, reqs = 8, 64, 2048, 8
    q = torch.empty(tokens, heads, dim, dtype=torch.bfloat16)
    if kv_fp8:
        k_cache = torch.empty(
            pages, page_size, kv_heads, dim, dtype=torch.float8_e4m3fn
        )
        v_cache = torch.empty(
            pages, page_size, kv_heads, dim, dtype=torch.float8_e4m3fn
        )
        k_scale = torch.ones(pages, page_size, kv_heads, dtype=torch.float32)
        v_scale = torch.ones(pages, page_size, kv_heads, dtype=torch.float32)
    else:
        k_cache = torch.empty(pages, page_size, kv_heads, dim, dtype=torch.bfloat16)
        v_cache = torch.empty(pages, page_size, kv_heads, dim, dtype=torch.bfloat16)
        k_scale = v_scale = None
    logical_indices = torch.zeros(tokens, topk, dtype=torch.int32)
    block_table = torch.zeros(reqs, pages, dtype=torch.int32)
    token_to_request = torch.zeros(tokens, dtype=torch.int32)

    qsa.qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        num_decode_requests=num_decode_requests,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    assert len(launched) == 1
    grid, kwargs = launched[0]
    assert kwargs["USE_L1_KV"] is expect_l1
    assert kwargs["KV_SPLITS"] == expect_splits
    assert grid[2] == expect_splits
