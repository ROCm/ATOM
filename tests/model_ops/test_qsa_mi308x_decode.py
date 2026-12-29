# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host policy boundaries and CPU public-entry launch gating; GPU parity lives in tests/gpu."""

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qsa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


@pytest.mark.parametrize(
    "num_tokens, kv_heads, topk, num_cu, mi308x_decode, expected",
    [
        (16, 2, 2051, 80, True, 8),
        (32, 2, 2051, 80, True, 4),
        (33, 2, 2051, 80, True, 8),
        (64, 1, 2051, 80, True, 4),
        (65, 1, 2051, 80, True, 8),
        (128, 1, 2051, 80, True, 8),
        (128, 2, 2051, 80, True, 8),
        (256, 2, 2051, 80, True, 8),
        (257, 2, 2051, 80, True, 4),
        (512, 2, 2051, 80, True, 4),
        (4, 2, 2051, 80, True, 32),
        (128, 2, 511, 80, True, 1),
        (128, 2, 512, 80, True, 1),
        (128, 2, 1023, 80, True, 1),
        (128, 2, 1024, 80, True, 8),
        (16384, 2, 2051, 80, False, 1),
        (128, 2, 2051, 80, False, 1),
        (128, 2, 2051, 304, False, 4),
    ],
)
def test_kv_splits_heuristic_mi308x_and_others(
    qsa, num_tokens, kv_heads, topk, num_cu, mi308x_decode, expected
):
    assert (
        qsa._kv_splits_heuristic(
            num_tokens,
            kv_heads,
            topk,
            num_cu=num_cu,
            mi308x_decode=mi308x_decode,
        )
        == expected
    )


@pytest.mark.parametrize(
    "num_tokens, topk, num_decode_requests, kv_fp8, on_mi308x, num_cu, "
    "expected_modifier, expected_splits, expect_is_mi308x_calls",
    [
        (128, 2051, 32, False, True, 80, "", 8, 1),
        (512, 2051, 128, False, True, 80, "", 4, 1),
        (32, 2051, 8, False, True, 80, ".cg", 4, 0),
        (128, 1023, 32, False, True, 80, ".cg", 1, 0),
        (128, 2051, None, False, True, 80, ".cg", 1, 0),
        (128, 2051, 32, True, True, 80, ".cg", 1, 0),
        (128, 2051, 32, False, False, 304, ".cg", 4, 1),
        (128, 2051, 32, False, False, 80, ".cg", 1, 1),
    ],
    ids=[
        "mi308x-bf16-decode-8split",
        "mi308x-bf16-decode-4split",
        "mi308x-bf16-decode-low-grid",
        "mi308x-bf16-decode-narrow-topk",
        "mi308x-bf16-prefill",
        "mi308x-fp8-decode",
        "mi300x-304cu",
        "non-mi308x-80cu",
    ],
)
def test_public_gqa_dispatch_derives_phase_dtype_and_device_policy(
    qsa,
    monkeypatch,
    num_tokens,
    topk,
    num_decode_requests,
    kv_fp8,
    on_mi308x,
    num_cu,
    expected_modifier,
    expected_splits,
    expect_is_mi308x_calls,
):
    """Invoke `qsa_sparse_paged_gqa` directly so input-derived phase, KV dtype,
    single `is_mi308x()` check, and unified L1/split gating are pinned on CPU."""
    kv_heads, q_heads, head_dim = 2, 16, 256
    mi308x_calls = []

    def fake_is_mi308x():
        mi308x_calls.append(1)
        return on_mi308x

    monkeypatch.setattr(qsa, "is_mi308x", fake_is_mi308x)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: num_cu)
    monkeypatch.setattr(qsa, "_is_gfx1250", lambda: False)
    monkeypatch.setattr(
        qsa.triton, "next_power_of_2", lambda n: 1 << max(n - 1, 0).bit_length()
    )

    launches = []
    reduces = []

    class _LaunchSpy:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                launches.append((grid, kwargs))

            return run

    monkeypatch.setattr(qsa, "_sparse_paged_gqa", _LaunchSpy())
    monkeypatch.setattr(
        qsa,
        "reduce_split_k",
        lambda out, target, pmax, psum, widths, kv_splits, block_n: reduces.append(
            kv_splits
        ),
    )

    q = torch.empty(num_tokens, q_heads, head_dim, dtype=torch.bfloat16)
    cache_dtype = qsa.FP8_DTYPE if kv_fp8 else torch.bfloat16
    k_cache = torch.empty(2, 64, kv_heads, head_dim, dtype=cache_dtype)
    v_cache = torch.empty(2, 64, kv_heads, head_dim, dtype=cache_dtype)
    k_scale = torch.ones(2, 64, kv_heads, dtype=torch.float32) if kv_fp8 else None
    v_scale = torch.ones(2, 64, kv_heads, dtype=torch.float32) if kv_fp8 else None
    logical_indices = torch.zeros(num_tokens, topk, dtype=torch.int32)
    block_table = torch.zeros(1, 2, dtype=torch.int32)
    token_to_request = torch.zeros(num_tokens, dtype=torch.int32)

    out = qsa.qsa_sparse_paged_gqa(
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

    assert out.shape == q.shape and out.dtype == q.dtype
    assert len(mi308x_calls) == expect_is_mi308x_calls
    assert len(launches) == 1
    grid, kwargs = launches[0]
    assert grid[0] == num_tokens and grid[2] == expected_splits
    assert kwargs["KV_CACHE_MODIFIER"] == expected_modifier
    assert kwargs["KV_SPLITS"] == expected_splits
    assert kwargs["KV_FP8"] is kv_fp8
    assert reduces == [expected_splits]
