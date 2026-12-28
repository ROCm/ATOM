# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU host tests for MI308X (80-CU gfx942) QSA decode tuning and gating."""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qsa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


@pytest.mark.parametrize(
    "is_decode, kv_fp8, num_cu, gfx, expected",
    [
        (True, False, 80, "gfx942", True),
        (False, False, 80, "gfx942", False),  # BF16 prefill
        (True, True, 80, "gfx942", False),  # FP8 decode
        (False, True, 80, "gfx942", False),  # FP8 prefill
        (True, False, 79, "gfx942", False),
        (True, False, 81, "gfx942", False),
        (True, False, 304, "gfx942", False),
        (True, False, 80, "gfx950", False),
        (True, False, 80, "gfx1250", False),
    ],
)
def test_l1_kv_policy(qsa, is_decode, kv_fp8, num_cu, gfx, expected):
    # This pure decision is consumed by both split tuning and the real launcher.
    assert (
        qsa._use_l1_kv(
            is_decode=is_decode,
            kv_fp8=kv_fp8,
            num_cu=num_cu,
            gfx=gfx,
        )
        is expected
    )


@pytest.mark.parametrize(
    "T, kv_heads, topk, num_cu, gfx, is_decode, kv_fp8, expected",
    [
        # MI308X (80 CU, gfx942) BF16 decode/verify sweet spot
        (64, 1, 2048, 80, "gfx942", True, False, 16),  # base_ctas=64 -> 16 (grid=1024)
        (128, 1, 2048, 80, "gfx942", True, False, 8),  # base_ctas=128 -> 8 (grid=1024)
        (128, 2, 2048, 80, "gfx942", True, False, 8),  # base_ctas=256 -> 8 (grid=2048)
        (256, 2, 2048, 80, "gfx942", True, False, 8),  # base_ctas=512 -> 8 (grid=4096)
        (512, 2, 2048, 80, "gfx942", True, False, 4),  # base_ctas=1024 -> 4 (grid=4096)
        # Exact row/bucket boundaries with two KV heads.
        (16, 2, 2048, 80, "gfx942", True, False, 8),
        (17, 2, 2048, 80, "gfx942", True, False, 16),
        (32, 2, 2048, 80, "gfx942", True, False, 16),
        (33, 2, 2048, 80, "gfx942", True, False, 8),
        (257, 2, 2048, 80, "gfx942", True, False, 4),
        # Small T<=16 or topk<1024 falls back to generic formula
        (4, 2, 2048, 80, "gfx942", True, False, 32),
        (128, 2, 512, 80, "gfx942", True, False, 1),
        (128, 2, 511, 80, "gfx942", True, False, 1),
        (128, 2, 1023, 80, "gfx942", True, False, 1),
        (128, 2, 1024, 80, "gfx942", True, False, 8),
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
