# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU check for the Muse dense bf16 tuned rows: padded decode lookups load a HIP module."""

import pytest
from aiter.jit.core import AITER_CONFIGS
from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

MODEL_SCOPE = "muse_spark_open"
DT = "torch.bfloat16"


@pytest.fixture(scope="module", autouse=True)
def _muse_model_scope():
    AITER_CONFIGS.set_model_key(MODEL_SCOPE)
    try:
        yield
    finally:
        AITER_CONFIGS.set_model_key(None)


def _lookup(m, n, k):
    cfg = get_GEMM_A16W16_tuned_config(
        m, n, k, False, DT, DT, False, False, gfx="gfx950", cu_num=256
    )
    assert cfg is not None, f"M={m} N={n} K={k}: no tuned row"
    return cfg


def test_padded_hits_are_flydsl_rows():
    """Decode rows M=40 and M=72 are served by padded rows (M=48 / M=80)."""
    for m, n, k in ((40, 4096, 8192), (72, 8192, 2048)):
        cfg = _lookup(m, n, k)
        assert cfg["libtype"] == "flydsl"
        assert cfg["kernelName"].startswith("flydsl_hgemm_abf16_wbf16_bf16_")
