# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Contract test for the Muse dense bf16 tuned rows (Muse TP4/EP4 decode).

The rows are part of the model-scoped aiter dataset under
``aiter/configs/model_configs/models/muse_spark_open/``: the family table
``muse_spark_open_bf16_tuned_gemm.csv`` holds a complete snapshot of the stock
flat ``*bf16_tuned_gemm*.csv`` rows plus the Muse overrides (the pre-expert M=56
and M=64 rows, post-expert M=56, M=80 and M=24 rows, o_proj M=80 and the
qkv_gate M=24 row; the M=64 pre-expert row replaces the shared
``qwen3_5_397b`` entry and the post-expert M=80 row is the shared ``muse_r2``
row).  aiter's model-scoped resolution reads the canonical
``configs/bf16_tuned_gemm.csv`` plus this family table when
``AITER_CONFIGS.set_model_key("muse_spark_open")`` is set, as the engine's
model-scope hook does at worker startup.  The check is the same lookup the
model's ``tgemm.mm`` makes, with gfx/cu_num pinned so it needs no GPU.

The pre-expert M=48 row keeps the stock kernel; the test pins that too.
Skipped when the scoped rows are not installed (a stock aiter tree).
"""

import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
aiter = pytest.importorskip("aiter")

from aiter.jit.core import AITER_CONFIGS, model_config_files
from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

CFG_DIR = Path(aiter.__file__).resolve().parent / "configs/model_configs"
MODEL_SCOPE = "muse_spark_open"
FAMILY_DIR = CFG_DIR / "models" / MODEL_SCOPE
ROWS = FAMILY_DIR / "muse_spark_open_bf16_tuned_gemm.csv"
pytestmark = pytest.mark.skipif(
    not ROWS.exists() or not hasattr(AITER_CONFIGS, "set_model_key"),
    reason="model-scoped dense bf16 tuned rows not installed",
)

DT = "torch.bfloat16"

# FlyDSL kernels of the dense-track shapes.
K_PRE48_STOCK = (
    "flydsl_hgemm_abf16_wbf16_bf16_t64x32x128x4_ks2_w2x2x2_bias0_ktail0_gm0_pft_gfx950"
)
K_PRE56 = "flydsl_hgemm_abf16_wbf16_bf16_t64x64x64x5_ks4_w2x1x1_bias0_ktail0_gm0_stg1_pft_gfx950"
K_PRE64 = "flydsl_hgemm_abf16_wbf16_bf16_t64x64x64x5_ks4_w2x2x1_bias0_ktail0_gm0_stg3_bnt_pft_gfx950"
K_POST56 = "flydsl_hgemm_abf16_wbf16_bf16_t64x64x64x5_ks2_w4x2x1_bias0_ktail0_gm0_stg3_bnt_pft_gfx950"
K_POST80 = "flydsl_hgemm_abf16_wbf16_bf16_t96x64x64x8_ks2_w2x2x1_bias0_ktail0_gm0_stg1_pft_gfx950"
K_O80 = "flydsl_hgemm_abf16_wbf16_bf16_t96x32x64x6_ks1_w2x2x1_bias0_ktail0_gm0_stg3_bnt_pft_gfx950"
K_B3_QKV24 = (
    "flydsl_hgemm_abf16_wbf16_bf16_t24x24x64x2_ks1_w1x1x8_bias0_ktail0_gm0_psk_gfx950"
)
K_B3_POST24 = (
    "flydsl_hgemm_abf16_wbf16_bf16_t32x32x64x3_ks1_w1x1x4_bias0_ktail0_gm0_psk_gfx950"
)

# (op, M, N, K, expected kernel) for the Muse rows.
EXPECT = [
    ("pre_expert_proj", 56, 4096, 8192, K_PRE56),
    ("pre_expert_proj", 64, 4096, 8192, K_PRE64),
    ("post_expert_proj", 56, 8192, 4096, K_POST56),
    ("post_expert_proj", 80, 8192, 4096, K_POST80),
    ("o_proj", 80, 8192, 2048, K_O80),
    ("qkv_gate", 24, 4608, 8192, K_B3_QKV24),
    ("post_expert_proj", 24, 8192, 4096, K_B3_POST24),
]


@pytest.fixture(scope="module", autouse=True)
def _muse_model_scope():
    """Activate the same scoped resolution the model worker's hook applies."""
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


def test_family_table_is_model_scoped():
    """The family table is only read when its model key is active."""
    legacy = [Path(p) for p in model_config_files("bf16_tuned_gemm")]
    assert all(p.parent == CFG_DIR for p in legacy)
    assert ROWS not in legacy
    scoped = [
        Path(p) for p in model_config_files("bf16_tuned_gemm", model_key=MODEL_SCOPE)
    ]
    assert scoped == [ROWS]
    assert AITER_CONFIGS.model_key == MODEL_SCOPE
    merged = Path(AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE)
    assert merged.name == f"bf16_tuned_gemm__{MODEL_SCOPE}.csv"
    assert merged.is_file()


@pytest.mark.parametrize(
    "op,m,n,k,want", EXPECT, ids=[f"{e[0]}-M{e[1]}" for e in EXPECT]
)
def test_tuned_row_selected(op, m, n, k, want):
    cfg = _lookup(m, n, k)
    assert cfg["libtype"] == "flydsl", f"{op} M={m}: {cfg['libtype']} row wins"
    assert cfg["kernelName"] == want


def test_pre_expert_m48_keeps_stock_row():
    """M=48 is not in the tuned shape set; the stock row stays selected."""
    cfg = _lookup(48, 4096, 8192)
    assert cfg["kernelName"] == K_PRE48_STOCK


def test_new_rows_csv_matches_lookup():
    """The Muse rows in the family CSV are the ones the lookup selects."""
    want = {(m, n, k): kernel for _, m, n, k, kernel in EXPECT}

    def shipped(path):
        with open(path, newline="") as f:
            return [
                (int(r["M"]), int(r["N"]), int(r["K"]), r["kernelName"])
                for r in csv.DictReader(f)
                if r["gfx"] == "gfx950" and r["cu_num"] == "256"
            ]

    rows = [r for r in shipped(ROWS) if r[:3] in want]
    assert {r[:3] for r in rows} == set(want)
    for m, n, k, kernel in rows:
        assert kernel == want[(m, n, k)]
        cfg = _lookup(m, n, k)
        assert cfg["kernelName"] == kernel


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="getPaddedM loads a HIP module"
)
def test_padded_hits_are_flydsl_rows():
    """Decode rows M=40 and M=72 are served by padded rows (M=48 / M=80)."""
    for m, n, k in ((40, 4096, 8192), (72, 8192, 2048)):
        cfg = _lookup(m, n, k)
        assert cfg["libtype"] == "flydsl"
        assert cfg["kernelName"].startswith("flydsl_hgemm_abf16_wbf16_bf16_")
