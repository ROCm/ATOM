# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""FP8 blockscale bpreshuffle tile table: packaged next to the code (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("triton")
fp8_dense = pytest.importorskip("atomrl.lumen.ops.gemm.fp8_dense")


def test_table_ships_inside_the_package():
    path = fp8_dense._TABLE_PATH
    assert path.is_file(), path
    assert path.parent == Path(fp8_dense.__file__).resolve().parent.parent / "configs"
    assert path.name == "qwen3_fp8_blockscale_bpreshuffle_gemm_gfx950.csv"


def test_default_mode_skips_the_table(monkeypatch):
    monkeypatch.setenv("ATOMRL_FP8_GEMM_TABLE", "default")
    monkeypatch.setattr(fp8_dense, "_TABLE_PATH", Path("/nonexistent/table.csv"))
    assert fp8_dense._bpreshuffle_config(128, 4096, 4096) is None


def test_missing_table_fails_fast(monkeypatch):
    monkeypatch.delenv("ATOMRL_FP8_GEMM_TABLE", raising=False)
    monkeypatch.setattr(fp8_dense, "_TABLE_PATH", Path("/nonexistent/table.csv"))
    monkeypatch.setattr(fp8_dense, "_BPRESHUFFLE", {})
    with pytest.raises(FileNotFoundError, match="ATOMRL_FP8_GEMM_TABLE=default"):
        fp8_dense._bpreshuffle_config(128, 4096, 4096)
