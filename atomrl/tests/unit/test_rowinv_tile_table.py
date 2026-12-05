# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tile table of the row-invariant BF16 GEMM (CSV, no GPU needed)."""

from __future__ import annotations

import pytest

pytest.importorskip("triton")
aligned = pytest.importorskip("atomrl.lumen.ops.aligned_bf16")


def test_rowinv_tile_table_loads_and_falls_back_to_default(monkeypatch):
    monkeypatch.delenv("ATOMRL_ROWINV_TABLE", raising=False)
    table = aligned._load_table(str(aligned._TABLE_PATH))
    assert (0, 0) in table
    for key, segs in table.items():
        limits = [limit for limit, _ in segs]
        assert limits == sorted(limits), key
        assert limits[-1] == aligned._INF, key
    # A listed shape reads its own row, an unlisted one the default rows.
    assert aligned._config(1, 6144, 4096) == (16, 32, 256, 2, 3)
    assert aligned._config(1, 5120, 2048) == (16, 32, 256, 2, 3)
    assert aligned._config(100000, 5120, 2048) == (256, 128, 64, 8, 3)


def test_rowinv_tile_table_override_and_k_alignment(tmp_path, monkeypatch):
    path = tmp_path / "tiles.csv"
    path.write_text(
        "# comment\n"
        "n,k,max_m,block_m,block_n,block_k,num_warps,num_stages\n"
        "0,0,inf,32,32,256,4,2\n"
        "64,96,inf,16,16,64,2,3\n"
    )
    monkeypatch.setenv("ATOMRL_ROWINV_TABLE", str(path))
    assert aligned._config(8, 64, 96) == (16, 16, 32, 2, 3)  # block_k halves to fit K
    assert aligned._config(8, 1, 128) == (32, 32, 128, 4, 2)  # default row


def test_rowinv_tile_table_without_default_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "n,k,max_m,block_m,block_n,block_k,num_warps,num_stages\n"
        "64,96,inf,16,16,64,2,3\n"
    )
    with pytest.raises(ValueError, match="default"):
        aligned._load_table(str(path))
