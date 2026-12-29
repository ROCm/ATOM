# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decode MoE prep slot-split gate.

Two workgroups a row up to SPLIT_MAX_ROWS (each owning half of the row's TOPK
slots); every longer decode batch keeps the one-workgroup build.  The split is
a build key, so the gate must be pure and stable.
"""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def prep():
    with atom_without_aiter() as load:
        yield load("atom.models.muse_spark.moe_prep")


def test_split_gate(prep):
    assert prep.prep_split(1) == 2
    assert prep.prep_split(8) == 2
    assert prep.prep_split(24) == 2
    assert prep.prep_split(prep.SPLIT_MAX_ROWS) == 2
    assert prep.prep_split(prep.SPLIT_MAX_ROWS + 1) == 1
    assert prep.prep_split(256) == 1


def test_split_fits_the_decode_sort_block(prep):
    # the split only serves the 32-row sort-block variant
    assert prep.SPLIT_MAX_ROWS <= prep.DECODE_ROWS
    assert prep.sort_block(prep.SPLIT_MAX_ROWS) == prep.BM_SMALL


class _FakeAiterConfigs:
    def __init__(self, model_key=None, fmoe_file="scoped/tuned_fmoe.csv", boom=False):
        self._model_key = model_key
        self._fmoe_file = fmoe_file
        self._boom = boom
        self.file_reads = 0

    @property
    def model_key(self):
        return self._model_key

    @property
    def AITER_CONFIG_FMOE_FILE(self):
        self.file_reads += 1
        if self._boom:
            raise RuntimeError("scoped lookup failed")
        return self._fmoe_file


def test_tuned_csv_paths_env_override_wins_over_active_scope(prep, monkeypatch):
    """The explicit AITER_CONFIG_FMOE env list keeps precedence."""
    configs = _FakeAiterConfigs(model_key="muse_spark_open")
    monkeypatch.setattr(prep, "_aiter_configs", lambda: configs)
    monkeypatch.setenv("AITER_CONFIG_FMOE", "a.csv:b.csv")
    assert prep._tuned_csv_paths() == ["a.csv", "b.csv"]
    assert configs.file_reads == 0


def test_tuned_csv_paths_active_model_key_uses_scoped_fmoe_file(prep, monkeypatch):
    """Active model scope: AITER_CONFIG_FMOE_FILE is the effective merged table."""
    configs = _FakeAiterConfigs(
        model_key="muse_spark_open", fmoe_file="scoped/tuned_fmoe.csv"
    )
    monkeypatch.setattr(prep, "_aiter_configs", lambda: configs)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    assert prep._tuned_csv_paths() == ["scoped/tuned_fmoe.csv"]
    assert configs.file_reads == 1


def test_tuned_csv_paths_legacy_flat_without_scope_or_env(prep, monkeypatch):
    configs = _FakeAiterConfigs(model_key=None)
    monkeypatch.setattr(prep, "_aiter_configs", lambda: configs)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    paths = prep._tuned_csv_paths()
    assert len(paths) == 1
    assert paths[0].endswith("/configs/model_configs/muse_spark_fp4_ep4_tuned_fmoe.csv")
    assert configs.file_reads == 0


def test_tuned_csv_paths_legacy_flat_without_aiter(prep, monkeypatch):
    monkeypatch.setattr(prep, "_aiter_configs", lambda: None)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    paths = prep._tuned_csv_paths()
    assert len(paths) == 1
    assert paths[0].endswith("/configs/model_configs/muse_spark_fp4_ep4_tuned_fmoe.csv")


def test_tuned_csv_paths_scoped_lookup_error_falls_back_to_legacy(prep, monkeypatch):
    configs = _FakeAiterConfigs(model_key="muse_spark_open", boom=True)
    monkeypatch.setattr(prep, "_aiter_configs", lambda: configs)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    paths = prep._tuned_csv_paths()
    assert len(paths) == 1
    assert paths[0].endswith("/configs/model_configs/muse_spark_fp4_ep4_tuned_fmoe.csv")
    assert configs.file_reads == 1


def _row(k1, k2, block_m):
    return {"kernelName1": k1, "kernelName2": k2, "block_m": block_m}


_NATIVE_DECODE_ROWS = {
    "64": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2",
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        "32",
    ),
    "128": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        "32",
    ),
    "256": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        "32",
    ),
    "512": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        "32",
    ),
    "1024": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        "32",
    ),
    "2048": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t64x64x256_w4_fp4",
        "flydsl_moe2_afp4_wfp4_bf16_t64x128x256_atomic",
        "64",
    ),
}

_LAYOUT_DECODE_ROWS = {
    "64": _NATIVE_DECODE_ROWS["64"],
    "128": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_sbm32",
        "32",
    ),
    "256": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kw2_fp4",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_nt_sbm32",
        "32",
    ),
    "512": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w4_fp4",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_nt_sbm32",
        "32",
    ),
    "1024": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w4_fp4",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_nt_sbm32",
        "32",
    ),
    "2048": _row(
        "flydsl_moe1_afp4_wfp4_bf16_t64x64x256_w4_fp4",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_atomic_nt_sbm64",
        "64",
    ),
}

_PARSED_LAYOUT = {
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_sbm32": {
        "a_dtype": "fp4",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 256,
        "epilog": "atomic",
        "persist": False,
        "use_nt": False,
        "sort_block_m": 32,
    },
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_nt_sbm32": {
        "a_dtype": "fp4",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 128,
        "epilog": "atomic",
        "persist": False,
        "use_nt": True,
        "sort_block_m": 32,
    },
    "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_atomic_nt_sbm64": {
        "a_dtype": "fp4",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 64,
        "tile_n": 256,
        "tile_k": 128,
        "epilog": "atomic",
        "persist": False,
        "use_nt": True,
        "sort_block_m": 64,
    },
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_sbm16": {
        "a_dtype": "fp4",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 256,
        "epilog": "atomic",
        "persist": False,
        "use_nt": False,
        "sort_block_m": 16,
    },
    "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x256_atomic_sbm32": {
        "a_dtype": "fp8",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 256,
        "epilog": "atomic",
        "persist": False,
        "use_nt": False,
        "sort_block_m": 32,
    },
    "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_reduce_sbm32": {
        "a_dtype": "fp4",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 256,
        "epilog": "reduce",
        "persist": False,
        "use_nt": False,
        "sort_block_m": 32,
    },
}


@pytest.fixture()
def fake_layout_parser(prep, monkeypatch):
    monkeypatch.setattr(
        prep,
        "_parse_layout_stage2",
        lambda name: (dict(_PARSED_LAYOUT[name]) if name in _PARSED_LAYOUT else None),
    )


def test_rows_ok_keeps_native_and_accepts_layout(prep, fake_layout_parser):
    assert prep._rows_ok(_LAYOUT_DECODE_ROWS, {"64", "128", "256", "512", "1024"}, "32")
    assert prep._rows_ok(_LAYOUT_DECODE_ROWS, {"2048"}, "64")
    assert prep._rows_ok(_NATIVE_DECODE_ROWS, {"64", "128", "256", "512", "1024"}, "32")
    assert prep._rows_ok(_NATIVE_DECODE_ROWS, {"2048"}, "64")


def test_rows_ok_rejects_bad_layout_or_block_m(prep, fake_layout_parser):
    good = dict(_LAYOUT_DECODE_ROWS)
    bad_sbm = dict(good)
    bad_sbm["128"] = _row(
        good["128"]["kernelName1"],
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_sbm16",
        "32",
    )
    assert not prep._rows_ok(bad_sbm, {"128"}, "32")
    for bad_name in (
        "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_reduce_sbm32",
        "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x256_atomic_sbm32",
        "flydsl_moe2_layout_unknown",
        "opus_moe2_afp4_wfp4_bf16_t32x128x256_atomic",
    ):
        bad = dict(good)
        bad["128"] = _row(good["128"]["kernelName1"], bad_name, "32")
        assert not prep._rows_ok(bad, {"128"}, "32"), bad_name
    bad_bm = dict(good)
    bad_bm["128"] = _row(good["128"]["kernelName1"], good["128"]["kernelName2"], "64")
    assert not prep._rows_ok(bad_bm, {"128"}, "32")
    bad_k1 = dict(good)
    bad_k1["128"] = _row("flydsl_moe1_other", good["128"]["kernelName2"], "32")
    assert not prep._rows_ok(bad_k1, {"128"}, "32")


def test_decode_and_large_rows_enable_with_layout(
    prep, fake_layout_parser, monkeypatch
):
    monkeypatch.setattr(prep, "_tuned_rows", lambda: dict(_LAYOUT_DECODE_ROWS))
    assert prep._decode_rows_ok()
    assert prep._large_rows_ok()
    bad = dict(_LAYOUT_DECODE_ROWS)
    bad["2048"] = _row(
        bad["2048"]["kernelName1"],
        "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_atomic_nt_sbm64",
        "32",
    )
    monkeypatch.setattr(prep, "_tuned_rows", lambda: bad)
    assert prep._decode_rows_ok()
    assert not prep._large_rows_ok()
