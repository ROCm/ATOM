# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Selector policy boundaries; these CPU cases do not measure GPU performance."""

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture
def replay(monkeypatch):
    with atom_under_stubs() as load:
        module = load("atom.model_ops.fla_ops.replayssm")
        monkeypatch.setattr(
            module.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length()
        )
        yield module
        # Leaving atom_under_stubs puts back the namespace of a replayssm an
        # earlier test imported, which drops the `get_gfx` a test set on it,
        # and monkeypatch's own undo then fails to delete it.
        monkeypatch.undo()


def _config(
    replay, monkeypatch, gfx, N, HV, V=128, T=4, is_kda=False, runtime_gfx=None
):
    monkeypatch.setattr(replay, "get_gfx", lambda: gfx, raising=False)
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: runtime_gfx or gfx)
    return replay._serial_launch_config(N, HV, V, T, is_kda)


def _bv(*args, **kwargs):
    return _config(*args, **kwargs)[0]


@pytest.mark.parametrize(("N", "bv"), [(1, 16), (4, 16), (8, 64), (16, 32), (128, 32)])
def test_gfx1250_ladder_on_the_measured_qwen38_shape(replay, monkeypatch, N, bv):
    assert _bv(replay, monkeypatch, "gfx1250", N, HV=48) == bv


@pytest.mark.parametrize(
    "shape",
    [
        {"HV": 32},
        {"HV": 48, "V": 64},
        {"HV": 48, "T": 2},
        {"HV": 48, "is_kda": True},
    ],
)
def test_gfx1250_unmeasured_shapes_keep_the_large_batch_config(
    replay, monkeypatch, shape
):
    assert _bv(replay, monkeypatch, "gfx1250", 1, **shape) == min(
        shape.get("V", 128), 64
    )


@pytest.mark.parametrize(
    ("gfx", "heads", "bv"),
    [
        ("gfx942", 383, 16),
        ("gfx942", 384, 16),
        ("gfx942", 385, 64),
        ("gfx942", 768, 64),
        ("gfx950", 767, 16),
        ("gfx950", 768, 16),
        ("gfx950", 769, 64),
    ],
)
def test_small_verify_threshold_is_inclusive(replay, monkeypatch, gfx, heads, bv):
    assert _config(replay, monkeypatch, gfx, 1, HV=heads) == (bv, 1, 3)


@pytest.mark.parametrize(
    ("N", "HV", "bv"),
    [
        (1, 48, 16),
        (1, 24, 16),
        (1, 12, 16),
        (1, 6, 16),
        (2, 12, 16),
        (4, 6, 16),
        (16, 24, 16),
        (32, 12, 16),
        (64, 6, 16),
        (17, 24, 64),
        (32, 24, 64),
    ],
)
def test_gfx942_threshold_uses_total_sequence_heads(replay, monkeypatch, N, HV, bv):
    assert _bv(replay, monkeypatch, "gfx942", N, HV) == bv


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
@pytest.mark.parametrize("T", [2, 3, 4])
def test_multi_token_verify_uses_small_batch_rule(replay, monkeypatch, gfx, T):
    assert _bv(replay, monkeypatch, gfx, 2, HV=24, T=T) == 16


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
@pytest.mark.parametrize("shape", [{"T": 1}, {"is_kda": True}])
def test_t1_and_kda_keep_existing_tiles(replay, monkeypatch, gfx, shape):
    assert _config(replay, monkeypatch, gfx, 1, HV=24, **shape) == (64, 1, 3)


@pytest.mark.parametrize(("V", "bv"), [(8, 8), (16, 16), (17, 16), (128, 16)])
def test_gfx942_tile_is_capped_by_value_width(replay, monkeypatch, V, bv):
    assert _bv(replay, monkeypatch, "gfx942", 1, HV=24, V=V) == bv


def test_gfx942_rule_uses_runtime_architecture(replay, monkeypatch):
    assert _bv(replay, monkeypatch, "gfx90a", 2, HV=24, runtime_gfx="gfx942") == 16
    assert _bv(replay, monkeypatch, "gfx942", 2, HV=24, runtime_gfx="gfx90a") == 64


@pytest.mark.parametrize(
    ("build_gfx", "runtime_gfx", "bv"),
    [("gfx950", "gfx942", 64), ("gfx942", "gfx950", 16), ("gfx950", "gfx90a", 64)],
)
def test_small_verify_rule_uses_runtime_architecture(
    replay, monkeypatch, build_gfx, runtime_gfx, bv
):
    assert _config(
        replay, monkeypatch, build_gfx, 1, HV=512, runtime_gfx=runtime_gfx
    ) == (
        bv,
        1,
        3,
    )


@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250", "gfx1200", "gfx90a"])
def test_gfx942_bound_does_not_change_other_architectures(replay, monkeypatch, gfx):
    assert _bv(replay, monkeypatch, gfx, 1, HV=24) == (16 if gfx == "gfx950" else 64)
