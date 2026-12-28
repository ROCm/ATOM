# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pool-static factorized route contracts; real dispatcher parity lives on GPU."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture
def resolve(monkeypatch):
    with atom_under_stubs() as load:
        replay = load("atom.model_ops.fla_ops.replayssm")
        monkeypatch.setattr(replay, "get_gfx_runtime", lambda: "gfx942")
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(multi_processor_count=80),
        )

        def call(route="auto", **changes):
            shape = {
                "max_query_len": 4,
                "num_v_heads": 8,
                "head_k_dim": 128,
                "head_v_dim": 128,
                "ckpt_dtype": torch.float32,
                "record_dtype": torch.bfloat16,
                "cache_len": 32,
                "auto_factorized": True,
            }
            shape.update(changes)
            return replay.resolve_replayssm_route(route, **shape)

        yield replay, call


def test_sglang_measured_pool_selects_factorized(resolve):
    _, call = resolve
    assert call() == "factorized"
    assert call("serial") == "serial"


@pytest.mark.parametrize(
    "changes",
    [
        {"max_query_len": 1},
        {"max_query_len": 2},
        {"max_query_len": 3},
        {"cache_len": 16},
        {"cache_len": 68},
        {"cache_len": 33},
        {"num_v_heads": 48},
        {"auto_factorized": False},
        {"is_kda": True},
        {"head_k_dim": 64},
        {"head_v_dim": 64},
        {"ckpt_dtype": torch.bfloat16},
        {"record_dtype": torch.float32},
    ],
)
def test_unmeasured_auto_pool_retains_existing_route(resolve, changes):
    _, call = resolve
    assert call(**changes) == "auto"


@pytest.mark.parametrize("cu", [64, 104, 304])
def test_other_cu_counts_do_not_automatically_opt_in(resolve, monkeypatch, cu):
    replay, call = resolve
    monkeypatch.setattr(
        replay.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=cu),
    )
    assert call() == "auto"


@pytest.mark.parametrize(
    "physical_cu, override, expected",
    [(304, "80", "auto"), (80, "304", "factorized")],
)
def test_cu_override_cannot_change_physical_eligibility(
    resolve, monkeypatch, physical_cu, override, expected
):
    _, call = resolve
    monkeypatch.setenv("CU_NUM", override)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    def properties(device):
        assert device == 3
        return SimpleNamespace(multi_processor_count=physical_cu)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert call() == expected
    # Explicit supported pools are not restricted to the measured 80-CU device.
    assert call("factorized") == "factorized"


@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250", "gfx90a"])
def test_other_architectures_keep_existing_route(resolve, monkeypatch, gfx):
    replay, call = resolve
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    assert call() == "auto"
    with pytest.raises(ValueError, match="factorized"):
        call("factorized")


@pytest.mark.parametrize("window, cap", [(1, 16), (2, 16), (3, 32), (4, 68)])
def test_explicit_factorized_validates_supported_unmeasured_pools(resolve, window, cap):
    _, call = resolve
    assert call("factorized", max_query_len=window, cache_len=cap) == "factorized"


@pytest.mark.parametrize(
    "changes",
    [
        {"max_query_len": 5},
        {"cache_len": 7},
        {"cache_len": 69},
        {"head_k_dim": 64},
        {"head_v_dim": 64},
        {"is_kda": True},
        {"ckpt_dtype": torch.bfloat16},
        {"record_dtype": torch.float32},
    ],
)
def test_explicit_factorized_fails_off_shape(resolve, changes):
    _, call = resolve
    with pytest.raises(ValueError, match="factorized"):
        call("factorized", **changes)


@pytest.mark.parametrize("window", [1, 2, 3, 4])
def test_explicit_factorized_rejects_history_beyond_bh64(resolve, window):
    _, call = resolve
    assert (
        call("factorized", max_query_len=window, cache_len=window + 64) == "factorized"
    )
    with pytest.raises(ValueError, match="factorized"):
        call("factorized", max_query_len=window, cache_len=window + 65)
