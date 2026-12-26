# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""String values of existing LumenConfig fields (lumen_norm="class",
dit_sdpa_efficient="aiter_backward"): off by default, with True and False meaning what they mean
on main."""

import sys
import types

import pytest
import torch
from atomrl.lumen.config import LumenConfig


@pytest.fixture
def unquantized(monkeypatch):
    # the quantization config imports AITER; nothing here is quantized
    monkeypatch.setattr(
        LumenConfig, "quant_config", types.SimpleNamespace(is_quantized=False)
    )


def test_defaults_match_main():
    cfg = LumenConfig()
    assert cfg.hf_attn_patch is False and cfg.lumen_norm is False
    assert cfg.dit_sdpa_efficient is False


def test_lumen_norm_string_other_than_class_is_refused():
    with pytest.raises(ValueError, match="'class'"):
        LumenConfig(scaling="none", lumen_norm="module").enable(torch.nn.Linear(2, 2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lumen_norm": True},
        {"lumen_norm": "class"},
        {"dit_sdpa_efficient": True},
        {"dit_sdpa_efficient": "aiter_backward"},
    ],
)
def test_values_count_as_features(unquantized, kwargs):
    assert not LumenConfig().has_any_features
    assert LumenConfig(**kwargs).has_any_features


def test_lumen_norm_class_routes_layernorm_without_replacing_modules(
    unquantized, monkeypatch
):
    calls = []
    # the normalization package probes the GPU on import
    pkg = "atomrl.lumen.ops.normalization"
    routes = types.ModuleType(f"{pkg}.class_routes")
    routes.patch_torch_layernorm = lambda: calls.append(1)
    monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, routes.__name__, routes)
    monkeypatch.setattr(
        LumenConfig, "_patch_norms", lambda self, model: calls.append("modules")
    )
    LumenConfig(scaling="none", lumen_norm="class").enable(torch.nn.Linear(2, 2))
    assert calls == [1]
