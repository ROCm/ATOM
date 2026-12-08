# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The SDPA and norm modes of LumenConfig: string values of hf_attn_patch and lumen_norm, off by
default, with True and False meaning what they mean on main."""

import sys
import types

import pytest
import torch
from atomrl.lumen.config import HF_ATTN_MODES, LumenConfig


@pytest.fixture
def unquantized(monkeypatch):
    # the quantization config imports AITER; nothing here is quantized
    monkeypatch.setattr(
        LumenConfig, "quant_config", types.SimpleNamespace(is_quantized=False)
    )


def test_defaults_match_main():
    cfg = LumenConfig()
    assert cfg.hf_attn_patch is False and cfg.lumen_norm is False
    assert cfg.hf_attn_modes == ()


@pytest.mark.parametrize(
    "value, modes",
    [
        (True, ()),
        (False, ()),
        ("mask_fallback", ("mask_fallback",)),
        (
            "aiter_backward:drop_true_masks, mask_fallback",
            ("mask_fallback", "drop_true_masks", "aiter_backward"),
        ),
    ],
)
def test_hf_attn_modes(value, modes):
    assert LumenConfig(hf_attn_patch=value).hf_attn_modes == modes


def test_unknown_hf_attn_mode():
    with pytest.raises(ValueError, match="unknown modes"):
        LumenConfig(scaling="none", hf_attn_patch="mask_fallback,drop_masks").enable(
            torch.nn.Linear(2, 2)
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"hf_attn_patch": "aiter_backward"}, "drop_true_masks"),
        ({"lumen_norm": "module"}, "'class'"),
    ],
)
def test_invalid_combinations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LumenConfig(scaling="none", **kwargs).enable(torch.nn.Linear(2, 2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hf_attn_patch": True},
        {"hf_attn_patch": ",".join(HF_ATTN_MODES)},
        {"lumen_norm": True},
        {"lumen_norm": "class"},
    ],
)
def test_modes_count_as_features(unquantized, kwargs):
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
