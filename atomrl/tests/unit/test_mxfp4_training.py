# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""setup_mxfp4_training builds Lumen's MXFP4 recipe from the training config."""

from __future__ import annotations

import os

import pytest
from atomrl.core.config import TrainingQuantConfig
from atomrl.quantization import setup_mxfp4_training
from torch import nn

SELECTION = {
    "mode": "explicit",
    "include_quant_weight": ["layers.*.mlp.gate_proj.weight"],
    "exclude_quant_weight": ["fc.weight"],
}


@pytest.fixture
def lumen_configs(monkeypatch) -> list[dict]:
    """Replaces LumenConfig with a stand-in that keeps the kwargs of each build."""
    built: list[dict] = []

    class _LumenConfig:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def enable(self, model):
            return "manager", model

    monkeypatch.setattr("atomrl.lumen.config.LumenConfig", _LumenConfig)
    return built


def test_disabled_returns_the_model_untouched(lumen_configs) -> None:
    model = nn.Linear(8, 8)

    assert setup_mxfp4_training(model, TrainingQuantConfig()) == (None, model)
    assert lumen_configs == []


def test_builds_the_fixed_mxfp4_recipe(lumen_configs) -> None:
    model = nn.Linear(8, 8)
    training = TrainingQuantConfig(
        mxfp4=True,
        mxfp4_quant_weight_selection=SELECTION,
        mxfp4_wgrad_padding="power2",
        mxfp4_gemm_backend="static",
        lumen_norm=True,
        hf_attn_patch=True,
        fused_rope=True,
    )

    manager, returned = setup_mxfp4_training(model, training)

    assert manager == "manager"
    assert returned is model
    assert lumen_configs == [
        {
            "format": "mxfp4",
            "scaling": "blockwise",
            "block_size": 32,
            "quantize_activation": True,
            "fp8_wgrad": True,
            "quantize_grad": None,
            "first_last_layers_bf16": False,
            "lumen_norm": True,
            "lumen_linear": False,
            "hf_attn_patch": True,
            "fused_mlp": False,
            "fused_rope": True,
            "mxfp4_quant_weight_selection": SELECTION,
            "mxfp4_wgrad_padding": "power2",
            "mxfp4_gemm_backend": "static",
        }
    ]


def test_accepts_a_dict_or_the_dataclass(lumen_configs) -> None:
    fields = {
        "mxfp4": True,
        "mxfp4_quant_weight_selection": SELECTION,
        "mxfp4_gemm_backend": "static",
    }

    setup_mxfp4_training(nn.Linear(8, 8), fields)
    setup_mxfp4_training(nn.Linear(8, 8), TrainingQuantConfig(**fields))

    assert len(lumen_configs) == 2
    assert lumen_configs[0] == lumen_configs[1]


def test_leaves_the_weight_cache_environment_alone(lumen_configs) -> None:
    before = dict(os.environ)

    setup_mxfp4_training(nn.Linear(8, 8), TrainingQuantConfig())
    setup_mxfp4_training(nn.Linear(8, 8), TrainingQuantConfig(mxfp4=True))

    assert dict(os.environ) == before
