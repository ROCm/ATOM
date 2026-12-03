# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which Linear layers ``quant.enable`` patches for MXFP4, and what they carry.

A pattern that selects nothing must stop the patching before any layer is
changed, and a GEMM that drops to BF16 must say so once, not on every call.
"""

import logging

import atomrl.lumen.quantize as quant
import pytest
import torch
from atomrl.lumen.ops.quantize import linear as qlinear
from atomrl.lumen.quantize import QuantConfig, QuantFormat, ScalingType
from torch import nn

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP4 needs a GPU"),
]


class _Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x))


class _Model(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.layers = nn.ModuleList(_Layer(width) for _ in range(3))
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.fc(x)


def _config(**kwargs):
    return QuantConfig(
        format=QuantFormat.MXFP4, scaling=ScalingType.BLOCKWISE, **kwargs
    )


def _patched(model):
    return sorted(
        name
        for name, module in model.named_modules()
        if getattr(module, "_quant_enabled", False)
    )


def _model():
    return _Model().to(device="cuda", dtype=torch.bfloat16)


def test_explicit_selection_patches_only_matching_linears():
    model = _model()

    quant.enable(
        model,
        config=_config(
            mxfp4_quant_weight_selection={
                "mode": "explicit",
                "include_quant_weight": ["layers.0.*", "fc.weight"],
            }
        ),
    )

    assert _patched(model) == ["fc", "layers.0.o_proj", "layers.0.q_proj"]


def test_unmatched_include_pattern_raises_before_patching():
    model = _model()

    with pytest.raises(ValueError, match="typo_proj"):
        quant.enable(
            model,
            config=_config(
                mxfp4_quant_weight_selection={
                    "mode": "explicit",
                    "include_quant_weight": ["layers.0.*", "*.typo_proj.weight"],
                }
            ),
        )

    assert _patched(model) == []


def test_patched_modules_carry_the_mxfp4_options():
    model = _model()

    quant.enable(
        model,
        config=_config(mxfp4_wgrad_padding="power2", mxfp4_gemm_backend="static"),
    )

    for name in _patched(model):
        module = model.get_submodule(name)
        assert module._lumen_mxfp4_wgrad_padding == "power2"
        assert module._lumen_mxfp4_gemm_backend == "static"


def test_bf16_fallback_logs_its_prefix_once(monkeypatch, caplog):
    def rejected(*args, **kwargs):
        raise RuntimeError("operands rejected")

    monkeypatch.setattr(qlinear, "_gemm_mxfp4_aiter", rejected)
    monkeypatch.setattr("atomrl.lumen.mxfp4_policy._FALLBACK_WARNED", set())
    layer = nn.Linear(256, 256, bias=False).to(device="cuda", dtype=torch.bfloat16)
    quant.enable(layer, config=_config())
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)

    with caplog.at_level(logging.WARNING):
        layer(x)
        layer(x)

    fallbacks = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("MXFP4 BF16 fallback:")
    ]
    assert len(fallbacks) == 1
    assert "forward GEMM" in fallbacks[0]
