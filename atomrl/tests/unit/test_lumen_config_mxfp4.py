# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LumenConfig's MXFP4 options, which a CPU-only process can build and check."""

from __future__ import annotations

import pytest
from atomrl.lumen.config import LumenConfig
from atomrl.lumen.mxfp4_policy import MXFP4QuantWeightSelectionConfig

MXFP4 = {"format": "mxfp4", "scaling": "blockwise"}
EXPLICIT = {"mode": "explicit", "include_quant_weight": ["layers.0.*"]}


def test_defaults_keep_current_behavior():
    config = LumenConfig(**MXFP4)

    assert config.mxfp4_quant_weight_selection.is_default
    assert config.mxfp4_wgrad_padding == "block"
    assert config.mxfp4_gemm_backend == "triton"


def test_selection_mapping_is_coerced():
    config = LumenConfig(**MXFP4, mxfp4_quant_weight_selection=EXPLICIT)

    assert isinstance(
        config.mxfp4_quant_weight_selection, MXFP4QuantWeightSelectionConfig
    )
    assert config.mxfp4_quant_weight_selection.include_quant_weight == ("layers.0.*",)


def test_selection_needs_mxfp4():
    with pytest.raises(ValueError, match="mxfp4_quant_weight_selection"):
        LumenConfig(format="fp8_e4m3", mxfp4_quant_weight_selection=EXPLICIT)


@pytest.mark.parametrize(
    "option",
    [{"mxfp4_wgrad_padding": "power2"}, {"mxfp4_gemm_backend": "static"}],
)
def test_wgrad_padding_and_backend_need_mxfp4(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        LumenConfig(format="fp8_e4m3", **option)


def test_mxfp4_accepts_both_options():
    config = LumenConfig(
        **MXFP4, mxfp4_wgrad_padding="power2", mxfp4_gemm_backend="static"
    )

    assert (config.mxfp4_wgrad_padding, config.mxfp4_gemm_backend) == (
        "power2",
        "static",
    )


def test_unknown_wgrad_padding_is_refused():
    with pytest.raises(ValueError, match="mxfp4_wgrad_padding"):
        LumenConfig(**MXFP4, mxfp4_wgrad_padding="tile")


def test_selection_refuses_lumen_linear():
    with pytest.raises(ValueError, match="lumen_linear"):
        LumenConfig(**MXFP4, lumen_linear=True, mxfp4_quant_weight_selection=EXPLICIT)
