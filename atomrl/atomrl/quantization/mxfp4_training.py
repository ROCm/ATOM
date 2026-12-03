# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Training-time MXFP4 setup delegated to Lumen."""

from __future__ import annotations

from typing import Any

from torch import nn


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def setup_mxfp4_training(
    model: nn.Module, training_quant: Any
) -> tuple[Any | None, nn.Module]:
    """Apply Lumen MXFP4 to ``model`` before distributed wrapping.

    ``training_quant`` is ``quantization.training``, as the dataclass or a dict.
    Returns ``(manager, model)``, or ``(None, model)`` untouched when
    ``mxfp4`` is off.
    """
    if not _value(training_quant, "mxfp4", False):
        return None, model

    # Local so a BF16 run does not import Lumen.
    from atomrl.lumen.config import LumenConfig

    selection = _value(training_quant, "mxfp4_quant_weight_selection")
    if selection is None:
        selection = {
            "mode": "all_linear",
            "include_quant_weight": [],
            "exclude_quant_weight": [],
        }
    lumen_config = LumenConfig(
        format="mxfp4",
        scaling="blockwise",
        block_size=32,
        quantize_activation=True,
        fp8_wgrad=True,
        quantize_grad=None,
        first_last_layers_bf16=False,
        lumen_norm=bool(_value(training_quant, "lumen_norm", False)),
        lumen_linear=False,
        hf_attn_patch=bool(_value(training_quant, "hf_attn_patch", False)),
        fused_mlp=bool(_value(training_quant, "fused_mlp", False)),
        fused_rope=bool(_value(training_quant, "fused_rope", False)),
        mxfp4_quant_weight_selection=selection,
        mxfp4_wgrad_padding=_value(training_quant, "mxfp4_wgrad_padding", "block"),
        mxfp4_gemm_backend=_value(training_quant, "mxfp4_gemm_backend", "triton"),
    )
    return lumen_config.enable(model)
