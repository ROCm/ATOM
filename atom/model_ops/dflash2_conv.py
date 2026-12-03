# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM adapter for AIter's block-local DFlash2 convolution."""

from __future__ import annotations

import importlib

import torch

_AITER_MODULE = "aiter.ops.triton.conv.block_local_dynamic_conv1d"
_AITER_API = "block_local_dynamic_conv1d"
_AITER_COMPATIBILITY_ERROR = (
    "ATOM DFlash2 requires AIter PR #9114 at "
    "1c309f74613b2f3ec7dc1ec228c160f9b2a3ed29, stacked on PR #9110 "
    "convolution at e56f21936580d9163a1144486626a58da4e80026."
)


def _load_aiter_op():
    try:
        module = importlib.import_module(_AITER_MODULE)
    except ModuleNotFoundError as exc:
        missing = exc.name
        if missing is None or not (
            missing == _AITER_MODULE or _AITER_MODULE.startswith(f"{missing}.")
        ):
            raise
        return None
    return vars(module).get(_AITER_API)


_AITER_OP = _load_aiter_op()


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Apply DFlash2 grouped convolution through the generic AIter op."""
    if _AITER_OP is None:
        raise RuntimeError(_AITER_COMPATIBILITY_ERROR)
    return _AITER_OP(
        x,
        delta,
        base,
        block_size,
        group_size,
    )
