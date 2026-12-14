# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM adapter for AIter's block-local DFlash2 convolution."""

from __future__ import annotations

import torch

from atom.model_ops._aiter_compat import load_optional_aiter_op

_AITER_MODULE = "aiter.ops.triton.conv.block_local_dynamic_conv1d"
_AITER_API = "block_local_dynamic_conv1d"
_AITER_COMPATIBILITY_ERROR = (
    "ATOM DFlash2 requires AIter main at "
    "3f2a65e98178aa3bea85b9b145628835bd1062f2 or newer "
    "(merged PRs #9110 and #9114)."
)


_AITER_OP = load_optional_aiter_op(_AITER_MODULE, _AITER_API)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Apply DFlash2 grouped convolution through the generic AIter op.

    AIter owns and tests the public operation's complete shape, dtype, stride,
    device, block-size, group-size, and gfx950 contract. Keeping this adapter
    thin avoids a second validation contract drifting from that API.
    """
    if _AITER_OP is None:
        raise RuntimeError(_AITER_COMPATIBILITY_ERROR)
    return _AITER_OP(
        x,
        delta,
        base,
        block_size,
        group_size,
    )
