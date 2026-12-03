# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

###############################################################################
#
# See LICENSE for license information.
###############################################################################

"""Fused SwiGLU activation dispatch.

Dispatches to AITER's Triton fused SiLU-and-mul kernels which compute
``silu(y1) * y2`` (forward) and the full backward in single kernel
launches each, eliminating the ~6-8 separate elementwise launches that
Megatron's ``@jit_fuser`` swiglu/swiglu_back produce.

Enable globally via ``LUMEN_FUSED_SWIGLU=1`` (installed by megatron_patches).
"""

import logging

import torch
from aiter.ops.triton.fusions.activation import (
    fused_silu_mul as _AITER_SWIGLU_FWD,
)
from aiter.ops.triton.fusions.activation import (
    silu_and_mul_backward as _AITER_SWIGLU_BWD,
)

logger = logging.getLogger(__name__)


def fused_swiglu(y: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU forward via the AITER main API."""
    return _AITER_SWIGLU_FWD(y)


def fused_swiglu_backward(grad_output: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU backward via the AITER main API."""
    return _AITER_SWIGLU_BWD(grad_output, y)


class _FusedSwiGLUPair(torch.autograd.Function):
    """Autograd bridge for separate HuggingFace gate and up projections."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.shape != up.shape:
            raise ValueError(
                f"SwiGLU gate/up shapes must match, got {gate.shape} and {up.shape}"
            )
        packed = torch.cat((gate, up), dim=-1).contiguous()
        ctx.save_for_backward(packed)
        return fused_swiglu(packed)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (packed,) = ctx.saved_tensors
        packed_grad = fused_swiglu_backward(grad_output.contiguous(), packed)
        return packed_grad.chunk(2, dim=-1)


def fused_swiglu_pair(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` through AITER when tensors are on GPU."""
    if gate.shape != up.shape:
        raise ValueError(
            f"SwiGLU gate/up shapes must match, got {gate.shape} and {up.shape}"
        )
    if not gate.is_cuda:
        return torch.nn.functional.silu(gate) * up
    return _FusedSwiGLUPair.apply(gate, up)
