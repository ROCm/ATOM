# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A loaded Kimi-K3 latent-MoE MXFP4 projection and its dequantized
reference, shared by tests/models/test_kimi_k3_mono_layouts.py and
tests/compile_only/models/test_kimi_k3_mono_layouts.py."""

import types

import torch

# A tile-aligned plane: 256 rows and 8 groups are exactly what `unshuffle_scale`
# pads up to, so inverse-permuting one that was never permuted raises nothing.
# That is why the un-gated un-shuffle was silent on the routed-expert planes.
GATE_ROWS, GATE_COLS = 256, 256


def mxfp4_module(packed: torch.Tensor, scale: torch.Tensor, *, shuffled: bool):
    """A stand-in for a loaded latent-MoE projection: a ``weight`` Parameter
    carrying ``is_shuffled`` and the ``weight_scale`` beside it."""
    weight = torch.nn.Parameter(packed, requires_grad=False)
    weight.is_shuffled = shuffled
    return types.SimpleNamespace(
        weight=weight, weight_scale=torch.nn.Parameter(scale, requires_grad=False)
    )


def dequant_reference(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The row-major MXFP4 plane and E8M0 scale, dequantized to BF16."""
    from atom.model_ops.quant_v4 import dequant_fp4_e2m1

    return dequant_fp4_e2m1(
        packed.view(torch.int8),
        scale.view(torch.float8_e8m0fnu),
        32,
        torch.bfloat16,
    )
