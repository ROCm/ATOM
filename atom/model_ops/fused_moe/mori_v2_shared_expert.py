# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prepare a checkpoint's native 32x32 MXFP8 shared expert for MegaMoE."""

import functools
import inspect

import torch


@functools.cache
def shared_experts_type():
    """Resolve the optional ROCm/aiter#9047 interface once per process."""
    try:
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
        from aiter.ops.flydsl.shared_expert import SharedExperts
    except ImportError:
        return None
    if "shared_experts" in inspect.signature(MegaMoEGfx1250.forward).parameters:
        return SharedExperts
    return None


def repack_gate_up(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [gate; up] codes and raw E8M0 scales to GUGU with 32x32 scales."""
    rows, hidden = weight.shape
    # Each source scale spans 32 consecutive gate or up rows. The GUGU block
    # spans 16 of each, so both new blocks from a source pair use the larger
    # exponent. A binary shift aligns each source's codes before one E4M3 cast.
    # The shift can only shrink the magnitude, which precludes FP8 overflow.
    exponents = scale.view(torch.uint8).reshape(2, rows // 64, hidden // 32)
    common = exponents.amax(dim=0)
    shift = exponents.to(torch.int32) - common.to(torch.int32)
    blocks = weight.reshape(2, rows // 64, 32, hidden // 32, 32).float()
    rounded = torch.ldexp(blocks, shift[:, :, None, :, None]).to(weight.dtype)
    # Permute the byte payload so this also works on devices without FP8 copies.
    gugu = rounded.view(torch.uint8).permute(1, 2, 0, 3, 4).reshape(rows, hidden)
    return gugu.view(weight.dtype), common.repeat_interleave(2, dim=0)


def prepare_gate_up(weight: torch.Tensor, scale: torch.Tensor):
    from aiter.ops.shuffle import shuffle_weight

    gate_up, scale = repack_gate_up(weight, scale)
    return shuffle_weight(gate_up.unsqueeze(0), layout=(16, 16)), scale.unsqueeze(0)


def prepare_shared_call(x, x_fp8, x_scale, gate_up, gate_up_scale, down, down_scale):
    from atom.model_ops.blockscale import quantize_fp8

    if x_fp8 is None:
        x_fp8, x_scale = quantize_fp8(x)
    # The inputs are read and the workspace consumed on MegaMoE's stream. The
    # graph allocator retains their storage for replay, including overlapping
    # captures with different shapes or execution streams.
    return shared_experts_type()(
        x_fp8.contiguous(),
        x_scale.view(torch.uint8).contiguous(),
        gate_up,
        gate_up_scale,
        down.unsqueeze(0),
        down_scale.view(torch.uint8).unsqueeze(0),
    )
