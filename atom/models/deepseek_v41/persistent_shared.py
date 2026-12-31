# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Local MXFP8 shared experts for the DEP persistent MegaMoE path (ROCm/aiter#10339)."""

import inspect
import logging
from functools import lru_cache

import torch

logger = logging.getLogger("atom")


@lru_cache(maxsize=1)
def _load_aiter_shared_experts():
    """Return AITER's ``SharedExperts`` class when ROCm/aiter#10339 is installed."""
    try:
        from aiter.ops.flydsl.shared_expert import SharedExperts
    except ImportError:
        logger.info(
            "Persistent shared expert disabled: aiter.ops.flydsl.shared_expert.SharedExperts not available"
        )
        return None
    if not hasattr(SharedExperts, "gate_up_spec"):
        logger.info(
            "Persistent shared expert disabled: AITER SharedExperts lacks gate_up_spec (requires ROCm/aiter#10339)"
        )
        return None
    return SharedExperts


def mega_supports_shared_experts(mega) -> bool:
    """Return whether ``mega`` accepts a ``shared_experts`` keyword argument."""
    if mega is None:
        return False
    cached = getattr(mega, "_atom_supports_shared_experts", None)
    if cached is not None:
        return cached
    try:
        supported = "shared_experts" in inspect.signature(mega.forward).parameters
    except (TypeError, ValueError):
        supported = False
    try:
        mega._atom_supports_shared_experts = supported
    except AttributeError:
        pass
    return supported


def has_mxfp8_group32_weights(expert) -> bool:
    """Return whether ``expert`` holds MXFP8 group-32 gate/up and down weights."""
    if expert is None:
        return False
    gate = getattr(expert, "gate_up_proj", None)
    down = getattr(expert, "w2", None)
    if gate is None or down is None:
        return False
    for proj in (gate, down):
        if (
            getattr(proj, "native_a8_group_rows", None) != 32
            or getattr(getattr(proj, "weight", None), "dtype", None)
            != torch.float8_e4m3fn
        ):
            return False
    return True


def pack_gate_rows(tensor: torch.Tensor, group_rows: int) -> torch.Tensor:
    """Interleave complete gate/up scale groups without requantization.

    ATOM stores ``gate_up_proj.weight`` preshuffled with ``layout=(16, 16)``
    (16-row blocks) and ``weight_scale`` in row-major 32x32 order. Interleaving
    complete 32-row weight blocks (and their matching single scale rows) yields
    the exact 32G/32U layout that AITER ``SharedExperts`` expects for 32x32
    weight scales.
    """
    return (
        tensor.view(2, -1, group_rows, tensor.shape[-1])
        .transpose(0, 1)
        .contiguous()
        .view(1, *tensor.shape)
    )


def prepare_weights(expert) -> tuple[torch.Tensor, ...]:
    """Pack MXFP8 group-32 shared-expert weights and E8M0 scales for MegaMoE."""
    if not has_mxfp8_group32_weights(expert):
        raise ValueError("Persistent shared expert requires MXFP8 group32 weights")
    gate = expert.gate_up_proj
    down = expert.w2
    return (
        pack_gate_rows(gate.weight, 32),
        pack_gate_rows(gate.weight_scale.view(torch.uint8), 1),
        down.weight.unsqueeze(0),
        down.weight_scale.view(torch.uint8).unsqueeze(0),
    )


def persistent_shared_supported(experts, shared_experts) -> bool:
    """Return whether persistent shared-expert fusion is available for this layer.

    Requires ROCm/aiter#10339's ``SharedExperts`` (``gate_up_spec``), MXFP8
    group-32 shared weights, FlyDSL MegaMoE (not Triton EP), and matching
    ``swiglu_limit`` between the shared expert and MegaMoE (S1F applies the
    MegaMoE ``f32_swiglu_limit`` to shared tiles).
    """
    if _load_aiter_shared_experts() is None or not has_mxfp8_group32_weights(
        shared_experts
    ):
        return False
    quant_method = getattr(experts, "quant_method", None)
    if getattr(quant_method, "use_triton_ep", False):
        return False
    fused = getattr(quant_method, "fused_experts", None)
    mega = getattr(getattr(fused, "prepare_finalize", None), "mega", None)
    if not mega_supports_shared_experts(mega):
        return False
    shared_limit = float(getattr(shared_experts, "swiglu_limit", 0.0))
    mega_limit = float(getattr(mega, "swiglu_limit", 0.0))
    return shared_limit == mega_limit


def build_persistent_shared(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
):
    """Instantiate AITER's ``SharedExperts`` handle for one MegaMoE step."""
    cls = _load_aiter_shared_experts()
    if cls is None:
        raise RuntimeError("AITER SharedExperts (ROCm/aiter#10339) is not available")
    return cls(x_fp8, x_scale, *weights)
