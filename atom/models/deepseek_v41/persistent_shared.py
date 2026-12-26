# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Local MXFP8 shared experts for the DEP persistent MegaMoE path."""

import inspect
from collections.abc import Callable
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load_aiter_shared_experts():
    """Return AITER's ``SharedExperts`` class when 32-row gate_block is supported."""
    try:
        from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import (
            compile_mxfp8_gemm_a8w8_kernel,
        )
        from aiter.ops.flydsl.shared_expert import SharedExperts
    except ImportError:
        return None
    if "gate_block" not in inspect.signature(compile_mxfp8_gemm_a8w8_kernel).parameters:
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
    """Interleave complete gate/up scale groups without requantization."""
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


@lru_cache(maxsize=1)
def _persistent_shared_cls():
    base = _load_aiter_shared_experts()
    if base is None:
        return None

    class PersistentShared(base):
        """Use 32-row gate/up blocks, retaining both independent E8M0 scales."""

        def __init__(
            self,
            x_fp8: torch.Tensor,
            x_scale: torch.Tensor,
            w1: torch.Tensor,
            w1_scale: torch.Tensor,
            w2: torch.Tensor,
            w2_scale: torch.Tensor,
            *,
            fallback: Callable[[], torch.Tensor] | None = None,
        ):
            super().__init__(x_fp8, x_scale, w1, w1_scale, w2, w2_scale)
            self._fallback = fallback

        def spec(self, stage, occupancy, *, workers=0):
            tile = super().spec(stage, occupancy, workers=workers)
            return tile + (32,) if stage == 1 else tile

        def forward(self, *args, **kwargs):
            if self._fallback is not None:
                self.output.copy_(self._fallback())
                return self.output
            raise RuntimeError(
                "Persistent shared expert requires S1F; no fallback was provided"
            )

    return PersistentShared


def persistent_shared_supported(experts, shared_experts) -> bool:
    """Return whether persistent shared-expert fusion is available for this layer."""
    if _persistent_shared_cls() is None or not has_mxfp8_group32_weights(
        shared_experts
    ):
        return False
    fused = getattr(getattr(experts, "quant_method", None), "fused_experts", None)
    mega = getattr(getattr(fused, "prepare_finalize", None), "mega", None)
    return mega_supports_shared_experts(mega)


def build_persistent_shared(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    fallback: Callable[[], torch.Tensor] | None = None,
):
    """Instantiate a ``PersistentShared`` handle for one MegaMoE step."""
    cls = _persistent_shared_cls()
    if cls is None:
        raise RuntimeError(
            "AITER SharedExperts with 32-row gate_block support is not available"
        )
    return cls(x_fp8, x_scale, *weights, fallback=fallback)
