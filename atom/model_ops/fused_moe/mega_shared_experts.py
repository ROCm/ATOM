# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model's MXFP8 shared expert run inside aiter's gfx1250 MegaMoE (ATOM_M3_MEGA_FUSED_SHARED).

aiter's ``SharedExperts`` (ROCm/aiter#9047) runs a local MXFP8 shared FFN inside the EP MegaMoE: its gate/up on the
stage-1 (S1F) kernel's workgroups while they wait for the dispatch, its down beside GEMM2, with the routed experts'
activation (SwiGLU-OAI for MiniMax-M3). That replaces the shared MLP the MoE block otherwise forks onto a second
stream and joins before the combine.

What aiter wants, and what this module makes of a checkpoint at load (layout only, no requantization):
- gate/up rows interleaved (gate 0, up 0, gate 1, up 1, ...), where the checkpoint's merged gate_up linear holds all
  gate rows, then all up rows. A per-row (1x32) E8M0 scale follows its row; a 32x32 block's would mix gate and up
  rows, so a 32x32 checkpoint is refused rather than requantized.
- weights (16, 16)-preshuffled (``shuffle_weight``), 1x32 scales in the n32k4 layout
  (``shuffle_mxfp8_bpreshuffle_scale``), every tensor with a leading expert dimension of 1.
The input is the MoE block's own MXFP8 shared input (E4M3 rows + row-major group-32 E8M0), the bytes its gate_up
would quantize: the post-attention norm writes it under ATOM_M3_TP1_NORM_MXFP8.

The routed MoE runs inside opaque custom ops, so the MoE block hands the prepared ``SharedExperts`` to
``MoriV2ModularKernel`` through ``mega_fused_shared`` (a thread-local, like aiter's ``moe_output_epilogue``); the
kernel takes it once with ``take_mega_fused_shared`` and passes it to MegaMoE with ``shared_add_by_caller=True``, so
the shared output is added by the block's glue epilogue in ATOM's one-launch combine tail (and its next-input-norm
variant), after the routed scale, as the side-stream output was.

ATOM_M3_MEGA_SHARED_INSIDE is the other hand-off of the same prepared ``SharedExperts``, for an aiter whose
``MegaMoE.forward`` takes ``shared_experts`` together with ``routed_scale`` and returns
``routed_scale * routed + shared`` itself (its staged combine, and its single-kernel megakernel under
AITER_MEGAKERNEL, which needs the whole device and so cannot share it with a second-stream MLP): the block offers
the ``SharedExperts`` and its routed scale through ``mega_shared_inside``, the kernel takes them with
``take_mega_shared_inside`` and passes both, and the block then neither scales nor adds. A slot of its own, so the
ATOM_M3_MEGA_FUSED_SHARED hand-off above is untouched.

No aiter import at module level: the helpers are CPU-testable with stand-in shuffles.
"""

from __future__ import annotations

import contextlib
import threading

import torch

_FP8 = torch.float8_e4m3fn


class FusedSharedRefused(ValueError):
    """The shared expert cannot run inside MegaMoE without changing its numbers."""


def interleave_gate_up_rows(t: torch.Tensor) -> torch.Tensor:
    """``[2I, ...]`` gate rows then up rows -> ``[2I, ...]`` (gate 0, up 0, gate 1, up 1, ...). A row permutation."""
    if t.shape[0] % 2:
        raise ValueError(f"gate_up has an odd row count {t.shape[0]}")
    inter = t.shape[0] // 2
    return torch.stack((t[:inter], t[inter:]), dim=1).reshape(t.shape).contiguous()


def prepare_shared_expert(
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    shuffle_weight=None,
    shuffle_scale=None,
) -> dict[str, torch.Tensor]:
    """The checkpoint's shared expert -> ``SharedExperts``' weight arguments (``w1``, ``w1_scale``, ``w2``,
    ``w2_scale``, each ``[1, ...]``; scales as raw E8M0 bytes).

    ``w1`` E4M3 ``[2I, H]`` (gate rows then up rows) with a 1x32 E8M0 ``w1_scale`` ``[2I, H/32]``; ``w2`` E4M3
    ``[H, I]`` with ``w2_scale`` ``[H, I/32]``: row-major checkpoint bytes, before any load-time shuffle.
    ``shuffle_weight`` / ``shuffle_scale`` default to aiter's (16, 16) weight preshuffle and its 1x32 n32k4 scale
    shuffle. Raises ``FusedSharedRefused`` for what would need a requantization (32x32 block scales)."""
    if w1.dim() != 2 or w2.dim() != 2:
        raise FusedSharedRefused("shared expert weights must be 2-D [N, K]")
    two_inter, hidden = w1.shape
    if w2.shape != (hidden, two_inter // 2):
        raise FusedSharedRefused(
            f"down {tuple(w2.shape)} does not match gate_up {tuple(w1.shape)}"
        )
    if w1.dtype != _FP8 or w2.dtype != _FP8:
        raise FusedSharedRefused(f"shared weights are {w1.dtype} / {w2.dtype}, not E4M3")
    inter = two_inter // 2
    if w1_scale.shape == (two_inter // 32, hidden // 32) or w2_scale.shape == (
        hidden // 32,
        inter // 32,
    ):
        raise FusedSharedRefused(
            "32x32 block scales: interleaving gate and up rows would mix two blocks' scales (a requantization)"
        )
    if w1_scale.shape != (two_inter, hidden // 32) or w2_scale.shape != (
        hidden,
        inter // 32,
    ):
        raise FusedSharedRefused(
            f"scales {tuple(w1_scale.shape)} / {tuple(w2_scale.shape)} are not 1x32 of the weights"
        )
    if shuffle_weight is None or shuffle_scale is None:
        from aiter.ops.shuffle import (
            shuffle_mxfp8_bpreshuffle_scale,
        )
        from aiter.ops.shuffle import (
            shuffle_weight as _aiter_shuffle_weight,
        )

        shuffle_weight = shuffle_weight or (
            lambda w: _aiter_shuffle_weight(w, layout=(16, 16))
        )
        shuffle_scale = shuffle_scale or shuffle_mxfp8_bpreshuffle_scale

    def raw(scale):
        return scale.contiguous().view(torch.uint8)

    w1_g = interleave_gate_up_rows(w1.contiguous())
    s1_g = interleave_gate_up_rows(raw(w1_scale))
    return {
        "w1": shuffle_weight(w1_g).contiguous().unsqueeze(0),
        "w1_scale": raw(shuffle_scale(s1_g.view(w1_scale.dtype))).unsqueeze(0),
        "w2": shuffle_weight(w2.contiguous()).contiguous().unsqueeze(0),
        "w2_scale": raw(shuffle_scale(w2_scale.contiguous())).unsqueeze(0),
    }


# ---- the per-call hand-off to MoriV2ModularKernel ----

_SLOT = threading.local()


class PendingSharedExperts:
    """One MoE call's prepared ``SharedExperts`` and whether MegaMoE took it."""

    __slots__ = ("shared_experts", "consumed")

    def __init__(self, shared_experts) -> None:
        self.shared_experts = shared_experts
        self.consumed = False


@contextlib.contextmanager
def mega_fused_shared(shared_experts):
    """Offer ``shared_experts`` to the next MegaMoE call in this scope; yields its ``PendingSharedExperts``."""
    prev = getattr(_SLOT, "value", None)
    pending = PendingSharedExperts(shared_experts)
    _SLOT.value = pending
    try:
        yield pending
    finally:
        _SLOT.value = prev


def take_mega_fused_shared():
    """The pending ``SharedExperts`` (once per scope), or None."""
    pending = getattr(_SLOT, "value", None)
    if pending is None or pending.consumed:
        return None
    pending.consumed = True
    return pending.shared_experts


_SLOT_INSIDE = threading.local()


class PendingSharedInside:
    """One MoE call's prepared ``SharedExperts`` and routed scale, for a MegaMoE that scales and adds itself."""

    __slots__ = ("consumed", "routed_scale", "shared_experts")

    def __init__(self, shared_experts, routed_scale: float) -> None:
        self.shared_experts = shared_experts
        self.routed_scale = float(routed_scale)
        self.consumed = False


@contextlib.contextmanager
def mega_shared_inside(shared_experts, routed_scale: float):
    """Offer ``shared_experts`` and the routed scale to the next MegaMoE call in this scope (ATOM_M3_MEGA_SHARED_INSIDE)."""
    prev = getattr(_SLOT_INSIDE, "value", None)
    pending = PendingSharedInside(shared_experts, routed_scale)
    _SLOT_INSIDE.value = pending
    try:
        yield pending
    finally:
        _SLOT_INSIDE.value = prev


def take_mega_shared_inside():
    """The pending ``PendingSharedInside`` (once per scope), or None."""
    pending = getattr(_SLOT_INSIDE, "value", None)
    if pending is None or pending.consumed:
        return None
    pending.consumed = True
    return pending
