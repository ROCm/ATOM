# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A layer's MXFP8 shared expert, run inside its gfx1250 MegaMoE call.

``MegaMoEGfx1250.forward(shared_experts=)`` (ROCm/aiter#7345) runs a local FP8
shared FFN next to the routed experts and adds it in the combine, so the call
returns ``routed + shared``. ``attach_mori_shared_expert`` decides at
construction whether a layer does that (``ATOM_MEGA_LOCAL_SHARED_EXPERT``), by
the attribute the gfx950 MegaMoE uses too, ``FusedMoE._shared_in_expert``: the
model's forward then neither runs the shared expert nor adds its output.

AITER reads the ``[gate | up]`` weight with its rows interleaved ``g0, u0, g1,
u1, ...``. ATOM holds it as ``[gate rows, up rows]`` in 16x16 tiles with one
E8M0 scale per 32x32 block, and gate and up scales differ, so no 32x32 scale
fits an interleaved block. The scales are therefore repeated per row, which is
exact, and handed over in AITER's 1x32 form; no weight is requantized. ``w2`` is
used as it is, with its scale in the same form.

The interleaved gate/up weight is a second copy (``2 * inter * hidden`` bytes a
layer) beside the parameter, which weight syncs and the weight cache keep
addressing. It is built at the first forward, before any graph capture, and
rewritten in place after a weight update (``refresh_shared_weights``), where
captured graphs read it.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import NamedTuple

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

# The MXFP8 GEMMs' group and the weight's preshuffle tile.
_GROUP = 32
_TILE = 16


class SharedWeights(NamedTuple):
    """One shared expert in ``SharedExperts``' layout, expert dimension first."""

    w1: torch.Tensor  # [1, 2 * inter, hidden]
    w1_scale: torch.Tensor  # [1, 2 * inter, hidden / 32]
    w2: torch.Tensor  # [1, hidden, inter], the parameter's own storage
    w2_scale: torch.Tensor  # [1, hidden, inter / 32]


@functools.cache
def _aiter_runs_shared_experts() -> bool:
    """Whether this AITER's MegaMoE takes ``shared_experts`` (ROCm/aiter#7345,
    whose ``SharedExperts`` also reads the 1x32 scales passed here)."""
    try:
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
        from aiter.ops.flydsl.shared_expert import SharedExperts  # noqa: F401
    except ImportError:
        return False
    return "shared_experts" in inspect.signature(MegaMoEGfx1250.forward).parameters


@functools.cache
def _log_once(message: str) -> None:
    logger.warning(message)


def _refusal(experts, shared_expert) -> str | None:
    """Why this layer's MegaMoE call cannot compute ``shared_expert``, or None."""
    from aiter import ActivationType
    from aiter.jit.utils.build_targets import is_gfx1250_family
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.distributed.ulysses_sp import sp_is_enabled
    from atom.model_ops.fused_moe import mori_v2_prepare_finalize
    from atom.model_ops.fused_moe.flydsl_mega_experts import (
        _shared_expert_layout_mismatch,
    )
    from atom.model_ops.moe import MegaMxfp4MoEMethod, Mxfp4MoEMethod

    method = experts.quant_method
    if not is_gfx1250_family(get_gfx_runtime()):
        return "it needs gfx1250"
    if not (envs.ATOM_MORI_V2 and experts.moe_config.use_mori_kernels):
        return "the layer does not run on MegaMoE (ATOM_MORI_V2=1 with EP)"
    if not envs.ATOM_MEGA_STAGE1_FUSED:
        return "MegaMoE's fused dispatch is off (ATOM_MEGA_STAGE1_FUSED=0)"
    if not envs.ATOM_MEGA_STAGE2_FUSED:
        return "MegaMoE's fused combine is off (ATOM_MEGA_STAGE2_FUSED=0)"
    wire = mori_v2_prepare_finalize.MEGA_DISPATCH_WIRE
    if wire != "fp4":
        return (
            f"MegaMoE's dispatch wire is {wire!r}, not 'fp4' "
            "(MEGA_DISPATCH_WIRE=fp4)"
        )
    if not isinstance(method, Mxfp4MoEMethod) or isinstance(method, MegaMxfp4MoEMethod):
        return "the routed experts are not MXFP4"
    if method.use_triton or method.use_triton_ep:
        return "the routed experts run on Triton"
    if experts._comm_fused_moe is not None or sp_is_enabled():
        return "the layer has a comm-fused or sequence-parallel MoE"
    if experts.combine_output_is_reduced():
        return "the combine's output is reduced further"
    # MegaMoE applies the routed activation and clamp to the shared expert too.
    if experts.activation != ActivationType.Silu:
        return "the routed experts are not SiLU-gated"
    if float(experts.swiglu_limit) != float(shared_expert.swiglu_limit):
        return (
            f"its clamp ({shared_expert.swiglu_limit}) is not the routed experts' "
            f"({experts.swiglu_limit})"
        )
    mismatch = _shared_expert_layout_mismatch(shared_expert)
    if mismatch is not None:
        return mismatch
    hidden, inter = shared_expert.w2.weight.shape
    if tuple(shared_expert.gate_up_proj.weight.shape) != (2 * inter, hidden):
        return "gate_up_proj and w2 disagree on the widths"
    if hidden % 256 or inter % 128:
        return f"hidden={hidden} is not a multiple of 256 or inter={inter} of 128"
    if not _aiter_runs_shared_experts():
        return "this AITER's MegaMoE takes no shared_experts (needs ROCm/aiter#7345)"
    return None


def attach_mori_shared_expert(
    experts, shared_expert, *, is_draft_layer: bool, tp_size: int
) -> bool:
    """Have ``experts``' MegaMoE call compute ``shared_expert``; returns whether
    it does. Decided once, at construction, from what every EP rank shares.

    Only with ``ATOM_MEGA_LOCAL_SHARED_EXPERT=1`` and for a target layer at TP 1.
    Anything else that keeps the shared expert apart is logged, once a reason."""
    if (
        not envs.ATOM_MEGA_LOCAL_SHARED_EXPERT
        or shared_expert is None
        or is_draft_layer
    ):
        return False
    reason = "it needs TP 1" if tp_size != 1 else _refusal(experts, shared_expert)
    if reason is not None:
        _log_once(
            "ATOM_MEGA_LOCAL_SHARED_EXPERT=1: the shared expert stays apart from "
            f"MegaMoE: {reason}"
        )
        return False
    # Not a submodule: registering it here would rename its parameters.
    object.__setattr__(experts, "_shared_in_expert", shared_expert)
    return True


def _interleave_halves(rows: torch.Tensor) -> torch.Tensor:
    """``[gate rows, up rows]`` -> ``g0, u0, g1, u1, ...``."""
    half = rows.shape[0] // 2
    return torch.stack((rows[:half], rows[half:]), dim=1).flatten(0, 1)


def _untile(weight: torch.Tensor) -> torch.Tensor:
    """The row-major bytes of a weight held in the (16, 16) preshuffle."""
    n, k = weight.shape
    tiles = weight.view(torch.uint8).view(n // _TILE, k // _TILE, _TILE, _TILE)
    return tiles.transpose(1, 2).reshape(n, k)


def _row_scales(scale: torch.Tensor) -> torch.Tensor:
    """32x32-block scales as the equal 1x32 ones, row-major."""
    return scale.view(torch.uint8).repeat_interleave(_GROUP, dim=0)


def pack_shared_weights(shared_expert) -> SharedWeights:
    """``shared_expert``'s weights as ``SharedExperts`` reads them (see the
    module docstring); every value and scale is kept bit for bit."""
    from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight

    gate_up, down = shared_expert.gate_up_proj, shared_expert.w2
    w1 = _interleave_halves(_untile(gate_up.weight.data)).view(gate_up.weight.dtype)
    w1_scale = _interleave_halves(_row_scales(gate_up.weight_scale.data))
    w2_scale = _row_scales(down.weight_scale.data)
    return SharedWeights(
        w1=shuffle_weight(w1, layout=(_TILE, _TILE)).unsqueeze(0),
        w1_scale=shuffle_mxfp8_bpreshuffle_scale(w1_scale).unsqueeze(0),
        w2=down.weight.data.unsqueeze(0),
        w2_scale=shuffle_mxfp8_bpreshuffle_scale(w2_scale).unsqueeze(0),
    )


def _shared_weights(experts) -> SharedWeights:
    weights = experts.__dict__.get("_mori_shared_weights")
    if weights is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE's shared-expert weights were not packed before graph capture"
            )
        weights = pack_shared_weights(experts._shared_in_expert)
        object.__setattr__(experts, "_mori_shared_weights", weights)
        _log_active(int(weights.w1.shape[1]) // 2, int(weights.w1.shape[2]))
    return weights


@functools.cache
def _log_active(inter: int, hidden: int) -> None:
    logger.info(
        "[MegaMoEGfx1250] the shared expert runs inside the MegaMoE call: "
        "inter=%d hidden=%d, %.1f MiB of repacked weights and scales a layer",
        inter,
        hidden,
        # w1, its scales and w2's.
        (2 * inter * hidden * (1 + 1 / _GROUP) + hidden * inter / _GROUP) / 2**20,
    )


@torch.inference_mode()
def refresh_shared_weights(experts) -> None:
    """Rewrite the packed copies from the parameters, in place, after a weight
    update. Nothing to do before the first forward has packed them."""
    held = experts.__dict__.get("_mori_shared_weights")
    if held is None:
        return
    fresh = pack_shared_weights(experts._shared_in_expert)
    for name in ("w1", "w1_scale", "w2_scale"):
        getattr(held, name).copy_(getattr(fresh, name))


def local_shared_experts(experts, x: torch.Tensor):
    """AITER's ``SharedExperts`` for a call on the rows ``x``, or None for a
    layer without an attached shared expert and for an empty rank.

    Reads the MXFP8 pair of ``x`` that the caller handed over
    (``moe_forward_shared_mxfp8``); quantizes ``x`` where there is none."""
    if experts._shared_in_expert is None or not x.shape[0]:
        return None
    from aiter.ops.flydsl.shared_expert import SharedExperts

    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.fused_moe.flydsl_mega_experts import _mega_shared_x_mxfp8

    pair = _mega_shared_x_mxfp8(experts)
    if pair is None or pair[0].shape[0] != x.shape[0]:
        pair = quantize_fp8(x)
    x_fp8, x_scale = pair
    return SharedExperts(
        x_fp8.contiguous(),
        x_scale.contiguous().view(torch.uint8),
        *_shared_weights(experts),
    )
