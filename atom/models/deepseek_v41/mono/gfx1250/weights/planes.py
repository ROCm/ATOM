# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The step kernel's expert weights. The routed experts it reads in place, as the production MoE keeps them; the FP8
shared expert in its own plane (``pack_shared``): per expert ``EXPU`` units of ``UNIT8`` bytes -- 18 x 160 gate/up
units ((group, K step, tile) order) then 320 x 5 down units ((tile, K step) order).
"""

import functools
import logging

import numpy as np
import torch

from atom.model_ops.linear import weight_is_stored_preshuffled
from atom.models.deepseek_v41.mono.gfx1250.abi import dims as D
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

H, I = D.HID, D.MOE_I  # hidden, the rank's intermediate slice (TP4: 576, TP8: 288)
PAD = (
    D.MOE_IPAD
)  # the MoE's intermediate width, padded (the kernel's strides assume it)
UGU, NUG, DNU, NDN = (
    160,
    I // 32,
    PAD // 128,
    H // 16,
)  # (the MoE kernel's: UG groups, the down's K units, its output tiles)
EXPU = NUG * UGU + NDN * DNU

# the routed experts as aiter's gfx1250 FlyDSL fused_moe keeps them (Mxfp4MoEMethod, FP8 activations: gate / up rows
# interleaved, then the 16 x 16 tile shuffle; scales n32k4), uint8 [E] + shape; the kernel's moe.py addresses them
ROUTED = {
    "mw13": ("w13_weight", (2 * PAD, H // 2)),
    "ms13": ("w13_weight_scale", (2 * PAD // 32, H // 32 * 32)),
    "mw2": ("w2_weight", (H, PAD // 2)),
    "ms2": ("w2_weight_scale", (H // 32, PAD // 32 * 32)),
}


def _is_iod_placed(weight: torch.Tensor) -> bool:
    """Whether aiter re-laid ``weight`` IOD-local at load: same shape and dtype, another layout."""
    try:
        from aiter.ops.flydsl.iod_locality import is_placed
    except ImportError:  # an aiter without the placement
        return False
    return is_placed(weight)


def routed_experts(experts) -> dict[str, torch.Tensor]:
    """A MoE layer's routed experts (its ``FusedMoE``) as the kernel reads them, refused unless in that layout."""
    method = experts.quant_method
    if (
        getattr(method, "use_triton", True)
        or not getattr(method, "is_guinterleave", False)
        or not getattr(experts.w13_weight, "is_shuffled", False)
    ):
        raise MonoUnsupported(
            "single-launch step: routed experts not in the FlyDSL fused_moe GUGU layout"
        )
    if _is_iod_placed(experts.w13_weight) or _is_iod_placed(experts.w2_weight):
        raise MonoUnsupported(
            "single-launch step: routed experts IOD-placed, a layout its kernel does not read"
        )
    out = {}
    for key, (name, shape) in ROUTED.items():
        t = getattr(experts, name).data.view(torch.uint8)
        if tuple(t.shape[1:]) != shape or not t.is_contiguous():
            raise MonoUnsupported(
                f"single-launch step: {name} {tuple(t.shape)}, expected [E]{list(shape)}"
            )
        out[key] = t
    return out


UNIT8 = 2176  # an FP8 unit: 32 lanes x 64 weight bytes + 32 lanes x 4 E8M0 scale codes


def unshuffle_weight(w, out=None):
    """The checkpoint row-major ``[N, K]`` FP8 bytes of a weight ``shuffle_weights`` rearranged in place for the
    preshuffled GEMM (aiter ``shuffle_weight``, layout (16, 16), one byte an element: ``[N/16][16][K/32][2][16]`` ->
    ``[N/16][K/32][2][16][16]``), written into ``out`` (uint8 ``[N, K]``) when given."""
    n, k = w.shape
    x = w.view(torch.uint8).reshape(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4)
    if out is None:
        return x.reshape(n, k).contiguous()
    out.view(n // 16, 16, k // 32, 2, 16).copy_(x)
    return out


def stored_preshuffled(linear) -> bool:
    """Whether ``LinearBase.process_weights_after_loading`` shuffled this FP8 linear's weight in place for the
    preshuffled group32 GEMM (decided the way the loader decided it)."""
    rows = getattr(linear, "native_a8_group_rows", None)
    return rows is not None and weight_is_stored_preshuffled(
        linear.quant_type,
        linear.params_dtype,
        needs_preshuffled_weight=getattr(linear, "needs_preshuffled_weight", False),
        native_group_rows=rows,
    )


def checkpoint_bytes(weight, shuffled: bool):
    """A loaded FP8 weight as checkpoint row-major bytes ``[N, K]`` (uint8): the parameter itself, or (``shuffled``) a
    temporary unshuffled copy (``pack_shared``'s input, never bound)."""
    return unshuffle_weight(weight) if shuffled else weight.view(torch.uint8)


def checkpoint_weight(linear, reg, name: str):
    """A loaded FP8 linear's weight as checkpoint row-major bytes ``[N, K]`` (uint8): the parameter itself when stored
    so (read in place), else its unshuffled copy, made through ``reg`` (``gfx1250.derived.Derived``).
    """
    w = linear.weight
    if not stored_preshuffled(linear):
        return w.data.view(torch.uint8)
    return reg.derive(
        name,
        unshuffle_weight,
        w,
        out=torch.empty(tuple(w.shape), dtype=torch.uint8, device=w.device),
    )


def _pack_shared_from(
    gate_up, gate_up_scale, w2, w2_scale, out, shuffled=(False, False)
):
    return pack_shared_local(
        checkpoint_bytes(gate_up, shuffled[0]),
        gate_up_scale,
        checkpoint_bytes(w2, shuffled[1]),
        w2_scale,
        out=out,
    )


def pack_shared(shared, reg, name: str):
    """The FP8 shared expert plane of one MoE block's ``shared_experts`` module (gate_up_proj, w2), made through
    ``reg``."""
    gu, w2 = shared.gate_up_proj, shared.w2
    return reg.derive(
        name,
        functools.partial(
            _pack_shared_from, shuffled=(stored_preshuffled(gu), stored_preshuffled(w2))
        ),
        gu.weight,
        gu.weight_scale,
        w2.weight,
        w2.weight_scale,
        out=torch.empty((EXPU, UNIT8), dtype=torch.uint8, device=gu.weight.device),
    )


def _maps8():
    lane = np.arange(32)
    r = lane % 16
    bb = np.arange(16)
    wofs = (
        16 * (lane // 16)[:, None, None]
        + 32 * np.arange(4)[None, :, None]
        + bb[None, None, :]
    )  # [32][4][16]
    tp = np.arange(NUG * 4)
    ug_rows = np.where(
        r[None, :] < 8,
        tp[:, None] * 8 + r[None, :],
        I + tp[:, None] * 8 + (r[None, :] - 8),
    )
    ug_off = np.arange(40)[:, None, None, None] * 128 + wofs[None]
    g, tl = tp // 4, tp % 4
    ug_u = (g[:, None] * 40 + np.arange(40)[None, :]) * 4 + tl[:, None]
    dn_rows = np.arange(NDN)[:, None] * 16 + r[None, :]
    dn_off = np.arange(DNU)[:, None, None, None] * 128 + wofs[None]
    dn_u = NUG * UGU + np.arange(NDN)[:, None] * DNU + np.arange(DNU)[None, :]
    sc_ug = np.arange(40)[:, None] * 4 + np.arange(4)[None, :]
    sc_dn = np.arange(DNU)[:, None] * 4 + np.arange(4)[None, :]
    return ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn


def pack_shared_local(gate_up, gate_up_scale, w2, w2_scale, out=None):
    """The FP8 shared expert's plane ``[EXPU][UNIT8]`` (same unit order as the routed planes; lane l: row l % 16, K
    chunks 16 (l // 16) + 32 c, c < 4) from the rank's loaded parameters, checkpoint layout (``unshuffle_weight``
    first if the loader shuffled them): gate_up ``[2 I][H]`` (gate rows then up rows) with its 32 x 32 block scales
    ``[2 I / 32][H / 32]``, w2 ``[H][I]`` with ``[H / 32][I / 32]``; into ``out`` when given (every byte written).
    """
    dev = gate_up.device
    if tuple(gate_up.shape) != (2 * I, H) or tuple(w2.shape) != (H, I):
        raise MonoUnsupported(
            f"shared expert gate_up {tuple(gate_up.shape)} / w2 {tuple(w2.shape)}: the plane reads the rank's {I}-wide share as the loader stores it, unpadded"
        )
    ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn = [
        torch.as_tensor(a, device=dev) for a in _maps8()
    ]
    ug = gate_up.view(torch.uint8)
    ugs = gate_up_scale.view(torch.uint8).repeat_interleave(32, 0)  # a code a row
    dn = w2.view(torch.uint8)
    dns = w2_scale.view(torch.uint8).repeat_interleave(32, 0)
    if out is None:
        out = torch.empty((EXPU, UNIT8), dtype=torch.uint8, device=dev)
    out[ug_u.reshape(-1), :2048] = ug[
        ug_rows[:, None, :, None, None], ug_off[None]
    ].reshape(NUG * 4 * 40, 2048)
    out[ug_u.reshape(-1), 2048:] = ugs[
        ug_rows[:, None, :, None], sc_ug[None, :, None, :]
    ].reshape(NUG * 4 * 40, 128)
    kd = dn.shape[1]
    w = dn[dn_rows[:, None, :, None, None], dn_off.clamp(max=kd - 1)[None]]
    w = torch.where(
        (dn_off < kd)[None], w, torch.zeros((), dtype=torch.uint8, device=dev)
    )
    out[dn_u.reshape(-1), :2048] = w.reshape(NDN * DNU, 2048)
    sc = dns[dn_rows[:, None, :, None], sc_dn.clamp(max=NUG - 1)[None, :, None, :]]
    sc = torch.where(
        (sc_dn < NUG)[None, :, None, :],
        sc,
        torch.full((), 127, dtype=torch.uint8, device=dev),
    )
    out[dn_u.reshape(-1), 2048:] = sc.reshape(NDN * DNU, 128)
    return out
