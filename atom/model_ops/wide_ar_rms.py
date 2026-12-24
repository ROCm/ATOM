# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""TP all-reduce + residual add + RMSNorm (+ MXFP8) of wide decode steps from an extension.

aiter's one-shot decode all-reduce + RMSNorm on gfx1250 TP4 (the k5 kernel) launches two
workgroups a row, more than the GPU's CUs from 129 rows on. An extension that registers
``minimax_m3.gfx1250.wide_ar_rms`` (``ext_kernels``) serves the calls of
``WIDE_AR_MIN_ROWS``..``ATOM_M3_WIDE_AR_MAX_ROWS`` rows with
``fused_ar_rms(x, residual, weight, eps, gemma_norm, mxfp8)``: its outputs, or None where it
declines. Every other call, every call it declines, and every call without the extension runs
aiter's fused op as before.

The ops below are opaque to torch.compile: the row gate runs when the call runs (a CUDA graph
keeps the choice of its capture), and the op takes the producer's output tensor itself, since a
deferred MoE tail or a residual tap is found by its storage (aiter ``moe_deferred_tail``).
``sp``: a call of the sequence-parallel residual helpers (the target model's layers under
ATOM_M3_PREFILL_SP_AR, decode steps included): a call the extension declines runs aiter's
sequence-parallel entry, and the extension is told (``fused_ar_rms(..., sp=True)``).
"""

import functools
import inspect
import logging

import torch

from atom.model_ops import ext_kernels
from atom.utils.custom_register import direct_register_custom_op

logger = logging.getLogger("atom")

EXT_NAME = "minimax_m3.gfx1250.wide_ar_rms"
# the first row count past aiter's Gluon-order one-shot range (k5 / Gluon AR + norm, <= 128 rows)
WIDE_AR_MIN_ROWS = 129
_LOGGED: set = set()


def _log_once(key: str, msg: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg)


def _extension(x: torch.Tensor, max_rows: int):
    """The extension module serving this call, or None (shape only: every rank decides alike)."""
    if x.dim() != 2 or not WIDE_AR_MIN_ROWS <= x.shape[0] <= max_rows:
        return None
    if not ext_kernels.registered(EXT_NAME):
        _log_once(
            "unregistered", f"wide AR + RMSNorm: no extension registered {EXT_NAME!r}"
        )
        return None
    try:
        return ext_kernels.load(EXT_NAME)
    except ImportError as e:
        _log_once("import", f"wide AR + RMSNorm: {EXT_NAME!r} does not import ({e})")
        return None


def wide_fused_allreduce_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma_norm: bool,
    max_rows: int,
    sp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, residual_out)`` of the TP all-reduce of ``x`` + ``residual`` + RMSNorm."""
    ext = _extension(x, max_rows)
    if ext is not None and (not sp or _takes_sp(ext)):
        got = ext.fused_ar_rms(x, residual, weight, eps, gemma_norm, False, **_sp(sp))
        if got is not None:
            return got
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm,
        tensor_model_parallel_sp_fused_allreduce_rmsnorm,
    )

    fused = (
        tensor_model_parallel_sp_fused_allreduce_rmsnorm
        if sp
        else tensor_model_parallel_fused_allreduce_rmsnorm
    )
    return fused(x, residual, weight, eps, gemma_norm=gemma_norm)


def _sp(sp: bool) -> dict:
    """``sp`` for the extension, only where set."""
    return {"sp": True} if sp else {}


@functools.cache
def _takes_sp(ext) -> bool:
    """Whether the extension's ``fused_ar_rms`` takes ``sp``; one that does not is not asked
    for the sequence-parallel helpers' calls (aiter's sequence-parallel entry runs them).
    """
    try:
        return "sp" in inspect.signature(ext.fused_ar_rms).parameters
    except (TypeError, ValueError):
        return False


def _wide_fused_allreduce_rmsnorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma_norm: bool,
    max_rows: int,
    sp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


def wide_fused_allreduce_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma_norm: bool,
    max_rows: int,
    sp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out, residual_out, scale)``: the all-reduce + RMSNorm quantized to MXFP8 (E4M3, one
    row-major E8M0 scale per 32 values), as aiter's ``quant_type="per_1x32"`` with
    ``quant_dtype=torch.float8_e4m3fn``."""
    ext = _extension(x, max_rows)
    if ext is not None and (not sp or _takes_sp(ext)):
        got = ext.fused_ar_rms(x, residual, weight, eps, gemma_norm, True, **_sp(sp))
        if got is not None:
            return got
    if sp:
        from aiter.dist.communication_op import (
            tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant as fused_sp,
        )

        return fused_sp(x, residual, weight, eps, gemma_norm=gemma_norm)
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm_quant as fused,
    )

    return fused(
        x,
        residual,
        weight,
        eps,
        quant_type="per_1x32",
        gemma_norm=gemma_norm,
        quant_dtype=torch.float8_e4m3fn,
    )


def _wide_fused_allreduce_rmsnorm_mxfp8_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma_norm: bool,
    max_rows: int,
    sp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # aiter's fake of its MXFP8 group quant (fused_allreduce_rmsnorm_group_quant_fake)
    from aiter.dist.ar_rms_quant import GROUP_QUANTS, scale_shape

    spec = GROUP_QUANTS["mxfp8"]
    return (
        torch.empty_like(x, dtype=spec.quant_dtype),
        torch.empty_like(residual),
        torch.empty(
            scale_shape(spec, x.shape),
            dtype=spec.scale_dtype,
            device=x.device,
        ),
    )


wide_fused_allreduce_rmsnorm_op = direct_register_custom_op(
    op_name="m3_wide_fused_allreduce_rmsnorm",
    op_func=wide_fused_allreduce_rmsnorm,
    mutates_args=[],
    fake_impl=_wide_fused_allreduce_rmsnorm_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
wide_fused_allreduce_rmsnorm_mxfp8_op = direct_register_custom_op(
    op_name="m3_wide_fused_allreduce_rmsnorm_mxfp8",
    op_func=wide_fused_allreduce_rmsnorm_mxfp8,
    mutates_args=[],
    fake_impl=_wide_fused_allreduce_rmsnorm_mxfp8_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
