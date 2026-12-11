# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AITER SonicMoE entry points.

SonicMoE is taken from mainline AITER, ``aiter.ops.triton.moe.sonicmoe``. That
build is a fixed dependency: there is no fallback to another layout, and a build
without the module fails with ``ImportError`` at the first call.

Mainline always multiplies the expert output by the router scores. Callers whose
scores are all 1.0 pass a tensor of ones, which is exact.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from types import ModuleType

MAINLINE = "aiter.ops.triton.moe.sonicmoe"


@functools.cache
def _sonicmoe() -> ModuleType:
    return importlib.import_module(MAINLINE)


def activation_type():
    """The SonicMoE ``ActivationType`` enum."""
    return _sonicmoe().SonicMoEActivationType


def moe_pre_routed_inputs(*args, **kwargs):
    return _sonicmoe().moe_pre_routed_inputs(*args, **kwargs)


def moe_general_routing_inputs(*args, **kwargs):
    return _sonicmoe().moe_general_routing_inputs(*args, **kwargs)


def _trim_wgrad_scales(args: tuple, kwargs: dict) -> None:
    """Cut segment scales to the exact row count mainline wgrad requires.

    Segment quantizers allocate ``cdiv(M, block) + E`` scale rows so the
    quantizer itself needs no host sync; only the first
    ``sum(cdiv(count_e, block))`` rows are written, in the same order mainline
    reads them.

    Mainline checks the row count with ``.item()`` on every FP8 wgrad call, so
    this call already synchronizes the host. Computing the count here moves
    that sync up by one call; the one inside mainline then finds an empty
    queue, so the trim adds a few microseconds, not a second stall.
    """
    if not kwargs.get("A_is_transposed") or kwargs.get("A_scale") is None:
        return
    cu_seqlens = args[2] if len(args) > 2 else kwargs["cu_seqlens"]
    block = kwargs.get("block_size", 128)
    rows = int(((cu_seqlens[1:] - cu_seqlens[:-1] + block - 1) // block).sum())
    kwargs["A_scale"] = kwargs["A_scale"][:rows]
    kwargs["B_scale"] = kwargs["B_scale"][:rows]


def grouped_gemm(*args, accumulate: bool = False, **kwargs):
    """Sonic grouped GEMM; resolved per call so backend patches take effect.

    ``accumulate=True`` adds the product into ``out``: it is computed in
    ``out.dtype`` and added afterwards.
    """
    gemm = _sonicmoe().grouped_gemm
    _trim_wgrad_scales(args, kwargs)
    if not accumulate:
        return gemm(*args, **kwargs)
    out = kwargs.pop("out")
    kwargs["out_dtype"] = out.dtype
    return out.add_(gemm(*args, **kwargs))


def activation_fwd(*args, **kwargs):
    return _sonicmoe().activation_fwd(*args, **kwargs)


def activation_bwd(*args, **kwargs):
    return _sonicmoe().activation_bwd(*args, **kwargs)


def patch_grouped_gemm(make_replacement: Callable[[Callable], Callable]) -> None:
    """Replace the ``grouped_gemm`` the SonicMoE kernels call."""
    module = _sonicmoe()
    module.grouped_gemm = make_replacement(module.grouped_gemm)
