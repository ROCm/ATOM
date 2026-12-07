# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AITER SonicMoE entry points across AITER layouts.

Mainline AITER exposes SonicMoE as ``aiter.ops.triton.moe.sonicmoe``. The
``lumen/moe`` AITER branch, baked into the Qwen3-30B-A3B training image, keeps
the public API in ``aiter.ops.triton.sonicmoe`` and the kernels in
``aiter.ops.triton._triton_kernels.moe.sonicmoe``. Mainline is used when it is
installed; otherwise the branch layout is used.

Only the branch accepts ``scores_are_one``. Mainline always multiplies by the
router scores, which is exact when every score is 1.0.
"""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

MAINLINE = "aiter.ops.triton.moe.sonicmoe"
BRANCH_API = "aiter.ops.triton.sonicmoe"
BRANCH_KERNELS = "aiter.ops.triton._triton_kernels.moe.sonicmoe"
BRANCH_GEMM = BRANCH_KERNELS + ".grouped_gemm_triton"
BRANCH_ACTIVATION = BRANCH_KERNELS + ".activation_kernels"
BRANCH_BACKWARD = BRANCH_KERNELS + ".backward"


def _import(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


@functools.cache
def _mainline() -> ModuleType | None:
    return _import(MAINLINE)


def is_available() -> bool:
    """True when either AITER SonicMoE layout can be imported."""
    return _mainline() is not None or _import(BRANCH_API) is not None


def is_mainline() -> bool:
    return _mainline() is not None


def _api() -> ModuleType:
    module = _mainline() or _import(BRANCH_API)
    if module is None:
        raise ImportError(
            f"AITER SonicMoE is not installed: neither {MAINLINE} nor {BRANCH_API} "
            "can be imported"
        )
    return module


def _gemm_module() -> ModuleType:
    return _mainline() or importlib.import_module(BRANCH_GEMM)


def _activation_module() -> ModuleType:
    return _mainline() or importlib.import_module(BRANCH_ACTIVATION)


def activation_type():
    """The SonicMoE ``ActivationType`` enum."""
    return _api().SonicMoEActivationType


def moe_pre_routed_inputs(*args, scores_are_one: bool = False, **kwargs):
    """``moe_pre_routed_inputs``; ``scores_are_one`` is dropped on mainline."""
    if is_mainline():
        return _mainline().moe_pre_routed_inputs(*args, **kwargs)
    return _api().moe_pre_routed_inputs(*args, scores_are_one=scores_are_one, **kwargs)


def moe_general_routing_inputs(*args, **kwargs):
    return _api().moe_general_routing_inputs(*args, **kwargs)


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


@functools.cache
def _accepts_accumulate(gemm: Callable) -> bool:
    return "accumulate" in inspect.signature(gemm).parameters


def grouped_gemm(*args, accumulate: bool = False, **kwargs):
    """Sonic grouped GEMM; resolved per call so backend patches take effect.

    ``accumulate=True`` adds the product into ``out``. The ``lumen/moe`` kernel
    does that in place; otherwise the product is computed in ``out.dtype`` and
    added afterwards.
    """
    gemm = _gemm_module().grouped_gemm
    if is_mainline():
        _trim_wgrad_scales(args, kwargs)
    if not accumulate:
        return gemm(*args, **kwargs)
    if _accepts_accumulate(gemm):
        return gemm(*args, accumulate=True, **kwargs)
    out = kwargs.pop("out")
    kwargs["out_dtype"] = out.dtype
    return out.add_(gemm(*args, **kwargs))


def grouped_gemm_supports_scales() -> bool:
    """True when the grouped GEMM accepts blockwise ``A_scale`` / ``B_scale``."""
    try:
        gemm = _gemm_module().grouped_gemm
    except ImportError:
        return False
    return "A_scale" in inspect.signature(gemm).parameters


def activation_fwd(*args, **kwargs):
    return _activation_module().activation_fwd(*args, **kwargs)


def activation_bwd(*args, **kwargs):
    return _activation_module().activation_bwd(*args, **kwargs)


def patch_grouped_gemm(make_replacement: Callable[[Callable], Callable]) -> None:
    """Replace every module-level ``grouped_gemm`` the SonicMoE kernels call."""
    if is_mainline():
        targets = [_mainline()]
    else:
        targets = [
            importlib.import_module(BRANCH_GEMM),
            importlib.import_module(BRANCH_KERNELS),
            importlib.import_module(BRANCH_BACKWARD),
        ]
    replacement = make_replacement(targets[0].grouped_gemm)
    for module in targets:
        module.grouped_gemm = replacement
