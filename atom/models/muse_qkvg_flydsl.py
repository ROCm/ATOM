# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FlyDSL preshuffle A8W8 path for Muse's qkvg projection (N=4608, K=8192, 33..128 rows).

``encode_rows(x) @ weight_fp8.T`` with per-row fp32 ``x_scale`` and per-output-channel fp32
``w_scale`` into bf16 is exactly the contract of aiter's preshuffle a8w8 GEMM: row-major E4M3
``XQ`` [M, K], a (16, 16)-preshuffled E4M3 ``WQ`` [N, K] made once after loading with
``shuffle_weight(weight_fp8, layout=(16, 16))``, a per-token fp32 ``x_scale`` of M elements, a
per-channel fp32 ``w_scale`` of N elements, and a bf16 [M, N] output.

The projection calls the public
``aiter.ops.gemm_op_a8w8.gemm_a8w8_bpreshuffle`` entry, which reads the tuned rows
(``models/muse_spark_open/a8w8_bpreshuffle_tuned_gemm_muse_spark.csv``) through the strict
FlyDSL model scope.  It does not call the explicit-config preset entry (which bypasses config and
strict-scope selection and does not consume the tuned CSV).  The scope must be active: without
strict scope the public GEMM could pick a non-FlyDSL/CK fallback row, so the FlyDSL path is only
enabled when the strict scope is active on gfx950; an active strict scope with an unavailable
FlyDSL path fails loud in the attention weight loader instead of silently falling back.

The pre-existing Triton ``gemm_a8w8`` path (``muse_qkvg_gemm``) remains only as the development
comparison arm when FlyDSL is unavailable outside strict scope.  Nothing here reads an environment
variable.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("atom")

SHUFFLE_LAYOUT = (16, 16)
# fp8_projection_applies()'s decode / verify window (muse_fixed_fp8).
_ROWS_MIN = 33
_ROWS_MAX = 128


def flydsl_scope_active() -> bool:
    """Whether the process has an active model-scoped aiter config."""
    try:
        from aiter.jit.core import AITER_CONFIGS
    except Exception:  # noqa: BLE001 - older aiter / pure CPU stubs
        return False
    try:
        model_key = getattr(AITER_CONFIGS, "model_key", None)
        if callable(model_key):
            model_key = model_key()
    except Exception:  # noqa: BLE001 - a broken lookup means no active scope
        return False
    return isinstance(model_key, str) and bool(model_key.strip())


def _flydsl_available(n: int, k: int) -> tuple[bool, str]:
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        gfx = get_gfx_runtime()
        if gfx != "gfx950":
            return (
                False,
                f"chip is {gfx}, the FlyDSL preshuffle kernel is gfx950-only",
            )
        import flydsl  # noqa: F401
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
        from aiter.ops.shuffle import shuffle_weight  # noqa: F401

        if not callable(gemm_a8w8_bpreshuffle):
            return False, "aiter.ops.gemm_op_a8w8.gemm_a8w8_bpreshuffle is missing"
    except Exception as exc:  # report, do not swallow
        logger.debug("Muse qkvg FlyDSL unavailable", exc_info=True)
        return False, f"import failed: {type(exc).__name__}: {exc}"
    if n <= 0 or n % 16 != 0 or k <= 0 or k % 128 != 0:
        return (
            False,
            f"shape N={n} K={k} has no FlyDSL preshuffle kernel (needs N%16==0, K%128==0)",
        )
    if not flydsl_scope_active():
        return (
            False,
            "strict FlyDSL model scope is not active (refusing non-strict CK fallback)",
        )
    return (
        True,
        f"gfx950, public gemm_a8w8_bpreshuffle with strict FlyDSL scope N={n}, K={k}",
    )


_decision_logged_key = None


def qkvg_flydsl_decision(
    n: int, k: int, *, enabled: bool | None = None
) -> tuple[bool, str]:
    """(enabled, reason) for the FlyDSL preshuffle qkvg path; logged when the decision changes.

    Default is the FlyDSL public tuned path (``enabled=None``); ``enabled=False`` is an explicit
    development-comparison arm.  Never silent: a model that keeps the Triton path says why in
    the log.
    """
    global _decision_logged_key
    requested = True if enabled is None else bool(enabled)
    if requested:
        result = _flydsl_available(n, k)
    else:
        result = (
            False,
            "FlyDSL qkvg disabled by caller (development comparison arm)",
        )
    key = (bool(result[0]), result[1])
    if key != _decision_logged_key:
        _decision_logged_key = key
        logger.info(
            "Muse qkvg FlyDSL preshuffle path %s: %s",
            "ENABLED" if result[0] else "DISABLED",
            result[1],
        )
    return result


def preshuffle_qkvg_weight(weight_fp8: torch.Tensor) -> torch.Tensor:
    """``weight_fp8`` [N, K] E4M3 row-major -> its (16, 16) preshuffled aiter layout.

    The layout is aiter's ``shuffle_weight(w, layout=(16, 16))`` (the layout the FlyDSL
    preshuffle kernel's ``preshuffle_B`` view and the 8-wave ``b_preshuffled`` swizzle both
    read): the same [N, K] shape and dtype, permuted within 16-row x 32-column blocks.
    """
    if weight_fp8.ndim != 2 or weight_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "preshuffle_qkvg_weight wants a 2-D E4M3 weight, got "
            f"{weight_fp8.dtype} {tuple(weight_fp8.shape)}"
        )
    n, k = weight_fp8.shape
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(
            "preshuffle_qkvg_weight wants N % 16 == 0 and K % 32 == 0, got "
            f"N={n}, K={k}"
        )
    from aiter.ops.shuffle import shuffle_weight

    return shuffle_weight(weight_fp8, layout=SHUFFLE_LAYOUT).contiguous()


def flydsl_qkvg_gemm(
    x: torch.Tensor,
    weight_shuffled: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``encode_rows(x)`` x the preshuffled E4M3 qkvg weight -> bf16 ``[M, N]`` on FlyDSL.

    ``x`` [M, K] and ``weight_shuffled`` [N, K] are E4M3, ``x_scale`` holds M fp32 per-row
    scales and ``w_scale`` N fp32 per-channel scales (both accepted as [L] or [L, 1]).  The
    output comes from the public ``gemm_a8w8_bpreshuffle`` (tuned CSV selected by the strict FlyDSL scope).
    The strict scope is re-checked on every call so a reset scope fails loud instead of falling
    into the public op's non-strict CK fallback.
    """
    if bias is not None:
        raise ValueError("the FlyDSL preshuffle a8w8 epilogue fuses no fp8 bias")
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported output dtype {dtype}")
    if x.ndim != 2 or weight_shuffled.ndim != 2:
        raise ValueError("x and weight_shuffled must be 2-D")
    if x.dtype != torch.float8_e4m3fn or weight_shuffled.dtype != x.dtype:
        raise ValueError(
            "expected E4M3 x and weight, got " f"{x.dtype} and {weight_shuffled.dtype}"
        )
    m, k = x.shape
    n, weight_k = weight_shuffled.shape
    if weight_k != k:
        raise ValueError(f"K mismatch: x K={k}, weight K={weight_k}")
    if not (_ROWS_MIN <= m <= _ROWS_MAX):
        raise RuntimeError(
            f"Muse qkvg FlyDSL row window is {_ROWS_MIN}..{_ROWS_MAX}, got M={m}"
        )
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError(
            "the FlyDSL preshuffle a8w8 kernel reads fp32 scales, got "
            f"{x_scale.dtype} and {w_scale.dtype}"
        )
    if x_scale.numel() != m or w_scale.numel() != n:
        raise ValueError(
            f"expected {m} per-row x scales and {n} per-channel w scales, got "
            f"{x_scale.numel()} and {w_scale.numel()}"
        )
    if not flydsl_scope_active():
        raise RuntimeError(
            "Muse qkvg FlyDSL GEMM requires an active strict FlyDSL model "
            "scope (refusing non-strict CK fallback)"
        )

    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle

    return gemm_a8w8_bpreshuffle(
        x.contiguous(),
        weight_shuffled.contiguous(),
        x_scale.reshape(-1).contiguous(),
        w_scale.reshape(-1).contiguous(),
        bias=None,
        dtype=dtype,
    )
