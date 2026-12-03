# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MXFP4 training decisions that do not depend on a GPU or on AITER.

Which Linear weights train in MXFP4, how far the WGrad GEMM pads its rows,
when a GEMM may use AITER's tuned ASM kernel, and the warning a GEMM logs when
it runs in BF16 instead. ``atomrl.lumen.quantize`` imports AITER; this module
imports only torch, so the trainer and the CPU tests can use it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal

import torch

logger = logging.getLogger(__name__)

MXFP4_WGRAD_PADDINGS = ("block", "power2")
MXFP4_GEMM_BACKENDS = ("triton", "static")

# Below this the ASM kernel's weight preshuffle costs more than it saves.
MXFP4_ASM_MIN_WEIGHT_BYTES = 26 * 1024 * 1024

_MXFP4_BLOCK = 32
_MXFP4_POWER2_MIN_ROWS = 256

# (direction, N, K, reason) of every BF16 fallback already reported.
_FALLBACK_WARNED: set[tuple[str, int, int, str]] = set()


@dataclass
class MXFP4QuantWeightSelectionConfig:
    """Select MXFP4 Linear weights by fully-qualified parameter name."""

    mode: Literal["all_linear", "explicit"] = "all_linear"
    include_quant_weight: tuple[str, ...] = field(default_factory=tuple)
    exclude_quant_weight: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # tuple() would split a bare string into one-character patterns, and a
        # lone "*" among them matches every weight.
        for name in ("include_quant_weight", "exclude_quant_weight"):
            if isinstance(getattr(self, name), str):
                raise TypeError(
                    f"mxfp4_quant_weight_selection.{name} must be a list of "
                    "patterns, not a single string"
                )
        self.include_quant_weight = tuple(self.include_quant_weight)
        self.exclude_quant_weight = tuple(self.exclude_quant_weight)
        if self.mode not in ("all_linear", "explicit"):
            raise ValueError(
                "mxfp4_quant_weight_selection.mode must be 'all_linear' or "
                f"'explicit', got {self.mode!r}"
            )
        if self.mode == "explicit" and not self.include_quant_weight:
            raise ValueError(
                "mxfp4_quant_weight_selection.include_quant_weight must be "
                "non-empty when mode='explicit'"
            )
        if self.mode == "all_linear" and self.include_quant_weight:
            raise ValueError(
                "mxfp4_quant_weight_selection.include_quant_weight is only valid "
                "when mode='explicit'"
            )
        patterns = self.include_quant_weight + self.exclude_quant_weight
        if any(not isinstance(pattern, str) or not pattern for pattern in patterns):
            raise ValueError("MXFP4 quant weight patterns must be non-empty strings")

    @property
    def is_default(self) -> bool:
        return (
            self.mode == "all_linear"
            and not self.include_quant_weight
            and not self.exclude_quant_weight
        )


def coerce_mxfp4_quant_weight_selection(value) -> MXFP4QuantWeightSelectionConfig:
    if isinstance(value, Mapping):
        return MXFP4QuantWeightSelectionConfig(**dict(value))
    if isinstance(value, MXFP4QuantWeightSelectionConfig):
        return value
    raise TypeError(
        "mxfp4_quant_weight_selection must be an "
        "MXFP4QuantWeightSelectionConfig or mapping"
    )


def classify_mxfp4_weight(
    weight_fqn: str, selection: MXFP4QuantWeightSelectionConfig
) -> tuple[str, tuple[str, ...]]:
    """Return ``("excluded" | "unselected" | "selected", matching patterns)``.

    An exclude pattern wins over an include pattern.
    """
    excluded = tuple(
        pattern
        for pattern in selection.exclude_quant_weight
        if fnmatchcase(weight_fqn, pattern)
    )
    if excluded:
        return "excluded", excluded
    if selection.mode == "all_linear":
        return "selected", ()
    included = tuple(
        pattern
        for pattern in selection.include_quant_weight
        if fnmatchcase(weight_fqn, pattern)
    )
    if not included:
        return "unselected", ()
    return "selected", included


def check_mxfp4_selection_hits(
    selection: MXFP4QuantWeightSelectionConfig,
    include_hits: Mapping[str, int],
    exclude_hits: Mapping[str, int],
) -> None:
    """Refuse include patterns that selected nothing; warn on such exclude patterns.

    An include pattern that matches nothing is almost always a typo, and the
    weight it meant would silently train in BF16.
    """
    unmatched_exclude = [p for p, hits in exclude_hits.items() if hits == 0]
    if unmatched_exclude:
        logger.warning(
            "MXFP4 exclude_quant_weight patterns matched no Linear weight: %s",
            unmatched_exclude,
        )
    if selection.mode != "explicit":
        return
    unmatched = [p for p, hits in include_hits.items() if hits == 0]
    if unmatched:
        raise ValueError(
            "MXFP4 include_quant_weight patterns matched no eligible Linear "
            f"weight after output/BF16-layer/LoRA/exclude skips: {unmatched}"
        )


def validate_mxfp4_options(*, wgrad_padding: str, gemm_backend: str) -> None:
    if wgrad_padding not in MXFP4_WGRAD_PADDINGS:
        raise ValueError(
            f"mxfp4_wgrad_padding must be one of {MXFP4_WGRAD_PADDINGS}, "
            f"got {wgrad_padding!r}"
        )
    if gemm_backend not in MXFP4_GEMM_BACKENDS:
        raise ValueError(
            f"mxfp4_gemm_backend must be one of {MXFP4_GEMM_BACKENDS}, "
            f"got {gemm_backend!r}"
        )


def mxfp4_wgrad_target_rows(rows: int, padding: str, block: int = _MXFP4_BLOCK) -> int:
    """Rows the WGrad operands are zero-padded to before quantization.

    ``"block"`` pads to the next MXFP4 block. ``"power2"`` pads to a power of
    two of at least 256, so a run whose token count changes every step reuses a
    handful of GEMM shapes instead of compiling one per count.
    """
    if padding == "block":
        return -(-rows // block) * block
    if padding == "power2":
        return max(_MXFP4_POWER2_MIN_ROWS, 1 << max(rows - 1, 0).bit_length())
    raise ValueError(f"unknown MXFP4 WGrad padding {padding!r}")


def mxfp4_asm_eligible(
    *, arch: str, n: int, k: int, b_bytes: int, tuned_kernel: str | None
) -> bool:
    """Whether ``static`` dispatch sends an ``(N, K)`` MXFP4 GEMM to AITER's ASM kernel.

    The kernel exists on gfx950 only, and needs N and the packed K to be
    multiples of 16. ``tuned_kernel`` is the kernel AITER's tuned table names
    for the shape; a row that names a Triton or FlyDSL kernel, or no row, means
    no tuned ASM kernel.
    """
    return (
        arch == "gfx950"
        and n % 16 == 0
        and (k // 2) % 16 == 0
        and bool(tuned_kernel)
        and not tuned_kernel.startswith(("triton_", "flydsl_"))
        and b_bytes >= MXFP4_ASM_MIN_WEIGHT_BYTES
    )


def warn_mxfp4_bf16_fallback(
    direction: str, *, m: int, n: int, k: int, reason: str
) -> bool:
    """Warn, once per direction, layer shape and reason, that a GEMM runs in BF16.

    ``m`` is the token count, which changes every step; it is reported but not
    part of what makes a warning new. Returns whether this call warned.
    """
    key = (direction, int(n), int(k), reason)
    if key in _FALLBACK_WARNED:
        return False
    _FALLBACK_WARNED.add(key)
    logger.warning(
        "MXFP4 BF16 fallback: %s GEMM (M=%d, N=%d, K=%d) runs in BF16: %s",
        direction,
        m,
        n,
        k,
        reason,
    )
    return True


def invalidate_mxfp4_weight_caches(model) -> int:
    """Clear all module- and Parameter-local MXFP4 weight caches.

    Args:
        model: A module, or a list/tuple of model chunks.

    Returns:
        Number of cache entries removed. Calling this function repeatedly is
        safe; a second call returns zero.
    """
    chunks = list(model) if isinstance(model, (list, tuple)) else [model]
    removed = 0

    def _clear_cache(owner) -> int:
        had_cache = hasattr(owner, "_mxfp4_w_cache")
        if had_cache:
            del owner._mxfp4_w_cache
        if hasattr(owner, "_mxfp4_w_cache_version"):
            del owner._mxfp4_w_cache_version
        return int(had_cache)

    for chunk in chunks:
        for module in chunk.modules():
            removed += _clear_cache(module)
            # Native Lumen parallel linears cache on their Parameter because
            # they call the shared _do_gemm helper rather than the patched
            # module forward. Grouped MoE modules expose expert weights as
            # weight0..weightN instead of ``.weight``.
            for parameter in module._parameters.values():
                if isinstance(parameter, torch.Tensor):
                    removed += _clear_cache(parameter)
    return removed
