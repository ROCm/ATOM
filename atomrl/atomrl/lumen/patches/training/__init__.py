# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TRAINING-phase patch helpers."""

from __future__ import annotations

from typing import Any

from atomrl.lumen.patches.registry import PatchPhase, PatchRegistry, apply_patches
from atomrl.lumen.patches.types import PatchResult


def apply_training_patches(
    *,
    tags: set[str] | None = None,
    names: set[str] | None = None,
    **kwargs: Any,
) -> dict[str, PatchResult]:
    """Apply TRAINING-phase patches (Megatron setup/eval hooks)."""
    PatchRegistry.ensure_module("training.megatron_hooks", "gc_freeze_hook")
    return apply_patches(
        PatchPhase.TRAINING,
        tags=tags,
        names=names,
        default_only=False,
        **kwargs,
    )
