# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

###############################################################################
#
# See LICENSE for license information.
###############################################################################

"""CONFIG_BUILD / ARGS / MODEL_BUILD patch helpers."""

from __future__ import annotations

from importlib import import_module, reload
from typing import Any

from atomrl.lumen.patches.registry import PatchPhase, PatchRegistry, apply_patches
from atomrl.lumen.patches.types import PatchResult


def _ensure_builder(module_name: str, patch_name: str) -> None:
    module = import_module(f".{module_name}", __name__)
    # Tests can clear the registry and reload only some phases. Check one
    # registration from this module so we never reload a live builder twice.
    if not any(spec.name == patch_name for spec in PatchRegistry.all()):
        reload(module)


def _ensure_builders() -> None:
    _ensure_builder("megatron_args", "common_megatron_args")
    _ensure_builder("dsv4", "dsv4_config_core")
    _ensure_builder("llama", "lumen_gpt_config")


def apply_config_build(
    config: Any,
    args: Any,
    *,
    tags: set[str] | None = None,
) -> dict[str, PatchResult]:
    """Apply CONFIG_BUILD patches to a Megatron ``TransformerConfig``."""
    _ensure_builders()
    return apply_patches(
        PatchPhase.CONFIG_BUILD,
        config=config,
        args=args,
        tags=tags,
    )


def apply_args_patches(
    parser: Any,
    *,
    tags: set[str] | None = None,
    names: set[str] | None = None,
    **kwargs: Any,
) -> dict[str, PatchResult]:
    """Register CLI argument groups via ARGS-phase patches."""
    _ensure_builders()
    return apply_patches(
        PatchPhase.ARGS,
        parser=parser,
        tags=tags,
        names=names,
        default_only=False,
        **kwargs,
    )


def apply_model_build(
    *,
    config: Any,
    args: Any,
    tags: set[str] | None = None,
    names: set[str] | None = None,
    **kwargs: Any,
) -> dict[str, PatchResult]:
    """Apply MODEL_BUILD side-effect patches before/after module construction."""
    _ensure_builders()
    _ensure_builder("megatron_model", "core_attention_spec")
    return apply_patches(
        PatchPhase.MODEL_BUILD,
        config=config,
        args=args,
        tags=tags,
        names=names,
        default_only=False,
        **kwargs,
    )
