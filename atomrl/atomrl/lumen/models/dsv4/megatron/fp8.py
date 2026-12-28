# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lumen FP8 hooks for DSV4 native Megatron training."""

from __future__ import annotations

import os


def dsv4_linear_fp8_enabled() -> bool:
    return os.environ.get("LUMEN_DSV4_LINEAR_FP8", "0") == "1"


def register_dsv4_megatron_cli(parser) -> None:
    """Register Lumen FP8 CLI flags on the Megatron parser."""
    from atomrl.lumen.patches.builders import apply_args_patches

    apply_args_patches(parser, names={"common_megatron_args"})
