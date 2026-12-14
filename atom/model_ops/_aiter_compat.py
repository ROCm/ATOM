# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Small compatibility helpers for optional AIter operation imports."""

from __future__ import annotations

import importlib


def load_optional_aiter_op(module_path: str, api_name: str):
    """Return an AIter operation, or None only when its module is unavailable.

    A missing dependency of the requested module is not treated as an absent
    operation: surfacing that import error preserves the real installation
    failure instead of hiding it behind ATOM's compatibility message.
    """
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        missing = exc.name
        if missing is None or not (
            missing == module_path or module_path.startswith(f"{missing}.")
        ):
            raise
        return None
    return vars(module).get(api_name)
