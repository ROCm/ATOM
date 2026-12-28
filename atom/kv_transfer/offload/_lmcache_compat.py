# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Import compatibility between LMCache <= 0.5.6 and >= 0.5.9 + lmcache_inprocess.

LMCache >= 0.5.9 moved the legacy in-process engine out of ``lmcache.v1.*`` and
``lmcache.utils`` into the companion ``lmcache_inprocess`` distribution under
``lmcache.inprocess.*``. Importing the legacy path first preserves test doubles
installed via ``sys.modules``; an explicit ``None`` tombstone in ``sys.modules``
is respected without falling back.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any


def import_inprocess(legacy_module: str, inprocess_module: str, attr: str) -> Any:
    """Import ``attr`` from ``legacy_module``, falling back to ``inprocess_module``."""
    if legacy_module in sys.modules:
        mod = sys.modules[legacy_module]
        if mod is None:
            raise ModuleNotFoundError(
                f"import of {legacy_module} halted; None in sys.modules",
                name=legacy_module,
            )
        if hasattr(mod, attr):
            return getattr(mod, attr)
    try:
        mod = importlib.import_module(legacy_module)
        if hasattr(mod, attr):
            return getattr(mod, attr)
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("lmcache")):
            raise
    mod = importlib.import_module(inprocess_module)
    return getattr(mod, attr)


__all__ = ["import_inprocess"]
