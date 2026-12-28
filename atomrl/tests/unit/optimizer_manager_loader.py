# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Load atomrl's optimizer module where its package cannot be imported.

``atomrl.lumen.quantize`` imports AITER kernels when the package is imported,
and the CPU test environment has no AITER. ``optimizer_manager`` itself needs
only torch, so it is loaded from its file instead.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import atomrl.lumen

_PACKAGE = "atomrl.lumen.quantize"
_MODULE = f"{_PACKAGE}.optimizer_manager"
_PATH = Path(atomrl.lumen.__file__).parent / "quantize" / "optimizer_manager.py"


def load_optimizer_manager() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(_MODULE, _PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_optimizer_manager(monkeypatch) -> types.ModuleType:
    """Make ``from atomrl.lumen.quantize.optimizer_manager import ...`` work."""
    module = load_optimizer_manager()
    package = types.ModuleType(_PACKAGE)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, _PACKAGE, package)
    monkeypatch.setitem(sys.modules, _MODULE, module)
    return module
