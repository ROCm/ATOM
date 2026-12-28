# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""conftest's stand-in check against FlyDSL's real MLIR bindings; the rest of
the stand-in checks are in tests/test_aiter_stub.py."""

import importlib
import sys

from conftest import _is_stand_in


def test_a_submodule_an_extension_module_made_is_no_stand_in():
    """FlyDSL's MLIR bindings register ``ir`` and its siblings from their
    shared object (no spec, no file): installed code, not a stand-in."""
    # importing the bindings registers ``ir`` and its siblings in sys.modules
    importlib.import_module("flydsl._mlir.ir")

    ir = sys.modules["flydsl._mlir._mlir_libs._mlir.ir"]
    assert vars(ir).get("__spec__") is None
    assert not _is_stand_in(ir)
