# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared pytest configuration for AtomRL-owned tests."""

import importlib.util
import sys
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires one ROCm GPU")
    config.addinivalue_line("markers", "multigpu: requires multiple ROCm GPUs")


@pytest.fixture
def module_from_file(monkeypatch):
    """Load a module from its file under the atomrl package, without running its
    package's ``__init__``, and register it in ``sys.modules`` for the test, so
    a later ``from <name> import ...`` finds it. AtomRL's CPU CI lacks what some
    packages import (AITER, CUDA kernels); this works for a module that itself
    imports none of that and no sibling module of its package."""
    import atomrl

    def load(name: str):
        path = (
            Path(atomrl.__file__)
            .parent.joinpath(*name.split(".")[1:])
            .with_suffix(".py")
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return load


@pytest.fixture
def blockwise2d_pow2(module_from_file):
    """Lumen's pure-torch weight quantizer; its package imports AITER."""
    return module_from_file("atomrl.lumen.ops.quantize.blockwise2d_pow2")
