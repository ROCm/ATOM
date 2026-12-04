# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared pytest configuration for AtomRL-owned tests."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

HF_PATCH = Path(__file__).parents[1] / "atomrl/lumen/ops/attention/hf_patch.py"


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires one ROCm GPU")
    config.addinivalue_line("markers", "multigpu: requires multiple ROCm GPUs")


@pytest.fixture
def load_hf_patch(monkeypatch):
    """Load ``hf_patch.py`` on its own under a stand-in ``atomrl.lumen.ops.attention`` (the real
    package needs AITER and a GPU), with the given ``attention``; restores PyTorch's SDPA after.
    """
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention

    def load(attention=lambda q, k, v, **kwargs: q):
        pkg = types.ModuleType("atomrl.lumen.ops.attention")
        pkg.attention = attention
        monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
        spec = importlib.util.spec_from_file_location(
            f"{pkg.__name__}.hf_patch", HF_PATCH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pkg.hf_patch = module
        monkeypatch.setitem(sys.modules, spec.name, module)
        return module

    yield load
    F.scaled_dot_product_attention = original
