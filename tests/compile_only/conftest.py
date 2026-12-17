# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The compile-only unit suite: every test under tests/compile_only needs the
aiter / triton / FlyDSL stack but no GPU -- it builds kernels for an arch and
checks what they compile to (build keys, plans, layouts, hand-off contracts,
the build gate) without launching one.

.github/scripts/run_compile_only_unit_tests.sh runs it with no GPU visible,
beside the GPU suite (tests/gpu) on the GPU runner's CPU cores; the rest of
tests/ is the CPU suite (.github/scripts/run_unit_tests.sh). A host without
the stack fails these tests, and so does one that shows them a GPU: a test
that needs one belongs in tests/gpu, and only a GPU-less run tells.
"""

import importlib
import os

import pytest
import torch


@pytest.fixture
def aiter_quant_arch(monkeypatch):
    """AITER's Triton quant module queries the driver at import, ignoring ARCH."""
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: os.environ["ARCH"])


@pytest.fixture(scope="session", autouse=True)
def compile_only_host():
    """Fail, rather than skip, on a host without the stack or with a GPU."""
    for name in ("aiter", "triton", "flydsl"):
        importlib.import_module(name)
    if torch.cuda.is_available():
        pytest.fail(
            "tests/compile_only runs with no GPU visible: "
            "run it with .github/scripts/run_compile_only_unit_tests.sh",
            pytrace=False,
        )
