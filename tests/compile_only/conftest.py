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
the stack fails these tests, and so does a test that initializes CUDA, on any
host: one that uses a GPU belongs in tests/gpu. Nothing here asks the driver
whether a GPU is visible: the query opens /dev/kfd, and the worker's exit then
preempts the queues of every process running on the GPUs.
"""

import importlib

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def compile_only_stack():
    """Fail, rather than skip, on a host without the stack."""
    for name in ("aiter", "triton", "flydsl"):
        importlib.import_module(name)


@pytest.fixture(autouse=True)
def leaves_cuda_uninitialized():
    """Fail a test that initializes CUDA: it belongs in tests/gpu."""
    was_initialized = torch.cuda.is_initialized()
    yield
    if not was_initialized and torch.cuda.is_initialized():
        pytest.fail(
            "this test initialized CUDA: a test that uses a GPU belongs in "
            "tests/gpu, not tests/compile_only",
            pytrace=False,
        )
