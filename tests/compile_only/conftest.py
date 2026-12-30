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
the stack fails these tests. During this directory's test module imports,
fixture setup and execution, public capability queries see an empty device
set without calling the driver. Initialization and raw driver probes fail.
Parent conftests and unrelated suites are outside this scope.
"""

import importlib
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def compile_only_stack():
    """Fail, rather than skip, on a host without the stack."""
    for name in ("aiter", "triton", "flydsl"):
        importlib.import_module(name)


def _reject_device_access(*args, **kwargs):
    pytest.fail(
        "CUDA access from compile-only tests belongs in tests/gpu", pytrace=False
    )


@contextmanager
def _no_devices(node):
    # runtest_protocol can receive nodes outside this directory in mixed runs.
    if not node.path.is_relative_to(Path(__file__).parent):
        yield
        return
    # is_available and device_count can open /dev/kfd even on a CPU worker.
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(torch.cuda, "is_available", lambda: False)
        guard.setattr(torch.cuda, "device_count", lambda: 0)
        guard.setattr(torch.cuda, "_lazy_init", _reject_device_access)
        for name in ("_cuda_getDeviceCount", "_cuda_init"):
            if hasattr(torch._C, name):
                guard.setattr(torch._C, name, _reject_device_access)
        yield


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report(collector):
    with _no_devices(collector):
        return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    with _no_devices(item):
        return (yield)
