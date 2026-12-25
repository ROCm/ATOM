# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPU unit suite: every test under tests/gpu needs a GPU (and runs with
the aiter / triton / FlyDSL stack). The tests that need the stack but no GPU
are the compile-only suite (tests/compile_only), the rest the CPU suite
(.github/scripts/run_unit_tests.sh). A host missing a GPU or the stack fails
these tests; nothing here skips for it.

.github/scripts/run_gpu_unit_tests.sh runs the tests not marked `multi_gpu`
over pytest-xdist workers, one GPU each (the worker's HIP_VISIBLE_DEVICES,
set where xdist starts it): what CI runs. `run_gpu_unit_tests.sh multi_gpu`
runs the `multi_gpu(n)` tests in one process that sees every GPU; CI does not
run them for now. The `multi_gpu` and `arch` markers are registered in
pyproject.toml and acted on here.
"""

import pytest
import torch
from aiter_stub import gpu_stack_missing


@pytest.fixture(scope="session", autouse=True)
def gpu_host():
    """Fail, rather than skip, a GPU test on a host without the GPU stack."""
    missing = gpu_stack_missing()
    if missing is not None:
        pytest.fail(f"tests/gpu runs on a GPU host: {missing}", pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def gpu_profiler(gpu_host):
    """Set torch.profiler up for GPU events before any test profiles.

    The first profile in a process decides whether kineto registers its GPU
    tracer. After a CPU-only one, every later profile records no GPU event, so
    a test that counts launches would depend on what its worker ran before.

    This is a PyTorch bug in 2.13 to 2.15, fixed in 2.16 by
    pytorch/pytorch#202625: remove this fixture once the CI image has it.
    """
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
        pass


def pytest_runtest_setup(item):
    # The arch first: a test for another arch skips whatever its GPU count.
    arch = item.get_closest_marker("arch")
    if arch is not None:
        # Read at setup, not at import: collecting needs no GPU.
        name = torch.cuda.get_device_properties(0).gcnArchName
        if not name.startswith(arch.args):
            pytest.skip(f"runs on {' / '.join(arch.args)}; this GPU is {name}")
    multi_gpu = item.get_closest_marker("multi_gpu")
    if multi_gpu is not None:
        (needed,) = multi_gpu.args
        visible = torch.cuda.device_count()
        if visible < needed:
            pytest.fail(
                f"needs {needed} GPUs in one process, {visible} visible: "
                "run it with `run_gpu_unit_tests.sh multi_gpu`",
                pytrace=False,
            )
