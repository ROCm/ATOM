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
    """Run torch.profiler once with GPU activity before any test.

    Under ROCm 10.3 the first profile of a process decides whether GPU
    tracing is set up: after a CPU-only profile (test_output_transfer,
    test_sampler_greedy_rows) a later CUDA one records nothing, so
    test_dcp_topk's launch count reads 0 when it shares a worker with them.
    A GPU profile first keeps both kinds working for the whole process.
    """
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]):
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()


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
