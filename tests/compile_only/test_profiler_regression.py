# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""
Profiler regression test for HIP graph replay: the profiler backend libtorch
links, read without a GPU.

Below ROCm 10, when PyTorch kineto is linked against librocprofiler-sdk.so
instead of libroctracer64.so, every hipGraphLaunch call incurs ~270us of
overhead from profiler interception hooks, even when the profiler is not
collecting, and GPU occupancy of graph replay drops from ~97% to ~75%. This
checks the linkage, which is deterministic; replay timing on a shared CI host
is not.

ROCm 10's torch links rocprofiler-sdk by design, and that overhead is gone
there: on 10.3 (MI355X, ROCPROFILER_REGISTER_ENABLED=1) graph replay measures
98.1% occupancy and hipGraphLaunch 19.9us on average, against ~97% on 7.2.4.
So on ROCm 10 and later either backend is accepted.

Reference: ROCm/rocm-systems#4401, ROCm/pytorch#2579, ROCm/pytorch#3056
"""

import contextlib
import os
import subprocess

import pytest

from atom.process_env import rocm_major_version

# The first ROCm whose torch links rocprofiler-sdk without #4401's overhead.
_ROCPROFILER_SDK_FINE_FROM_ROCM = 10


def _get_libtorch_profiler_backend():
    """Check which profiler backend libtorch_cpu.so links against."""
    import torch

    libtorch_cpu = os.path.join(
        os.path.dirname(torch.__file__), "lib", "libtorch_cpu.so"
    )
    if not os.path.exists(libtorch_cpu):
        return "unknown"
    # No ldd, or ldd hung: the backend stays unknown.
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        result = subprocess.run(
            ["ldd", libtorch_cpu],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in result.stdout.splitlines():
            if "libroctracer64" in line:
                return "roctracer"
            if "librocprofiler-sdk" in line:
                return "rocprofiler-sdk"
    return "unknown"


class TestProfilerRegression:
    """Regression tests for profiler overhead on HIP graph replay."""

    def test_kineto_backend_has_no_graph_launch_overhead(self):
        """Below ROCm 10, PyTorch kineto links roctracer, not rocprofiler-sdk;
        on ROCm 10 and later, either (``rocm_major_version``: torch.version.hip
        is HIP's own version, 7.18 on ROCm 10.3)."""
        backend = _get_libtorch_profiler_backend()
        major = rocm_major_version()
        if major is not None and major >= _ROCPROFILER_SDK_FINE_FROM_ROCM:
            assert backend in (
                "rocprofiler-sdk",
                "roctracer",
            ), f"Unexpected profiler backend on ROCm {major}: {backend}"
            return
        if backend == "rocprofiler-sdk":
            pytest.fail(
                "libtorch_cpu.so links librocprofiler-sdk.so instead of "
                "libroctracer64.so. This causes ~270us overhead per "
                "hipGraphLaunch. See ROCm/pytorch#2579 for the fix."
            )
        assert backend == "roctracer", f"Unexpected profiler backend: {backend}"
