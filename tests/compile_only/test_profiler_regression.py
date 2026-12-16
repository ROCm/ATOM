# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""
Profiler regression test for HIP graph replay: the profiler backend libtorch
links, read without a GPU.

When PyTorch kineto is linked against librocprofiler-sdk.so instead of
libroctracer64.so, every hipGraphLaunch call incurs ~270us of overhead from
profiler interception hooks. The graph replay occupancy check on a GPU, and
the backend probe this test shares, are in tests/gpu/test_profiler_regression.py.

Reference: ROCm/rocm-systems#4401, ROCm/pytorch#2579, ROCm/pytorch#3056
"""

import pytest
from gpu.test_profiler_regression import _get_libtorch_profiler_backend


class TestProfilerRegression:
    """Regression tests for profiler overhead on HIP graph replay."""

    def test_kineto_backend_is_roctracer(self):
        """Verify PyTorch kineto links roctracer, not rocprofiler-sdk."""
        backend = _get_libtorch_profiler_backend()
        if backend == "rocprofiler-sdk":
            pytest.fail(
                "libtorch_cpu.so links librocprofiler-sdk.so instead of "
                "libroctracer64.so. This causes ~270us overhead per "
                "hipGraphLaunch. See ROCm/pytorch#2579 for the fix."
            )
        assert backend == "roctracer", f"Unexpected profiler backend: {backend}"
