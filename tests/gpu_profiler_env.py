# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""torch.profiler's GPU events where the image turns rocprofiler-register off.

The ROCm 10.3 images set ``ROCPROFILER_REGISTER_ENABLED=0``: HIP then registers
with no tool, and torch.profiler records no GPU event at all -- no kernel, no
memcpy -- while its CPU events are unchanged. HIP reads the variable when it
initializes, so a test cannot turn it back on in its own process once CUDA is
up (an earlier test on the same xdist worker usually has). A test
that counts or times GPU events runs itself again in a child process with it
on; on an image that leaves it on (ROCm 7.2.4) the test runs in place.

A test that reads only CPU events profiles ``ProfilerActivity.CPU`` alone and
needs none of this.
"""

import os
import subprocess
import sys

PROFILER_REGISTER_ENV = "ROCPROFILER_REGISTER_ENABLED"

# The child collects and runs one test; a GPU test's compile is the long part.
_RERUN_TIMEOUT_S = 900


def profiler_records_gpu_events() -> bool:
    """Whether torch.profiler in this process can see GPU activity."""
    return os.environ.get(PROFILER_REGISTER_ENV, "1") != "0"


def rerun_with_gpu_events(request) -> None:
    """Run ``request``'s test in a child process with rocprofiler-register on.

    The child inherits the environment, ``HIP_VISIBLE_DEVICES`` included, so it
    runs on this worker's GPU. Its output is printed, so the test's own report
    shows in this one's captured output; a child that does not pass fails it.
    """
    nodeid = request.node.nodeid
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-s", nodeid],
        cwd=request.config.rootpath,
        env={**os.environ, PROFILER_REGISTER_ENV: "1"},
        capture_output=True,
        text=True,
        timeout=_RERUN_TIMEOUT_S,
        check=False,
    )
    print(result.stdout)
    print(result.stderr, file=sys.stderr)
    assert result.returncode == 0, (
        f"{nodeid} with {PROFILER_REGISTER_ENV}=1 exited {result.returncode}:\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    )
