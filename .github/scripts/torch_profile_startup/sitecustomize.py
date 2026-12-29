# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Only on PYTHONPATH during a profiled ATOM CI launch."""

import os
import sys

# HIP can export the library again after the server starts. Every fresh
# interpreter (including each spawned worker) must clear it before torch
# imports, or the SDK can initialize without Kineto. ROCm/rocm-systems#17494.
if os.environ.get("ENABLE_TORCH_PROFILER") == "1" and os.environ.pop(
    "ROCPROFILER_REGISTER_LIBRARY", None
):
    print(
        f"[ATOM profiler] pid={os.getpid()} cleared inherited ROCm registration, "
        f"torch_already_imported={'torch' in sys.modules}",
        file=sys.stderr,
    )
