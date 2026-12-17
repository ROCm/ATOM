# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""rocprofiler-register and the torch profiler.

The ROCm 10 image sets ``ROCPROFILER_REGISTER_ENABLED=0``: with it on,
``import torch`` attaches rocprofiler-register as a profiler tool, and an
attached tool turns off HIP's device-memory queue signals, which cost
MI355X 8-12% of end-to-end decode. With it off, though, kineto has no
rocprofiler to record GPU activity through, so a torch profiler trace
silently carries no GPU kernels.

A run that asks for a torch profiler trace therefore turns it back on for
the GPU workers it spawns, and says that the trace's launch timings are not
those of a production run.
"""

import logging
import os
from collections.abc import MutableMapping

logger = logging.getLogger("atom")

ROCPROFILER_REGISTER_ENABLED = "ROCPROFILER_REGISTER_ENABLED"


def enable_rocprofiler_for_torch_profiler(
    environ: MutableMapping[str, str] | None = None,
) -> bool:
    """Re-enable rocprofiler-register for a torch profiler run.

    Call before the GPU workers are spawned: they read the variable when they
    import torch, and inherit it from this process's environment. Returns
    whether the variable was changed. Only an explicit ``0`` is overridden; an
    unset variable is already rocprofiler-register's default (enabled), and
    any other value is the user's own choice.
    """
    env = os.environ if environ is None else environ
    if env.get(ROCPROFILER_REGISTER_ENABLED) != "0":
        return False
    env[ROCPROFILER_REGISTER_ENABLED] = "1"
    logger.warning(
        "torch profiler requested: setting %s=1 (was 0) so the trace records "
        "GPU activity. This turns off HIP's device-memory queue signals for "
        "this run, so kernel launch timings in the trace are slower than in "
        "an unprofiled run.",
        ROCPROFILER_REGISTER_ENABLED,
    )
    return True
