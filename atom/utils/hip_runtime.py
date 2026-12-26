# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The HIP runtime this process already runs, called through ctypes.

A refused or failed HIP call also leaves its error as HIP's last error, and
torch raises that at its next kernel-launch check: a caller that recovers from
the failure resets it (`clear_hip_last_error`). `hipGetLastError` resets the
last error only; a sticky error (a corrupted context) stays.
"""

import ctypes
import functools
import logging
import os

import torch

logger = logging.getLogger("atom")


def mapped_libraries(prefix: str) -> list[str]:
    """Paths of the shared libraries named `prefix*` this process has loaded
    (`/proc/self/maps`), in load order."""
    paths: list[str] = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split(maxsplit=5)[-1].strip()
                if os.path.basename(path).startswith(prefix) and path not in paths:
                    paths.append(path)
    except OSError:
        pass
    return paths


@functools.cache
def hip_runtime():
    """The HIP runtime this process already runs -- the `libamdhip64` torch
    loaded (a ROCm wheel bundles its own, e.g. `torch/lib/libamdhip64.so.7`)
    -- or None.

    Not `CDLL("libamdhip64.so")`: that is the system's unversioned dev link,
    which a wheel-only install lacks and which can name a second, different
    runtime than torch's, with its own allocations and last error.
    """
    if not torch.version.hip:
        return None
    candidates = mapped_libraries("libamdhip64.so")
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    try:
        candidates += sorted(
            os.path.join(torch_lib, n)
            for n in os.listdir(torch_lib)
            if n.startswith("libamdhip64.so")
        )
    except OSError:
        pass
    candidates.append("libamdhip64.so")
    for path in candidates:
        try:
            hip = ctypes.CDLL(path)
        except OSError:
            continue
        logger.info("HIP runtime for ctypes calls: %s", path)
        return hip
    logger.warning("no HIP runtime found (tried %s)", ", ".join(candidates))
    return None


def clear_hip_last_error() -> int:
    """Reset HIP's last error after a refused or failed call; returns the
    error it held (0: none, or no HIP runtime)."""
    hip = hip_runtime()
    return 0 if hip is None else int(hip.hipGetLastError())
