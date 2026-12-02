# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL: High-performance RL post-training for LLMs on AMD GPUs."""

import os as _os


def _apply_fsdp_hw_queues() -> None:
    """Opt-in workaround: cap the HIP hardware queues per device.

    With the default of 4 queues, the first FSDP2 forward at world size 2 (Qwen3-0.6B,
    ATOM engine) can stall on a cross-queue wait between the compute and RCCL streams.
    ``ATOMRL_FSDP_HW_QUEUES=1`` (or a queue count such as ``2``) sets
    ``GPU_MAX_HW_QUEUES``. It is off by default, and a ``GPU_MAX_HW_QUEUES`` the user
    already exported wins. HIP reads the variable when it initializes, so this runs when
    the package is first imported, before torch or aiter are loaded.
    """
    value = _os.environ.get("ATOMRL_FSDP_HW_QUEUES", "").strip().lower()
    if value in ("", "0", "false", "off", "no"):
        return
    if "GPU_MAX_HW_QUEUES" in _os.environ:
        return
    _os.environ["GPU_MAX_HW_QUEUES"] = value if value.isdigit() else "1"


_apply_fsdp_hw_queues()

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("atomrl") or None
except PackageNotFoundError:
    __version__ = None

if __version__ is None:
    try:
        # Keep source-checkout compatibility when only the root ATOM package
        # has been installed.
        __version__ = version("atom")
    except PackageNotFoundError:
        __version__ = "0.1.0"
