# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which code generation the step kernel's FlyDSL build uses for xnack (read by LLVM from the environment before the first
build)."""

import logging

import torch

logger = logging.getLogger("atom")

NORETRY_PARAM = "/sys/module/amdgpu/parameters/noretry"


def _amdgpu_noretry() -> int | None:
    """The amdgpu module's ``noretry`` parameter (0: the GPU retries a faulting access, 1: it does not, -1: the driver's
    own default per platform); None where it cannot be read (no amdgpu module, no sysfs)."""
    try:
        with open(NORETRY_PARAM) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def xnack_off_codegen() -> None:
    """The step kernel is built with xnack-off code generation (no s_wait_xcnt after loads that overwrite their address
    registers, no REPLAY_MODE setreg): FlyDSL's LLVM reads LLVM_GFX1250_ANY_XNACK_CODEGEN for gfx1250 code objects with
    xnack "any" (the code object loads the same either way; the kernel's memory is HBM / pinned host / peer buffers,
    all resident, so no retry fault is expected). Chosen by the process's actual xnack mode: the device's gcnArchName
    (measured on ct3 / ct15, ci455 image: plain "gfx1250" and rocminfo "XNACK enabled: NO" with HSA_XNACK unset, 1 and
    0); a device reporting xnack+ keeps the default code generation. It is also kept where the amdgpu driver retries
    faults (``noretry`` 0) or the parameter cannot be read: the shorter code measured faster on platforms whose
    ``noretry`` is not 0 (ct7, e13-02: -19 us a step on TP4) and slower on one that retries (c3-2: +30.3 us a step)."""
    import os

    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    noretry = _amdgpu_noretry()
    if "xnack+" not in arch and noretry not in (None, 0):
        os.environ["LLVM_GFX1250_ANY_XNACK_CODEGEN"] = "0"
        logger.info(
            "V4.1 mono: xnack-off code generation (HSA_XNACK=%s, %s, noretry=%s)", os.environ.get("HSA_XNACK"), arch, noretry
        )
    else:
        os.environ.pop("LLVM_GFX1250_ANY_XNACK_CODEGEN", None)
        logger.info(
            "V4.1 mono: default xnack code generation (HSA_XNACK=%s, %s, noretry=%s)", os.environ.get("HSA_XNACK"), arch, noretry
        )
