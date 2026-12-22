# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which code generation the step kernel's FlyDSL builds use for xnack (LLVM reads it from the environment at each
compile: set only around those builds, ``codegen``)."""

import logging
import os
from contextlib import contextmanager

import torch

from atom.process_env import scoped_env

logger = logging.getLogger("atom")

NORETRY_PARAM = "/sys/module/amdgpu/parameters/noretry"


def _amdgpu_noretry() -> int | None:
    """The amdgpu module's ``noretry`` parameter (0: the GPU retries a faulting access, 1: it does not, -1: the driver's
    own default per platform); None where it cannot be read (no amdgpu module, no sysfs).
    """
    try:
        with open(NORETRY_PARAM) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


CODEGEN_ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"


def xnack_off_codegen() -> bool:
    """Whether the step kernel's builds use xnack-off code generation (no s_wait_xcnt after loads that overwrite their
    address registers, no REPLAY_MODE setreg): FlyDSL's LLVM reads LLVM_GFX1250_ANY_XNACK_CODEGEN for gfx1250 code
    objects with xnack "any" (the code object loads the same either way; the kernel's memory is HBM / pinned host / peer
    buffers, all resident, so no retry fault is expected). Chosen by the process's actual xnack mode: the device's
    gcnArchName (plain "gfx1250" and rocminfo "XNACK enabled: NO" with HSA_XNACK
    unset, 1 and 0); a device reporting xnack+ keeps the default code generation. It is also kept where the amdgpu driver
    retries faults (``noretry`` 0) or the parameter cannot be read: the shorter code measured faster on platforms whose
    ``noretry`` is not 0 (-19 us a step on TP4) and slower on one that retries (+30.3 us a step).
    The variable is set only around the step kernels' own builds (``codegen``), never for the process: any other kernel
    the process compiles (aiter, Triton, ...) may touch memory that relies on a retried fault.
    """
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    noretry = _amdgpu_noretry()
    off = "xnack+" not in arch and noretry not in (None, 0)
    logger.info(
        "V4.1 mono: %s code generation for the step kernels' builds (HSA_XNACK=%s, %s, noretry=%s)",
        "xnack-off" if off else "default xnack",
        os.environ.get("HSA_XNACK"),
        arch,
        noretry,
    )
    return off


@contextmanager
def codegen(off: bool):
    """LLVM_GFX1250_ANY_XNACK_CODEGEN for the builds / compiles inside: "0" when ``off`` (``xnack_off_codegen``), unset
    otherwise; the process's own value (normally unset) restored after (``atom.process_env.scoped_env``). FlyDSL reads it at each call (it enters the
    FlyDSL cache key and the step kernel's build key), so the CompiledFunctions made inside keep it; the serve path calls
    those, never the jit wrappers."""
    with scoped_env(**{CODEGEN_ENV: "0" if off else None}):
        yield
