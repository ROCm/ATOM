# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which prebuilt object variant matches this host's xnack mode: ``xnack_off_codegen`` is part of each object's build
key (nothing is built at run time)."""

import logging
import os

import torch

from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

REQUIRES = "the prebuilt objects need xnack-off code generation: amdgpu noretry != 0 and no xnack+"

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


def driver_retries_faults() -> bool:
    """Whether the amdgpu driver may retry a faulting access: ``noretry`` is 0 or cannot be read. No shipped object is for
    such a host."""
    return _amdgpu_noretry() in (None, 0)


def xnack_off_codegen() -> bool:
    """Whether this host runs the step kernels' xnack-off objects (built without s_wait_xcnt after loads that overwrite
    their address registers and without the REPLAY_MODE setreg: the kernel's memory is HBM / pinned host / peer buffers,
    all resident, so no retry fault is expected). Chosen by the process's actual xnack mode: the device's gcnArchName
    (plain "gfx1250" and rocminfo "XNACK enabled: NO" with HSA_XNACK unset, 1 and 0); a device reporting xnack+ is not
    off. It is also not off where the amdgpu driver retries faults (``noretry`` 0) or the parameter cannot be read: the
    shorter code is slower on a platform that retries (+30.3 us a step). Every shipped object is the xnack-off variant,
    so such a host finds none (``find_object``) and the native path serves.
    """
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    off = "xnack+" not in arch and not driver_retries_faults()
    logger.info(
        "V4.1 mono: %s objects (HSA_XNACK=%s, %s, noretry=%s)",
        "xnack-off" if off else "no matching xnack-off",
        os.environ.get("HSA_XNACK"),
        arch,
        _amdgpu_noretry(),
    )
    if not off:
        logger.warning("V4.1 mono: %s", REQUIRES)
    return off


def find_object(manifest, xnack_off: bool, **build_key) -> dict:
    """``manifest.find(**build_key)`` (``xnack_off_codegen`` = ``xnack_off`` in the key): where it finds no object on a host that is
    not xnack-off, the refusal names that requirement."""
    try:
        return manifest.find(xnack_off_codegen=xnack_off, **build_key)
    except MonoUnsupported as ex:
        if xnack_off:
            raise
        raise MonoUnsupported(f"{ex} ({REQUIRES})") from ex
