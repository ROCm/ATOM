# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""NUMA-balancing opt-out of the gfx1250 single-launch step's worker process.

Called when the step is installed (``dispatch.install_single_step``), on the ModelRunner worker's main thread -- the
process that owns the GPU-mapped host memory (Engram's UVA tables, pinned buffers) and runs the step. Public startup
code (``numa_utils``, ``async_proc``, ``engine_core``) is not touched.
"""

import ctypes
import logging
import platform

logger = logging.getLogger("atom")

# Memory-policy syscalls (glibc exports neither; libnuma's `numa_set_localalloc`
# sets MPOL_DEFAULT, which is the policy that NUMA balancing scans).
_SYS_MEMPOLICY = {"x86_64": (238, 239), "aarch64": (237, 236)}  # (set, get)
_MPOL_DEFAULT = 0
_MPOL_LOCAL = 4


def opt_out_of_numa_balancing(label: str = "") -> bool:
    """Keep the kernel's automatic NUMA balancing off this process's memory.

    KFD tracks the process's GPU-mapped host memory (``hipHostMalloc``, pinned
    memory, Engram's UVA tables, ``hipHostRegister``) through MMU notifiers.
    NUMA balancing's scan (``task_numa_work``) marks those PTEs PROT_NONE; the
    notifier then quiesces the process: KFD removes every GPU queue of it until
    its restore worker revalidates -- ~4-5 ms
    per eviction, stretching the single-launch step of every rank (3.5 -> 7-9 ms:
    the ITL p99 tail). The pages are pinned, so the scan migrates nothing.

    The scan skips a VMA whose policy (its own, else the scanning thread's)
    lacks MPOL_F_MOF; the default task policy carries it, an explicit
    MPOL_LOCAL does not and places pages the same way. So this sets MPOL_LOCAL
    as the task policy, only over MPOL_DEFAULT: an operator's policy
    (``numactl``) is kept, and ``numa_bind_to_node`` may still replace it.

    Per thread, inherited by threads and children created after it: it covers the
    calling thread and those, not threads the process already has (the model is
    built by then). In a container the default seccomp profile
    refuses the mempolicy calls without CAP_SYS_NICE (``--cap-add SYS_NICE``):
    then it only warns; the host's ``kernel.numa_balancing=0`` is the way. No-op
    where NUMA balancing is off or on another architecture. Returns whether it
    set the policy.
    """
    nrs = _SYS_MEMPOLICY.get(platform.machine())
    if nrs is None:
        return False
    try:
        with open("/proc/sys/kernel/numa_balancing") as f:
            if f.read().strip() in ("", "0"):
                return False
    except OSError:
        return False
    tag = f" ({label})" if label else ""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        mode = ctypes.c_int(-1)
        if libc.syscall(
            nrs[1], ctypes.byref(mode), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0)
        ):
            raise OSError(ctypes.get_errno(), "get_mempolicy")
        if mode.value != _MPOL_DEFAULT:
            return False
        if libc.syscall(nrs[0], ctypes.c_int(_MPOL_LOCAL), None, ctypes.c_ulong(0)):
            raise OSError(ctypes.get_errno(), "set_mempolicy")
    except (OSError, AttributeError) as e:  # a latency optimization, never fatal
        # EPERM: see the container note above
        hint = (
            " (needs CAP_SYS_NICE in a container: --cap-add SYS_NICE; or set "
            "kernel.numa_balancing=0 on the host)"
            if getattr(e, "errno", None) == 1
            else ""
        )
        logger.warning(f"NUMA balancing opt-out{tag} skipped: {e}{hint}")
        return False
    logger.debug(f"NUMA balancing opt-out{tag}: task memory policy MPOL_LOCAL")
    return True
