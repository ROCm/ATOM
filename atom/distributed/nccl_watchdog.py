# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Retiring the NCCL watchdog's pending works before a CUDA graph capture."""

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _world


def drain_nccl_works() -> None:
    """Wait until the watchdog of every legacy NCCL group has retired its works.

    The watchdog polls the end event of each eager collective. On some ROCm
    releases (7.2.0 is one; ROCm/rocm-systems#3169 changed it) a poll of an event
    whose stream is being captured fails with `hipErrorCapturedEvent` and
    invalidates the capture. Finishing the device is not enough: the watchdog
    drops a work only on its next poll. A group with nothing pending returns at
    once.

    torch >= 2.15 builds nccl2 for "nccl" by default. It has no such wait, and on
    the ROCm releases it ships for needs none: a poll there fails only for an
    event recorded inside the capture, and nccl2's watchdog does not track those.
    """
    if not dist.is_initialized():
        return
    torch.cuda.synchronize()
    cuda = torch.device("cuda")
    for group, (backend, _) in list(_world.pg_map.items()):
        # gloo and nccl2 refuse the call. nccl2 is registered as "nccl" too: only
        # the backend object tells them apart, not the group's backend name.
        if backend == "nccl" and group._get_backend(cuda)._get_backend_name() == "nccl":
            group._wait_for_pending_works()
