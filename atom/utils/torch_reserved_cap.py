# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cap torch's caching allocator once the engine is built (`ATOM_TORCH_CAP_HEADROOM_GIB`).

Serving grows the caching allocator past the memory plan: prefill temporaries the profile never ran (the DCP
indexer plane, the row-parallel gathers, ...) come in sizes the cache cannot reuse, so it reserves more and keeps
it. Unbounded, it stops only at the device's end, where it frees its cache and retries -- but RCCL, ROCr scratch
and HIP graph allocations made then find nothing left, and hipMalloc near a full device can hang
(LLM-Booster#564). A per-process fraction stops the cache that much earlier: past it the allocator frees its
unused blocks and retries (an OOM error, not a hang, if live tensors alone pass it), so the device keeps
`headroom` GiB beside what lives outside torch now.

At the cap the allocator frees in the middle of a forward, where live tensors hold pieces of most segments: a
Kimi-K3.1 prefill stage had 12 GiB in pieces, wanted 1.1 and ended with an OOM error. An eager server therefore
gives its cache back a little earlier, right after a launch, when no temporary of the forward is live and whole
segments go (`early_limit`). Either way it waits for the work launched.
"""

import functools
import logging
import time

from atom.utils import envs

logger = logging.getLogger("atom")

GIB = 1 << 30
_LOG_EVERY_S = 30.0


def cap_fraction(
    total: int,
    free: int,
    reserved: int,
    headroom: int,
    room: int = 0,
    cached: int = 0,
) -> float | None:
    """The allocator fraction that leaves `headroom` bytes free beside the memory
    outside torch now (``total - free - reserved``), or None when the cap would
    not leave torch the profiled activation peak (`room`) above what it has
    reserved, less the free eager cache it already holds for it (`cached`), or
    when no peak was profiled (`room` 0)."""
    outside = max(total - free - reserved, 0)
    cap = total - outside - headroom
    if room <= 0 or cap < reserved + max(room - cached, 0):
        return None
    return cap / total


def apply(
    headroom_gib: float, device=None, room: int = 0, cached: int = 0
) -> float | None:
    """Set the fraction for `headroom_gib` (0: off); return it, or None.
    `room`: the activation peak torch must still fit; `cached`: free eager cache
    torch already holds for it (a primed mixed prefill-decode cache)."""
    if headroom_gib <= 0:
        return None
    import torch

    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    # Never more than all free bytes in torch's cache now (every pool, holes
    # included): a bound, not the primed cache's exact remainder.
    cached = min(cached, reserved - torch.cuda.memory_allocated(device))
    fraction = cap_fraction(
        total, free, reserved, int(headroom_gib * GIB), room, cached
    )
    if fraction is None:
        # A capture rerun (e.g. after a rollout wake) must not keep an older cap.
        torch.cuda.set_per_process_memory_fraction(1.0, device)
        logger.warning(
            "ATOM_TORCH_CAP_HEADROOM_GIB=%g: no cap (torch reserved %.2f GiB, %.2f GiB of it "
            "primed eager cache, free %.2f GiB; profiled activation peak %.2f GiB, 0 = none "
            "profiled)",
            headroom_gib,
            reserved / GIB,
            cached / GIB,
            free / GIB,
            room / GIB,
        )
        return None
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    logger.info(
        "Torch allocator capped at %.2f GiB (%.4f of %.2f GiB): %.2f GiB stays free beside "
        "the %.2f GiB outside torch (ATOM_TORCH_CAP_HEADROOM_GIB)",
        fraction * total / GIB,
        fraction,
        total / GIB,
        headroom_gib,
        (total - free - reserved) / GIB,
    )
    return fraction


def apply_absolute(cap_gib: float, device=None) -> float:
    """Cap torch's cache at `cap_gib` GiB (`ATOM_TORCH_CAP_GIB`), whatever the device
    reports as free; return the fraction.

    `apply` counts what lives outside torch from `mem_get_info`. Beside a 1.3 TiB host
    pool that reported 1.6 TiB free on a 288 GiB device: outside came out negative, and
    the cap 12 GiB too high for the server to keep running under it."""
    import torch

    _, total = torch.cuda.mem_get_info(device)
    if cap_gib * GIB > total:
        raise ValueError(
            f"ATOM_TORCH_CAP_GIB={cap_gib:g} is more than the device's {total / GIB:.2f} GiB"
        )
    fraction = cap_gib * GIB / total
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    logger.info(
        "Torch allocator capped at %.2f GiB (%.4f of %.2f GiB), %.2f GiB reserved now "
        "(ATOM_TORCH_CAP_GIB)",
        cap_gib,
        fraction,
        total / GIB,
        torch.cuda.memory_reserved(device) / GIB,
    )
    return fraction


def early_limit(fraction: float | None, device=None) -> int | None:
    """Reserved bytes past which an eager server gives its unused cache back between
    two forwards: `ATOM_TORCH_CAP_EARLY_GIB` below the cap. None without a cap."""
    if fraction is None or envs.ATOM_TORCH_CAP_EARLY_GIB <= 0:
        return None
    import torch

    _, total = torch.cuda.mem_get_info(device)
    return int(fraction * total - envs.ATOM_TORCH_CAP_EARLY_GIB * GIB)


def gives_unused_cache_back(forward):
    """Between two forwards, once torch holds more than the runner's
    `torch_early_limit`, give its unused memory back (`early_limit`)."""

    times, logged_at = 0, 0.0

    @functools.wraps(forward)
    def wrapped(runner, batch):
        nonlocal times, logged_at
        out = forward(runner, batch)
        if runner.torch_early_limit is not None:
            import torch

            held = torch.cuda.memory_reserved()
            if held > runner.torch_early_limit:
                torch.cuda.empty_cache()
                times += 1
                # Often is a problem: the driver frees late, and a device that is
                # full meanwhile has all its queues stopped.
                if time.monotonic() - logged_at >= _LOG_EVERY_S:
                    logged_at = time.monotonic()
                    logger.info(
                        "Torch's unused cache given back, %d times so far: "
                        "%.1f GiB reserved -> %.1f, %.1f of it live",
                        times,
                        held / GIB,
                        torch.cuda.memory_reserved() / GIB,
                        torch.cuda.memory_allocated() / GIB,
                    )
        return out

    return wrapped


def lift(device=None) -> None:
    """Lift a cap an earlier capture set (the switch on): no cap while capturing."""
    if envs.ATOM_TORCH_CAP_HEADROOM_GIB > 0:
        import torch

        torch.cuda.set_per_process_memory_fraction(1.0, device)
