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
"""

import logging

from atom.utils import envs

logger = logging.getLogger("atom")

GIB = 1 << 30

# Whether `apply` left a cap set, whoever asked for it (the switch, or a memory plan).
_capped = False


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
    global _capped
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
        _capped = False
        logger.warning(
            "torch cap headroom %g GiB (ATOM_TORCH_CAP_HEADROOM_GIB or the memory plan's "
            "margin): no cap (torch reserved %.2f GiB, %.2f GiB of it "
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
    _capped = True
    logger.info(
        "Torch allocator capped at %.2f GiB (%.4f of %.2f GiB): %.2f GiB stays free beside "
        "the %.2f GiB outside torch (torch cap headroom: ATOM_TORCH_CAP_HEADROOM_GIB or "
        "the memory plan's margin)",
        fraction * total / GIB,
        fraction,
        total / GIB,
        headroom_gib,
        (total - free - reserved) / GIB,
    )
    return fraction


def lift(device=None) -> None:
    """Lift the cap an earlier `apply` set: no cap while capturing."""
    global _capped
    if _capped:
        import torch

        torch.cuda.set_per_process_memory_fraction(1.0, device)
        _capped = False


def warn_unapplied(why: str) -> None:
    """Say so when the switch is set in a process that never applies it."""
    if envs.ATOM_TORCH_CAP_HEADROOM_GIB > 0:
        logger.warning("ATOM_TORCH_CAP_HEADROOM_GIB is set, but %s: no torch cap", why)
