# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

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

logger = logging.getLogger("atom")

GIB = 1 << 30


def cap_fraction(total: int, free: int, reserved: int, headroom: int) -> float | None:
    """The allocator fraction that leaves `headroom` bytes free beside the memory
    outside torch now (``total - free - reserved``), or None when the cap would
    not leave torch at least a GiB above what it has reserved already."""
    outside = max(total - free - reserved, 0)
    cap = total - outside - headroom
    if cap < reserved + GIB:
        return None
    return cap / total


def apply(headroom_gib: float, device=None) -> float | None:
    """Set the fraction for `headroom_gib` (0: off); return it, or None."""
    if headroom_gib <= 0:
        return None
    import torch

    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    fraction = cap_fraction(total, free, reserved, int(headroom_gib * GIB))
    if fraction is None:
        logger.warning(
            "ATOM_TORCH_CAP_HEADROOM_GIB=%g: no cap (torch reserved %.2f GiB, free %.2f GiB "
            "leave no room for it)",
            headroom_gib,
            reserved / GIB,
            free / GIB,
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
