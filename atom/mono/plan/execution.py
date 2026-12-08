# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The execution model every mono kernel is written for.

One CTA per CU of an MI355X, all of them co-resident -- a spin wait on another
CTA can only make progress if that CTA is running, so the runner refuses a GPU
with another CU count -- and THREADS threads each.
"""

BLOCKS = 256
THREADS = 512
WAVES = THREADS // 64
LDS_BYTES = 160 * 1024  # a CU's LDS: one CTA's whole
# the XCDs a launch's CTAs round-robin over: CTA bid on XCD bid % XCDS, each
# XCD with an L2 of its own
XCDS = 8


def first_task(bid, base):
    """CTA ``bid``'s first task of a stage placed from CTA ``base`` (any count of
    CTAs past 0: placements that add task counts run past the grid), then every
    BLOCKS-th."""
    return (bid - base % BLOCKS + BLOCKS) % BLOCKS


def round_unit(bid, base, units: int):
    """CTA ``bid``'s unit of a stage of ``units`` units placed a unit a CTA
    from CTA ``base``, in one round of the grid (``first_task``; the caller
    runs units below ``units``). Past BLOCKS units some would never be placed
    and whatever polls their outputs would wait for ever: a build error."""
    assert units <= BLOCKS, f"{units} units a CTA over {BLOCKS} CTAs"
    return first_task(bid, base)
