# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Words that say themselves when they are in
(`atom.mono.device.arrival_count`): each producer adds its count plus
`ARRIVAL_UNIT` with a device-scope integer atomic, so a word holds the sum
of its producers' counts in its low `COUNT_BITS` and how many producers
added above them. A reader spins until the high bits name every producer;
no counter word, no drain before it.

Python ints and traced values alike, no FlyDSL import (`atom.mono.plan`)."""

#: A word's count field: every count summed into one word stays below
#: `ARRIVAL_UNIT`.
COUNT_BITS = 22
ARRIVAL_UNIT = 1 << COUNT_BITS


def copy_needs(producers, copies: int):
    """How many producers add into each of ``copies`` copies of a word when
    producer g adds into copy g % ``copies``."""
    return [(producers - k + copies - 1) // copies for k in range(copies)]
