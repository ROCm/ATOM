# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The standalone indexer's lane reductions and peer addressing.

``wave_max`` is the xor butterfly (any exec mask; ``device.lane_max`` needs
the whole wave, and several callers reduce inside a divergent branch). The
peer helpers keep every rank's buffer base loaded into SGPRs once
(``load_ptr64``), so a traced rank selects among them (``plan.arith.pick``),
and address a peer region at system scope, every region here being one more
than one rank puts into (``device.sync.Addr.cache_modifier``).
"""

import flydsl.expr as fx

from atom.mono.device.ops import butterfly, load_ptr64
from atom.mono.device.sync import Addr
from atom.mono.plan.trace import Space

# ``Addr.ranks`` of a peer region more than one rank puts into: system scope
_SHARED = 2


def wave_max(v):
    """Max of ``v`` over the wave's 64 lanes, in every lane."""
    return butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)


def peer_addrs(peers, n):
    """Every rank's peer buffer base, entry p of the ``peers`` table (an i64
    a rank), loaded once: a put's address must not wait on a load of its
    own."""
    return [load_ptr64(peers, p) for p in range(n)]


def preg(base, offset, region):
    """Peer-symmetric region ``region`` at byte ``offset`` of a rank's buffer
    ``base``, at system scope."""
    return Addr(region, Space.PEER, base, offset, ranks=_SHARED)
