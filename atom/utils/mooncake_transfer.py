# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a failed Mooncake transfer may have left posted.

Mooncake gives up on a transfer without cancelling it, so a buffer whose
transfer failed may still be read or written by the NIC. How large the transfer
was and how long the call took tell when it may not.
"""

from __future__ import annotations

import os
import re
import sys
import time

# One round of the RDMA transport on a queue pair: MC_MAX_WR slices of
# MC_SLICE_SIZE bytes (rdma_transport.cpp, submitTransferTask), at Mooncake's
# defaults.
_ROUND_SLICES = 256
_SLICE_BYTES = 64 << 10
# Slices of a round not counted on: one also ends where a registration does, at
# either side of the transfer.
_SPARE_SLICES = 16


def mooncake_setting(name: str, default: int) -> int:
    """A Mooncake setting as it parses it (``atoi``, the default for what is not
    above zero), and at most ``default``: the NIC may cap a higher
    ``MC_MAX_WR``, which nothing here would see."""
    digits = re.match(r"\s*\+?\d+", os.environ.get(name, ""))
    return min(int(digits[0]) or default, default) if digits else default


def one_round_bytes(protocol: str) -> int:
    """The largest transfer Mooncake posts whole or not at all.

    A larger one goes to the NIC in several rounds, and fails with the earlier
    ones posted when the NIC goes down between two. TCP has no rounds.
    """
    if protocol == "tcp":
        return sys.maxsize
    slices = mooncake_setting("MC_MAX_WR", _ROUND_SLICES) - _SPARE_SLICES
    nbytes = max(slices, 0) * slice_bytes()
    return nbytes if _registration_cuts(nbytes) <= _SPARE_SLICES else 0


def slice_bytes() -> int:
    """What Mooncake posts of a key at a time; its last slice may hold less."""
    return mooncake_setting("MC_SLICE_SIZE", _SLICE_BYTES)


def _registration_cuts(nbytes: int) -> int:
    """The most slices of ``nbytes`` that end early because a registration does, at
    either side. Mooncake registers memory in pieces of ``MC_MAX_MR_SIZE``; its
    default is 1 TiB, which nothing here spans."""
    piece = mooncake_setting("MC_MAX_MR_SIZE", sys.maxsize)
    return 2 * (nbytes // piece + 1) if piece < sys.maxsize else 0


def sliced_bytes(nbytes: int) -> int:
    """What a key of ``nbytes`` takes of a round, in whole slices."""
    slices = -(-nbytes // slice_bytes()) + _registration_cuts(nbytes)
    return slices * slice_bytes()


def sync_transfer_timeout_s() -> float:
    """How long Mooncake waits for a synchronous transfer before it returns with
    the transfer still posted, read as Mooncake reads it.

    ``MC_TRANSFER_TIMEOUT`` in seconds, parsed like ``atoi`` (an unparsable
    value is 0) and raised to Mooncake's 5 s floor; 30 s when unset.
    """
    raw = os.getenv("MC_TRANSFER_TIMEOUT")
    if raw is None:
        return 30.0
    match = re.match(r"\s*[+-]?\d+", raw)
    return float(max(5, int(match.group()) if match else 0))


def slice_timeout_s() -> int:
    """``MC_SLICE_TIMEOUT``, or more than any call takes when it is off (the default).

    With it set Mooncake gives up on a try once one of its slices was posted that
    long ago, does not cancel it, and tries again: the call may then succeed.
    """
    return mooncake_setting("MC_SLICE_TIMEOUT", sys.maxsize)


def sync_transfer_give_up_s() -> float:
    """The shortest call after which work of a synchronous transfer may still be
    posted: ``sync_transfer_timeout_s``, or ``slice_timeout_s`` if lower."""
    return float(min(slice_timeout_s(), sync_transfer_timeout_s()))


class CallClock:
    """Times one Mooncake call at least as long as Mooncake's own wait counts it.

    Mooncake times that wait on the wall clock, which a clock step moves: the
    longer of the monotonic and the wall-clock span never comes out shorter.
    """

    __slots__ = ("_monotonic", "_wall")

    def __init__(self) -> None:
        self._monotonic = time.monotonic()
        self._wall = time.time()

    def seconds(self) -> float:
        """Seconds since the clock was made."""
        return max(time.monotonic() - self._monotonic, time.time() - self._wall)
