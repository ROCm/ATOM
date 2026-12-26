# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step kernel's STOP word, watched from the host before a step's token ids are handed out. A poll that gave up
(``device.poll_fail``) writes STOP (its generation) on every rank and leaves the step computed on stale data: the host
must not hand that step's ids to the client. ``OutputGuard`` keeps one pinned copy of the STOP area a served step (copied on
the output stream behind that step's verify, ``runner.verify_outputs``) until ``ModelRunner.postprocess`` is about to hand that
step's ids out (``settle_outputs``); a timed-out step's ids never leave. (The STOP word is never cleared: a stop is final.)
"""

from collections import deque


class StepTimeout(RuntimeError):
    """A poll of the single-launch step gave up (a handoff or a peer's tag did not arrive in time): its results were
    computed on stale data."""


class OutputGuard:
    """One reading of the STOP area a served step, kept until the ids of that step are handed out.

    ``ModelRunner`` hands a deferred step's ids out in the NEXT forward's postprocess whatever kind of step that is
    (``settle_outputs``: one call a hand-out), so the guard counts hand-outs: a reading ``start``ed while hand-out ``e``
    is pending belongs to the ids handed out at hand-out ``e + 1`` (deferred) or ``e`` (not deferred). Served or not,
    a step's ids pass ``handed_out`` before they leave, and a timed-out step's never do. Readings go through a ring of
    pinned slots (``slots``), a full ring settles its oldest first."""

    def __init__(self, rank: int, tp_size: int, slots) -> None:
        """``tp_size``: the TP ranks, one site word each in the STOP area. ``slots``: ``(buf, event)`` pairs, ``buf`` a pinned int32 [16] (the STOP area: [0] the STOP word, [4 + rank]
        the site + 1 that rank stopped at), ``event`` a CUDA event."""
        self.rank, self.tp_size, self.handouts = rank, tp_size, 0
        self.free = deque(slots)
        self.pending = deque()  # (hand-out index, buf, event), oldest first

    def start(self, stop_area) -> None:
        """Queue the copy of ``stop_area`` (int32 [16] on the device) behind the work queued on the current stream."""
        if not self.free:
            self._settle_one()
        buf, event = self.free.popleft()
        buf.copy_(stop_area, non_blocking=True)
        event.record()
        self.pending.append((self.handouts, buf, event))

    def _settle_one(self) -> None:
        _, buf, event = self.pending.popleft()
        event.synchronize()
        words = buf.tolist()
        self.free.append((buf, event))
        stop = words[0]
        if stop != 0:
            sites = {r: w - 1 for r, w in enumerate(words[4 : 4 + self.tp_size]) if w}
            raise StepTimeout(
                f"V4.1 single-launch step: a device poll timed out (STOP generation {stop & 0x7FFFFFFF:#x}, rank "
                f"{self.rank}, stopped sites by rank {sites}): the step computed on stale peer data, its token ids "
                "are not handed out"
            )

    def handed_out(self, deferred: bool) -> None:
        """``ModelRunner`` is about to hand ids out: wait for the readings of the step they belong to (and any earlier
        one) and raise ``StepTimeout`` on a STOP. A deferred step's ids are the previous hand-out's step's.
        """
        through = self.handouts - 1 if deferred else self.handouts
        self.handouts += 1
        while self.pending and self.pending[0][0] <= through:
            self._settle_one()
