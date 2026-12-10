# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step kernel's poll-timeout counter, watched from the host: a poll that gave up (``device.note_timeout``) means the
step computed on stale data, so the host raises instead of serving on from it. ``PollWatch`` reads it a launch late
without a wait; ``OutputGuard`` holds a step's reading until ``ModelRunner`` is about to hand that step's ids out.
"""

from collections import deque


class StepTimeout(RuntimeError):
    """A poll of the single-launch step gave up (a handoff or a peer's tag did not arrive in time): its results were
    computed on stale data."""


class PollWatch:
    """Reads the kernel's counter (scratch ``cyc`` int32 [0] count, [1] last site) through a pinned copy ``buf`` whose
    completion is ``event``: ``start`` queues the copy (on the stream it is called under), ``settle`` waits for it and
    raises on a count not seen before, ``check`` does both a launch late without a wait.
    """

    def __init__(self, rank: int, buf, event) -> None:
        self.rank, self.buf, self.event = rank, buf, event
        self.pending, self.seen = False, 0

    def _raise_if_new(self) -> None:
        n, site = self.buf.tolist()
        if n != self.seen:
            self.seen = n
            raise StepTimeout(
                f"V4.1 single-launch step: {n} poll timeouts so far (rank {self.rank}, last site {site}): a step "
                "computed on stale peer data, its outputs are invalid"
            )

    def start(self, counter) -> None:
        """Queue the copy of ``counter`` (int32 [2] on the device) behind the work queued on the current stream."""
        self.buf.copy_(counter, non_blocking=True)
        self.event.record()
        self.pending = True

    def check(self, counter) -> None:
        """Without a wait: raise on the copy queued by an earlier call when it is done, then queue a new one."""
        if self.pending and self.event.query():
            self.pending = False
            self._raise_if_new()
        if not self.pending:
            self.start(counter)


class OutputGuard:
    """One reading of the counter a served step, kept until the ids of that step are handed out.

    ``ModelRunner`` hands a deferred step's ids out in the NEXT forward's postprocess whatever kind of step that is
    (``settle_outputs``: one call a hand-out), so the guard counts hand-outs: a reading ``start``ed while hand-out ``e``
    is pending belongs to the ids handed out at hand-out ``e + 1`` (deferred) or ``e`` (not deferred). Served or not,
    a step's ids pass ``handed_out`` before they leave, and a timed-out step's never do. Readings go through a ring of
    pinned slots (``slots``), a full ring settles its oldest first."""

    def __init__(self, rank: int, slots) -> None:
        """``slots``: ``(buf, event)`` pairs, ``buf`` a pinned int32 [2], ``event`` a CUDA event."""
        self.rank, self.seen, self.handouts = rank, 0, 0
        self.free = deque(slots)
        self.pending = deque()  # (hand-out index, buf, event), oldest first

    def start(self, counter) -> None:
        """Queue the copy of ``counter`` (int32 [2] on the device) behind the work queued on the current stream."""
        if not self.free:
            self._settle_one()
        buf, event = self.free.popleft()
        buf.copy_(counter, non_blocking=True)
        event.record()
        self.pending.append((self.handouts, buf, event))

    def _settle_one(self) -> None:
        _, buf, event = self.pending.popleft()
        event.synchronize()
        n, site = buf.tolist()
        self.free.append((buf, event))
        if n != self.seen:
            self.seen = n
            raise StepTimeout(
                f"V4.1 single-launch step: {n} poll timeouts so far (rank {self.rank}, last site {site}): a step "
                "computed on stale peer data, its outputs are invalid"
            )

    def handed_out(self, deferred: bool) -> None:
        """``ModelRunner`` is about to hand ids out: wait for the readings of the step they belong to (and any earlier
        one) and raise ``StepTimeout`` on a new timeout. A deferred step's ids are the previous hand-out's step's.
        """
        through = self.handouts - 1 if deferred else self.handouts
        self.handouts += 1
        while self.pending and self.pending[0][0] <= through:
            self._settle_one()
