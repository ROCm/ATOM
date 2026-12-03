# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The step kernel's poll-timeout counter, watched from the host: a poll that gave up (``device.note_timeout``) means the
step computed on stale data, so the host raises instead of serving on from it."""


class StepTimeout(RuntimeError):
    """A poll of the single-launch step gave up (a handoff or a peer's tag did not arrive in time): its results were
    computed on stale data."""


class PollWatch:
    """Reads the kernel's counter (scratch ``cyc`` int32 [0] count, [1] last site) a launch late, without a sync: the
    copy to ``buf`` (pinned) is recorded on ``event`` and looked at by the next ``check``.
    """

    def __init__(self, rank: int, buf, event) -> None:
        self.rank, self.buf, self.event = rank, buf, event
        self.pending, self.seen = False, 0

    def check(self, counter) -> None:
        """``counter``: the kernel's counter, int32 [2] on the device. Raises ``StepTimeout`` when a copy taken after
        an earlier launch holds a count not seen before."""
        if self.pending and self.event.query():
            self.pending = False
            n, site = self.buf.tolist()
            if n != self.seen:
                self.seen = n
                raise StepTimeout(
                    f"V4.1 single-launch step: {n} poll timeouts so far (rank {self.rank}, last site {site}): the "
                    "step before this launch computed on stale peer data"
                )
        if not self.pending:
            self.buf.copy_(counter, non_blocking=True)
            self.event.record()
            self.pending = True
