# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The step kernel's poll-timeout counter, watched from the host: a poll that gave up (``device.note_timeout``) means the
step computed on stale data, so the host raises instead of serving on from it."""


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
        if self.pending:
            self.settle()
        self.buf.copy_(counter, non_blocking=True)
        self.event.record()
        self.pending = True

    def settle(self) -> None:
        """Wait for the queued copy (a no-op when none) and raise ``StepTimeout`` if it holds a new timeout."""
        if self.pending:
            self.pending = False
            self.event.synchronize()
            self._raise_if_new()

    def check(self, counter) -> None:
        """Without a wait: raise on the copy queued by an earlier call when it is done, then queue a new one."""
        if self.pending and self.event.query():
            self.pending = False
            self._raise_if_new()
        if not self.pending:
            self.start(counter)
