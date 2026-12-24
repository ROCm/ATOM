# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A number one stream posts and a later launch of another stream waits for.

``Stream.wait_event`` holds back everything its stream is given next, and it has
no place inside a recorded graph. This gate has: the writing stream's last
launch posts the next number (`StreamGate.post`), an eager launch of the reading
stream ahead of its recorded pass stores the number issued last (``issued``) in
``expected``, and a launch recorded in the pass (`StreamGate.wait`) reads device
memory until the posted number has reached the expected one. With nothing posted
since the last pass the gate is open.

The post must be launched before the pass that waits for it, and nothing of the
writing stream may wait for that pass: then the wait ends whatever queues the two
streams share. A pass is ordered behind the one before it on its stream and a
post behind the pass before it, so the expected number is always this pass's.

A wait gives up after ``POLLS`` reads, counts itself and lets its pass go on
(`StreamGate.poll_given_up` reports it).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger("atom")

# Some milliseconds of reads; what is waited for takes tens of microseconds.
POLLS = 1 << 14
# int32 words a counter: a cache line of its own.
_LINE = 64


# The numbers change every launch: no variant for a 1 or a multiple of 16.
@triton.jit(do_not_specialize=["number"])
def _post_kernel(posted_ptr, number):
    tl.atomic_xchg(posted_ptr, number, sem="relaxed", scope="gpu")


@triton.jit
def _wait_kernel(posted_ptr, expected_ptr, given_up_ptr, polls):
    # the difference against 0, not the numbers: they wrap
    expected = tl.load(expected_ptr)
    behind = tl.atomic_add(posted_ptr, 0, sem="relaxed", scope="gpu") - expected
    left = polls
    while behind < 0 and left > 0:
        behind = tl.atomic_add(posted_ptr, 0, sem="relaxed", scope="gpu") - expected
        left -= 1
    if behind < 0:
        tl.atomic_add(given_up_ptr, 1, sem="relaxed", scope="gpu")


class StreamGate:
    """See the module. Built eagerly, ahead of any capture: a recording holds the
    addresses of its words. ``name`` is what its log lines begin with."""

    def __init__(self, device: torch.device, name: str):
        self.name = name
        words = torch.zeros(3, _LINE, dtype=torch.int32, device=device)
        self._posted, self.expected, self._given_up = words.unbind(0)
        # The number posted last, and the one the pass launched last waits for.
        self.issued = 0
        self.awaited = 0
        self._polled = self._seen = 0

    def post(self) -> None:
        """Issue the next number: launched on the current stream, behind what the
        pass is to wait for."""
        self.issued = (self.issued + 1 + (1 << 31)) % (1 << 32) - (1 << 31)
        _post_kernel[(1,)](self._posted, self.issued, num_warps=1)

    def wait(self) -> None:
        """Hold back what the current stream (or the recording) is given next
        until the number in ``expected`` is posted."""
        _wait_kernel[(1,)](
            self._posted, self.expected, self._given_up, POLLS, num_warps=1
        )

    def poll_given_up(self, every: int = 512) -> None:
        """Report the waits that gave up, read every ``every`` calls (a sync),
        outside any capture; the first read is logged either way."""
        self._polled += 1
        if self._polled % every:
            return
        count = int(self._given_up[0].item())
        if count != self._seen:
            logger.error(
                "%s: %d bounded waits gave up (%d since the start): those passes "
                "went on before what they wait for was written",
                self.name,
                count - self._seen,
                count,
            )
            self._seen = count
        elif self._polled == every:
            logger.info("%s: no wait gave up in the first %d passes", self.name, every)
