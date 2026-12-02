# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vote inside a CUDA graph capture, so that a rank that fails does not strand its peers.

A capture runs the model for real before it records it (the warmup forwards execute the
model's collectives: TP all-reduce, MoE all-to-all across the DP engines), and every rank
of every engine must make the same collective calls in the same order. A rank that raises
in host code between two collectives (a model-code exception, an allocation that fails, an
op that is not legal under capture, an extension's error) and leaves the capture leaves its
peers waiting in the next collective, for ever.

So the ranks agree before each step that executes collectives, after the host-side work that precedes it (building and staging the step: where most failures are): ``proceed()`` is one
all-reduce (MIN) on the world's CPU (gloo) group, "is every rank fine so far?". A rank that
raises inside ``guard()`` does not leave: it records the failure and brings it to its next
vote. If any rank failed, every rank stops at that vote, with the collective sequences still
paired and nothing after it run; the capture then raises `CaptureFailed` on every rank and
the runners degrade to eager together (`cudagraph_lifecycle.degrade_cudagraphs`).

Recording a graph executes no collective, so it needs no vote of its own; a failure in it
is brought to the next one. What a vote cannot catch is a failure inside a collective
kernel itself, or in the middle of a forward between its collectives: that is the engine's
watchdog (`EngineUtilityHandler._handle_recapture`).
"""

from __future__ import annotations

import datetime
import logging
import time
from contextlib import contextmanager

import torch

logger = logging.getLogger("atom")

# What a vote may wait for a peer: a peer that is not there within it is as good as failed.
VOTE_TIMEOUT_S = 120.0


class CaptureFailed(RuntimeError):
    """A rank, here or on a peer, failed during a capture; the captured set is partial."""


class CaptureVote:
    """The votes of one capture, on the *group* every rank of the capture belongs to (the
    world's CPU group; None: a lone rank, whose vote is its own)."""

    def __init__(self, group, label: str = ""):
        self.group, self.label = group, label
        self.failure: str | None = None  # why this rank, or a peer, failed
        self.stopped = False  # a vote said no: nothing more runs
        self.finished = (
            False  # the capture's last vote is behind: no peer waits for one
        )
        self.votes = 0
        self.seconds = 0.0  # what the votes took

    @classmethod
    def for_world(cls, label: str = "") -> CaptureVote:
        """A vote over all ranks of all engines (DP/EP collectives span the world)."""
        group = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from aiter.dist.parallel_state import get_world_group

            world = get_world_group()
            group = world.cpu_group if world.world_size > 1 else None
        return cls(group, label)

    @contextmanager
    def guard(self):
        """A step of the capture: an exception in it is caught, remembered and brought to
        the next vote, not raised (the rank stays in step with its peers)."""
        try:
            yield
        except Exception as exc:
            self.failure = repr(exc)
            logger.exception(f"{self.label}: capture step failed; voting no")

    def proceed(self) -> bool:
        """The vote before a step that executes collectives: whether every rank is fine so
        far. Every rank calls it the same number of times until one says no, and then every
        rank has stopped."""
        if self.stopped:
            return False
        fine = self.failure is None
        if self.group is not None:
            started = time.perf_counter()
            try:
                verdict = torch.tensor([int(fine)], dtype=torch.int64, device="cpu")
                work = torch.distributed.all_reduce(
                    verdict,
                    op=torch.distributed.ReduceOp.MIN,
                    group=self.group,
                    async_op=True,
                )
                if not work.wait(timeout=datetime.timedelta(seconds=VOTE_TIMEOUT_S)):
                    raise RuntimeError("the vote did not complete")
                fine = bool(verdict.item())
            except RuntimeError as exc:
                # A peer that does not vote is not fine; the rest is the watchdog's.
                logger.error(f"{self.label}: capture vote failed: {exc!r}")
                if self.failure is None:
                    self.failure = f"the capture vote failed: {exc!r}"
                fine = False
            self.votes += 1
            self.seconds += time.perf_counter() - started
        if not fine:
            self.stopped = True
            if self.failure is None:
                self.failure = "a peer rank failed during the capture"
        return fine

    def announce(self, reason: str) -> None:
        """A rank failed outside a `guard` (before the capture reached its steps, or in
        what runs between them): tell the peers at their next vote, which is the one
        they are about to call, and stop. Nothing to tell once the last vote is behind.
        """
        if self.failure is None:
            self.failure = reason
        if not self.stopped and not self.finished:
            self.proceed()

    def finish(self) -> None:
        """After the last step (and the registration every rank does on leaving the
        capture): raise on every rank if any failed."""
        self.finished = True
        if self.failure is not None:
            raise CaptureFailed(self.failure)
