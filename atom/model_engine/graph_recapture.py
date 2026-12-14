# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Distributed CUDA-graph recapture transaction for `ModelRunner`.

Keeps cross-rank preflight agreement, collective failure propagation
(`CaptureVoter`), and recapture rollback orchestration out of
`atom/model_engine/model_runner.py`, while `ModelRunner` retains ownership of
its own capture loop and failed-capture state reset.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager

import torch
from aiter.dist.parallel_state import get_world_group

from atom.distributed.group_agreement import group_agree, group_max_each

logger = logging.getLogger("atom")


class CaptureVoter:
    """Cross-rank vote carried across one CUDA-graph recapture.

    With ``group`` None (the boot capture and normal serving), ``vote()`` and
    ``failure_told()`` are no-ops and run no collectives.
    """

    __slots__ = ("group", "failure")

    def __init__(self, group=None) -> None:
        self.group = group
        self.failure: Exception | None = None

    def vote(self) -> None:
        """Cast a vote before each step that runs a collective: a rank that
        gets here is fine, and when another is not, every rank raises here, at
        the same point."""
        if self.group is not None and not group_agree(True, self.group):
            self.failure = RuntimeError("a peer rank failed during the capture")
            raise self.failure

    @contextmanager
    def failure_told(self):
        """Around what the ranks of a recapture run together: an exception in
        it is this rank's "no" at the vote its peers call next (``vote``), cast
        before the exception leaves the block, so that every rank leaves it at
        the same point. A vote's own verdict (``failure``) is not told again."""
        try:
            yield
        except Exception as exc:
            if self.group is not None and exc is not self.failure:
                self.failure = exc
                group_agree(False, self.group)
            raise


def check_can_recapture(graph_pool_bytes: int) -> None:
    """Raise why this rank cannot record its graphs again, before anything is
    dropped: the device answers, and the last capture's pool fits in what is
    free once the old one is returned (with a quarter to spare)."""
    free = torch.cuda.mem_get_info()[0]  # raises when the device does not answer
    needed = graph_pool_bytes * 5 // 4
    if free + graph_pool_bytes < needed:
        raise RuntimeError(
            f"{free / (1 << 30):.2f} GiB free, and the last graph pool took "
            f"{graph_pool_bytes / (1 << 30):.2f} GiB (about "
            f"{needed / (1 << 30):.2f} GiB needed)"
        )


def recapture_graphs(runner, blocked: str | None = None) -> dict:
    """Drop *runner*'s CUDA graphs and record them again over the weights and
    KV pool it holds, with nothing running (`EngineUtilityHandler._handle_recapture`).

    The ranks of all engines agree (`group_agree` on the world's CPU group) at
    the points `capture_cudagraph` names; every rank takes part, an eager one
    too. The first vote is "can every rank capture?" (``"refused"``, nothing
    dropped: a rank that cannot, *blocked* by the engine, or ranks that
    disagree on whether they have graphs), the last the verdict: when any rank
    failed, every rank drops its graphs (``"failed"``: it serves eagerly,
    ``graphs_failed`` says why, and the next call records them again). A rank
    that never reaches a vote leaves the others in it: the engine's watchdog
    says so (``"wedged"``).
    """
    started = time.perf_counter()
    # The graphs sit in more than one store (token, request and draft graphs):
    # the one function that releases them all is the sleep path's, which also
    # sets the marker its wake reads; that is the sleep path's state, and left
    # as it was found.
    from atom.rollout.memory_manager import release_cudagraphs

    marker = getattr(runner, "_graphs_released_for_sleep", False)
    # What a capture that failed leaves in aiter's custom all-reduce (buffers
    # recorded by position, unequal across ranks) is undone by
    # `release_graph_buffers` (ROCm/aiter #9134); without it they stay until
    # the process ends and no capture can succeed.
    try:
        from aiter.dist.parallel_state import release_graph_buffers
    except ImportError:
        release_graph_buffers = None

    def _release_graphs() -> None:
        release_cudagraphs(runner)
        if release_graph_buffers is not None:
            release_graph_buffers()

    world = get_world_group()
    voter = CaptureVoter(world.cpu_group if world.world_size > 1 else None)
    error = None
    dropped = False
    runner._capture_voter = voter
    try:
        eager, graphs = group_max_each(
            (int(runner.enforce_eager), int(not runner.enforce_eager)),
            voter.group,
        )
        if not graphs:  # every rank runs eager: nothing to record
            return {
                "status": "ok",
                "graphs": "eager",
                "capture_s": 0.0,
                "error": None,
                "ca_recoverable": True,
            }
        try:
            if eager:
                raise RuntimeError("some ranks run eager and others have graphs")
            if blocked:
                raise RuntimeError(blocked)
            check_can_recapture(runner._graph_pool_bytes)
        except Exception as exc:  # noqa: BLE001 - told to the other ranks
            voter.failure = exc
        if not group_agree(voter.failure is None, voter.group):
            raise voter.failure or RuntimeError("a peer rank cannot capture")
        dropped = True
        with voter.failure_told():
            torch.cuda.synchronize()
            _release_graphs()
            torch.cuda.empty_cache()  # the graph pool goes back before the next
            runner.graphs_failed = None
            # Before the capture's `warmup_exchange` (a cross-rank all-to-all):
            # a rank that could not drop its graphs has said so.
            voter.vote()
            runner.capture_cudagraph(profile=False)
    except Exception as exc:
        if dropped:
            logger.exception(
                f"[{runner.rank_name}] recapture of the CUDA graphs failed"
            )
        error = exc
    finally:
        # What runs next is the boot capture's path again: no group, no failure kept.
        runner._capture_voter = CaptureVoter(None)
    if dropped and error is not None:
        runner._reset_failed_capture(error, _release_graphs)
    runner._graphs_released_for_sleep = marker
    return {
        "status": "ok" if error is None else "failed" if dropped else "refused",
        "graphs": (
            "captured" if error is None else "failed" if dropped else "unchanged"
        ),
        "capture_s": time.perf_counter() - started,
        "error": None if error is None else repr(error),
        # whether a capture that left the all-reduce's graph buffers unequal
        # can be redone
        "ca_recoverable": release_graph_buffers is not None,
    }
