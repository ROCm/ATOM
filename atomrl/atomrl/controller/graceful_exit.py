# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stop Ray actors, letting the ones that need it exit normally first.

``ray.kill`` ends a process without running its exit handlers. A profiler
preloaded into a worker, such as rocm-trace-lite, flushes its last records
from an exit handler, so an actor with a graceful-exit budget is asked to
exit normally and given that long before it's killed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import ray

logger = logging.getLogger(__name__)


def _kill(actor: Any) -> None:
    try:
        ray.kill(actor)
    except Exception as exc:  # noqa: BLE001 -- the actor may be gone already
        logger.debug("ray.kill failed: %s", exc)


def stop_actors(actors: Sequence[Any], graceful_exit_s: Sequence[float] = ()) -> None:
    """Stop ``actors``; ``graceful_exit_s[i]`` above zero lets actor ``i`` exit first.

    An actor with a budget is asked to exit normally and is killed when its
    own budget runs out, however long the others' are. Actors without one
    are killed last, once the others have exited or run out of time.

    Args:
        actors: Actor handles.
        graceful_exit_s: Per-actor budgets, aligned with ``actors``; missing
            entries are zero.
    """
    budgets = list(graceful_exit_s) + [0.0] * (len(actors) - len(graceful_exit_s))
    started = time.monotonic()
    waiting: dict[Any, tuple[Any, float]] = {}  # exit request -> (actor, deadline)
    for actor, budget in zip(actors, budgets):
        if budget > 0:
            try:
                waiting[actor.__ray_terminate__.remote()] = (actor, started + budget)
            except Exception as exc:  # noqa: BLE001 -- killed below regardless
                logger.debug("graceful exit request failed: %s", exc)
    while waiting:
        now = time.monotonic()
        for ref, (actor, deadline) in list(waiting.items()):
            if deadline <= now:
                del waiting[ref]
                _kill(actor)
        if not waiting:
            break
        timeout = min(deadline for _, deadline in waiting.values()) - now
        try:
            ready, _ = ray.wait(list(waiting), num_returns=1, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 -- killed below regardless
            logger.debug("waiting for graceful exits failed: %s", exc)
            break
        for ref in ready:
            del waiting[ref]
    for actor in actors:
        _kill(actor)
