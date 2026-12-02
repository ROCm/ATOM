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
from collections.abc import Sequence
from typing import Any

import ray

logger = logging.getLogger(__name__)


def stop_actors(actors: Sequence[Any], graceful_exit_s: Sequence[float] = ()) -> None:
    """Stop ``actors``; ``graceful_exit_s[i]`` above zero lets actor ``i`` exit first.

    Args:
        actors: Actor handles.
        graceful_exit_s: Per-actor budgets, aligned with ``actors``; missing
            entries are zero, which kills the actor straight away.
    """
    budgets = list(graceful_exit_s) + [0.0] * (len(actors) - len(graceful_exit_s))
    graceful = [(a, b) for a, b in zip(actors, budgets) if b > 0]
    if graceful:
        refs = []
        for actor, _ in graceful:
            try:
                refs.append(actor.__ray_terminate__.remote())
            except Exception as exc:  # noqa: BLE001 -- killed below regardless
                logger.debug("graceful exit request failed: %s", exc)
        if refs:
            try:
                ray.wait(
                    refs, num_returns=len(refs), timeout=max(b for _, b in graceful)
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("waiting for graceful exits failed: %s", exc)
    for actor in actors:
        try:
            ray.kill(actor)
        except Exception as exc:  # noqa: BLE001 -- the actor may be gone already
            logger.debug("ray.kill failed: %s", exc)
