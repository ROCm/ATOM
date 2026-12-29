# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stop Ray actors, letting the ones that need it exit normally first.

``ray.kill`` ends a process without running its exit handlers. A profiler
preloaded into a worker, such as rocm-trace-lite, flushes its last records
from an exit handler, so an actor with a graceful-exit budget is asked to
exit normally and given that long before it's killed.

Ray answers the exit request as soon as the actor leaves its task loop,
before the process has run its exit handlers, and ``ray.kill`` can't stop a
process that's already exiting. So a budgeted actor's process is watched on
its own node: a task there waits until the process is gone, and kills it if
it's still running when the budget runs out.
"""

from __future__ import annotations

import logging
import os
import signal
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ray

logger = logging.getLogger(__name__)

LOCATE_TIMEOUT_S = 5.0  # to find each budgeted actor's process
KILL_WAIT_S = 2.0  # for a killed process to be gone
WATCH_SLACK_S = 10.0  # for the watch task to be scheduled on its node
POLL_S = 0.05

EXITED = "exited"
KILLED = "killed"
KILL_FAILED = "kill_failed"


def _kill(actor: Any) -> None:
    try:
        ray.kill(actor)
    except Exception as exc:  # noqa: BLE001 -- the actor may be gone already
        logger.debug("ray.kill failed: %s", exc)


def process_identity(pid: int) -> str | None:
    """Process ``pid``'s start time in clock ticks since boot, or ``None`` once it's gone.

    A zombie counts as gone. The start time tells a process from a later one
    that reuses its PID.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name, field 2, may itself hold spaces and parentheses.
    fields = stat[stat.rindex(")") + 2 :].split()
    if fields[0] == "Z":
        return None
    return fields[19]  # field 22, starttime


def wait_until_gone(pid: int, identity: str, timeout_s: float) -> str:
    """Wait for process ``pid`` to end; kill it if it's still running after ``timeout_s``.

    Returns:
        ``exited``, ``killed``, or ``kill_failed`` if it outlived the kill too.
    """
    deadline = time.monotonic() + max(0.0, timeout_s)
    while process_identity(pid) == identity:
        if time.monotonic() >= deadline:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                return EXITED
            gone_by = time.monotonic() + KILL_WAIT_S
            while process_identity(pid) == identity:
                if time.monotonic() >= gone_by:
                    return KILL_FAILED
                time.sleep(POLL_S)
            return KILLED
        time.sleep(POLL_S)
    return EXITED


_watch_task = ray.remote(num_cpus=0, max_retries=0)(wait_until_gone)


def _where(_instance: Any) -> tuple[str, int, str | None]:
    """Run inside an actor: its node, PID and process start time."""
    pid = os.getpid()
    return ray.get_runtime_context().get_node_id(), pid, process_identity(pid)


def _locate(actors: Sequence[Any]) -> dict[int, tuple[str, int, str]]:
    """Where each actor's process runs, by index; an actor that doesn't answer is left out."""
    requests = {}
    for index, actor in enumerate(actors):
        try:
            requests[actor.__ray_call__.remote(_where)] = index
        except Exception as exc:  # noqa: BLE001 -- falls back to the exit request
            logger.debug("couldn't locate an actor's process: %s", exc)
    if not requests:
        return {}
    try:
        ready, _ = ray.wait(
            list(requests), num_returns=len(requests), timeout=LOCATE_TIMEOUT_S
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("locating actors' processes failed: %s", exc)
        return {}
    places = {}
    for ref in ready:
        try:
            node, pid, identity = ray.get(ref)
        except Exception as exc:  # noqa: BLE001
            logger.debug("couldn't locate an actor's process: %s", exc)
            continue
        if identity is not None:
            places[requests[ref]] = (node, pid, identity)
    return places


def _watch(place: tuple[str, int, str], timeout_s: float) -> Any:
    """Start the task that watches a process on its own node."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    node, pid, identity = place
    strategy = NodeAffinitySchedulingStrategy(node_id=node, soft=False)
    return _watch_task.options(scheduling_strategy=strategy).remote(
        pid, identity, timeout_s
    )


def stop_actors(actors: Sequence[Any], graceful_exit_s: Sequence[float] = ()) -> None:
    """Stop ``actors``; ``graceful_exit_s[i]`` above zero lets actor ``i`` exit first.

    An actor with a budget is asked to exit normally and has until its own
    budget runs out, however long the others' are, for its process to end,
    exit handlers included. Actors without one are killed last, once the
    others have exited or run out of time.

    Args:
        actors: Actor handles.
        graceful_exit_s: Per-actor budgets, aligned with ``actors``; missing
            entries are zero.
    """
    budgets = list(graceful_exit_s) + [0.0] * (len(actors) - len(graceful_exit_s))
    graceful = [(actor, budget) for actor, budget in zip(actors, budgets) if budget > 0]
    places = _locate([actor for actor, _ in graceful])
    started = time.monotonic()
    waiting: dict[Any, tuple[Any, float, bool]] = (
        {}
    )  # request -> (actor, deadline, watched)
    for index, (actor, budget) in enumerate(graceful):
        try:
            request = actor.__ray_terminate__.remote()
        except Exception as exc:  # noqa: BLE001 -- killed below regardless
            logger.debug("graceful exit request failed: %s", exc)
            continue
        if index in places:
            try:
                watcher = _watch(places[index], budget)
            except Exception as exc:  # noqa: BLE001 -- wait for the reply instead
                logger.debug("couldn't watch an actor's process: %s", exc)
            else:
                deadline = started + budget + KILL_WAIT_S + WATCH_SLACK_S
                waiting[watcher] = (actor, deadline, True)
                continue
        waiting[request] = (actor, started + budget, False)
    while waiting:
        now = time.monotonic()
        for ref, (actor, deadline, _) in list(waiting.items()):
            if deadline <= now:
                del waiting[ref]
                _kill(actor)
        if not waiting:
            break
        timeout = min(deadline for _, deadline, _ in waiting.values()) - now
        try:
            ready, _ = ray.wait(list(waiting), num_returns=1, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 -- killed below regardless
            logger.debug("waiting for graceful exits failed: %s", exc)
            break
        for ref in ready:
            actor, _, watched = waiting.pop(ref)
            if watched:
                _report(ref, actor)
    for actor in actors:
        _kill(actor)


def _report(watcher: Any, actor: Any) -> None:
    try:
        outcome = ray.get(watcher)
    except Exception as exc:  # noqa: BLE001
        logger.debug("watching an actor's process failed: %s", exc)
        return
    if outcome != EXITED:
        logger.warning(
            "%s was still exiting when its graceful-exit budget ran out (%s); a "
            "profiler's last records from it may be missing",
            actor,
            outcome,
        )
