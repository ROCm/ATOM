# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Dropping the CUDA graphs a model runner holds, and recording them again.

The counterpart of ``ModelRunner.capture_cudagraph``, for what has to be done to the
recordings after it: a graph replays the addresses it captured, so when what it read
moves or is freed (the weights, the base of the KV pool), the graphs must go and be
recorded again over the new ones. `atom.rollout.memory_manager` calls these for
sleep / wake; they know nothing of sleep.

A capture that fails leaves the runner *degraded*, not eager by configuration:
``runner.graphs_failed`` says why, ``runner.graphs_off`` is true and steps run
eagerly, and ``runner.enforce_eager`` stays what the user set, so the next
recapture (a wake, a recapture command) tries again and clears it on success.
"""

import logging

from atom.utils.graph_holders import release_registered_graphs

logger = logging.getLogger("atom")


def drop_cudagraphs(runner) -> bool:
    """Drop every captured graph *runner* holds; whether any store held one.

    The graphs sit in more than one store, and not all in the one the default
    configuration fills: under TR_HYBRID the graphs are the model's token graphs and
    ``runner.req_graph`` stays empty however much was captured. So each store is
    asked separately and the answers are OR-ed: "was anything captured" is not a
    question one store can answer.
    """
    released = _drop_draft_graphs(runner)
    released |= _drop_request_graphs(runner)
    released |= _drop_token_graphs(runner)
    return released


def _drop_draft_graphs(runner) -> bool:
    """The drafter's recordings, one per captured batch.

    Walked rather than registered, because this store is reachable from here. A
    draft pass writes the KV it attends, so its recording holds the base of the pool
    the way a decode graph does, and ``ATOM_DRAFT_CUDAGRAPH`` is on by default.
    ``capture_cudagraph`` ends in ``warmup_draft_graphs`` with request graphs and
    token graphs alike, so a recapture records them again.
    """
    drafter = getattr(runner, "drafter", None)
    released = False
    for pass_ in getattr(drafter, "draft_graphs", None) or ():
        released |= bool(pass_.release_graphs())
    if released:
        logger.info(f"{runner.label}: draft CUDA graphs dropped")
    return released


def _drop_request_graphs(runner) -> bool:
    """The whole-forward store a FULL capture fills: its request buckets
    (``ReqGraph``, which holds the logits it recorded only weakly)."""
    req_graph = runner.req_graph
    if req_graph is None or not req_graph.keys():
        return False
    runner._graphs_backup_keys = list(req_graph.keys())
    req_graph.release_graphs()
    return True


def _drop_token_graphs(runner) -> bool:
    """The token buckets, which their modules' ``TokenGraph``s hold, registered. The
    buckets go with their recordings (``TokenGraph.captured_sizes``), so no step pads
    to one until the recapture records it anew: one that did would replay a graph
    holding memory that is gone."""
    dropped = release_registered_graphs()
    if dropped:
        logger.info(f"{runner.label}: {dropped} token graphs dropped")
    return bool(dropped)


def recapture_cudagraphs(runner):
    """Record the graphs `drop_cudagraphs` dropped, over the weights and KV pool
    *runner* holds now; returns what ``capture_cudagraph`` returns.

    A failed recapture leaves the runner degraded (`degrade_cudagraphs`): it serves
    eagerly, where the dropped buckets would raise ``KeyError`` on the next decode,
    and raises. A recapture that succeeds clears the degraded state.
    """
    # The capture runs as at startup: with the graphs on (a runner that serves eagerly
    # because an earlier capture failed must not record under that state).
    runner.graphs_failed = None
    try:
        result = runner.capture_cudagraph()
    except Exception as exc:
        degrade_cudagraphs(runner, repr(exc))
        raise
    _forget_backup_keys(runner)
    return result


def graphs_are_off(runner) -> bool:
    """Whether *runner*'s steps run without a recorded graph: the user asked for eager
    (``enforce_eager``), or a capture failed and has not been redone."""
    return runner.enforce_eager or runner.graphs_failed is not None


def degrade_cudagraphs(runner, reason: str) -> None:
    """Leave *runner* without graphs, serving eagerly, until a recapture succeeds:
    whatever a failed capture recorded is dropped (a partial set is none: the
    scheduler pads to the buckets it finds), and ``graphs_failed`` says why.
    ``enforce_eager`` is the user's setting and is not touched."""
    drop_cudagraphs(runner)
    runner.req_graph = None
    runner.graphs_failed = reason
    _forget_backup_keys(runner)


def _forget_backup_keys(runner) -> None:
    # Absent when only the token-graph store had anything in it.
    if hasattr(runner, "_graphs_backup_keys"):
        del runner._graphs_backup_keys
