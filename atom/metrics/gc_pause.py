# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Garbage-collector pauses of a serving process (`atom:gc_pause_seconds`),
timed by `atom.utils.gc_utils.setup_process_gc`."""

from collections.abc import Callable

from atom.metrics.background import background_observer
from atom.utils import RANK_LABELS

# From 100 us, for the young generations.
GC_PAUSE_BUCKETS = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0)


def gc_pause_recorder(
    process: str, *, frontend: str = "", registry=None, **ranks
) -> Callable[[int, float], None] | None:
    """What takes this process's pauses, as (generation, seconds), and queues
    them for the background observer; None without a metrics directory.
    ``frontend``: which API server process, as on the other ``atom:gc_*`` series.
    ``ranks``: `atom.utils.rank_labels`, none for an API server."""
    observer = background_observer()
    if observer is None:
        return None
    # Not at the top: `atom.utils.gc_utils` is imported by the SGLang plugin before
    # SGLang points prometheus_client at its multiprocess storage, which the
    # client reads once, when it is imported.
    from prometheus_client import Histogram

    labels = {"process": process, "frontend": frontend}
    labels |= {name: str(ranks.get(name, "")) for name in RANK_LABELS}
    pauses = Histogram(
        "atom:gc_pause_seconds",
        "Wall time of one garbage collection in a serving process, from the collector's start to its stop callback, finalizers included.",
        [*labels, "generation"],
        buckets=GC_PAUSE_BUCKETS,
        registry=registry,
    )
    # One child per generation from the start, as a rate() baseline.
    observe = [pauses.labels(**labels, generation=str(g)).observe for g in range(3)]
    return lambda generation, seconds: observer.later(observe[generation], seconds)
