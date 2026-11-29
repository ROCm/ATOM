# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runtime a plugin's kernels bind to: a small read-only facade.

A plugin that runs inside ATOM's forward needs a few facts only ATOM knows (is
this call being recorded into a graph, how many rows are real, which process
groups are these). They are here, behind functions with contract tests, so that a change in ATOM's forward
context, in AITER's parallel state or in how the heap is brought up cannot
silently break a plugin: the tests fail in ATOM's CI first.

Nothing here imports torch or aiter at import time. See
``docs/extensions_runtime.md`` for what stays a direct import of ATOM or AITER.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("atom")

# Bumped when a function below changes what it means (not when one is added).
CONTRACT_VERSION = 1

FUNCTIONS = (
    "is_capturing",
    "capture_rows",
    "valid_rows",
    "dp_rows",
    "graph_single_stream",
    "tp_group",
    "dp_group",
    "pcp_group",
    "ep_group",
    "custom_comm",
    "release_graphs",
    "recapture_graphs",
)


class ExtensionUnavailable(RuntimeError):
    """The running ATOM does not provide something a plugin requires."""


def capabilities() -> dict[str, Any]:
    """What this ATOM provides, for a plugin's probe (``require``)."""
    return {"contract": CONTRACT_VERSION, "functions": list(FUNCTIONS)}


def require(*names: str, contract: int = 1) -> None:
    """Raise `ExtensionUnavailable` unless every function in ``names`` exists
    and this ATOM's contract is at least ``contract``."""
    missing = [n for n in names if n not in FUNCTIONS]
    if CONTRACT_VERSION < contract or missing:
        raise ExtensionUnavailable(
            f"this ATOM provides runtime contract {CONTRACT_VERSION} with "
            f"{list(FUNCTIONS)}; required: contract>={contract}, {list(names)}"
            + (f" (missing: {missing})" if missing else "")
        )


# -- the step and the graph being recorded ------------------------------------------


def _forward_context():
    """The current ATOM forward context, or None outside an ATOM forward."""
    try:
        from atom.utils.forward_context import get_forward_context

        return get_forward_context()
    except Exception:  # noqa: BLE001 - it asserts when none is set
        return None


def _stream_capturing() -> bool:
    try:
        import torch

        return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001 - a build without CUDA
        return False


def is_capturing() -> bool:
    """Whether the code running now is being recorded into a graph: ATOM's capture
    loop (its eager warmup forward included: it forks exactly where the recording
    does) or any other stream capture."""
    context = _forward_context()
    return bool(getattr(context, "in_hipgraph", False)) or _stream_capturing()


def capture_rows() -> int | None:
    """While `is_capturing`, the pass's padded rows (``Context.running_tokens``): the
    bucket being recorded. None otherwise, and outside an ATOM forward."""
    if not is_capturing():
        return None
    context = getattr(_forward_context(), "context", None)
    return getattr(context, "running_tokens", None)


def valid_rows(padded: int):
    """The device tensor (``[1]`` int32) holding the pass's real row count, for a
    consumer of ``padded`` rows; None unless ``padded`` is the pass's whole rows
    (``running_tokens``): a consumer of any other subset runs every row. The
    tensor is read in place, so a captured kernel that takes it sees each replay's
    own count. None outside an ATOM forward."""
    try:
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        return pass_scheduled_tokens_gpu(padded)
    except Exception:  # noqa: BLE001 - outside an ATOM forward: all rows real
        return None


@dataclass(frozen=True)
class DpRows:
    """The pass's rows under data parallelism."""

    rows: int  # this rank's padded rows (``running_tokens``)
    per_rank: tuple[int, ...] | None  # every DP rank's, None when not exchanged
    unified: bool  # every rank decodes: ``rows`` is the group's number


def dp_rows() -> DpRows | None:
    """What a collective inside the forward must size by, not the local shape:
    the rows of every DP rank (None outside an ATOM forward)."""
    context = getattr(_forward_context(), "context", None)
    if context is None:
        return None
    return DpRows(
        int(context.running_tokens),
        getattr(context, "running_tokens_across_dp", None),
        bool(getattr(context, "running_tokens_are_unified", True)),
    )


def graph_single_stream() -> bool:
    """Whether a graph window must stay on one stream (``ATOM_GRAPH_SIDE_STREAMS``
    off: a fork that the graph records is bound to a hardware queue and can run
    several times slower). A plugin forks a side stream in a recording only when
    this is False."""
    try:
        from atom.utils.forward_context import graph_records_single_stream

        return bool(graph_records_single_stream())
    except Exception:  # noqa: BLE001 - outside an ATOM forward
        return False


# -- process groups -----------------------------------------------------------------


def tp_group():
    """AITER's tensor-parallel group coordinator. The attributes a plugin may
    rely on: ``world_size``, ``rank_in_group``, ``ranks``, ``cpu_group``,
    ``device_group``, ``device_communicator``. ``world_size`` is the logical TP
    width (ATOM's simulated TP makes the group report it)."""
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def dp_group():
    from aiter.dist.parallel_state import get_dp_group

    return get_dp_group()


def pcp_group():
    from aiter.dist.parallel_state import get_pcp_group

    return get_pcp_group()


def ep_group():
    """The expert-parallel group, or None where there is none."""
    try:
        from aiter.dist.parallel_state import get_ep_group

        return get_ep_group()
    except AssertionError:  # not initialized
        return None


def custom_comm(group):
    """AITER's custom all-reduce object of ``group`` (``ca_comm``), or None."""
    return getattr(getattr(group, "device_communicator", None), "ca_comm", None)


# -- the graphs ---------------------------------------------------------------------


def release_graphs(runner) -> None:
    """Drop every captured graph of ``runner`` (the replayed addresses are about to
    change); `recapture_graphs` records them again."""
    from atom.rollout.memory_manager import release_cudagraphs

    release_cudagraphs(runner)


def recapture_graphs(runner) -> bool:
    """Record ``runner``'s graphs again (``capture_cudagraph``, whose events fire).
    Raises when the capture fails: no silent fall back to eager. Returns False for an
    eager runner."""
    if getattr(runner, "enforce_eager", True):
        return False
    runner.capture_cudagraph()
    runner._graphs_released_for_sleep = False
    if hasattr(runner, "_graphs_backup_keys"):
        del runner._graphs_backup_keys
    return True
