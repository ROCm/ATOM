# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wire types for the generic collective RPC.

Deliberately free of heavy imports. ``async_proc`` cannot be imported without a
real AITER build, and ``engine_utility`` needs these same types to build a
request, so keeping them here is what lets the dispatch layer stay importable on
a machine with no GPU -- which is also how the non-GPU test runner sees them.
"""

import math
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

# The utility-command name the dispatch layer registers. Shared so the manager
# that sends it and the handler that receives it cannot drift apart.
COLLECTIVE_RPC_CMD = "collective_rpc"
DISCARD_WEIGHT_SYNC_CMD = "discard_failed_weight_sync"
FINISH_WEIGHT_SYNC_CMD = "finish_weight_sync"
RECEIVE_WEIGHTS_RDMA_CMD = "receive_weights_rdma"
INIT_RDMA_WEIGHT_GROUP_CMD = "init_rdma_weight_group"
DESTROY_RDMA_WEIGHT_GROUP_CMD = "destroy_rdma_weight_group"


class WeightReloadRefused(RuntimeError):
    """A rank refused a sync before writing any of it: a reload cannot
    rewrite this model's weights in place, or the update failed before its
    first write. Its reply says so in ``RpcResult.refused_before_writing``."""


# The runner methods the public collective_rpc runs, and so the ones a
# capability report advertises. An allowlist: the rest of a runner -- its
# profiler, KV allocation, graph capture, dummy forwards -- has engine state
# around it that a direct call bypasses, and under DP a dummy forward on one
# engine waits on peers that never join it. A method is opened by adding it.
COLLECTIVE_RPC_METHODS = frozenset(
    {
        # hidden-state extraction
        "configure_hidden_states",
        # capability discovery itself
        "get_worker_capabilities",
        # Request admission; compilation only, no GPU work or collectives.
        "prepare_structured_output",
        "release_constraints",
        # Joining and leaving the trainer's RDMA weight group; the stream it
        # carries is the receive_weights_rdma utility command.
        INIT_RDMA_WEIGHT_GROUP_CMD,
        DESTROY_RDMA_WEIGHT_GROUP_CMD,
    }
)

# These methods have an EngineUtilityHandler command that owns engine state
# around the worker call. Driving the worker method directly would bypass that
# state -- sleeping/offload flags and all-rank update checks included.
UTILITY_MANAGED_RUNNER_METHODS = frozenset(
    {
        "update_weights",
        "update_weights_from_shm",
        "update_weights_from_ipc",
        RECEIVE_WEIGHTS_RDMA_CMD,
        DISCARD_WEIGHT_SYNC_CMD,
        "release_memory",
        "resume_memory",
        "clear_kv_cache",
    }
)


# A model class opens methods of its own to collective_rpc by listing them in a class
# attribute, ``COLLECTIVE_RPC_METHODS``, and they are called as ``"model.<method>"``
# on every rank's ``runner.model``. The engine core processes build no model, so
# they cannot check the list: they forward any ``model.<identifier>`` name and the
# worker, which has the model, answers or refuses it.
MODEL_RPC_PREFIX = "model."


def is_model_rpc_name(name) -> bool:
    """Whether *name* addresses the model (``"model.<method>"``), not the runner."""
    return (
        isinstance(name, str)
        and name.startswith(MODEL_RPC_PREFIX)
        and name[len(MODEL_RPC_PREFIX) :].isidentifier()
    )


def declared_model_method(model, name: str):
    """The bound method ``name`` (``"model.<method>"``) of *model*, or None when the
    model's class does not list it in ``COLLECTIVE_RPC_METHODS``."""
    method = name[len(MODEL_RPC_PREFIX) :]
    # Most models declare none; the attribute is optional by design.
    if method not in getattr(type(model), "COLLECTIVE_RPC_METHODS", ()):
        return None
    return getattr(model, method)


def checked_timeout(timeout) -> float:
    """*timeout* in seconds, refusing one no deadline can be built from.

    A deadline computed from NaN is never reached -- every comparison with it
    is false -- and one from infinity never is by definition, so a call with a
    single silent rank would wait forever. Zero or less is fine: it asks for
    whatever has already arrived.
    """
    try:
        seconds = float(timeout)
    except (TypeError, ValueError):
        seconds = math.nan
    if not math.isfinite(seconds):
        raise ValueError(
            f"collective_rpc timeout must be a finite number of seconds, "
            f"got {timeout!r}"
        )
    return seconds


def engine_budget(timeout: float) -> float:
    """How long an engine may spend on a call its caller waits *timeout* for.

    Short of the caller's own wait, so the engine's account of what went wrong
    -- which rank timed out, which one died -- reaches a caller still waiting,
    instead of arriving after it has given up as a reply nobody takes.
    """
    return max(0.0, timeout - min(5.0, 0.1 * timeout))


_PLAIN_SCALARS = (type(None), bool, int, float, str, bytes)
_PLAIN_DEPTH_LIMIT = 64


def is_plain_rpc_value(value) -> bool:
    """Whether *value* is builtin data that any process can unpickle.

    A generic RPC's return is unpickled in EngineCore and again in the API
    server. A class only the worker imports ended the API server's output
    thread for that DP rank, and a CUDA tensor was rebuilt on its device in
    each process, with a HIP context of its own. Exact types: a subclass of a
    builtin needs its own import as well.
    """

    def plain(item, depth: int) -> bool:
        if depth > _PLAIN_DEPTH_LIMIT:
            return False
        kind = type(item)
        if kind in _PLAIN_SCALARS:
            return True
        if kind in (list, tuple):
            return all(plain(element, depth + 1) for element in item)
        if kind is dict:
            return all(
                plain(key, depth + 1) and plain(element, depth + 1)
                for key, element in item.items()
            )
        return False

    return plain(value, 0)


@dataclass(frozen=True)
class RpcPayload:
    """One generic collective-RPC call: kwargs plus an explicit barrier request.

    The plain worker wire format is ``(func_name, *args)``, which cannot carry
    kwargs. Rather than change that format and every existing ``call_func``
    caller, a generic call sends exactly one positional argument -- this -- and
    the worker recognises it by type.

    ``request_id`` lets the manager match replies to the call that produced
    them. The older KV channel matches by count instead, which is why it can
    only ever have one aggregation outstanding.
    """

    request_id: str
    args: tuple = ()
    kwargs: dict | None = None
    barrier: bool = False

    def call_kwargs(self) -> dict:
        return self.kwargs or {}


@dataclass(frozen=True)
class RpcResult:
    """A generic-RPC reply, so a ``None`` return still reaches the caller.

    ``busy_loop`` only forwards non-``None`` worker returns, and
    ``call_func(wait_out=True)`` blocks on an untimed queue get, so a method
    that legitimately returns ``None`` deadlocks the caller. Wrapping every
    outcome -- including failures -- means the generic path always answers.
    """

    request_id: str
    tp_rank: int
    value: object = None
    error: str | None = None
    # Nothing of the call was written on this rank: it raised
    # WeightReloadRefused, or was never sent. Carried apart from *error*,
    # whose text is free.
    refused_before_writing: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class RpcResponseRouter:
    """Deliver DP-engine replies to whichever caller is waiting for them.

    ``broadcast_utility_command_sync`` reads a fixed number of replies off one
    shared queue, so it matches by count: two overlapping callers take each
    other's replies, and a late reply from an abandoned call is handed to the
    next caller as its own. Upstream already recorded that biting the old
    pull-based metrics.

    Registering a request id gives that call its own queue, so concurrent calls
    cannot collide and a reply nobody is waiting for is dropped rather than
    mis-delivered.
    """

    def __init__(self) -> None:
        self._queues: dict[str, queue.Queue] = {}
        self._lock = threading.Lock()

    @contextmanager
    def register(self, request_id: str) -> Iterator[queue.Queue]:
        own: queue.Queue = queue.Queue()
        with self._lock:
            if request_id in self._queues:
                raise RuntimeError(f"request id already in flight: {request_id}")
            self._queues[request_id] = own
        try:
            yield own
        finally:
            # Unregister even on the timeout path, so a late reply is dropped by
            # ``route`` rather than kept for a caller that has given up.
            with self._lock:
                self._queues.pop(request_id, None)

    def route(self, request_id: str, item: object) -> bool:
        """Hand *item* to the waiter for *request_id*; False if nobody waits."""
        with self._lock:
            own = self._queues.get(request_id)
        if own is None:
            return False
        own.put_nowait(item)
        return True

    def in_flight(self) -> int:
        with self._lock:
            return len(self._queues)
