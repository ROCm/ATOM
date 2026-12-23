# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The weight-sync contract, as AtomRL's driver runs it.

A weight-sync backend carries the policy's weights from the actor to the rollout
engine after each update. AtomRL's own backends (``auto``, ``shared_folder`` and
``rdma``) have their own code in the trainer. Every other backend has one shape,
a sender half on the actor and a receiver half in the rollout engine, and runs
through one generic entry, so a new backend needs no code in AtomRL:

* set-up: the actor's sender returns one transport config per rollout replica
  (``weight_sync_setup``); the driver hands each to its replica's receiver (on
  vLLM, ``init_weight_transfer_engine``), and the sender's ``weight_sync_connect``
  and the receivers' inits run together, since each side waits for the others;
* each version: ``weight_sync_prepare`` stages the weights and returns what the
  receivers need, then ``weight_sync_send`` and every replica's receive run
  together, and the receivers commit the version;
* a failed sync: ``weight_sync_close``, a new set-up and the sync again;
* tear-down: ``weight_sync_close``.

On vLLM the receiver is vLLM's own weight-transfer engine, named by the
backend's ``vllm_backend`` and fixed when the engine launches. A backend from
another package registers a ``WeightSyncBackend`` under the ``atomrl.weight_sync``
entry-point group and reads its settings from ``weight_sync.options``.
"""

from __future__ import annotations

from dataclasses import dataclass

from atomrl.architecture.registry.component_registries import weight_sync_registry
from atomrl.architecture.registry.entry_points import WEIGHT_SYNC, resolve

CONTRACT_VERSION = 1

# What a generic backend can serve; a run that needs one it lacks is refused at
# setup, before a model loads.
SEPARATED = "separated"  # the rollout on GPUs of its own
COLOCATED = "colocated"  # a rollout replica on each actor's GPUs
MULTI_REPLICA = "multi_replica"  # more than one rollout replica
CROSS_HOST = "cross_host"  # a rollout replica on another host than the actor
PAUSED_SYNC = "paused_sync"  # a sync into an engine paused mid-request
FP8_ROLLOUT = "fp8_rollout"  # an FP8 rollout fed by the sync


@dataclass(frozen=True)
class WeightSyncBackend:
    """One weight-sync backend, as the driver needs to know it.

    ``generic`` backends run through the generic entry, and an actor class that
    serves them declares ``weight_sync:generic``; AtomRL's own declare
    ``weight_sync:<name>``. ``engines`` are the rollout engines that can receive,
    ``vllm_backend`` the vLLM weight-transfer backend that receives on vLLM, and
    ``capabilities`` what a generic backend serves (the constants above).
    """

    name: str
    generic: bool = True
    engines: frozenset[str] = frozenset({"vllm"})
    vllm_backend: str | None = None
    capabilities: frozenset[str] = frozenset()

    @property
    def actor_capability(self) -> str:
        return "weight_sync:generic" if self.generic else f"weight_sync:{self.name}"


BUILTIN_BACKENDS = (
    WeightSyncBackend("auto", generic=False, engines=frozenset({"vllm", "atom"})),
    WeightSyncBackend(
        "shared_folder", generic=False, engines=frozenset({"vllm", "atom"})
    ),
    WeightSyncBackend("rdma", generic=False, engines=frozenset({"vllm", "atom"})),
    # vLLM's own nccl weight-transfer backend, fed by a sender that mints the
    # group's NCCL id and broadcasts whole tensors from rank 0.
    WeightSyncBackend(
        "vllm_nccl",
        vllm_backend="nccl",
        capabilities=frozenset({SEPARATED, MULTI_REPLICA, CROSS_HOST}),
    ),
)


def register_builtin_backends() -> None:
    for backend in BUILTIN_BACKENDS:
        if backend.name not in weight_sync_registry:
            weight_sync_registry.register(backend.name, backend)


def resolve_weight_sync(name: str) -> WeightSyncBackend:
    """The backend ``weight_sync.backend`` names: a built-in one, or one another
    package declares under the ``atomrl.weight_sync`` entry-point group."""
    register_builtin_backends()
    backend = resolve(weight_sync_registry, WEIGHT_SYNC, name)
    if not isinstance(backend, WeightSyncBackend):
        raise TypeError(
            f"weight-sync backend {name!r} is a {type(backend).__name__}, "
            "not a WeightSyncBackend"
        )
    return backend
