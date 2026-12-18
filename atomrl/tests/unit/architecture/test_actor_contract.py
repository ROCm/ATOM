# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The trainer contract: the calls RLTrainer's Ray controller makes on an actor,
which any actor class, AtomRL's or another package's, must take."""

from __future__ import annotations

import inspect

from atomrl.architecture.abc.worker_roles import (
    ACTOR_CALLS,
    BUILTIN_ACTOR_CAPABILITIES,
    CAPABILITY_CALLS,
    ActorWorkerABC,
    actor_calls,
    actor_contract_gaps,
)
from atomrl.workers.actor_worker import AtomActorWorker


def test_the_builtin_actor_takes_every_call_of_the_contract() -> None:
    assert actor_contract_gaps(AtomActorWorker) == []


def test_the_builtin_actor_is_held_to_the_calls_of_what_it_serves() -> None:
    calls = actor_calls(AtomActorWorker)
    for capability in BUILTIN_ACTOR_CAPABILITIES:
        assert set(CAPABILITY_CALLS[capability]) <= set(calls)
    assert "weight_sync_send" not in calls


def _conforming(**extra):
    """An actor class with every call, from the ABC's own signatures."""
    body = {
        name: getattr(ActorWorkerABC, name)
        for name in ActorWorkerABC.__abstractmethods__
    }
    return type("Actor", (), {**body, **extra})


def test_a_declared_capability_brings_in_its_calls() -> None:
    actor = _conforming(capabilities=frozenset({"weight_sync:generic"}))
    assert actor_contract_gaps(actor) == [
        f"{name}: missing" for name in CAPABILITY_CALLS["weight_sync:generic"]
    ]

    def send(self, version):
        return {}

    sender = {name: send for name in CAPABILITY_CALLS["weight_sync:generic"]} | {
        "weight_sync_setup": lambda self, backend, replicas, options=None: [],
        "weight_sync_connect": lambda self: True,
        "weight_sync_close": lambda self: True,
    }
    actor = _conforming(capabilities=frozenset({"weight_sync:generic"}), **sender)
    assert actor_contract_gaps(actor) == []


def test_a_call_that_cannot_take_the_controllers_arguments_is_a_gap() -> None:
    actor = _conforming(
        capabilities=frozenset(),
        compute_log_probs=lambda self: None,
        save_checkpoint=lambda self, local_path: None,
    )
    gaps = actor_contract_gaps(actor)
    assert [gap.split("(")[0] for gap in gaps] == [
        "compute_log_probs",
        "save_checkpoint",
    ]
    assert "global_step" in gaps[1]


def test_the_abc_declares_exactly_the_common_calls() -> None:
    assert ActorWorkerABC.__abstractmethods__ == frozenset(ACTOR_CALLS)
    for name, (args, kwargs) in ACTOR_CALLS.items():
        inspect.signature(getattr(ActorWorkerABC, name)).bind(None, *args, **kwargs)
