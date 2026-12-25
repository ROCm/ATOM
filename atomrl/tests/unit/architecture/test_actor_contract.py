# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The trainer contract: the calls RLTrainer's Ray controller makes on an actor,
which any actor class, AtomRL's or another package's, must take, and which are
the calls the controller's code makes."""

from __future__ import annotations

import ast
import inspect
import pathlib
from collections.abc import Iterator

from atomrl.architecture.abc.worker_roles import (
    ACTOR_CALLS,
    BUILTIN_ACTOR_CAPABILITIES,
    CAPABILITY_CALLS,
    ActorWorkerABC,
    actor_calls,
    actor_contract_gaps,
)
from atomrl.workers.actor_worker import AtomActorWorker

# What runs in a worker's process rather than the controller's.
_WORKER_SIDE = ("workers/", "engine/training/", "architecture/abc/worker_roles.py")
# RayWorkerGroup's calls by method name, and the position of that name.
_DISPATCH = {
    "execute_all_async": 0,
    "execute_all_sync": 0,
    "execute_rank_zero_sync": 0,
    "call_all": 0,
    "dispatch_and_call": 0,
    "call_single": 1,
    "call_single_async": 1,
    "call_with_timeout": 1,
}


def _contract() -> set[str]:
    return set(ACTOR_CALLS).union(*CAPABILITY_CALLS.values())


def _controller_modules() -> Iterator[tuple[str, ast.Module]]:
    root = pathlib.Path(inspect.getfile(ActorWorkerABC)).parents[2]
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix()
        if not name.startswith(_WORKER_SIDE):
            yield name, ast.parse(path.read_text())


def _strings(node: ast.AST) -> Iterator[ast.Constant]:
    """The string constants under ``node``, docstrings left out."""
    docstrings = {
        id(scope.body[0].value)
        for scope in ast.walk(node)
        if isinstance(
            scope, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and scope.body
        and isinstance(scope.body[0], ast.Expr)
    }
    for constant in ast.walk(node):
        if (
            isinstance(constant, ast.Constant)
            and isinstance(constant.value, str)
            and id(constant) not in docstrings
        ):
            yield constant


def _on_an_actor_group(receiver: ast.expr) -> bool:
    name = receiver.attr if isinstance(receiver, ast.Attribute) else None
    if isinstance(receiver, ast.Name):
        name = receiver.id
    return name in ("_actor_wg", "actor_wg")


def test_every_call_on_an_actor_group_is_in_the_contract() -> None:
    gaps = []
    for module, tree in _controller_modules():
        for call in ast.walk(tree):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in _DISPATCH
                and _on_an_actor_group(call.func.value)
            ):
                continue
            where = f"{module}:{call.lineno}"
            position = _DISPATCH[call.func.attr]
            names = (
                {s.value for s in _strings(call.args[position])}
                if len(call.args) > position
                else set()
            )
            if not names:
                gaps.append(f"{where}: the method is not named by a literal")
            gaps.extend(f"{where}: {name}" for name in sorted(names - _contract()))
    assert gaps == []


def test_every_actor_method_the_controller_names_is_in_the_contract() -> None:
    """A name may reach a worker group by another route than a literal argument
    (``rl_trainer`` picks ``compute_log_probs`` or ``compute_ref_log_probs``,
    the insight callback binds ``wall_time_ns`` in a partial)."""
    methods = {
        name
        for name, _ in inspect.getmembers(AtomActorWorker, callable)
        if not name.startswith("_")
    }
    named = {}
    for module, tree in _controller_modules():
        for constant in _strings(tree):
            if constant.value in methods:
                named.setdefault(constant.value, f"{module}:{constant.lineno}")
    outside = {name: where for name, where in named.items() if name not in _contract()}
    assert outside == {}


def test_the_controller_makes_every_call_of_the_contract() -> None:
    named = {
        constant.value
        for _, tree in _controller_modules()
        for constant in _strings(tree)
    }
    assert sorted(_contract() - named) == []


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
