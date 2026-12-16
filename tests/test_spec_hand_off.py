# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A lossless sampling hand-off's reader as its cache policy
(``atom.model_ops.spec_sampling.hand_off``): each reader's policy, a store
for a reader of the writer's launch at that policy, and a store for a later
launch, or a floor hand-off across ranks, refused before anything is stored;
and a pending slot's finish storing only through `store_pending`."""

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")

from atom.model_ops.spec_sampling import hand_off
from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    store_hand_off,
)
from atom.model_ops.spec_sampling.verify import pending_floor_queue
from atom.mono.device.target import CachePolicy


@pytest.fixture
def stores(monkeypatch):
    """Every buffer store the hand-off stores issue, (value, resource, offset,
    cache modifier); a policy's word its name."""
    issued = []

    def record(value, resource, offset, cache_modifier=0):
        issued.append((value, resource, offset, cache_modifier))

    monkeypatch.setattr(hand_off.bo, "buffer_store", record)
    monkeypatch.setattr(hand_off, "cache_policy", lambda policy: policy.name)
    return issued


@pytest.mark.parametrize(
    "access, policy",
    [
        (WITHIN_LAUNCH, CachePolicy.DEVICE),
        (ACROSS_RANKS, CachePolicy.SYSTEM),
        (ACROSS_LAUNCHES, CachePolicy.DEFAULT),
    ],
    ids=["within_launch", "across_ranks", "across_launches"],
)
def test_each_reader_takes_its_cache_policy(access, policy):
    assert access.policy is policy


@pytest.mark.parametrize(
    "access", [WITHIN_LAUNCH, ACROSS_RANKS], ids=["within_launch", "across_ranks"]
)
def test_a_hand_off_in_the_launch_is_stored_at_its_readers_policy(stores, access):
    store_hand_off(access, 7, "resource", 3)
    assert stores == [(7, "resource", 3, access.policy.name)]


def test_a_hand_off_to_a_later_launch_is_refused_before_it_is_stored(stores):
    with pytest.raises(AssertionError):
        store_hand_off(ACROSS_LAUNCHES, 7, "resource", 3)
    assert not stores


def test_a_floor_hand_off_across_ranks_is_refused_before_it_is_stored(stores):
    with pytest.raises(AssertionError):
        pending_floor_queue.store_pending(ACROSS_RANKS, 7, 0, 3)
    assert not stores


SPEC_PACKAGE = "atom.model_ops.spec_sampling"
RENORM = f"{SPEC_PACKAGE}.verify.renorm.top_k_top_p_renorm_from_tile_stats"


class _SpecModule(NamedTuple):
    """A module of the lossless sampling package: its top-level functions,
    and the package's functions and modules it imports, by local name."""

    functions: dict
    imported_functions: dict
    imported_modules: dict


def _spec_modules():
    root = Path(hand_off.__file__).parent
    trees = {
        ".".join((SPEC_PACKAGE, *path.relative_to(root).with_suffix("").parts)): (
            ast.parse(path.read_text())
        )
        for path in sorted(root.rglob("*.py"))
    }
    defined = {
        name: {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name, tree in trees.items()
    }
    modules = {}
    for name, tree in trees.items():
        imported_functions, imported_modules = {}, {}
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.module not in trees:
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in defined[node.module]:
                    imported_functions[local] = (node.module, alias.name)
                elif f"{node.module}.{alias.name}" in trees:
                    imported_modules[local] = f"{node.module}.{alias.name}"
        modules[name] = _SpecModule(defined[name], imported_functions, imported_modules)
    return modules


def _referenced(module, function, modules):
    """The package's functions ``function`` (of ``module``) calls or hands on,
    each ``(module, name)``: a name it defines or imports, or an attribute of
    a package module it imports."""
    own = modules[module]
    found = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in own.functions:
                found.add((module, node.id))
            elif node.id in own.imported_functions:
                found.add(own.imported_functions[node.id])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            target = own.imported_modules.get(node.value.id)
            if target is not None and node.attr in modules[target].functions:
                found.add((target, node.attr))
    return found


def test_a_pending_slots_finish_stores_only_as_its_access_says():
    """Every store a pending slot's finish makes reaches the request CTA that
    waited on it (`pending_floor_queue.wait_slots_done`): no release past the
    finish writes back a store at the default policy, so each one goes
    through `store_pending` at the finish's access. The functions reached
    from `finish_pending_slot` (through `_finish`), followed by the package's
    own imports, issue no buffer store of their own; `store_pending` is the
    one writer, its body not walked."""
    modules = _spec_modules()
    reached, todo = set(), [(RENORM, "finish_pending_slot")]
    while todo:
        key = todo.pop()
        if key in reached or key[1] == "store_pending":
            continue
        reached.add(key)
        module, name = key
        todo.extend(_referenced(module, modules[module].functions[name], modules))
    assert {"_finish", "_store_slot_tile_values", "p_at_q_candidates"} <= {
        name for _, name in reached
    }
    direct = [
        f"{module}.{name}:{call.lineno}"
        for module, name in sorted(reached)
        for call in ast.walk(modules[module].functions[name])
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "buffer_store"
    ]
    assert not direct, direct
