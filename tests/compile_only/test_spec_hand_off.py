# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A lossless sampling hand-off's reader as its cache policy
(``atom.model_ops.spec_sampling.hand_off``): each reader's policy, a store
and a load for a reader of the writer's launch at that policy, and a store
or a load for a later launch, or a floor hand-off across ranks, refused
before anything is stored or loaded, a load's scalar byte offset handed on;
a pending slot's finish storing only through `store_pending`; and the
sampling across ranks loading its peer buffer only through `load_hand_off`."""

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

from atom.model_ops.spec_sampling import hand_off
from atom.model_ops.spec_sampling.draft import markov_sample_across_ranks
from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    load_hand_off,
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


class _TypeNames:
    """FlyDSL's `T` as its types' names: an MLIR type is made only in a
    context, which no load here traces in."""

    i32 = "i32"


@pytest.fixture
def loads(monkeypatch):
    """Every buffer load the hand-off loads issue, (resource, offset, vector
    width, dtype, cache modifier, scalar byte offset); a policy's word and a
    dtype their names. A load returns its own record."""
    issued = []

    def record(
        resource, offset, vec_width=1, dtype=None, cache_modifier=0, soffset_bytes=None
    ):
        issued.append(
            (resource, offset, vec_width, dtype, cache_modifier, soffset_bytes)
        )
        return issued[-1]

    monkeypatch.setattr(hand_off.bo, "buffer_load", record)
    monkeypatch.setattr(hand_off, "cache_policy", lambda policy: policy.name)
    monkeypatch.setattr(hand_off, "T", _TypeNames)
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


@pytest.mark.parametrize("soffset_bytes", [None, 16])
@pytest.mark.parametrize(
    "access", [WITHIN_LAUNCH, ACROSS_RANKS], ids=["within_launch", "across_ranks"]
)
def test_a_hand_off_in_the_launch_is_loaded_at_its_readers_policy(
    loads, access, soffset_bytes
):
    words = load_hand_off(access, "resource", 3, 4, soffset_bytes=soffset_bytes)
    assert loads == [("resource", 3, 4, "i32", access.policy.name, soffset_bytes)]
    assert words is loads[0]


def test_a_hand_off_load_from_a_later_launch_is_refused_before_it_is_loaded(loads):
    with pytest.raises(AssertionError):
        load_hand_off(ACROSS_LAUNCHES, "resource", 3, 4)
    assert not loads


#: The offsets of a peer buffer row in `markov_sample_across_ranks`: a
#: resource of an address past one is the row's.
ROW_OFFSETS = ("candidate_row", "q_row")
#: What a peer buffer row's resource may be handed to: the hand-off accesses,
#: and a q row's stores at the across-ranks policy (`QRowStores`).
ROW_ACCESSES = ("load_hand_off", "store_hand_off", "QRowStores")


def _called(call):
    """The name ``call`` calls, a bare name's or an attribute's."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_row_resource(node):
    """Whether ``node`` binds a peer buffer row's resource: ``rsrc`` of an
    address past a row's offset (`ROW_OFFSETS`)."""
    return (
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and _called(node.value) == "rsrc"
        and any(
            isinstance(offset, ast.Call) and _called(offset) in ROW_OFFSETS
            for offset in ast.walk(node.value.args[0])
        )
    )


def _row_resource_uses(tree):
    """A peer buffer row's resources in the module ``tree``, followed into
    the module's own functions they are handed to and out of those that
    return them: (the resources followed, each (function, name); every use of
    one but a hand-off to `ROW_ACCESSES`, each (line, the use))."""
    functions = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }

    def enclosing(node):
        while not isinstance(node, ast.FunctionDef):
            node = parents[node]
        return node

    def returned_to(function, index):
        # each name a caller unpacks element ``index`` of ``function``'s
        # returned tuple into
        return [
            (enclosing(node), node.targets[0].elts[index].id)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _called(node.value) == function.name
            and isinstance(node.targets[0], ast.Tuple)
        ]

    todo = [
        (enclosing(node), target.id)
        for node in ast.walk(tree)
        if _is_row_resource(node)
        for target in node.targets
    ]
    followed, other_uses = set(), []
    while todo:
        function, name = todo.pop()
        if (function.name, name) in followed:
            continue
        followed.add((function.name, name))
        for node in ast.walk(function):
            if not (
                isinstance(node, ast.Name)
                and node.id == name
                and isinstance(node.ctx, ast.Load)
            ):
                continue
            user = parents[node]
            while isinstance(user, ast.Tuple) and isinstance(parents[user], ast.Call):
                user = parents[user]
            if isinstance(user, ast.Call) and _called(user) in ROW_ACCESSES:
                continue
            if (
                isinstance(user, ast.Call)
                and _called(user) in functions
                and node in user.args
            ):
                callee = functions[_called(user)]
                todo.append((callee, callee.args.args[user.args.index(node)].arg))
            elif isinstance(user, ast.Tuple) and isinstance(parents[user], ast.Return):
                todo.extend(returned_to(enclosing(user), user.elts.index(node)))
            else:
                other_uses.append((node.lineno, ast.unparse(user)))
    return followed, other_uses


def test_the_sampling_across_ranks_loads_its_peer_buffer_only_at_its_policy():
    """The kernel's own loads are its peer buffer's rows, a TP peer's or
    another CTA's of the launch: each goes through `load_hand_off`, none a
    buffer load of its own at the default policy (the planes and the tile
    statistics, an earlier launch's, are read through the steps it shares
    with the one-GPU sampling). A row's resource (`ROW_OFFSETS`) is handed
    to the hand-off accesses alone (`ROW_ACCESSES`), followed through every
    function of the module it is handed to or returned from, which reaches
    each of its readers; and the module issues no buffer load itself."""
    tree = ast.parse(Path(markov_sample_across_ranks.__file__).read_text())
    followed, other_uses = _row_resource_uses(tree)
    assert {
        ("candidate_heads", "rows_rsrc"),
        ("candidate_words", "rows_rsrc"),
        ("candidate_entry", "rows_rsrc"),
        ("store_q_row", "src"),
    } <= followed, followed
    assert not other_uses, other_uses
    direct = [
        call.lineno
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and _called(call) == "buffer_load"
    ]
    assert not direct, f"buffer loads of its own at lines {sorted(direct)}"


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
    """Every store a pending slot's finish makes reaches the CTA that closes
    its request and runs its chain (`pending_floor_queue.add_unfinished_slots`):
    no release past the finish writes back a store at the default policy, so
    each one goes through `store_pending` at the finish's access. The
    functions reached from `finish_pending_slot` (through `_finish`),
    followed by the package's own imports, issue no buffer store of their
    own; `store_pending` is the one writer, its body not walked."""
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
