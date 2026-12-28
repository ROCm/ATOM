# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Reader visibility in mono.device.hand_off and its sampling consumers.

Check the cache policy and invalid scopes of resource and per-lane
accesses, including load_hand_off_at. Trace peer rows to their readers
and writers. spec_sampling.peer_buffer owns the launch counters.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from atom.model_ops import spec_sampling
from atom.model_ops.spec_sampling.draft import markov_sample_across_ranks
from atom.model_ops.spec_sampling.verify import floor_bin_counts, pending_floor_queue
from atom.model_ops.spec_sampling.verify.renorm import (
    top_k_top_p_renorm_from_tile_stats as renorm,
)
from atom.mono.device import hand_off
from atom.mono.device.hand_off import (
    ACROSS_LAUNCHES,
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    load_for,
    load_hand_off,
    store_hand_off,
    store_hand_off_at,
)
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
    i16 = "i16"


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


@pytest.fixture
def address_stores(monkeypatch):
    """Every store `store_hand_off_at` issues, (address, word, memory order,
    sync scope); a pointer its address."""
    issued = []

    def record(ptr, value, memory_order, syncscope):
        issued.append((ptr, value, memory_order, syncscope))

    pointers = SimpleNamespace(
        inttoptr=lambda pointer_type, addr: addr,
        PointerType=SimpleNamespace(get=lambda *pointee: None),
        AddressSpace=SimpleNamespace(Global=None),
        AtomicOrdering=hand_off.fx.AtomicOrdering,
        generic_store=record,
    )
    monkeypatch.setattr(hand_off, "fx", pointers)
    monkeypatch.setattr(hand_off, "Int32", lambda word: word)
    monkeypatch.setattr(hand_off, "T", _TypeNames)
    return issued


# LLVM's AMDGPU memory model gives a relaxed store at agent scope gfx940's
# SC1 (device), at system scope ("") SC0 | SC1: each reader's cache policy
@pytest.mark.parametrize(
    "access, sync_scope",
    [(WITHIN_LAUNCH, "agent"), (ACROSS_RANKS, "")],
    ids=["within_launch", "across_ranks"],
)
def test_a_hand_off_at_an_address_is_stored_relaxed_at_its_readers_scope(
    address_stores, access, sync_scope
):
    store_hand_off_at(access, 7, 4096)
    assert address_stores == [
        (4096, 7, hand_off.fx.AtomicOrdering.Monotonic, sync_scope)
    ]


@pytest.mark.parametrize("access,scope", [(ACROSS_RANKS, ""), (WITHIN_LAUNCH, "agent")])
def test_address_load_uses_reader_scope(monkeypatch, access, scope):
    calls = []
    monkeypatch.setattr(hand_off, "Int32", int)
    monkeypatch.setattr(hand_off, "word", int)

    def load(ptr, memory_order, syncscope):
        calls.append((ptr, memory_order, syncscope))
        return 27

    monkeypatch.setattr(hand_off.fx, "generic_load", load)
    assert hand_off.load_hand_off_at(access, 4096) == 27
    with pytest.raises(AssertionError):
        hand_off.load_hand_off_at(ACROSS_LAUNCHES, 4096)
    assert calls == [(4096, hand_off.fx.AtomicOrdering.Monotonic, scope)]


def test_a_hand_off_at_an_address_to_a_later_launch_is_refused_before_it_is_stored(
    address_stores,
):
    with pytest.raises(AssertionError):
        store_hand_off_at(ACROSS_LAUNCHES, 7, 4096)
    assert not address_stores


@pytest.mark.parametrize(
    "access", [WITHIN_LAUNCH, ACROSS_RANKS], ids=["within_launch", "across_ranks"]
)
def test_a_floor_hand_off_in_the_launch_is_stored_at_its_readers_policy(
    stores, monkeypatch, access
):
    monkeypatch.setattr(pending_floor_queue, "rsrc", lambda ptr: ("rsrc", ptr))
    pending_floor_queue.store_pending(access, 7, 0, 3)
    assert stores == [(7, ("rsrc", 0), 3, access.policy.name)]


def test_fine_counts_publish_one_tile_at_device_scope(stores, monkeypatch):
    monkeypatch.setattr(pending_floor_queue, "rsrc", lambda ptr: ptr)
    monkeypatch.setattr(floor_bin_counts, "fine_survivor_mass", lambda _: 7)
    monkeypatch.setattr(floor_bin_counts, "fine_count_pair", lambda *_: 19)
    out = floor_bin_counts.FineOut(survivor_mass=11, counts=12)
    for tid in (0, 1, floor_bin_counts.BINS // 2):
        floor_bin_counts.store_fine_counts(None, None, out, 3, tid)
    first = 3 * (floor_bin_counts.WINDOW // 2)
    policy = WITHIN_LAUNCH.policy.name
    assert stores == [
        (7, 11, 3, policy),
        (19, 12, first, policy),
        (19, 12, first + 1, policy),
    ]


@pytest.mark.parametrize("access", [ACROSS_LAUNCHES, WITHIN_LAUNCH, ACROSS_RANKS])
def test_pending_logits_follow_the_header_and_keep_the_readers_scope(
    monkeypatch, access
):
    queue = pending_floor_queue
    monkeypatch.setattr(queue, "Int64", int)
    monkeypatch.setattr(queue, "rsrc", lambda ptr: ptr)
    monkeypatch.setattr(queue, "words_as_f32", lambda words: words)
    reads = []
    monkeypatch.setattr(queue, "load_pending_i32", lambda *args: reads.append(args))
    monkeypatch.setattr(queue, "load_word_run", lambda *args: args)
    base, slot, tid = 4096, 2, 13
    # 513 candidates occupy three words per thread after padding.
    _, logits = queue.load_pending_record(access, base, slot, 513, tid)
    at = slot * (16 + 256 * 3)
    assert reads == [(access, base, at + field) for field in queue.PendingRecord]
    assert logits == (access, base + 4 * (at + 16), tid * 3, 3)


def test_word_runs_cover_a_tail_without_over_reading():
    assert list(hand_off.word_runs(7)) == [(0, 4), (4, 2), (6, 1)]


def test_a_floor_hand_off_to_a_later_launch_is_stored_at_the_default_policy(
    stores, monkeypatch
):
    monkeypatch.setattr(pending_floor_queue, "rsrc", lambda ptr: ("rsrc", ptr))
    pending_floor_queue.store_pending(ACROSS_LAUNCHES, 7, 0, 3)
    assert stores == [(7, ("rsrc", 0), 3, 0)]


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


@pytest.mark.parametrize("access", [ACROSS_LAUNCHES, WITHIN_LAUNCH, ACROSS_RANKS])
@pytest.mark.parametrize(
    "dtype,width,soffset", [(None, 1, None), (None, 4, 64), ("i16", 2, 16)]
)
def test_load_for_preserves_element_and_byte_offsets(
    loads, access, dtype, width, soffset
):
    result = load_for(access, "buffer", 3, width, soffset, dtype=dtype)
    cache = 0 if access == ACROSS_LAUNCHES else access.policy.name
    assert loads == [("buffer", 3, width, dtype or "i32", cache, soffset)]
    assert result is loads[0]


@pytest.mark.parametrize("access", [ACROSS_LAUNCHES, WITHIN_LAUNCH, ACROSS_RANKS])
@pytest.mark.parametrize("queued", [False, True])
def test_only_the_pending_queue_initializes_coarse_bins(monkeypatch, access, queued):
    """Change the reader without changing who finishes the slot."""
    stores = []
    monkeypatch.setattr(pending_floor_queue, "Int32", int)
    monkeypatch.setattr(pending_floor_queue, "Int64", int)
    monkeypatch.setattr(
        pending_floor_queue, "store_pending", lambda *args: stores.append(args)
    )
    fields = renorm._pending_hand_off_args(queued)
    work = {name: i * 4096 for i, name in enumerate(fields)}
    assert set(fields) == {"row_max_out", "pending_record"} | (
        {"coarse_done", "coarse_count", "coarse_mass"} if queued else set()
    )
    pending_floor_queue.store_pending_slot(
        0, 7, {0: 8}, [9], work, 256, 0, access, queued
    )
    assert all(reader == access for reader, *_ in stores)
    assert [ptr for _, value, ptr, _ in stores if value == 0] == (
        [
            work["coarse_done"],
            work["coarse_count"],
            work["coarse_mass"],
            work["coarse_mass"],
        ]
        if queued
        else []
    )
    assert [value for _, value, *_ in stores if value] == [7, 8, 9]


#: The offsets of a peer buffer row in `markov_sample_across_ranks`: a
#: resource of an address past one is the row's.
ROW_OFFSETS = ("candidate_row", "q_row")


def _called(call):
    """The name ``call`` calls, a bare name's or an attribute's."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_row_resource(expr, offsets):
    """Recognize direct offsets and aliases in the enclosing scope."""
    return (
        isinstance(expr, ast.Call)
        and _called(expr) == "rsrc"
        and any(
            (isinstance(term, ast.Call) and _called(term) in ROW_OFFSETS)
            or (isinstance(term, ast.Name) and term.id in offsets)
            for term in ast.walk(expr.args[0])
        )
    )


def _uses_peer_policy(call):
    """Peer row hand-offs require system scope, including all four q fields."""
    name = _called(call)
    if name == "QRowStores":
        return len(call.args) == 5 and ast.unparse(call.args[4]) == "ACROSS_RANKS"
    return (
        name in ("load_hand_off", "store_hand_off")
        and bool(call.args)
        and ast.unparse(call.args[0]) == "ACROSS_RANKS"
    )


def _row_resource_uses(tree):
    """A peer buffer row's resources in the module ``tree``, followed into
    the module's own functions they are handed to and out of those that
    return them: (the resources followed, each (function, name); every use of
    one without the across-ranks policy, each (line, the use))."""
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

    todo = []
    for function in functions.values():
        assignments = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Assign) and enclosing(node) is function
        ]
        offsets = {
            target.id
            for node in assignments
            if isinstance(node.value, ast.Call) and _called(node.value) in ROW_OFFSETS
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in assignments:
            value = node.value
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if _is_row_resource(value, offsets):
                    todo.append((function, target.id))
                if isinstance(value, ast.ListComp) and _is_row_resource(
                    value.elt, offsets
                ):
                    for loop in ast.walk(function):
                        if (
                            isinstance(loop, ast.For)
                            and isinstance(loop.iter, ast.Name)
                            and loop.iter.id == target.id
                        ):
                            todo.append((enclosing(loop), loop.target.id))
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
            if isinstance(user, ast.Call) and _uses_peer_policy(user):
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


def test_aliased_offset_in_a_resource_list_without_known_names():
    tree = ast.parse("""
def emit():
    displacement = candidate_row(token, rank, args)
    targets = [rsrc(base + displacement) for base in peers]
    for dest in targets:
        store_hand_off(WITHIN_LAUNCH, value, dest, 0)
""")
    followed, invalid = _row_resource_uses(tree)
    assert ("emit", "dest") in followed and len(invalid) == 1


def test_the_sampling_across_ranks_loads_its_peer_buffer_only_at_its_policy():
    """The kernel's own loads are its peer buffer's rows, a TP peer's or
    another CTA's of the launch: each goes through `load_hand_off`, none a
    buffer load of its own at the default policy (the planes and the tile
    statistics, an earlier launch's, are read through the steps it shares
    with the one-GPU sampling). A row's resource (`ROW_OFFSETS`) is handed
    to hand-off accesses at system scope, followed through every
    function of the module it is handed to or returned from, which reaches
    each of its readers; and the module issues no buffer load itself."""
    tree = ast.parse(Path(markov_sample_across_ranks.__file__).read_text())
    followed, other_uses = _row_resource_uses(tree)
    assert {
        ("send_candidates", "row"),
        ("push_candidates", "row"),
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


@pytest.mark.parametrize(
    "use",
    [
        "load_hand_off(WITHIN_LAUNCH, row, 0, 1)",
        "store_hand_off(WITHIN_LAUNCH, value, row, 0)",
        "QRowStores((row, 0), ids, meta, out)",
        "QRowStores((row, 0), ids, meta, out, WITHIN_LAUNCH)",
        "q_words(row, 0)",
    ],
)
def test_peer_row_rejects_default_or_device_scope(use):
    tree = ast.parse(
        f"def read():\n    row = rsrc(base + q_row(token, args))\n    {use}"
    )
    _, invalid = _row_resource_uses(tree)
    assert invalid and all(line == 3 for line, _ in invalid)


SPEC_PACKAGE = "atom.model_ops.spec_sampling"
RENORM = f"{SPEC_PACKAGE}.verify.renorm.top_k_top_p_renorm_from_tile_stats"


class _SpecModule(NamedTuple):
    """A module of the lossless sampling package: its top-level functions,
    and the package's functions and modules it imports, by local name."""

    functions: dict
    imported_functions: dict
    imported_modules: dict


DEVICE_HAND_OFF = hand_off.__name__
PENDING_WRITER = (f"{SPEC_PACKAGE}.verify.pending_floor_queue", "store_pending")


def _spec_modules():
    root = Path(spec_sampling.__file__).parent
    trees = {
        ".".join((SPEC_PACKAGE, *path.relative_to(root).with_suffix("").parts)): (
            ast.parse(path.read_text())
        )
        for path in sorted(root.rglob("*.py"))
    }
    trees[DEVICE_HAND_OFF] = ast.parse(Path(hand_off.__file__).read_text())
    return _resolve_imports(trees)


def _resolve_imports(trees):
    defined = {
        name: {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name, tree in trees.items()
    }
    modules = {}
    for name, tree in trees.items():
        imported_functions, imported_modules = _imports(tree.body, defined)
        modules[name] = _SpecModule(defined[name], imported_functions, imported_modules)
    return modules


def _imports(nodes, defined):
    functions, modules = {}, {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in defined and alias.asname:
                    modules[alias.asname] = alias.name
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in defined.get(node.module, {}):
                    functions[local] = (node.module, alias.name)
                elif f"{node.module}.{alias.name}" in defined:
                    modules[local] = f"{node.module}.{alias.name}"
    return functions, modules


def _referenced(module, function, modules):
    """The package's functions ``function`` (of ``module``) calls or hands on,
    each ``(module, name)``: a name it defines or imports, or an attribute of
    a package module it imports."""
    own = modules[module]
    local, aliases = _imports(
        ast.walk(function), {name: mod.functions for name, mod in modules.items()}
    )
    imports = own.imported_modules | aliases
    found = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in local:
                found.add(local[node.id])
            elif node.id in own.functions:
                found.add((module, node.id))
            elif node.id in own.imported_functions:
                found.add(own.imported_functions[node.id])
        elif isinstance(node, ast.Attribute):
            path = ast.unparse(node.value)
            target = imports.get(path, path)
            if target in modules and node.attr in modules[target].functions:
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
    reached, direct = _finish_stores(modules)
    assert {"_finish", "_store_slot_tile_values", "p_at_q_candidates"} <= {
        name for _, name in reached
    }
    assert not direct, direct


def _finish_stores(modules):
    reached, todo = set(), [(RENORM, "finish_pending_slot")]
    while todo:
        key = todo.pop()
        if key in reached or key == PENDING_WRITER:
            continue
        reached.add(key)
        module, name = key
        todo.extend(_referenced(module, modules[module].functions[name], modules))
    direct = [
        f"{module}.{name}:{call.lineno}"
        for module, name in sorted(reached)
        for call in ast.walk(modules[module].functions[name])
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in ("buffer_store", "generic_store")
    ]
    return reached, direct


@pytest.mark.parametrize(
    "import_stmt, writer",
    [
        ("from atom.mono.device.hand_off import store_hand_off", "store_hand_off"),
        ("from atom.mono.device.hand_off import store_for as put", "put"),
        ("from atom.mono.device import hand_off as h", "h.store_hand_off_at"),
        ("import atom.mono.device.hand_off as h", "h.store_for"),
        (
            "import atom.mono.device.hand_off",
            "atom.mono.device.hand_off.store_hand_off",
        ),
        (
            "from atom.mono.device.hand_off import store_hand_off as store_pending",
            "store_pending",
        ),
    ],
)
@pytest.mark.parametrize("local", [False, True])
def test_finish_rejects_bypassing_the_pending_writer(import_stmt, writer, local):
    body = (
        f"def finish_pending_slot():\n    {import_stmt}\n    {writer}()"
        if local
        else f"{import_stmt}\ndef finish_pending_slot(): {writer}()"
    )
    trees = {
        DEVICE_HAND_OFF: ast.parse(Path(hand_off.__file__).read_text()),
        RENORM: ast.parse(body),
    }
    _, direct = _finish_stores(_resolve_imports(trees))
    assert direct


@pytest.mark.parametrize("index", range(3))
def test_each_candidate_push_needs_peer_visibility(index):
    tree = ast.parse(Path(markov_sample_across_ranks.__file__).read_text())
    send = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "send_candidates"
    )
    writes = sorted(
        (
            node
            for node in ast.walk(send)
            if isinstance(node, ast.Call)
            and _called(node) == "store_hand_off"
            and ast.unparse(node.args[2]) == "row"
        ),
        key=lambda n: n.lineno,
    )
    assert len(writes) == 3
    writes[index].args[0] = ast.Name(id="WITHIN_LAUNCH", ctx=ast.Load())
    _, other_uses = _row_resource_uses(tree)
    assert writes[index].args[2].lineno in {line for line, _ in other_uses}
