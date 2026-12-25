# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Other packages add worker roles through entry points, and a config selects
them by name with no change in AtomRL."""

from __future__ import annotations

import collections
from importlib.metadata import EntryPoint

import pytest
from atomrl.architecture.assembly.runtime_assembler import RuntimeAssembler
from atomrl.architecture.registry import entry_points
from atomrl.architecture.registry.component_registries import worker_role_registry
from atomrl.controller import worker_group_factory
from atomrl.controller.worker_group_factory import resolve_worker_class
from atomrl.core.config import AtomRLConfig
from atomrl.core.registry import Registry


class ExternalActor:
    capabilities = frozenset({"loss:grpo"})


@pytest.fixture
def declared(monkeypatch):
    """Entry points that installed packages declare, by group."""
    groups: dict[str, list[EntryPoint]] = collections.defaultdict(list)

    def add(group: str, name: str, value: str) -> None:
        groups[group].append(EntryPoint(name=name, value=value, group=group))

    monkeypatch.setattr(entry_points, "entry_points", lambda group: groups[group])
    return add


@pytest.fixture
def clean_registries():
    yield
    for key in [k for k in worker_role_registry._registry if k.startswith("unit")]:
        del worker_role_registry._registry[key]


def test_a_declared_name_registers_when_first_asked_for(declared) -> None:
    registry = Registry("unit")
    declared("unit.group", "ordered", "collections:OrderedDict")
    assert "ordered" not in registry
    assert (
        entry_points.resolve(registry, "unit.group", "ordered")
        is collections.OrderedDict
    )
    assert registry.get("ordered") is collections.OrderedDict


def test_a_qualified_name_imports_without_an_entry_point(declared) -> None:
    registry = Registry("unit")
    assert entry_points.resolve(registry, "unit.group", "collections:Counter") is (
        collections.Counter
    )


def test_two_packages_declaring_one_name_is_an_error(declared) -> None:
    declared("unit.group", "dup", "collections:OrderedDict")
    declared("unit.group", "dup", "collections:Counter")
    with pytest.raises(KeyError, match="2 packages declare 'dup'"):
        entry_points.resolve(Registry("unit"), "unit.group", "dup")


def test_one_package_seen_twice_on_the_path_is_one_declaration(declared) -> None:
    declared("unit.group", "same", "collections:Counter")
    declared("unit.group", "same", "collections:Counter")
    assert entry_points.resolve(Registry("unit"), "unit.group", "same") is (
        collections.Counter
    )


def test_an_unknown_name_lists_what_is_available(declared) -> None:
    registry = Registry("unit")
    registry.register("builtin", object)
    declared("unit.group", "external", "collections:Counter")
    with pytest.raises(KeyError, match=r"\['builtin', 'external'\]"):
        entry_points.resolve(registry, "unit.group", "missing")


def test_an_actor_class_from_another_package_resolves_by_its_key(
    declared, clean_registries
) -> None:
    declared(entry_points.WORKER_ROLES, "unit.actor", f"{__name__}:ExternalActor")
    assert resolve_worker_class("unit.actor") is ExternalActor

    cfg = AtomRLConfig()
    cfg.assembly.role_impl_keys = {"actor": "unit.actor"}
    assert RuntimeAssembler(cfg).build_graph()["actor_worker_cls"] is ExternalActor


def test_the_trainer_runs_the_actor_class_the_assembler_resolved(
    declared, clean_registries, monkeypatch
) -> None:
    """main.py builds the trainer through the assembler, which hands over the
    actor class it resolved, so the trainer resolves no second one."""
    declared(entry_points.WORKER_ROLES, "unit.actor", f"{__name__}:ExternalActor")
    cfg = AtomRLConfig()
    cfg.assembly.role_impl_keys = {"actor": "unit.actor"}
    trainer = RuntimeAssembler(cfg).build_trainer()

    def resolved_again(key: str) -> type:
        raise AssertionError(f"the trainer resolved {key!r} again")

    monkeypatch.setattr(worker_group_factory, "resolve_worker_class", resolved_again)
    assert trainer._actor_cls is ExternalActor
