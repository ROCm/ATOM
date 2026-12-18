# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Components that other packages add to AtomRL's registries.

A package declares an implementation under an entry-point group, such as
``atomrl.worker_roles`` for a worker class or ``atomrl.weight_sync`` for a
weight-sync backend, and a config selects it by name, so AtomRL carries no code
for it and imports it only for a run that names it. A name may also be written
``package.module:attribute``, which imports that attribute directly, for a
package that is on the path without being installed.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any

from atomrl.core.registry import Registry

WORKER_ROLES = "atomrl.worker_roles"
WEIGHT_SYNC = "atomrl.weight_sync"


def declared(group: str) -> list[str]:
    """The names that installed packages declare under ``group``."""
    return sorted({ep.name for ep in entry_points(group=group)})


def resolve(registry: Registry, group: str, key: str) -> Any:
    """``registry``'s entry for ``key``, registered first from ``group`` or from
    a qualified name when no built-in binding has it."""
    if key not in registry:
        value = _load(group, key)
        if value is None:
            known = sorted(set(registry.keys()) | set(declared(group)))
            raise KeyError(
                f"Unknown {registry.name} {key!r}: no built-in binding, no package "
                f"declares it under the entry-point group {group}, and it is not a "
                f"qualified 'module:attribute' name. Available: {known}"
            )
        registry.register(key, value)
    return registry.get(key)


def _load(group: str, key: str) -> Any:
    # One distribution seen twice on the path declares the same value twice.
    found = {ep.value: ep for ep in entry_points(group=group) if ep.name == key}
    if len(found) > 1:
        raise KeyError(
            f"{len(found)} packages declare {key!r} under the entry-point group "
            f"{group}: {sorted(found)}"
        )
    if found:
        return next(iter(found.values())).load()
    if ":" in key:
        module, _, attribute = key.partition(":")
        return getattr(importlib.import_module(module), attribute)
    return None
