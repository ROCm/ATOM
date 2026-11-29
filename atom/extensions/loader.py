# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Discovery and loading of plugins (entry point group ``atom.general_plugins``).

``ATOM_PLUGINS`` is an allow-list: ``a,b`` loads those two, in that order;
``*`` or ``all`` loads every installed one; unset or empty loads nothing and
does not even scan the installed packages. A plugin that is named but not
installed, or whose load function raises, refuses the start (`PluginLoadError`).

``load_plugins`` is called once by every process that runs ATOM code a plugin
may extend: the process that builds the Config, each model runner, each
weight-cache rank, each API server worker. Processes are spawned, so none of
them inherits what another loaded; the environment variable is what they share.
Repeated calls are no-ops.
"""

from __future__ import annotations

import importlib
import logging
import os
import pkgutil
import threading
from importlib import metadata

import atom.extensions as package
from atom.extensions import api as extension_api
from atom.extensions.api import ROLES, ExtensionAPI

logger = logging.getLogger("atom")

ENTRY_POINT_GROUP = "atom.general_plugins"
ENV = "ATOM_PLUGINS"

_lock = threading.RLock()
_loaded: dict[str, str] = {}  # entry point name -> version of its distribution
_role: str | None = None


class PluginLoadError(RuntimeError):
    """``ATOM_PLUGINS`` names a plugin that cannot be loaded."""


def _import_extension_points() -> None:
    """Import every module of this package, so that each extension point has
    declared its events and added its methods to `ExtensionAPI` before a plugin
    loads (which points exist depends on this ATOM)."""
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")


def _entry_points() -> list[metadata.EntryPoint]:
    return list(metadata.entry_points(group=ENTRY_POINT_GROUP))


def _requested() -> list[str] | None:
    """The names ``ATOM_PLUGINS`` asks for; ``["*"]`` for all; None for none."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return None
    names = [n.strip() for n in raw.split(",") if n.strip()]
    if any(n in ("*", "all") for n in names):
        return ["*"]
    return list(dict.fromkeys(names))


def load_plugins(role: str = "engine") -> tuple[str, ...]:
    """Load the plugins ``ATOM_PLUGINS`` allows (those not loaded yet) and
    return the names loaded in this process, in load order."""
    global _role
    names = _requested()
    if names is None:
        return tuple(_loaded)
    if role not in ROLES:
        raise ValueError(f"unknown process role {role!r}; known: {ROLES}")
    with _lock:
        _import_extension_points()
        points: dict[str, list[metadata.EntryPoint]] = {}
        for point in _entry_points():
            points.setdefault(point.name, []).append(point)
        if names == ["*"]:
            names = sorted(points)
        missing = [n for n in names if n not in points]
        if missing:
            raise PluginLoadError(
                f"{ENV} names {missing}, not installed in group "
                f"{ENTRY_POINT_GROUP!r} (installed: {sorted(points)})"
            )
        for name in names:
            if name in _loaded:
                continue
            candidates = points[name]
            if len({p.value for p in candidates}) > 1:
                raise PluginLoadError(
                    f"plugin {name!r} is provided by several packages: "
                    f"{sorted(p.value for p in candidates)}"
                )
            _load_one(name, candidates[0], role)
        if _role is None:
            _role = role
        return tuple(_loaded)


def _load_one(name: str, point: metadata.EntryPoint, role: str) -> None:
    try:
        load = point.load()
        if not callable(load):
            raise TypeError(f"{point.value} is not callable")
        load(ExtensionAPI(name, role))
    except Exception as error:  # fail closed, naming the plugin
        extension_api.drop_owner(name)
        raise PluginLoadError(
            f"plugin {name!r} ({point.value}) failed to load: {error!r}"
        ) from error
    dist = getattr(point, "dist", None)
    _loaded[name] = str(getattr(dist, "version", "") or "")
    logger.info("extensions: loaded plugin %s %s as %s", name, _loaded[name], role)


def loaded_plugins() -> dict[str, str]:
    """``{name: version}`` of the plugins loaded in this process."""
    return dict(_loaded)


def role() -> str | None:
    """The role of this process when the first plugin loaded; None if none."""
    return _role


def _reset_for_testing() -> None:
    global _role
    with _lock:
        _loaded.clear()
        _role = None
