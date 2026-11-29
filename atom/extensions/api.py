# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a plugin's load function receives.

Each extension point adds its own methods here from its own module (`api_method`)
and its own rollback of a failed load (`register_owner_dropper`), so the points
share no table and can be reviewed and merged one by one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from atom.extensions import hooks

# Where a process runs: "engine" (the process that builds the Config),
# "worker" (a model runner), "daemon" (a weight-cache rank), "api_server".
ROLES = ("engine", "worker", "daemon", "api_server")

_methods: dict[str, Callable[..., Any]] = {}
_droppers: list[Callable[[str], None]] = [hooks.drop_owner]


def api_method(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Make ``fn(api, *args)`` the method ``api.<fn.__name__>(*args)`` of every
    `ExtensionAPI`. Used by the module of an extension point."""
    held = _methods.get(fn.__name__)
    if held is not None and held.__module__ != fn.__module__:
        raise ValueError(
            f"ExtensionAPI.{fn.__name__} is already defined by {held.__module__}"
        )
    _methods[fn.__name__] = fn
    return fn


def register_owner_dropper(fn: Callable[[str], None]) -> None:
    """``fn(owner)`` forgets what the plugin ``owner`` registered; called when
    its load fails, so a refused start leaves nothing of it."""
    if fn not in _droppers:
        _droppers.append(fn)


def drop_owner(owner: str) -> None:
    for dropper in _droppers:
        dropper(owner)


class ExtensionAPI:
    """The registration surface of one plugin in one process.

    ``name`` is the entry point's name; ``role`` the process's role when the
    plugin was loaded. Everything registered through it is attributed to
    ``name`` in error messages.
    """

    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role

    def on(self, event: str, fn: Callable[..., Any]) -> None:
        """Run ``fn`` when ``event`` is reached (see `atom.extensions.hooks.EVENTS`)."""
        hooks.on(event, fn, owner=self.name)

    def __getattr__(self, attr: str) -> Callable[..., Any]:
        method = _methods.get(attr)
        if method is None:
            raise AttributeError(
                f"ExtensionAPI has no {attr!r}: the extension point that adds it is "
                f"not part of this ATOM (has: {sorted(_methods)})"
            )
        return functools.partial(method, self)

    def __dir__(self):
        return sorted({*super().__dir__(), *_methods})

    def __repr__(self) -> str:
        return f"ExtensionAPI(name={self.name!r}, role={self.role!r})"
