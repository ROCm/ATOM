# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Extension points: what a plugin package may use of ATOM, see
``docs/extensions.md``. Imports nothing heavy (no torch, no aiter).

This is the core: plugin loading, events and the plugin config. Each further
extension point is a module of its own (``atom.extensions.<point>``, page
``docs/extensions_<point>.md``) that declares its events and adds its methods
to `ExtensionAPI` itself."""

from atom.extensions.api import (
    ROLES,
    ExtensionAPI,
    api_method,
    register_owner_dropper,
)
from atom.extensions.config import cache_key, parse_config
from atom.extensions.hooks import (
    EVENTS,
    HookError,
    emit,
    emit_filter,
    on,
)
from atom.extensions.hooks import (
    declare as declare_event,
)
from atom.extensions.loader import (
    ENTRY_POINT_GROUP,
    PluginLoadError,
    load_plugins,
    loaded_plugins,
    role,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "EVENTS",
    "ROLES",
    "ExtensionAPI",
    "HookError",
    "PluginLoadError",
    "api_method",
    "cache_key",
    "declare_event",
    "emit",
    "emit_filter",
    "load_plugins",
    "loaded_plugins",
    "on",
    "parse_config",
    "register_owner_dropper",
    "role",
]
