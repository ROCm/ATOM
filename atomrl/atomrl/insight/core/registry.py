# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Explicit plugin registration with lazy imports.

Built-in plugins are registered by name with the module that provides them,
and the module is imported only when the plugin is created. Nothing is
loaded just because it's installed.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from atomrl.insight.api.plugins import CATEGORIES, PLUGIN_API_VERSION

# A factory is a callable, or "package.module:attribute" naming one.
PluginFactory = Callable[[Mapping[str, Any]], Any] | str


class RegistryError(ValueError):
    """A plugin can't be registered or created."""


@dataclass(frozen=True)
class _Entry:
    factory: PluginFactory


class PluginRegistry:
    """Maps ``(category, name)`` to a factory that builds the plugin from options."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _Entry] = {}

    def register(self, category: str, name: str, factory: PluginFactory) -> None:
        """Register a plugin.

        Raises:
            RegistryError: For an unknown category or a duplicate name.
        """
        if category not in CATEGORIES:
            raise RegistryError(
                f"unknown plugin category {category!r}; use one of {CATEGORIES}"
            )
        key = (category, name)
        if key in self._entries:
            raise RegistryError(f"{category} plugin {name!r} is already registered")
        self._entries[key] = _Entry(factory)

    def names(self, category: str) -> list[str]:
        """The registered names in a category."""
        return sorted(name for cat, name in self._entries if cat == category)

    def create(self, category: str, name: str, options: Mapping[str, Any]) -> Any:
        """Import the plugin's module if needed and build the plugin.

        The plugin validates its own options; an unknown option is an error
        it raises.

        Raises:
            RegistryError: For an unknown name or an incompatible plugin.
        """
        entry = self._entries.get((category, name))
        if entry is None:
            raise RegistryError(
                f"no {category} plugin named {name!r}; registered: "
                f"{self.names(category) or 'none'}"
            )
        factory = entry.factory
        if isinstance(factory, str):
            module_name, _, attribute = factory.partition(":")
            if not attribute:
                raise RegistryError(f"factory {factory!r} must be 'module:attribute'")
            factory = getattr(importlib.import_module(module_name), attribute)
        plugin = factory(dict(options))
        version = getattr(plugin, "plugin_api_version", PLUGIN_API_VERSION)
        if version != PLUGIN_API_VERSION:
            raise RegistryError(
                f"{category} plugin {name!r} implements plugin API {version}, "
                f"Insight provides {PLUGIN_API_VERSION}"
            )
        return plugin


def builtin_registry() -> PluginRegistry:
    """A registry with the built-in plugins of this release."""
    registry = PluginRegistry()
    registry.register("sink", "jsonl", "atomrl.insight.plugins.sinks.jsonl:JsonlSink")
    registry.register(
        "collector",
        "engine",
        "atomrl.insight.plugins.collectors.engine:EngineCollector",
    )
    registry.register(
        "profiler", "rtl", "atomrl.insight.plugins.profilers.rtl:RtlProfiler"
    )
    registry.register(
        "reader", "jsonl", "atomrl.insight.plugins.readers.jsonl:JsonlReader"
    )
    registry.register("reader", "rtl", "atomrl.insight.plugins.readers.rtl:RtlReader")
    analyzers = {
        "stage_timing": ("pipeline", "StageTiming"),
        "token_flow": ("pipeline", "TokenFlow"),
        "staleness": ("pipeline", "Staleness"),
        "rollout": ("pipeline", "Rollout"),
        "bottleneck": ("pipeline", "Bottleneck"),
        "kernels": ("execution", "Kernels"),
        "weight_sync": ("communication", "WeightSync"),
        "learning": ("quality", "Learning"),
        "allocation": ("memory", "Allocation"),
        "goodput": ("efficiency", "Goodput"),
        "comparison": ("efficiency", "Comparison"),
    }
    for name, (domain, cls) in analyzers.items():
        registry.register(
            "analyzer", name, f"atomrl.insight.plugins.analyzers.{domain}.{name}:{cls}"
        )
    for name, module, cls in (
        ("json", "summary_json", "SummaryJson"),
        ("markdown", "markdown", "Markdown"),
        ("html", "html", "Html"),
        ("perfetto", "perfetto.reporter", "Perfetto"),
    ):
        registry.register(
            "reporter", name, f"atomrl.insight.plugins.reporters.{module}:{cls}"
        )
    return registry
