# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The plugin registry and option validation."""

from __future__ import annotations

import sys

import pytest
from atomrl.insight.api.plugins import PLUGIN_API_VERSION
from atomrl.insight.core.config import InsightSettings, OptionError, validate_options
from atomrl.insight.core.registry import PluginRegistry, RegistryError, builtin_registry


class Plugin:
    def __init__(self, options) -> None:
        self.options = options


class OldPlugin(Plugin):
    plugin_api_version = PLUGIN_API_VERSION + 1


def test_duplicates_and_unknown_categories_are_errors() -> None:
    registry = PluginRegistry()
    registry.register("sink", "a", Plugin)
    with pytest.raises(RegistryError, match="already registered"):
        registry.register("sink", "a", Plugin)
    with pytest.raises(RegistryError, match="unknown plugin category"):
        registry.register("widget", "a", Plugin)


def test_unknown_name_lists_what_is_registered() -> None:
    registry = PluginRegistry()
    registry.register("sink", "jsonl", Plugin)
    with pytest.raises(RegistryError, match=r"no sink plugin named 'otlp'.*jsonl"):
        registry.create("sink", "otlp", {})


def test_modules_are_imported_only_when_created() -> None:
    sys.modules.pop("atomrl.insight.plugins.sinks.jsonl", None)
    registry = builtin_registry()
    assert "atomrl.insight.plugins.sinks.jsonl" not in sys.modules
    sink = registry.create("sink", "jsonl", {"flush_interval_s": 1.0})
    assert "atomrl.insight.plugins.sinks.jsonl" in sys.modules
    assert type(sink).__name__ == "JsonlSink"


def test_plugin_api_version_is_checked() -> None:
    registry = PluginRegistry()
    registry.register("sink", "old", OldPlugin)
    with pytest.raises(RegistryError, match="plugin API"):
        registry.create("sink", "old", {})


def test_factories_must_name_an_attribute() -> None:
    registry = PluginRegistry()
    registry.register("sink", "bad", "atomrl.insight.plugins.sinks.jsonl")
    with pytest.raises(RegistryError, match="module:attribute"):
        registry.create("sink", "bad", {})


def test_option_validation() -> None:
    defaults = {
        "interval_s": 2.0,
        "ranks": [0],
        "force": False,
        "mode": "lite",
        "limit": None,
    }
    merged = validate_options(
        "p", {"interval_s": 1, "enabled": True, "limit": 5}, defaults
    )
    assert merged == {
        "interval_s": 1,
        "ranks": [0],
        "force": False,
        "mode": "lite",
        "limit": 5,
    }
    with pytest.raises(OptionError, match="unknown option"):
        validate_options("p", {"nope": 1}, defaults)
    with pytest.raises(OptionError, match="must be bool"):
        validate_options("p", {"force": 1}, defaults)
    with pytest.raises(OptionError, match="must be str"):
        validate_options("p", {"mode": 3}, defaults)
    with pytest.raises(OptionError):
        validate_options("p", {"interval_s": True}, defaults)
    for key in ("interval_s", "ranks", "force", "mode"):
        with pytest.raises(OptionError, match="got NoneType"):
            validate_options("p", {key: None}, defaults)
    assert validate_options("p", {"limit": None}, defaults)["limit"] is None


def test_settings_keep_only_enabled_plugins() -> None:
    settings = InsightSettings.from_mapping(
        {
            "output_dir": "/tmp/x",
            "event_bus": {"queue_size": 10, "max_queue_mb": 1, "shutdown_timeout_s": 3},
            "sinks": {
                "jsonl": {"enabled": True, "flush_interval_s": 2},
                "otlp": {"enabled": False},
            },
            "collectors": {"engine": {"enabled": False}},
            "profilers": {"rtl": {"enabled": True, "mode": "lite"}},
        }
    )
    assert dict(settings.sinks) == {"jsonl": {"flush_interval_s": 2}}
    assert dict(settings.collectors) == {}
    assert dict(settings.profilers) == {"rtl": {"mode": "lite"}}
    assert (
        settings.queue_size,
        settings.max_queue_mb,
        settings.shutdown_timeout_s,
    ) == (10, 1.0, 3.0)
