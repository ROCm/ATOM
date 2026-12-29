# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Insight's settings as the core sees them, and option validation for plugins.

The integration layer turns AtomRL's ``InsightConfig`` into a plain mapping;
the core reads only that, so it never imports AtomRL or OmegaConf.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# The core consumes "enabled"; every other key belongs to the plugin.
ENABLED_KEY = "enabled"


class OptionError(ValueError):
    """A plugin received an option it doesn't know or a value of the wrong type."""


def validate_options(
    plugin: str, options: Mapping[str, Any], defaults: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge options over a plugin's defaults, rejecting unknown keys.

    A value's type must match its default's, except that ints are accepted
    where floats are expected. Only an option whose default is ``None``
    accepts ``None``, or anything else.

    Raises:
        OptionError: For an unknown key or a mistyped value.
    """
    unknown = sorted(set(options) - set(defaults) - {ENABLED_KEY})
    if unknown:
        raise OptionError(
            f"{plugin}: unknown option(s) {unknown}; known: {sorted(defaults)}"
        )
    merged = dict(defaults)
    for key, value in options.items():
        if key == ENABLED_KEY:
            continue
        default = defaults[key]
        if default is not None:
            expected = float if isinstance(default, float) else type(default)
            ok = isinstance(value, expected) or (
                expected is float
                and isinstance(value, int)
                and not isinstance(value, bool)
            )
            if isinstance(default, bool) != isinstance(value, bool):
                ok = False
            if not ok:
                raise OptionError(
                    f"{plugin}: option {key!r} must be {expected.__name__}, "
                    f"got {type(value).__name__}"
                )
        merged[key] = list(value) if isinstance(value, tuple) else value
    return merged


@dataclass(frozen=True)
class InsightSettings:
    """Normalized settings.

    Attributes:
        output_dir: Where run directories go.
        run_id: Empty to generate one; an existing run's id continues it.
        queue_size: Each sink queue's bound in events.
        max_queue_mb: Each sink queue's bound in estimated megabytes.
        shutdown_timeout_s: How long closing may take.
        sinks: Enabled sinks' options by name.
        collectors: Enabled collectors' options by name.
        profilers: Enabled profilers' options by name.
    """

    output_dir: str = "outputs/insight"
    run_id: str = ""
    queue_size: int = 65536
    max_queue_mb: float = 64.0
    shutdown_timeout_s: float = 5.0
    sinks: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    collectors: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    profilers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> InsightSettings:
        """Build settings from the integration layer's plain mapping.

        Only plugins whose section has ``enabled: true`` are kept.
        """
        bus = dict(data.get("event_bus") or {})

        def enabled(section: Any) -> dict[str, dict[str, Any]]:
            return {
                name: {k: v for k, v in dict(opts or {}).items() if k != ENABLED_KEY}
                for name, opts in dict(section or {}).items()
                if bool(dict(opts or {}).get(ENABLED_KEY, False))
            }

        return cls(
            output_dir=str(data.get("output_dir", cls.output_dir)),
            run_id=str(data.get("run_id", "") or ""),
            queue_size=int(bus.get("queue_size", cls.queue_size)),
            max_queue_mb=float(bus.get("max_queue_mb", cls.max_queue_mb)),
            shutdown_timeout_s=float(
                bus.get("shutdown_timeout_s", cls.shutdown_timeout_s)
            ),
            sinks=enabled(data.get("sinks")),
            collectors=enabled(data.get("collectors")),
            profilers=enabled(data.get("profilers")),
        )
