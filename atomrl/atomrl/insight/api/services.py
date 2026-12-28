# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-local objects a plugin may use. Never serialized."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from atomrl.insight.api.observer import Observer

# Names of the services the integration layer provides.
ENGINE_STATS_SOURCE = "engine_stats_source"


@dataclass
class RuntimeServices:
    """What a collector receives besides its ``RunContext``.

    Attributes:
        observer: Where the plugin publishes events.
        named: Other process-local services by name, such as the replica
            manager as an ``EngineStatsSource`` under ``ENGINE_STATS_SOURCE``.
    """

    observer: Observer
    named: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> Any | None:
        """Return the service registered under ``name``, or ``None``."""
        return self.named.get(name)

    def require(self, name: str) -> Any:
        """Return the service registered under ``name``.

        Raises:
            KeyError: If no such service exists; the message lists the names.
        """
        if name not in self.named:
            raise KeyError(
                f"no runtime service named {name!r}; have {sorted(self.named)}"
            )
        return self.named[name]
