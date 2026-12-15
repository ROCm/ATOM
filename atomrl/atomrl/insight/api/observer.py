# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The facade that AtomRL execution code publishes events through."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Observer(Protocol):
    """Publishes RL-semantic events.

    Implementations never block the caller and never raise. A call site
    guards anything that costs more than reading a few attributes with
    ``if observer.enabled:``.
    """

    @property
    def enabled(self) -> bool:
        """Whether events go anywhere."""

    def emit(
        self, kind: str, name: str = "", *, step: int | None = None, **attrs: Any
    ) -> None:
        """Publish one event. Never blocks and never raises."""

    def record_span(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        clock: str = "wall",
        step: int | None = None,
        **attrs: Any,
    ) -> None:
        """Publish an interval the caller measured, in nanoseconds of ``clock``."""

    def mark_stage(self, name: str | None, *, step: int | None = None) -> None:
        """Note the stage now running, or ``None`` between stages.

        Emits no event: spans arrive only when a stage ends, so this keeps the
        stage in progress in memory for the health record.
        """


class NullObserver:
    """The disabled observer. Every method does nothing."""

    enabled = False

    def emit(
        self, kind: str, name: str = "", *, step: int | None = None, **attrs: Any
    ) -> None:
        """Do nothing."""

    def record_span(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        clock: str = "wall",
        step: int | None = None,
        **attrs: Any,
    ) -> None:
        """Do nothing."""

    def mark_stage(self, name: str | None, *, step: int | None = None) -> None:
        """Do nothing."""


NULL_OBSERVER = NullObserver()
