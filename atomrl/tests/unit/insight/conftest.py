# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fixtures shared by the Insight tests."""

from __future__ import annotations

import threading
from typing import Any

import pytest


class RecordingObserver:
    """An enabled observer that keeps what it's given."""

    enabled = True

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[tuple[str, str, int | None, dict[str, Any]]] = []
        self.spans: list[tuple[str, int, int, int | None, dict[str, Any]]] = []
        self.stages: list[tuple[str | None, int | None]] = []

    def emit(
        self, kind: str, name: str = "", *, step: int | None = None, **attrs: Any
    ) -> None:
        with self._lock:
            self.events.append((kind, name, step, attrs))

    def record_span(
        self, name, start_ns, end_ns, *, clock="wall", step=None, **attrs
    ) -> None:
        with self._lock:
            self.spans.append((name, start_ns, end_ns, step, attrs))

    def mark_stage(self, name, *, step=None) -> None:
        with self._lock:
            self.stages.append((name, step))

    def of(self, kind: str, name: str | None = None) -> list[dict[str, Any]]:
        """Attributes of the events of one kind, optionally one name."""
        with self._lock:
            return [
                {"name": n, "step": s, **a}
                for k, n, s, a in self.events
                if k == kind and (name is None or n == name)
            ]


@pytest.fixture
def recorder() -> RecordingObserver:
    return RecordingObserver()
