# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stage annotations on worker entry points, for a profiler in the process.

``stage_marker`` does nothing unless a launch patch named an annotation
backend through ``ATOMRL_INSIGHT_ANNOTATIONS``. The variable holds the
backend's module path, which is imported here, so this module never names
a plugin. The module must provide ``create_backend()`` returning an object
with ``push(name)`` and ``pop()``.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import threading
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

logger = logging.getLogger(__name__)

ANNOTATIONS_ENV = "ATOMRL_INSIGHT_ANNOTATIONS"

F = TypeVar("F", bound=Callable[..., Any])


class AnnotationBackend(Protocol):
    """Opens and closes named regions for a profiler."""

    def push(self, name: str) -> None:
        """Open a region."""

    def pop(self) -> None:
        """Close the innermost region."""


_UNRESOLVED = object()
_backend: Any = _UNRESOLVED
_lock = threading.Lock()


def _resolve() -> AnnotationBackend | None:
    global _backend
    with _lock:
        if _backend is not _UNRESOLVED:
            return _backend
        path = os.environ.get(ANNOTATIONS_ENV, "").strip()
        backend = None
        if path:
            try:
                backend = importlib.import_module(path).create_backend()
            except Exception as exc:  # noqa: BLE001 -- annotations are optional
                logger.warning(
                    "Insight annotations disabled: %s from %s failed: %s",
                    ANNOTATIONS_ENV,
                    path,
                    exc,
                )
                backend = None
        _backend = backend
        return backend


def reset_backend() -> None:
    """Forget the resolved backend, so the next call reads the variable again."""
    global _backend
    with _lock:
        _backend = _UNRESOLVED


def stage_marker(name: str) -> Callable[[F], F]:
    """Mark a worker method as the named region ``name``.

    Args:
        name: The region name, such as ``rl.stage.update_actor``.

    Returns:
        A decorator. Without a backend the wrapped call costs one check.
    """

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            backend = _backend if _backend is not _UNRESOLVED else _resolve()
            if backend is None:
                return func(*args, **kwargs)
            try:
                backend.push(name)
            except Exception:  # noqa: BLE001 -- never break the worker
                return func(*args, **kwargs)
            try:
                return func(*args, **kwargs)
            finally:
                try:
                    backend.pop()
                except Exception as exc:  # noqa: BLE001 -- never break the worker
                    logger.debug("Insight annotation pop failed: %s", exc)

        return wrapper  # type: ignore[return-value]

    return decorate
