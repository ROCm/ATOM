# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Events a plugin may subscribe to (``ExtensionAPI.on``).

Handlers run in registration order, in the process that reaches the event. An
exception from a handler is raised as `HookError` (a plugin that cannot do its
job refuses the start; nothing falls back silently). With no handler an event
costs one dict lookup, and every event is reached at startup or capture time,
never per step.

Two kinds of event:

- ``notify``: ``emit(event, *args)``; the return values are ignored.
- ``filter``: ``emit_filter(event, value, *args)``; each handler returns the
  value the next one gets (return the input to keep it). The last value is the
  event's result.

The code that reaches an event declares it (`declare`), so each extension point
lives in one module and adding one touches no shared table.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

KINDS = ("notify", "filter")

# event name -> (kind, what it is). Filled by `declare`.
EVENTS: dict[str, tuple[str, str]] = {}

_handlers: dict[str, list[tuple[str, Callable[..., Any]]]] = {}


class HookError(RuntimeError):
    """A plugin's handler raised."""


def declare(event: str, kind: str, doc: str) -> None:
    """Register ``event`` (idempotent for the same kind)."""
    if kind not in KINDS:
        raise ValueError(f"event kind is one of {KINDS}: {kind!r}")
    held = EVENTS.get(event)
    if held is not None and held[0] != kind:
        raise ValueError(f"event {event!r} is declared as {held[0]!r}, not {kind!r}")
    EVENTS[event] = (kind, doc)


declare(
    "plugin_config_parsed",
    "filter",
    "fn(extension_config: dict | None, engine_kwargs: dict) -> dict | None, in the "
    "process that builds the Config (before it exists): validate the plugin's "
    "config, set the environment the workers inherit, return the normalized plain "
    "data every process will see (Config.extension_config).",
)


def on(event: str, fn: Callable[..., Any], *, owner: str = "") -> None:
    if event not in EVENTS:
        raise ValueError(f"unknown extension event {event!r}; known: {sorted(EVENTS)}")
    if not callable(fn):
        raise TypeError(f"handler for {event!r} is not callable: {fn!r}")
    _handlers.setdefault(event, []).append((owner, fn))


def drop_owner(owner: str) -> None:
    """Forget what ``owner`` registered (a plugin whose load failed)."""
    for event in list(_handlers):
        _handlers[event] = [h for h in _handlers[event] if h[0] != owner]
        if not _handlers[event]:
            del _handlers[event]


def handlers(event: str) -> tuple[tuple[str, Callable[..., Any]], ...]:
    return tuple(_handlers.get(event, ()))


def emit(event: str, *args: Any, **kwargs: Any) -> None:
    for owner, fn in tuple(_handlers.get(event, ())):
        _call(event, owner, fn, *args, **kwargs)


def emit_filter(event: str, value: Any, *args: Any, **kwargs: Any) -> Any:
    for owner, fn in tuple(_handlers.get(event, ())):
        value = _call(event, owner, fn, value, *args, **kwargs)
    return value


def _call(event: str, owner: str, fn: Callable[..., Any], *args: Any, **kwargs: Any):
    try:
        return fn(*args, **kwargs)
    except HookError:
        raise
    except Exception as error:  # refused with the plugin named
        raise HookError(
            f"plugin {owner or '?'}: handler for {event!r} failed: {error!r}"
        ) from error


def _reset_for_testing() -> None:
    _handlers.clear()
