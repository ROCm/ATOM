# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Engine adapters by name.

``build_plan`` knows no engine: it asks this registry for the trainer and rollout adapter
the caller named. Built-ins load lazily, so naming ``"vllm"`` never imports Megatron. A
third-party engine either calls ``register`` or declares a Python entry point in the group
``atomrl.weight_sync.trainers`` / ``atomrl.weight_sync.rollouts`` whose value is ``"package.module:AdapterClass"``.
A registered name wins over an entry point, which wins over a built-in.
"""

from __future__ import annotations

import importlib
from importlib import metadata
from typing import Any

TRAINERS = "trainers"
ROLLOUTS = "rollouts"
KINDS = (TRAINERS, ROLLOUTS)

_BUILTIN: dict[str, dict[str, str]] = {
    TRAINERS: {
        "megatron": "atomrl.weight_sync.adapters.trainers.megatron.adapter:MegatronAdapter",
        "factory": "atomrl.weight_sync.adapters.trainers.factory:FactoryTrainerAdapter",
    },
    ROLLOUTS: {
        "vllm": "atomrl.weight_sync.adapters.rollouts.vllm.adapter:VllmAdapter",
    },
}
_registered: dict[str, dict[str, Any]] = {k: {} for k in KINDS}


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown adapter kind {kind!r}; use one of {KINDS}")


def register(kind: str, name: str, adapter: Any) -> None:
    """Make ``name`` resolve to ``adapter``: a class, or ``"module:attr"`` loaded on use."""
    _check_kind(kind)
    _registered[kind][name] = adapter


def unregister(kind: str, name: str) -> None:
    _check_kind(kind)
    _registered[kind].pop(name, None)


def _entry_points(kind: str) -> dict[str, str]:
    try:
        eps = metadata.entry_points(group=f"atomrl.weight_sync.{kind}")
    # A broken installed distribution must not hide the built-ins.
    except Exception:  # noqa: BLE001
        return {}
    return {ep.name: ep.value for ep in eps}


def _load(target: Any) -> Any:
    if not isinstance(target, str):
        return target
    module, _, attr = target.partition(":")
    if not attr:
        raise ValueError(f"adapter {target!r} must be 'module:attr'")
    return getattr(importlib.import_module(module), attr)


def names(kind: str) -> list[str]:
    """Every adapter name ``get`` can resolve for ``kind``."""
    _check_kind(kind)
    return sorted({*_BUILTIN[kind], *_entry_points(kind), *_registered[kind]})


def get(kind: str, name: str) -> Any:
    """The adapter class registered as ``name``. Raises NotImplementedError otherwise."""
    _check_kind(kind)
    if name in _registered[kind]:
        return _load(_registered[kind][name])
    eps = _entry_points(kind)
    if name in eps:
        return _load(eps[name])
    if name in _BUILTIN[kind]:
        return _load(_BUILTIN[kind][name])
    raise NotImplementedError(
        f"{kind[:-1]} {name!r} is not registered (available: {names(kind)})"
    )
