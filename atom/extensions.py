# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Extensions: out-of-tree packages loaded into ATOM's processes, the way vLLM
loads its general plugins.

An extension declares an entry point in the group ``atom.extensions`` whose value
is a function ``load()`` taking no argument. ``load`` calls ATOM's own public
functions (a registry's ``register_*``, a hook list in the module that owns it)
and reads its own configuration (its own environment variable or file); ATOM
carries none of it.

``ATOM_EXTENSIONS`` is an allow-list of entry point names, loaded in that order:
``*`` or ``all`` loads every installed one; unset or empty loads nothing and does
not scan the installed packages. This is not aiter's ``AITER_PLUGINS``, which
*disables* aiter's kernel plugins when ``0`` and has them on by default:
``ATOM_EXTENSIONS=0`` names an extension called "0" and refuses the start. A named
extension that is not installed, a name two packages provide and a ``load`` that
raises refuse the start (`ExtensionLoadError`): ATOM never runs without an
extension that was asked for.

``load_extensions`` is idempotent and is called by each process that runs code an
extension extends: a model runner (``ModelRunner.__init__``), a weight-cache rank
(``_serve_rank``) and the API server, both its main process and each front-end
worker (``api_server``). Processes are spawned and share only the environment. The
engine core processes load none. A program that uses ``LLMEngine`` without the API
server calls it itself.

Caching. An extension may change what ATOM builds (the traced graph, the model that
fills a weight-cache daemon). The compile-cache key (`Config.compute_hash`) and the
weight-cache key (`weight_cache.key.compute_key`) both add `cache_key()`: the loaded
extensions (name, version) and the *factors* they supply with `set_cache_factor`, a
digest of the configuration the extension itself reads (its own env var or file) that
changes what is built. A run without extensions has no entry, so its keys are what
they were. Factors are set from ``load()`` only: a key computed once is fixed for the
process, and a factor that changes after that raises.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger("atom")

ENTRY_POINT_GROUP = "atom.extensions"

_lock = threading.RLock()
_loaded: dict[str, str] = {}  # entry point name -> version of its distribution
_factors: dict[str, str] = {}  # extension name -> digest of what it changes
_keyed = False  # a cache key has been computed from the state above


class ExtensionLoadError(RuntimeError):
    """``ATOM_EXTENSIONS`` names an extension that cannot be loaded."""


def _entry_points():
    from importlib import metadata

    return list(metadata.entry_points(group=ENTRY_POINT_GROUP))


def load_extensions() -> tuple[str, ...]:
    """Load the extensions ``ATOM_EXTENSIONS`` allows (those not loaded yet) and
    return the names loaded in this process, in load order."""
    from atom.utils import envs

    raw = envs.ATOM_EXTENSIONS.strip()
    if not raw:
        return tuple(_loaded)
    names = list(dict.fromkeys(n.strip() for n in raw.split(",") if n.strip()))
    with _lock:
        points: dict[str, list] = {}
        for point in _entry_points():
            points.setdefault(point.name, []).append(point)
        if any(n in ("*", "all") for n in names):
            names = sorted(points)
        missing = [n for n in names if n not in points]
        if missing:
            raise ExtensionLoadError(
                f"ATOM_EXTENSIONS names {missing}, not installed in group "
                f"{ENTRY_POINT_GROUP!r} (installed: {sorted(points)})"
            )
        for name in names:
            if name in _loaded:
                continue
            candidates = points[name]
            if len({p.value for p in candidates}) > 1:
                raise ExtensionLoadError(
                    f"extension {name!r} is provided by several packages: "
                    f"{sorted(p.value for p in candidates)}"
                )
            point = candidates[0]
            try:
                point.load()()
            except Exception as error:
                raise ExtensionLoadError(
                    f"extension {name!r} ({point.value}) failed to load: {error!r}"
                ) from error
            _loaded[name] = point.dist.version if point.dist else ""
            logger.info("extensions: loaded %s %s", name, _loaded[name])
        return tuple(_loaded)


def loaded_extensions() -> dict[str, str]:
    """``{name: version}`` of the extensions loaded in this process."""
    return dict(_loaded)


def set_cache_factor(name: str, value: str) -> None:
    """Key the compile and weight caches on ``value``, a digest of the configuration
    the extension ``name`` reads that changes what is built. Call it from ``load()``.
    Raises if it would change a factor after a cache key was computed in this
    process (the key, and the cache directory derived from it, are fixed then)."""
    if _keyed and _factors.get(name) != value:
        raise RuntimeError(
            f"extension {name!r}: the cache factor changes after the cache key was "
            "computed in this process; set factors from load()"
        )
    _factors[name] = value


def cache_factors() -> dict[str, str]:
    """``{name: digest}`` of the factors the extensions loaded here supplied."""
    return dict(_factors)


def cache_key() -> dict | None:
    """What the extensions add to the compile-cache and weight-cache keys:
    ``{"loaded": {name: version}, "factors": {name: digest}}`` (sorted), or None
    when there are neither loaded extensions nor factors. Computing it fixes the
    factors (`set_cache_factor`)."""
    global _keyed
    _keyed = True
    if not _loaded and not _factors:
        return None
    return {
        "loaded": dict(sorted(_loaded.items())),
        "factors": dict(sorted(_factors.items())),
    }
