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
fills a weight-cache daemon). Two caches are keyed on it: the compile cache
(`Config.compute_hash`, scope ``"compile"``) and the weight cache
(`weight_cache.key.compute_key`, scope ``"weights"``). Each adds `cache_key(scope)`:
the loaded extensions (name and version for the compile cache; the names only for the
weights, so that rebuilding an extension does not replace a weight-cache daemon), always,
and the *factors* the extensions supplied for that scope with `set_cache_factor`: a digest of the configuration the
extension itself reads (its own env var or file) that changes what is built. A recipe
that changes only what is compiled or captured names ``scope=("compile",)``, so that it
does not invalidate a weight-cache daemon whose weights it leaves as they are; the
default is both. A run without extensions has no entry, so its keys are what they were.
Factors are set from ``load()`` only: a key computed once is fixed for the process, and a
factor that would change it afterwards raises.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger("atom")

ENTRY_POINT_GROUP = "atom.extensions"

_lock = threading.RLock()
_loaded: dict[str, str] = {}  # entry point name -> version of its distribution
SCOPES = ("compile", "weights")  # the caches a factor can key
# extension name -> (digest of what it changes, the scopes it keys)
_factors: dict[str, tuple[str, tuple[str, ...]]] = {}
_keyed: set[str] = set()  # the scopes a cache key has been computed for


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


def set_cache_factor(name: str, value: str, scope: tuple[str, ...] = SCOPES) -> None:
    """Key the caches in ``scope`` (``"compile"``, ``"weights"``; default both) on
    ``value``, a digest of the configuration the extension ``name`` reads that changes
    what is built there. A recipe that changes only the traced or captured graph names
    ``("compile",)``, so a weight-cache daemon whose weights it does not change stays
    valid. Call it from ``load()``. Raises if it would change what a scope's key holds
    after that key was computed in this process (the key, and the compile-cache
    directory derived from it, are fixed then); a scope not keyed yet may still change.
    """
    scope = tuple(sorted(set(scope)))
    if not scope or not set(scope) <= set(SCOPES):
        raise ValueError(
            f"cache factor scope is a non-empty subset of {SCOPES}: {scope}"
        )
    held = _factors.get(name)
    changed = {s for s in scope if held is None or s not in held[1] or held[0] != value}
    if held is not None:
        changed |= {s for s in held[1] if s not in scope}
    if changed & _keyed:
        raise RuntimeError(
            f"extension {name!r}: the cache factor changes the {sorted(changed & _keyed)} "
            "key after it was computed in this process; set factors from load()"
        )
    _factors[name] = (value, scope)


def cache_factors(scope: str | None = None) -> dict[str, str]:
    """``{name: digest}`` of the factors the extensions loaded here supplied for
    ``scope`` (None: every one)."""
    return {
        name: digest
        for name, (digest, scopes) in _factors.items()
        if scope is None or scope in scopes
    }


def cache_key(scope: str) -> dict | None:
    """What the extensions add to the key of the cache ``scope`` names (``"compile"`` for
    `Config.compute_hash`, ``"weights"`` for `compute_key`):
    ``{"loaded": ..., "factors": {name: digest}}`` (sorted), or None when there are
    neither loaded extensions nor factors for it. Computing it fixes the scope's
    factors (`set_cache_factor`).

    ``loaded`` is ``{name: version}`` for ``"compile"`` and the sorted names only for
    ``"weights"``: rebuilding or upgrading an extension changes what is compiled (its
    code may be traced), not the weights a weight-cache daemon holds, and must not
    replace that daemon. An extension that changes what is loaded declares a
    weights-scope factor (`set_cache_factor`); a different model or draft class is
    already refused by the daemon's structure check."""
    if scope not in SCOPES:
        raise ValueError(f"cache scope is one of {SCOPES}: {scope!r}")
    _keyed.add(scope)
    factors = cache_factors(scope)
    if not _loaded and not factors:
        return None
    loaded = sorted(_loaded) if scope == "weights" else dict(sorted(_loaded.items()))
    return {"loaded": loaded, "factors": dict(sorted(factors.items()))}
