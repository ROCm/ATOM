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
raises refuse the start (`ExtensionLoadError`): native LLM serving (``ModelRunner``)
and vLLM, SGLang, and RTP-LLM plugin mode never run without an extension that was
asked for. ``ATOM_EXTENSIONS`` is not read by the diffusion server
(``atom/diffusion/``, ``PipelineRunner``).

``load_extensions`` is idempotent and runs before model construction in every serving
mode: as the first statement of ``ModelRunner.__init__`` in native ATOM serving, and in
plugin mode from ``atom.plugin.vllm.register.register_model`` (vLLM),
``atom.plugin.sglang.register.register_plugin`` / ``atom.plugin.sglang.prepare.prepare_model``
(SGLang), and ``atom.plugin.prepare.prepare_model`` (RTP-LLM). Processes are spawned and
share only the environment. In native serving, the API server's processes, the engine
core processes and a weight-cache daemon load none: extensions are controlled from
outside ATOM (over HTTP) and the weight-cache daemon stays extension-agnostic. Because
the weight-cache key has no extensions entry and ``client.py:_differs`` checks model
structure only (module types, tensor shapes and dtypes), ATOM does not check weight
values: an extension that changes weight values or post-load weight processing must not
be run with ``ATOM_PRELOAD`` (see ``docs/weight_cache.md``).

Caching. An extension may change what ATOM compiles (the traced graph). The compile cache
(`Config.compute_hash`) adds `compile_cache_key()`: the loaded extensions (name and
version: its code may be traced), always, and the *factors* the extensions supplied with
`set_compile_cache_factor`: a digest of the configuration the extension itself reads (its
own env var or file) that changes what is compiled. A run without extensions has no entry,
so its hash is what it was. Factors are set from ``load()`` only: the key is fixed once it
was computed, and a factor that would change it afterwards raises.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger("atom")

ENTRY_POINT_GROUP = "atom.extensions"

_lock = threading.RLock()
_loaded: dict[str, str] = {}  # entry point name -> version of its distribution
_factors: dict[str, str] = {}  # extension name -> digest of what it changes
_keyed = False  # whether the compile cache key was computed in this process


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
        # An extension that is named is refused when it is not installed, whether or
        # not `*` / `all` is there too: check the names before expanding them.
        missing = [n for n in names if n not in ("*", "all") and n not in points]
        if missing:
            raise ExtensionLoadError(
                f"ATOM_EXTENSIONS names {missing}, not installed in group "
                f"{ENTRY_POINT_GROUP!r} (installed: {sorted(points)})"
            )
        if any(n in ("*", "all") for n in names):
            # The named ones keep their place; every other installed one follows.
            explicit = [n for n in names if n not in ("*", "all")]
            names = explicit + [n for n in sorted(points) if n not in explicit]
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


def set_compile_cache_factor(name: str, value: str) -> None:
    """Key the compile cache on ``value``, a digest of the configuration the extension
    ``name`` reads that changes what is compiled. Call it from ``load()``. Raises if it
    would change the key after it was computed in this process (the key, and the
    compile-cache directory derived from it, are fixed then)."""
    if _factors.get(name) != value and _keyed:
        raise RuntimeError(
            f"extension {name!r}: the compile cache factor changes after the key was "
            "computed in this process; set factors from load()"
        )
    _factors[name] = value


def compile_cache_key() -> dict | None:
    """What the extensions add to the compile cache key (`Config.compute_hash`):
    ``{"loaded": {name: version}, "factors": {name: digest}}`` (``loaded`` in
    load order, ``factors`` sorted), or None when there are neither loaded
    extensions nor factors. Computing it fixes the factors
    (`set_compile_cache_factor`)."""
    global _keyed
    _keyed = True
    if not _loaded and not _factors:
        return None
    return {
        "loaded": dict(_loaded),
        "factors": dict(sorted(_factors.items())),
    }
