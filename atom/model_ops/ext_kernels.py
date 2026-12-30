# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kernel modules an extension provides (``docs/extensions.md``).

The host hooks of some fused launches are ATOM's while the FlyDSL kernels and the
launch wrappers they call are an out-of-tree package's. That package names each of
its modules here from its ``load()`` (``register``); a hook imports one through
``load`` and declines on ``ImportError``, as it does for an aiter file that is not
there. An ATOM without such an extension runs production's path everywhere.

The names the hooks ask for:

* ``minimax_m3.launch_a.mf``: a launch-A kernel module (``launch_a.kernel``);
* ``minimax_m3.gfx1250.aq``: the QKV chain + indexer-CP scores launch's wrapper
  (``attention_mha``);
* ``minimax_m3.gfx1250.qkv_score``: the same launch for a step of 1-16 requests, the
  scores alone (``indexer_cp_qkv_score``, which raises without it:
  ATOM_M3_QKV_SCORE=1 asks for it);
* ``minimax_m3.gfx1250.pa_exchange``: the NVFP4 sparse attention that runs the
  indexer-CP exchange in its prologue (``indexer_cp_attention``, which raises without
  it: ATOM_M3_CP_PA_EXCHANGE=1 asks for it);
* ``minimax_m3.gfx1250.sparse_pa``: optional ``pa_decode_m31`` for plan-free
  NVFP4 decode, using the same buffers and launch arguments as aiter;
* ``minimax_m3.gfx1250.dmf`` / ``minimax_m3.gfx1250.kernels.dmf``: a dense layer's
  post-attention launch, wrapper and kernel (``dense_mf``);
* ``minimax_m3.gfx1250.moe_tail_ar`` / ``minimax_m3.gfx1250.kernels.moe_tail_ar``:
  the MoE tail launch, wrapper and kernel (``MiniMaxM3MoE``);
* ``minimax_m3.gfx1250.moe_router``: the fused router GEMM + top-k, a module with
  aiter's ``flydsl_moe_router_topk`` (``moe``, ATOM_M3_EXT_ROUTER);
* ``dspark_draft.pre`` / ``dspark_draft.post`` / ``dspark_draft.pa``: the DSpark draft
  layer's launches (``dspark_draft_mono``);
* ``dspark_draft.layer`` / ``dspark_draft.prepa`` / ``dspark_draft.block``: optional
  larger draft launches: a layer after its attention, a layer's attention, all five
  layers of a block (``dspark_draft_mono``, ATOM_DSPARK_DRAFT_LAYER / _PREPA / _BLOCK).

An extension may also provide an aiter module, registered as ``aiter.<module>``: its
own build of a module the installed aiter has in another version, or does not have.
ATOM's modules take such a module in one of two ways:

* a function that imports it when called asks ``aiter("<module>")``: the extension's
  module when one is registered (found once a process), the installed aiter's
  otherwise (the one ``sys.modules`` has at the call, as for the import it replaces);
* a module that imports names from it at import time (before any extension is
  loaded) keeps that import and declares the names (``take_aiter``); ``bind_aiter``,
  which an extension calls once it has registered its modules, sets each declared
  name to the extension's object. A call through such a name costs what it did.
  A value such a module computes from one of those names as it is imported is
  computed again then (``when_bound``).

``aiter_sources()`` says where each module came from; ``bind_aiter(strict=True)``
makes it an error to end up with the installed aiter's object where an extension
registered a module.
"""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Callable
from types import ModuleType

logger = logging.getLogger("atom")

_MODULES: dict[str, str] = {}  # the name a hook asks for -> the importable module

_AITER: dict[str, ModuleType] = (
    {}
)  # an aiter module name (no "aiter.") -> the extension's module found for it
_INSTALLED: dict[str, tuple[str, ModuleType]] = (
    {}
)  # the same name -> ("aiter.<module>", the installed aiter's module last found)
_AITER_SOURCE: dict[str, str] = (
    {}
)  # the same name -> "extension <module>" / "aiter" / "missing"
_TAKEN: list[tuple[dict, str, tuple[str, ...]]] = (
    []
)  # (a module's globals, aiter module, names) declared
_WHEN_BOUND: list[Callable[[], None]] = (
    []
)  # what derives a module's value from an aiter name, run again once bound
_bound = False  # bind_aiter ran: a later declaration binds at once
_strict = False


def register(name: str, module: str) -> None:
    """``module`` (an importable module name) serves the hook that asks for ``name``."""
    _MODULES[name] = module


def registered(*names: str) -> bool:
    """Whether an extension registered every one of ``names``."""
    for name in names:
        if name not in _MODULES:
            return False
    return True


def load(name: str) -> ModuleType:
    """The module registered as ``name``. ImportError when no extension registered
    one, or when it does not import (a kernel written for another aiter)."""
    module = _MODULES.get(name)
    if module is None:
        raise ImportError(f"no extension provides {name!r} (docs/extensions.md)")
    return importlib.import_module(module)


def resolve(name: str, entry: str, fallback: Callable) -> Callable:
    """Select an optional launch before dispatch. Never retry a failed launch."""
    if not registered(name):
        return fallback
    try:
        module = load(name)
    except ImportError:
        return fallback
    return getattr(module, entry)


def aiter(module: str) -> ModuleType:
    """``aiter.<module>``: the module an extension registered under that name when
    there is one, the installed aiter's otherwise. An extension's module is found
    once a process and kept. The installed aiter's is the one ``sys.modules`` has at
    the call, as for the ``from aiter.<module> import ...`` this replaces (a test's
    stand-in there is the module found); a module found there stays the installed
    aiter's until ``bind_aiter``, whatever is registered meanwhile. ImportError when
    neither has it (and, when strict, when the extension's does not import); a name
    the module lacks is an AttributeError where the import raised ImportError, so a
    probe of a name catches both."""
    found = _AITER.get(module)
    if found is not None:
        return found
    seen = _INSTALLED.get(module)
    if seen is not None and sys.modules.get(seen[0]) is seen[1]:
        return seen[1]
    return _find(module)


def _find(module: str) -> ModuleType:
    name = f"aiter.{module}"
    target = None if _AITER_SOURCE.get(module) == "aiter" else _MODULES.get(name)
    if target is not None:
        try:
            found = importlib.import_module(target)
        except ImportError as error:
            if _strict:
                raise ImportError(
                    f"{name}: the extension's {target} does not import: {error}"
                ) from error
            logger.warning(
                "ext_kernels: %s: the extension's %s does not import (%s); the installed aiter's is used",
                name,
                target,
                error,
            )
        else:
            _AITER[module] = found
            _AITER_SOURCE[module] = f"extension {target}"
            logger.info("ext_kernels: %s <- extension %s", name, target)
            return found
    try:
        found = importlib.import_module(name)
    except ImportError:
        _INSTALLED.pop(module, None)
        _AITER_SOURCE[module] = "missing"
        raise
    _INSTALLED[module] = (name, found)
    if _AITER_SOURCE.get(module) != "aiter":
        _AITER_SOURCE[module] = "aiter"
        if _bound:  # an extension is loaded: this module is not one of its own
            logger.info("ext_kernels: %s <- aiter", name)
    return found


def take_aiter(scope: dict, module: str, *names: str) -> None:
    """Declare that ``names`` in ``scope`` (a module's ``globals()``) are the names of
    ``aiter.<module>``: an extension's module of that name provides them once it is
    registered (``bind_aiter``). ``"name:local"`` declares a name imported under another
    one. The module's own import of them stays as it is, so without such an extension
    nothing changes; a name the installed aiter does not have (its import sits in a
    ``try``) is one that raises ImportError when used, until an extension provides it.
    """
    for name in names:
        name, _, local = name.partition(":")
        scope.setdefault(local or name, _Absent(module, name))
    _TAKEN.append((scope, module, names))
    if _bound:
        _bind(scope, module, names)


class _Absent:
    """Stands for a declared name the installed aiter does not have, until an
    extension's module provides it: using it says which name is missing."""

    def __init__(self, module: str, name: str):
        self._text = (
            f"aiter.{module}.{name}: not in the installed aiter, and no extension "
            f"registered an aiter.{module} (atom.model_ops.ext_kernels)"
        )

    def __call__(self, *args, **kwargs):
        raise ImportError(self._text)

    def __getattr__(self, attr: str):
        raise ImportError(self._text)

    def __bool__(self) -> bool:
        return False


def when_bound(derive: Callable[[], None]) -> None:
    """For a module that computes a value from an aiter name as it is imported (a
    probe of the op, a table of entries): ``derive``, which sets that value, runs
    again once an extension's modules are bound (``bind_aiter``); at once when they
    already are."""
    if _bound:
        derive()
    else:
        _WHEN_BOUND.append(derive)


def _bind(scope: dict, module: str, names: tuple[str, ...]) -> None:
    if f"aiter.{module}" not in _MODULES:
        _AITER_SOURCE.setdefault(module, "aiter")
        return
    provided = aiter(module)
    if not _AITER_SOURCE[module].startswith("extension"):
        return
    for name in names:
        name, _, local = name.partition(":")
        scope[local or name] = getattr(provided, name)


def bind_aiter(strict: bool = False) -> None:
    """Set every declared name (``take_aiter``) to the object of the extension's
    module, for the modules registered so far; declarations made later bind as they
    are made. An extension calls this from its ``load()`` after registering its
    modules and before it wraps any of ATOM's names. With ``strict``, a registered
    module that does not import is an error here and in ``aiter``, and so is a
    declared name that a loaded ATOM module still holds as the installed aiter's
    object (a second import of it from the declaring module, taken before now)."""
    global _bound, _strict
    _strict = _strict or strict
    _bound = True
    # a module asked for before the extension registered it was found in the installed aiter: find it again
    for module in [
        m for m, source in _AITER_SOURCE.items() if not source.startswith("extension")
    ]:
        if f"aiter.{module}" in _MODULES:
            _INSTALLED.pop(module, None)
            del _AITER_SOURCE[module]
    for scope, module, names in _TAKEN:
        _bind(scope, module, names)
    for derive in _WHEN_BOUND:
        derive()
    _WHEN_BOUND.clear()
    absent = sorted(
        f"aiter.{module}.{name.partition(':')[0]}"
        for scope, module, names in _TAKEN
        for name in names
        if isinstance(scope.get(name.rpartition(":")[2]), _Absent)
    )
    if absent:
        if _strict:
            raise RuntimeError(
                f"ext_kernels: declared names nothing provides: {', '.join(absent)}"
            )
        logger.warning(
            "ext_kernels: declared names nothing provides: %s", ", ".join(absent)
        )
    stale = _stale_holders()
    if stale:
        text = "; ".join(
            f"{holder}.{name} (declared in {owner})" for holder, name, owner in stale
        )
        if _strict:
            raise RuntimeError(
                f"ext_kernels: names still bound to the installed aiter's objects: {text}"
            )
        logger.warning(
            "ext_kernels: names still bound to the installed aiter's objects: %s", text
        )


def _stale_holders() -> list[tuple[str, str, str]]:
    """(module, name, declaring module) for every loaded ATOM module whose global
    ``name`` is the installed aiter's object of a name bound to an extension's."""
    stale = []
    for scope, module, names in _TAKEN:
        if not _AITER_SOURCE.get(module, "").startswith("extension"):
            continue
        installed = sys.modules.get(f"aiter.{module}")
        if installed is None:
            continue
        for name in names:
            name, _, local = name.partition(":")
            old = getattr(installed, name, None)
            if old is None or old is scope.get(local or name):
                continue
            for holder_name, holder in list(sys.modules.items()):
                if not holder_name.startswith("atom.") or holder is None:
                    continue
                held = [key for key, value in vars(holder).items() if value is old]
                stale.extend(
                    (holder_name, key, scope.get("__name__", "?")) for key in held
                )
    return stale


def aiter_sources() -> dict[str, str]:
    """``{aiter module: "extension <module>" | "aiter" | "missing"}`` for every module
    asked for (``aiter``) or declared (``take_aiter``) so far."""
    return dict(sorted(_AITER_SOURCE.items()))
