# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which backend ``lmcache_mp`` runs on: ``module:SPEC`` and version agreement.

``kv_connector_extra_config`` picks it:

* ``"lmcache.mp.backend": "inrepo"`` (the default for now): ATOM's own
  LMCache backend, ``mp/_lmcache_backend.py``.
* ``"lmcache.mp.backend": "external"``: the ``BackendSpec`` named by
  ``"lmcache.mp.backend_module"`` (``"package.module:ATTRIBUTE"``), by default
  LMCache's ``lmcache.integration.atom.atom_backend:SPEC``.

A backend that cannot be imported, is not a ``BackendSpec``, or shares no
protocol version with ATOM stops startup with an error. ATOM never falls back
from one backend to another on its own: the two may key objects differently.
"""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from atom.kv_transfer.offload.mp import api

logger = logging.getLogger("atom")

BACKEND_KEY = "lmcache.mp.backend"
BACKEND_MODULE_KEY = "lmcache.mp.backend_module"
INREPO_BACKEND = "atom.kv_transfer.offload.mp._lmcache_backend:SPEC"
EXTERNAL_BACKEND = "lmcache.integration.atom.atom_backend:SPEC"
# What an unset `lmcache.mp.backend` means.
DEFAULT_BACKEND = "inrepo"


@dataclass(frozen=True)
class LoadedBackend:
    """A resolved backend and the protocol version both sides agreed on."""

    spec: api.BackendSpec
    path: str
    api_version: tuple[int, int]


def backend_path(extra: Mapping[str, Any]) -> str:
    """The ``module:ATTRIBUTE`` the configuration selects."""

    choice = str(extra.get(BACKEND_KEY, DEFAULT_BACKEND)).strip().lower()
    if choice == "inrepo":
        if BACKEND_MODULE_KEY in extra:
            raise ValueError(
                f"{BACKEND_MODULE_KEY} names an external backend; set "
                f'{BACKEND_KEY} to "external" to use it'
            )
        return INREPO_BACKEND
    if choice == "external":
        path = str(extra.get(BACKEND_MODULE_KEY, EXTERNAL_BACKEND)).strip()
        if path.count(":") != 1 or not all(path.split(":")):
            raise ValueError(
                f'{BACKEND_MODULE_KEY} must be "package.module:ATTRIBUTE", got {path!r}'
            )
        return path
    raise ValueError(f'{BACKEND_KEY} must be "inrepo" or "external", got {choice!r}')


@functools.cache
def _resolve(path: str) -> LoadedBackend:
    module_name, attribute = path.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"lmcache_mp backend {path!r} cannot be imported ({exc}). ATOM does "
            f"not fall back to another backend; install it or set {BACKEND_KEY} "
            '"inrepo"'
        ) from exc
    spec = getattr(module, attribute, None)
    if not isinstance(spec, api.BackendSpec):
        raise TypeError(
            f"lmcache_mp backend {path!r} is {type(spec).__name__}, not an "
            "mp.api.BackendSpec"
        )
    version = api.negotiate_api_version(spec.api_versions)
    logger.info(
        "lmcache_mp backend %s (%s), protocol %d.%d",
        spec.name,
        path,
        *version,
    )
    return LoadedBackend(spec=spec, path=path, api_version=version)


def load_backend(extra: Mapping[str, Any]) -> LoadedBackend:
    """Resolve the configured backend once per process."""

    return _resolve(backend_path(extra))


__all__ = [
    "BACKEND_KEY",
    "BACKEND_MODULE_KEY",
    "DEFAULT_BACKEND",
    "EXTERNAL_BACKEND",
    "INREPO_BACKEND",
    "LoadedBackend",
    "backend_path",
    "load_backend",
]
