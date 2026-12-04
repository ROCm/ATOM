# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The optimization switches of this example, declared in YAML.

``configs/optimizations.yaml`` is the default and lists every switch. ``OPT_CONFIG`` names another
file, which only needs the keys it changes (``configs/optimizations_bitexact.yaml``). Two sections:

* ``lumen`` -- ``LumenConfig`` flags applied by ``plugin.enable_lumen``;
* ``simwam`` -- the patches of this directory; each key is the lower-case name of a
  ``SIMWAM_GRPO_<KEY>`` override.

Overrides, applied after the file: ``SIMWAM_GRPO_<KEY>`` sets ``simwam.<key>``, and ``LUMEN_PATCH``
(``,`` or ``:`` separated, as in FlowGRPO) replaces the ``lumen`` section. The resolved switches are
logged once.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_OFF = {"", "0", "false", "none", "off"}
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "optimizations.yaml"
ENV_PREFIX = "SIMWAM_GRPO_"

_RESOLVED = {}


def lumen_fields() -> set[str]:
    """The ``LumenConfig`` switches that default to off: the keys the ``lumen`` section accepts."""
    import dataclasses

    from atomrl.lumen.config import LumenConfig

    return {f.name for f in dataclasses.fields(LumenConfig) if f.default is False}


def _read(path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    unknown = set(doc) - {"lumen", "simwam"}
    if unknown:
        raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
    return {
        "lumen": dict(doc.get("lumen") or {}),
        "simwam": dict(doc.get("simwam") or {}),
    }


def _text(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value).strip().lower()


def resolve(defaults: dict, overlay: dict, environ) -> dict:
    """Merge ``overlay`` over ``defaults`` (both as read from YAML), then the environment overrides.

    Returns ``{"lumen": [enabled flags], "simwam": {key: lower-case text}}``.
    """
    known = set(defaults["simwam"])
    unknown = set(overlay["simwam"]) - known
    unknown_lumen = (set(defaults["lumen"]) | set(overlay["lumen"])) - lumen_fields()
    if unknown or unknown_lumen:
        raise ValueError(
            f"unknown switches: simwam {sorted(unknown)}, lumen {sorted(unknown_lumen)}"
        )
    simwam = {
        k: _text(v) for k, v in {**defaults["simwam"], **overlay["simwam"]}.items()
    }
    for key in known:
        env = environ.get(ENV_PREFIX + key.upper())
        if env is not None:
            simwam[key] = _text(env)
    lumen = {**defaults["lumen"], **overlay["lumen"]}
    flags = [k for k, v in lumen.items() if v]
    spec = environ.get("LUMEN_PATCH")
    if spec is not None:
        flags = [
            k.strip() for k in re.split(r"[,:]", spec) if k.strip().lower() not in _OFF
        ]
    return {"lumen": flags, "simwam": simwam}


def load(path=None, environ=None) -> dict:
    """Resolve the switches once per process (``OPT_CONFIG`` or the default file)."""
    environ = os.environ if environ is None else environ
    path = path or environ.get("OPT_CONFIG") or DEFAULT_CONFIG
    cached = _RESOLVED.get(str(path))
    if cached is not None:
        return cached
    defaults = _read(DEFAULT_CONFIG)
    overlay = {"lumen": {}, "simwam": {}}
    if Path(path).resolve() != DEFAULT_CONFIG:
        overlay = _read(path)
    out = resolve(defaults, overlay, environ)
    _RESOLVED[str(path)] = out
    logger.info(
        "SimWAM optimizations from %s: lumen=%s, simwam=%s",
        path,
        out["lumen"],
        out["simwam"],
    )
    return out


def text(key: str) -> str:
    """The resolved value of ``simwam.<key>`` as lower-case text (booleans as ``1`` / ``0``)."""
    return load()["simwam"][key]


def on(key: str) -> bool:
    return text(key) not in _OFF


def lumen_flags() -> str:
    """The Lumen flags to apply, as the comma-separated spec ``plugin.enable_lumen`` takes."""
    return ",".join(load()["lumen"])
