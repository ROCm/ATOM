# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``--plugin-config`` / ``Config.extension_config``: configuration of the
loaded plugins that ATOM carries and never reads.

It is plain JSON data, so it pickles to every process with the Config. The
plugin normalizes it in ``plugin_config_parsed`` (before the Config exists).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atom.extensions import loader


def parse_config(value: str | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``--plugin-config``: inline JSON (starts with ``{`` or ``[``) or the path
    of a JSON file; it must hold an object. None or empty: no plugin config."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        data = dict(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text[0] not in "{[":
            path = Path(text)
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as error:
                raise ValueError(f"--plugin-config {path}: {error}") from error
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"--plugin-config is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - a bad flag value, not a bad type
            f"--plugin-config must be a JSON object, got {type(data).__name__}"
        )
    try:
        json.dumps(data, sort_keys=True)
    except TypeError as error:
        raise ValueError(f"plugin config is not plain JSON data: {error}") from error
    return data


def cache_key(config: Any) -> str | None:
    """The compile-cache factor of the plugins: a digest of the plugin config
    and of the plugins loaded in this process (name, version). None when there
    is neither, so the key of a process without plugins is what it always was."""
    data = getattr(config, "extension_config", None)
    plugins = loader.loaded_plugins()
    if not data and not plugins:
        return None
    payload = json.dumps(
        {"config": data or None, "plugins": plugins},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
