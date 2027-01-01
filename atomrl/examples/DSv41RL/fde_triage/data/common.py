# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Small helpers shared by the ticket-data scripts: files, Jira times and rich text."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

TIME = re.compile(
    r"^(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d)(?:\.\d+)?\s*(Z|[+-]\d\d:?\d\d)?$"
)


def load_config(path):
    """The YAML config; relative file names in it are read from its own folder."""
    import yaml

    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["files"] = {
        k: path.parent / v for k, v in (cfg.get("files") or {}).items() if v
    }
    return cfg


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seconds(value):
    """A Jira time as whole seconds since the epoch (UTC when it names no zone), or None."""
    m = TIME.match(value.strip()) if isinstance(value, str) else None
    if not m:
        return None
    zone = (m[3] or "Z").replace("Z", "+0000").replace(":", "")
    text = f"{m[1]} {m[2]} {zone}"
    return dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S %z").timestamp()


def plain(value):
    """Every string inside a Jira rich-text document, one per line."""
    out = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k in ("type", "attrs", "marks") and not isinstance(v, (dict, list)):
                    continue
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(value)
    return "\n".join(out)


def one_line(text):
    return " ".join(text.split())
