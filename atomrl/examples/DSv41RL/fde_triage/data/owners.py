# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which team owned the fix of a ticket.

The answer comes from the fix record, not from the ticket: the teams that own the files the fix
changed; when the record names a repository but no file, the owners of that repository; when no
owner is known, or there is no fix record, the team of the area the bug was filed under.
"""

from __future__ import annotations

import fnmatch
import re


def covers(pattern, path):
    if re.search(r"[*?\[]", pattern):
        return fnmatch.fnmatchcase(path, pattern)
    return path == pattern.rstrip("/") or path.startswith(pattern.rstrip("/") + "/")


def owners_of(repo, path, teams):
    """Every team owning ``repo`` as a whole or ``path`` in it, in the order of the config."""
    repo, out = repo.lower(), []
    for t in teams:
        whole = repo in {r.lower() for r in t.get("repos") or []}
        claims = {k.lower(): v for k, v in (t.get("paths") or {}).items()}
        if whole or (path and any(covers(c, path) for c in claims.get(repo, []))):
            out.append(t["team"])
    return out


def answer(record, rules):
    """The accepted teams of one record, most of the time exactly one."""
    fixes = record.get("fixes") or []
    out = []
    for f in fixes:
        for path in f.get("files") or [None]:
            out += owners_of(f["repo"], path, rules["teams"])
    area = record["area"]
    out = list(dict.fromkeys(out)) or [(rules.get("areas") or {}).get(area, area)]
    out = [t for t in out if t not in (rules.get("never") or [])]
    repos = {f["repo"] for f in fixes}
    for r in rules.get("shared") or []:
        if set(r["repos"]) <= repos and out == r["when"]:
            out = list(r["then"])
    return out
