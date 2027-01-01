# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A saved ticket as it read when it was filed.

A ticket that is already solved gives the answer away: people rewrite the title, add the cause to
the description, attach a fixed image. ``filed_view`` takes the saved ticket and its change history
and returns what the reporter wrote when filing it, and in the first day:

- title, description, environment and reporter are rolled back through the change history;
- comments and attachment names are kept only when the reporter added them within 24 hours, and
  before the first sign of a fix (a commit or pull-request link, a fixed status, a resolution, a
  commit or merge time in a field, a firmware image handed over by someone else);
- links to commits and pull requests are blanked.
"""

from __future__ import annotations

import json
import re

from common import plain, seconds

WINDOW = 24 * 3600
LINK_GONE = "[link removed: T0]"
FIX_LINK = re.compile(
    r"\S*(?:/commits?/[0-9a-f]{7,40}|/(?:pull|pull-requests|merge_requests)/\d+)\S*",
    re.IGNORECASE,
)
FIXED = re.compile(
    r"resolved|closed|done|fixed|verified|implemented|complete", re.IGNORECASE
)
FIX_TIME = re.compile(
    r"(?=.*\b(?:commit|merge|fix|implement)\w*)(?=.*\b(?:time|date|datetime)\b)",
    re.IGNORECASE,
)
PLANNED = re.compile(
    r"target|to\s*be|plan|due|\bby\b|expected|\beta\b|request|required", re.IGNORECASE
)
IMAGE = re.compile(
    r"\.(?:pldm|hbin|fd|rom|img|ifwi|sbin)$"
    r"|^(?!.*(?:log|dump|trace|journal|crash)).*(?:^|[_\-.\s])(?:fw|firmware)(?=[_\-.\s])"
    r".*\.(?:tar|tgz|gz|zip|7z|bin)$",
    re.IGNORECASE,
)
TEXT_FIELDS = ("summary", "description", "environment")


def read_history(data):
    """The changes of a saved change history, oldest first."""
    pages = [data] if isinstance(data, dict) else data or []
    rows = []
    for page in pages:
        for h in page.get("values") or page.get("histories") or []:
            rows += [{**item, "at": h.get("created")} for item in h.get("items") or []]
    return sorted(rows, key=lambda c: (seconds(c["at"]) is None, seconds(c["at"]) or 0))


def field_of(change, names):
    """The issue field a change is about."""
    if change.get("fieldId"):
        return change["fieldId"]
    name = (change.get("field") or "").strip().lower()
    return next((k for k, v in names.items() if str(v).strip().lower() == name), name)


def roll_back(fields, changes, created, names):
    """Title, description, environment and reporter as they were at ``created``."""
    out = {k: fields.get(k) for k in (*TEXT_FIELDS, "reporter")}
    for c in reversed(changes):
        k = field_of(c, names)
        if k not in out or (seconds(c["at"]) or 0) <= created:
            continue
        old, text = c.get("from"), c.get("fromString")
        if old in (None, "") and text in (None, ""):
            out[k] = None
        elif k == "reporter":
            out[k] = {"accountId": old, "displayName": text}
        else:
            out[k] = text if text is not None else old
    return out


def ids(person, keys=("accountId", "name", "key", "emailAddress")):
    p = person if isinstance(person, dict) else {}
    return {str(p[k]) for k in keys if isinstance(p.get(k), str) and p[k]}


def names_a_fix_time(name):
    return bool(name and FIX_TIME.search(name)) and not PLANNED.search(name)


def table_times(x):
    """Times in the table columns whose header names a commit, merge or fix time."""
    if isinstance(x, list):
        return [t for v in x for t in table_times(v)]
    if not isinstance(x, dict):
        return []
    if x.get("type") != "table":
        return [t for v in x.values() for t in table_times(v)]
    out, columns = [], []
    for row in x.get("content") or []:
        cells = [c for c in row.get("content") or [] if isinstance(c, dict)]
        if cells and all(c.get("type") == "tableHeader" for c in cells):
            heads = [plain(c).strip() for c in cells]
            columns = [i for i, h in enumerate(heads) if names_a_fix_time(h)]
        else:
            times = [
                seconds(plain(cells[i]).strip()) for i in columns if i < len(cells)
            ]
            out += [t for t in times if t is not None]
    return out


def first_fix_sign(fields, changes, created, names):
    """When the ticket first shows that a fix exists, or None."""
    comments = (fields.get("comment") or {}).get("comments") or []
    links = [
        c.get("created")
        for c in comments
        if FIX_LINK.search(json.dumps(c.get("body"), ensure_ascii=False))
    ]
    links += [
        c["at"]
        for c in changes
        if FIX_LINK.search(f"{c.get('toString') or ''} {c.get('to') or ''}")
    ]
    links = [t for t in map(seconds, links) if t is not None and t >= created]
    times = list(links)
    for c in changes:
        name, new = (c.get("field") or "").lower(), c.get("toString") or ""
        if (
            name == "resolution"
            and (new or c.get("to"))
            or name == "status"
            and FIXED.search(new)
        ):
            times.append(seconds(c["at"]))
    times.append(seconds(fields.get("resolutiondate")))
    for k, v in fields.items():
        if isinstance(v, str) and names_a_fix_time(names.get(k)):
            times.append(seconds(v))
        elif isinstance(v, (dict, list)):
            times += table_times(v)
    if not links:
        me = ids(fields.get("reporter"), ("accountId", "name", "key"))
        for a in fields.get("attachment") or []:
            who = ids(a.get("author"), ("accountId", "name", "key"))
            t = seconds(a.get("created"))
            other = me and who and not who & me
            if other and t and t > created and IMAGE.search(a.get("filename") or ""):
                times.append(t)
    return min((t for t in times if t is not None and t >= created), default=None)


def filed_view(issue, history, comments=True):
    """{"title", "text", "created", "resolved", "project"} of a saved ticket."""
    f, names = issue["fields"], issue.get("names") or {}
    changes = read_history(history)
    created = seconds(f["created"])
    old = roll_back(f, changes, created, names)
    me = ids(old["reporter"] or f.get("reporter"))
    end = first_fix_sign(f, changes, created, names)

    def kept(x, *stamps):
        if not ids(x.get("author")) & me or seconds(x.get("created")) is None:
            return False
        times = [t for t in (seconds(x.get(s)) for s in stamps) if t is not None]
        return all(t <= created + WINDOW and (end is None or t < end) for t in times)

    def text(x):
        # link by link, before the pieces of a rich-text document are joined
        if isinstance(x, str):
            return FIX_LINK.sub(LINK_GONE, x)
        if isinstance(x, list):
            return [text(v) for v in x]
        return {k: text(v) for k, v in x.items()} if isinstance(x, dict) else x

    parts = [
        f"summary: {plain(text(old['summary']))}",
        plain(text(old["description"])),
    ]
    if old["environment"]:
        parts.append("environment: " + plain(text(old["environment"])))
    if comments:
        for c in (f.get("comment") or {}).get("comments") or []:
            if kept(c, "created", "updated"):
                parts.append("comment: " + plain(text(c.get("body"))))
    for a in f.get("attachment") or []:
        if a.get("filename") and kept(a, "created"):
            parts.append(f"attachment: {text(a['filename'])}")
    moves = [c for c in changes if (c.get("field") or "").lower() == "key"]
    first = (moves and moves[0].get("fromString")) or issue["key"]
    return {
        "title": plain(text(old["summary"])),
        "text": "\n".join(p for p in parts if p),
        "created": created,
        "resolved": seconds(f.get("resolutiondate")),
        "project": first.rsplit("-", 1)[0],
    }
