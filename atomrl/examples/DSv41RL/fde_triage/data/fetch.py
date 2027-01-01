# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Download the tickets the config lists from Jira Cloud: read-only, one folder per ticket.

    export JIRA_USER=... JIRA_TOKEN=...
    python3 fetch.py --config config.yaml --out tickets/

Each folder gets ``issue.json`` (the fields the config asks for) and ``changelog.json`` (the whole
change history). Only GET requests are sent, attachments are never downloaded, a ticket that is
already there is skipped, and the token is neither printed nor written.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from common import load_config, read_jsonl


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the login to another host."""

    def redirect_request(self, *args, **kwargs):
        return None


class Jira:
    def __init__(self, url, user, token, tries=4, wait=2.0):
        self.url = url.rstrip("/")
        self.tries, self.wait = tries, wait
        self.login = "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()
        self.opener = urllib.request.build_opener(NoRedirect)

    def get(self, path, **query):
        url = f"{self.url}{path}?{urllib.parse.urlencode(query)}"
        head = {"Authorization": self.login, "Accept": "application/json"}
        for n in range(self.tries):
            try:
                req = urllib.request.Request(url, headers=head, method="GET")
                with self.opener.open(req, timeout=60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or n + 1 == self.tries:
                    raise
                pause = e.headers.get("Retry-After") or ""
                time.sleep(float(pause) if pause.isdigit() else self.wait * 2**n)
            except (OSError, http.client.HTTPException):  # no answer, or half of one
                if n + 1 == self.tries:
                    raise
                time.sleep(self.wait * 2**n)

    def issue(self, key, fields):
        return self.get(f"/rest/api/3/issue/{key}", fields=fields, expand="names")

    def history(self, key):
        out, start, total = [], 0, 0
        while True:
            page = self.get(
                f"/rest/api/3/issue/{key}/changelog", startAt=start, maxResults=100
            )
            got = page.get("values") or []
            out += got
            start += len(got)
            total = max(total, page.get("total") or 0)
            if not got or page.get("isLast") or (total and start >= total):
                break
        if len(out) < total:
            raise ValueError(f"{len(out)} of {total} changes")
        return {"total": len(out), "values": out}


def save(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def fetch(jira, keys, out, fields, pause=0.5):
    """{"ok" | "skipped" | "failed": [key, ...]}"""
    done = {"ok": [], "skipped": [], "failed": []}
    for key in keys:
        d = Path(out) / key
        if (d / "issue.json").is_file() and (d / "changelog.json").is_file():
            done["skipped"].append(key)
            continue
        d.mkdir(parents=True, exist_ok=True)
        try:
            issue = jira.issue(key, fields)
            if not (issue.get("fields") or {}).get("created"):
                raise ValueError("no creation time in the answer")
            save(d / "issue.json", issue)
            save(d / "changelog.json", jira.history(key))
            done["ok"].append(key)
        except (OSError, ValueError, http.client.HTTPException) as e:
            done["failed"].append(key)
            print(f"failed {key}: {type(e).__name__} {getattr(e, 'code', '')}")
        time.sleep(pause)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="only the first N tickets")
    a = p.parse_args()
    os.umask(0o077)
    cfg = load_config(a.config)
    c = cfg["jira"]
    user, token = os.environ.get("JIRA_USER"), os.environ.get("JIRA_TOKEN")
    if not user or not token:
        p.error("set JIRA_USER and JIRA_TOKEN")
    jira = Jira(c["url"], user, token)
    keys = [r["key"] for r in read_jsonl(cfg["files"]["records"])][: a.limit]
    done = fetch(jira, keys, a.out, c.get("fields", "*all"), c.get("pause", 0.5))
    print({k: len(v) for k, v in done.items()})
    raise SystemExit(1 if done["failed"] else 0)


if __name__ == "__main__":
    main()
