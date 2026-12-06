# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A PR as fetch.sh leaves it for triage.py, for the tests: a git repository whose head
changes each given file from "a" to the given text, its WORK with pr_meta.json (a
replay's: git and pr.diff compared, no GitHub list), pr.diff and base_head.txt,
_scope.record's scope.json, and triage.py's rules.txt and rules.json for it.

    python3 scoped_pr.py <dir> <path> <head text> [<path> <head text>...]

prints WORK (<dir>/work); <dir> must be empty or absent.
"""

import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys

SKILL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
import _scope

GIT = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], env=GIT, capture_output=True, check=True
    ).stdout


def scoped(top, files, title="t"):
    """WORK for a PR changing each of `files` (path -> head text) from "a\\n"."""
    top = pathlib.Path(top)
    root, work = top / "repo", top / "work"
    work.mkdir(parents=True)
    git(top, "init", "-q", str(root))
    for path in files:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("a\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD").decode().strip()
    for path, text in files.items():
        (root / path).write_text(text, encoding="utf-8")
    git(root, "commit", "-qam", "head")
    head = git(root, "rev-parse", "HEAD").decode().strip()
    meta = {"number": 7, "title": title, "baseRefOid": base, "headRefOid": head}
    meta["asOf"] = {"cutoff": "2026-12-01T00:00:00+00:00", "later_head": False}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(git(root, "diff", "-M", base, head))
    (work / "base_head.txt").write_text(base + "\n", encoding="utf-8")
    _scope.record(work, root)
    rules = subprocess.run(
        [
            sys.executable,
            str(SKILL / "triage.py"),
            "rules",
            str(work / "pr.diff"),
            title,
            str(work / "rules.json"),
            str(work / "scope.json"),
        ],
        capture_output=True,
        check=True,
    )
    (work / "rules.txt").write_bytes(rules.stdout)
    return work


if __name__ == "__main__":
    args = sys.argv[2:]
    if len(sys.argv) < 4 or len(args) % 2:
        sys.exit(__doc__)
    # _scope.record prints the Scope line; this prints WORK alone.
    with contextlib.redirect_stdout(io.StringIO()):
        work = scoped(sys.argv[1], dict(zip(args[::2], args[1::2])))
    print(work)
