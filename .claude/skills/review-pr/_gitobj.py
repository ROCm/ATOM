# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Git object reads shared by Step 1's forensics: maincallers, staletext, provenance.

They read objects (the PR head, main's tip, their merge), never a checkout: a worktree
is the reviewer's, and its state is not the PR's. Each reader reports a failure as
`NotRun` instead of an empty answer, so a missing object or an old git reaches the
artifact as `NOT RUN -- <cause>`, never as a clean verdict.

ATOM-only code, linted (pyproject.toml exempts the vendored triage.py, not this file).
"""

import re
import subprocess

# `git merge-tree --write-tree`, which builds the tree B5 reads, is git 2.38's.
MERGE_TREE_GIT = (2, 38)
OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


class NotRun(Exception):
    """A forensic step that could not run; the message is the cause it names."""


def git(root, *args):
    """(returncode, stdout, stderr) of `git -C root ...`; 127 when git cannot start."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
    except OSError as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def first_line(text, default="no output"):
    lines = [x for x in (text or "").strip().splitlines() if x.strip()]
    return lines[0].strip() if lines else default


def blob(root, rev, path):
    """The file `path` at `rev`, or None when it does not exist there."""
    rc, out, _ = git(root, "show", f"{rev}:{path}")
    return out if rc == 0 else None


def git_version():
    """(major, minor) of the git on PATH, or None when it cannot be read."""
    try:
        out = subprocess.run(
            ["git", "--version"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return None
    m = re.search(r"(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def require_merge_tree():
    """Raise NotRun unless this git can build a merged tree without a checkout."""
    have = git_version()
    if have is None or have < MERGE_TREE_GIT:
        shown = ".".join(map(str, have)) if have else "unknown"
        raise NotRun(
            f"git {shown} < 2.38: `git merge-tree --write-tree` is unavailable "
            "(preflight.sh checks this)"
        )


def require_commits(root, **shas):
    """Raise NotRun naming the first `role=sha` the local object store lacks."""
    for role, sha in shas.items():
        if not sha or not OID.fullmatch(sha):
            raise NotRun(f"{role} `{sha}` is not a commit sha")
        rc, _, err = git(root, "cat-file", "-e", f"{sha}^{{commit}}")
        if rc != 0:
            raise NotRun(
                f"{role} {sha[:12]} is not in the local object store at {root} "
                f"({first_line(err, 'cat-file failed')})"
            )


def merge_base(root, base, head):
    """The merge base of `base` and `head`; NotRun when there is none."""
    rc, out, err = git(root, "merge-base", base, head)
    if rc != 0 or not OID.fullmatch(out.strip()):
        raise NotRun(
            f"no merge base between main {base[:12]} and head {head[:12]} "
            f"({first_line(err, 'unrelated histories')})"
        )
    return out.strip()


def grep(root, *args):
    """stdout of `git grep`; no match is empty, any other failure is NotRun."""
    rc, out, err = git(root, "grep", *args)
    if rc not in (0, 1):
        raise NotRun(f"git grep failed: {first_line(err)}")
    return out


def diff_lines(diff_text):
    """path -> {"add": [(new_no, text)], "del": [(new_no_at_removal, text)],
    "del_old": [(old_no, text)], "hunks": [(new_start, new_end)]}.

    triage.parse() keeps the text only; these readers need line numbers on both
    sides. parse() is vendored, so it is not reshaped for them. Unlike parse(), a
    `--- x` / `+++ x` line inside a hunk is content (a removed `-- x` or an added
    `++ x`), not a file header: headers come only before a file's first `@@`. A
    deleted file's one hunk is `@@ -1,N +0,0 @@`: its new side starts at line 0,
    so whether a line is inside a hunk is its own flag, not `newno == 0`.
    """
    out, path, newno, oldno, in_hunk = {}, None, 0, 0, False
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            path, newno, oldno, in_hunk = m.group(2), 0, 0, False
            out[path] = {"add": [], "del": [], "del_old": [], "hunks": []}
            continue
        if path is None:
            continue
        if ln.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,(\d+))?", ln)
            oldno = int(m.group(1)) if m else 1
            newno = int(m.group(2)) if m else 1
            n = int(m.group(3)) if m and m.group(3) is not None else 1
            out[path]["hunks"].append((newno, newno + max(n, 1) - 1))
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if ln.startswith("+"):
            out[path]["add"].append((newno, ln[1:]))
            newno += 1
        elif ln.startswith("-"):
            out[path]["del"].append((newno, ln[1:]))
            out[path]["del_old"].append((oldno, ln[1:]))
            oldno += 1
        elif not ln.startswith("\\"):
            newno += 1
            oldno += 1
    return out


def not_run(step, exc):
    """The one artifact line a step that could not run writes."""
    if isinstance(exc, NotRun):
        return f"NOT RUN -- {step}: {exc}\n"
    return f"NOT RUN -- {step} crashed: {type(exc).__name__}: {exc}\n"
