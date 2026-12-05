# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Git object reads shared by Step 1's forensics: maincallers, staletext, provenance.

They read objects (the PR head, main's tip, their merge), never a checkout: a worktree
is the reviewer's, and its state is not the PR's. Each reader reports a failure as
`NotRun` instead of an empty answer, so a missing object or an old git reaches the
artifact as `not-run`, never as a clean verdict.

Every git call goes through `git()`, which runs it on git's built-in defaults: no
system or user config, and every repository-level key that changes an output these
modules parse pinned on the command line. A runner's `diff.context` once made each
PR's diff differ from GitHub's; `grep.lineNumber` would shift every grep column. No
caller passes its own pins, so none can forget one. ATOM-only code, linted.
"""

import functools
import os
import re
import subprocess

# `git merge-tree --write-tree`, which builds the tree B5 reads, is git 2.38's.
MERGE_TREE_GIT = (2, 38)
OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Repository config cannot be switched off by the environment, so each key a repo or
# runner could set that changes what diff, grep or merge-tree print is pinned to its
# default here. User and system config are not read at all (`_env`).
CANONICAL_CONFIG = (
    "core.quotePath=true",
    "color.ui=false",
    "diff.algorithm=myers",
    "diff.context=3",
    "diff.indentHeuristic=true",
    "diff.interHunkContext=0",
    "diff.mnemonicPrefix=false",
    "diff.noprefix=false",
    "diff.orderFile=/dev/null",
    "diff.relative=false",
    "diff.renames=true",
    "diff.suppressBlankEmpty=false",
    "grep.column=false",
    "grep.extendedRegexp=false",
    "grep.fallbackToNoIndex=false",
    "grep.fullName=false",
    "grep.lineNumber=false",
    "grep.patternType=basic",
    "merge.conflictStyle=merge",
    "merge.directoryRenames=conflict",
    "merge.renames=true",
    "merge.renormalize=false",
)
# The review tooling: this skill and the agent's other skills. Not the product, so no
# forensic step reads it as a caller, a definition or text that went stale.
TOOLING = ".claude/"
# Environment variables that inject config or diff options past the files.
CONFIG_ENV = ("GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_DIFF_OPTS")


class NotRun(Exception):
    """A forensic step that could not run; the message is the cause it names."""


@functools.lru_cache(maxsize=1)
def _safe_directories():
    """The runner's own `safe.directory` entries. They live in exactly the user and
    system config `git()` does not read, and only there may they trust a repository,
    so they are carried over (and nothing else from those files)."""
    try:
        proc = subprocess.run(
            ["git", "config", "--get-all", "safe.directory"],
            capture_output=True,
            text=True,
            check=False,
            cwd=os.sep,
        )
    except OSError:
        return ()
    return tuple(x for x in proc.stdout.splitlines() if x)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(CONFIG_ENV)}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return env


def git_argv(root, *args):
    """The argv `git()` runs: git's defaults, the pins, then `-C root args`."""
    pins = [f"safe.directory={d}" for d in _safe_directories()]
    pins += CANONICAL_CONFIG
    return ["git", *(x for p in pins for x in ("-c", p)), "-C", str(root), *args]


def git(root, *args):
    """(returncode, stdout, stderr) of `git -C root ...` on canonical config; 127
    when git cannot start."""
    try:
        proc = subprocess.run(
            git_argv(root, *args),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            env=_env(),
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
            f"no merge base between {base[:12]} and head {head[:12]} "
            f"({first_line(err, 'unrelated histories')})"
        )
    return out.strip()


def pr_merge_base(root, pr_base, head):
    """The commit the PR's diff starts from: the merge base of the base commit GitHub
    diffs the PR against (pr_meta.json's baseRefOid) and its head. Not main's tip:
    once a head is in main's history, main's tip and the head meet at the head."""
    require_commits(root, baseRefOid=pr_base, head=head)
    return merge_base(root, pr_base, head)


def is_product_path(path):
    """Whether `path` is the repository's own code, docs or tests -- anything but the
    review tooling under TOOLING, which is never a caller, a definition, a builder
    or a stale line the forensics report."""
    return not path.startswith(TOOLING)


def grep(root, tree, *args, paths=(".",)):
    """stdout of `git grep <args> <tree> -- <paths>` over product paths only; no match
    is empty, any other failure is NotRun."""
    exclude = f":(exclude){TOOLING}"
    rc, out, err = git(root, "grep", *args, tree, "--", *paths, exclude)
    if rc not in (0, 1):
        raise NotRun(f"git grep failed: {first_line(err)}")
    return out


def not_run(step, exc):
    """The one status line a step that could not run writes."""
    if isinstance(exc, NotRun):
        return f"STATUS: not-run -- {step}: {exc}\n"
    return f"STATUS: not-run -- {step} crashed: {type(exc).__name__}: {exc}\n"
