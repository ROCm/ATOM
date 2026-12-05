# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The card's Scope line: was the diff the reviewer read the PR's whole diff?

Three lists of the PR's files, each from a structured source, must agree, path by
path, on (status, additions, deletions):

- GitHub's `pulls/N/files`, fetched by fetch.sh into pr_files.jsonl;
- `git diff --numstat -z` and `--name-status -z` from the merge base of
  pr_meta.json's baseRefOid and headRefOid to that head;
- `git apply --numstat -z` of pr.diff, the text the reviewer read.

`record` runs in fetch.sh and keeps pr.diff's sha256; `gate` runs in Step 8,
checks pr.diff is still those bytes, recomputes the three lists and writes the
Scope line into card.md itself, so the model never types it. It passes only on
`full`. It proves the reviewer was handed the whole diff at that head; it does
not prove every hunk was read, which is what Coverage and the ledger speak to.
"""

import hashlib
import json
import os
import pathlib
import subprocess
import sys

RECORD = "scope.json"
PR_FILES = "pr_files.jsonl"
# pulls/N/files lists at most this many files; a PR that reaches it is unverified.
GITHUB_FILE_CAP = 3000
# git's status letter -> GitHub's statuses for the same change.
GITHUB_STATUS = {
    "A": ("added",),
    "D": ("removed",),
    "M": ("modified", "changed"),
    "T": ("changed",),
    "R": ("renamed",),
    "C": ("copied",),
}


class ScopeError(Exception):
    """A fact could not be fetched; the message names which."""


def git(root, *args, stdin=None):
    """stdout of git in `root`, with no system or global config and no inherited
    GIT_* variable, so the caller's environment cannot change what it prints."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        input=stdin,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ScopeError(f"git {args[0]} failed: {err[0] if err else proc.returncode}")
    return proc.stdout


def fields(raw):
    """The NUL-separated fields of a `-z` output."""
    out = raw.decode("utf-8", "surrogateescape").split("\0")
    return out[:-1] if out and out[-1] == "" else out


def numstat(raw):
    """{path: (additions, deletions)} from `--numstat -z`; a rename's entry has an
    empty path followed by its source and destination fields. Binary counts are 0,
    as GitHub reports them."""
    out, f, i = {}, fields(raw), 0
    while i < len(f):
        add, dele, path = f[i].split("\t", 2)
        if not path:
            path, i = f[i + 2], i + 2
        out[path] = (0 if add == "-" else int(add), 0 if dele == "-" else int(dele))
        i += 1
    return out


def name_status(raw):
    """{path: status letter} from `--name-status -z`."""
    out, f, i = {}, fields(raw), 0
    while i < len(f):
        two = f[i][0] in "RC"
        out[f[i + 2] if two else f[i + 1]] = f[i][0]
        i += 3 if two else 2
    return out


def read_meta(work):
    try:
        meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
        rows = (work / PR_FILES).read_text(encoding="utf-8").splitlines()
        github = [json.loads(r) for r in rows if r.strip()]
    except (OSError, ValueError) as exc:
        raise ScopeError(f"pr_meta.json or {PR_FILES} unreadable: {exc}") from exc
    if len(github) >= GITHUB_FILE_CAP:
        raise ScopeError(f"GitHub lists at most {GITHUB_FILE_CAP} files")
    return meta, github


def disagreements(ours, read, github):
    """Where pr.diff (`read`) or GitHub's rows differ from git's `ours`."""
    bad = [
        f"{p}: pr.diff has {read.get(p)}" for p in ours if read.get(p) != ours[p][1:]
    ]
    bad += [f"{p}: only in pr.diff" for p in read if p not in ours]
    for row in github:
        path = row.get("filename")
        want = ours.get(path, (None, None, None))
        seen = (row.get("status"), row.get("additions"), row.get("deletions"))
        same_status = seen[0] in GITHUB_STATUS.get(want[0], ())
        if not same_status or seen[1:] != want[1:]:
            bad.append(f"{path}: GitHub has {seen}, git has {want}")
    named = {row.get("filename") for row in github}
    bad.extend(f"{p}: not in GitHub's file list" for p in ours if p not in named)
    return bad


def facts(work, root):
    """(head, merge base, {path: (status, additions, deletions)}, disagreements)."""
    work = pathlib.Path(work)
    meta, github = read_meta(work)
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    if not head or not base:
        raise ScopeError("pr_meta.json carries no headRefOid or baseRefOid")
    mbase = git(root, "merge-base", base, head).decode().strip()
    opts = ("--no-ext-diff", "--no-textconv", "--diff-algorithm=myers", "-M", "-z")
    counts = numstat(git(root, "diff", "--numstat", *opts, mbase, head))
    status = name_status(git(root, "diff", "--name-status", *opts, mbase, head))
    diff = (work / "pr.diff").read_bytes()
    read = numstat(git(root, "apply", "--numstat", "-z", "-", stdin=diff))
    ours = {p: (status.get(p), *counts[p]) for p in counts}
    return head, mbase, ours, disagreements(ours, read, github)


def scope_line(meta, work, root):
    """(Scope line, passes) for this WORK."""
    pr = meta.get("number")
    try:
        head, mbase, files, bad = facts(work, root)
    except ScopeError as exc:
        return f"Scope: unverified -- PR #{pr}: {exc}", False
    adds = sum(f[1] for f in files.values())
    dels = sum(f[2] for f in files.values())
    at = f"PR #{pr} at head {head[:12]}"
    if bad:
        more = f" (+{len(bad) - 1} more)" if len(bad) > 1 else ""
        return f"Scope: partial -- {at}: {bad[0]}{more}", False
    stat = f"{len(files)} files +{adds} -{dels}"
    return f"Scope: full -- {at}, merge base {mbase[:12]}: {stat}", True


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def record(work, root):
    """fetch.sh: keep pr.diff's sha256 beside the line it gives now."""
    work = pathlib.Path(work)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    line, _ = scope_line(meta, work, root)
    data = {"diff_sha256": sha256(work / "pr.diff"), "line": line}
    (work / RECORD).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(line)
    return 0


def stamp(card, line):
    """Put `line` under the card's Coverage (else Review) line, replacing any
    Scope line already there."""
    text = card.read_text(encoding="utf-8")
    lines = [x for x in text.splitlines() if not x.startswith("Scope:")]
    at = [i + 1 for i, x in enumerate(lines) if x.startswith(("Coverage:", "Review:"))]
    lines.insert(at[-1] if at else len(lines), line)
    card.write_text("\n".join(lines) + "\n", encoding="utf-8")


def gate(card, work, root):
    """Step 8: 0 only when pr.diff is the recorded bytes and the scope is full."""
    work, card = pathlib.Path(work), pathlib.Path(card)
    try:
        meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
        kept = json.loads((work / RECORD).read_text(encoding="utf-8"))["diff_sha256"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"SCOPE NOT SHOWN: fetch.sh left no {RECORD} ({exc})")
        return 1
    line, full = scope_line(meta, work, root)
    if sha256(work / "pr.diff") != kept:
        full = False
        line = f"Scope: unverified -- PR #{meta.get('number')}: pr.diff changed"
    if card.is_file():
        stamp(card, line)
    print(line)
    return 0 if full else 1


def main(argv):
    """record <work> <root> | gate <card.md> <work> <root>."""
    if len(argv) == 3 and argv[0] == "record":
        return record(argv[1], argv[2])
    if len(argv) == 4 and argv[0] == "gate":
        return gate(argv[1], argv[2], argv[3])
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
