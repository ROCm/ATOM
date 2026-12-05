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

At a head given explicitly (ATOM_REVIEW_HEAD, an eval case's historical head)
GitHub's list is for the PR's current head, so only git and pr.diff are compared,
and the line says so.

The line also carries the round. A review by this skill is one whose body holds a
Scope line written here (`Scope: full -- PR #` or `Scope: delta -- PR #`): both
the runner and the interactive flow post the card with it, and the model never
types it. The bot login is not used: the interactive flow posts as a maintainer,
and the bot's own login has changed (_identity.KNOWN). The head a review read is
the commit GitHub recorded it against (`reviews[].commit.oid`; _publish.py posts
with commit_id = the reviewed head). The round is one more than the distinct
heads reviewed before this one. From round 2 the reviewer reads the delta since
the last reviewed head as `git range-diff <old merge base>..<old head> <merge
base>..<head>` (range_diff.txt), which also holds across a rebase; when the old
head is no longer fetchable the round is a full one, and the line says why.

`record` runs in fetch.sh and keeps pr.diff's sha256 and the round; `gate` runs
in Step 8, checks pr.diff is still those bytes, recomputes the lists and writes
the Scope line into card.md itself. It passes on `full` and `delta`. It proves
the reviewer was handed the whole diff at that head; it does not prove every hunk
was read, which is what Coverage and the ledger speak to.
"""

import hashlib
import json
import os
import pathlib
import subprocess
import sys

RECORD = "scope.json"
PR_FILES = "pr_files.jsonl"
RANGE_DIFF = "range_diff.txt"
# The prefixes only this module writes; a review body carrying one is this skill's.
WRITTEN = ("Scope: full -- PR #", "Scope: delta -- PR #")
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


def historical(meta):
    """The PR's current head when this review reads an earlier one, else ''."""
    now = meta.get("githubHeadRefOid") or ""
    return now if now and now != meta.get("headRefOid") else ""


def read_meta(work):
    """(pr_meta, GitHub's rows or None at a historical head)."""
    try:
        meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
        if historical(meta):
            return meta, None
        rows = (work / PR_FILES).read_text(encoding="utf-8").splitlines()
        github = [json.loads(r) for r in rows if r.strip()]
    except (OSError, ValueError) as exc:
        raise ScopeError(f"pr_meta.json or {PR_FILES} unreadable: {exc}") from exc
    if len(github) >= GITHUB_FILE_CAP:
        raise ScopeError(f"GitHub lists at most {GITHUB_FILE_CAP} files")
    return meta, github


def disagreements(ours, read, github):
    """Where pr.diff (`read`) or GitHub's rows (unless None) differ from git's."""
    bad = [
        f"{p}: pr.diff has {read.get(p)}" for p in ours if read.get(p) != ours[p][1:]
    ]
    bad += [f"{p}: only in pr.diff" for p in read if p not in ours]
    if github is None:
        return bad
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


def prior_heads(meta):
    """Distinct heads this skill reviewed and posted before, oldest first."""
    heads = []
    reviews = sorted(
        meta.get("reviews") or [], key=lambda r: r.get("submittedAt") or ""
    )
    for review in reviews:
        oid = (review.get("commit") or {}).get("oid") or ""
        lines = (review.get("body") or "").splitlines()
        if oid and oid not in heads and any(x.startswith(WRITTEN) for x in lines):
            heads.append(oid)
    return heads


def round_of(meta, root):
    """{"round", "old_head", "old_base", "new_base"}; the bases only for a delta."""
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    before = [h for h in prior_heads(meta) if h != head]
    info = {"round": len(before) + 1, "old_head": before[-1] if before else ""}
    if not before:
        return info
    try:
        info["old_base"] = git(root, "merge-base", base, before[-1]).decode().strip()
        info["new_base"] = git(root, "merge-base", base, head).decode().strip()
    except ScopeError:
        info["gone"] = True
    return info


def range_diff(root, info, head):
    """git range-diff of the last reviewed head against this one."""
    old = f"{info['old_base']}..{info['old_head']}"
    new = f"{info['new_base']}..{head}"
    return git(root, "range-diff", "--no-color", old, new)


def round_words(info, head):
    """("full"|"delta", the round's words for the Scope line)."""
    n, old = info["round"], info.get("old_head", "")
    if n == 1:
        return "full", "round 1, the whole diff"
    if info.get("gone"):
        return (
            "full",
            f"round {n}, the whole diff (last reviewed head {old[:12]} is gone)",
        )
    rd = (
        f"git range-diff {info['old_base'][:12]}..{old[:12]} "
        f"{info['new_base'][:12]}..{head[:12]}"
    )
    return "delta", f"round {n}, the delta {old[:12]}..{head[:12]} ({rd})"


def scope_line(meta, work, root, info):
    """(Scope line, passes) for this WORK and round."""
    pr = meta.get("number")
    try:
        head, mbase, files, bad = facts(work, root)
    except ScopeError as exc:
        return f"Scope: unverified -- PR #{pr}: {exc}", False
    adds = sum(f[1] for f in files.values())
    dels = sum(f[2] for f in files.values())
    now = historical(meta)
    at = f"head {head[:12]}"
    if now:
        at = (
            f"historical head {head[:12]} (git and pr.diff compared; GitHub's file "
            f"list is for {now[:12]})"
        )
    if bad:
        more = f" (+{len(bad) - 1} more)" if len(bad) > 1 else ""
        return f"Scope: partial -- PR #{pr} at {at}: {bad[0]}{more}", False
    kind, words = round_words(info, head)
    stat = f"{len(files)} files +{adds} -{dels}"
    line = (
        f"Scope: {kind} -- PR #{pr} {words}; at {at}, merge base {mbase[:12]}: {stat}"
    )
    return line, True


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def record(work, root):
    """fetch.sh: keep pr.diff's sha256 and the round beside the line it gives now,
    and write range_diff.txt for a delta round."""
    work = pathlib.Path(work)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    info = round_of(meta, root)
    if info["round"] > 1 and not info.get("gone"):
        try:
            (work / RANGE_DIFF).write_bytes(range_diff(root, info, meta["headRefOid"]))
        except ScopeError as exc:
            info["gone"] = True
            print(f"note: {exc}; this round reviews the whole diff", file=sys.stderr)
    line, _ = scope_line(meta, work, root, info)
    data = {"diff_sha256": sha256(work / "pr.diff"), "line": line, "round": info}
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
        kept = json.loads((work / RECORD).read_text(encoding="utf-8"))
        digest, info = kept["diff_sha256"], kept["round"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"SCOPE NOT SHOWN: fetch.sh left no {RECORD} ({exc})")
        return 1
    line, full = scope_line(meta, work, root, info)
    if sha256(work / "pr.diff") != digest:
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
