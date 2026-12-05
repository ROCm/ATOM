# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a card reviewed (`triage.py provenance`) and the gate on it (`triage.py scope`).

`gh pr diff` is GitHub's merge-base..head diff, so fetch.sh never reviews a sub-range;
but nothing on a card used to say so, and a card for "the commits since my last scan"
read exactly like a card for the PR. fetch.sh writes provenance.txt; the card copies
its first line verbatim; the `scope` gate passes a card only when it can show:

  the diff reviewed (pr.diff) has the same content, file by file and hunk by hunk, as
  `git diff <merge-base> <head>` at the head pr_meta.json recorded, where the merge
  base is that of the head and pr_meta.json's baseRefOid -- the base commit GitHub
  diffs the PR against, recorded once at fetch. Not main's tip: for a PR merged by a
  merge commit, main's tip already contains the head and the two meet at the head.

The gate recomputes this from git; it does not trust the word `full` in provenance.txt.
It does NOT prove that every file was read (the Coverage line and the rule ledger
speak to that), and every input it reads sits in the agent-writable WORK: it stops a
sub-range scan, or a hand-edited scope word, from passing as a scan of the PR, not a
forger who rewrites pr_meta.json and pr.diff together. A card from before this
gate (no provenance.txt, no Scope line) fails it: re-run fetch.sh and review again;
there is no grandfathering, because "no provenance" is also what a sub-range looks
like.

The scope word is one of three. `full`: the recomputed diff matches. `partial`: it
does not (a sub-range, another diff). `unverified`: git could not recompute it -- no
baseRefOid, an object missing, no merge base; provenance.txt's third line,
`unverified: <reason>`, says which. The gate never passes `unverified`
(UNVERIFIED-SCOPE, or SCOPE-NOT-RECOMPUTED when the gate's own recomputation hits it):
"could not check" is not "checked", and the fix is to fetch what the reason names and
re-run fetch.sh, not to accept the card. ATOM-only code, linted.
"""

import hashlib
import json
import pathlib
import re
import sys

from _diff import parse_diff
from _gitobj import OID, NotRun, git, not_run, pr_merge_base

PROVENANCE = re.compile(
    r"^Scope: (\w+) -- PR #(\d+) at head ([0-9a-f]{12}), merge base "
    r"([0-9a-f]{12}|none): (\d+) files \+(\d+) -(\d+)$"
)
RECORD = re.compile(r"^pr\.diff sha256 ([0-9a-f]{64})$")
SCOPE_KINDS = (
    "NO-PROVENANCE",
    "MALFORMED-PROVENANCE",
    "PARTIAL-SCOPE",
    "UNVERIFIED-SCOPE",
    "HEAD-MISMATCH",
    "PR-MISMATCH",
    "DIFF-CHANGED",
    "DIFF-STAT-MISMATCH",
    "MISSING-SCOPE",
    "ALTERED-SCOPE",
    "SCOPE-NOT-RECOMPUTED",
)


def diff_stats(diff_text):
    """(files, added, deleted), the added and removed lines counted inside hunks."""
    files = parse_diff(diff_text).values()
    lines = [ln.kind for fd in files for ln in fd.lines]
    return len(files), lines.count("+"), lines.count("-")


def normalized(diff_text):
    """The diff's content, file by file in path order: the old and new paths, each
    hunk's ranges and lines, and whether it is binary. Index, mode and similarity
    lines and hunk-header context are left out: GitHub and local git abbreviate and
    label them differently."""
    files, out = parse_diff(diff_text), []
    for path in sorted(files):
        fd = files[path]
        out.append(f"{fd.old_path} -> {fd.path}" + (" binary" if fd.binary else ""))
        for h in fd.hunks:
            out.append(f"@@ -{h.old_start},{h.old_len} +{h.new_start},{h.new_len} @@")
            out += [ln.text if ln.kind == "\\" else ln.kind + ln.text for ln in h.lines]
    return "\n".join(out)


def digest(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def local_diff(root, mb, head):
    """`git diff <mb> <head>` as GitHub renders a PR: no external drivers or text
    conversion; git() supplies the rest (three lines of context, renames, myers)."""
    rc, out, _ = git(root, "diff", "--no-ext-diff", "--no-textconv", mb, head)
    return out if rc == 0 else None


def scope_of(diff_text, root, pr_base, head):
    """(scope, merge base or "none", why): `full` when the diff's content is the PR's
    diff at `head` -- from its merge base with `pr_base`, the commit GitHub diffs the
    PR against -- `partial` when it differs, `unverified` (why says what stopped it)
    when git cannot say."""
    try:
        mb = pr_merge_base(root, pr_base, head)
    except NotRun as exc:  # missing objects or no base: cannot be shown either way
        return "unverified", "none", str(exc)
    local = local_diff(root, mb, head)
    if local is None:
        return "unverified", mb, f"git diff {mb[:12]} {head[:12]} failed"
    same = digest(normalized(local)) == digest(normalized(diff_text))
    return ("full" if same else "partial"), mb, ""


def pr_base_of(meta):
    """The base commit GitHub diffs the PR against, as pr_meta.json recorded it."""
    return ((meta or {}).get("baseRefOid") or "").strip()


def provenance(diff_bytes, meta, root):
    """provenance.txt: the card's `Scope:` line, the record the gate checks, and,
    for `unverified`, the reason git could not say."""
    text = diff_bytes.decode("utf-8", errors="replace")
    head = (meta.get("headRefOid") or "").strip()
    scope, mb, why = scope_of(text, root, pr_base_of(meta), head)
    nf, na, nd = diff_stats(text)
    return (
        f"Scope: {scope} -- PR #{meta.get('number')} at head {head[:12]}, merge base "
        f"{mb[:12]}: {nf} files +{na} -{nd}\n"
        f"pr.diff sha256 {hashlib.sha256(diff_bytes).hexdigest()}\n"
        + (f"unverified: {why}\n" if why else "")
    )


def _read(path):
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _meta(wd):
    try:
        return json.loads(_read(wd / "pr_meta.json") or "")
    except ValueError:
        return {}


def _card_problems(card_text, line):
    got = [
        x.strip()
        for x in (card_text or "").splitlines()
        if x.strip().lower().startswith("scope:")
    ]
    if not got:
        return [
            (
                "MISSING-SCOPE: copy provenance.txt's `Scope:` line onto the card, "
                "verbatim, under the Coverage line"
            )
        ]
    if got[0] != line:
        return [
            (
                f"ALTERED-SCOPE: the card's `{got[0][:60]}` is not provenance.txt's "
                "line; copy it verbatim"
            )
        ]
    return []


def _recompute(wd, raw, head, mb12, root):
    """The gate's own check, from git: pr.diff is the full diff at the fetched head."""
    meta = _meta(wd)
    if not OID.fullmatch(head):
        return ["SCOPE-NOT-RECOMPUTED: the fetched head is not a sha"]
    text = raw.decode("utf-8", errors="replace")
    scope, mb, why = scope_of(text, root, pr_base_of(meta), head)
    if scope == "unverified":
        return [
            (
                f"SCOPE-NOT-RECOMPUTED: git at {root} cannot rebuild the PR's "
                f"diff at head {head[:12]} ({why})"
            )
        ]
    if scope != "full":
        return [
            (
                "PARTIAL-SCOPE: pr.diff is not the PR's merge-base..head diff at its "
                "head (recomputed from git) -- a sub-range or another diff cannot pass "
                "as a scan of the PR"
            )
        ]
    if mb[:12] != mb12:
        return [f"PARTIAL-SCOPE: the merge base is {mb[:12]}, the card says {mb12}"]
    return []


def audit_scope(card_text, work_dir, root=None):
    """Problems with what the card claims it reviewed; [] means it passes. Without
    `root` (the card gate) the diff is checked against the fetch-time record only;
    the `scope` gate passes the repo and recomputes the scope from git."""
    wd = pathlib.Path(work_dir)
    lines = (_read(wd / "provenance.txt") or "").strip().splitlines()
    if not lines:
        return [
            (
                "NO-PROVENANCE: provenance.txt is missing -- only fetch.sh's full-diff "
                "fetch writes it, so this card cannot claim a full scan"
            )
        ]
    m = PROVENANCE.match(lines[0])
    rec = RECORD.match(lines[1]) if len(lines) > 1 else None
    if not m or not rec:
        return [f"MALFORMED-PROVENANCE: {lines[0][:90]}"]
    scope, num, head12, mb12, nf, na, nd = m.groups()
    probs = []
    if scope == "unverified":
        why = next((x for x in lines[2:] if x.startswith("unverified: ")), "")
        probs.append(
            "UNVERIFIED-SCOPE: git could not show the diff reviewed is the PR's "
            f"merge-base..head diff ({why[12:] or 'no reason recorded'}) -- fetch "
            "the objects it names and re-run fetch.sh; it never passes as full"
        )
    elif scope != "full":
        probs.append(
            f"PARTIAL-SCOPE: scope is `{scope}`, not `full` -- the diff reviewed is "
            "not shown to be the PR's merge-base..head diff"
        )
    meta = _meta(wd)
    head = meta.get("headRefOid") or ""
    if not head.startswith(head12):
        probs.append(
            f"HEAD-MISMATCH: the card reviewed {head12}, the PR's head at fetch time "
            f"was {head[:12] or '<unknown>'}"
        )
    if str(meta.get("number") or "") != num:
        probs.append(
            f"PR-MISMATCH: provenance names PR #{num}, pr_meta.json "
            f"#{meta.get('number')}"
        )
    try:
        raw = (wd / "pr.diff").read_bytes()
    except OSError:
        raw = b""
    if hashlib.sha256(raw).hexdigest() != rec.group(1):
        probs.append("DIFF-CHANGED: pr.diff is not the diff fetch.sh recorded")
    elif diff_stats(raw.decode("utf-8", "replace")) != (int(nf), int(na), int(nd)):
        probs.append("DIFF-STAT-MISMATCH: pr.diff's file/line counts differ from Scope")
    probs += _card_problems(card_text, lines[0])
    if root is not None and not probs:
        probs += _recompute(wd, raw, head, mb12, root)
    return probs


def check_scope_line(card_text, work_dir=None):
    """The card gate's half, as (kind, text, why) problems. Runs only on a fetch.sh
    WORK (pr_meta.json present), so a card gate run by hand on a bare card is
    unaffected; the `scope` gate is the strict one."""
    if not work_dir or not (pathlib.Path(work_dir) / "pr_meta.json").is_file():
        return []
    return [
        (p.split(":", 1)[0], p[:70], p.split(":", 1)[-1].strip())
        for p in audit_scope(card_text, work_dir)
    ]


def cli(mode, args):
    """`provenance <diff> <pr_meta.json> <git-root>` (a failure is a
    `STATUS: not-run` line the scope gate then rejects: this one's for a failure it can
    name, fetch.sh forensic()'s for any other, which exits non-zero), or
    `scope <card.md> <work-dir> [git-root]` (exit 1 on any problem)."""
    if mode == "provenance":
        try:
            diff_path, meta_path, root = args[:3]
            meta = json.loads(pathlib.Path(meta_path).read_text(encoding="utf-8"))
            text = provenance(pathlib.Path(diff_path).read_bytes(), meta, root)
        except (NotRun, OSError, ValueError) as exc:
            text = not_run("provenance", exc)
        print(text, end="")
        return 0
    card = _read(pathlib.Path(args[0])) if args else None
    work = args[1] if len(args) > 1 else "."
    probs = audit_scope(card or "", work, args[2] if len(args) > 2 else None)
    for p in probs:
        print(p)
    if probs:
        print(
            f"SCOPE NOT SHOWN: {len(probs)} problem(s) -- this card cannot pass as a "
            "review of the PR's full diff at its head",
            file=sys.stderr,
        )
        return 1
    print(
        "SCOPE: full -- pr.diff is the PR's merge-base..head diff at the fetched head"
        + (" (recomputed from git)" if len(args) > 2 else "")
    )
    return 0
