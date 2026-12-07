# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The card's Scope line and the round: was the diff the reviewer read the PR's whole
diff, and what did earlier rounds leave open?

Three lists of the PR's files, each from a structured source, must agree, path by
path, on (status, additions, deletions):

- GitHub's `pulls/N/files`, fetched by fetch.sh into pr_files.jsonl;
- one `git diff-tree -r --raw --numstat -z` from the merge base of pr_meta.json's baseRefOid
  and headRefOid to that head (status and counts from one rename detection);
- `git apply --numstat -z` of pr.diff, the text the reviewer read.

Each reads .gitattributes from the merge base (attr_source, git_at), never the checkout.

At a head given explicitly (ATOM_REVIEW_HEAD, an eval case's historical head:
pr_meta.json carries `asOf`) GitHub's list would be the PR's current head's, so fetch.sh
does not fetch it; only git and pr.diff are compared, and the line says so, and that
the list is for a later head only when the PR's head has moved since (`later_head`).

The round comes from the reviews fetch.sh saved from GraphQL (its raw pages, mapped to
reviews.jsonl by rows_from_graphql; a missing or malformed list stops the run), and only
from the reviews of the login _publish.py posts under (_identity.is_bot: ATOM_BOT_LOGIN,
compared as GitHub compares logins). No other account's review counts, a maintainer's
or one KNOWN lists included: a block anyone else writes is text, and the round and
the findings it carries are the bot's alone. A review counts on a head other than this
one (GitHub's `commit_id`), with its hidden block (_panel.carried) for this PR at that
head, in a body nobody edited after it was submitted (`unedited`). A user with write
access can edit the bot's review, and GitHub keeps the bot as its author: the edited
body is that user's text, so its block is no block. The bot never edits a review it
submitted, so any edit is someone else's. Such a review, when it is the newest, resets
the round like any review without a valid block, and its round does not count: the
number is the edited text's, and a reset carries nothing, so no id a new finding takes
can meet one it carries. The round is one more than the `round` of the newest valid
block -- the bot's own
state, so a head the PR returns to gets a new round, and a new finding's id
(`r<round>.<finder>.<line>`) is never one a carried finding holds. From round 2
the reviewer reads `git range-diff <old merge base>..<old head> <merge base>..<head>`
(range_diff.txt), from that block's head, which holds across a rebase, and a finding
outside the files that delta touches must be marked `missed` (_panel.py). The open
findings of the last round are that block's; they go to prior.jsonl. When the newest
review by that login carries no valid block, the round reviews the whole diff and
carries nothing over, never an older review's list; when the last reviewed head is no
longer fetchable, it reviews the whole diff. The Scope line says which.

The PR's files are git's: `--raw --numstat -z` names every path as
git stores it, a space or a non-ASCII byte included. scope.json carries that list
(`files`: path -> status, additions, deletions, whether git reads it as binary, the
`review-depth` attribute at the merge base of each of its paths -- the file's and a
rename's source -- and `from`, the merge base's path a rename was made from), and it
is the run's one list of the
PR's files: triage.py gives each of them its tier and reads its lines and blobs from
git (entry, blob), fetch.sh's head_images writes their head blobs (head-images), and _panel.py
takes a finding's file scope from it. facts() reads pr.diff through `git apply --numstat
-z`, to compare it with git's lists; triage.py never opens it (triage_test.py).

Already reviewed: the bot's newest submitted review is on this head (`reviewed`). One
rule, decided here before any agent runs (scope.json `reviewed`: run_one.sh stops) and
asked again by _publish.py before it posts, over the reviews it reads then. Why the
newest, not any review on this head: a review is the bot's state as of its round. A
PR that returns to a head reviewed before (H1, then H2, then H1 again) carries the
findings round 2 left open at H2, which no review on H1 disposed of, so H1 is reviewed
again as round 3 and that review is posted. A request at a head whose newest review is
already the bot's has nothing new to say, and runs nothing. A replay at a historical
head (`asOf`) posts nothing and re-reviews on purpose: it is never already reviewed.

`record` runs in fetch.sh, before any agent: it writes scope.json with the Scope line
and whether it is whole (`full` or `delta`), which _panel.py's gate copies into the
verdict and refuses to post without. It proves the reviewer was handed the whole diff
at that head; it does not prove every hunk was read.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _identity
import _panel

RECORD = "scope.json"
PR_FILES = "pr_files.jsonl"
REVIEWS = "reviews.jsonl"
REVIEWS_RAW = "reviews_graphql.json"
RANGE_DIFF = "range_diff.txt"
# The git attribute a repository's .gitattributes sets to `data` on its files whose
# content is data or configuration (a table, a JSON config, an image, a licence): depth
# reads such a file as no code (_atom_triage.deep_reasons).
REVIEW_DEPTH = "review-depth"
# A symbolic link's mode in a git tree.
SYMLINK = "120000"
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
    """stdout of git in `root` (_panel.git: no system or global config, no GIT_*)."""
    try:
        return _panel.git(root, *args, stdin=stdin)
    except _panel.GitError as exc:
        raise ScopeError(str(exc)) from exc


def attr_source(root, meta):
    """The run's one attribute source: the merge base of pr_meta.json's baseRefOid and
    headRefOid. Every git call whose answer .gitattributes can change -- a diff (binary,
    renames), a merge (merge drivers), an apply, check-attr -- reads them from this
    commit's tree through git_at (Python) or git_attr (_fetch_lib.sh, which asks this
    function), never from the checkout's, which holds whichever commit is checked out:
    a PR's own `*.cpp -diff` or `merge=union` there would change the answer."""
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    if not head or not base:
        raise ScopeError("pr_meta.json carries no headRefOid or baseRefOid")
    return git(root, "merge-base", base, head).decode().strip()


# The clone's config keys that change the bytes of git_at's output (a diff's paths, its
# blob ids, its context lines), each pinned to git's default on every call, so the
# clone's own config -- which _panel.git keeps -- cannot change them: core.quotePath
# (a non-ASCII path quoted as octal escapes), core.abbrev (the length git computes for
# the repository's size), diff.suppressBlankEmpty (a blank context line keeps its space).
PINNED_CONFIG = (
    "-c",
    "core.quotePath=true",
    "-c",
    "core.abbrev=auto",
    "-c",
    "diff.suppressBlankEmpty=false",
)


def git_at(root, source, *args, stdin=None):
    """stdout of git in `root` with the .gitattributes of commit `source` (attr_source),
    under PINNED_CONFIG."""
    return git(root, f"--attr-source={source}", *PINNED_CONFIG, *args, stdin=stdin)


# The diff the reviewer reads (pr.diff) and the one facts() counts: both git's plumbing,
# `git diff-tree -r` (diff_tree), with the same options. _panel.git drops the system and
# global config but not the clone's own. Of the clone's diff.* and color.* keys the
# plumbing reads none of these: diff.context, diff.interHunkContext, color.diff,
# color.ui, diff.noprefix, diff.mnemonicPrefix, diff.relative, diff.renames,
# diff.algorithm, diff.external, diff.submodule; the core.* keys it reads that change
# its bytes are PINNED_CONFIG's. _scope_test.py's HOSTILE_CONFIG sets each of these
# keys, PINNED_CONFIG's included, to a value not its default, in the clone and in the
# global file, and pr.diff and the lists stay the same bytes. What the plumbing does
# read, each option below overrides: a driver's command or textconv (diff.<driver>.*,
# through .gitattributes) and diff.ignoreSubmodules; and the rest fix what is asked of it
# whatever its defaults: renames detected, myers, a/ and b/ prefixes, the whole tree, a
# submodule as its commit ids.
DIFF_OPTS = (
    "--no-ext-diff",
    "--no-textconv",
    "--diff-algorithm=myers",
    "-M",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--no-relative",
    "--ignore-submodules=none",
    "--submodule=short",
)


def diff_tree(root, source, *args):
    """stdout of `git diff-tree -r <args>`, at the attributes of `source` (git_at)."""
    return git_at(root, source, "diff-tree", "-r", *args)


def pr_diff(root, meta):
    """git's diff from the merge base to pr_meta.json's head, with every binary change
    in it (`--binary`): pr.diff, a live review's and a replay's (fetch.sh
    merge_base_diff)."""
    source = attr_source(root, meta)
    return diff_tree(
        root, source, "-p", *DIFF_OPTS, "--binary", source, meta["headRefOid"]
    )


def fields(raw):
    """The NUL-separated fields of a `-z` output."""
    out = raw.decode("utf-8", "surrogateescape").split("\0")
    return out[:-1] if out and out[-1] == "" else out


def numstat_fields(f):
    """{path: (additions, deletions, binary)} from the fields of `--numstat -z`; a
    rename's entry has an empty path followed by its source and destination fields. A
    file git counts no lines of (`-`) is binary, its counts 0, as GitHub reports them.
    A path with several records is one change: `git apply` reads a type change (a file
    made a link or a submodule, a link made a file) as the deletion and the addition of
    one path, so its records are summed, binary if any of them is.
    """
    out, i = {}, 0
    while i < len(f):
        add, dele, path = f[i].split("\t", 2)
        if not path:
            path, i = f[i + 2], i + 2
        binary = add == "-"
        was_add, was_del, was_binary = out.get(path, (0, 0, False))
        out[path] = (
            was_add + (0 if binary else int(add)),
            was_del + (0 if binary else int(dele)),
            was_binary or binary,
        )
        i += 1
    return out


def numstat(raw):
    """numstat_fields of a `--numstat -z` output (git apply's)."""
    return numstat_fields(fields(raw))


def changes(raw):
    """{path: (status letter, additions, deletions, binary, source)} from ONE `git diff-tree
    --raw --numstat -z`: its raw records first (`:<modes> <oids> <status>`, then the
    path, or a rename's or copy's source and destination), then its numstat records, so
    a path's status and counts come from one rename detection. `source` is the path a
    rename or copy was made from (the record's first path), None for any other change.
    A path in one part and not the other, or in two raw records, is ScopeError."""
    f, i, status = fields(raw), 0, {}
    while i < len(f) and f[i].startswith(":"):
        letter = f[i].split(" ")[4][0]
        path, source, step = (
            (f[i + 2], f[i + 1], 3) if letter in "RC" else (f[i + 1], None, 2)
        )
        if path in status:
            raise ScopeError(f"git diff-tree --raw named {path!r} twice")
        status[path], i = (letter, source), i + step
    counts = numstat_fields(f[i:])
    if set(counts) != set(status):
        raise ScopeError(
            "git diff-tree --raw --numstat named different paths in its parts"
        )
    return {p: (status[p][0], *counts[p], status[p][1]) for p in counts}


def depth_attrs(root, rev, paths):
    """{path: its REVIEW_DEPTH attribute} as `git check-attr -z` reads it from the
    .gitattributes files of the tree of `rev` (git_at; `unspecified` where none sets
    it): the repository declares which of its files are data, not this skill."""
    if not paths:
        return {}
    raw = git_at(root, rev, "check-attr", "-z", REVIEW_DEPTH, "--", *paths)
    f = fields(raw)
    if len(f) % 3:
        raise ScopeError(f"git check-attr printed {len(f)} fields, not path triples")
    return {f[i]: f[i + 2] for i in range(0, len(f), 3)}


def _paths_of(found):
    """Every path changes()' {path: (..., source)} names: each path, and each source."""
    return {q for p, change in found.items() for q in (p, change[-1]) if q is not None}


def entry(root, rev, path):
    """(mode, type, oid) of `path` in the tree of `rev` (git ls-tree, the path literal),
    or None when the tree holds nothing there."""
    rows = fields(git(root, "ls-tree", "-z", rev, "--", f":(literal){path}"))
    if len(rows) != 1:
        return None
    meta, _name = rows[0].split("\t", 1)
    mode, kind, oid = meta.split(" ")
    return mode, kind, oid


def blob(root, rev, path):
    """The bytes of the regular file `path` at `rev`, or None when there is none there (a
    directory, a symbolic link and a submodule are none)."""
    found = entry(root, rev, path)
    if found is None or found[1] != "blob" or found[0] == SYMLINK:
        return None
    return git(root, "cat-file", "blob", found[2])


def base_path(path, change):
    """Where the merge base holds what scope.json's `change` to `path` changed: the path
    a rename or copy was made from (`from`), else `path` itself."""
    return path if change["from"] is None else change["from"]


def historical(meta):
    """Whether this review reads the PR at an earlier head (_asof.py's `asOf`)."""
    return bool(meta.get("asOf"))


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
        f"{p}: pr.diff has {read.get(p)}" for p in ours if read.get(p) != ours[p][1:4]
    ]
    bad += [f"{p}: only in pr.diff" for p in read if p not in ours]
    if github is None:
        return bad
    for row in github:
        path = row.get("filename")
        want = ours.get(path, (None, None, None))[:3]
        seen = (row.get("status"), row.get("additions"), row.get("deletions"))
        same_status = seen[0] in GITHUB_STATUS.get(want[0], ())
        if not same_status or seen[1:] != want[1:]:
            bad.append(f"{path}: GitHub has {seen}, git has {want}")
    named = {row.get("filename") for row in github}
    bad.extend(f"{p}: not in GitHub's file list" for p in ours if p not in named)
    return bad


def facts(work, root):
    """(head, merge base, {path: (status, additions, deletions, binary, source)},
    disagreements)."""
    work = pathlib.Path(work)
    meta, github = read_meta(work)
    mbase, head = attr_source(root, meta), meta["headRefOid"]
    raw = diff_tree(root, mbase, "--raw", "--numstat", "-z", *DIFF_OPTS, mbase, head)
    ours = changes(raw)
    diff = (work / "pr.diff").read_bytes()
    read = numstat(git_at(root, mbase, "apply", "--numstat", "-z", "-", stdin=diff))
    return head, mbase, ours, disagreements(ours, read, github)


def login_of(user):
    """The login of a review's `user`: reviews.jsonl keeps it as a string, the REST
    API's own rows as an object."""
    return user.get("login") if isinstance(user, dict) else user


def reviewed(head, rows):
    """Whether `head` is already reviewed: the newest submitted review by the bot's
    login (_identity.is_bot) among the review `rows` (reviews.jsonl, or _publish.py's
    REST rows) is on it. An edit changes neither its author nor its head."""
    mine = [
        r
        for r in rows
        if isinstance(r, dict) and _identity.is_bot(login_of(r.get("user")))
        # submitted: a pending review has no submitted_at
        and isinstance(r.get("submitted_at"), str)
    ]
    if not mine:
        return False
    newest = max(mine, key=lambda r: r["submitted_at"])
    return bool(head) and newest.get("commit_id") == head


def reviews(work):
    """The PR's reviews (reviews.jsonl, rows_from_graphql's), oldest first. A file that
    is missing or holds a line that is no JSON object is no list of reviews: ScopeError,
    never an empty list, which would read as a PR nobody reviewed."""
    path = pathlib.Path(work) / REVIEWS
    try:
        text = path.read_text(encoding="utf-8")
        rows = [json.loads(r) for r in text.splitlines() if r.strip()]
    except (OSError, ValueError) as exc:
        raise ScopeError(f"{REVIEWS} unreadable: {exc}") from exc
    if not all(isinstance(r, dict) for r in rows):
        raise ScopeError(f"{REVIEWS} holds a line that is no review")
    return sorted(rows, key=lambda r: r.get("submitted_at") or "")


def _login(actor):
    """GraphQL's actor object's login; None for none (a deleted account: GitHub's ghost)."""
    return actor.get("login") if isinstance(actor, dict) else None


def rows_from_graphql(raw):
    """reviews.jsonl's rows from `gh api graphql --paginate --slurp`'s output (bytes or
    text: one JSON array of every page's response). Every page must hold the PR's
    reviews connection, and the last must say there is no next page; else ScopeError.
    A review's author and editor are their logins (None for none), its commit its oid;
    lastEditedAt and editor are kept as GraphQL says them (`unedited`).
    """
    try:
        slurped = json.loads(raw)
        if not isinstance(slurped, list):
            raise ScopeError(f"{REVIEWS_RAW}: not gh's --slurp array of pages")
        pages = [p["data"]["repository"]["pullRequest"]["reviews"] for p in slurped]
        if not pages or pages[-1]["pageInfo"]["hasNextPage"] is not False:
            raise ScopeError(f"{REVIEWS_RAW}: the pages end before the last one")
        return [
            {
                "node_id": node["id"],
                "user": _login(node["author"]),
                "commit_id": (node["commit"] or {}).get("oid"),
                "submitted_at": node["submittedAt"],
                "state": node["state"],
                "body": node["body"],
                "last_edited_at": node["lastEditedAt"],
                "editor": _login(node["editor"]),
            }
            for page in pages
            for node in page["nodes"]
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ScopeError(f"{REVIEWS_RAW}: not GraphQL's review pages: {exc!r}") from exc


def save_reviews(work):
    """fetch.sh: reviews.jsonl from the raw GraphQL pages it saved (rows_from_graphql)."""
    work = pathlib.Path(work)
    try:
        rows = rows_from_graphql((work / REVIEWS_RAW).read_bytes())
    except OSError as exc:
        raise ScopeError(f"{REVIEWS_RAW} unreadable: {exc}") from exc
    _panel.write_jsonl(work / REVIEWS, rows)
    return 0


def unedited(review):
    """Whether GitHub says the review's body is the text it was submitted with: no
    `last_edited_at` and no `editor` (GraphQL's lastEditedAt and editor, both read by
    fetch.sh). The author stays the bot's when a write-access user edits a review, so
    only this says the body is still the bot's. A row without either field is not
    known to be unedited."""
    return (
        "last_edited_at" in review
        and review["last_edited_at"] is None
        and "editor" in review
        and review["editor"] is None
    )


def block(review, meta):
    """The hidden block of one review, when it is this skill's for this PR at the head
    the review was posted on, with a round (1 on) and a list of open findings, in a
    body nobody edited after it was submitted (`unedited`); else None."""
    if not unedited(review):
        return None
    data = _panel.carried(review.get("body"))
    if not data or data.get("pr") != meta.get("number"):
        return None
    if data.get("head") != review.get("commit_id"):
        return None
    if type(data.get("round")) is not int or data["round"] < 1:
        return None
    return data if isinstance(data.get("open"), list) else None


def mine(meta, rows):
    """[(review, block or None)], oldest first, on a head other than this one: every
    review by the login _publish.py posts under (_identity.is_bot), and no other."""
    head = meta.get("headRefOid") or ""
    out = []
    for review in rows:
        oid = review.get("commit_id")
        if not isinstance(oid, str) or not oid or oid == head:
            continue
        if _identity.is_bot(login_of(review.get("user"))):
            out.append((review, block(review, meta)))
    return out


def round_of(meta, rows, root):
    """{"round", "old_head", "old_base", "new_base"} (the bases only for a delta): the
    round after the newest valid block's, from that block's head; with "reset" when the
    newest of this skill's reviews carries no valid block: that round is full and
    carries nothing over, whatever older reviews carried."""
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    posted = mine(meta, rows)
    blocks = [(review, data) for review, data in posted if data]
    last = blocks[-1] if blocks else None
    info = {
        "round": last[1]["round"] + 1 if last else 1,
        "old_head": last[0]["commit_id"] if last else "",
    }
    if posted and posted[-1][1] is None:
        newest = posted[-1][0]
        why = "carries no" if unedited(newest) else "was edited, so it carries no"
        info["reset"] = (
            f"the last review by {_identity.login()}, at {newest['commit_id'][:12]}, "
            f"{why} valid review-pr block, so no open finding is carried over"
        )
        return info
    if not last:
        return info
    try:
        info["old_base"] = (
            git(root, "merge-base", base, info["old_head"]).decode().strip()
        )
        info["new_base"] = git(root, "merge-base", base, head).decode().strip()
    except ScopeError:
        info["gone"] = True
    return info


def prior_open(meta, rows):
    """The open findings the newest of this skill's reviews carried, each with an id;
    [] when that review carries no valid block (never an older review's list)."""
    posted = mine(meta, rows)
    newest = posted[-1][1] if posted else None
    return [
        f
        for f in (newest or {}).get("open", [])
        if isinstance(f, dict) and _panel.text(f.get("id"))
    ]


def names(root, source, old, new):
    """The paths git's plumbing names between `old` and `new`, at the attributes of
    `source`: a rename as both its paths (`--no-renames`)."""
    opts = ("--no-renames", "--no-relative", "--ignore-submodules=none")
    return set(fields(diff_tree(root, source, "--name-only", "-z", *opts, old, new)))


def delta_files(root, source, info, head):
    """The files this round's delta touches: changed between the last reviewed head
    and this one, and in the PR at either head."""
    moved = names(root, source, info["old_head"], head)
    pr = names(root, source, info["new_base"], head) | names(
        root, source, info["old_base"], info["old_head"]
    )
    return sorted(moved & pr)


def range_diff(root, source, info, head):
    """git range-diff of the last reviewed head against this one."""
    old = f"{info['old_base']}..{info['old_head']}"
    new = f"{info['new_base']}..{head}"
    return git_at(root, source, "range-diff", "--no-color", old, new)


def round_words(info, head):
    """("full"|"delta", the round's words for the Scope line)."""
    n, old = info["round"], info.get("old_head", "")
    if info.get("reset"):
        return "full", f"round {n}, the whole diff ({info['reset']})"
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


def scope_line(meta, info, found):
    """(Scope line, passes) for this round, from facts() or the ScopeError it raised."""
    pr = meta.get("number")
    if isinstance(found, ScopeError):
        return f"Scope: unverified -- PR #{pr}: {found}", False
    head, mbase, files, bad = found
    adds = sum(f[1] for f in files.values())
    dels = sum(f[2] for f in files.values())
    at = f"head {head[:12]}"
    if historical(meta):
        why = (
            "is for a later head"
            if meta["asOf"].get("later_head") is True
            else "was not read"
        )
        at = (
            f"historical head {head[:12]} (git and pr.diff compared; GitHub's file "
            f"list {why})"
        )
    if bad:
        more = f" (+{len(bad) - 1} more)" if len(bad) > 1 else ""
        # A path is the PR author's: a code span, so a name opens no markdown or reference.
        return f"Scope: partial -- PR #{pr} at {at}: {_panel.code(bad[0])}{more}", False
    kind, words = round_words(info, head)
    stat = f"{len(files)} files +{adds} -{dels}"
    line = (
        f"Scope: {kind} -- PR #{pr} {words}; at {at}, merge base {mbase[:12]}: {stat}"
    )
    return line, True


def base_tip(work):
    """The base tip fetch.sh pinned in base_head.txt (one sha), or ''."""
    try:
        return (
            (pathlib.Path(work) / "base_head.txt").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return ""


def record(work, root):
    """fetch.sh: the round, the last round's open findings (prior.jsonl), the delta's
    files and range_diff.txt, and the Scope line with whether it is whole."""
    work = pathlib.Path(work)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    try:
        rows = reviews(work)
    except ScopeError as exc:
        # No round can be counted, nor a head known reviewed: the run stops here.
        print(f"Scope: unverified -- PR #{meta.get('number')}: {exc}", file=sys.stderr)
        return 3
    info, delta = round_of(meta, rows, root), None
    if info["round"] > 1 and not info.get("gone") and not info.get("reset"):
        try:
            source, head = attr_source(root, meta), meta["headRefOid"]
            (work / RANGE_DIFF).write_bytes(range_diff(root, source, info, head))
            delta = delta_files(root, source, info, head)
        except ScopeError as exc:
            info["gone"] = True
            print(f"note: {exc}; this round reviews the whole diff", file=sys.stderr)
    _panel.write_jsonl(work / _panel.PRIOR, prior_open(meta, rows))
    try:
        found = facts(work, root)
        # Read from the merge base's .gitattributes, never the head's: the PR does not
        # declare its own files data. A rename's or copy's source is read too: the
        # attribute is a path's, and a change is to both of its paths.
        attrs = depth_attrs(root, found[1], sorted(_paths_of(found[2])))
    except ScopeError as exc:
        found = exc
    line, whole = scope_line(meta, info, found)
    known = not isinstance(found, ScopeError)
    data = {
        "line": line,
        "whole": whole,
        # A replay (an eval case's head) reviews a head again on purpose, and posts
        # nothing: it is never already reviewed.
        "reviewed": not historical(meta) and reviewed(meta.get("headRefOid"), rows),
        "round": info,
        "delta": delta,
        # The PR's files as git names them (None when git could not say): the one list
        # triage.py tiers and _panel.py scopes findings by, each with whether git reads
        # it as binary, the review-depth attribute (depth_attrs) of each of its paths
        # ({path: value}: the file's, and for a rename or copy its source's) and, for a
        # rename or copy, the path at the merge base it was made from (`from`; None
        # otherwise).
        "files": (
            {
                p: {
                    "status": st,
                    "additions": a,
                    "deletions": d,
                    "binary": b,
                    REVIEW_DEPTH: {q: attrs[q] for q in (p, src) if q is not None},
                    "from": src,
                }
                for p, (st, a, d, b, src) in sorted(found[2].items())
            }
            if known
            else None
        ),
        "head": found[0] if known else None,
        "merge_base": found[1] if known else None,
        # Where _panel.py checks that a finding's file and line exist.
        "root": str(pathlib.Path(root).resolve()),
        "base_tip": base_tip(work),
    }
    _panel.write_json(work / RECORD, data)
    print(line)
    return 0


def head_images(work, dest):
    """Write each of scope.json's files at the PR's head (every status but git's `D`, a
    rename by its destination) under `dest`, as the blob git holds: no attribute, filter
    or config of the PR's or the runner's converts it, and a symbolic link is a file
    holding its target. A path the head tree holds no blob at fails (ScopeError); a
    submodule is passed over. Exit 1 when git could not name the files."""
    kept = json.loads((pathlib.Path(work) / RECORD).read_text(encoding="utf-8"))
    if kept.get("files") is None:
        return 1
    root, head = kept["root"], kept["head"]
    for path, change in kept["files"].items():
        if change["status"] == "D":
            continue
        found = entry(root, head, path)
        if found is None or found[1] not in ("blob", "commit"):
            raise ScopeError(f"{path!r} is in no blob at head {head}")
        if found[1] == "commit":
            continue
        out = pathlib.Path(dest) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(git(root, "cat-file", "blob", found[2]))
    return 0


def inline_lines(comments):
    """comments.txt's lines for the PR's inline comments (the REST API's rows): each one
    with a body, but a bot's. A bot is GitHub's `user.type` Bot, or the login this run
    posts under (_identity.is_bot, compared as GitHub compares logins): the bot's token
    is a user account's, so its own inline comments are type User."""
    out = []
    for c in comments:
        user = c.get("user") or {}
        body = (c.get("body") or "").strip()
        if not body or user.get("type") == "Bot" or _identity.is_bot(user.get("login")):
            continue
        line = c.get("line") or c.get("original_line") or ""
        out.append(f"[INLINE {user.get('login', '')}] {c.get('path', '')}:{line}")
        out.append(f"  {body[:250]}")
    return out


def print_inline(work):
    """fetch.sh: inline_lines of review_comments.json, printed."""
    path = pathlib.Path(work) / "review_comments.json"
    try:
        comments = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScopeError(f"review_comments.json unreadable: {exc}") from exc
    for line in inline_lines(comments):
        print(line)
    return 0


def meta_git(name, work, root):
    """fetch.sh's `attr-source` (attr_source, printed) and `pr-diff` (pr_diff, written to
    stdout) of the PR in WORK's pr_meta.json."""
    try:
        meta = json.loads((pathlib.Path(work) / "pr_meta.json").read_text("utf-8"))
        if name == "attr-source":
            print(attr_source(root, meta))
        else:
            sys.stdout.buffer.write(pr_diff(root, meta))
    except (OSError, ValueError, ScopeError) as exc:
        print(f"{name}: {exc}", file=sys.stderr)
        return 3
    return 0


def main(argv):
    """reviews <work> | record <work> <root> | head-images <work> <dest> | inline <work>
    | attr-source <work> <root> | pr-diff <work> <root>."""
    _panel.git_stdio()
    if len(argv) == 3 and argv[0] in ("attr-source", "pr-diff"):
        return meta_git(*argv)
    if len(argv) == 2 and argv[0] == "inline":
        try:
            return print_inline(argv[1])
        except ScopeError as exc:
            print(f"inline comments: {exc}", file=sys.stderr)
            return 3
    if len(argv) == 2 and argv[0] == "reviews":
        try:
            return save_reviews(argv[1])
        except ScopeError as exc:
            print(f"Scope: unverified -- {exc}", file=sys.stderr)
            return 3
    if len(argv) == 3 and argv[0] == "record":
        return record(argv[1], argv[2])
    if len(argv) == 3 and argv[0] == "head-images":
        try:
            return head_images(argv[1], argv[2])
        except ScopeError as exc:
            print(f"head images: {exc}", file=sys.stderr)
            return 3
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
