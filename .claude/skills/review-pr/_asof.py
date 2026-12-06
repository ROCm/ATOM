# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A PR as it was at an earlier head (ATOM_REVIEW_HEAD): nothing dated after it.

An eval replays a review at a case's historical head. Everything GitHub returns is
for today, so a replay that keeps it reads the reviews, comments and fixes that came
later -- the answer key. The cutoff is the head commit's committer date (git, `%ct`);
fetch.sh saves the API's own records -- the ones that are only raw input to this
module (renames, body edits, comment edit times, the linked issue) in a directory
outside WORK that it deletes afterwards -- and this module keeps only what is dated at
or before it:

- reviews submitted at or before it and never edited (`submittedAt`, REST
  `submitted_at`; GitHub gives an edited review no edit time, so it is withheld);
  issue comments and inline review comments last edited at or before it (REST
  `updated_at`: a comment written earlier and edited later carries the later text);
- the title: GitHub's issue timeline records every rename with its old and new title,
  so the title at the cutoff is the old title of the first rename after it;
- the body: GraphQL `userContentEdits` holds each edit's full text (`diff`; the newest
  equals the current body). The body at the cutoff is the newest edit at or before it,
  else the oldest record (the text before the first edit). When the history is missing
  or longer than one page, the body is withheld, not guessed;
- the state: open, not merged; labels, which carry no dates here, are dropped;
- the linked issue (GitHub's `closingIssuesReferences`): dropped when it was opened
  after the cutoff, else its title and body at the cutoff, found the same way;
- the base tip: the last first-parent commit of the base branch's tip today dated at
  or before the cutoff (`git rev-list -1 --first-parent --before`), and never one that
  holds the PR's own merge commit (`mergeCommit`): a replay of a PR whose answer is
  already merged into its base is refused, not scored.

pr_meta.json then names that head as headRefOid and records the cutoff in `asOf`;
the PR's current head is not kept, only whether it is a later one (`later_head`).

Commits need no filter, but the repository holding them does: fetch.sh gives the
agents a repository (`$WORK/repo`) with only the objects the head, that base tip and
the heads of the kept reviews reach, and the skill as it ships (shipped(): without its
regression set, its tests and its reports).
"""

import datetime
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _scope

REVIEWS = "reviews.jsonl"
INLINE = "review_comments.json"
ISSUE = "issue_comments.jsonl"
RENAMES = "renames.jsonl"
EDITS = "body_edits.json"
ISSUE_RAW = "issue_raw.json"
ISSUE_RENAMES = "issue_renames.jsonl"
LINKED = "pr_issue.json"
# userContentEdits is fetched as one page of this many.
EDIT_PAGE = 100


def when(stamp):
    """Seconds since the epoch of an ISO 8601 time GitHub wrote, or None."""
    try:
        return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None


def kept(rows, key, limit):
    """The rows dated at or before `limit`; an undated row is dropped."""
    return [r for r in rows if (when(r.get(key)) or limit + 1) <= limit]


def title_at(title, renames, limit):
    """The title at `limit`: the old title of the first rename after it."""
    later = [r for r in renames if (when(r.get("created_at")) or 0) > limit]
    later.sort(key=lambda r: when(r["created_at"]))
    return later[0]["rename"]["from"] if later else title


def body_at(record, limit):
    """(body, how) of a PR or issue (its GraphQL node) at `limit`; body None when the
    history (`userContentEdits`) cannot say."""
    try:
        hist = record["userContentEdits"]
        nodes, total = hist["nodes"], hist["totalCount"]
    except (KeyError, TypeError):
        return None, "withheld: the body's edit history was not fetched"
    if total == 0:
        return record["body"], "never edited"
    if total > EDIT_PAGE or len(nodes) != total:
        return None, f"withheld: {total} edits, {len(nodes)} of them read"
    # Newest first, as the API lists them.
    for node in nodes:
        if (when(node.get("createdAt")) or limit + 1) <= limit:
            how = f"as edited at {node['createdAt']}"
            return node.get("diff"), how
    return nodes[-1].get("diff"), "as first written"


def read_jsonl(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def base_at(root, tip, limit, merged):
    """The base tip at the cutoff: the last first-parent commit of `tip` dated at or
    before it. ScopeError when there is none, or when it holds `merged`, the PR's own
    merge commit (an unreadable ancestry is refused too)."""
    base = _scope.git(
        root, "rev-list", "-1", "--first-parent", f"--before=@{limit}", tip
    )
    base = base.decode().strip()
    if not base:
        raise _scope.ScopeError(f"no commit of {tip[:12]} is dated before the head")
    if (
        merged
        and _scope.git(root, "merge-base", merged, base).decode().strip() == merged
    ):
        raise _scope.ScopeError(
            f"the base tip of that time, {base[:12]}, already holds the PR's merge "
            f"commit {merged[:12]}: the replay would read its own answer"
        )
    return base


def rewrite(work, raw, head, root, tip):
    """Rewrite pr_meta.json, reviews.jsonl and review_comments.json in `work` as of
    `head`, from them and the raw records in `raw`, with the base tip of that time on
    the base branch's `tip`; write pr_issue.json; return the summary line fetch.sh
    prints."""
    work, raw = pathlib.Path(work), pathlib.Path(raw)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    limit = int(_scope.git(root, "show", "-s", "--format=%ct", head).decode().strip())
    renames = read_jsonl(raw / RENAMES)
    try:
        edits = json.loads((raw / EDITS).read_text(encoding="utf-8"))
        node = edits["data"]["repository"]["pullRequest"]
    except (OSError, ValueError, KeyError, TypeError):
        node = None
    body, how = body_at(node, limit)
    reviews = kept(meta.get("reviews") or [], "submittedAt", limit)
    edited = {r.get("id") for r in reviews if r.get("includesCreatedEdit")}
    comments = {
        c["node_id"] for c in kept(read_jsonl(raw / ISSUE), "updated_at", limit)
    }
    base = base_at(root, tip, limit, (meta.get("mergeCommit") or {}).get("oid"))
    mbase = _scope.attr_source(root, {"baseRefOid": base, "headRefOid": head})
    cutoff = datetime.datetime.fromtimestamp(limit, datetime.timezone.utc).isoformat()
    # Whether the PR's head moved after this one: a fact, not the later head's sha.
    later = meta.get("headRefOid") != head
    meta.update(
        headRefOid=head,
        baseRefOid=base,
        title=title_at(meta.get("title"), renames, limit),
        body=body or "",
        state="OPEN",
        mergedAt=None,
        mergeCommit=None,
        labels=[],
        files=[{"path": n} for n in sorted(_scope.names(root, mbase, mbase, head))],
        reviews=[r for r in reviews if not r.get("includesCreatedEdit")],
        comments=[c for c in meta.get("comments") or [] if c.get("id") in comments],
        asOf={"cutoff": cutoff, "body": how, "base": base, "later_head": later},
    )
    save(work / "pr_meta.json", meta)
    rows = kept(read_jsonl(work / REVIEWS), "submitted_at", limit)
    rows = [r for r in rows if r.get("node_id") not in edited]
    (work / REVIEWS).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    inline = json.loads((work / INLINE).read_text(encoding="utf-8"))
    save(work / INLINE, kept(inline, "updated_at", limit))
    issue = linked_at(work, raw, limit)
    return (
        f"as of {cutoff}: {len(meta['reviews'])} review(s), "
        f"{len(meta['comments'])} comment(s), {len(rows)} REST review(s) kept; "
        f"body {how}; base tip {base[:12]}; linked issue {issue}"
    )


def linked_at(work, raw, limit):
    """Write pr_issue.json as the linked issue was at `limit`, or drop it; say which."""
    (work / LINKED).unlink(missing_ok=True)
    node = json.loads((raw / ISSUE_RAW).read_text(encoding="utf-8"))
    if not isinstance(node, dict) or not node.get("number"):
        return "none"
    if (when(node.get("createdAt")) or limit + 1) > limit:
        return f"#{node['number']} withheld: opened after the head"
    title = title_at(node.get("title"), read_jsonl(raw / ISSUE_RENAMES), limit)
    body, how = body_at(node, limit)
    save(work / LINKED, {"number": node["number"], "title": title, "body": body or ""})
    return f"#{node['number']}, body {how}"


def save(path, data):
    pathlib.Path(path).write_text(json.dumps(data), encoding="utf-8")


# What a replay does not copy of the skill: the regression set and archived reports, and
# its tests: none is part of the reviewer.
NOT_SHIPPED_DIRS = ("evals", "reports", "testdata", "__pycache__")


def shipped(skill):
    """The skill's files a replay copies, relative to `skill`, sorted."""
    skill = pathlib.Path(skill)
    out = []
    for path in sorted(skill.rglob("*")):
        rel = path.relative_to(skill)
        if not path.is_file() or rel.parts[0] in NOT_SHIPPED_DIRS:
            continue
        if "__pycache__" in rel.parts or path.stem.endswith("_test"):
            continue
        if path.name == "selftest.sh":
            continue
        out.append(rel)
    return out


def ship(skill, dest):
    """Copy shipped(skill) into `dest`, modes kept."""
    for rel in shipped(skill):
        (pathlib.Path(dest) / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pathlib.Path(skill) / rel, pathlib.Path(dest) / rel)


def main(argv):
    """rewrite <work> <raw records dir> <head> <git-root> <base branch tip>
    | ship <skill dir> <destination>"""
    if len(argv) == 3 and argv[0] == "ship":
        ship(argv[1], argv[2])
        return 0
    if len(argv) != 6 or argv[0] != "rewrite":
        print(main.__doc__, file=sys.stderr)
        return 2
    try:
        print(rewrite(*argv[1:]))
    except (OSError, ValueError, KeyError, _scope.ScopeError) as exc:
        print(f"cannot rebuild the PR as of {argv[3]}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
