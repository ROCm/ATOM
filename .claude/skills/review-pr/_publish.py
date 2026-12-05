# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Publish (phase 2): post a collected verdict to the PR as one review, as the bot.

The review's event is COMMENT, never APPROVE or REQUEST_CHANGES: this bot is advisory
and does not gate merges. It is posted the way a person posts one, so GitHub decides
where each finding lands:

1. open a pending review on the head the verdict was decided at (REST, no event);
2. for each finding on a line of the head, add one thread at its `file` and `line`
   (GraphQL addPullRequestReviewThread). GitHub takes a thread on a line of the diff
   and refuses any other (an error on the mutation itself); a refused finding goes in
   the summary instead, with a permalink to its line. An answer that is neither -- no
   answer, or none GitHub would give -- is not taken for a refusal: the review's own
   threads are read back, and the finding is inline exactly when one of them is it, so
   nothing is posted twice. A finding at the base tip (a K3 caller the base gained)
   and the PR text are never threads: the summary carries them, the former linked at
   the base tip. Findings still open from an earlier round are listed in the summary,
   apart from the new ones;
3. submit it with the summary (REST, event COMMENT). Anything that fails after step 1
   deletes the pending review, so nothing half-posted stays behind.

Nothing here parses a diff or reads a finding's text: a finding's place is verdict.json's
`file`, `side` and `line`, which _panel.py checked against that side's tree, and the
answer to "is that line in the diff" is GitHub's.

What is posted is verdict.json alone, as _panel.py's gate wrote it and _collect.py
copied it into reports/PR-<pr>/: the verdict, its severity, the summary lines, each
posted finding, the head and the hidden block the next round reads. The review agents
had exited, sandboxed, before the gate ran, and none of them could write the reports
(run_one.sh, _sandbox.sh).

Rules:
  - no verdict.json        -> SKIP: _panel.py's gate did not run
  - PR merged or closed    -> SKIP: a follow-up is not a PR review
  - already posted         -> SKIP: a review by the bot's login at this head (GitHub's
                              author and commit_id), or an issue comment the bot wrote
                              that carries its marker for this head; every page read
  - otherwise              -> POST, 🔴 BLOCK too (with a warning annotation)
Nobody else's text decides "already posted": a marker anyone can type is not one.
The token is ATOM_BOT_TOKEN, else the github.com password in the git credential store
ATOM_BOT_TOKEN_FILE names; it must belong to ATOM_BOT_LOGIN's account (_identity),
checked with GitHub before anything is posted, and it reaches curl on stdin, never on
its command line. Dry run by default; --post posts.

The review summary ends with the marker, then the hidden block:
  <!-- <bot-login> review pr=<pr> head=<sha> -->
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import urllib.parse

import _identity
import _panel

HERE = pathlib.Path(__file__).resolve().parent
REPORTS = HERE / "reports"
REPO = os.environ.get("GITHUB_REPOSITORY", "ROCm/ATOM")
BOT = _identity.login()
# How much of a finding's problem the summary index shows: enough to recognise it, one
# line per entry.
CLAUSE = 110
# GitHub refuses a review body over 65536 characters, and with it the whole review.
BODY_CAP = 60000
# GitHub's largest page; a list is read page by page until one comes back short.
PAGE = 100
# One thread on one line of the head; GitHub refuses it when that line is not in the
# diff, and says so in `errors`.
THREAD = """
mutation($review: ID!, $path: String!, $line: Int!, $body: String!) {
  addPullRequestReviewThread(input: {pullRequestReviewId: $review, path: $path,
      line: $line, side: RIGHT, subjectType: LINE, body: $body}) {
    thread { id }
  }
}"""
# The threads a review holds, read back when GitHub's answer to adding one was lost.
THREADS = """
query($review: ID!) {
  node(id: $review) {
    ... on PullRequestReview { comments(first: 100) { nodes { path line body } } }
  }
}"""
# Where GitHub puts its refusal of the mutation: an error on that field.
REFUSED = ["addPullRequestReviewThread"]


def _token():
    """ATOM_BOT_TOKEN, else the github.com token of the credential store
    ATOM_BOT_TOKEN_FILE names (_identity.credential), else ''."""
    tok = os.environ.get("ATOM_BOT_TOKEN", "").strip()
    path = os.environ.get("ATOM_BOT_TOKEN_FILE")
    if tok or not path:
        return tok
    return _identity.credential(path)


TOK = _token()


def _curl(url, method, body, accept="application/vnd.github+json"):
    """GitHub's answer, parsed, or None. The token is a header curl reads from stdin
    (`-H @-`), so no process listing shows it."""
    cmd = ["curl", "-s", "-m", "25", "-X", method, "-H", f"Accept: {accept}"]
    cmd += ["-H", "@-"]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(body)]
    auth = f"Authorization: token {TOK}\n" if TOK else ""
    try:
        out = subprocess.run(
            [*cmd, url], input=auth, capture_output=True, text=True, check=False
        ).stdout
        return json.loads(out or "null")
    except (ValueError, OSError):
        return None


def _api(path, method="GET", body=None):
    """GitHub's REST answer for this repository's `path`, parsed, or None."""
    return _curl(f"https://api.github.com/repos/{REPO}/{path}", method, body)


def _pages(path):
    """Every row of a list endpoint, page by page; None when a page is not a list,
    since a list cut short is not a shorter list."""
    rows, page = [], 1
    while True:
        got = _api(f"{path}?per_page={PAGE}&page={page}")
        if not isinstance(got, list):
            return None
        rows += got
        if len(got) < PAGE:
            return rows
        page += 1


def _user():
    """GitHub's answer for the token's own account (GET /user), or None."""
    return _curl("https://api.github.com/user", "GET", None)


def _graphql(query, variables):
    return _curl(
        "https://api.github.com/graphql",
        "POST",
        {"query": query, "variables": variables},
    )


def verdict(pr):
    """reports/PR-<pr>/verdict.json as _panel.py wrote it, or None."""
    try:
        return _panel.read_json(REPORTS / f"PR-{pr}" / _panel.VERDICT)
    except _panel.PanelError:
        return None


def severity(v):
    """'high' | 'ok': the severity _panel.py computed."""
    return "high" if v.get("severity") == "high" else "ok"


def threadable(finding):
    """Whether a finding may become a thread: a line of a file at the head."""
    return (
        finding.get("side") == "head"
        and finding.get("file") not in _panel.PR_TEXT
        and type(finding.get("line")) is int
    )


def permalink(finding):
    """A blob URL pinned to the commit of the finding's side (`at`), or None."""
    at, line = finding.get("at"), finding.get("line")
    if not at or type(line) is not int:
        return None
    path = urllib.parse.quote(finding["file"])
    return f"https://github.com/{REPO}/blob/{at}/{path}#L{line}"


def clause(finding):
    """The finding's problem, cut to CLAUSE characters at a word, escaped."""
    s = finding["problem"]
    if len(s) > CLAUSE:
        s = s[:CLAUSE].rsplit(" ", 1)[0] + "…"
    return _panel.esc(s)


def build_body(pr, v, inline, loose):
    """The review summary: the verdict and its lines, an index of the findings on
    threads, every other finding in full with its permalink, the findings still open
    from an earlier round, the marker, the block."""
    head = [v["review"], f"**{v['what']}**"]
    lines = [v.get("coverage"), v.get("scope"), v["validation"], *v.get("notes", [])]
    head += [x for x in lines if x]
    tail = []
    if inline:
        index = [
            f"- `{_panel.esc(f['file'])}:{f['line']}` — {clause(f)}" for f in inline
        ]
        tail.append(
            f"**{len(inline)} finding(s) posted inline, on the lines they are about:**\n"
            + "\n".join(index)
        )
    elif any(threadable(f) for f in loose):
        tail.append(
            f"**0 of {len(loose)} finding(s) are on a line of this diff** "
            "(GitHub took no thread on their lines) — each is stated in full above."
        )
    # The URL alone on its own line: GitHub expands a bare blob permalink into the code
    # it points at only when nothing shares the line with it.
    shown = ["\n\n".join(x for x in (f["text"], permalink(f)) if x) for f in loose]
    if v.get("still_open"):
        tail.append("\n".join([_panel.STILL_OPEN, *v["still_open"]]))
    tail.append(f"<!-- {marker(pr, v['head'])} -->")
    if v.get("carry"):
        # Last, so the next round finds it after its one marker (_panel.carried).
        tail.append(_panel.carry_line(v["carry"]))
    return capped(pr, head, shown, tail)


def capped(pr, head, loose, tail):
    """The summary under BODY_CAP: findings that do not fit are cut from the end, and a
    line says how many and where they are, so a long review is not refused whole."""
    cut = 0
    while True:
        shown = loose[: len(loose) - cut]
        note = []
        if cut:
            note.append(
                f"**{cut} more finding(s) are not shown:** this review would pass "
                "GitHub's 65536-character limit; the card this run archived on the "
                f"runner (reports/PR-{pr}/card.md) has every one."
            )
        body = "\n\n".join(head + (["\n\n".join(shown)] if shown else []) + note + tail)
        if len(body) <= BODY_CAP or not shown:
            return body
        cut += 1


def plan(pr, v):
    """What --payload prints: the threads it would add, and the summary if GitHub
    took every one of them (it decides at post time)."""
    inline = [f for f in v["findings"] if threadable(f)]
    loose = [f for f in v["findings"] if not threadable(f)]
    threads = [
        {"path": f["file"], "line": f["line"], "side": "RIGHT", "body": f["text"]}
        for f in inline
    ]
    return {
        "commit_id": v["head"],
        "event": "COMMENT",
        "threads": threads,
        "body": build_body(pr, v, inline, loose),
    }


def marker(pr, sha):
    """What the bot writes in a review it posts, and once wrote in an issue comment."""
    return f"{BOT} review pr={pr} head={sha}"


def by_bot(row):
    return isinstance(row, dict) and _identity.is_bot(
        (row.get("user") or {}).get("login")
    )


def already_posted(pr, sha):
    """Whether the bot already posted for this head: a submitted review it wrote on this
    commit (GitHub's author and commit_id), or an issue comment it wrote with its marker
    for this head (as it once posted). Every page of both is read; one that cannot be
    read counts as posted, so an unreadable list never posts a review twice."""
    reviews, comments = _pages(f"pulls/{pr}/reviews"), _pages(f"issues/{pr}/comments")
    if reviews is None or comments is None:
        return True
    if any(
        by_bot(r) and r.get("commit_id") == sha and r.get("state") != "PENDING"
        for r in reviews
    ):
        return True
    return any(by_bot(c) and marker(pr, sha) in (c.get("body") or "") for c in comments)


def decide(pr):
    """-> (action, reason). action in POST | SKIP."""
    v = verdict(pr)
    if v is None:
        return "SKIP", (
            f"reports/PR-{pr}/verdict.json does not exist or is unreadable (run "
            "run_one first; only _panel.py's gate writes it)"
        )
    pull = _api(f"pulls/{pr}")
    if isinstance(pull, dict) and (
        pull.get("merged_at") or pull.get("state") != "open"
    ):
        state = "merged" if pull.get("merged_at") else pull.get("state")
        return "SKIP", f"PR already {state} (a follow-up is not a PR review)"
    if already_posted(pr, v["head"]):
        return "SKIP", f"head {v['head'][:9]} already posted by {BOT}, or unreadable"
    return "POST", "postable"


def identity_ok():
    """-> (ok, message): the token belongs to BOT, per GitHub. Fail closed: a review
    under another account writes a marker BOT never earned, and the bot then skips
    that head for good."""
    if not TOK:
        return False, "no token: set ATOM_BOT_TOKEN or ATOM_BOT_TOKEN_FILE"
    who = (_user() or {}).get("login") or ""
    if _identity.is_bot(who):
        return True, ""
    return False, (
        f"the token belongs to {who or '<unknown>'}, but ATOM_BOT_LOGIN says {BOT}; "
        "posting would publish under the wrong account and write a marker for a review "
        f"{BOT} never made. Set ATOM_BOT_LOGIN to the token's owner, or use its token."
    )


def add_thread(review_node, finding):
    """True when the finding is a thread of the review on its line: GitHub took it, or
    -- its answer lost -- the review's threads, read back, hold it. A refusal (GitHub's
    error on the mutation) is False."""
    r = _graphql(
        THREAD,
        {
            "review": review_node,
            "path": finding["file"],
            "line": finding["line"],
            "body": finding["text"],
        },
    )
    made = ((r or {}).get("data") or {}) if isinstance(r, dict) else {}
    if ((made.get("addPullRequestReviewThread") or {}).get("thread") or {}).get("id"):
        return True
    errors = r.get("errors") if isinstance(r, dict) else None
    if isinstance(errors, list) and any(
        isinstance(e, dict) and e.get("path") == REFUSED for e in errors
    ):
        return False
    return holds(review_node, finding)


def holds(review_node, finding):
    """Whether the review's threads, read back, include this finding at its line."""
    r = _graphql(THREADS, {"review": review_node})
    node = ((r or {}).get("data") or {}).get("node") if isinstance(r, dict) else None
    nodes = ((node or {}).get("comments") or {}).get("nodes") or []
    want = (finding["file"], finding["line"], finding["text"])
    return any(
        isinstance(c, dict) and (c.get("path"), c.get("line"), c.get("body")) == want
        for c in nodes
    )


def drop_pending(pr):
    """Delete the bot's pending review on the PR, if one was left behind: GitHub allows
    one, and a run killed mid-post would otherwise block every later one."""
    for r in _pages(f"pulls/{pr}/reviews") or []:
        if by_bot(r) and r.get("state") == "PENDING" and isinstance(r.get("id"), int):
            _api(f"pulls/{pr}/reviews/{r['id']}", method="DELETE")


def do_post(pr, v):
    """Post `v` as one review; (ok, message). Only reached from main() under --post."""
    ok, why = identity_ok()
    if not ok:
        return False, why
    drop_pending(pr)
    opened = _api(f"pulls/{pr}/reviews", method="POST", body={"commit_id": v["head"]})
    if not isinstance(opened, dict) or not opened.get("node_id"):
        return False, f"GitHub opened no review: {str(opened)[:200]}"
    rid, submitted = opened.get("id"), None
    try:
        inline, loose = [], []
        for f in v["findings"]:
            took = threadable(f) and add_thread(opened["node_id"], f)
            (inline if took else loose).append(f)
        body = build_body(pr, v, inline, loose)
        submitted = _api(
            f"pulls/{pr}/reviews/{rid}/events",
            method="POST",
            body={"event": "COMMENT", "body": body},
        )
    finally:
        if not (isinstance(submitted, dict) and submitted.get("html_url")):
            _api(f"pulls/{pr}/reviews/{rid}", method="DELETE")
    if isinstance(submitted, dict) and submitted.get("html_url"):
        refused = sum(1 for f in loose if threadable(f))
        return True, (
            f"{submitted['html_url']}  ({len(inline)} inline, {refused} refused by "
            f"GitHub, {len(body)} chars in summary)"
        )
    return False, f"GitHub would not submit the review: {str(submitted)[:200]}"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("prs", nargs="+", help="PR number(s)")
    ap.add_argument(
        "--post",
        action="store_true",
        help="actually post; default dry-run prints the decision only",
    )
    ap.add_argument(
        "--payload",
        action="store_true",
        help="print the threads and summary it would post (never posts)",
    )
    a = ap.parse_args(argv)
    mode = "POST" if a.post else "DRY-RUN"
    print(f"=== publish gate  [{mode}]  identity={BOT}  repo={REPO} ===")
    failed = []
    for pr in a.prs:
        action, reason = decide(pr)
        v = verdict(pr)
        if action == "POST" and a.post:
            ok, info = do_post(pr, v)
            print(f"  #{pr}: POST -> {'✅ ' + info if ok else '❌ ' + info}")
            if not ok:
                failed.append(pr)
            elif severity(v) == "high":
                print(
                    f"::warning title={BOT} HIGH RISK::PR #{pr} — review flags HIGH "
                    "RISK (advisory, not a merge gate)"
                )
        else:
            print(f"  #{pr}: {action} — {reason}")
        if a.payload and v is not None:
            print(json.dumps(plan(pr, v), indent=2, ensure_ascii=False))
    if failed:
        # Non-zero, or a refused review is indistinguishable from one that went up.
        print(f"  ❌ failed to post: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
