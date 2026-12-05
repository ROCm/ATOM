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
   and refuses any other; a refused finding goes in the summary instead, with a
   permalink to its line. A finding at the base tip (a K3 caller the base gained) and
   the PR text are never threads: the summary carries them, the former linked at the
   base tip;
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
  - no verdict.json                   -> SKIP: _panel.py's gate did not run
  - PR merged or closed               -> SKIP: a follow-up is not a PR review
  - already posted (same head, marker) -> SKIP: do not repost
  - otherwise                         -> POST, 🔴 BLOCK too (with a warning annotation)
The token is ATOM_BOT_TOKEN, else the one in ATOM_BOT_TOKEN_FILE; it must belong to
ATOM_BOT_LOGIN's account (_identity), checked with GitHub before anything is posted.
Dry run by default; --post posts.

The review summary ends with the marker, then the hidden block:
  <!-- <bot-login> review pr=<pr> head=<sha> -->
"""

import argparse
import json
import os
import pathlib
import re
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
# One thread on one line of the head; GitHub refuses it when that line is not in the
# diff, and says so in `errors`.
THREAD = """
mutation($review: ID!, $path: String!, $line: Int!, $body: String!) {
  addPullRequestReviewThread(input: {pullRequestReviewId: $review, path: $path,
      line: $line, side: RIGHT, subjectType: LINE, body: $body}) {
    thread { id }
  }
}"""


def _token():
    """ATOM_BOT_TOKEN, else the last GitHub token in ATOM_BOT_TOKEN_FILE, else ''."""
    tok = os.environ.get("ATOM_BOT_TOKEN", "").strip()
    path = os.environ.get("ATOM_BOT_TOKEN_FILE")
    if tok or not path:
        return tok
    try:
        found = re.findall(
            r"(?:ghp_|github_pat_)\w+", pathlib.Path(path).read_text(encoding="utf-8")
        )
    except OSError:
        return ""
    return found[-1] if found else ""


TOK = _token()


def _curl(url, method, body, accept="application/vnd.github+json"):
    cmd = ["curl", "-s", "-m", "25", "-X", method, "-H", f"Accept: {accept}"]
    if TOK:
        cmd += ["-H", f"Authorization: token {TOK}"]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(body)]
    try:
        out = subprocess.run(
            [*cmd, url], capture_output=True, text=True, check=False
        ).stdout
        return json.loads(out or "null")
    except (ValueError, OSError):
        return None


def _api(path, method="GET", body=None):
    """GitHub's REST answer for this repository's `path`, parsed, or None."""
    return _curl(f"https://api.github.com/repos/{REPO}/{path}", method, body)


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
    threads, every other finding in full with its permalink, the marker, the block."""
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
    tail.append(f"<!-- {BOT} review pr={pr} head={v['head']} -->")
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


def reviews(pr):
    out = _api(f"pulls/{pr}/reviews?per_page=100")
    return out if isinstance(out, list) else []


def already_posted(pr, sha):
    """Whether this bot already posted for this head, by marker, in a review or (as it
    once did) an issue comment, under any login it has spoken as (_identity)."""
    marks = _identity.markers(pr, sha)
    comments = _api(f"issues/{pr}/comments?per_page=100")
    rows = reviews(pr) + (comments if isinstance(comments, list) else [])
    return any(m in (c.get("body") or "") for c in rows for m in marks)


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
        return "SKIP", f"same head {v['head'][:9]} already posted (marker hit)"
    return "POST", "postable"


def identity_ok():
    """-> (ok, message): the token belongs to BOT, per GitHub. Fail closed: a review
    under another account writes a marker BOT never earned, and the bot then skips
    that head for good."""
    if not TOK:
        return False, "no token: set ATOM_BOT_TOKEN or ATOM_BOT_TOKEN_FILE"
    who = (_user() or {}).get("login") or ""
    if who.lower() == BOT.lower():
        return True, ""
    return False, (
        f"the token belongs to {who or '<unknown>'}, but ATOM_BOT_LOGIN says {BOT}; "
        "posting would publish under the wrong account and write a marker for a review "
        f"{BOT} never made. Set ATOM_BOT_LOGIN to the token's owner, or use its token."
    )


def add_thread(review_node, finding):
    """True when GitHub took the finding as a thread on its line."""
    r = _graphql(
        THREAD,
        {
            "review": review_node,
            "path": finding["file"],
            "line": finding["line"],
            "body": finding["text"],
        },
    )
    data = (r or {}).get("data") if isinstance(r, dict) else None
    made = (data or {}).get("addPullRequestReviewThread") or {}
    return bool((made.get("thread") or {}).get("id"))


def drop_pending(pr):
    """Delete this account's pending review on the PR, if one was left behind: GitHub
    allows one, and a run killed mid-post would otherwise block every later one."""
    for r in reviews(pr):
        if r.get("state") == "PENDING" and isinstance(r.get("id"), int):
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
