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
   threads are read back, every page, and the finding is inline exactly when one of them
   is it. A read-back that does not come back is asked once more; when that one does
   not either, nothing is submitted (step 3), so no finding is both a thread and in the
   summary. A finding at the base tip (a K3 caller the base gained)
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
  - no verdict.json        -> SKIP when run_one.sh recorded that it stopped at a head
                              already reviewed (_collect.py reviewed); else FAIL: the
                              run made no verdict
  - PR state unreadable    -> FAIL: GitHub did not say whether it is open
  - PR merged or closed    -> SKIP: a follow-up is not a PR review
  - reviews unreadable     -> FAIL: a page of the PR's reviews did not come back, so
                              nobody can say whether this head was posted
  - already reviewed       -> SKIP: the bot's newest submitted review is on this head
                              (_scope.reviewed, the rule fetch.sh decided it by before
                              any agent ran; GitHub's author, submitted_at and
                              commit_id), every page read. A head the PR returns to
                              after another was reviewed is not: its new round posts
  - otherwise              -> POST, 🔴 BLOCK too (with a warning annotation)
Nobody's text decides "already reviewed", the bot's own included: only those fields do. A
FAIL, and a post that fails, exit non-zero and leave the workflow's status file
(.atom-review-status, class `flow`) for _notify.py, which tells the owner.
The token is ATOM_BOT_TOKEN, else the github.com password git gives from the credential
store ATOM_BOT_TOKEN_FILE names (`git credential fill`); it must belong to ATOM_BOT_LOGIN's account (_identity),
checked with GitHub before anything is posted, and it reaches curl on stdin, never on
its command line; a request's body reaches curl in a file, never on its command line
either. Dry run by default; --post posts.

The review summary ends with the marker, then the hidden block:
  <!-- <bot-login> review pr=<pr> head=<sha> -->
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import urllib.parse

import _collect
import _identity
import _panel
import _scope

REPORTS = _collect.REPORTS
REPO = os.environ.get("GITHUB_REPOSITORY", "ROCm/ATOM")
BOT = _identity.login()
# How much of a finding's problem the summary index shows: enough to recognise it, one
# line per entry.
CLAUSE = 110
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
# The threads a review holds, a page at a time, read back when GitHub's answer to adding
# one was lost.
THREADS = """
query($review: ID!, $after: String) {
  node(id: $review) {
    ... on PullRequestReview {
      comments(first: 100, after: $after) {
        nodes { path line body }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}"""
# Where GitHub puts its refusal of the mutation: an error on that field.
REFUSED = ["addPullRequestReviewThread"]


def _token():
    """-> (token, why none): ATOM_BOT_TOKEN, else the github.com token git gives from
    the credential store ATOM_BOT_TOKEN_FILE names (_identity.credential); with no
    token, why."""
    tok = os.environ.get("ATOM_BOT_TOKEN", "").strip()
    path = os.environ.get("ATOM_BOT_TOKEN_FILE")
    if tok:
        return tok, ""
    if not path:
        return "", "set ATOM_BOT_TOKEN or ATOM_BOT_TOKEN_FILE"
    try:
        return _identity.credential(path), ""
    except _identity.CredentialError as exc:
        return "", f"ATOM_BOT_TOKEN_FILE: {exc}"


TOK, NO_TOK = _token()


def _curl(url, method, body, accept="application/vnd.github+json"):
    """GitHub's answer, parsed, or None. The token is a header curl reads from stdin
    (`-H @-`), so no process listing shows it; the body is a file curl reads, so no
    listing shows that either."""
    cmd = ["curl", "-s", "-m", "25", "-X", method, "-H", f"Accept: {accept}"]
    cmd += ["-H", "@-"]
    auth = f"Authorization: token {TOK}\n" if TOK else ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as fh:
            if body is not None:
                json.dump(body, fh)
                fh.flush()
                cmd += ["-H", "Content-Type: application/json"]
                cmd += ["--data-binary", f"@{fh.name}"]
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


def reviewed_record(pr):
    """The head run_one.sh recorded as already reviewed (_collect.REVIEWED, written by
    `_collect.py reviewed`), or None."""
    try:
        rec = _panel.read_json(REPORTS / f"PR-{pr}" / _collect.REVIEWED)
    except _panel.PanelError:
        return None
    head = rec.get("head") if isinstance(rec, dict) else None
    return head if isinstance(head, str) and head else None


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
    """The finding's problem, cut to CLAUSE characters at a word, a code span."""
    return _panel.code(_panel.short(finding["problem"], CLAUSE))


class TooLong(Exception):
    """The review body passes BODY_CAP with everything cuttable cut."""


def build_body(pr, v, inline, loose):
    """The review summary: the head lines (_panel.head_lines), every finding that is no
    thread in full with its permalink, an index of the findings on threads, and the end
    no cut may drop (_panel.uncuttable: still open, closed, the marker, the block)."""
    # The URL alone on its own line: GitHub expands a bare blob permalink into the code
    # it points at only when nothing shares the line with it.
    shown = ["\n\n".join(x for x in (f["text"], permalink(f)) if x) for f in loose]
    index = [
        "- " + _panel.code(f"{f['file']}:{f['line']}") + f" — {clause(f)}"
        for f in inline
    ]
    head = _panel.head_lines(v)
    # Of the findings that asked for a thread (threadable), none got one; the others
    # (the PR text, the base tip, no line) never asked, and are not counted.
    asked = sum(1 for f in loose if threadable(f))
    if not inline and asked:
        head.append(
            f"**0 of {asked} finding(s) on a line of the head got a thread** "
            "(GitHub took no thread on their lines) — each is stated in full below."
        )
    return capped(pr, head, shown, index, _panel.uncuttable(v))


def compose(pr, head, shown, cut, index, unlisted, end):
    """One review body, `cut` of the full findings and `unlisted` of the index lines
    left out from the end, each saying so."""
    parts = [*head, *shown[: len(shown) - cut]]
    if cut:
        parts.append(
            f"**{cut} more finding(s) are not shown:** this review would pass GitHub's "
            "65536-character limit; the card this run archived on the runner "
            f"(reports/PR-{pr}/card.md) has every one."
        )
    if index:
        listed = index[: len(index) - unlisted]
        more = [f"- … and {unlisted} more, each on its thread"] if unlisted else []
        parts.append(
            f"**{len(index)} finding(s) posted inline, on the lines they are about:**\n"
            + "\n".join(listed + more)
        )
    return "\n\n".join([*parts, end])


def capped(pr, head, shown, index, end):
    """The summary under BODY_CAP: the full findings are cut from the end first, then
    the index of those on threads (each is on GitHub as its thread), each cut said.
    TooLong when even that leaves it over: nothing is posted (the gate budgets the head
    and `end` so that this does not happen)."""
    cuts = [(c, 0) for c in range(len(shown) + 1)]
    cuts += [(len(shown), u) for u in range(1, len(index) + 1)]
    for cut, unlisted in cuts:
        body = compose(pr, head, shown, cut, index, unlisted, end)
        if len(body) <= _panel.BODY_CAP:
            return body
    raise TooLong(
        f"the review body is {len(body)} characters with every finding and index line "
        f"cut, over {_panel.BODY_CAP}: nothing was posted"
    )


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


def by_bot(row):
    return isinstance(row, dict) and _identity.is_bot(
        (row.get("user") or {}).get("login")
    )


def already_reviewed(pr, sha):
    """Whether this head is already reviewed, by the one rule fetch.sh decided it with
    before any agent ran (_scope.reviewed: the bot's newest submitted review is on it,
    by GitHub's author, submitted_at -- a pending one has none -- and commit_id), over
    every page of the PR's reviews as GitHub gives them now; None when a page cannot be
    read, which says neither."""
    reviews = _pages(f"pulls/{pr}/reviews")
    if reviews is None:
        return None
    return _scope.reviewed(sha, reviews)


def decide_without_verdict(pr):
    """-> (SKIP | FAIL, reason) for a run that left no verdict. SKIP only where run_one
    recorded the head it stopped at as already reviewed and that head is the PR's head
    now, as GitHub gives it: a record an earlier run left at another head says nothing
    of this run."""
    seen = reviewed_record(pr)
    if not seen:
        return "FAIL", (
            f"reports/PR-{pr}/verdict.json does not exist or is unreadable, and run_one "
            "recorded no already-reviewed head: the run made no verdict (only "
            "_panel.py's gate writes one); nothing is posted"
        )
    pull = _api(f"pulls/{pr}")
    head = pull.get("head") if isinstance(pull, dict) else None
    now = head.get("sha") if isinstance(head, dict) else None
    if now != seen:
        return "FAIL", (
            f"reports/PR-{pr}/verdict.json does not exist or is unreadable, and the "
            f"already-reviewed record names head {seen[:9]} while GitHub gives PR #{pr}'s "
            f"head as {str(now)[:9]}: the record is not this run's, which made no "
            "verdict; nothing is posted"
        )
    return "SKIP", (
        f"run_one stopped at head {seen[:9]}, already reviewed: {BOT}'s newest "
        "review is on it, and no verdict was made"
    )


def decide(pr):
    """-> (action, reason). action in POST | SKIP | FAIL."""
    v = verdict(pr)
    if v is None:
        return decide_without_verdict(pr)
    pull = _api(f"pulls/{pr}")
    if not isinstance(pull, dict) or not isinstance(pull.get("state"), str):
        return "FAIL", f"GitHub did not say whether PR #{pr} is open: {str(pull)[:200]}"
    if pull.get("merged_at") or pull["state"] != "open":
        state = "merged" if pull.get("merged_at") else pull["state"]
        return "SKIP", f"PR already {state} (a follow-up is not a PR review)"
    posted = already_reviewed(pr, v["head"])
    if posted is None:
        return "FAIL", (
            f"a page of PR #{pr}'s reviews could not be read, so whether {BOT} already "
            f"posted at head {v['head'][:9]} is unknown; nothing is posted"
        )
    if posted:
        return "SKIP", f"head {v['head'][:9]} already reviewed: {BOT}'s newest review"
    return "POST", "postable"


def identity_ok():
    """-> (ok, message): the token belongs to BOT, per GitHub. Fail closed: a review
    under another account writes a marker BOT never earned, and the bot then skips
    that head for good."""
    if not TOK:
        return (
            False,
            f"no token: {NO_TOK or 'set ATOM_BOT_TOKEN or ATOM_BOT_TOKEN_FILE'}",
        )
    who = (_user() or {}).get("login") or ""
    if _identity.is_bot(who):
        return True, ""
    return False, (
        f"the token belongs to {who or '<unknown>'}, but ATOM_BOT_LOGIN says {BOT}; "
        "posting would publish under the wrong account and write a marker for a review "
        f"{BOT} never made. Set ATOM_BOT_LOGIN to the token's owner, or use its token."
    )


class Unknown(Exception):
    """GitHub's answer to adding a thread was lost, and so were two read-backs."""


def add_thread(review_node, finding):
    """True when the finding is a thread of the review on its line: GitHub took it, or
    -- its answer lost -- the review's threads, read back, hold it. A refusal (GitHub's
    error on the mutation) is False. Unknown when neither the answer nor a read-back,
    asked twice, comes back."""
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
    for _ in range(2):
        held = holds(review_node, finding)
        if held is not None:
            return held
    raise Unknown(f"{finding['file']}:{finding['line']}")


def holds(review_node, finding):
    """Whether the review's threads, read back page by page, include this finding at
    its line; None when a page does not come back."""
    want = (finding["file"], finding["line"], finding["text"])
    after = None
    while True:
        r = _graphql(THREADS, {"review": review_node, "after": after})
        data = r.get("data") if isinstance(r, dict) else None
        node = data.get("node") if isinstance(data, dict) else None
        page = node.get("comments") if isinstance(node, dict) else None
        if not isinstance(page, dict) or not isinstance(page.get("nodes"), list):
            return None
        if any(
            isinstance(c, dict)
            and (c.get("path"), c.get("line"), c.get("body")) == want
            for c in page["nodes"]
        ):
            return True
        more = page.get("pageInfo") or {}
        if not more.get("hasNextPage"):
            return False
        after = more.get("endCursor")
        if not isinstance(after, str):
            return None


def drop_pending(pr):
    """Delete the bot's pending review on the PR, if one was left behind: GitHub allows
    one, and a run killed mid-post would otherwise block every later one."""
    for r in _pages(f"pulls/{pr}/reviews") or []:
        if by_bot(r) and r.get("state") == "PENDING" and isinstance(r.get("id"), int):
            _api(f"pulls/{pr}/reviews/{r['id']}", method="DELETE")


def landed(review):
    """Whether GitHub's answer is a submitted review: a link, and not PENDING."""
    return (
        isinstance(review, dict)
        and bool(review.get("html_url"))
        and review.get("state") != "PENDING"
    )


def read_back(pr, rid):
    """The review as GitHub holds it, asked twice; None when neither answer has its
    state."""
    for _ in range(2):
        got = _api(f"pulls/{pr}/reviews/{rid}")
        if isinstance(got, dict) and isinstance(got.get("state"), str):
            return got
    return None


def do_post(pr, v):
    """Post `v` as one review; (ok, message). Only reached from main() under --post.
    When the answer to the submit is not a submitted review, the review is read back
    by its id: submitted after all, it stands; still pending, it is deleted; unknown,
    it is left (a later run deletes a pending one first, drop_pending)."""
    ok, why = identity_ok()
    if not ok:
        return False, why
    drop_pending(pr)
    opened = _api(f"pulls/{pr}/reviews", method="POST", body={"commit_id": v["head"]})
    if not isinstance(opened, dict) or not opened.get("node_id"):
        return False, f"GitHub opened no review: {str(opened)[:200]}"
    # Whether the review stays: submitted, or its state unknown. Anything else that
    # happens after it opened deletes it.
    rid, keep = opened.get("id"), False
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
        keep = landed(submitted)
        if not keep:
            back = read_back(pr, rid)
            keep = back is None or back["state"] != "PENDING"
            if back is None:
                return False, (
                    f"GitHub's answer to the submit was {str(submitted)[:200]}, and two "
                    f"read-backs of review {rid} did not come back: whether it was "
                    "submitted is unknown, so it is left as it is"
                )
            submitted = back if keep else submitted
    except TooLong as exc:
        return False, str(exc)
    except Unknown as exc:
        return False, (
            f"GitHub's answer to the thread at {exc} was lost and two read-backs of the "
            "review did not come back: it may or may not be inline, so nothing was "
            "submitted"
        )
    finally:
        if not keep:
            _api(f"pulls/{pr}/reviews/{rid}", method="DELETE")
    if landed(submitted):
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
    failed, high = [], []
    # What this prints quotes GitHub's answers and the verdict (the PR's paths, the
    # findings): in the job log, none of it is a workflow command.
    with _panel.commands_stopped():
        for pr in a.prs:
            action, reason = decide(pr)
            v = verdict(pr)
            if action == "FAIL":
                print(f"  #{pr}: ❌ {reason}")
                failed.append((pr, reason))
            elif action == "POST" and a.post:
                ok, info = do_post(pr, v)
                print(f"  #{pr}: POST -> {'✅ ' + info if ok else '❌ ' + info}")
                if not ok:
                    failed.append((pr, info))
                elif severity(v) == "high":
                    high.append(pr)
            else:
                print(f"  #{pr}: {action} — {reason}")
            if a.payload and v is not None:
                try:
                    print(json.dumps(plan(pr, v), indent=2, ensure_ascii=False))
                except TooLong as exc:
                    print(f"  #{pr}: no payload: {exc}")
    for pr in high:
        print(
            f"::warning title={BOT} HIGH RISK::PR #{pr} — review flags HIGH "
            "RISK (advisory, not a merge gate)"
        )
    if failed:
        # Non-zero, or a refused review is indistinguishable from one that went up; and
        # the status file, so _notify.py tells the owner why.
        print(f"  ❌ failed to post: {[pr for pr, _ in failed]}")
        report_failure("; ".join(f"#{pr}: {why}" for pr, why in failed))
        return 1
    return 0


def report_failure(why):
    """The workflow's status file (.atom-review-status, as run_one.sh writes it), for
    _notify.py's step after this one: class `flow`, the reason. Only in a workflow
    (GITHUB_WORKSPACE set); by hand the line above says it."""
    workspace = os.environ.get("GITHUB_WORKSPACE")
    if workspace:
        path = pathlib.Path(workspace) / ".atom-review-status"
        line = " ".join(why.split())  # one line: _notify.py reads `<class>\t<message>`
        path.write_text(f"flow\t_publish.py posted nothing: {line}\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
