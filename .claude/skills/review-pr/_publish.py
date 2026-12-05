"""Publish gate (phase-2): post a collected report to the PR, as the bot (see _identity), under the rules.

The card goes up as a PR *review* (`event: "COMMENT"`, never APPROVE/REQUEST_CHANGES -- this
bot is advisory and does not gate merges), with the findings that can be anchored attached to
the lines they are about and the rest left in the review summary. Measured on 14 real cards:
half of all findings cite a line that is inside the PR's diff, and those read far better
next to the code than buried in a wall of prose.

A finding is anchored from verdict.json's `file` and `line`, which _panel.py checked
against the head (or the base tip) when the finder wrote them, and only when that line is
in the diff: GitHub rejects anything else. Nothing is read out of a finding's text, so a
problem that mentions another `path:line` cannot move where it lands. A finding the diff
does not reach earns a blob permalink pinned to the commit its line was checked at, so
the reader sees the code without going to find it by hand. card.md itself is never
trimmed: it is the archived record; the split is a presentation decision made here.

What is posted is built from verdict.json, which _panel.py computed from the vote: the
verdict, its severity, the summary lines and each posted finding's line. Nothing here reads
a verdict or a finding back out of card.md's text -- the model writes fields of that text,
and a field is not allowed to decide which line is the verdict.

Rules (after run_one, given all gates green):
  - verdict.json's severity is high (🔴 BLOCK) → POST too: the reviewer who triggered it must
    see the findings (still advisory, not a merge gate); a warning annotation flags it
  - otherwise (✅ / ⚠️ / ⏸) → POST: post the verdict as a PR review
  - no verdict.json                  → SKIP: the card was not written by _panel.py
  - already posted (same head SHA, by marker) → SKIP: do not repost
  - PR already merged/closed         → SKIP: a post-merge follow-up should not go as a PR review
Publishing identity = the owner of ATOM_BOT_TOKEN(_FILE), named by ATOM_BOT_LOGIN. Dry-run by default; --post actually posts.

A marker line is embedded at the end of the review summary for followup/dedup:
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
REPO = os.environ.get("GITHUB_REPOSITORY", "ROCm/ATOM")  # neither a secret nor machine-specific
BOT = _identity.login()  # see _identity: the account is configuration, not a constant


def _token():
    t = os.environ.get("ATOM_BOT_TOKEN")
    if t:
        return t.strip()
    tf = os.environ.get("ATOM_BOT_TOKEN_FILE")
    if tf:
        try:
            m = re.findall(
                r"(?:ghp_|github_pat_)[A-Za-z0-9_]+",
                pathlib.Path(tf).read_text(encoding="utf-8"),
            )
            if m:
                return m[-1]
        except OSError:
            pass
    try:
        with open(os.path.expanduser("~/.git-credentials"), encoding="utf-8") as fh:
            for line in fh:
                if "github.com" in line and ":" in line:
                    return (
                        line.split("://", 1)[1].split("@")[0].split(":", 1)[1].strip()
                    )
    except OSError:
        pass
    return ""


TOK = _token()
# True when the token came from ~/.git-credentials rather than ATOM_BOT_TOKEN(_FILE).
# preflight.sh checks the configured path's identity and skips this one entirely, so a
# hand-run --post on the runner would publish as the credentials' owner while the dedup
# marker and the identity line name ATOM_BOT_LOGIN's account. The review lands under the
# wrong name AND the marker claims a head was reviewed by an account that never posted,
# so the bot later SKIPs that head -- a review silently never published.
TOK_IS_FALLBACK = bool(TOK) and not (
    os.environ.get("ATOM_BOT_TOKEN") or os.environ.get("ATOM_BOT_TOKEN_FILE")
)


def _api(path, method="GET", body=None):
    cmd = ["curl", "-s", "-m", "25", "-X", method]
    if TOK:
        cmd += ["-H", f"Authorization: token {TOK}"]
    cmd += ["-H", "Accept: application/vnd.github+json"]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(body)]
    cmd.append(f"https://api.github.com/repos/{REPO}/{path}")
    try:
        return json.loads(
            subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
            or "null"
        )
    except (json.JSONDecodeError, OSError):
        return None


def _api_raw(path, accept):
    """Same call as _api but returns the body unparsed (used for the .diff media type)."""
    cmd = ["curl", "-s", "-m", "25"]
    if TOK:
        cmd += ["-H", f"Authorization: token {TOK}"]
    cmd += ["-H", f"Accept: {accept}", f"https://api.github.com/repos/{REPO}/{path}"]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    except OSError:
        return ""


def head_sha(pr):
    try:
        d = json.loads(
            (REPORTS / f"PR-{pr}" / "pr_meta.json").read_text(encoding="utf-8")
        )
        return d.get("headRefOid") or (d.get("head") or {}).get("sha") or ""
    except (OSError, json.JSONDecodeError):
        return ""


def verdict(pr):
    """reports/PR-<pr>/verdict.json as _panel.py wrote it, or None."""
    try:
        return _panel.read_json(REPORTS / f"PR-{pr}" / _panel.VERDICT)
    except _panel.PanelError:
        return None


def severity(v):
    """'high' | 'ok': the severity _panel.py computed, never read from the card's text."""
    return "high" if v.get("severity") == "high" else "ok"


# ---------------------------------------------------------------- anchoring

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
# How much of a finding's problem the summary index shows. Long enough to recognise the
# finding, short enough that the index stays one line per entry.
CLAUSE = 110
# GitHub refuses a review body over 65536 characters, and with it the whole review.
BODY_CAP = 60000


def pr_diff(pr):
    """The PR's unified diff: archived next to the report if run_one left one, else fetched."""
    f = REPORTS / f"PR-{pr}" / "pr.diff"
    if f.is_file():
        return f.read_text(encoding="utf-8", errors="replace")
    return _api_raw(f"pulls/{pr}", "application/vnd.github.v3.diff") or ""


def commentable(diff_text):
    """-> {path: {new_line, ...}} -- the RIGHT-side lines a review comment may attach to,
    from git's hunk headers: GitHub rejects a comment on any other line.

    A finding about context code the PR does not touch simply cannot be anchored. That
    is correct, not a failure.
    """
    out, path, new = {}, None, 0
    # The final newline terminates the last line; it does not introduce an empty one. Keeping
    # it would invent a commentable line one past the end of the last hunk -- and a comment on
    # a line that is not in the diff is rejected by the API, taking the whole review with it.
    if diff_text.endswith("\n"):
        diff_text = diff_text[:-1]
    for ln in diff_text.split("\n"):
        if ln.startswith("diff --git "):
            path, new = None, 0
            continue
        if ln.startswith("+++ "):
            p = ln[4:].strip()
            path = p[2:] if p.startswith("b/") else (None if p == "/dev/null" else p)
            continue
        m = HUNK.match(ln)
        if m:
            new = int(m.group(1))
            continue
        if path is None or not new:
            continue
        # Added and context lines exist on the right side and carry a new-file line number;
        # deletions and the "\ No newline" marker do not.
        if ln.startswith("+") or ln.startswith(" ") or ln == "":
            out.setdefault(path, set()).add(new)
            new += 1
    return out


def anchor_for(finding, cmap):
    """-> (path, line) the finding is attached to, or None: verdict.json's own `file`
    and `line`, when that line is in the diff. Nothing is read out of the finding's text,
    so a problem that mentions another `path:line` cannot move the comment."""
    path, line = finding.get("file"), finding.get("line")
    if type(line) is int and line in cmap.get(path, ()):
        return path, line
    return None


def permalink(finding):
    """A blob URL pinned to the commit `_panel.py` found the line in (`at`), or None.
    Pinned, not a branch: a branch link drifts off the code it was written about."""
    at, line = finding.get("at"), finding.get("line")
    if not at or type(line) is not int:
        return None
    return f"https://github.com/{REPO}/blob/{at}/{urllib.parse.quote(finding['file'])}#L{line}"


def clause(finding):
    """The finding's problem, cut to CLAUSE characters at a word, escaped."""
    s = finding["problem"]
    if len(s) > CLAUSE:
        s = s[:CLAUSE].rsplit(" ", 1)[0] + "…"
    return _panel.esc(s)


def build_review(pr, v, diff_text, sha, anchored=True):
    """-> the exact body of POST /pulls/{pr}/reviews, from the verdict `v`.

    event is always COMMENT. This bot is advisory: APPROVE or REQUEST_CHANGES would make it a
    merge gate and would change what the workflow's permissions mean. With `anchored`
    False (GitHub refused the anchored review) every finding goes in the summary.
    """
    cmap = commentable(diff_text) if anchored else {}
    comments, index, loose = [], [], []
    for f in v["findings"]:
        a = anchor_for(f, cmap)
        if a:
            comments.append({"path": a[0], "line": a[1], "side": "RIGHT", "body": f["text"]})
            index.append(f"- `{_panel.esc(a[0])}:{a[1]}` — {clause(f)}")
        else:
            # The URL alone on its own line: GitHub expands a bare blob permalink into the
            # code it points at only when nothing shares the line with it.
            loose.append("\n\n".join(x for x in (f["text"], permalink(f)) if x))
    # The verdict with its count first (REVIEW.md), then the one bold sentence saying what
    # the PR does. Coverage says whether the findings are all of them; Scope names the
    # head the review read and its diff stat; Panel says who voted. All of it is
    # verdict.json's, the same data card.md was rendered from.
    head = [v["review"], f"**{v['what']}**"]
    lines = [v.get("coverage"), v.get("scope"), v["validation"], *v.get("notes", [])]
    head += [x for x in lines if x]
    if not anchored and v["findings"]:
        head.append(
            "_GitHub refused this review with its findings attached to their lines, "
            "so every finding is below instead._"
        )
    tail = []
    if index:
        # Without it a reader of the summary alone cannot tell whether findings exist
        # elsewhere or none do.
        tail.append(
            f"**{len(index)} finding(s) posted inline, on the lines they are about:**\n"
            + "\n".join(index)
        )
    elif loose and anchored:
        tail.append(
            f"**0 of {len(loose)} finding(s) could be anchored to a line in this diff** "
            "— each is stated in full above. A finding anchors when its line is inside "
            "this diff's hunks."
        )
    tail.append(f"<!-- {BOT} review pr={pr} head={sha} -->")
    if v.get("carry"):
        # The open findings, for the next round to read with json.loads (_scope.py).
        tail.append(_panel.carry_line(v["carry"]))
    return {
        "event": "COMMENT",
        "commit_id": sha,
        "body": capped(pr, head, loose, tail),
        "comments": comments,
    }


def capped(pr, head, loose, tail):
    """The summary under BODY_CAP: findings that do not fit are cut from the end, and a
    line says how many and where they are, so a long review is not refused whole."""
    cut = 0
    while True:
        shown = loose[: len(loose) - cut]
        note = (
            [f"**{cut} more finding(s) are not shown:** this review would pass GitHub's "
             f"65536-character limit; the card this run archived on the runner "
             f"(reports/PR-{pr}/card.md) has every one."]
            if cut
            else []
        )
        body = "\n\n".join(head + (["\n\n".join(shown)] if shown else []) + note + tail)
        if len(body) <= BODY_CAP or not shown:
            return body
        cut += 1


def review_payload(pr, anchored=True):
    return build_review(pr, verdict(pr), pr_diff(pr), head_sha(pr), anchored)


def already_posted(pr, sha):
    """Whether this bot already posted for this head (by marker).

    Both endpoints: the marker used to ride in an issue comment and now rides in a review
    summary, so a dedup check that only reads one of them would repost over the old runs.
    Every identity this bot has spoken as counts -- a review that was posted does not
    become un-posted because the account changed (see _identity).
    """
    marks = _identity.markers(pr, sha)
    for ep in (f"issues/{pr}/comments?per_page=100", f"pulls/{pr}/reviews?per_page=100"):
        cs = _api(ep)
        if isinstance(cs, list) and any(
            any(m in (c.get("body") or "") for m in marks) for c in cs
        ):
            return True
    return False


def decide(pr):
    """-> (action, reason). action in POST | HOLD | SKIP."""
    if verdict(pr) is None:
        return "SKIP", (
            f"reports/PR-{pr}/verdict.json does not exist or is unreadable (run run_one "
            "first; only _panel.py writes it)"
        )
    pull = _api(f"pulls/{pr}")
    if isinstance(pull, dict) and (
        pull.get("merged_at") or pull.get("state") != "open"
    ):
        state = "merged" if pull.get("merged_at") else pull.get("state")
        return (
            "SKIP",
            f"PR already {state} (post-merge follow-up, should not go as a PR review)",
        )
    sha = head_sha(pr)
    if sha and already_posted(pr, sha):
        return "SKIP", f"same head {sha[:9]} already posted (marker hit)"
    # Post the card for EVERY verdict, including 🔴: the reviewer who asked for the review must
    # see it, and 🔴 is exactly what they most need to see. It stays advisory (the Review line
    # says so) and never gates merge; main() adds a warning annotation for the 🔴 ones.
    return "POST", "postable"


def post_identity_ok():
    """-> (ok, message). Whether the token about to post belongs to BOT.

    Only enforced on the ~/.git-credentials fallback, because that is the path
    preflight.sh does not cover. Fail-closed: posting under a mismatched identity
    is not recoverable -- the marker it writes makes the bot skip that head later.
    """
    if not TOK_IS_FALLBACK:
        return True, ""
    who = (_api("user") or {}).get("login") or ""
    if who.lower() == BOT.lower():
        return True, ""
    return False, (
        f"the token came from ~/.git-credentials and belongs to {who or '<unknown>'}, "
        f"but ATOM_BOT_LOGIN says {BOT}. Posting would publish under the wrong account "
        f"and write a {BOT} dedup marker for a review {BOT} never made, so the bot would "
        f"skip this head later. Set ATOM_BOT_TOKEN, or set ATOM_BOT_LOGIN={who}."
    )


def do_post(pr):
    """Post the card as a review. Only ever reached from main() under --post."""
    ok, why = post_identity_ok()
    if not ok:
        return False, why
    # A review is all-or-nothing: GitHub rejects the whole call -- summary included -- if
    # any one comments[] entry names a line it will not accept. The anchors come from the
    # diff's own hunks, but an off-by-one there would lose the entire review, so: try
    # anchored, and if that is refused, send the same review with every finding in the
    # summary. Same endpoint and the same single call site either way.
    for anchored in (True, False):
        payload = review_payload(pr, anchored)
        assert payload["event"] == "COMMENT", "this bot never approves or requests changes"
        r = _api(f"pulls/{pr}/reviews", method="POST", body=payload)
        if isinstance(r, dict) and r.get("html_url"):
            n = len(payload["comments"])
            how = "" if anchored else "  [ANCHORS REFUSED -- folded into summary]"
            return True, (
                f'{r["html_url"]}  ({n} inline, '
                f'{len(payload["body"])} chars in summary){how}'
            )
        if not payload["comments"]:
            break  # nothing was anchored; the summary itself was refused
    return False, str(r)[:200]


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
        help="print the exact JSON that would be POSTed to /pulls/<pr>/reviews (never posts)",
    )
    a = ap.parse_args(argv)
    print(
        f'=== publish gate  [{"POST" if a.post else "DRY-RUN"}]  identity={BOT}  repo={REPO} ==='
    )
    posted, failed = [], []
    for pr in a.prs:
        action, reason = decide(pr)
        if action == "POST" and a.post:
            ok, info = do_post(pr)
            print(f'  #{pr}: POST -> {"✅ "+info if ok else "❌ "+info}')
            (posted if ok else failed).append(pr)
            if ok and severity(verdict(pr)) == "high":
                # extra signal in the checks UI; the card itself is already posted as a comment
                print(f"::warning title={BOT} HIGH RISK::PR #{pr} — review flags HIGH RISK (advisory, not a merge gate)")
        else:
            print(f"  #{pr}: {action} — {reason}")
        if a.payload and verdict(pr) is not None:
            print(json.dumps(review_payload(pr), indent=2, ensure_ascii=False))
    if failed:
        print(f"  ❌ failed to post: {failed}")
        # Exit non-zero, or a review that was refused is indistinguishable from one
        # that went up. The refusal this most likely is -- a token that may post issue
        # comments but not create reviews -- would otherwise be invisible to the caller
        # on every single run, and the card would be lost each time while the step
        # stayed green. The API message is printed above; this makes someone read it.
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
