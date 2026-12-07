# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Post a collected verdict to the PR as one review, as the bot, through `gh api`.

The input is reports/PR-<pr>/verdict.json alone, as _panel.py's gate wrote it and
_collect.py copied it. The review's event is COMMENT, never APPROVE or REQUEST_CHANGES:
the bot is advisory. Each finding on a line of the head is an inline comment at its
`file` and `line`; GitHub refuses the whole review (HTTP 422) when one of those lines is
not in the diff, and when the review is refused it is posted again with every finding in the summary,
each linked to its line. The PR text and a finding at the base tip are always in the
summary.

  - no verdict.json        -> SKIP when run_one.sh stopped at a head already reviewed
                              (_collect.py reviewed); else FAIL
  - PR merged or closed    -> SKIP
  - already reviewed       -> SKIP: the bot's newest submitted review is on this head
                              (_scope.reviewed, the rule fetch.sh decided it by)
  - otherwise              -> POST

gh authenticates with GH_TOKEN, which must be ATOM_BOT_LOGIN's (_identity): checked with
GitHub before anything is posted. Dry run by default; --post posts. A FAIL, or a post
that fails, exits non-zero.
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.parse

import _collect
import _identity
import _panel
import _scope

REPORTS = _collect.REPORTS
REPO = os.environ.get("GITHUB_REPOSITORY", "ROCm/ATOM")
BOT = _identity.login()
# How much of a finding's problem the summary index shows: enough to recognise it.
CLAUSE = 110


class GhError(Exception):
    """gh failed; the message is what it said, `status` GitHub's HTTP status (the
    "status" field of the JSON error body gh api prints), or None when there was none.
    """

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def gh(path, method="GET", body=None, paginate=False):
    """GitHub's REST answer for `path`, parsed. `paginate`: every page, one list."""
    cmd = ["gh", "api", "-X", method]
    if paginate:
        cmd += ["--paginate", "--slurp"]
    if body is not None:
        cmd += ["--input", "-"]
    proc = subprocess.run(
        [*cmd, path],
        input=json.dumps(body) if body is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        try:
            answer = json.loads(proc.stdout)
        except ValueError:
            answer = None
        status = answer.get("status") if isinstance(answer, dict) else None
        raise GhError(f"gh api {method} {path}: {err[:300]}", status)
    data = json.loads(proc.stdout or "null")
    if paginate:
        return [row for page in data for row in page]
    return data


def verdict(pr):
    """reports/PR-<pr>/verdict.json as _panel.py wrote it, or None."""
    try:
        return _panel.read_json(REPORTS / f"PR-{pr}" / _panel.VERDICT)
    except _panel.PanelError:
        return None


def threadable(finding):
    """Whether a finding may be an inline comment: a line of a file at the head."""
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
    # A path git printed as bytes that are not UTF-8 holds surrogates: quote its bytes.
    path = urllib.parse.quote(finding["file"], errors="surrogateescape")
    return f"https://github.com/{REPO}/blob/{at}/{path}#L{line}"


def clause(finding):
    """The finding's problem, cut to CLAUSE characters at a word, a code span."""
    return _panel.code(_panel.short(finding["problem"], CLAUSE))


class TooLong(Exception):
    """The review body passes BODY_CAP with everything cuttable cut."""


def build_body(pr, v, inline, loose):
    """The review summary: the head lines (_panel.head_lines), every finding that is not
    inline in full with its permalink, an index of the inline ones, and the end no cut
    may drop (_panel.uncuttable: still open, closed, the marker, the block)."""
    # The URL alone on its own line: GitHub expands a bare blob permalink into the code.
    shown = ["\n\n".join(x for x in (f["text"], permalink(f)) if x) for f in loose]
    index = [
        "- " + _panel.code(f"{f['file']}:{f['line']}") + f" — {clause(f)}"
        for f in inline
    ]
    return capped(pr, _panel.head_lines(v), shown, index, _panel.uncuttable(v))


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
        more = [f"- … and {unlisted} more, each on its line"] if unlisted else []
        parts.append(
            f"**{len(index)} finding(s) posted inline, on the lines they are about:**\n"
            + "\n".join(listed + more)
        )
    return "\n\n".join([*parts, end])


def capped(pr, head, shown, index, end):
    """The summary under BODY_CAP: full findings are cut from the end first, then the
    index of the inline ones. TooLong when even that leaves it over."""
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


def payload(pr, v, inline_ok=True):
    """The review as POST /pulls/<pr>/reviews takes it; with `inline_ok` False every
    finding is in the summary."""
    inline = [f for f in v["findings"] if inline_ok and threadable(f)]
    loose = [f for f in v["findings"] if f not in inline]
    return {
        "commit_id": v["head"],
        "event": "COMMENT",
        "body": build_body(pr, v, inline, loose),
        "comments": [
            {"path": f["file"], "line": f["line"], "side": "RIGHT", "body": f["text"]}
            for f in inline
        ],
    }


def decide(pr, v):
    """-> (POST | SKIP | FAIL, reason)."""
    if v is None:
        try:
            rec = _panel.read_json(REPORTS / f"PR-{pr}" / _collect.REVIEWED)
        except _panel.PanelError:
            return "FAIL", "no verdict.json: the run made no verdict; nothing is posted"
        return "SKIP", f"head {str(rec.get('head'))[:9]} is already reviewed by {BOT}"
    pull = gh(f"repos/{REPO}/pulls/{pr}")
    if pull.get("merged_at") or pull.get("state") != "open":
        return "SKIP", "the PR is merged or closed"
    if _scope.reviewed(
        v["head"], gh(f"repos/{REPO}/pulls/{pr}/reviews", paginate=True)
    ):
        return "SKIP", f"head {v['head'][:9]} is already reviewed by {BOT}"
    return "POST", "postable"


def post(pr, v):
    """Post `v` as one review; -> its URL. With inline comments first; when GitHub
    refuses that review as unprocessable (HTTP 422: a line not in the diff), once more
    with every finding in the summary; any other failure is not retried."""
    who = gh("user").get("login")
    if not _identity.is_bot(who):
        raise GhError(
            f"the token belongs to {who}, but ATOM_BOT_LOGIN says {BOT}; nothing is "
            "posted (set ATOM_BOT_LOGIN to the token's owner, or use its token)"
        )
    path = f"repos/{REPO}/pulls/{pr}/reviews"
    full = payload(pr, v)
    if not full["comments"]:
        return gh(path, "POST", full)["html_url"]
    try:
        return gh(path, "POST", full)["html_url"]
    except GhError as exc:
        if exc.status != "422":
            raise
        print(
            f"  #{pr}: GitHub refused the inline review ({exc}); posting it all in the summary"
        )
        return gh(path, "POST", payload(pr, v, inline_ok=False))["html_url"]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("pr", help="PR number")
    ap.add_argument("--post", action="store_true", help="post; default is a dry run")
    ap.add_argument(
        "--payload", action="store_true", help="print the review it would post"
    )
    a = ap.parse_args(argv)
    print(f"=== publish [{'POST' if a.post else 'DRY-RUN'}] as {BOT} on {REPO} ===")
    pr = a.pr
    # What this prints quotes the verdict (the PR's paths, the findings): in the job
    # log, none of it is a workflow command.
    with _panel.commands_stopped():
        v = verdict(pr)
        try:
            action, reason = decide(pr, v)
            if action == "POST" and a.post:
                reason = post(pr, v)
            if a.payload and v is not None:
                print(json.dumps(payload(pr, v), indent=2, ensure_ascii=False))
        except (GhError, TooLong) as exc:
            action, reason = "FAIL", str(exc)
        print(f"  #{pr}: {action} — {reason}")
    return 1 if action == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
