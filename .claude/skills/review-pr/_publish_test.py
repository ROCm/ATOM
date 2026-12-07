# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What must not regress in _publish.py, against a fake GitHub.

  1. The --post closure: dry-run reaches no write, and the review is event COMMENT.
  2. GitHub decides each anchor. A finding on a line of the head becomes one thread at
     verdict.json's own `file` and `line`; GitHub takes it or refuses it, and a refused
     one goes in the summary with its permalink. Nothing here reads a diff: the fake
     takes exactly the lines it was told are in the diff, whatever their text. A finding
     at the base tip and the PR text are never threads.
  3. Nothing is left half-posted: a refusal after the pending review opens deletes it,
     and the step exits non-zero; a submit whose answer is not a submitted review is
     read back by its id first, and only a review still pending is deleted.
  4. Identity: the token must be ATOM_BOT_LOGIN's account, per GitHub, before anything
     is opened, and it reaches curl on stdin, never on its command line.
  5. "Already reviewed" is decided from GitHub's structured fields of the bot's own
     reviews, every page of them, by the rule fetch.sh decided it with before any
     agent ran (_scope.reviewed: the newest is on this head); no text decides it. A
     head the PR returns to is posted. What cannot be read -- the PR's
     state, a page of its reviews, a review's threads twice -- posts nothing, exits
     non-zero and leaves the status _notify.py reports.

What is posted comes from verdict.json, which _panel.py writes; card.md is the archive.
Nothing here touches the network: _api and _graphql are the fake's in every test.
"""

import datetime
import json
import pathlib
import subprocess
import sys
import urllib.parse

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _collect
import _identity
import _panel
import _publish
import _scope

AT = "c" * 40
BASE = "b" * 40
HEAD = "d" * 40


def row(file, line, sev, problem, i, side="head"):
    f = {"id": f"r1.1.{i}", "file": file, "side": side, "line": line, "sev": sev}
    f.update(problem=problem, action="**Author must** fix it.", missed=False)
    f.update({"class": "K3", "at": None if file in _panel.PR_TEXT else AT})
    if side == "base":
        f["at"] = BASE
    return dict(f, text=_panel.finding_line(f))


def verdict(findings, review="Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit", **kw):
    """A verdict.json as _panel.py writes it, with these findings."""
    v = {
        "pr": 9999,
        "head": HEAD,
        "verdict": "needs_work",
        "severity": "ok",
        "review": review,
        "what": "One-sentence summary of what the PR does.",
        "coverage": "Coverage: 2 files / 66 added lines -- within one review pass",
        "scope": None,
        "validation": "Validation: NOT RUN -- ships no test target",
        "notes": ["Panel: 1 finder(s); 1 of 1 verifier seat(s) voted (v1), 1 needed"],
        "findings": [row(*f, i) for i, f in enumerate(findings, 1)],
        "carry": None,
    }
    v.update(kw)
    return v


FINDINGS = [
    ("atom/model_ops/moe.py", 23, "warn", "imports `_FLYDSL_USE_HERD`, not exported."),
    ("elsewhere.py", 900, "nit", "is context code nowhere near this diff."),
    ("PR body", None, "warn", "says every caller is updated; moe.py:22 is not."),
]
VERDICT = verdict(FINDINGS)


class FakeGitHub:
    """GitHub's side: which (path, line) take a thread -- the diff's, as only GitHub
    knows them -- who the token belongs to, and what it answers each call. Lists come
    a page at a time; a thread is added to the review whose GraphQL node id is given,
    and to no other; only a pending review can be deleted."""

    def __init__(self, lines=(("atom/model_ops/moe.py", 23),), login="aiter-bot"):
        self.lines, self.login = set(lines), login
        self.calls, self.reviews, self.comments = [], [], []
        self.pull = {"state": "open", "head": {"sha": HEAD}}
        self.open_answer = {"id": 5, "node_id": "PRR_5"}
        self.submit_answer = {
            "html_url": "https://github.com/x/pull/9999#review-5",
            "state": "COMMENTED",
        }
        # GET of review 5 after a submit answer that is not a submitted review: the
        # answers in order, then the last one again.
        self.review_back = [{"message": "Not Found"}]
        self.added, self.lost, self.unreadable, self.flaky = [], set(), set(), set()
        # Thread bodies whose mutation never reaches GitHub and whose answer is lost.
        self.dropped = set()
        # Read-backs that do not come back, the first n of them.
        self.readback_fails = 0

    def page(self, rows, path):
        url = urllib.parse.urlsplit(path)
        args = dict(urllib.parse.parse_qsl(url.query))
        if url.path in self.unreadable:
            return {"message": "Server Error"}
        n, size = int(args["page"]), int(args["per_page"])
        return list(rows[(n - 1) * size : n * size])

    def api(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        if path == "pulls/9999":
            return self.pull
        if method == "GET" and path.startswith("pulls/9999/reviews?"):
            return self.page(self.reviews, path)
        if method == "GET" and path.startswith("issues/9999/comments?"):
            return self.page(self.comments, path)
        if (method, path) == ("POST", "pulls/9999/reviews"):
            return self.open_answer
        if (method, path) == ("POST", "pulls/9999/reviews/5/events"):
            return self.submit_answer
        if (method, path) == ("GET", "pulls/9999/reviews/5"):
            answer = self.review_back[0]
            self.review_back = self.review_back[1:] or self.review_back
            return answer
        if method == "DELETE":
            rid = int(pathlib.PurePosixPath(path).name)
            known = {r.get("id"): r for r in self.reviews}
            if (
                rid != self.open_answer.get("id")
                and known.get(rid, {}).get("state") != "PENDING"
            ):
                return {"message": "Can not delete a non-pending pull request review"}
            return None
        raise AssertionError(f"unexpected call {method} {path}")

    def user(self):
        """GET /user: whose token this is."""
        self.calls.append(("GET", "/user", None))
        return {"login": self.login}

    def graphql(self, query, variables):
        if "path" not in variables:  # the review's threads, read back, 100 a page
            self.calls.append(("READBACK", variables["review"], variables))
            if self.readback_fails:
                self.readback_fails -= 1
                return None
            nodes = [a for a in self.added if variables["review"] == a["review"]]
            start = int(variables["after"] or 0)
            more = start + 100 < len(nodes)
            info = {
                "hasNextPage": more,
                "endCursor": str(start + 100) if more else None,
            }
            page = {"nodes": nodes[start : start + 100], "pageInfo": info}
            return {"data": {"node": {"comments": page}}}
        self.calls.append(("GRAPHQL", variables["path"], variables))
        if variables["review"] != self.open_answer["node_id"]:
            return {"data": None, "errors": [{"type": "NOT_FOUND", "path": ["node"]}]}
        if variables["body"] in self.dropped:
            return None  # never added, and no answer either
        where = (variables["path"], variables["line"])
        if where in self.lines:
            self.added.append(
                {
                    "review": variables["review"],
                    "path": where[0],
                    "line": where[1],
                    "body": variables["body"],
                }
            )
            if where in self.lost:
                return None  # added, and the answer lost on the way back
            if where in self.flaky:  # added, and an error that names no field
                return {"errors": [{"type": "RATE_LIMITED", "message": "slow down"}]}
            made = {"thread": {"id": "PRRT_1"}}
            return {"data": {"addPullRequestReviewThread": made}}
        if where in self.lost:
            return None  # not added, and no answer either
        return {
            "data": {"addPullRequestReviewThread": None},
            "errors": [
                {
                    "type": "UNPROCESSABLE",
                    "path": ["addPullRequestReviewThread"],
                    "message": "Line could not be resolved",
                }
            ],
        }

    def writes(self):
        return [c for c in self.calls if c[0] in ("POST", "DELETE", "GRAPHQL")]

    def submitted(self):
        return next(c[2] for c in self.calls if c[1] == "pulls/9999/reviews/5/events")

    def threads(self):
        return [(c[2]["path"], c[2]["line"]) for c in self.calls if c[0] == "GRAPHQL"]


def write_report(d, v):
    (d / "verdict.json").write_text(json.dumps(v), encoding="utf-8")
    (d / "card.md").write_text(_panel.render_card(v), encoding="utf-8")


@pytest.fixture
def report(tmp_path, monkeypatch):
    d = tmp_path / "PR-9999"
    d.mkdir()
    write_report(d, VERDICT)
    monkeypatch.setattr(_publish, "REPORTS", tmp_path)
    monkeypatch.setattr(_publish, "TOK", "ghp_test")
    monkeypatch.setattr(_publish, "BOT", "aiter-bot")
    return d


@pytest.fixture
def gh(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(_publish, "_api", fake.api)
    monkeypatch.setattr(_publish, "_graphql", fake.graphql)
    monkeypatch.setattr(_publish, "_user", fake.user)
    return fake


@pytest.fixture(autouse=True)
def _no_workflow_workspace(monkeypatch):
    """Every case runs as by hand, whatever job runs it. In a workflow GITHUB_WORKSPACE is
    the checkout, and report_failure writes its status file there: selftest.sh's git-status
    check found one left by a case that posts nothing. A case that wants it sets its own.
    """
    monkeypatch.delenv("GITHUB_WORKSPACE", raising=False)


def post(gh_fake):
    rc = _publish.main(["9999", "--post"])
    return rc, gh_fake.submitted()["body"] if rc == 0 else None


# ------------------------------------------------------------ the --post closure


def test_dry_run_reaches_no_write(report, gh, capsys):
    assert _publish.main(["9999"]) == 0
    assert gh.writes() == []
    assert "POST — postable" in capsys.readouterr().out


def test_payload_flag_alone_still_posts_nothing(report, gh, capsys):
    _publish.main(["9999", "--payload"])
    assert gh.writes() == []
    plan = _publish.plan("9999", VERDICT)
    shown = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    out = capsys.readouterr().out
    assert shown in out, "--payload prints the plan"
    # ...where no line of it is a workflow command: between ::stop-commands:: and the
    # token that resumes them.
    lines = out.splitlines()
    token = lines[1].removeprefix("::stop-commands::")
    assert len(token) == 32 and lines[-1] == f"::{token}::"
    assert out.index(lines[1]) < out.index(shown) < out.rindex(lines[-1])
    assert plan["event"] == "COMMENT" and plan["commit_id"] == HEAD
    assert [(t["path"], t["line"]) for t in plan["threads"]] == [
        ("atom/model_ops/moe.py", 23),
        ("elsewhere.py", 900),
    ]


def test_post_opens_a_pending_review_adds_threads_and_submits_a_comment(report, gh):
    rc, _ = post(gh)
    assert rc == 0
    opened = next(c for c in gh.calls if c[:2] == ("POST", "pulls/9999/reviews"))
    assert opened[2] == {"commit_id": HEAD}, "pending: no event, at the voted head"
    assert gh.submitted()["event"] == "COMMENT"
    kinds = [c[0] for c in gh.writes()]
    assert kinds == ["POST", "GRAPHQL", "GRAPHQL", "POST"]
    assert [c[2]["review"] for c in gh.calls if c[0] == "GRAPHQL"] == [
        "PRR_5"
    ] * 2, "a thread goes on the review GitHub opened, by its GraphQL node id"


def test_a_thread_offered_by_the_rest_id_lands_nowhere(report, gh):
    """GitHub's GraphQL takes the review's node id, never its REST id: with the REST
    id the fake, as GitHub, adds no thread, and the finding goes in the summary."""
    gh.open_answer = {"id": 5, "node_id": "PRR_5"}
    real = _publish.add_thread
    _publish.add_thread = lambda node, f: real(5, f)
    try:
        _, body = post(gh)
    finally:
        _publish.add_thread = real
    assert gh.added == [] and "finding(s) posted inline" not in body


def test_a_lost_answer_is_read_back_so_nothing_posts_twice(report, gh):
    """GitHub added the thread and the answer was lost: the review's threads are read
    back, the finding is inline, and it is not stated again in the summary."""
    gh.lost = {("atom/model_ops/moe.py", 23)}
    _, body = post(gh)
    assert len(gh.added) == 1 and "1 finding(s) posted inline" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1
    assert [c[0] for c in gh.calls if c[0] == "READBACK"] == ["READBACK"]


def test_an_error_that_is_not_a_refusal_is_read_back_too(report, gh):
    """Only GitHub's error on the mutation's own field refuses the line; any other
    error is no answer about it, and the thread it may have added is read back."""
    gh.flaky = {("atom/model_ops/moe.py", 23)}
    _, body = post(gh)
    assert len(gh.added) == 1 and "1 finding(s) posted inline" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1


def test_the_read_back_reads_every_page_of_the_reviews_threads(report, gh):
    """The thread whose answer was lost is the review's 151st: it is found on the
    second page, so it is inline and not in the summary too."""
    other = {"review": "PRR_5", "path": "x.py", "line": 1, "body": "other"}
    gh.added = [dict(other, line=i) for i in range(1, 151)]
    gh.lost = {("atom/model_ops/moe.py", 23)}
    _, body = post(gh)
    assert "1 finding(s) posted inline" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1
    assert [c[2]["after"] for c in gh.calls if c[0] == "READBACK"] == [None, "100"]


def test_a_read_back_that_does_not_come_back_is_asked_again(report, gh):
    gh.lost, gh.readback_fails = {("atom/model_ops/moe.py", 23)}, 1
    _, body = post(gh)
    assert "1 finding(s) posted inline" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1


def test_a_thread_nobody_can_place_submits_nothing(report, gh, capsys):
    """Its answer lost and both read-backs too: whether it is inline is unknown, so
    neither the summary nor the review goes up -- nothing posted twice, or half."""
    gh.lost, gh.readback_fails = {("atom/model_ops/moe.py", 23)}, 2
    assert _publish.main(["9999", "--post"]) == 1
    assert not [c for c in gh.calls if c[1] == "pulls/9999/reviews/5/events"]
    assert ("DELETE", "pulls/9999/reviews/5", None) in gh.calls
    assert "nothing was submitted" in capsys.readouterr().out


def test_a_lost_answer_for_a_thread_never_added_goes_in_the_summary(report, gh):
    gh.lines, gh.lost = set(), {("atom/model_ops/moe.py", 23)}
    _, body = post(gh)
    assert gh.added == [] and _panel.esc("imports `_FLYDSL_USE_HERD`") in body


def test_a_read_back_matches_the_body_not_only_the_file_and_line(report, gh):
    """Two findings on one file:line: the first is a thread; the second's mutation is
    lost before GitHub adds it. The read-back holds the first thread alone at that
    line, which is not the second finding, so the second goes in the summary."""
    moe = "atom/model_ops/moe.py"
    v = verdict(
        [
            (moe, 23, "warn", "imports `_FLYDSL_USE_HERD`, not exported."),
            (moe, 23, "warn", "drops the `num_local_experts` guard."),
        ]
    )
    write_report(report, v)
    gh.dropped = {v["findings"][1]["text"]}
    _, body = post(gh)
    assert [(a["path"], a["line"]) for a in gh.added] == [(moe, 23)]
    assert [c[0] for c in gh.calls if c[0] == "READBACK"] == ["READBACK"]
    assert "1 finding(s) posted inline" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1
    assert _panel.esc("drops the `num_local_experts` guard.") in body


def test_a_refusal_is_not_read_back(report, gh):
    """GitHub's error on the mutation is its answer: no read-back for a refused line."""
    gh.lines = set()
    post(gh)
    assert not [c for c in gh.calls if c[0] == "READBACK"]


# ------------------------------------------------------------ GitHub decides


def test_github_decides_which_findings_are_threads(report, gh):
    """moe.py:23 is a line of the diff and becomes a thread; elsewhere.py:900 is not,
    GitHub refuses it, and it is stated in the summary with its permalink."""
    _, body = post(gh)
    assert gh.threads() == [("atom/model_ops/moe.py", 23), ("elsewhere.py", 900)]
    assert (
        "- `atom/model_ops/moe.py:23` — " + _panel.esc("imports `_FLYDSL_USE_HERD`")
        in body
    )
    assert "1 finding(s) posted inline" in body
    assert _panel.esc("is context code nowhere near this diff.") in body
    assert f"/blob/{AT}/elsewhere.py#L900" in body


def test_a_line_whose_text_starts_like_a_diff_header_is_any_other_line(report, gh):
    """No diff is parsed here, so an added line reading `++ x` is not misread: GitHub
    says whether line 2 of doc.md is in the diff."""
    gh.lines = {("doc.md", 2)}
    write_report(report, verdict([("doc.md", 2, "warn", "the ++ counter is wrong.")]))
    _, body = post(gh)
    assert gh.threads() == [("doc.md", 2)]
    assert "1 finding(s) posted inline" in body


def test_the_thread_is_at_the_findings_own_file_and_line(report, gh):
    text = "moe.py:23 is fine, the bug is at docs/notes.md:101"
    write_report(report, verdict([("atom/model_ops/moe.py", 23, "warn", text)]))
    post(gh)
    sent = next(c[2] for c in gh.calls if c[0] == "GRAPHQL")
    assert (sent["path"], sent["line"]) == ("atom/model_ops/moe.py", 23)
    assert sent["body"] == _publish.verdict("9999")["findings"][0]["text"]


def test_a_base_side_finding_is_never_a_thread_and_links_the_base_tip(report, gh):
    """A K3 caller the base gained is no line of the PR's head: it is not offered to
    GitHub at the head's line of the same number, and its link is at the base tip."""
    base_row = row(
        "atom/model_ops/moe.py", 23, "warn", "a caller main gained.", 1, "base"
    )
    write_report(report, dict(VERDICT, findings=[base_row]))
    _, body = post(gh)
    assert gh.threads() == []
    assert f"/blob/{BASE}/atom/model_ops/moe.py#L23" in body
    assert f"/blob/{AT}/" not in body
    assert "(base tip)" in body


def test_the_pr_text_is_neither_a_thread_nor_linked(report, gh):
    write_report(report, verdict([FINDINGS[2]]))
    _, body = post(gh)
    assert gh.threads() == [] and "/blob/" not in body
    assert "says every caller is updated" in body


def test_a_review_that_anchors_nothing_says_so(report, gh):
    gh.lines = set()
    _, body = post(gh)
    assert "finding(s) posted inline" not in body
    # Two findings asked for a thread on a head line; the PR body's never did.
    assert "**0 of 2 finding(s) on a line of the head got a thread**" in body
    assert body.count(_panel.esc("_FLYDSL_USE_HERD")) == 1, "each finding stated once"


@pytest.mark.parametrize("heads", [0, 1, 2])
@pytest.mark.parametrize("others", [0, 1, 2])
def test_the_no_thread_count_is_of_the_findings_that_asked_for_one(
    report, gh, heads, others
):
    """HOSTILE_SWEEPS C: the count's denominator is the threadable findings (a head
    line); a base-tip or PR-text finding never asked, in any mix of the two."""
    gh.lines = set()
    rows = [("a.py", i, "warn", "a head line.") for i in range(1, heads + 1)]
    rows += [("PR body", None, "warn", "the text.")] * min(others, 1)
    rows += [("a.py", 5, "warn", "base tip.")] * max(others - 1, 0)
    v = verdict(rows)
    if others > 1:
        v["findings"][-1] = dict(v["findings"][-1], side="base", at=BASE)
    write_report(report, v)
    _, body = post(gh)
    said = f"**0 of {heads} finding(s) on a line of the head got a thread**"
    assert (said in body) is (heads > 0)
    assert ("got a thread**" in body) is (heads > 0)


def test_a_long_review_is_cut_under_githubs_limit_and_says_so(report, gh):
    many = [("elsewhere.py", i, "warn", "x" * 1900) for i in range(1, 60)]
    carry = {"v": 1, "pr": 9999, "head": HEAD, "round": 1, "open": []}
    write_report(report, verdict(many, carry=carry))
    _, body = post(gh)
    assert len(body) <= _panel.BODY_CAP
    assert "more finding(s) are not shown" in body
    assert _panel.carried(body) == carry, "the hidden block survives the cut"
    assert f"{_publish.BOT} review pr=9999 head={HEAD}" in body


def test_a_hundred_and_twenty_threads_with_the_longest_escaped_problems_fit(report, gh):
    """Every finding a thread, each problem the longest the index shows and all of it
    escaped three-fold (`@` is a backslash, `@` and a zero-width joiner: esc's widest),
    the hidden block carrying them all: the index is cut, after any full finding, and
    says so; the block and the marker are never cut."""
    assert len(_panel.esc("@")) == 3 == max(len(_panel.esc(chr(c))) for c in range(128))
    many = [("atom/x.py", i, "warn", "@" * 2000) for i in range(1, 121)]
    v = verdict(many)
    v["carry"] = {
        "v": 1,
        "pr": 9999,
        "head": HEAD,
        "round": 1,
        "open": [_panel.carried_fields(f) for f in v["findings"]],
    }
    body = _publish.plan("9999", v)["body"]
    assert len(body) <= _panel.BODY_CAP
    assert "120 finding(s) posted inline" in body and "more, each on its thread" in body
    assert _panel.carried(body) == v["carry"]
    assert f"<!-- aiter-bot review pr=9999 head={HEAD} -->" in body


def test_what_the_gate_lets_through_always_fits(report, gh):
    """The gate passes a verdict whose head lines and uncuttable end take up to BODY_CAP
    - NOTE_RESERVE; at exactly that, with many full findings and threads to cut, the
    body still fits and says what it cut."""
    many = [("atom/x.py", i, "warn", "& " * 900) for i in range(1, 41)]
    many += [("elsewhere.py", i, "warn", "x" * 1900) for i in range(1, 41)]
    v = verdict(many, still_open=["⚠️ `a.py:3` still. [r1.1.1]"])
    fixed = len("\n\n".join([*_panel.head_lines(v), _panel.uncuttable(v)]))
    v["notes"].append("n" * (_panel.BODY_CAP - _panel.NOTE_RESERVE - fixed - 2))
    assert len("\n\n".join([*_panel.head_lines(v), _panel.uncuttable(v)])) == (
        _panel.BODY_CAP - _panel.NOTE_RESERVE
    )
    inline = [f for f in v["findings"] if f["file"] == "atom/x.py"]
    loose = [f for f in v["findings"] if f["file"] != "atom/x.py"]
    body = _publish.build_body("9999", v, inline, loose)
    assert len(body) <= _panel.BODY_CAP
    assert (
        "40 more finding(s) are not shown" in body
        and "more, each on its thread" in body
    )


def test_a_body_that_cannot_fit_is_refused_not_posted_over_the_cap():
    """capped never returns a body over BODY_CAP: with nothing left to cut it raises,
    and do_post posts nothing."""
    end = "x" * (_panel.BODY_CAP + 1)
    with pytest.raises(_publish.TooLong):
        _publish.capped("9999", ["Review: x"], [], [], end)
    with pytest.raises(_publish.TooLong):
        _publish.capped("9999", ["Review: x"], ["y" * 10], ["- z"], end)


def test_an_over_long_payload_is_said_not_raised(report, gh, capsys):
    write_report(report, verdict(FINDINGS, notes=["n" * (_panel.BODY_CAP + 1)]))
    assert _publish.main(["9999", "--payload"]) == 0
    assert "no payload: the review body is" in capsys.readouterr().out


def test_an_over_long_review_deletes_its_pending_review(report, gh, capsys):
    v = verdict(FINDINGS, notes=["n" * (_panel.BODY_CAP + 1)])
    write_report(report, v)
    assert _publish.main(["9999", "--post"]) == 1
    assert not [c for c in gh.calls if c[1] == "pulls/9999/reviews/5/events"]
    assert ("DELETE", "pulls/9999/reviews/5", None) in gh.calls
    assert "over 60000: nothing was posted" in capsys.readouterr().out


def test_full_findings_are_cut_before_the_index(report, gh):
    """What has no thread is cut first, from the end; the index of the threads stays
    whole while cutting full findings is enough."""
    gh.lines = {("atom/x.py", i) for i in range(1, 4)}
    many = [("atom/x.py", i, "warn", "a thread.") for i in range(1, 4)]
    many += [("elsewhere.py", i, "warn", "x" * 1900) for i in range(1, 60)]
    write_report(report, verdict(many))
    _, body = post(gh)
    assert len(body) <= _panel.BODY_CAP and "more finding(s) are not shown" in body
    assert "3 finding(s) posted inline" in body and "each on its thread" not in body


def test_a_path_is_quoted_in_its_permalink(report, gh):
    write_report(report, verdict([("docs/a b#c.md", 3, "nit", "x.")]))
    _, body = post(gh)
    assert f"/blob/{AT}/docs/a%20b%23c.md#L3" in body


def test_a_mention_in_a_finding_pings_nobody_in_the_index(report, gh):
    write_report(report, verdict([("atom/model_ops/moe.py", 23, "warn", "ask @lead.")]))
    _, body = post(gh)
    assert "@lead" not in body and "@\u200dlead" in body


# ------------------------------------------------------------ nothing half-posted


def test_a_refused_submit_deletes_the_pending_review_and_exits_non_zero(
    report, gh, capsys
):
    gh.submit_answer = {"message": "Resource not accessible by personal access token"}
    gh.review_back = [{"id": 5, "state": "PENDING", "html_url": "u"}]
    assert _publish.main(["9999", "--post"]) == 1
    assert ("GET", "pulls/9999/reviews/5", None) in gh.calls, "read back first"
    assert ("DELETE", "pulls/9999/reviews/5", None) in gh.calls
    out = capsys.readouterr().out
    assert "failed to post" in out and "not accessible" in out


def test_a_submit_whose_answer_was_lost_but_landed_is_kept_and_posted(report, gh):
    """GitHub submitted the review and the answer was lost: read back by its id, it is
    submitted, so it is never deleted and the run says it posted."""
    url = "https://github.com/x/pull/9999#review-5"
    gh.submit_answer = None
    gh.review_back = [None, {"id": 5, "state": "COMMENTED", "html_url": url}]
    assert _publish.main(["9999", "--post"]) == 0
    assert not [c for c in gh.calls if c[0] == "DELETE"]
    assert [c[1] for c in gh.calls if c[0] == "GET"].count("pulls/9999/reviews/5") == 2


def test_a_submit_answered_with_the_review_still_pending_is_not_posted(report, gh):
    """A link is not a submitted review: the answer says PENDING, the read-back agrees,
    and the review is deleted and the step fails."""
    pending = {"id": 5, "state": "PENDING", "html_url": "https://github.com/x#review-5"}
    gh.submit_answer = dict(pending)
    gh.review_back = [dict(pending)]
    assert _publish.main(["9999", "--post"]) == 1
    assert ("DELETE", "pulls/9999/reviews/5", None) in gh.calls


def test_a_submit_nobody_can_read_back_is_left_and_fails(report, gh, capsys):
    """Neither the answer nor two read-backs: whether it went up is unknown, so it is
    not deleted (a pending one is dropped by the next run) and the step fails."""
    gh.submit_answer = None
    assert _publish.main(["9999", "--post"]) == 1
    assert not [c for c in gh.calls if c[0] == "DELETE"]
    assert "whether it was submitted is unknown" in capsys.readouterr().out


def test_a_review_github_will_not_open_posts_nothing(report, gh, capsys):
    gh.open_answer = {"message": "Validation Failed"}
    assert _publish.main(["9999", "--post"]) == 1
    assert [c[0] for c in gh.writes()] == ["POST"]
    assert "GitHub opened no review" in capsys.readouterr().out


def bot_review(rid, state, head=HEAD, login="aiter-bot", body=""):
    """A review as the REST API lists it: a submitted one has its time (a later id, a
    later time), a pending one none."""
    at = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
    at += datetime.timedelta(minutes=rid)
    return {
        "id": rid,
        "state": state,
        "commit_id": head,
        "user": {"login": login},
        "body": body,
        "submitted_at": (
            None if state == "PENDING" else at.strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
    }


def test_a_pending_review_left_behind_is_deleted_first(report, gh):
    gh.reviews = [bot_review(3, "PENDING")]
    post(gh)
    writes = [c[:2] for c in gh.writes()]
    assert writes[0] == ("DELETE", "pulls/9999/reviews/3")
    assert writes[1] == ("POST", "pulls/9999/reviews")


def test_only_the_bots_pending_review_is_deleted(report, gh):
    """A submitted review is never deleted (GitHub refuses it too), and nobody else's
    review is the bot's to delete; the pending one is found on any page."""
    old = "e" * 40
    gh.reviews = [bot_review(i, "COMMENTED", head=old) for i in range(10, 160)]
    gh.reviews += [bot_review(7, "PENDING", login="someone"), bot_review(3, "PENDING")]
    post(gh)
    deleted = [c[1] for c in gh.calls if c[0] == "DELETE"]
    assert deleted == ["pulls/9999/reviews/3"]


# ------------------------------------------------------------ identity


def test_a_token_of_another_account_posts_nothing(report, gh, capsys):
    """A review under another account writes a marker the bot never earned, and the
    bot then skips that head for good."""
    gh.login = "someone-else"
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []
    out = capsys.readouterr().out
    assert "someone-else" in out and "aiter-bot" in out


def test_the_identity_is_asked_of_githubs_user_endpoint(monkeypatch):
    """/user is GitHub's, not the repository's: repos/<repo>/user is a 404, which read
    as "no login" would refuse every post."""
    urls = []
    monkeypatch.setattr(
        _publish, "_curl", lambda url, method, body: urls.append(url) or {"login": "x"}
    )
    assert _publish._user() == {"login": "x"}
    assert urls == ["https://api.github.com/user"]


def test_no_token_posts_nothing(report, gh, monkeypatch, capsys):
    monkeypatch.setattr(_publish, "TOK", "")
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []
    assert "no token" in capsys.readouterr().out


def test_the_token_file_is_read_by_git_as_a_credential_store(tmp_path, monkeypatch):
    """The token is the one git gives from the store: of two github.com entries the
    first, as `git credential fill` picks it (hostile27), never another host's; the
    environment's token wins over the file."""
    f = tmp_path / "creds"
    f.write_text(
        "https://bot:ghp_elsewhere@gitlab.example.com\n"
        "https://bot:ghp_first@github.com\n"
        "https://person:ghp_last@github.com\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ATOM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("ATOM_BOT_TOKEN_FILE", str(f))
    assert _publish._token() == ("ghp_first", "")
    monkeypatch.setenv("ATOM_BOT_TOKEN", "ghp_env")
    assert _publish._token() == ("ghp_env", "")


def _answering(token):
    """A git credential helper, as config holds one, that answers `token`."""
    return f"!f() {{ echo username=other; echo password={token}; }}; f"


def test_the_credential_store_alone_answers_whatever_config_says(tmp_path, monkeypatch):
    """Every place git reads a credential helper from outside the store -- the home's
    and XDG's global config, a system config named by GIT_CONFIG_SYSTEM, helpers handed
    in by GIT_CONFIG_PARAMETERS and GIT_CONFIG_COUNT -- holds one answering another
    token, listed before the store would be, and the config files a github.com username
    the store does not hold: the store's token is the one given. The
    store sits under a path with a space, which git's helper command must keep whole."""
    home, xdg = tmp_path / "home", tmp_path / "xdg"
    (xdg / "git").mkdir(parents=True)
    home.mkdir()
    for f, token in (
        (home / ".gitconfig", "ghp_home"),
        (xdg / "git" / "config", "ghp_xdg"),
        (tmp_path / "system", "ghp_system"),
    ):
        # A helper, and a username for github.com: the store then matches only that
        # user's entry, which it does not hold -- a reset of credential.helper alone
        # leaves the username standing.
        f.write_text(
            f'[credential]\n\thelper = "{_answering(token)}"\n'
            '[credential "https://github.com"]\n\tusername = other\n',
            encoding="utf-8",
        )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(tmp_path / "system"))
    monkeypatch.setenv(
        "GIT_CONFIG_PARAMETERS", f"'credential.helper'='{_answering('ghp_params')}'"
    )
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "credential.helper")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", _answering("ghp_count"))
    store = tmp_path / "a dir with spaces" / "creds"
    store.parent.mkdir()
    store.write_text("https://bot:ghp_from_store@github.com\n", encoding="utf-8")
    assert _identity.credential(store) == "ghp_from_store"


@pytest.mark.parametrize(
    "held, reason",
    [
        (None, "no git credential store at"),
        ("https://bot:ghp_x@gitlab.example.com\n", "git found no https://github.com"),
    ],
)
def test_a_store_git_gives_no_token_from_is_a_clear_refusal(
    tmp_path, monkeypatch, capsys, report, gh, held, reason
):
    """A missing store, or one with no github.com entry: no token, the reason naming
    the store and which of the two it is, and nothing posted."""
    f = tmp_path / "creds"
    if held is not None:
        f.write_text(held, encoding="utf-8")
    monkeypatch.delenv("ATOM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("ATOM_BOT_TOKEN_FILE", str(f))
    tok, why = _publish._token()
    assert tok == "" and str(f) in why and reason in why
    with pytest.raises(_identity.CredentialError, match=str(f)):
        _identity.credential(f)
    monkeypatch.setattr(_publish, "TOK", tok)
    monkeypatch.setattr(_publish, "NO_TOK", why)
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []
    assert f"no token: {why}" in capsys.readouterr().out


def test_the_token_reaches_curl_on_stdin_not_its_command_line(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, input=kw.get("input"))
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    monkeypatch.setattr(_publish, "TOK", "ghp_SECRET")
    monkeypatch.setattr(_publish.subprocess, "run", run)
    _publish._curl("https://api.github.com/user", "GET", None)
    assert not any("ghp_SECRET" in a for a in seen["cmd"])
    assert "@-" in seen["cmd"] and seen["input"] == "Authorization: token ghp_SECRET\n"


def test_a_body_reaches_curl_in_a_file_not_its_command_line(monkeypatch):
    """A review's body is the PR author's words and the whole card: on curl's command
    line any process listing shows it, and a long one passes the kernel's argv cap."""
    seen = {}

    def run(cmd, **kw):
        data = cmd[cmd.index("--data-binary") + 1]
        seen.update(cmd=cmd, sent=pathlib.Path(data[1:]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    monkeypatch.setattr(_publish.subprocess, "run", run)
    body = {"event": "COMMENT", "body": "Review: x " + "y" * 300000}
    _publish._curl(
        "https://api.github.com/repos/o/r/pulls/1/reviews/5/events", "POST", body
    )
    assert not any("Review: x" in a for a in seen["cmd"])
    assert json.loads(seen["sent"]) == body


# ------------------------------------------------------------ what is posted


def test_the_verdict_and_severity_come_from_verdict_json_not_card_md(
    report, gh, capsys
):
    red = verdict(FINDINGS, review="Review: 🔴 BLOCK — 1 Important, 0 Nit")
    red.update(verdict="block", severity="high")
    write_report(report, red)
    forged = "Review: ✅ LGTM — nothing to fix\n" + _panel.render_card(red)
    (report / "card.md").write_text(forged, encoding="utf-8")
    _, body = post(gh)
    assert body.split("\n")[0] == "Review: 🔴 BLOCK — 1 Important, 0 Nit"
    assert "LGTM" not in body
    assert "HIGH RISK" in capsys.readouterr().out


def test_no_verdict_and_no_already_reviewed_record_is_a_failure(report, gh, capsys):
    """A run that ended with no verdict and did not record an already-reviewed head
    made none: FAIL, non-zero, nothing posted."""
    (report / "verdict.json").unlink()
    action, why = _publish.decide("9999")
    assert action == "FAIL" and "no already-reviewed head" in why
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []


def test_a_run_stopped_at_a_head_already_reviewed_is_skipped(
    report, gh, tmp_path, monkeypatch
):
    """run_one.sh's reviewed_stop records the head (_collect.py reviewed), which takes
    the place of the verdict an earlier run left at an older head, which would post:
    SKIP, exit 0, nothing posted."""
    write_report(report, verdict(FINDINGS, head="e" * 40))
    assert _publish.decide("9999")[0] == "POST"
    work = tmp_path / "work"
    work.mkdir()
    meta = {"number": 9999, "headRefOid": HEAD}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(_collect, "REPORTS", _publish.REPORTS)
    assert _collect.main(["reviewed", str(work)]) == 0
    assert not (report / "verdict.json").exists()
    action, why = _publish.decide("9999")
    assert action == "SKIP" and HEAD[:9] in why and "already reviewed" in why
    assert _publish.main(["9999", "--post"]) == 0
    assert gh.writes() == []


STALE = "the record is not this run's"
NO_RECORD = "recorded no already-reviewed head"


@pytest.mark.parametrize(
    "record, now, why",
    [
        # an earlier run's, at an older head
        ({"pr": 9999, "head": "a" * 40}, HEAD, STALE),
        ({"pr": 9999, "head": HEAD}, "e" * 40, STALE),  # the PR moved on since
        ({"pr": 9999, "head": HEAD}, None, STALE),  # GitHub did not say where it is
        ({"pr": 9999}, HEAD, NO_RECORD),  # a record that names no head is none
        ({"pr": 9999, "head": ""}, HEAD, NO_RECORD),
    ],
)
def test_an_already_reviewed_record_not_at_the_prs_head_is_not_a_skip(
    report, gh, record, now, why
):
    """reviewed.json stands for this run only where its head is the PR's head now: a
    record left by an earlier run is not this run's, and one naming no head is no
    record -- FAIL, nothing posted, never a SKIP that hides a run that made none."""
    (report / "verdict.json").unlink()
    (report / _collect.REVIEWED).write_text(json.dumps(record), encoding="utf-8")
    gh.pull = {"state": "open", "head": {"sha": now}}
    action, reason = _publish.decide("9999")
    assert action == "FAIL" and why in reason
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []


def test_a_merged_pr_is_not_posted(report, gh):
    gh.pull = {"state": "closed", "merged_at": "2026-12-01T00:00:00Z"}
    assert _publish.decide("9999") == (
        "SKIP",
        "PR already merged (a follow-up is not a PR review)",
    )


def test_a_closed_pr_is_not_posted(report, gh):
    gh.pull = {"state": "closed", "merged_at": None}
    assert _publish.decide("9999") == (
        "SKIP",
        "PR already closed (a follow-up is not a PR review)",
    )
    assert _publish.main(["9999", "--post"]) == 0 and gh.writes() == []


def test_the_summary_carries_every_line_and_ends_with_the_block(report, gh):
    scope = "Scope: full -- PR #9999 at head dddddddddddd: 2 files +3 -1"
    carry = {"v": 1, "pr": 9999, "head": HEAD, "round": 1, "open": []}
    write_report(report, verdict(FINDINGS, scope=scope, carry=carry))
    _, body = post(gh)
    assert body.startswith("Review: ⚠️ NEEDS WORK")
    assert f"**{VERDICT['what']}**" in body
    assert body.index("Coverage:") < body.index("Scope:") < body.index("Validation")
    assert body.index("Validation") < body.index("finding(s) posted inline")
    assert f"<!-- aiter-bot review pr=9999 head={HEAD} -->" in body
    assert body.rstrip().endswith(_panel.carry_line(carry))
    assert _panel.carried(body) == carry


def test_card_md_is_not_rewritten(report, gh):
    before = (report / "card.md").read_text(encoding="utf-8")
    post(gh)
    assert (report / "card.md").read_text(encoding="utf-8") == before


# ------------------------------------------------------------ already posted


def test_the_bots_newest_review_at_this_head_is_found_on_any_page(report, gh):
    gh.reviews = [bot_review(i, "COMMENTED", head="e" * 40) for i in range(150)]
    gh.reviews.append(bot_review(999, "COMMENTED"))
    assert _publish.decide("9999")[0] == "SKIP"
    gh.reviews[-1] = bot_review(999, "PENDING")
    assert _publish.decide("9999")[0] == "POST", "a pending review was never posted"


def test_a_head_the_pr_returns_to_is_posted(report, gh, tmp_path):
    """H1 reviewed (round 1), H2 reviewed (round 2), the PR back at H1: the bot's newest
    review is H2's, so H1 is not already reviewed -- by the rule fetch.sh decided it
    with before any agent ran (scope.json `reviewed`, False), and by publish's, asked
    of GitHub's rows: the round-3 review runs and is posted, never run and dropped."""
    gh.reviews = [
        bot_review(1, "COMMENTED", head=HEAD),
        bot_review(2, "COMMENTED", head="e" * 40),
    ]
    assert _publish.decide("9999") == ("POST", "postable")
    as_saved = [dict(r, user=r["user"]["login"]) for r in gh.reviews]  # reviews.jsonl
    assert _scope.reviewed(HEAD, as_saved) is False
    # Round 3 posted at H1: asked again at H1, it is already reviewed, by both rules.
    gh.reviews.append(bot_review(3, "COMMENTED", head=HEAD))
    assert _publish.decide("9999")[0] == "SKIP"
    as_saved = [dict(r, user=r["user"]["login"]) for r in gh.reviews]
    assert _scope.reviewed(HEAD, as_saved) is True


@pytest.mark.parametrize("who", ["aiter-bot", "stranger", _identity.KNOWN[1]])
def test_no_text_decides_already_reviewed(report, gh, who):
    """A marker is text: in a stranger's review, a former bot login's, or an issue
    comment by anyone -- the bot's own included -- it does not stop the review. Only
    the bot's submitted review at this head does, and comments are not read at all."""
    body = f"<!-- aiter-bot review pr=9999 head={HEAD} -->"
    gh.comments = [{"user": {"login": who}, "body": body}]
    if who != "aiter-bot":
        gh.reviews = [bot_review(1, "COMMENTED", login=who, body=body)]
    assert _publish.decide("9999")[0] == "POST"
    assert not [c for c in gh.calls if c[1].startswith("issues/")]


@pytest.mark.parametrize("broken", ["reviews", "pull"])
def test_what_cannot_be_read_posts_nothing_and_is_reported(
    report, gh, broken, tmp_path, monkeypatch, capsys
):
    """A page of the reviews, or the PR's state, that does not come back: nobody can
    say whether this head was posted or the PR is open, so nothing is posted, the step
    fails, and the status file tells _notify.py why."""
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    if broken == "reviews":
        gh.unreadable = {"pulls/9999/reviews"}
    else:
        gh.pull = {"message": "Server Error"}
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.writes() == []
    status = (tmp_path / ".atom-review-status").read_text(encoding="utf-8")
    assert status.startswith("flow\t_publish.py posted nothing: #9999: ")
    assert "posted nothing" in status and "❌" in capsys.readouterr().out


def test_the_summary_lists_what_is_still_open_and_closed_apart(report, gh):
    still = ["⚠️ `a.py:3` a.py drops the guard. [r0.9.1]"]
    closed = ["⚠️ `b.py:4` b.py leaks. [r0.9.2] — fixed at head"]
    write_report(report, verdict(FINDINGS, still_open=still, closed=closed))
    _, body = post(gh)
    assert body.index(_panel.STILL_OPEN) < body.index("[r0.9.1]")
    assert body.index("[r0.9.1]") < body.index(_panel.CLOSED) < body.index("[r0.9.2]")
    assert body.index("[r0.9.2]") < body.index("<!-- aiter-bot review")
