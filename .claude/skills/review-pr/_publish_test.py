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
     and the step exits non-zero.
  4. Identity: the token must be ATOM_BOT_LOGIN's account, per GitHub, before anything
     is opened.

What is posted comes from verdict.json, which _panel.py writes; card.md is the archive.
Nothing here touches the network: _api and _graphql are the fake's in every test.
"""

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _identity
import _panel
import _publish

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
        "validation": "Validation (advisory): nothing ran here.",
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
    knows them -- who the token belongs to, and what it answers each call."""

    def __init__(self, lines=(("atom/model_ops/moe.py", 23),), login="aiter-bot"):
        self.lines, self.login = set(lines), login
        self.calls, self.reviews, self.pull = [], [], {"state": "open"}
        self.open_answer = {"id": 5, "node_id": "PRR_5"}
        self.submit_answer = {"html_url": "https://github.com/x/pull/9999#review-5"}

    def api(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        if path == "pulls/9999":
            return self.pull
        if path.startswith("pulls/9999/reviews?"):
            return list(self.reviews)
        if path.startswith("issues/9999/comments"):
            return []
        if (method, path) == ("POST", "pulls/9999/reviews"):
            return self.open_answer
        if (method, path) == ("POST", "pulls/9999/reviews/5/events"):
            return self.submit_answer
        if method == "DELETE":
            return None
        raise AssertionError(f"unexpected call {method} {path}")

    def user(self):
        """GET /user: whose token this is."""
        self.calls.append(("GET", "/user", None))
        return {"login": self.login}

    def graphql(self, query, variables):
        self.calls.append(("GRAPHQL", variables["path"], variables))
        if (variables["path"], variables["line"]) in self.lines:
            made = {"thread": {"id": "PRRT_1"}}
            return {"data": {"addPullRequestReviewThread": made}}
        return {
            "data": {"addPullRequestReviewThread": None},
            "errors": [{"message": "Line could not be resolved"}],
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
    plan = json.loads(capsys.readouterr().out.split("\n", 2)[2])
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


def test_no_source_line_can_make_it_approve_or_request_changes():
    src = (HERE / "_publish.py").read_text(encoding="utf-8")
    assert '"APPROVE"' not in src and '"REQUEST_CHANGES"' not in src


# ------------------------------------------------------------ GitHub decides


def test_github_decides_which_findings_are_threads(report, gh):
    """moe.py:23 is a line of the diff and becomes a thread; elsewhere.py:900 is not,
    GitHub refuses it, and it is stated in the summary with its permalink."""
    _, body = post(gh)
    assert gh.threads() == [("atom/model_ops/moe.py", 23), ("elsewhere.py", 900)]
    assert "- `atom/model_ops/moe.py:23` — imports `_FLYDSL_USE_HERD`" in body
    assert "1 finding(s) posted inline" in body
    assert "is context code nowhere near this diff." in body
    assert f"/blob/{AT}/elsewhere.py#L900" in body


def test_a_line_whose_text_starts_like_a_diff_header_is_any_other_line(report, gh):
    """No diff is parsed here, so an added line reading `++ x` is not misread: GitHub
    says whether line 2 of doc.md is in the diff (hostile4/hunk_probe.py)."""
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
    assert "0 of 3 finding(s) are on a line of this diff" in body
    assert body.count("_FLYDSL_USE_HERD") == 1, "each finding stated once"


def test_a_long_review_is_cut_under_githubs_limit_and_says_so(report, gh):
    many = [("elsewhere.py", i, "warn", "x" * 1900) for i in range(1, 60)]
    carry = {"v": 1, "pr": 9999, "head": HEAD, "round": 1, "open": []}
    write_report(report, verdict(many, carry=carry))
    _, body = post(gh)
    assert len(body) <= _publish.BODY_CAP
    assert "more finding(s) are not shown" in body
    assert _panel.carried(body) == carry, "the hidden block survives the cut"
    assert f"{_publish.BOT} review pr=9999 head={HEAD}" in body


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
    assert _publish.main(["9999", "--post"]) == 1
    assert ("DELETE", "pulls/9999/reviews/5", None) in gh.calls
    out = capsys.readouterr().out
    assert "failed to post" in out and "not accessible" in out


def test_a_review_github_will_not_open_posts_nothing(report, gh, capsys):
    gh.open_answer = {"message": "Validation Failed"}
    assert _publish.main(["9999", "--post"]) == 1
    assert [c[0] for c in gh.writes()] == ["POST"]
    assert "GitHub opened no review" in capsys.readouterr().out


def test_a_pending_review_left_behind_is_deleted_first(report, gh):
    gh.reviews = [{"id": 3, "state": "PENDING", "body": ""}]
    post(gh)
    writes = [c[:2] for c in gh.writes()]
    assert writes[0] == ("DELETE", "pulls/9999/reviews/3")
    assert writes[1] == ("POST", "pulls/9999/reviews")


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


def test_the_token_file_is_read_when_no_token_is_set(tmp_path, monkeypatch):
    f = tmp_path / "creds"
    f.write_text("https://aiter-bot:ghp_abc123@github.com\n", encoding="utf-8")
    monkeypatch.delenv("ATOM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("ATOM_BOT_TOKEN_FILE", str(f))
    assert _publish._token() == "ghp_abc123"
    monkeypatch.setenv("ATOM_BOT_TOKEN", "ghp_env")
    assert _publish._token() == "ghp_env"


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


def test_no_verdict_json_is_not_posted(report, gh):
    (report / "verdict.json").unlink()
    action, why = _publish.decide("9999")
    assert action == "SKIP" and "verdict.json" in why


def test_a_merged_pr_is_not_posted(report, gh):
    gh.pull = {"state": "closed", "merged_at": "2026-12-01T00:00:00Z"}
    assert _publish.decide("9999") == (
        "SKIP",
        "PR already merged (a follow-up is not a PR review)",
    )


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


def test_a_marker_in_a_review_or_comment_under_any_former_login_counts(report, gh):
    old = _identity.KNOWN[1]
    assert old != _publish.BOT
    gh.reviews = [{"body": f"x <!-- {old} review pr=9999 head={HEAD} -->"}]
    assert _publish.decide("9999")[0] == "SKIP"
