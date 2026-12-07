# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_publish.py against a fake `gh api`: what it posts, when it posts nothing, and the
summary it writes. Nothing here touches the network."""

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _collect
import _panel
import _publish

AT = "c" * 40
BASE = "b" * 40
HEAD = "d" * 40
REVIEWS = "repos/ROCm/ATOM/pulls/9999/reviews"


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
        "findings": [row(*f[:4], i, *f[4:]) for i, f in enumerate(findings, 1)],
        "carry": None,
    }
    v.update(kw)
    return v


FINDINGS = [
    ("atom/model_ops/moe.py", 23, "warn", "imports `_FLYDSL_USE_HERD`, not exported."),
    ("PR body", None, "warn", "says every caller is updated; moe.py:22 is not."),
    ("atom/old.py", 7, "warn", "a caller the base gained.", "base"),
]


class FakeGh:
    """GitHub as `gh api` answers: the PR, its reviews, the token's login, and a review
    POST that is refused while it carries inline comments when `refuse_inline`, or fails
    with `post_error`."""

    def __init__(self):
        self.pull = {"state": "open", "merged_at": None}
        self.reviews, self.login, self.refuse_inline = [], "aiter-bot", False
        self.posted, self.post_error = [], None

    def __call__(self, path, method="GET", body=None, paginate=False):
        if path == "user":
            return {"login": self.login}
        if path == "repos/ROCm/ATOM/pulls/9999":
            return self.pull
        if (method, path) == ("GET", REVIEWS):
            assert paginate
            return self.reviews
        if (method, path) == ("POST", REVIEWS):
            if self.post_error:
                self.posted.append(None)
                raise _publish.GhError("gh: refused", self.post_error)
            if self.refuse_inline and body["comments"]:
                raise _publish.GhError("gh: Unprocessable Entity", "422")
            self.posted.append(body)
            return {"html_url": "https://github.com/ROCm/ATOM/pull/9999#review-5"}
        raise AssertionError(f"unexpected call {method} {path}")


@pytest.fixture
def report(tmp_path, monkeypatch):
    d = tmp_path / "PR-9999"
    d.mkdir()
    (d / "verdict.json").write_text(json.dumps(verdict(FINDINGS)), encoding="utf-8")
    monkeypatch.setattr(_publish, "REPORTS", tmp_path)
    monkeypatch.setattr(_publish, "REPO", "ROCm/ATOM")
    monkeypatch.setattr(_publish, "BOT", "aiter-bot")
    monkeypatch.setenv("ATOM_BOT_LOGIN", "aiter-bot")
    return d


@pytest.fixture
def gh(monkeypatch):
    fake = FakeGh()
    monkeypatch.setattr(_publish, "gh", fake)
    return fake


def write(report, v):
    (report / "verdict.json").write_text(json.dumps(v), encoding="utf-8")


def test_dry_run_posts_nothing(report, gh):
    assert _publish.main(["9999"]) == 0
    assert gh.posted == []


def test_a_head_finding_is_inline_and_the_rest_in_the_summary(report, gh):
    assert _publish.main(["9999", "--post"]) == 0
    (review,) = gh.posted
    assert review["event"] == "COMMENT" and review["commit_id"] == HEAD
    assert [(c["path"], c["line"]) for c in review["comments"]] == [
        ("atom/model_ops/moe.py", 23)
    ]
    body = review["body"]
    assert "says every caller is updated" in body
    assert f"/blob/{BASE}/atom/old.py#L7" in body
    assert "1 finding(s) posted inline" in body
    assert f"<!-- aiter-bot review pr=9999 head={HEAD} -->" in body


def test_a_refused_inline_review_is_posted_with_every_finding_in_the_summary(
    report, gh
):
    gh.refuse_inline = True
    assert _publish.main(["9999", "--post"]) == 0
    (review,) = gh.posted
    assert review["comments"] == []
    assert f"/blob/{AT}/atom/model_ops/moe.py#L23" in review["body"]


def test_a_path_that_is_not_utf_8_links_to_gits_own_bytes():
    """git printed the path's byte 0xff, which reads as the surrogate U+DCFF: the
    link quotes that byte, never raises."""
    f = row("a\udcff.py", 3, "warn", "x.", 1)
    assert _publish.permalink(f).endswith(f"/blob/{AT}/a%FF.py#L3")


def test_a_failed_call_carries_githubs_status_from_its_json_error(monkeypatch):
    # What gh api prints for a refused call: GitHub's JSON error body on stdout.
    answer = {"message": "Not Found", "documentation_url": "x", "status": "404"}

    def run(cmd, **kw):
        return _publish.subprocess.CompletedProcess(
            cmd, 1, stdout=json.dumps(answer), stderr="gh: Not Found (HTTP 404)"
        )

    monkeypatch.setattr(_publish.subprocess, "run", run)
    with pytest.raises(_publish.GhError) as caught:
        _publish.gh("repos/ROCm/ATOM/pulls/1")
    assert caught.value.status == "404"


def test_a_failed_post_other_than_422_is_not_retried(report, gh):
    gh.post_error = "401"
    assert _publish.main(["9999", "--post"]) != 0
    assert gh.posted == [None]


def test_a_token_of_another_account_posts_nothing(report, gh, capsys):
    gh.login = "someone-else"
    assert _publish.main(["9999", "--post"]) == 1
    assert (
        gh.posted == []
        and "the token belongs to someone-else" in capsys.readouterr().out
    )


def test_no_verdict_is_a_failure_unless_the_head_was_already_reviewed(report, gh):
    (report / "verdict.json").unlink()
    assert _publish.main(["9999", "--post"]) == 1
    (report / _collect.REVIEWED).write_text(json.dumps({"pr": 9999, "head": HEAD}))
    assert _publish.main(["9999", "--post"]) == 0
    assert gh.posted == []


def test_a_merged_pr_is_not_posted(report, gh):
    gh.pull = {"state": "closed", "merged_at": "2026-01-01T00:00:00Z"}
    assert _publish.decide("9999", _publish.verdict("9999"))[0] == "SKIP"


def test_a_head_the_bot_already_reviewed_is_not_posted_again(report, gh):
    gh.reviews = [
        {
            "user": {"login": "aiter-bot"},
            "commit_id": HEAD,
            "state": "COMMENTED",
            "submitted_at": "2026-01-01T00:00:00Z",
            "body": "x",
        }
    ]
    assert _publish.decide("9999", _publish.verdict("9999"))[0] == "SKIP"
    gh.reviews[0]["submitted_at"] = None  # a pending review was never posted
    assert _publish.decide("9999", _publish.verdict("9999"))[0] == "POST"


def test_full_findings_are_cut_before_the_index_and_the_end_stays(report, gh):
    many = [("atom/x.py", i, "warn", "inline.") for i in range(1, 4)]
    many += [("PR body", None, "warn", "x" * 1900) for _ in range(60)]
    carry = {"v": 1, "pr": 9999, "head": HEAD, "round": 1, "open": []}
    body = _publish.payload("9999", verdict(many, carry=carry))["body"]
    assert len(body) <= _panel.BODY_CAP and "more finding(s) are not shown" in body
    assert "3 finding(s) posted inline" in body
    assert _panel.carried(body) == carry


def test_an_over_long_review_posts_nothing(report, gh, capsys):
    write(report, verdict(FINDINGS, notes=["n" * (_panel.BODY_CAP + 1)]))
    assert _publish.main(["9999", "--post"]) == 1
    assert gh.posted == [] and "nothing was posted" in capsys.readouterr().out
