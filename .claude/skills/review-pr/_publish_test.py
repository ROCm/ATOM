"""What must not regress in _publish.py.

  1. The --post closure. _publish.py falls back to ~/.git-credentials on the self-hosted box,
     a human PAT with repo write access, so GITHUB_TOKEN scoping does not stop it from posting
     at all -- the missing --post flag is the only thing standing between a decision and a real
     post. Dry-run must reach no POST. And the review it posts must be event COMMENT: APPROVE
     or REQUEST_CHANGES would turn an advisory bot into a merge gate.
  2. The anchoring rule. A finding goes inline only at verdict.json's own `file` and
     `line`, and only when that line is inside the diff; nothing in its text moves it. One
     the diff does not reach is linked at the commit its line was checked at.
  3. The degrade-to-summary fallback. A review is all-or-nothing -- one anchor GitHub will not
     take fails the whole call, summary included -- so on a refusal the same review goes out
     again with every finding in the body, not quietly shed. And a review never passes
     GitHub's 65536-character limit.

What is posted comes from verdict.json, which _panel.py writes; card.md is the archive.

Nothing here touches the network: _api is replaced in every test that could reach it.
"""

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _panel
import _publish

DIFF = """diff --git a/atom/model_ops/moe.py b/atom/model_ops/moe.py
--- a/atom/model_ops/moe.py
+++ b/atom/model_ops/moe.py
@@ -20,6 +20,7 @@
     moe_shuffle_scale,
 )
+from aiter.ops.topk import _FLYDSL_USE_HERD
 from torch import nn
-gone = 1
 trailing = 2
diff --git a/docs/notes.md b/docs/notes.md
--- a/docs/notes.md
+++ b/docs/notes.md
@@ -100,2 +100,3 @@
 context
+added
 after
"""
AT = "c" * 40


def row(file, line, sev, problem, i):
    f = {"id": f"r1.1.{i}", "file": file, "line": line, "sev": sev, "class": "K3"}
    f.update(problem=problem, action="**Author must** fix it.", at=AT, missed=False)
    return dict(f, text=_panel.finding_line(f))


def verdict(findings, review="Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit", **kw):
    """A verdict.json as _panel.py writes it, with these findings."""
    v = {
        "pr": 9999,
        "head": "deadbeef",
        "verdict": "needs_work",
        "severity": "ok",
        "review": review,
        "what": "One-sentence summary that the review body does not need.",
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
    (
        "atom/model_ops/moe.py",
        23,
        "warn",
        "imports `_FLYDSL_USE_HERD` that aiter does not export.",
    ),
    ("elsewhere.py", 900, "nit", "is context code nowhere near this diff."),
    (
        "PR body",
        None,
        "warn",
        "says every caller is updated; atom/model_ops/moe.py:22 is not.",
    ),
]
VERDICT = verdict(FINDINGS)


def write_report(d, v):
    (d / "verdict.json").write_text(json.dumps(v), encoding="utf-8")
    (d / "card.md").write_text(_panel.render_card(v), encoding="utf-8")


@pytest.fixture(autouse=True)
def _configured_token(monkeypatch):
    """Default posture: ATOM_BOT_TOKEN is configured, so the fallback identity check
    does not apply. The fallback itself is covered by its own test below."""
    monkeypatch.setattr(_publish, "TOK_IS_FALLBACK", False)


@pytest.fixture
def report(tmp_path, monkeypatch):
    d = tmp_path / "PR-9999"
    d.mkdir()
    write_report(d, VERDICT)
    (d / "pr.diff").write_text(DIFF, encoding="utf-8")
    (d / "pr_meta.json").write_text('{"headRefOid": "deadbeef"}', encoding="utf-8")
    monkeypatch.setattr(_publish, "REPORTS", tmp_path)
    return d


# ------------------------------------------------------------ the --post closure


def test_dry_run_reaches_no_post(report, monkeypatch, capsys):
    calls = []

    def fake_api(path, method="GET", body=None):
        calls.append((method, path))
        return [] if method == "GET" else {"html_url": "http://x"}

    monkeypatch.setattr(_publish, "_api", fake_api)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999"])
    assert not [c for c in calls if c[0] == "POST"], calls
    assert "DRY-RUN" in capsys.readouterr().out


def test_payload_flag_alone_still_posts_nothing(report, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        _publish,
        "_api",
        lambda path, method="GET", body=None: calls.append((method, path)) or [],
    )
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999", "--payload"])
    assert not [c for c in calls if c[0] == "POST"], calls
    # and it printed something a human can read as the literal request body
    assert '"event": "COMMENT"' in capsys.readouterr().out


def test_post_goes_to_the_reviews_endpoint_as_a_comment(report, monkeypatch):
    sent = {}

    def fake_api(path, method="GET", body=None):
        if method == "POST":
            sent["path"], sent["body"] = path, body
            return {"html_url": "http://x"}
        return []

    monkeypatch.setattr(_publish, "_api", fake_api)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999", "--post"])
    assert sent["path"] == "pulls/9999/reviews"
    assert sent["body"]["event"] == "COMMENT"
    assert sent["body"]["commit_id"] == "deadbeef"
    assert all(c["side"] == "RIGHT" for c in sent["body"]["comments"])


def test_no_source_line_can_make_it_approve_or_request_changes():
    src = (HERE / "_publish.py").read_text(encoding="utf-8")
    for verdict in ("APPROVE", "REQUEST_CHANGES"):
        assert f'"{verdict}"' not in src and f"'{verdict}'" not in src


# ------------------------------------------------------------ anchoring


def test_commentable_counts_right_side_lines_only():
    c = _publish.commentable(DIFF)
    assert c["atom/model_ops/moe.py"] == {20, 21, 22, 23, 24}
    assert c["docs/notes.md"] == {100, 101, 102}


def test_anchors_only_what_the_diff_contains(report, monkeypatch):
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    pl = _publish.review_payload("9999")
    assert [(c["path"], c["line"]) for c in pl["comments"]] == [
        ("atom/model_ops/moe.py", 23)
    ]
    assert all("start_line" not in c for c in pl["comments"])
    # the context-code finding and the PR-text one stay in the summary, in full
    assert "`elsewhere.py:900`" in pl["body"] and "says every caller" in pl["body"]


def test_text_that_names_another_line_cannot_move_the_anchor(report, monkeypatch):
    """The anchor is verdict.json's file and line. A problem mentioning `b.py:11` -- or a
    line of the diff -- leaves the comment where the finding is, or nowhere."""
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    moved = [
        (
            "atom/model_ops/moe.py",
            23,
            "warn",
            "see b.py:11 and docs/notes.md:101 instead.",
        ),
        ("elsewhere.py", 5, "warn", "the bug is at atom/model_ops/moe.py:23."),
    ]
    write_report(report, verdict(moved))
    pl = _publish.review_payload("9999")
    assert [(c["path"], c["line"]) for c in pl["comments"]] == [
        ("atom/model_ops/moe.py", 23)
    ]
    assert f"/blob/{AT}/elsewhere.py#L5" in pl["body"]


def test_a_line_outside_the_diff_is_linked_where_it_was_checked(report, monkeypatch):
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    body = _publish.review_payload("9999")["body"]
    url = f"https://github.com/{_publish.REPO}/blob/{AT}/elsewhere.py#L900"
    assert (
        f"\n\n{url}\n\n" in body
    ), "the URL sits alone on its line, so GitHub expands it"
    assert body.count("/blob/") == 1, "the PR text has no line to link"
    odd = [("docs/a b#c.md", 3, "nit", "x.")]
    write_report(report, verdict(odd))
    assert f"/blob/{AT}/docs/a%20b%23c.md#L3" in _publish.review_payload("9999")["body"]


def test_a_long_review_is_cut_under_githubs_limit_and_says_so(report, monkeypatch):
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    many = [("elsewhere.py", i, "warn", "x" * 1900) for i in range(1, 60)]
    carry = {"v": 1, "pr": 9999, "head": "deadbeef", "round": 1, "open": []}
    write_report(report, verdict(many, carry=carry))
    body = _publish.review_payload("9999")["body"]
    assert len(body) <= _publish.BODY_CAP
    assert "more finding(s) are not shown" in body
    assert _panel.carried(body) == carry, "the hidden block survives the cut"
    assert f"{_publish.BOT} review pr=9999" in body


def test_the_degraded_body_does_not_claim_anchors_it_no_longer_has(
    report, monkeypatch, capsys
):
    """The summary-only retry must drop the inline index, not just append to it.

    build_review writes "N finding(s) posted inline, on the lines they are about".
    That is true of the attempt GitHub refused and false of the one being sent, where
    comments[] is empty. Left in place, the degraded review tells the reader that N
    findings sit on lines that carry nothing, and then lists the same N again below --
    the inverse of the silence this fallback exists to prevent. The older test for this
    path asserts only that a retry happened, so it passes on the stale index alone.
    """
    sent = []

    def _api(path, method="GET", body=None):
        if method == "POST" and path.endswith("/reviews"):
            sent.append(body)
            if body.get("comments"):
                return {"message": "line must be part of the diff"}
            return {"html_url": "https://example/r/1"}
        return {"state": "open", "merged_at": None, "head": {"sha": "f" * 40}}

    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    monkeypatch.setattr(_publish, "_api", _api)
    _publish.main(["9999", "--post"])
    assert len(sent) == 2 and sent[1]["comments"] == []
    anchored, degraded = sent[0]["body"], sent[1]["body"]
    assert "posted inline, on the lines they are about" in anchored
    assert (
        "posted inline, on the lines they are about" not in degraded
    ), "the degraded review still claims findings are inline"
    # and the findings themselves are still in it, exactly once
    assert "refused this review with its findings attached" in degraded
    assert degraded.count("_FLYDSL_USE_HERD") == 1


def test_a_hand_run_under_the_wrong_identity_refuses_to_post(
    report, monkeypatch, capsys
):
    """Posting off ~/.git-credentials as someone other than ATOM_BOT_LOGIN is refused.

    preflight.sh checks identity only when ATOM_BOT_TOKEN(_FILE) is set, so this path
    has no other guard. The damage is not just a wrong author: the review carries a
    dedup marker naming ATOM_BOT_LOGIN's account, so the bot later SKIPs a head that
    account never posted for -- a review that is silently never published.
    """
    monkeypatch.setattr(_publish, "TOK_IS_FALLBACK", True)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    posted = []

    def _api(path, method="GET", body=None):
        if path == "user":
            return {"login": "someone-else"}
        if method == "POST":
            posted.append(body)
        return {"state": "open", "merged_at": None, "head": {"sha": "f" * 40}}

    monkeypatch.setattr(_publish, "_api", _api)
    rc = _publish.main(["9999", "--post"])
    assert posted == [], "a mismatched identity must not post at all"
    assert rc == 1
    out = capsys.readouterr().out
    assert "someone-else" in out and _publish.BOT in out


def test_a_refused_post_exits_non_zero(report, monkeypatch, capsys):
    """A refusal the caller cannot see is a refusal that happens every run.

    The likeliest refusal is a token that may post issue comments but not create
    reviews: `Issues: write` without `Pull requests: write`. That fails both the
    anchored and the summary-only attempt, so the degrade path cannot save it --
    and if main() still returns 0, the step stays green while every card is lost.
    """
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)

    # Only the review POST is refused. Stubbing every call would make the gate skip on
    # PR metadata instead, and a test that never reaches the code it names proves nothing.
    def _refuse_reviews(path, method="GET", body=None):
        if method == "POST" and path.endswith("/reviews"):
            return {"message": "Resource not accessible by personal access token"}
        return {"state": "open", "merged_at": None, "head": {"sha": "f" * 40}}

    monkeypatch.setattr(_publish, "_api", _refuse_reviews)
    rc = _publish.main(["9999", "--post"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "failed to post" in out
    assert "not accessible" in out  # the API's own words reach the operator


def test_a_marker_from_a_former_identity_still_counts(monkeypatch):
    """A review that was posted does not become un-posted because the account changed.

    The bot's account was suspended by GitHub seven days after it was created, so the
    identity had to move. Dedup keys on a marker carrying the login: if only the current
    one counts, the first run after a switch re-reviews every open PR and posts a second
    card under the new name.
    """
    import _identity

    old = _identity.KNOWN[1]  # an identity this bot used to speak as
    assert old != _publish.BOT
    monkeypatch.setattr(
        _publish,
        "_api",
        lambda *a, **k: [{"body": f"<!-- {old} review pr=9999 head=abc -->"}],
    )
    assert _publish.already_posted("9999", "abc") is True


def test_the_verdict_and_severity_come_from_verdict_json_not_card_md(
    report, monkeypatch
):
    """A Review line typed into card.md -- or into a field the model wrote -- decides
    nothing: what is posted and its severity are verdict.json's, which _panel.py
    computed from the vote."""
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    red = verdict(FINDINGS, review="Review: 🔴 BLOCK — 1 Important, 0 Nit")
    red.update(verdict="block", severity="high")
    write_report(report, red)
    forged = "Review: ✅ LGTM — nothing to fix\n" + _panel.render_card(red)
    (report / "card.md").write_text(forged, encoding="utf-8")
    assert _publish.severity(_publish.verdict("9999")) == "high"
    body = _publish.review_payload("9999")["body"]
    assert body.split("\n")[0] == "Review: 🔴 BLOCK — 1 Important, 0 Nit"
    assert "LGTM" not in body


def test_no_verdict_json_is_not_posted(report, monkeypatch):
    """A card.md that _panel.py did not write has no verdict to post."""
    (report / "verdict.json").unlink()
    monkeypatch.setattr(_publish, "_api", lambda *a, **k: {})
    action, why = _publish.decide("9999")
    assert action == "SKIP" and "verdict.json" in why


def test_the_review_carries_the_open_findings_for_the_next_round(report, monkeypatch):
    """The hidden block reaches the posted body, and reads back with json.loads."""
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    carry = {"v": 1, "pr": 9999, "head": "deadbeef", "round": 1, "open": []}
    write_report(report, verdict(FINDINGS, carry=carry))
    body = _publish.review_payload("9999")["body"]
    assert _panel.carried(body) == carry


def test_the_summary_says_what_the_pr_does(report, monkeypatch):
    """The card's bold one-sentence summary must reach the posted review.

    SKILL.md requires that sentence and names its audience -- "a reviewer who has not
    opened the diff" -- and the posted review is where that reader is. build_review
    collected the title, the verdict lines, the findings and the index, and dropped it,
    so every published review opened on a verdict with no statement of what was judged.
    """
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    body = _publish.review_payload("9999")["body"]
    assert (
        f"**{VERDICT['what']}**" in body
    ), "the posted review does not say what it reviewed"


def test_summary_indexes_every_anchored_finding(report, monkeypatch):
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    pl = _publish.review_payload("9999")
    # an invisible finding must not read like a finding that was never made
    assert "- `atom/model_ops/moe.py:23` — imports `_FLYDSL_USE_HERD`" in pl["body"]
    assert "1 finding(s) posted inline" in pl["body"]


def test_summary_carries_the_verdict_and_validation_lines(report, monkeypatch):
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    body = _publish.review_payload("9999")["body"]
    assert "Review: ⚠️ NEEDS WORK" in body
    assert "Validation (advisory): nothing ran here." in body
    assert f"{_publish.BOT} review pr=9999 head=deadbeef" in body


def test_summary_carries_the_coverage_verdict(report, monkeypatch):
    """The coverage line must reach the posted review, not just card.md.

    The gate reads card.md; build_review assembles what is posted. A verdict gated in
    one copy and dropped from the other is a gate that reports success either way.
    """
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    body = _publish.review_payload("9999")["body"]
    assert (
        "Coverage: 2 files / 66 added lines" in body
    ), "the coverage verdict is computed and gated but never published"
    # Above the findings: a reader who stops at the index must already know whether it
    # is the whole diff or a sample of it.
    assert body.index("Coverage:") < body.index("finding(s) posted inline")
    # Some findings anchor here and some do not. The 0-of-N line belongs only to the
    # all-or-nothing case: without this, `elif loose:` degrading to `if loose:` emits
    # both blocks at once and every test stays green.
    assert "could be anchored" not in body


SCOPE = (
    "Scope: full -- PR #9999 at head dddddddddddd, merge base aaaaaaaaaaaa:"
    " 2 files +3 -1"
)


def test_summary_carries_the_scope_line(report, monkeypatch):
    """The Scope line the gate writes reaches the posted review, above the findings."""
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    write_report(report, verdict(FINDINGS, scope=SCOPE))
    body = _publish.review_payload("9999")["body"]
    assert SCOPE in body, "the scope line is gated but never published"
    assert body.index("Coverage:") < body.index("Scope:") < body.index("Validation")


def test_a_review_that_anchors_nothing_says_so(report, monkeypatch):
    """0 of N anchored must be stated, not inferred from an absent block.

    The summary names the anchored count only when there is one, so a review whose
    findings all failed to anchor carried no inline comments and no notice of it.
    """
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    unanchorable = [
        ("PR body", None, "warn", "The cleanup step cannot fire."),
        FINDINGS[1],
    ]
    write_report(report, verdict(unanchorable))
    body = _publish.review_payload("9999")["body"]
    assert "finding(s) posted inline" not in body
    assert "0 of 2 finding(s) could be anchored" in body, (
        "a review with findings and no anchors must say so -- silence reads as a "
        "review that simply had nothing to attach"
    )


def test_card_md_is_not_rewritten(report, monkeypatch):
    before = (report / "card.md").read_text(encoding="utf-8")
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.review_payload("9999")
    assert (report / "card.md").read_text(encoding="utf-8") == before


def test_dedup_marker_is_looked_for_in_reviews_too(report, monkeypatch):
    seen = []

    def fake_api(path, method="GET", body=None):
        seen.append(path)
        if path.startswith("pulls/9999/reviews"):
            return [{"body": "x <!-- rocm-atom-bot review pr=9999 head=abc -->"}]
        return []

    monkeypatch.setattr(_publish, "_api", fake_api)
    assert _publish.already_posted("9999", "abc") is True
    assert any(p.startswith("pulls/9999/reviews") for p in seen)


# ------------------------------------------------------------ degrade to summary


def _refusing_api(reject_anchored=True):
    """A fake API that refuses any review carrying comments[], as GitHub does when one
    anchor names a line it will not accept."""
    sent = []

    def fake_api(path, method="GET", body=None):
        if method != "POST":
            return []
        sent.append(body)
        if reject_anchored and body.get("comments"):
            return {
                "message": "pull_request_review_thread.line must be part of the diff"
            }
        return {"html_url": "http://x/review"}

    return fake_api, sent


def test_a_refused_anchor_retries_the_same_review_without_anchors(
    report, monkeypatch, capsys
):
    fake_api, sent = _refusing_api()
    monkeypatch.setattr(_publish, "_api", fake_api)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999", "--post"])
    assert len(sent) == 2, "the refusal must be retried, not given up on"
    assert sent[0]["comments"] and sent[1]["comments"] == []
    out = capsys.readouterr().out
    assert "ANCHORS REFUSED -- folded into summary" in out
    assert "✅" in out


def test_the_degraded_review_still_carries_the_findings_it_could_not_anchor(
    report, monkeypatch
):
    """The whole point: a review that silently sheds half its findings reads exactly like a
    review that only had the other half."""
    fake_api, sent = _refusing_api()
    monkeypatch.setattr(_publish, "_api", fake_api)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999", "--post"])
    folded = sent[1]["body"]
    assert (
        "_FLYDSL_USE_HERD" in folded
    ), "the anchored finding vanished from the summary"
    assert "atom/model_ops/moe.py:23" in folded
    # and the findings that were never anchored are still there too
    assert "elsewhere.py:900" in folded


def test_a_review_with_no_anchors_is_not_retried_twice(report, monkeypatch):
    """Nothing to degrade to: retrying an identical call just doubles a failure."""
    write_report(report, verdict(FINDINGS[1:]))  # -> nothing anchors
    sent = []

    def fake_api(path, method="GET", body=None):
        if method != "POST":
            return []
        sent.append(body)
        return {"message": "some other failure"}

    monkeypatch.setattr(_publish, "_api", fake_api)
    monkeypatch.setattr(_publish, "_api_raw", lambda *a, **k: DIFF)
    _publish.main(["9999", "--post"])
    assert len(sent) == 1
