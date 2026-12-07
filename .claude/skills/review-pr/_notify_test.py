#!/usr/bin/env python3
"""Drive _notify.py's main() over a fake transport (only urlopen is faked).

The property under test: `notified=true` reaches GITHUB_OUTPUT only when GitHub created
a comment; the report job (lost_review.py) stays quiet when it is set.

Usage: python3 -m pytest .claude/skills/review-pr/_notify_test.py
"""

import io
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _notify as MOD

REPO = "ROCm/ATOM"
PR = "42"
URL = f"https://api.github.com/repos/{REPO}/issues/{PR}/comments"


def drive(scn, tmp_path, monkeypatch, capsys):
    """Run main() end to end over a fake transport -> (rc, stdout, notified)."""

    def fake_urlopen(req, timeout=None):
        if "raises" in scn:
            raise scn["raises"]
        payload = scn["payload"]
        resp = io.BytesIO(b"" if payload is None else json.dumps(payload).encode())
        resp.status = scn["status"]
        resp.url = scn.get("landed", URL)
        return resp

    # Substitute only the socket call; Request, headers, URL and the id check stay real.
    monkeypatch.setattr(MOD.urllib.request, "urlopen", fake_urlopen)

    work = tmp_path / "ws"
    work.mkdir(exist_ok=True)
    (work / ".atom-review-status").write_text(
        scn.get("status_line", "model\tmodel backend unavailable"), encoding="utf-8"
    )
    out_file = tmp_path / "gh_output"
    for k, v in {
        "GITHUB_WORKSPACE": str(work),
        "GITHUB_OUTPUT": str(out_file),
        "ATOM_BOT_TOKEN": "tok",
        "GITHUB_REPOSITORY": REPO,
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(MOD.sys, "argv", ["_notify.py", PR])

    rc = MOD.main()
    notified = out_file.exists() and "notified=true" in out_file.read_text()
    return rc, capsys.readouterr().out, notified


def test_a_created_comment_is_reported_and_claims_notified(
    tmp_path, monkeypatch, capsys
):
    rc, out, notified = drive(
        {"status": 201, "payload": {"id": 999}}, tmp_path, monkeypatch, capsys
    )
    assert rc == 0
    assert notified is True
    assert "reported [model]" in out
    assert "999" in out, "the comment id is the evidence; log it so a reader can check"


def test_a_class_with_no_owner_routes_to_the_bot_owner(tmp_path, monkeypatch, capsys):
    """Whatever class run_one.sh writes, the failure reaches someone: one OWNERS lacks
    is the pipeline's (flow), never nobody's."""
    scn = {"status": 201, "payload": {"id": 7}, "status_line": "nosuchclass\tx"}
    rc, out, notified = drive(scn, tmp_path, monkeypatch, capsys)
    assert rc == 0 and notified is True
    assert "reported [flow]" in out


@pytest.mark.parametrize(
    "scn, frags",
    [
        pytest.param(
            {
                "status": 200,
                "payload": [{"id": 1}, {"id": 2}],
                # urllib downgrades POST -> GET across a 301, so a moved repo answers 200
                # with the existing comments and creates nothing. This shape broke production.
                "landed": "https://api.github.com/repos/ROCm/atom/issues/42/comments",
            },
            ["no comment was created", "redirected to"],
            id="redirected-post-returning-the-comment-list",
        ),
        pytest.param(
            {"status": 200, "payload": {}},
            ["no comment was created"],
            id="2xx-without-an-id",
        ),
        pytest.param(
            {"raises": OSError("boom")},
            ["boom"],
            id="raising-transport",
        ),
    ],
)
def test_a_post_that_creates_nothing_claims_nothing(
    scn, frags, tmp_path, monkeypatch, capsys
):
    rc, out, notified = drive(scn, tmp_path, monkeypatch, capsys)
    assert rc == 0, "a failed notice must not fail CI"
    assert (
        notified is False
    ), "a POST that created nothing must not silence the report job"
    assert URL in out, "every failure names the URL so a log reader can act"
    for frag in frags:
        assert frag in out
