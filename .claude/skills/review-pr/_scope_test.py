# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scope gate on a real git repository: a PR that modifies, adds, removes,
renames and changes a binary file, against GitHub file rows written by hand; and
the round it is, and what the last round left open, from the reviews posted on it."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel
import _scope

ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
MOVED = "".join(f"line {i}\n" for i in range(40))
# What GitHub's pulls/N/files says for the head the fixture builds.
GITHUB = [
    {"filename": "a.py", "status": "modified", "additions": 1, "deletions": 1},
    {"filename": "new.py", "status": "added", "additions": 2, "deletions": 0},
    {"filename": "gone.py", "status": "removed", "additions": 0, "deletions": 1},
    {"filename": "moved.txt", "status": "renamed", "additions": 1, "deletions": 0},
    {"filename": "logo.bin", "status": "modified", "additions": 0, "deletions": 0},
]
VERDICT = {
    "review": "Review: ✅ LGTM — 0 Important, 0 Nit, nothing to fix",
    "what": "Does x.",
    "coverage": "Coverage: all",
    "scope": "Scope: full -- typed",
    "validation": "Validation (advisory): N/A -- none",
    "notes": ["Panel: 1 finder(s)"],
    "findings": [],
    "carry": None,
}


def run(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        env=ENV,
        capture_output=True,
        check=True,
    ).stdout


def commit(root, files, gone=()):
    for name, data in files.items():
        (root / name).write_bytes(data.encode() if isinstance(data, str) else data)
    for name in gone:
        run(root, "rm", "-q", name)
    run(root, "add", "-A")
    run(root, "commit", "-q", "-m", "c")
    return run(root, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def pr(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_BOT_LOGIN", "aiter-bot")
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    base = commit(
        root,
        {"a.py": "x = 1\n", "gone.py": "y\n", "old.txt": MOVED, "logo.bin": b"\0a"},
    )
    run(root, "mv", "old.txt", "moved.txt")
    head = commit(
        root,
        {"a.py": "x = 2\n", "new.py": "1\n2\n", "moved.txt": MOVED + "end\n"},
        gone=("gone.py",),
    )
    (root / "logo.bin").write_bytes(b"\0b")
    head = commit(root, {})
    meta = {
        "number": 7,
        "baseRefOid": base,
        "headRefOid": head,
        "author": {"login": "dev"},
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    rows = "".join(json.dumps(r) + "\n" for r in GITHUB)
    (work / _scope.PR_FILES).write_text(rows, encoding="utf-8")
    _panel.write_verdict(work, VERDICT)
    return root, work


def gate(root, work):
    return _scope.gate(work, root)


def test_the_whole_diff_passes_and_the_script_writes_the_scope_line(pr):
    root, work = pr
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8").splitlines()
    scope = [x for x in card if x.startswith("Scope:")]
    assert len(scope) == 1, "the Scope line is the gate's, replaced, never kept"
    assert json.loads((work / "verdict.json").read_text())["scope"] == scope[0]
    assert scope[0].startswith("Scope: full -- PR #7 round 1, the whole diff; at head ")
    assert scope[0].endswith(": 5 files +4 -2")
    assert card.index(scope[0]) == card.index("Coverage: all") + 1


def test_a_diff_missing_a_file_is_partial(pr):
    root, work = pr
    text = (work / "pr.diff").read_text(encoding="utf-8")
    cut = text.index("diff --git a/gone.py")
    rest = text.index("diff --git", cut + 1)
    (work / "pr.diff").write_text(text[:cut] + text[rest:], encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 1
    assert "Scope: partial -- PR #7" in (work / "card.md").read_text(encoding="utf-8")


def test_github_disagreeing_on_a_count_is_partial(pr):
    root, work = pr
    rows = [dict(r, additions=9) if r["filename"] == "a.py" else r for r in GITHUB]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 1


def test_a_path_in_the_scope_line_cannot_hide_the_card(pr):
    root, work = pr
    rows = GITHUB + [dict(GITHUB[0], filename="<!-- x.py")]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 1
    card = (work / "card.md").read_text(encoding="utf-8")
    assert "&lt;!-- x.py" in card and "<!--" not in card


def test_github_missing_a_file_is_partial(pr):
    root, work = pr
    text = "".join(json.dumps(r) + "\n" for r in GITHUB[1:])
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 1


def test_a_diff_edited_after_fetch_fails(pr):
    root, work = pr
    _scope.record(work, root)
    with (work / "pr.diff").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    assert gate(root, work) == 1
    card = (work / "card.md").read_text(encoding="utf-8")
    assert "Scope: unverified -- PR #7: pr.diff changed" in card


def test_a_head_git_does_not_have_is_unverified(pr):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    meta["headRefOid"] = "f" * 40
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 1
    assert "Scope: unverified" in (work / "card.md").read_text(encoding="utf-8")


def test_no_record_from_fetch_fails(pr):
    root, work = pr
    assert gate(root, work) == 1


def test_numstat_reads_a_rename_entry():
    raw = b"1\t2\ta.py\x003\t0\t\x00old.txt\x00new.txt\x00-\t-\tlogo.bin\x00"
    want = {"a.py": (1, 2), "new.txt": (3, 0), "logo.bin": (0, 0)}
    assert _scope.numstat(raw) == want


def test_name_status_reads_a_rename_entry():
    raw = b"M\x00a.py\x00R087\x00old.txt\x00new.txt\x00D\x00gone.py\x00"
    want = {"a.py": "M", "new.txt": "R", "gone.py": "D"}
    assert _scope.name_status(raw) == want


def review(head, body, user="aiter-bot", assoc="NONE", at="2026-12-01T00:00:00Z"):
    """A row of reviews.jsonl as fetch.sh saves it from the REST API."""
    return {
        "user": user,
        "author_association": assoc,
        "commit_id": head,
        "submitted_at": at,
        "body": body,
    }


def bot(head, ids, at="2026-12-01T00:00:00Z", user="aiter-bot", pr=7):
    """A review this skill posted at `head`, its block carrying `ids` open."""
    carry = {
        "v": 1,
        "pr": pr,
        "head": head,
        "round": 1,
        "open": [{"id": i} for i in ids],
    }
    return review(head, "Review: x\n\n" + _panel.carry_line(carry), user=user, at=at)


def post(work, *rows):
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.REVIEWS).write_text(text, encoding="utf-8")


def rebased(root, work):
    """Post a round-1 review at the fixture's head, then amend it: a new head."""
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    old, base = meta["headRefOid"], meta["baseRefOid"]
    head = commit(root, {"a.py": "x = 3\n"})
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    rows = [
        dict(r, additions=1, deletions=1) if r["filename"] == "a.py" else r
        for r in GITHUB
    ]
    (work / _scope.PR_FILES).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    post(work, bot(old, ["r1.1.1"]))
    meta.update(headRefOid=head)
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return old, head


def test_a_later_head_is_a_delta_round_with_its_range_diff(pr):
    root, work = pr
    old, head = rebased(root, work)
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8")
    assert f"Scope: delta -- PR #7 round 2, the delta {old[:12]}..{head[:12]}" in card
    assert (work / _scope.RANGE_DIFF).read_bytes()
    kept = json.loads((work / _scope.RECORD).read_text())
    assert kept["delta"] == ["a.py"], "only a.py changed between the two heads"
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert prior == [{"id": "r1.1.1"}]


def test_only_this_skills_own_reviews_are_rounds(pr):
    """Not the author, not a maintainer, not another login in _identity.KNOWN, not a
    review without a block, not this head, and one head once."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    b, c, d = "b" * 40, "c" * 40, "d" * 40
    rows = [
        review(b, "x", user="dev", assoc="MEMBER"),
        bot(b, ["r1.1.9"], user="maint", at="2026-12-01T01:00:00Z"),
        bot(c, ["r1.1.8"], user="rocm-atom-bot", at="2026-12-01T02:00:00Z"),
        bot(d, ["r1.1.1"], at="2026-12-01T03:00:00Z"),
        bot(d, ["r1.1.1"], at="2026-12-01T04:00:00Z"),
        bot(meta["headRefOid"], ["r2.1.1"], at="2026-12-01T05:00:00Z"),
    ]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 2 and info["old_head"] == d
    assert _scope.prior_open(meta, rows) == [{"id": "r1.1.1"}]


def test_the_login_the_bot_posts_as_is_the_one_trusted(pr, monkeypatch):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    rows = [bot("b" * 40, ["r1.1.1"]), bot("c" * 40, ["r1.1.2"], user="new-bot")]
    monkeypatch.setenv("ATOM_BOT_LOGIN", "new-bot")
    assert _scope.round_of(meta, rows, root)["old_head"] == "c" * 40
    assert _scope.prior_open(meta, rows) == [{"id": "r1.1.2"}]


def test_the_open_findings_are_the_newest_blocks_in_time_order(pr):
    root, work = pr
    old = bot("b" * 40, ["r1.1.1"], at="2026-12-01T00:00:00Z")
    new = bot("c" * 40, ["r2.1.1", "r2.1.2"], at="2026-12-02T00:00:00Z")
    new_body = _panel.carried(new["body"])
    new_body["open"].append({"file": "a.py"})  # no id: not an open finding
    new["body"] = _panel.carry_line(new_body)
    post(work, new, old)  # the API's order is not trusted
    _scope.record(work, root)
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert prior == [{"id": "r2.1.1"}, {"id": "r2.1.2"}]


@pytest.mark.parametrize(
    "body",
    [
        "Review: x (the block was edited away)",
        "<!-- review-pr:{corrupt -->",
        _panel.carry_line({"v": 1, "pr": 7, "head": "f" * 40, "round": 2, "open": []}),
        _panel.carry_line({"v": 1, "pr": 8, "head": "c" * 40, "round": 2, "open": []}),
        _panel.carry_line({"v": 1, "pr": 7, "head": "c" * 40, "round": 2, "open": "x"}),
    ],
)
def test_a_newest_review_without_a_valid_block_resets_the_round(pr, body):
    """Never an older review's list: the round is full and carries nothing over."""
    root, work = pr
    post(
        work,
        bot("b" * 40, ["r1.1.1"]),
        review("c" * 40, body, at="2026-12-02T00:00:00Z"),
    )
    _scope.record(work, root)
    assert (work / "prior.jsonl").read_text() == ""
    assert json.loads((work / _scope.RECORD).read_text())["delta"] is None
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8")
    assert (
        "Scope: full -- PR #7 round 2, the whole diff (the last review by aiter-bot"
        in card
    )
    assert "carries no valid review-pr block" in card


def test_a_review_with_no_trusted_author_is_not_a_round(pr):
    root, work = pr
    post(work, review("e" * 40, "Scope: full -- typed by hand", user="x", assoc="NONE"))
    _scope.record(work, root)
    assert gate(root, work) == 0
    assert "round 1, the whole diff" in (work / "card.md").read_text(encoding="utf-8")


def test_a_last_reviewed_head_that_is_gone_makes_a_full_round(pr):
    root, work = pr
    post(work, bot("e" * 40, ["r1.1.1"]))
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8")
    assert (
        "Scope: full -- PR #7 round 2, the whole diff (last reviewed head eeee" in card
    )
    assert not (work / _scope.RANGE_DIFF).exists()


def test_no_verdict_to_write_into_is_red(pr):
    root, work = pr
    _scope.record(work, root)
    (work / "verdict.json").unlink()
    assert gate(root, work) == 1


def test_a_historical_head_compares_git_with_the_diff_alone(pr):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    meta["githubHeadRefOid"] = "d" * 40
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / _scope.PR_FILES).unlink()
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8")
    assert (
        "historical head" in card and "GitHub's file list is for dddddddddddd" in card
    )


def test_no_github_file_list_is_unverified(pr):
    root, work = pr
    (work / _scope.PR_FILES).unlink()
    _scope.record(work, root)
    assert gate(root, work) == 1
    assert "Scope: unverified" in (work / "card.md").read_text(encoding="utf-8")
