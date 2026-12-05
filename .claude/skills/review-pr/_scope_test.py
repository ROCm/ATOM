# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scope gate on a real git repository: a PR that modifies, adds, removes,
renames and changes a binary file, against GitHub file rows written by hand; and
the round it is, from the reviews already posted on it."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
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
CARD = "## ATOM PR #7\n\nReview: ✅ LGTM\nCoverage: all\nScope: full -- typed\n"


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
def pr(tmp_path):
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
    meta = {"number": 7, "baseRefOid": base, "headRefOid": head}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    rows = "".join(json.dumps(r) + "\n" for r in GITHUB)
    (work / _scope.PR_FILES).write_text(rows, encoding="utf-8")
    (work / "card.md").write_text(CARD, encoding="utf-8")
    return root, work


def gate(root, work):
    return _scope.gate(work / "card.md", work, root)


def test_the_whole_diff_passes_and_the_script_writes_the_scope_line(pr):
    root, work = pr
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8").splitlines()
    scope = [x for x in card if x.startswith("Scope:")]
    assert len(scope) == 1, "the model's own Scope line must be replaced, not kept"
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


def review(head, body):
    return {"commit": {"oid": head}, "body": body, "submittedAt": "2026-12-01"}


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
    posted = "Review: x\nScope: full -- PR #7 round 1, the whole diff; at head ..."
    meta.update(headRefOid=head, reviews=[review(old, posted), review(old, "LGTM")])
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


def test_a_review_without_a_written_scope_line_is_not_a_round(pr):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    meta["reviews"] = [review("e" * 40, "Scope: full -- typed by hand, not the gate")]
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 0
    assert "round 1, the whole diff" in (work / "card.md").read_text(encoding="utf-8")


def test_a_last_reviewed_head_that_is_gone_makes_a_full_round(pr):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    gone = "Scope: delta -- PR #7 round 1"
    meta["reviews"] = [review("e" * 40, gone)]
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _scope.record(work, root)
    assert gate(root, work) == 0
    card = (work / "card.md").read_text(encoding="utf-8")
    assert (
        "Scope: full -- PR #7 round 2, the whole diff (last reviewed head eeee" in card
    )
    assert not (work / _scope.RANGE_DIFF).exists()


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
