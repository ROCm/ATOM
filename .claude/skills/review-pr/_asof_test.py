# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A PR rebuilt as of an earlier head: on a real git repository whose commits carry
fixed dates, against API records written by hand."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _asof

DAY = 86400
T0 = 1_780_000_000  # the base's commit time
HEAD_AT = T0 + 2 * DAY


def iso(t):
    return _asof.datetime.datetime.fromtimestamp(
        t, _asof.datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(root, *args, at=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t")
    env.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    if at:
        env.update(GIT_AUTHOR_DATE=f"@{at} +0000", GIT_COMMITTER_DATE=f"@{at} +0000")
    cmd = ["git", "-C", str(root), *args]
    return (
        subprocess.run(cmd, env=env, capture_output=True, check=True)
        .stdout.decode()
        .strip()
    )


def commit(root, name, at):
    (root / name).write_text(name, encoding="utf-8")
    run(root, "add", "-A")
    run(root, "commit", "-q", "-m", name, at=at)
    return run(root, "rev-parse", "HEAD")


def raw_of(work):
    """Where fetch.sh puts the API's raw records: beside WORK, never in it."""
    return work.parent / "raw"


@pytest.fixture
def pr(tmp_path):
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    raw_of(work).mkdir()
    run(root, "init", "-q", "-b", "main")
    commit(root, "base.py", T0)
    on_time = commit(root, "main1.py", T0 + DAY)  # main, before the head
    run(root, "checkout", "-q", "-b", "pr", on_time)
    head = commit(root, "pr.py", HEAD_AT)
    run(root, "checkout", "-q", "main")
    later = commit(root, "main2.py", HEAD_AT + DAY)  # main, after the head
    before, after = iso(HEAD_AT - 60), iso(HEAD_AT + 60)
    meta = {
        "number": 7,
        "title": "fix: x (now)",
        "body": "body now, after review",
        "headRefOid": "f" * 40,
        "baseRefOid": later,
        "state": "MERGED",
        "mergedAt": after,
        "mergeCommit": {"oid": later},
        "labels": [{"name": "fixed-after-review"}],
        "reviews": [
            {"id": "R1", "submittedAt": before},
            {"id": "R2", "submittedAt": after},
            {"id": "R3", "submittedAt": before, "includesCreatedEdit": True},
        ],
        # C1 written before the head and never edited; C2 written before it and
        # edited after (a bot's triage comment updated in place); C3 written after.
        "comments": [{"id": "C1"}, {"id": "C2"}, {"id": "C3"}],
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rows = [
        {"node_id": "R1", "user": "bot", "commit_id": head, "submitted_at": before},
        {"node_id": "R2", "user": "valarLip", "commit_id": head, "submitted_at": after},
        {"node_id": "R3", "user": "edited", "commit_id": head, "submitted_at": before},
    ]
    (work / _asof.REVIEWS).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    issue = [
        {"node_id": "C1", "updated_at": before},
        {"node_id": "C2", "updated_at": after},
        {"node_id": "C3", "updated_at": after},
    ]
    (raw_of(work) / _asof.ISSUE).write_text(
        "".join(json.dumps(r) + "\n" for r in issue), encoding="utf-8"
    )
    inline = [{"updated_at": before}, {"updated_at": after}, {"updated_at": None}]
    (work / _asof.INLINE).write_text(json.dumps(inline), encoding="utf-8")
    renames = [
        {"created_at": iso(HEAD_AT - DAY), "rename": {"from": "wip", "to": "fix: x"}},
        {"created_at": after, "rename": {"from": "fix: x", "to": "fix: x (now)"}},
    ]
    (raw_of(work) / _asof.RENAMES).write_text(
        "".join(json.dumps(r) + "\n" for r in renames), encoding="utf-8"
    )
    edits = {"totalCount": 3, "nodes": []}
    edits["nodes"] = [
        {"createdAt": after, "diff": "body now, after review"},
        {"createdAt": iso(HEAD_AT - DAY), "diff": "body at the head"},
        {"createdAt": iso(HEAD_AT - DAY), "diff": "body as first written"},
    ]
    pull = {"body": "body now, after review", "userContentEdits": edits}
    graph = {"data": {"repository": {"pullRequest": pull}}}
    (raw_of(work) / _asof.EDITS).write_text(json.dumps(graph), encoding="utf-8")
    issue = {
        "number": 5,
        "title": "crash on x (now)",
        "body": "fixed by #7 -- see the patch",
        "createdAt": iso(T0),
        "userContentEdits": {
            "totalCount": 2,
            "nodes": [
                {"createdAt": after, "diff": "fixed by #7 -- see the patch"},
                {"createdAt": iso(T0), "diff": "crash report"},
            ],
        },
    }
    (raw_of(work) / _asof.ISSUE_RAW).write_text(json.dumps(issue), encoding="utf-8")
    renamed = {
        "created_at": after,
        "rename": {"from": "crash on x", "to": "crash on x (now)"},
    }
    (raw_of(work) / _asof.ISSUE_RENAMES).write_text(
        json.dumps(renamed) + "\n", encoding="utf-8"
    )
    return root, work, head, on_time, later


def test_nothing_dated_after_the_head_survives(pr):
    root, work, head, on_time, later = pr
    _asof.rewrite(work, raw_of(work), head, root, later)
    meta = json.loads((work / "pr_meta.json").read_text())
    assert meta["headRefOid"] == head and meta["asOf"]["base"] == on_time
    assert "f" * 40 not in json.dumps(meta), "the PR's current head is not kept"
    raw = {
        _asof.RENAMES,
        _asof.EDITS,
        _asof.ISSUE,
        _asof.ISSUE_RAW,
        _asof.ISSUE_RENAMES,
    }
    assert not raw & {x.name for x in work.iterdir()}, "no raw record is in WORK"
    assert [r["id"] for r in meta["reviews"]] == ["R1"], "a later or edited review"
    assert [c["id"] for c in meta["comments"]] == ["C1"], "a comment edited later"
    assert meta["title"] == "fix: x" and meta["body"] == "body at the head"
    assert meta["state"] == "OPEN" and meta["mergedAt"] is None
    assert meta["mergeCommit"] is None and meta["labels"] == []
    assert meta["baseRefOid"] == on_time, "the base tip as of the head, not today's"
    assert meta["files"] == [{"path": "pr.py"}]
    rows = (work / _asof.REVIEWS).read_text().splitlines()
    assert [json.loads(r)["user"] for r in rows] == ["bot"]
    inline = json.loads((work / _asof.INLINE).read_text())
    assert len(inline) == 1, "a later-edited comment and an undated one are dropped"
    linked = json.loads((work / _asof.LINKED).read_text())
    assert linked == {
        "number": 5,
        "title": "crash on x",
        "body": "crash report",
    }, "the issue's title before its rename, and its body before its one edit"


def test_an_issue_opened_after_the_head_is_dropped(pr):
    root, work, head, _, later = pr
    raw = json.loads((raw_of(work) / _asof.ISSUE_RAW).read_text())
    raw["createdAt"] = iso(HEAD_AT + 60)
    (raw_of(work) / _asof.ISSUE_RAW).write_text(json.dumps(raw), encoding="utf-8")
    line = _asof.rewrite(work, raw_of(work), head, root, later)
    assert not (work / _asof.LINKED).exists() and "opened after the head" in line
    (raw_of(work) / _asof.ISSUE_RAW).write_text("{}", encoding="utf-8")
    assert "linked issue none" in _asof.rewrite(work, raw_of(work), head, root, later)


def test_a_record_dated_exactly_at_the_head_is_kept():
    rows = [{"t": iso(HEAD_AT)}, {"t": iso(HEAD_AT + 1)}]
    assert _asof.kept(rows, "t", HEAD_AT) == rows[:1]


def test_the_base_tip_follows_the_first_parent(pr, tmp_path):
    """A side branch merged into main after the head, with a commit dated before it,
    was not main's tip at the head."""
    root, _, _, on_time, _ = pr
    run(root, "checkout", "-q", "-b", "side", on_time)
    commit(root, "side.py", HEAD_AT - 60)
    run(root, "checkout", "-q", "main")
    run(root, "merge", "-q", "--no-ff", "-m", "merge", "side", at=HEAD_AT + 2 * DAY)
    tip = run(root, "rev-parse", "HEAD")
    assert _asof.base_at(root, tip, HEAD_AT, None) == on_time


def test_a_base_that_already_holds_the_merge_commit_is_refused(pr):
    """The PR's own merge commit, dated at or before the head (a squash of an older
    head, a clock skew), in the base of that time: the replay would read its answer."""
    root, work, head, on_time, later = pr
    with pytest.raises(_asof._scope.ScopeError, match="already holds the PR's merge"):
        _asof.base_at(root, later, HEAD_AT, on_time)
    meta = json.loads((work / "pr_meta.json").read_text())
    meta["mergeCommit"] = {"oid": on_time}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert (
        _asof.main(["rewrite", str(work), str(raw_of(work)), head, str(root), later])
        == 1
    )


def test_a_merge_commit_git_cannot_place_is_refused(pr):
    root, _, _, _, later = pr
    with pytest.raises(_asof._scope.ScopeError):
        _asof.base_at(root, later, HEAD_AT, "e" * 40)


def test_no_commit_of_the_branch_before_the_head_is_refused(pr):
    root, _, _, _, later = pr
    with pytest.raises(_asof._scope.ScopeError, match="dated before the head"):
        _asof.base_at(root, later, T0 - DAY, None)


def test_a_replay_ships_the_skill_without_its_cases_tests_and_reports(tmp_path):
    skill, dest = tmp_path / "review-pr", tmp_path / "out"
    for rel in (
        "SKILL.md",
        "rules.md",
        "prompts/worker.md",
        "_panel.py",
        "run_one.sh",
        "evals/cases.yaml",
        "evals/README.md",
        "reports/PR-1/card.md",
        "_panel_test.py",
        "_panel_test.sh",
        "selftest.sh",
        "testdata/x.diff",
        "__pycache__/_panel.cpython-311.pyc",
        "scripts/__pycache__/a.pyc",
    ):
        (skill / rel).parent.mkdir(parents=True, exist_ok=True)
        (skill / rel).write_text(rel, encoding="utf-8")
    (skill / "run_one.sh").chmod(0o755)
    _asof.ship(skill, dest)
    got = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    assert got == [
        "SKILL.md",
        "_panel.py",
        "prompts/worker.md",
        "rules.md",
        "run_one.sh",
    ]
    assert os.access(dest / "run_one.sh", os.X_OK), "modes are kept"


def test_no_edit_history_withholds_the_body(pr):
    root, work, head, _, later = pr
    (raw_of(work) / _asof.EDITS).unlink()
    line = _asof.rewrite(work, raw_of(work), head, root, later)
    meta = json.loads((work / "pr_meta.json").read_text())
    assert meta["body"] == "" and "withheld" in line


def test_the_body_before_any_edit_at_the_cutoff_is_the_first_text():
    edits = {"totalCount": 2, "nodes": [{"createdAt": iso(T0 + 9), "diff": "b"}]}
    edits["nodes"].append({"createdAt": iso(T0 + 9), "diff": "a"})
    pull = {"body": "b", "userContentEdits": edits}
    assert _asof.body_at(pull, T0) == ("a", "as first written")
    never = {"body": "same", "userContentEdits": {"totalCount": 0, "nodes": []}}
    assert _asof.body_at(never, T0)[0] == "same"
    once = {"body": "now", "userContentEdits": {"totalCount": 1, "nodes": []}}
    once["userContentEdits"]["nodes"] = [{"createdAt": iso(T0 + 9), "diff": "first"}]
    assert _asof.body_at(once, T0) == (
        "first",
        "as first written",
    ), "one edit is an edit"
    many = {"body": "x", "userContentEdits": {"totalCount": 101, "nodes": []}}
    assert _asof.body_at(many, T0)[0] is None
    # A history that lists fewer edits than it counts may lack the first one: the
    # oldest edit read is then not the text as first written.
    short = {"body": "x", "userContentEdits": {"totalCount": 3, "nodes": []}}
    short["userContentEdits"]["nodes"] = [
        {"createdAt": iso(T0 + 9), "diff": "third"},
        {"createdAt": iso(T0 + 8), "diff": "second"},
    ]
    assert _asof.body_at(short, T0) == (None, "withheld: 3 edits, 2 of them read")


def test_the_title_at_the_cutoff_is_the_old_title_of_the_next_rename():
    renames = [
        {"created_at": iso(T0 + 5), "rename": {"from": "b", "to": "c"}},
        {"created_at": iso(T0 + 2), "rename": {"from": "a", "to": "b"}},
    ]
    assert _asof.title_at("c", renames, T0) == "a"
    assert _asof.title_at("c", renames, T0 + 2) == "b", "a rename at the cutoff is in"
    assert _asof.title_at("c", renames, T0 + 3) == "b"
    assert _asof.title_at("c", renames, T0 + 9) == "c"


def test_an_undated_linked_issue_is_dropped(pr):
    """No createdAt says nothing about when it was opened: it is not kept."""
    root, work, head, _, later = pr
    raw = json.loads((raw_of(work) / _asof.ISSUE_RAW).read_text())
    del raw["createdAt"]
    (raw_of(work) / _asof.ISSUE_RAW).write_text(json.dumps(raw), encoding="utf-8")
    line = _asof.rewrite(work, raw_of(work), head, root, later)
    assert not (work / _asof.LINKED).exists() and "withheld" in line


@pytest.mark.parametrize("moved", [True, False])
def test_as_of_says_whether_the_prs_head_moved_since(pr, moved):
    """A fact the Scope line needs (_scope.scope_line), never the later head's sha."""
    root, work, head, _, later = pr
    if not moved:
        meta = json.loads((work / "pr_meta.json").read_text())
        (work / "pr_meta.json").write_text(json.dumps(dict(meta, headRefOid=head)))
    _asof.rewrite(work, raw_of(work), head, root, later)
    meta = json.loads((work / "pr_meta.json").read_text())
    assert meta["asOf"]["later_head"] is moved
