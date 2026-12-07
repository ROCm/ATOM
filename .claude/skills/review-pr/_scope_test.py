# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Scope line fetch.sh records, on a real git repository: a PR that modifies,
adds, removes, renames and changes a binary file, against GitHub file rows written by
hand; and the round it is, and what the last round left open, from the reviews posted
on it."""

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
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")  # no review yet
    return root, work


def scope(root, work):
    """(the Scope line, whether it is whole) as record writes them into scope.json."""
    _scope.record(work, root)
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    return kept["line"], kept["whole"]


def test_the_whole_diff_passes_and_the_script_writes_the_scope_line(pr):
    root, work = pr
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith("Scope: full -- PR #7 round 1, the whole diff; at head ")
    assert line.endswith(": 5 files +4 -2")


def test_a_diff_missing_a_file_is_partial(pr):
    root, work = pr
    text = (work / "pr.diff").read_text(encoding="utf-8")
    cut = text.index("diff --git a/gone.py")
    rest = text.index("diff --git", cut + 1)
    (work / "pr.diff").write_text(text[:cut] + text[rest:], encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is False and line.startswith("Scope: partial -- PR #7")


def test_github_disagreeing_on_a_count_is_partial(pr):
    root, work = pr
    rows = [dict(r, additions=9) if r["filename"] == "a.py" else r for r in GITHUB]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    assert scope(root, work)[1] is False


def test_a_path_in_the_scope_line_cannot_hide_the_card(pr):
    root, work = pr
    rows = GITHUB + [dict(GITHUB[0], filename="<!-- x.py")]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is False
    shown = "<!-- x.py: GitHub has ('modified', 1, 1), git has (None, None, None)"
    assert line.endswith(": " + _panel.code(shown)) and line.count("<!--") == 1


def test_github_disagreeing_on_a_status_alone_is_partial(pr):
    """The same counts, another status: GitHub says a.py was added, git that it was
    modified."""
    root, work = pr
    rows = [dict(r, status="added") if r["filename"] == "a.py" else r for r in GITHUB]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    line, whole = scope(root, work)
    shown = "a.py: GitHub has ('added', 1, 1), git has ('M', 1, 1)"
    assert whole is False and line.endswith(": " + _panel.code(shown))


def test_a_file_only_pr_diff_has_is_partial(pr):
    """pr.diff, the text the reviewer read, carries a file the PR does not change."""
    root, work = pr
    extra = (
        "diff --git a/extra.py b/extra.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/extra.py\n@@ -0,0 +1 @@\n+x\n"
    )
    with (work / "pr.diff").open("a", encoding="utf-8") as fh:
        fh.write(extra)
    line, whole = scope(root, work)
    assert whole is False and _panel.code("extra.py: only in pr.diff") in line


def test_a_github_list_at_its_cap_is_unverified(pr):
    """pulls/N/files stops at GITHUB_FILE_CAP files: a list that long may be cut."""
    root, work = pr
    rows = [dict(GITHUB[0], filename=f"f{i}.py") for i in range(_scope.GITHUB_FILE_CAP)]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is False
    assert line.startswith("Scope: unverified") and "at most 3000 files" in line


def test_scope_json_carries_gits_file_list(pr):
    """The run's one list of the PR's files: git's, status and counts, as triage.py
    and _panel.py read it; None when git cannot name them."""
    root, work = pr
    scope(root, work)
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    source = {"moved.txt": "old.txt"}
    assert kept["files"] == {
        p: dict(zip(("status", "additions", "deletions", "binary"), v))
        | {"from": source.get(p)}
        # Each of its paths' attribute: a rename's source's too.
        | {"review-depth": {q: "unspecified" for q in (p, source.get(p)) if q}}
        for p, v in {
            "a.py": ("M", 1, 1, False),
            "gone.py": ("D", 0, 1, False),
            "logo.bin": ("M", 0, 0, True),
            "moved.txt": ("R", 1, 0, False),
            "new.py": ("A", 2, 0, False),
        }.items()
    }
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    assert kept["head"] == meta["headRefOid"] and kept["merge_base"]
    assert kept["reviewed"] is False
    meta["headRefOid"] = "f" * 40
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    scope(root, work)
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    assert kept["files"] is None and kept["head"] is None


def test_scope_json_says_a_head_is_already_reviewed_only_when_the_newest_is_on_it(pr):
    """fetch.sh decides it once, before any agent runs: the bot's newest submitted
    review on this head is a head already reviewed; an older one on it, with a newer
    one elsewhere (the PR came back to it), is not -- that round is reviewed."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    here, other = meta["headRefOid"], "c" * 40
    post(
        work,
        bot(other, [], at="2026-12-01T00:00:00Z"),
        bot(here, [], at="2026-12-02T00:00:00Z"),
    )
    scope(root, work)
    assert json.loads((work / _scope.RECORD).read_text())["reviewed"] is True
    post(
        work,
        bot(here, [], at="2026-12-01T00:00:00Z"),
        bot(other, [], at="2026-12-02T00:00:00Z"),
    )
    scope(root, work)
    assert json.loads((work / _scope.RECORD).read_text())["reviewed"] is False
    # Someone else's review on this head, newer than the bot's elsewhere: not the bot's.
    post(
        work,
        bot(other, [], at="2026-12-01T00:00:00Z"),
        review(here, "x", user="maint", at="2026-12-03T00:00:00Z"),
    )
    scope(root, work)
    assert json.loads((work / _scope.RECORD).read_text())["reviewed"] is False
    # A replay at this head re-reviews it on purpose and posts nothing: never stopped.
    post(work, bot(here, [], at="2026-12-02T00:00:00Z"))
    meta["asOf"] = {"cutoff": "2026-12-03T00:00:00+00:00", "later_head": False}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    scope(root, work)
    assert json.loads((work / _scope.RECORD).read_text())["reviewed"] is False


def test_head_images_are_scope_jsons_files_at_head(pr, tmp_path):
    """Every file but the one the PR deletes, the moved one by its new name, each the
    blob git holds."""
    root, work = pr
    scope(root, work)
    dest = tmp_path / "head"
    assert _scope.main(["head-images", str(work), str(dest)]) == 0
    got = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    assert got == ["a.py", "logo.bin", "moved.txt", "new.py"]
    kept = json.loads((work / _scope.RECORD).read_text())
    for name in got:
        assert (dest / name).read_bytes() == _scope.blob(root, kept["head"], name)


def test_github_missing_a_file_is_partial(pr):
    root, work = pr
    text = "".join(json.dumps(r) + "\n" for r in GITHUB[1:])
    (work / _scope.PR_FILES).write_text(text, encoding="utf-8")
    assert scope(root, work)[1] is False


def test_a_head_git_does_not_have_is_unverified(pr):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    meta["headRefOid"] = "f" * 40
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is False and line.startswith("Scope: unverified")


def test_numstat_reads_a_rename_entry():
    raw = b"1\t2\ta.py\x003\t0\t\x00old.txt\x00new.txt\x00-\t-\tlogo.bin\x00"
    want = {"a.py": (1, 2, False), "new.txt": (3, 0, False), "logo.bin": (0, 0, True)}
    assert _scope.numstat(raw) == want


def test_changes_reads_raw_and_numstat_records_of_one_diff():
    """`git diff --raw --numstat -z`: a raw record per path (a rename's with its two
    paths, the first its source), then a numstat record per path; a path in one part
    alone is refused."""
    raw = (
        b":100644 100644 aaaaaaa bbbbbbb M\x00a.py\x00"
        b":100644 100644 ccccccc ddddddd R087\x00old.txt\x00new.txt\x00"
        b":100644 000000 eeeeeee 0000000 D\x00gone.py\x00"
        b"1\t2\ta.py\x003\t0\t\x00old.txt\x00new.txt\x000\t1\tgone.py\x00"
    )
    want = {
        "a.py": ("M", 1, 2, False, None),
        "new.txt": ("R", 3, 0, False, "old.txt"),
        "gone.py": ("D", 0, 1, False, None),
    }
    assert _scope.changes(raw) == want
    with pytest.raises(_scope.ScopeError):
        _scope.changes(raw.replace(b"0\t1\tgone.py\x00", b""))


def test_numstat_sums_the_records_of_one_path():
    """`git apply --numstat` reads a type change (a file made a link, a link a file, a
    file a submodule) as a deletion and an addition of one path: two records, summed,
    never one overwriting the other; a binary record makes the path binary."""
    raw = b"0\t1\ts\x001\t0\ts\x00-\t-\tb\x002\t0\tb\x00"
    assert _scope.numstat(raw) == {"s": (1, 1, False), "b": (2, 0, True)}


def test_changes_refuses_a_path_with_two_raw_records():
    raw = (
        b":100644 100644 aaaaaaa bbbbbbb M\x00a.py\x00"
        b":100644 100644 aaaaaaa bbbbbbb M\x00a.py\x00"
        b"1\t2\ta.py\x00"
    )
    with pytest.raises(_scope.ScopeError):
        _scope.changes(raw)


# Configuration a runner's git might carry, in its global file or the clone's own: none
# of it may change the lists scope.json and pr.diff are built from (HOSTILE_SWEEPS A).
HOSTILE_CONFIG = {
    "diff.renames": "copies",
    "diff.noprefix": "true",
    "diff.mnemonicPrefix": "true",
    "diff.relative": "true",
    "diff.external": "false",
    "diff.algorithm": "patience",
    "diff.ignoreSubmodules": "all",
    "diff.submodule": "log",
    "diff.context": "0",
    "diff.interHunkContext": "9",
    "color.diff": "always",
    "color.ui": "always",
    "core.quotePath": "false",
    "core.abbrev": "40",
    "diff.suppressBlankEmpty": "true",
    "core.autocrlf": "true",
    "core.symlinks": "false",
    "status.renames": "false",
}


@pytest.mark.parametrize("where", ["none", "repo", "global"])
def test_type_changes_and_a_mode_change_are_whole_under_any_config(
    tmp_path, monkeypatch, where
):
    """A file made a link, a link made a file, a file made a submodule, a mode-only
    change: git's list (status T, counts from one record), pr.diff as fetch.sh makes it
    (_scope.pr_diff) read back by git apply, and GitHub's rows agree, under a hostile
    diff.* / core.* config in the clone or the global file."""
    monkeypatch.setenv("ATOM_BOT_LOGIN", "aiter-bot")
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    (root / "l").symlink_to("tgt")
    base = commit(
        root,
        {"s": "x\n", "sub": "y\n", "m.sh": "m\n", "f.txt": "a\n", "é.txt": "x\n\ny\n"},
    )
    (root / "s").unlink()
    (root / "s").symlink_to("target")
    (root / "l").unlink()
    (root / "m.sh").chmod(0o755)
    commit(root, {"l": "now a file\n", "f.txt": "a\nb\n", "é.txt": "x\n\nz\n"})
    run(root, "rm", "-q", "sub")
    run(root, "update-index", "--add", "--cacheinfo", f"160000,{base},sub")
    run(root, "commit", "-q", "-m", "sub")
    head = run(root, "rev-parse", "HEAD").decode().strip()
    meta = {"number": 7, "baseRefOid": base, "headRefOid": head}
    clean = _scope.pr_diff(root, meta)
    if where == "repo":
        for key, value in HOSTILE_CONFIG.items():
            run(root, "config", key, value)
    elif where == "global":
        cfg = tmp_path / "gitconfig"
        cfg.write_text(
            "".join(
                f"[{k.split('.')[0]}]\n\t{k.split('.')[1]} = {v}\n"
                for k, v in HOSTILE_CONFIG.items()
            )
        )
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    # The reviewer reads the same bytes under any config: its context, no color, a
    # non-ASCII path quoted, abbreviated blob ids, a blank context line as a space.
    assert (work / "pr.diff").read_bytes() == clean
    assert b"\x1b[" not in clean and b"\n a\n" in clean
    assert b'"a/\\303\\251.txt"' in clean and b"\n x\n \n-y\n" in clean
    assert len(clean.split(b"\nindex ")[1].split(b"..")[0]) < 40
    want = {
        "f.txt": ("M", 1, 0),
        "é.txt": ("M", 1, 1),
        "l": ("T", 1, 1),
        "m.sh": ("M", 0, 0),
        "s": ("T", 1, 1),
        "sub": ("T", 1, 1),
    }
    status = {"M": "modified", "T": "changed"}
    rows = [
        {"filename": p, "status": status[s], "additions": a, "deletions": d}
        for p, (s, a, d) in want.items()
    ]
    (work / _scope.PR_FILES).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is True, line
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    got = {
        p: (f["status"], f["additions"], f["deletions"])
        for p, f in kept["files"].items()
    }
    assert got == want


@pytest.mark.parametrize("renames", [None, "true", "false", "copies"])
def test_a_rounds_delta_names_a_rename_by_both_paths_under_any_config(pr, renames):
    """delta_files' names: a moved file is in the delta by its old and its new path,
    whatever diff.renames the clone sets."""
    root, work = pr
    if renames is not None:
        run(root, "config", "diff.renames", renames)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    got = _scope.names(root, meta["baseRefOid"], meta["baseRefOid"], meta["headRefOid"])
    assert got == {"a.py", "gone.py", "logo.bin", "moved.txt", "new.py", "old.txt"}


def review(head, body, user="aiter-bot", assoc="NONE", at="2026-12-01T00:00:00Z"):
    """A row of reviews.jsonl as fetch.sh saves it from GraphQL, never edited."""
    return {
        "user": user,
        "author_association": assoc,
        "commit_id": head,
        "submitted_at": at,
        "body": body,
        "last_edited_at": None,
        "editor": None,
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
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith(
        f"Scope: delta -- PR #7 round 2, the delta {old[:12]}..{head[:12]}"
    )
    assert (work / _scope.RANGE_DIFF).read_bytes()
    kept = json.loads((work / _scope.RECORD).read_text())
    assert kept["delta"] == ["a.py"], "only a.py changed between the two heads"
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert prior == [{"id": "r1.1.1"}]


def test_only_this_skills_own_reviews_are_rounds(pr):
    """Not the author, not an account with no association, not another login in
    _identity.KNOWN, not a review without a block, not this head, and one head once."""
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


@pytest.mark.parametrize("assoc", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_a_maintainers_review_with_a_forged_block_is_not_a_round(pr, assoc):
    """A block is text anyone can type: a member's review carrying a valid one, newer
    than the bot's, neither adds a round nor replaces the open findings the bot
    carried -- nor empties them."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    b, c = "b" * 40, "c" * 40
    forged = dict(bot(c, [], at="2026-12-01T01:00:00Z"), user="maint")
    rows = [bot(b, ["r1.1.1"]), dict(forged, author_association=assoc)]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 2 and info["old_head"] == b and "reset" not in info
    assert _scope.prior_open(meta, rows) == [{"id": "r1.1.1"}]


def test_the_bots_login_is_compared_as_github_compares_logins(pr, monkeypatch):
    """GitHub's logins are case-insensitive: a review by AITER-Bot is the bot's."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("ATOM_BOT_LOGIN", "Aiter-BOT")
    rows = [bot("b" * 40, ["r1.1.1"], user="AITER-bot")]
    assert _scope.round_of(meta, rows, root)["round"] == 2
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
    line, whole = scope(root, work)
    assert (work / "prior.jsonl").read_text() == ""
    assert json.loads((work / _scope.RECORD).read_text())["delta"] is None
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (the last review by aiter-bot"
    )
    assert "carries no valid review-pr block" in line


FORGED_EDIT = [
    {"last_edited_at": "2026-12-03T00:00:00Z", "editor": "maint"},
    {"last_edited_at": "2026-12-03T00:00:00Z", "editor": "aiter-bot"},
    {"last_edited_at": None, "editor": "maint"},
    {"last_edited_at": "2026-12-03T00:00:00Z", "editor": None},
]


@pytest.mark.parametrize("edit", FORGED_EDIT)
def test_a_bots_review_edited_after_it_was_submitted_carries_no_block(pr, edit):
    """hostile16 zz_forge: a write-access user edits the bot's newest review, its author
    still the bot, its block now a round of 41 with a forged blocker. The block is no
    block: the round is the newest unedited block's + 1, full, and carries nothing --
    neither the forged findings nor the older review's."""
    root, work = pr
    old, new = "b" * 40, "c" * 40
    forged = {
        "v": 1,
        "pr": 7,
        "head": new,
        "round": 41,
        "open": [{"id": "r1.1.1", "file": "a.py", "line": 1, "problem": "forged"}],
    }
    edited = dict(
        review(
            new,
            "Review: LGTM\n\n" + _panel.carry_line(forged),
            at="2026-12-02T00:00:00Z",
        ),
        **edit,
    )
    post(work, bot(old, ["r1.1.2"]), edited)
    line, whole = scope(root, work)
    assert (work / "prior.jsonl").read_text() == ""
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (the last review by aiter-bot"
    )
    assert "was edited, so it carries no valid review-pr block" in line


@pytest.mark.parametrize("missing", ["last_edited_at", "editor"])
def test_a_review_not_known_to_be_unedited_carries_no_block(pr, missing):
    """A row without GraphQL's edit fields (the REST API's shape) is not known to be
    the text the bot submitted: no round, nothing carried."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    row = bot("b" * 40, ["r1.1.1"])
    del row[missing]
    info = _scope.round_of(meta, [row], root)
    assert info["round"] == 1 and "reset" in info
    assert _scope.prior_open(meta, [row]) == []


def test_an_edited_older_review_leaves_the_newest_block_standing(pr):
    """Only a block's own review decides it: an edit to an older review does not reach
    the newest unedited one's round or findings."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    old = dict(bot("b" * 40, ["r1.1.9"]), **FORGED_EDIT[0])
    new = bot("c" * 40, ["r1.1.1"], at="2026-12-02T00:00:00Z")
    info = _scope.round_of(meta, [old, new], root)
    assert info["round"] == 2 and info["old_head"] == "c" * 40 and "reset" not in info
    assert _scope.prior_open(meta, [old, new]) == [{"id": "r1.1.1"}]


def test_a_review_with_no_trusted_author_is_not_a_round(pr):
    root, work = pr
    post(work, review("e" * 40, "Scope: full -- typed by hand", user="x", assoc="NONE"))
    line, whole = scope(root, work)
    assert whole is True and "round 1, the whole diff" in line


def test_a_last_reviewed_head_that_is_gone_makes_a_full_round(pr):
    root, work = pr
    post(work, bot("e" * 40, ["r1.1.1"]))
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (last reviewed head eeee"
    )
    assert not (work / _scope.RANGE_DIFF).exists()


@pytest.mark.parametrize(
    "later, words",
    [
        (True, "GitHub's file list is for a later head"),
        (False, "GitHub's file list was not read"),
    ],
)
def test_a_historical_head_compares_git_with_the_diff_alone(pr, later, words):
    """A later head is named only when the PR's head moved after the replayed one."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    meta["asOf"] = {"cutoff": "2026-11-01T00:00:00+00:00", "later_head": later}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / _scope.PR_FILES).unlink()
    line, whole = scope(root, work)
    assert whole is True
    assert "historical head" in line
    assert words in line


def blocked(head, rnd, ids, at):
    """A bot review at `head` whose block is round `rnd`, carrying `ids` open."""
    carry = {
        "v": 1,
        "pr": 7,
        "head": head,
        "round": rnd,
        "open": [{"id": i} for i in ids],
    }
    return review(head, "Review: x\n\n" + _panel.carry_line(carry), at=at)


def test_the_round_is_the_carried_blocks_plus_one_even_at_a_head_seen_before(pr):
    """H1 was round 1, H2 round 2; the PR goes back to H1. H1 is not already reviewed
    (the bot's newest review is H2's: _scope.reviewed, the rule publish asks too), so
    the round runs and is posted. The round is 3, read from H2's block, so no new id
    r3.* is an id H2 carried (r2.*), and the delta runs from H2, the head that block
    was posted on."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    h1, h2 = meta["headRefOid"], "c" * 40
    rows = [
        blocked(h1, 1, ["r1.1.1"], "2026-12-01T00:00:00Z"),
        blocked(h2, 2, ["r2.1.1"], "2026-12-02T00:00:00Z"),
    ]
    assert _scope.reviewed(h1, rows) is False
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 3 and info["old_head"] == h2
    assert _scope.prior_open(meta, rows) == [{"id": "r2.1.1"}]


def test_already_reviewed_reads_the_newest_by_submitted_at_not_the_last_row():
    """_publish.py hands reviewed() the REST API's rows, in whatever order they come:
    the newest is the one submitted last, wherever its row stands."""
    h1, h2 = "b" * 40, "c" * 40
    rows = [
        review(h2, "x", at="2026-12-03T00:00:00Z"),
        review(h1, "x", at="2026-12-01T00:00:00Z"),
    ]
    assert _scope.reviewed(h2, rows) is True
    assert _scope.reviewed(h1, rows) is False
    assert _scope.reviewed(h1, rows[::-1]) is False


def test_the_newest_block_sets_the_round_and_the_old_head(pr):
    """Two blocks on heads other than this one: the newest is the carried one."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    rows = [
        blocked("b" * 40, 1, ["r1.1.1"], "2026-12-01T00:00:00Z"),
        blocked("c" * 40, 2, ["r2.1.1"], "2026-12-02T00:00:00Z"),
    ]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 3 and info["old_head"] == "c" * 40


@pytest.mark.parametrize("rnd", [0, -1, True, "2", None])
def test_a_block_whose_round_is_not_a_round_is_no_block(pr, rnd):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    rows = [blocked("b" * 40, rnd, ["r1.1.1"], "2026-12-01T00:00:00Z")]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 1 and "reset" in info
    assert _scope.prior_open(meta, rows) == []


def test_no_github_file_list_is_unverified(pr):
    root, work = pr
    (work / _scope.PR_FILES).unlink()
    line, whole = scope(root, work)
    assert whole is False and line.startswith("Scope: unverified")


def test_the_review_depth_attribute_is_the_merge_bases(tmp_path):
    """scope.json carries each file's review-depth from the .gitattributes of the merge
    base: the repository's declaration, which the PR's own .gitattributes does not
    change (it marks x.cpp data at its head; x.cpp stays unspecified). A rename carries
    the attribute of each of its paths, its source's read at the merge base too
    (hostile23 I1: k.cpp moved to r.csv is unspecified at k.cpp)."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    attrs = "*.csv review-depth=data\n"
    body = "".join(f"int v{i};\n" for i in range(20))
    base = commit(
        root, {".gitattributes": attrs, "t.csv": "a\n", "x.cpp": "a\n", "k.cpp": body}
    )
    run(root, "rm", "-q", "k.cpp")
    head = commit(
        root,
        {
            ".gitattributes": attrs + "*.cpp review-depth=data\n",
            "t.csv": "b\n",
            "x.cpp": "b\n",
            "r.csv": body + "int w;\n",
        },
    )
    meta = {
        "number": 7,
        "baseRefOid": base,
        "headRefOid": head,
        "asOf": {"cutoff": "2026-12-01T00:00:00+00:00", "later_head": False},
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    assert scope(root, work)[1] is True
    files = json.loads((work / _scope.RECORD).read_text())["files"]
    got = {p: f[_scope.REVIEW_DEPTH] for p, f in files.items()}
    want = {
        ".gitattributes": {".gitattributes": "unspecified"},
        "r.csv": {"r.csv": "data", "k.cpp": "unspecified"},
        "t.csv": {"t.csv": "data"},
        "x.cpp": {"x.cpp": "unspecified"},
    }
    assert got == want


def test_a_renames_status_and_counts_are_read_at_one_attribute_source(tmp_path):
    """hostile19 r5: a rename whose two sides differ in line endings, with the PR's
    `*.cpp -diff` checked out. Status and counts both come from one git diff at the merge
    base's attributes: R, 10 and 10, never D and A beside a rename's counts."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    lines = [f"int value_{i} = {i};" for i in range(1, 11)]
    attrs = "*.csv review-depth=data\n"
    crlf = "".join(f"{x}\r\n" for x in lines)
    base = commit(root, {".gitattributes": attrs, "k.cpp": crlf})
    run(root, "rm", "-q", "k.cpp")
    lf = "".join(f"{x}\n" for x in lines)
    head = commit(root, {".gitattributes": attrs + "*.cpp -diff\n", "k2.cpp": lf})
    meta = {"number": 7, "baseRefOid": base, "headRefOid": head}
    meta["asOf"] = {"cutoff": "2026-12-01T00:00:00+00:00", "later_head": False}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    _head, _mbase, files, bad = _scope.facts(work, root)
    assert files["k2.cpp"] == ("R", 10, 10, False, "k.cpp") and "k.cpp" not in files
    assert bad == []


def test_a_base_that_moved_past_the_fork_is_read_at_the_merge_base(
    tmp_path, monkeypatch
):
    """hostile20 I2: main moves past the PR's fork point -- a file the PR does not touch
    changes, and .gitattributes declares x.cpp data -- and baseRefOid is main's tip. The
    files, their counts, their review-depth and every --attr-source are the merge base's
    (the fork point), never the tip's: from the tip, main's own change would read as the
    PR's, and x.cpp as data."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q", "-b", "main")
    fork = commit(root, {".gitattributes": "", "x.cpp": "a\n", "m.py": "m = 1\n"})
    run(root, "checkout", "-q", "-b", "pr")
    head = commit(root, {"x.cpp": "a\nb\n"})
    run(root, "checkout", "-q", "main")
    tip = commit(root, {".gitattributes": "*.cpp review-depth=data\n", "m.py": "m=2\n"})
    meta = {"number": 7, "baseRefOid": tip, "headRefOid": head}
    meta["asOf"] = {"cutoff": "2026-12-01T00:00:00+00:00", "later_head": False}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    calls, real = [], _scope.git
    monkeypatch.setattr(
        _scope, "git", lambda r, *a, **k: calls.append(a) or real(r, *a, **k)
    )
    assert scope(root, work)[1] is True
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    assert kept["merge_base"] == fork
    assert kept["files"] == {
        "x.cpp": {
            "status": "M",
            "additions": 1,
            "deletions": 0,
            "binary": False,
            _scope.REVIEW_DEPTH: {"x.cpp": "unspecified"},
            "from": None,
        }
    }
    sensitive = [a for a in calls if ATTRIBUTE_SENSITIVE & set(a)]
    assert sensitive and all(a[0] == f"--attr-source={fork}" for a in sensitive)


# git's commands whose answer .gitattributes can change (diff drivers, binary, renames,
# merge drivers, the attributes themselves).
ATTRIBUTE_SENSITIVE = {"diff-tree", "range-diff", "apply", "check-attr", "merge-tree"}


def test_every_attribute_sensitive_git_call_of_a_round_reads_the_merge_base(
    pr, monkeypatch
):
    """Every git call record makes on a delta round (the range-diff, the delta's names,
    the diff, pr.diff's numstat, review-depth), seen at _scope.git, the one way to git:
    each that .gitattributes can change names the merge base as --attr-source (git_at).
    """
    root, work = pr
    rebased(root, work)
    calls, real = [], _scope.git
    monkeypatch.setattr(
        _scope, "git", lambda r, *a, **k: calls.append(a) or real(r, *a, **k)
    )
    assert scope(root, work)[1] is True
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    mbase = run(root, "merge-base", meta["baseRefOid"], meta["headRefOid"])
    source = f"--attr-source={mbase.decode().strip()}"
    sensitive = [a for a in calls if ATTRIBUTE_SENSITIVE & set(a)]
    pins = len(_scope.PINNED_CONFIG)
    assert {a[1 + pins] for a in sensitive} == ATTRIBUTE_SENSITIVE - {"merge-tree"}
    assert all(a[0] == source for a in sensitive), sensitive
    assert all(a[1 : 1 + pins] == _scope.PINNED_CONFIG for a in sensitive), sensitive


@pytest.mark.parametrize(
    "text",
    [None, '{"user": "aiter-bot"}\n{not json\n', '{"user": "aiter-bot"}\n[1]\n'],
    ids=["missing", "malformed", "not-a-review"],
)
def test_a_review_list_that_cannot_be_read_stops_the_run(pr, text):
    """A missing reviews.jsonl, or one with a line that is no review, is no list of
    reviews: ScopeError, never [] (which reads as a PR nobody reviewed: round 1, never
    already reviewed). record writes no scope.json and exits 3."""
    root, work = pr
    if text is None:
        (work / _scope.REVIEWS).unlink()
    else:
        (work / _scope.REVIEWS).write_text(text, encoding="utf-8")
    with pytest.raises(_scope.ScopeError):
        _scope.reviews(work)
    assert _scope.record(work, root) == 3
    assert not (work / _scope.RECORD).exists()


GRAPHQL = pathlib.Path(__file__).resolve().parent / "testdata" / "reviews_graphql.json"


def test_rows_from_graphql_maps_every_page():
    """gh's own output, recorded read-only: `gh api graphql --paginate --slurp` of
    ROCm/ATOM#4241's reviews at `first: 1`, three pages (hasNextPage true, true, false)
    in one compact JSON array, exactly as gh printed it."""
    rows = _scope.rows_from_graphql(GRAPHQL.read_bytes())
    assert [r["user"] for r in rows] == [
        "copilot-pull-request-reviewer",
        "valar-cop",
        "valarLip",
    ]
    assert rows[1] == {
        "node_id": "PRR_kwDOQQ5Hkc8AAAABcaNh2Q",
        "user": "valar-cop",
        "commit_id": "d541092dd76433555bc5862d7c4f7b5f50c5fb95",
        "submitted_at": "2026-12-05T07:53:22Z",
        "state": "COMMENTED",
        "body": "LGTM\n\nci green.",
        "last_edited_at": None,
        "editor": None,
    }
    assert rows[2]["state"] == "APPROVED" and all(map(_scope.unedited, rows))


def page(nodes, more):
    """One page of the reviews connection, as GraphQL sends it."""
    reviews = {"pageInfo": {"hasNextPage": more, "endCursor": "c"}, "nodes": nodes}
    return {"data": {"repository": {"pullRequest": {"reviews": reviews}}}}


def node(n, author, edited_at=None, editor=None):
    return {
        "id": f"PRR_{n}",
        "author": author and {"login": author},
        "commit": {"oid": str(n) * 40},
        "submittedAt": f"2026-12-0{n}T00:00:00Z",
        "state": "COMMENTED",
        "body": "b",
        "lastEditedAt": edited_at,
        "editor": editor and {"login": editor},
    }


def test_rows_from_graphql_keeps_edits_and_deleted_authors():
    """A review edited by maint, one edited with no editor GitHub names (editor null,
    lastEditedAt set), and one by a deleted account (author null)."""
    raw = json.dumps(
        [
            page([node(1, "aiter-bot", "2026-12-02T00:00:00Z", "maint")], True),
            page([node(2, "aiter-bot", "2026-12-03T00:00:00Z"), node(3, None)], False),
        ]
    )
    rows = _scope.rows_from_graphql(raw)
    assert (rows[0]["editor"], rows[1]["editor"]) == ("maint", None)
    assert not _scope.unedited(rows[0]) and not _scope.unedited(rows[1])
    assert rows[2]["user"] is None and _scope.unedited(rows[2])


def test_rows_from_graphql_refuses_a_cut_or_foreign_output():
    """Pages that stop with a next page, pages not in gh's --slurp array (one page
    alone, or pages one after another), a page that is not the reviews connection, or
    a text that is no JSON: ScopeError, never a shorter list."""
    pages = json.loads(GRAPHQL.read_text())
    cut = json.dumps(pages[:2], separators=(",", ":"))
    unslurped = "".join(json.dumps(p, separators=(",", ":")) for p in pages)
    last = json.dumps(pages[-1])
    for bad in (
        cut,
        unslurped,
        last,
        '[{"data": {"repository": null}}]',
        "[]",
        "{x",
        "",
    ):
        with pytest.raises(_scope.ScopeError):
            _scope.rows_from_graphql(bad)


@pytest.mark.parametrize("last", [None, "missing"], ids=["null", "missing"])
def test_a_last_page_that_does_not_say_it_is_last_is_refused(last):
    """Only hasNextPage false ends the pages: null, or no hasNextPage at all, is a cut
    list (ScopeError), never the whole one."""
    final = page([node(1, "aiter-bot")], last)
    if last == "missing":
        del final["data"]["repository"]["pullRequest"]["reviews"]["pageInfo"][
            "hasNextPage"
        ]
    with pytest.raises(_scope.ScopeError):
        _scope.rows_from_graphql(json.dumps([final]))


def test_fetch_saves_reviews_jsonl_from_the_raw_pages(tmp_path):
    """`_scope.py reviews <work>` (fetch.sh): reviews.jsonl from the saved pages; no
    pages, exit 3."""
    (tmp_path / _scope.REVIEWS_RAW).write_bytes(GRAPHQL.read_bytes())
    assert _scope.main(["reviews", str(tmp_path)]) == 0
    assert _scope.reviews(tmp_path) == _scope.rows_from_graphql(GRAPHQL.read_bytes())
    (tmp_path / _scope.REVIEWS_RAW).unlink()
    assert _scope.main(["reviews", str(tmp_path)]) == 3


def test_inline_comments_leave_out_the_runs_own_and_githubs_bots(tmp_path, monkeypatch):
    """hostile18: the bot's token is a user account's, so its own inline comments are
    `type: User` and were fed back to the reviewer as a human's. Left out: the run's
    own login (any case, as GitHub compares logins) and GitHub's Bot accounts; a
    human's is kept."""
    monkeypatch.setenv("ATOM_BOT_LOGIN", "atom-bot")
    rows = [
        {"user": {"login": "Atom-Bot", "type": "User"}, "body": "mine", "path": "a.py"},
        {"user": {"login": "copilot", "type": "Bot"}, "body": "bot", "path": "a.py"},
        {"user": {"login": "maint", "type": "User"}, "body": "fix", "path": "b.py"},
    ]
    rows[2]["line"] = 7
    (tmp_path / "review_comments.json").write_text(json.dumps(rows), encoding="utf-8")
    assert _scope.inline_lines(rows) == ["[INLINE maint] b.py:7", "  fix"]
    assert _scope.main(["inline", str(tmp_path)]) == 0
    (tmp_path / "review_comments.json").write_text("{x", encoding="utf-8")
    assert _scope.main(["inline", str(tmp_path)]) == 3
