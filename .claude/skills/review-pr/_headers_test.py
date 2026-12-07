# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_headers.py, as selftest.sh runs it: a push to main (HEAD is the base) and a branch
that modifies files and adds none pass; an added Python, shell, YAML (.yaml or .yml)
or shebang script that lacks the header fails, each one reported, and Markdown is not
read; a base git cannot
resolve fails, never a pass over an empty list (hostile26 I2)."""

import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _headers

ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
HEADER = "\n".join(_headers.HEADER) + "\n"


def git(top, *args):
    subprocess.run(["git", "-C", str(top), *args], check=True, env=ENV)


def repo(tmp_path):
    """A repository whose main (refs/remotes/origin/main) is one commit of f.md."""
    top = tmp_path / "repo"
    top.mkdir()
    git(top, "init", "-q")
    (top / "f.md").write_text("x\n")
    git(top, "add", "-A")
    git(top, "commit", "-qm", "one")
    git(top, "update-ref", "refs/remotes/origin/main", "HEAD")
    return top


def commit(top, files):
    for name, text in files.items():
        (top / name).write_text(text)
    git(top, "add", "-A")
    git(top, "commit", "-qm", "change")


def run(top, capsys, base_ref="origin/main"):
    rc = _headers.main([str(top), base_ref])
    return rc, capsys.readouterr().out


def test_a_push_to_main_adds_no_file_and_passes(tmp_path, capsys):
    assert run(repo(tmp_path), capsys) == (0, "0 added\n")


def test_a_branch_that_modifies_and_adds_none_passes(tmp_path, capsys):
    top = repo(tmp_path)
    commit(top, {"f.md": "y\n"})
    assert run(top, capsys) == (0, "0 added\n")


def test_an_added_file_without_the_header_fails_and_markdown_is_not_read(
    tmp_path, capsys
):
    top = repo(tmp_path)
    commit(
        top,
        {
            "ok.py": HEADER + "x = 1\n",
            "ok": "#!/bin/sh\n" + HEADER,
            "bad.py": "x = 1\n",
            "bad.sh": "echo\n",
            "bad.yaml": "a: 1\n",
            "bad.yml": "a: 1\n",
            "bad": "#!/bin/sh\necho\n",
            "notes.md": "no header\n",
        },
    )
    rc, out = run(top, capsys)
    assert rc == 1
    assert sorted(out.splitlines()) == [
        "8 added",
        "bad.py: no MIT header",
        "bad.sh: no MIT header",
        "bad.yaml: no MIT header",
        "bad.yml: no MIT header",
        "bad: no MIT header",
    ]


def test_a_base_git_cannot_resolve_fails(tmp_path, capsys):
    rc, out = run(repo(tmp_path), capsys, "origin/no-such-branch")
    assert rc == 1
    assert out.startswith("git merge-base failed: ")


def test_a_file_moved_then_edited_is_added_under_any_rename_config(
    tmp_path, capsys, monkeypatch
):
    """HOSTILE_SWEEPS A: `git mv` plus an edit is a rename to git's default diff, never
    `A`; the check reads no rename (`--no-renames`), so the new path is added, whatever
    diff.renames the clone or the global file sets."""
    top = repo(tmp_path)
    commit(top, {"old_tool.py": "".join(f"x{i} = {i}\n" for i in range(30))})
    git(top, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(top, "mv", "old_tool.py", "new_tool.py")
    with (top / "new_tool.py").open("a") as fh:
        fh.write("y = 1\n")
    git(top, "commit", "-qam", "move and edit")
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[diff]\n\trenames = copies\n\tnoprefix = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    git(top, "config", "diff.renames", "copies")
    assert run(top, capsys) == (1, "new_tool.py: no MIT header\n1 added\n")


def test_a_copy_is_added(tmp_path, capsys):
    top = repo(tmp_path)
    body = "".join(f"x{i} = {i}\n" for i in range(30))
    commit(top, {"tool.py": HEADER + body})
    git(top, "update-ref", "refs/remotes/origin/main", "HEAD")
    commit(top, {"tool_copy.py": body})
    assert run(top, capsys) == (1, "tool_copy.py: no MIT header\n1 added\n")


def test_the_committed_blob_is_read_not_the_worktree(tmp_path, capsys):
    """An uncommitted edit neither hides a committed file's missing header nor
    invents one: the check is of HEAD."""
    top = repo(tmp_path)
    commit(top, {"bad.py": "x = 1\n", "good.py": HEADER})
    (top / "bad.py").write_text(HEADER)
    (top / "good.py").write_text("x = 1\n")
    assert run(top, capsys) == (1, "bad.py: no MIT header\n2 added\n")


def test_it_runs_as_selftest_runs_it(tmp_path):
    top = repo(tmp_path)
    argv = [sys.executable, str(HERE / "_headers.py"), str(top), "origin/main"]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert (proc.returncode, proc.stdout) == (0, "0 added\n")


def test_a_link_made_a_file_is_added(tmp_path, capsys):
    """git's T: a path main holds as a symbolic link, the branch as a regular file, is a
    file the branch adds, so its header is checked; the reverse adds no file to read."""
    top = repo(tmp_path)
    (top / "tool.py").symlink_to("f.md")
    (top / "gone.sh").write_text(HEADER)
    git(top, "add", "-A")
    git(top, "commit", "-qm", "links")
    git(top, "update-ref", "refs/remotes/origin/main", "HEAD")
    (top / "tool.py").unlink()
    (top / "gone.sh").unlink()
    (top / "gone.sh").symlink_to("f.md")
    commit(top, {"tool.py": "x = 1\n"})
    assert run(top, capsys) == (1, "tool.py: no MIT header\n1 added\n")


def test_a_file_made_a_link_or_a_submodule_is_no_file_added(tmp_path, capsys):
    """git lists both as T; HEAD holds a symbolic link and a submodule there, no regular
    file, so neither is read nor counted."""
    top = repo(tmp_path)
    commit(top, {"link.sh": HEADER, "sub.py": HEADER})
    git(top, "update-ref", "refs/remotes/origin/main", "HEAD")
    main = subprocess.run(
        ["git", "-C", str(top), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (top / "link.sh").unlink()
    (top / "link.sh").symlink_to("f.md")
    git(top, "rm", "-q", "--cached", "sub.py")
    (top / "sub.py").unlink()
    git(top, "update-index", "--add", "--cacheinfo", f"160000,{main},sub.py")
    git(top, "add", "link.sh")
    git(top, "commit", "-qm", "types")
    assert run(top, capsys) == (0, "0 added\n")
