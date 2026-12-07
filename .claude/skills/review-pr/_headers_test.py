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
    assert out.startswith("git merge-base failed (exit ")


def test_it_runs_as_selftest_runs_it(tmp_path):
    top = repo(tmp_path)
    argv = [sys.executable, str(HERE / "_headers.py"), str(top), "origin/main"]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert (proc.returncode, proc.stdout) == (0, "0 added\n")
