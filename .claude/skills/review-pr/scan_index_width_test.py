# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""scan_index_width.py, as fetch.sh runs it (`--diff pr.diff`, the post images from
git): a file it cannot parse is NOT SCANNED, and the scan still exits 0, so fetch.sh
goes on (hostile20 N1/P1/P2)."""

import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
# Deeper than the parser nests (RecursionError), a blob that is no UTF-8 and declares
# no encoding, and one that declares Latin-1 (PEP 263), which parses.
HEAD = {
    "deep.py": b"x = " + b"1+" * 10000 + b"1\n",
    "bytes.py": b"a = 2\ns = '\xff'\n",
    "latin.py": b"# -*- coding: latin-1 -*-\nname = '\xe9'\n",
}


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], env=ENV, check=True, capture_output=True
    ).stdout


def test_a_file_that_does_not_parse_is_not_scanned_and_the_scan_goes_on(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "bytes.py").write_bytes(b"a = 1\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    for name, data in HEAD.items():
        (tmp_path / name).write_bytes(data)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "head")
    diff = tmp_path / "pr.diff"
    diff.write_bytes(git(tmp_path, "diff", "HEAD~1", "HEAD"))
    got = subprocess.run(
        [sys.executable, str(HERE / "scan_index_width.py"), "--diff", str(diff)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert got.returncode == 0, got.stderr
    assert "NOT SCANNED -- these files were not checked: 2 ==" in got.stdout
    assert "deep.py: deep.py does not parse: RecursionError" in got.stdout
    assert "bytes.py: bytes.py does not parse: SyntaxError" in got.stdout
    assert "latin.py:" not in got.stdout
