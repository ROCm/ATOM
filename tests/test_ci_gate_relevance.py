# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`tracked_files`: what git tracks, in a checkout and in a copy of the tree
with no .git (one `git archive` exports)."""

import shutil
import subprocess

import ci_gate_relevance as relevance
import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

KEPT = {
    ".gitignore": "*.log\nbuild/\n",
    "a.py": "",
    "pkg/.gitignore": "local.txt\n",
    "pkg/b.sh": "",
}
IGNORED = ("x.log", "build/out.o", "pkg/local.txt")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    for name in (*KEPT, *IGNORED):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(KEPT.get(name, ""), encoding="utf-8")
    monkeypatch.setattr(relevance, "REPO", tmp_path)
    relevance.tracked_files.cache_clear()
    yield tmp_path
    relevance.tracked_files.cache_clear()


def test_a_checkout_lists_what_git_tracks(tree):
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    subprocess.run(["git", "-C", str(tree), "add", "-f", "a.py", "x.log"], check=True)
    assert relevance.tracked_files() == {"a.py", "x.log"}


def test_a_copy_reads_the_list_it_carries(tree):
    (tree / relevance.TRACKED_FILES_LIST).write_text("a.py\0pkg/b.sh\0")
    assert relevance.tracked_files() == {"a.py", "pkg/b.sh"}


def test_a_copy_with_no_list_is_every_file_its_ignore_rules_keep(tree):
    assert relevance.tracked_files() == set(KEPT)
