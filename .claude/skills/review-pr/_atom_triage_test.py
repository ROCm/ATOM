# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""File type, depth and rules.json, on inputs written by hand."""

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _atom_triage

TEST = re.compile(r"(^|/)tests?/").search


def files(path, added):
    return {path: {"add": ["x"] * added}}


def test_code_is_decided_by_file_type_not_directory():
    assert _atom_triage.is_code(".claude/skills/review-pr/run_one.sh")
    assert _atom_triage.is_code(".github/scripts/run.py")
    assert not _atom_triage.is_code("atom/README.md")
    assert _atom_triage.text_only(["docs/a.md", "atom/configs/x.yaml"])
    assert not _atom_triage.text_only([".claude/skills/review-pr/_panel.py"])
    assert not _atom_triage.text_only([])


def test_build_and_ci_files_are_code_but_not_product_code():
    for path in (
        "docker/Dockerfile",
        "docker/Dockerfile.rocm",
        "csrc/CMakeLists.txt",
        "cmake/hip.cmake",
        "3rdparty/fix.patch",
        ".github/workflows/pre-checks.yaml",
        ".github/actions/setup/action.yml",
    ):
        assert _atom_triage.is_code(path), path
        assert not _atom_triage.changes_product_code([path], TEST), path
    assert not _atom_triage.is_code(".github/CODEOWNERS")
    assert not _atom_triage.is_code("recipes/serve.yaml")


def test_product_code_excludes_tests():
    assert not _atom_triage.changes_product_code(["tests/test_x.py"], TEST)
    assert _atom_triage.changes_product_code(["tests/test_x.py", "atom/x.py"], TEST)


def test_deep_outranks_quick_and_skill_code_is_standard():
    big_docs = files("docs/a.md", 301)
    assert _atom_triage.depth(big_docs, [], TEST).startswith("Deep -- 301 added")
    assert _atom_triage.depth(files("docs/a.md", 3), [], TEST).startswith("Quick")
    skill = files(".claude/skills/review-pr/x.py", 3)
    assert _atom_triage.depth(skill, [], TEST).startswith("Standard")
    ci = files(".github/workflows/x.yaml", 3)
    assert _atom_triage.depth(ci, [], TEST).startswith("Quick")
    code = files("atom/x.py", 1)
    tier = [("tier1-every-request", "STEP4")]
    assert _atom_triage.depth(code, tier, TEST).startswith("Deep")
    triton = [("triton-mask-bounds", "T1")]
    assert _atom_triage.depth(code, triton, TEST).startswith("Deep")


def test_rules_json_carries_the_facts(tmp_path):
    out = tmp_path / "rules.json"
    _atom_triage.write_facts(str(out), "1 files", "Quick -- x", ["K2", "K1"], ["b.py"])
    assert json.loads(out.read_text()) == {
        "coverage": "1 files",
        "depth": "Quick -- x",
        "too_large": False,
        "rules": ["K1", "K2"],
        "backbone": ["b.py"],
    }
    _atom_triage.write_facts("", "x", "y", [])  # no path: nothing written
