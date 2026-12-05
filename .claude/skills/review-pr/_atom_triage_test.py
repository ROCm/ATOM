# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""File type, depth and the STEPn sections, on inputs written by hand."""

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
    assert _atom_triage.text_only(["docs/a.md", ".github/workflows/x.yaml"])
    assert not _atom_triage.text_only([".claude/skills/review-pr/_panel.py"])
    assert not _atom_triage.text_only([])


def test_product_code_excludes_tests():
    assert not _atom_triage.changes_product_code(["tests/test_x.py"], TEST)
    assert _atom_triage.changes_product_code(["tests/test_x.py", "atom/x.py"], TEST)


def test_deep_outranks_quick_and_skill_code_is_standard():
    big_docs = files("docs/a.md", 301)
    assert _atom_triage.depth(big_docs, [], TEST).startswith("Deep -- 301 added")
    assert _atom_triage.depth(files("docs/a.md", 3), [], TEST).startswith("Quick")
    skill = files(".claude/skills/review-pr/x.py", 3)
    assert _atom_triage.depth(skill, [], TEST).startswith("Standard")
    code = files("atom/x.py", 1)
    tier = [("tier1-every-request", "STEP4")]
    assert _atom_triage.depth(code, tier, TEST).startswith("Deep")
    triton = [("triton-mask-bounds", "T1")]
    assert _atom_triage.depth(code, triton, TEST).startswith("Deep")


def test_step_sections_run_to_the_next_heading_or_rule():
    lines = ["# t", "### STEP4 — do it", "body", "", "---", "### STEP5 — no", "x"]
    out, ids = _atom_triage.step_sections(lines, {"STEP4"})
    assert ids == ["STEP4"]
    assert out == ["### STEP4 — do it", "body", ""]
    assert _atom_triage.step_sections(lines, {"K1"}) == ([], [])
