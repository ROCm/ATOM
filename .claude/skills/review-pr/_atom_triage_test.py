# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""File type, depth and rules.json, on inputs written by hand."""

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _atom_triage


def TEST(path):
    """A test path, as triage.py's TEST_PATH says: under a test(s)/ directory."""
    return any(p in ("test", "tests") for p in pathlib.PurePosixPath(path).parts[:-1])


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
    assert _atom_triage.depth(big_docs, [], TEST) == (
        "Deep",
        "301 added lines (over 300)",
    )
    assert _atom_triage.depth(files("docs/a.md", 3), [], TEST)[0] == "Quick"
    skill = files(".claude/skills/review-pr/x.py", 3)
    assert _atom_triage.depth(skill, [], TEST)[0] == "Standard"
    ci = files(".github/workflows/x.yaml", 3)
    assert _atom_triage.depth(ci, [], TEST)[0] == "Quick"
    assert _atom_triage.depth(files("tests/test_x.py", 3), [], TEST)[0] == "Quick"
    code = files("atom/x.py", 1)
    tier = [("tier1-every-request", "STEP4")]
    assert _atom_triage.depth(code, tier, TEST) == ("Deep", "tier1-every-request")
    triton = [("triton-mask-bounds", "T1")]
    assert _atom_triage.depth(code, triton, TEST)[0] == "Deep"


def test_rules_json_carries_the_facts(tmp_path):
    out = tmp_path / "rules.json"
    tiers = {"b.py": "TIER3", "a.py": "TIER1"}
    _atom_triage.write_facts(str(out), "1 files", ("Quick", "x"), ["K2", "K1"], tiers)
    assert json.loads(out.read_text()) == {
        "coverage": "1 files",
        "depth": "Quick",
        "depth_why": "x",
        "too_large": False,
        "rules": ["K1", "K2"],
        "tiers": {"a.py": "TIER1", "b.py": "TIER3"},
    }
    _atom_triage.write_facts(str(out), None, None, ["K1"])
    assert json.loads(out.read_text())["tiers"] is None, "files unknown, not none"
    _atom_triage.write_facts("", "x", "y", [])  # no path: nothing written


def test_triage_gives_every_file_of_the_diff_its_tier(tmp_path):
    """rules.json's tiers come from triage.py's own backbone table: Tier 1, Tier 2 (a
    directory entry covers every file under it), Tier 3 for the rest."""
    paths = ["atom/config.py", "atom/model_ops/attentions/x.py", "atom/models/foo.py"]
    diff = "".join(
        f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n"
        for p in paths
    )
    (tmp_path / "pr.diff").write_text(diff, encoding="utf-8")
    out = tmp_path / "rules.json"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "triage.py"),
            "rules",
            str(tmp_path / "pr.diff"),
            "t",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    assert json.loads(out.read_text())["tiers"] == {
        "atom/config.py": "TIER1",
        "atom/model_ops/attentions/x.py": "TIER2",
        "atom/models/foo.py": "TIER3",
    }
