# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""File type, depth and rules.json, on inputs written by hand."""

import json
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "testdata"))
import _atom_triage
import _panel
import scoped_pr
import triage


def TEST(path):
    """A test path, as triage.py's TEST_PATH says: under a test(s)/ directory."""
    return any(p in ("test", "tests") for p in pathlib.PurePosixPath(path).parts[:-1])


def files(path, added):
    return {path: {"add": ["x"] * added, "added": added}}


def test_code_is_decided_by_file_type_not_directory():
    assert _atom_triage.is_code(".claude/skills/review-pr/run_one.sh")
    assert _atom_triage.is_code(".github/scripts/run.py")
    assert not _atom_triage.is_code("atom/README.md")
    assert _atom_triage.text_only(["docs/a.md", "atom/README.rst", "docs/notes.txt"])
    assert not _atom_triage.text_only([".claude/skills/review-pr/_panel.py"])
    assert not _atom_triage.text_only([])


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "requirements.txt",
        "docs/requirements.txt",
        "atom/configs/tuned_fmoe.csv",
        "scripts/launch",
        "atom/configs/model.json",
        "recipes/serve.yaml",
        "notes.txt",
        "LICENSE",
    ],
)
def test_a_type_not_on_the_prose_allowlist_is_code(path):
    """Prose is an allowlist; everything else is code, so a type nobody listed gets
    the code checks instead of failing open to K1 K2 alone."""
    assert _atom_triage.is_code(path)
    assert not _atom_triage.is_prose(path)
    assert not _atom_triage.text_only(["docs/a.md", path])


def test_build_and_ci_files_are_code_but_not_product_code():
    for path in (
        "docker/Dockerfile",
        "docker/Dockerfile.rocm",
        "csrc/CMakeLists.txt",
        "cmake/hip.cmake",
        "3rdparty/fix.patch",
        ".github/workflows/pre-checks.yaml",
        ".github/actions/setup/action.yml",
        ".github/CODEOWNERS",
        "pyproject.toml",
        "requirements-dev.txt",
    ):
        assert _atom_triage.is_code(path), path
        assert not _atom_triage.changes_product_code([path], TEST), path
    for path in ("recipes/serve.yaml", "atom/configs/tuned_fmoe.csv", "scripts/launch"):
        assert _atom_triage.changes_product_code([path], TEST), path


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
    fams = ["review-text", "generic-code"]
    _atom_triage.write_facts(
        str(out), "1 files", ("Quick", "x"), ["K2", "K1"], fams, tiers
    )
    assert json.loads(out.read_text()) == {
        "coverage": "1 files",
        "depth": "Quick",
        "depth_why": "x",
        "rules": ["K1", "K2"],
        "families": ["review-text", "generic-code"],
        "tiers": {"a.py": "TIER1", "b.py": "TIER3"},
    }
    _atom_triage.write_facts(str(out), None, None, ["K1"], [])
    assert json.loads(out.read_text())["tiers"] is None, "files unknown, not none"
    _atom_triage.write_facts("", "x", "y", [], [])  # no path: nothing written


# A name with a space, and one git quotes in a diff's header (non-ASCII): both are lost
# to a reader of `diff --git a/<path> b/<path>` text, and neither may be here.
ODD = ["atom/model_engine/my file.py", "atom/model_engine/ü.py"]


def scoped(tmp_path, paths, line="b\n"):
    """A PR changing `paths` (each to `line`) as fetch.sh leaves it, through
    _scope.record and triage.py (testdata/scoped_pr.py); (work, rules.json's facts)."""
    work = scoped_pr.scoped(tmp_path, {p: line for p in paths})
    return work, json.loads((work / "rules.json").read_text(encoding="utf-8"))


def test_triage_gives_every_file_of_the_pr_its_tier(tmp_path):
    """rules.json's tiers are for scope.json's files, git's own list, from triage.py's
    backbone table: Tier 1, Tier 2 (a directory entry covers every file under it), Tier
    3 for the rest -- a name with a space or a non-ASCII one included."""
    paths = ["atom/config.py", "atom/model_ops/attentions/x.py", "atom/models/foo.py"]
    _, facts = scoped(tmp_path, paths + ODD)
    assert facts["tiers"] == {
        "atom/config.py": "TIER1",
        "atom/model_ops/attentions/x.py": "TIER2",
        "atom/models/foo.py": "TIER3",
        **{p: facts["tiers"][p] for p in ODD},
    }
    assert set(facts["tiers"]) == set(paths + ODD)
    assert facts["coverage"].startswith("5 files / 5 added lines")


def test_a_finding_on_an_oddly_named_file_is_in_the_prs_scope(tmp_path):
    """The gate takes the PR's files from scope.json: a finding on a name with a space
    or a non-ASCII byte is in scope, and has its tier."""
    work, _ = scoped(tmp_path, ["atom/models/foo.py", *ODD])
    rnd = _panel.Round(work)
    assert sorted(rnd.files) == sorted(["atom/models/foo.py", *ODD])
    for p in ODD:
        assert _panel.out_of_scope({"file": p, "class": "K4"}, rnd) == []
        assert rnd.tiers[p] == "TIER3"
    assert _panel.out_of_scope({"file": "atom/other.py", "class": "K4"}, rnd)


def test_content_families_read_an_oddly_named_files_lines_from_git(tmp_path):
    """A file's added lines are git's, path by path: a process-environment write in a
    file named with a space still derives J1."""
    _, facts = scoped(tmp_path, ODD[:1], line='os.environ["X"] = "1"\n')
    assert "J1" in facts["rules"]


def test_a_files_lines_are_exactly_its_hunks_lines(tmp_path):
    """changed_lines: the added and deleted lines of the path alone, no header line."""
    work = scoped_pr.scoped(tmp_path, {ODD[0]: "x = 1\ny = 2\n", "atom/b.py": "z\n"})
    kept = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    root, base, head = kept["root"], kept["merge_base"], kept["head"]
    got = triage.changed_lines(root, base, head, ODD[0])
    assert got == (["x = 1", "y = 2"], ["a"])


def test_the_counts_are_gits_numstat_a_rename_included(tmp_path):
    """A renamed file's lines read alone are its whole content; its added-line count,
    the Coverage line's and the depth's, is git's numstat: the one line it changed."""
    root, git = tmp_path / "repo", scoped_pr.git
    git(tmp_path, "init", "-q", str(root))
    (root / "atom").mkdir()
    (root / "atom" / "old.py").write_text("".join(f"x{i}\n" for i in range(40)))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD").decode().strip()
    git(root, "mv", "atom/old.py", "atom/new.py")
    with (root / "atom" / "new.py").open("a", encoding="utf-8") as fh:
        fh.write("end\n")
    git(root, "commit", "-qam", "head")
    head = git(root, "rev-parse", "HEAD").decode().strip()
    files = {"atom/new.py": {"status": "R", "additions": 1, "deletions": 0}}
    kept = {"files": files, "root": str(root), "merge_base": base, "head": head}
    (tmp_path / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
    got = triage.scoped_files(tmp_path / "scope.json")
    assert len(got["atom/new.py"]["add"]) == 41 and got["atom/new.py"]["added"] == 1
    assert triage.coverage_text(got).startswith("1 files / 1 added lines")


def test_no_file_list_from_git_is_no_tier_and_every_rule(tmp_path):
    """When git could not name the PR's files, triage.py names none either."""
    work, _ = scoped(tmp_path, ["atom/models/foo.py"])
    kept = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    kept["files"] = None
    (work / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
    out = work / "rules2.json"
    argv = [sys.executable, str(HERE / "triage.py"), "rules"]
    argv += ["t", str(out), str(work / "scope.json")]
    subprocess.run(argv, capture_output=True, check=True)
    facts = json.loads(out.read_text(encoding="utf-8"))
    assert facts["tiers"] is None and "K1" in facts["rules"] and "J1" in facts["rules"]
