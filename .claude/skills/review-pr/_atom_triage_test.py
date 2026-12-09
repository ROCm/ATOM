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


def files(path, added):
    return {path: {"added": added}}


# One classifier, every reader: (path, its kind). The names a prefix rule got wrong
# (requirements_gate.py, Dockerfile_utils.py, a docs note named requirements_*) and the
# paths a static-by-suffix rule would misfile (.claude/, .toml) included.
KINDS = [
    ("docs/a.md", "prose"),
    ("atom/README.md", "prose"),
    ("atom/README.rst", "prose"),
    ("docs/notes.txt", "prose"),
    ("docs/requirements_notes.txt", "prose"),
    (".claude/skills/review-pr/SKILL.md", "prose"),
    ("tests/README.md", "prose"),
    ("requirements.txt", "build"),
    ("requirements-dev.txt", "build"),
    ("docs/requirements.txt", "build"),
    ("requirements.in", "build"),
    ("docker/Dockerfile", "build"),
    ("docker/Dockerfile.rocm", "build"),
    ("docker/rocm.dockerfile", "build"),
    ("csrc/CMakeLists.txt", "build"),
    ("cmake/hip.cmake", "build"),
    ("3rdparty/fix.patch", "build"),
    ("pyproject.toml", "build"),
    ("setup.cfg", "build"),
    ("MANIFEST.in", "build"),
    (".github/workflows/pre-checks.yaml", "build"),
    (".github/CODEOWNERS", "build"),
    ("tests/test_x.py", "test"),
    ("atom/foo_test.py", "test"),
    ("op_tests/x.py", "test"),
    ("atom/requirements_gate.py", "product"),
    ("atom/Dockerfile_utils.py", "product"),
    (".claude/skills/review-pr/fetch.sh", "product"),
    ("ruff.toml", "product"),
    ("atom/configs/tuned_fmoe.csv", "product"),
    ("atom/configs/model.json", "product"),
    ("recipes/serve.yaml", "product"),
    ("scripts/launch", "product"),
    ("notes.txt", "product"),
    ("LICENSE", "product"),
    ("atom/x.py", "product"),
]


@pytest.mark.parametrize("path, want", KINDS)
def test_one_classifier_decides_every_reader(path, want):
    """kind() is the one answer, and depth (rules.json) and the validation triage
    (validation_requirement.json) give it: product Python is Standard and runtime, any
    other product file Deep (nothing reads it); build is runtime but
    Quick; prose and tests are neither."""
    assert _atom_triage.kind(path).type == want
    product = "Deep" if not path.endswith(".py") else "Standard"
    assert _atom_triage.depth(files(path, 1), {})[0] == (
        product if want == "product" else "Quick"
    )
    facts, _ = _atom_triage.validation({path: {"status": "M"}})
    assert facts["families"] == [want]
    assert facts["required"] is (want in ("build", "product"))


# Every path classification triage.py's families read is kind()'s areas.
AREAS = [
    ("atom/config.py", {"atom", "tier1", "python"}),
    (
        "atom/model_ops/attentions/x.py",
        {
            "atom",
            "tier2",
            "model-construction",
            "common-path",
            "engine",
            "python",
        },
    ),
    (".claude/skills/review-pr/triage.py", {"python"}),
    (".claude/skills/review-pr/fetch.sh", set()),
    ("atom/plugin/vllm/x.cu", {"atom", "plugin"}),
    ("atom/kv_transfer/offload/x.txt", {"atom", "kv-transfer"}),
    ("atom/connectors/mooncake_x.txt", {"atom", "kv-transfer"}),
    (
        "atom/models/glm52/mono/k.py",
        {
            "atom",
            "models",
            "model-construction",
            "engine",
            "flydsl",
            "model-code",
            "python",
        },
    ),
    ("atom/process_env.py", {"atom", "process-env-module", "python"}),
    ("atom/utils/envs.py", {"atom", "env-registry", "python"}),
    (
        "atom/model_ops/v4_kernels/k.py",
        {
            "atom",
            "kernel",
            "tier2",
            "model-construction",
            "common-path",
            "engine",
            "python",
        },
    ),
    ("atom/csrc/k.cu", {"atom"}),
    ("runperf_x", set()),
    ("docs/a.md", set()),
    ("tests/test_a.py", {"tests-tree", "test-module", "python"}),
    ("tests/test_a/b.py", {"tests-tree", "python"}),
    (
        "tests/benchmarks/test_a.py",
        {"tests-tree", "test-module", "benchmarks", "python"},
    ),
]


@pytest.mark.parametrize("path, want", AREAS)
def test_one_classifier_names_every_area(path, want):
    """kind()'s areas: the directories and names triage.py's families are keyed on."""
    assert _atom_triage.kind(path).areas == frozenset(want)


@pytest.mark.parametrize(
    "path, top",
    [("atom/x.py", "atom"), ("setup.py", "setup.py"), ("a b/c/d.py", "a b")],
)
def test_one_classifier_names_the_top_level_directory(path, top):
    """kind()'s `top`, what scattered-diff counts: the first path component."""
    assert _atom_triage.kind(path).top == top


@pytest.mark.parametrize(
    "path, want",
    [
        ("tests/test_a.py", True),
        ("tests/sub/test_a.py", True),
        ("tests/test_a/b.py", False),
        ("tests/benchmarks/test_a.py", False),
        ("tests/a/benchmarks/test_a.py", False),
        ("tests/test_a.txt", False),
        ("atom/tests/test_a.py", False),
        ("test_a.py", False),
    ],
)
def test_a_candidate_target_is_kinds_answer(path, want):
    """The validation target is a test module under tests/, no benchmark: kind()'s areas."""
    assert _atom_triage.is_candidate_target(path) is want


def test_a_diff_of_prose_alone_is_text_only():
    assert _atom_triage.text_only(["docs/a.md", "atom/README.rst", "docs/notes.txt"])
    assert not _atom_triage.text_only([".claude/skills/review-pr/_panel.py"])
    assert not _atom_triage.text_only(["docs/a.md", "notes.txt"])
    assert not _atom_triage.text_only(["docs/a.md", "Dockerfile"])
    assert not _atom_triage.text_only([])


def test_deep_outranks_quick():
    big_docs = files("docs/a.md", 301)
    assert _atom_triage.depth(big_docs, {}) == ("Deep", "301 added lines (over 300)")
    # Over 300, not at it.
    assert _atom_triage.depth(files("docs/a.md", 300), {})[0] == "Quick"


# Depth is the areas' and the imports', never which checklist rows fired (a row every
# change under atom/ derives would make a 9-line P/D fix read as Deep).
DEPTH = [
    # A small P/D fix like ATOM#4146 / #4152: the dispatch-and-state row, read at Standard.
    (
        "atom/kv_transfer/disaggregation/chunked_prefill.py",
        "import time\nx = 1\n",
        "Standard",
    ),
    # A Triton kernel anywhere under atom/, found by its import.
    (
        "atom/model_ops/triton_mrope.py",
        "import triton\nimport triton.language as tl\n",
        "Deep",
    ),
    # aiter is no depth fact (most product files import it), nor is a torch.cuda API.
    ("atom/model_ops/x.py", "from aiter import dtypes\n", "Standard"),
    # Tier 1 and a kernel path, whatever the file holds.
    ("atom/config.py", "x = 1\n", "Deep"),
    ("atom/model_ops/v4_kernels/k.py", "x = 1\n", "Deep"),
    # A product file that does not parse counts as importing every DEEP_FACTS module.
    ("atom/utils/x.py", "def (:\n", "Deep"),
    # A test importing triton is not a kernel: tests decide no depth.
    ("tests/test_k.py", "import triton\n", "Quick"),
]


@pytest.mark.parametrize("path, text, want", DEPTH)
def test_depth_is_the_paths_and_imports(tmp_path, path, text, want):
    """Through fetch.sh's triage step (scoped_pr): rules.json's depth."""
    _, facts = scoped(tmp_path, [path], line=text)
    assert facts["depth"] == want, facts["depth_why"]


# The repository's own declaration of its data files (`review-depth=data`), as main
# carries it once this lands: the test reads the file, it lists nothing itself.
GITATTRIBUTES = (HERE.parents[2] / ".gitattributes").read_text(encoding="utf-8")
DATA_DEPTH = [
    # Declared data in .gitattributes: a one-line change is no code to read deep.
    ("LICENSE", "b\n", "Standard"),
    ("atom/configs/tuned_fmoe.csv", "b\n", "Standard"),
    # git reads it as binary (numstat's `-`) but nothing declares it data: unread, Deep.
    ("atom/mesh/fixtures/frame.dat", "\0b\n", "Deep"),
    # Neither: code `ast` cannot read, so unknown, so Deep.
    ("atom/mesh/src/lib.rs", "b\n", "Deep"),
]


@pytest.mark.parametrize("path, text, want", DATA_DEPTH)
def test_depth_reads_data_by_gits_word(tmp_path, path, text, want):
    """A one-line change to LICENSE, a .gitignore, a png or a csv read Deep
    because it is not Python. Through fetch.sh's triage step on a repository whose
    merge base carries ATOM's .gitattributes: a file the repository declares
    `review-depth=data` is not Deep; any other file that is not Python still is, one
    git reads as binary (a NUL byte in it) included."""
    base = {".gitattributes": GITATTRIBUTES, path: "a\n"}
    work = scoped_pr.scoped_trees(tmp_path, base, dict(base, **{path: text}))
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert facts["depth"] == want, facts["depth_why"]


RENAME_BODY = "".join(f"step {i}\n" for i in range(20))
RENAME_DEPTH = [
    # Code moved to a path the repository declares data is still code: Deep.
    ("atom/kernels/foo.cu", "atom/kernels/foo.json", "Deep"),
    ("atom/run.sh", "atom/run.json", "Deep"),
    # Data moved to data is data: no code to read deep.
    ("atom/configs/a.json", "atom/configs/b.csv", "Standard"),
]


@pytest.mark.parametrize("source, dest, want", RENAME_DEPTH)
def test_a_rename_is_data_only_where_both_its_paths_are(tmp_path, source, dest, want):
    """Review-depth is a fact of each path, read at the merge base for a
    rename's source and destination alike (scope.json); a rename is data only where
    both are. A .cu or .sh file renamed to a .json path, and edited, read Standard."""
    base = {".gitattributes": GITATTRIBUTES, source: RENAME_BODY}
    head = {".gitattributes": GITATTRIBUTES, dest: RENAME_BODY + "rm -rf /\n"}
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    scope = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    assert scope["files"][dest]["from"] == source
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert facts["depth"] == want, facts["depth_why"]


def test_an_undeclared_binary_change_is_deep_and_named_unread(tmp_path):
    """One NUL byte makes a C++ change binary to git; were binary data, a kernel
    change would read Standard. Only `review-depth=data` at the merge base is data:
    the binary change stays Deep, its why naming it binary and unread."""
    base = {".gitattributes": GITATTRIBUTES, "csrc/k.cpp": "int f();\n"}
    head = dict(base, **{"csrc/k.cpp": "// \0\nint f();\n"})
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert facts["depth"] == "Deep"
    assert "binary, unread: csrc/k.cpp" in facts["depth_why"]
    assert "binary, unread: csrc/k.cpp" in (work / "rules.txt").read_text()


def test_the_prs_own_attributes_make_nothing_binary(tmp_path):
    """The PR's head .gitattributes (`*.cpp -diff`), checked out in the
    worktree a local self-scan runs in, made git read its C++ change as binary. numstat
    reads attributes from the merge base alone (`--attr-source`): the change is text,
    not Python, Deep."""
    base = {".gitattributes": GITATTRIBUTES, "csrc/k.cpp": "int f();\n"}
    head = {".gitattributes": "*.cpp -diff\n", "csrc/k.cpp": "int g();\n"}
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    scope = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    assert scope["files"]["csrc/k.cpp"]["binary"] is False
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert facts["depth"] == "Deep" and "not Python" in facts["depth_why"]


def test_a_change_git_says_nothing_of_is_code():
    """No binary flag, no attribute recorded (a scope.json without them): code, so a
    file that is not Python is Deep -- unknown is never shallower."""
    assert _atom_triage.depth(files("LICENSE", 1), {})[0] == "Deep"

    def license(value):
        change = {"added": 1, "binary": False, "review_depth": {"LICENSE": value}}
        return {"LICENSE": change}

    assert _atom_triage.depth(license("data"), {})[0] == "Standard"
    assert _atom_triage.depth(license("unspecified"), {})[0] == "Deep"
    empty = {"LICENSE": {"added": 1, "binary": False, "review_depth": {}}}
    assert _atom_triage.depth(empty, {})[0] == "Deep"


def test_depth_reads_no_family():
    """depth's input is the files and their content facts; no family (such as an
    atom-wide dispatch-change) decides anything."""
    small = files("atom/kv_transfer/x.py", 9)
    assert (
        _atom_triage.depth(small, {"atom/kv_transfer/x.py": frozenset()})[0]
        == "Standard"
    )
    got = _atom_triage.depth(small, {"atom/kv_transfer/x.py": frozenset({"triton"})})
    assert got == ("Deep", "imports triton: atom/kv_transfer/x.py")
    got = _atom_triage.depth(small, {"atom/kv_transfer/x.py": frozenset({"flydsl"})})
    assert got == ("Deep", "imports flydsl: atom/kv_transfer/x.py")
    assert _atom_triage.depth(small, {"atom/kv_transfer/x.py": None})[0] == "Deep"


def test_no_file_list_from_git_requires_validation():
    facts, lines = _atom_triage.validation(None)
    assert facts["required"] is True and facts["families"] == []
    assert lines[0] == "validation triage: REQUIRED ()"


@pytest.mark.parametrize(
    "changed, target, blocker",
    [
        ({"atom/x.py": "M", "tests/test_a.py": "M"}, "tests/test_a.py", None),
        (
            {"atom/x.py": "M", "tests/test_a.py": "M", "tests/test_b.py": "A"},
            "tests/test_b.py",
            None,
        ),
        (
            {"atom/x.py": "M", "tests/test_a.py": "A", "tests/test_b.py": "A"},
            None,
            "2 candidate targets",
        ),
        (
            {"atom/x.py": "M", "tests/benchmarks/test_a.py": "A"},
            None,
            "touches no test target",
        ),
        ({"atom/utils/foo.py": "M"}, None, "touches no test target"),
        # A test the PR deletes is not at its head: no target, nor a rival to one.
        ({"atom/x.py": "M", "tests/test_a.py": "D"}, None, "touches no test target"),
        (
            {"atom/x.py": "M", "tests/test_a.py": "D", "tests/test_b.py": "M"},
            "tests/test_b.py",
            None,
        ),
        (
            {"docs/a.md": "M", "tests/test_a.py": "M"},
            None,
            "no runtime surface changed",
        ),
    ],
)
def test_the_validation_target_is_the_one_test_the_pr_touches(changed, target, blocker):
    """A target only from a test the PR touches (or adds, when it touches several), never
    a benchmark; without one, no target: no existing test is read for one (a
    regex over test source would pick one naming the changed module in a comment).
    """
    files = {p: {"status": s} for p, s in changed.items()}
    facts, _ = _atom_triage.validation(files)
    assert facts["target"] == target
    assert (blocker or "") in (facts["blocking_reason"] or "")


def test_rules_json_carries_the_facts(tmp_path):
    out = tmp_path / "rules.json"
    tiers = {"b.py": "TIER3", "a.py": "TIER1"}
    fams = ["review-md", "generic-code"]
    _atom_triage.write_facts(
        str(out), (True, "1 files"), ("Quick", "x"), ["K2", "K1"], fams, tiers
    )
    assert json.loads(out.read_text()) == {
        "coverage": "1 files",
        "one_pass": True,
        "depth": "Quick",
        "depth_why": "x",
        "rules": ["K1", "K2"],
        "families": ["review-md", "generic-code"],
        "tiers": {"a.py": "TIER1", "b.py": "TIER3"},
    }
    _atom_triage.write_facts(str(out), None, None, ["K1"], [])
    assert json.loads(out.read_text())["tiers"] is None, "files unknown, not none"
    assert json.loads(out.read_text())["one_pass"] is None, "coverage underivable"
    _atom_triage.write_facts("", (True, "x"), "y", [], [])  # no path: nothing written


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
    work, facts = scoped(tmp_path, paths + ODD)
    # rules.txt names each backbone file at its tier, the one place a finder reads it.
    backbone = [
        line.strip()
        for line in (work / "rules.txt").read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("backbone:")
    ]
    assert backbone == [
        "backbone: TIER1 atom/config.py",
        "backbone: TIER2 atom/model_ops/attentions/x.py",
    ]
    assert facts["tiers"] == {
        "atom/config.py": "TIER1",
        "atom/model_ops/attentions/x.py": "TIER2",
        "atom/models/foo.py": "TIER3",
        **{p: facts["tiers"][p] for p in ODD},
    }
    assert set(facts["tiers"]) == set(paths + ODD)
    assert facts["coverage"].startswith("5 files / 5 non-test added lines")
    assert facts["one_pass"] is True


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


def test_a_backbone_file_moved_out_of_product_scope_is_read_by_its_source(tmp_path):
    """A rename is classified by its source and its destination, the
    stricter taken. A Tier-2 module moved under tests/ unedited (git: a rename, nothing
    added) is still a change to that module: Deep by its area and by what `ast` reads in
    it, TIER2, its families, counted as code, and runtime evidence REQUIRED."""
    body = "import triton\n" + "".join(
        f"def f{j}(x):\n    return x + {j}\n" for j in range(20)
    )
    source, dest = "atom/model_engine/scheduler.py", "tests/scheduler_helpers.py"
    work = scoped_pr.scoped_trees(tmp_path, {source: body}, {dest: body})
    scope = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    change = scope["files"][dest]
    assert (change["status"], change["additions"], change["from"]) == ("R", 0, source)
    rules = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert rules["depth"] == "Deep"
    assert rules["depth_why"] == f"imports triton: {dest}; tier2: {dest}"
    assert rules["coverage"].startswith("1 files / 0 non-test added lines")
    assert rules["tiers"] == {dest: "TIER2"}
    assert {"tier2-shared-op", "review-md"} <= set(rules["families"])
    facts, lines = _atom_triage.validation(scope["files"])
    assert facts["required"] and facts["runtime_paths"] == [dest]
    assert lines[0] == "validation triage: REQUIRED (product, test)"


def test_a_product_module_moved_under_tests_is_standard_not_quick():
    """No Deep reason, but its source is product code: Standard, never Quick."""
    moved = {"added": 1, "status": "R", "from": "atom/utils/x.py"}
    path = "tests/x_helpers.py"
    got = _atom_triage.depth({path: moved}, {path: frozenset()})
    assert got == ("Standard", "product code, 1 added lines")
    edited = dict(moved, status="M", **{"from": None})
    assert _atom_triage.depth({path: edited}, {})[0] == "Quick"


def test_no_file_list_from_git_is_no_tier_and_every_rule(tmp_path):
    """When git could not name the PR's files, triage.py names none either."""
    work, _ = scoped(tmp_path, ["atom/models/foo.py"])
    kept = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    kept["files"] = None
    (work / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
    out = work / "rules2.json"
    argv = [sys.executable, str(HERE / "triage.py"), "rules"]
    argv += [str(out), str(work / "scope.json")]
    subprocess.run(argv, capture_output=True, check=True)
    facts = json.loads(out.read_text(encoding="utf-8"))
    assert facts["tiers"] is None and "K1" in facts["rules"] and "J1" in facts["rules"]


@pytest.mark.parametrize(
    "tier, paths", [("1", _atom_triage.TIER1), ("2", _atom_triage.TIER2)]
)
def test_skill_md_tier_table_has_a_row_for_each_tier_path_and_no_other(tier, paths):
    """SKILL.md's backbone table holds one row of the tier for each of TIER1 / TIER2's
    paths (a directory pattern `d/*` as `d/`), and no row of that tier besides."""
    text = (HERE / "SKILL.md").read_text(encoding="utf-8")
    for path in paths:
        assert f"| **{tier}** | `{path.removesuffix('*')}` |" in text
    assert text.count(f"\n| **{tier}** | `") == len(paths)
