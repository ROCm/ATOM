# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""triage.py's inputs are git's, never pr.diff; its families are FAMILIES' rows for the
kinds of path a PR changes, never what a file's text says; and what it says about a PR's
imports is what `ast` decides, on the adversarial fixture (testdata/scoped_pr.py --adversarial: a
space, a non-ASCII name, a directory that became a file, a rename, a deletion and a
symbolic link)."""

import json
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "testdata"))
import _scope
import scoped_pr
import triage

# What fetch.sh's triage step leaves (_fetch_lib.sh triage_artifacts).
ARTIFACTS = (
    "rules.txt",
    "rules.json",
    "rules_expanded.txt",
    "symbols.txt",
    "validation.txt",
    "validation_requirement.json",
)


@pytest.fixture
def adversarial(tmp_path):
    """(WORK, the fetch step) of the adversarial PR, applies.json written by applies_check."""
    work = scoped_pr.scoped_trees(
        tmp_path / "pr", scoped_pr.ADVERSARIAL_BASE, scoped_pr.ADVERSARIAL_HEAD
    )
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    step = (
        "set -euo pipefail\n"
        f"WORK={work}\nPROJECT_ROOT={tmp_path / 'pr' / 'repo'}\nSKILLS_ROOT={HERE.parent}\n"
        f"BASE_SHA={meta['baseRefOid']}\nHEAD_SHA={meta['headRefOid']}\n"
        f". {HERE / '_fetch_lib.sh'}\nattr_source\napplies_check > /dev/null\n"
        "triage_artifacts > /dev/null\nhead_images\n"
        f"python3 {HERE / 'triage.py'} validation $WORK/scope.json"
        " $WORK/validation_requirement.json > $WORK/validation.txt\n"
    )

    def run():
        subprocess.run(["bash", "-c", step], check=True, capture_output=True)
        return {name: (work / name).read_bytes() for name in ARTIFACTS}

    return work, run


def test_triage_artifacts_do_not_depend_on_pr_diff(adversarial):
    """Every artifact of fetch.sh's triage step is the same byte for byte with pr.diff
    as git made it, unreadable (mode 000) and replaced by garbage."""
    work, run = adversarial
    diff = work / "pr.diff"
    first = run()
    diff.chmod(0o000)
    unreadable = run()
    diff.chmod(0o600)
    diff.write_bytes(b"diff --git a/atom/x.py b/atom/x.py\n+import nothing_real\n")
    garbage = run()
    assert first == unreadable == garbage


def test_the_adversarial_pr_is_read_whole(adversarial):
    """What the closing test compares is not empty: every file is tiered, its product
    files derive N6, and the import of a module that exists nowhere is reported."""
    work, run = adversarial
    out = run()
    facts = json.loads(out["rules.json"])
    assert set(facts["tiers"]) == {
        "x",
        "x/y",
        "old.py",
        "r2.py",
        "atom/fast path.py",
        "atom/café.py",
        scoped_pr.NONUTF8,
        "link.py",
        ".gitattributes",
    }
    assert "N6" in facts["rules"] and "workaround-not-root-fix" in facts["families"]
    symbols = out["symbols.txt"].decode("utf-8", "surrogateescape")
    assert (
        "UNRESOLVED-IMPORT: module 'atom.does_not_exist' is not in the merged tree"
        in symbols
    )
    assert "added by atom/fast path.py: import atom.does_not_exist" in symbols
    assert "checked 2 first-party import(s) the PR adds, in 4 Python file(s)" in symbols
    # A name that is no UTF-8 is read, tiered, imaged and printed as git's bytes, never a
    # crash.
    raw = scoped_pr.NONUTF8.encode("utf-8", "surrogateescape")
    assert b"added by " + raw + b": import atom.not_there_either" in out["symbols.txt"]
    image = work / "head" / scoped_pr.NONUTF8
    assert image.read_bytes() == b"import atom.not_there_either\n"
    requirement = json.loads(out["validation_requirement.json"])
    assert scoped_pr.NONUTF8 in requirement["runtime_paths"]
    # The link is git's, never a Python file to read: a file holding its target.
    kept = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    assert (
        _scope.entry(kept["root"], kept["head"], "link.py")[0] == _scope._panel.SYMLINK
    )
    assert _scope.blob(kept["root"], kept["head"], "link.py") is None
    assert "  not checked: link.py: no regular file at head" in symbols


def scope_of(tmp_path, base, head):
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    scope = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    out = scoped_pr.git(
        scope["root"],
        "merge-tree",
        "--write-tree",
        "-z",
        scope["merge_base"],
        scope["head"],
    )
    merged = out.split(b"\0")[
        0
    ].decode()  # the first -z field, as applies_check reads it
    return work, scope, merged


PKG = {
    "atom/__init__.py": "",
    "atom/a.py": "def f():\n    pass\nX = 1\n",
    "atom/pkg/__init__.py": "from .a import g\n",
    "atom/pkg/a.py": "def g():\n    pass\n",
    "atom/dyn.py": "def __getattr__(name):\n    return name\n",
    "atom/ns/m.py": "Y = 2\n",
    "atom/cond.py": "try:\n    from os import sep as Y\nexcept ImportError:\n    Y = None\n",
}


@pytest.mark.parametrize(
    "line, checked, want",
    [
        ("from atom.a import f, X", 1, []),
        (
            "from atom.a import nope",
            1,
            ["'nope' is bound neither in atom/a.py nor as its submodule"],
        ),
        ("from atom import a", 1, []),
        ("from atom.pkg import g, a", 1, []),
        ("from .a import f", 1, []),
        ("from .cond import Y", 1, []),
        ("from ...x import f", 0, ["its dots climb out of the tree"]),
        ("from ..atom.a import f", 0, ["its dots climb out of the tree"]),
        ("import atom.gone", 1, ["module 'atom.gone' is not in the merged tree"]),
        ("from atom.ns import m", 1, []),
        (
            "from atom.ns import q",
            1,
            ["'q' is bound neither in atom/ns/ nor as its submodule"],
        ),
        ("from atom.dyn import anything", 0, ["not decidable"]),
        ("from atom.a import *", 0, ["a star import"]),
        ("import numpy", 0, ["1 not first-party"]),
    ],
)
def test_an_added_import_is_resolved_against_the_merged_tree(
    tmp_path, line, checked, want
):
    """One import a new file adds, against a tree that has the rest: a name, a module, a
    submodule, a relative import, a name bound under a top-level try, a namespace
    package; what is not first-party, and what is not decidable, is said."""
    _, scope, merged = scope_of(tmp_path, PKG, {**PKG, "atom/new.py": line + "\n"})
    got = triage.render_symbols(scope, {"merged_tree": merged})
    assert f"checked {checked} first-party import(s)" in got
    for w in want:
        assert w in got
    if not want:
        assert "UNRESOLVED" not in got and "; 0 not checked" in got


def test_an_import_the_base_already_had_is_not_new(tmp_path):
    """Reformatted or moved, an import the base holds is no import the PR adds."""
    base = {**PKG, "atom/b.py": "import atom.gone\nx = 1\n"}
    head = {**PKG, "atom/b.py": "x = 1\nimport  atom.gone  # moved\n"}
    _, scope, merged = scope_of(tmp_path, base, head)
    got = triage.render_symbols(scope, {"merged_tree": merged})
    assert "UNRESOLVED" not in got and "checked 0 first-party import(s)" in got


def test_a_renamed_files_imports_are_read_against_its_source(tmp_path):
    """A rename's merge-base blob is its source's (scope.json `from`):
    the imports it carried over are none the PR adds; the one its edit adds is."""
    body = "import atom.gone\n" + "".join(f"x{i} = {i}\n" for i in range(20))
    base = {**PKG, "atom/old.py": body}
    head = {**PKG, "atom/new.py": body + "from atom.a import nope\n"}
    _, scope, merged = scope_of(tmp_path, base, head)
    assert scope["files"]["atom/new.py"]["from"] == "atom/old.py"
    got = triage.render_symbols(scope, {"merged_tree": merged})
    assert "checked 1 first-party import(s)" in got
    assert "'nope' is bound neither" in got and "atom.gone" not in got


def test_read_scope_refuses_a_from_that_disagrees_with_the_status(tmp_path):
    """`from` is a rename's or copy's source and nothing else's: a record with one on
    another status, or a rename without one, is no record _scope.record writes."""
    depths = {"b.py": "unspecified", "a.py": "unspecified"}
    change = {"additions": 1, "binary": False, "review-depth": depths}
    for status, source in (("M", "a.py"), ("R", None), ("R", 3)):
        kept = {
            "files": {"b.py": dict(change, status=status, **{"from": source})},
            "root": str(tmp_path),
            "head": None,
        }
        (tmp_path / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
        with pytest.raises(triage._scope.ScopeError):
            triage.read_scope(tmp_path / "scope.json")
    kept["files"]["b.py"].update(status="R", **{"from": "a.py"})
    (tmp_path / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
    assert triage.read_scope(tmp_path / "scope.json") == kept


@pytest.mark.parametrize(
    "depths",
    [
        "data",  # one value for a change of two paths
        {"b.py": "data"},  # the source's missing
        {"b.py": "data", "a.py": "data", "c.py": "data"},  # a path the change lacks
        {"b.py": "data", "a.py": None},  # a value that is no attribute value
    ],
)
def test_read_scope_refuses_a_review_depth_that_is_not_each_paths(tmp_path, depths):
    """Review-depth is a fact of each of a change's paths, the source of
    a rename's included: a record with one value, or one for other paths, is no record
    _scope.record writes."""
    change = {"additions": 1, "binary": False, "status": "R", "from": "a.py"}
    kept = {
        "files": {"b.py": dict(change, **{"review-depth": depths})},
        "root": str(tmp_path),
        "head": None,
    }
    (tmp_path / "scope.json").write_text(json.dumps(kept), encoding="utf-8")
    with pytest.raises(triage._scope.ScopeError):
        triage.read_scope(tmp_path / "scope.json")


def test_a_rename_derives_the_families_of_its_source_too():
    """A product module renamed to a .md is no prose-only diff: derive reads a rename
    by its source and its destination (_atom_triage.change_kinds)."""
    moved = {"docs/x.md": {"added": 0, "status": "R", "from": "atom/model_ops/moe.py"}}
    got = [name for name, _ in triage.derive(moved)]
    assert triage.TEXT_ONLY.name not in got
    assert {"tier2-shared-op", "review-md"} <= set(got)


def test_a_module_the_pr_adds_resolves_and_a_syntax_error_is_not_checked(tmp_path):
    head = {
        **PKG,
        "atom/new_mod.py": "Z = 3\n",
        "atom/user.py": "from atom.new_mod import Z\n",
        "atom/broken.py": "import atom.gone\ndef (:\n",
    }
    _, scope, merged = scope_of(tmp_path, PKG, head)
    got = triage.render_symbols(scope, {"merged_tree": merged})
    assert "UNRESOLVED" not in got
    assert (
        "not checked: atom/broken.py: no regular file at head that parses as Python"
        in got
    )


def test_a_pr_that_does_not_merge_is_not_checked(tmp_path):
    _, scope, _ = scope_of(tmp_path, PKG, {**PKG, "atom/new.py": "import atom.gone\n"})
    got = triage.render_symbols(scope, {"merged_tree": None})
    assert got.startswith("NOT CHECKED: git did not merge") and "UNRESOLVED" not in got


def families_of(*paths):
    """The families derive gives a PR changing `paths`."""
    return [name for name, _ in triage.derive({p: {"added": 1} for p in paths})]


@pytest.mark.parametrize(
    "path, status, hk1",
    [
        (
            "tools/scratch_bench.py",
            "A",
            True,
        ),  # named like nothing on a list
        ("runperf_x.sh", "A", True),
        ("docs/notes.md", "C", True),
        ("atom/renamed.py", "R", True),
        ("atom/x.py", None, True),  # no status known: asked
        ("atom/u.py", "X", True),  # a letter not among M, T and D: asked
        ("runperf_x.sh", "M", False),
        ("atom/foo.sh", "T", False),
        ("test_local_x.py", "D", False),
    ],
)
def test_hk1_is_asked_of_every_file_the_pr_adds(path, status, hk1):
    """HK1 by what git says the PR does to a path, not by its name."""
    got = triage.derive(
        {path: {"added": 1, "status": status}, "atom/y.py": {"added": 1, "status": "M"}}
    )
    assert ("new-file" in [n for n, _ in got]) is hk1


@pytest.mark.parametrize(
    "status, want",
    [
        ("A", ["text-only", "new-file"]),
        (None, ["text-only", "new-file"]),
        ("M", ["text-only"]),
    ],
)
def test_hk1_is_asked_of_a_prose_only_pr_that_adds_a_file(status, want):
    """A PR of prose alone that adds a notes file (a scratch .md) is asked
    HK1 beside the text-only row; one that only edits prose is not."""
    got = triage.derive(
        {
            "NOTES_tmp.md": {"added": 1, "status": status},
            "README.md": {"added": 1, "status": "M"},
        }
    )
    assert [n for n, _ in got] == want


@pytest.mark.parametrize(
    "head, path, n6",
    [
        ("x = 2\n", "atom/m.py", True),
        ("x = 2\n", ".claude/skills/x/m.py", True),
        ("# a workaround for now\n", "tests/test_m.py", False),
        ("# a workaround for now\n", "docs/x.md", False),
    ],
)
def test_n6_is_asked_of_every_product_change(tmp_path, head, path, n6):
    """N6 is derived for every product file, whatever its comments say, and for no test
    or prose: whether a change stops at the symptom is the reviewer's to judge."""
    facts = facts_of(tmp_path, {path: "a\n"}, {path: head})
    assert ("N6" in facts["rules"]) is n6


def test_expand_reads_the_rules_rules_json_names(tmp_path):
    facts = tmp_path / "rules.json"
    facts.write_text(json.dumps({"rules": ["K1", "J1"]}), encoding="utf-8")
    argv = [
        sys.executable,
        str(HERE / "triage.py"),
        "expand",
        str(facts),
    ]
    got = subprocess.run(argv, capture_output=True, text=True, check=True)
    assert (
        "**K1 — " in got.stdout
        and "**J1 — " in got.stdout
        and "**K2 — " not in got.stdout
    )
    facts.write_text(json.dumps({"rules": ["ZZ9"]}), encoding="utf-8")
    got = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert got.returncode == 1 and "MISSING-RULE-TEXT: ZZ9" in got.stderr


TRITON = (
    "triton-mask-bounds",
    "triton-launch-cfg",
    "triton-grid-map",
    "triton-launch-knob-hardcoded",
)


@pytest.mark.parametrize(
    "path, text, want",
    [
        ("atom/model_ops/v4_kernels/k.py", "import triton\n", True),
        ("atom/ops/test_k.py", "import triton\n", False),
        # A file that imports no triton is no Triton kernel, wherever it lives.
        ("atom/kv_transfer/disaggregation/g.py", "import time\n", False),
        # A blob that does not parse may hold one: included, never dropped.
        ("atom/model_ops/k.py", "def (:\n", True),
        ("atomrl/trainer/kernels/k.py", "import triton\n", True),
    ],
)
def test_the_triton_families_are_the_product_files_importing_triton(
    tmp_path, path, text, want
):
    """T1 T3 T6 T8 for a product file, under atom/ or not, whose head blob `ast` finds
    importing triton; none for a test, which pins a knob on purpose."""
    got = facts_of(tmp_path, {path: "a = 1\n"}, {path: text})["families"]
    assert {f: f in got for f in TRITON} == dict.fromkeys(TRITON, want)


@pytest.mark.parametrize(
    "path, text, want",
    [
        # router.py's shape: a FlyDSL kernel building descriptors, outside mono/.
        ("atom/model_ops/deepseek_v41/router.py", "import flydsl.expr as fx\n", True),
        ("atom/mono/device/ops.py", "from flydsl.expr import gpu\n", True),
        # A mono host file -- a plan, a runner -- builds no descriptor and imports none.
        ("atom/models/deepseek_v41/mono/numa_plan.py", "import torch\n", False),
        ("atom/model_ops/k.py", "def (:\n", True),
    ],
)
def test_d11_is_the_product_files_importing_flydsl(tmp_path, path, text, want):
    """D11 for a product file whose head blob `ast` finds importing flydsl, wherever it
    lives; every file that builds a buffer descriptor does, and a mono file that does
    not import it builds none."""
    got = facts_of(tmp_path, {path: "a = 1\n"}, {path: text})["families"]
    assert ("flydsl-unbounded-descriptor" in got) is want


# atom/model_ops/minimax_m3/prefill_policy.py's shape: a launch config chosen for a
# kernel another file defines, no triton import.
POLICY = """\
from typing import NamedTuple


class Launch(NamedTuple):
    num_warps: int
    num_stages: int


def pick(fp8):
    return Launch(block=64, num_warps=4 if fp8 else 8, num_stages=1)
"""


@pytest.mark.parametrize(
    "text, launch",
    [
        (POLICY, True),
        ("k[grid](x, num_stages=2)\n", True),
        # The knobs the T3 and T8 bodies name besides those two, alone.
        ("k[grid](a, waves_per_eu=2, kpack=2, num_ctas=1)\n", True),
        ("k[grid](a, matrix_instr_nonkdim=16)\n", True),
        # A name, an annotation, a string or a **mapping is no call keyword.
        ("num_warps = 4\nnum_stages: int = 1\n", False),
        ("s = 'f(num_warps=4)'\n", False),
        ("f(**{'num_warps': 4})\n", False),
        ("f(warps=4)\n", False),
    ],
)
def test_a_file_passing_a_launch_knob_carries_the_triton_launch_families(
    tmp_path, text, launch
):
    """T3, T6 and T8 for a product file passing a call a launch knob the T3 or T8 body
    names (`ast`'s call keywords), triton imported or not; T1, a kernel body's mask,
    only for a file importing triton."""
    path = "atom/model_ops/minimax_m3/prefill_policy.py"
    got = facts_of(tmp_path, {path: "a = 1\n"}, {path: text})["families"]
    for fam in TRITON[1:]:
        assert (fam in got) is launch, fam
    assert "triton-mask-bounds" not in got


@pytest.mark.parametrize(
    "text, want",
    [
        ("import aiter\n", {"aiter"}),
        ("from aiter import dtypes\nx = dtypes.fp8\n", {"aiter"}),
        ("import torch.cuda as tc\ng = tc.CUDAGraph()\n", {"torch"}),
        ("import triton.language as tl\n", {"triton"}),
        ("import os, triton\n", {"os", "triton"}),
        ("def f():\n    import triton\n", {"triton"}),
        # A relative import names the file's own package, no top-level one.
        ("from .region_graph import eager_region\n", set()),
        ("from . import triton\n", set()),
        # A string is no import, and what `ast` cannot name is none either.
        ('s = "import triton"\n', set()),
        ("import importlib\nt = importlib.import_module('triton')\n", {"importlib"}),
        ("cuda = __import__('torch.cuda')\n", set()),
        ("f(num_warps=4, other=1)\n", {"num_warps="}),
        ("import triton\nk[g](num_stages=2)\n", {"triton", "num_stages="}),
    ],
)
def test_content_facts_are_the_imported_top_level_packages(text, want):
    """A product Python file's content facts: the top-level package of each absolute
    import `ast` finds in its head blob, and `<knob>=` for a launch knob a call passes;
    nothing read from a name, a chain or a string."""
    got = triage.content_facts({"atom/utils/m.py": {}}, lambda p: text.encode())
    assert got == {"atom/utils/m.py": frozenset(want)}


def test_content_facts_of_no_regular_file_and_of_no_tree():
    """Product files only; no regular file at head imports nothing, a file that is not
    Python none; with no tree, a product Python file is unparsed."""
    files = {
        "atom/m.py": {},
        "atom/k/kernels/x.cu": {},
        "atom/tests/test_m.py": {},
        "docs/x.md": {},
    }
    assert triage.content_facts(files, lambda p: None) == {
        "atom/m.py": frozenset(),
        "atom/k/kernels/x.cu": frozenset(),
    }
    assert triage.content_facts(files, None)["atom/m.py"] is None


# The families whose defect no exact fact names (every list of
# API names had a gap): asked of every product file, or of atom/'s where the rule is
# about an ATOM-only symbol (BY_PATH, Family.why).
EVERY_PRODUCT = (
    "fp8-quant",
    "cudagraph-capture",
    "aiter-dep",
    "stream-sync",
    "blocking-queue",
    "production-kernel-belongs-in-aiter",
    "dispatch-and-state",
    "env-var-registry",
)
BY_PATH = ("scheduledbatch-mutation",)


@pytest.mark.parametrize(
    "path, text, atom_rows, product",
    [
        ("atom/utils/x.py", "x = 1\n", True, True),
        ("scripts/x.py", "import aiter\n", False, True),
        ("atomrl/atomrl/lumen/kernels/k.py", "x = 1\n", False, True),
        ("atom/m.cu", "x\n", True, True),
        ("atom/tests/test_x.py", "import aiter\n", False, False),
    ],
)
def test_families_no_fact_names_are_asked_of_product_code_by_path(
    tmp_path, path, text, atom_rows, product
):
    """fp8, CUDA graph, aiter, stream, queue, kernel, dispatch-and-state and env rows of
    every product file, whatever it imports (atomrl/ too), the env-registry row among
    them; the batch row of atom/'s only."""
    got = facts_of(tmp_path, {path: "a = 1\n"}, {path: text})["families"]
    assert {f: f in got for f in BY_PATH} == {f: atom_rows for f in BY_PATH}
    assert {f: f in got for f in EVERY_PRODUCT} == {f: product for f in EVERY_PRODUCT}


def test_a_family_asked_of_part_of_product_code_names_the_atom_only_symbol():
    """A family asked of product code but narrowed to an area (or
    `unless` one) says why (Family.why), and nothing else carries a `why`; every rule's
    "Derived by" sentence is FAMILIES' own (derived_for), with that reason."""
    for f in triage.FAMILIES:
        narrower = f.area is not None or bool(f.unless)
        assert bool(f.why) is (f.types == triage.PRODUCT and narrower), f
        if f.why:
            for rule in f.rules.split():
                assert f.why in triage.derived_for(rule)
    assert triage.derived_for("H1").startswith("Derived by `scheduledbatch-mutation`")
    assert triage.derived_for("NO-SUCH-RULE") == ""


def facts_of(tmp_path, base, head):
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    return json.loads((work / "rules.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "path, line, b7",
    [
        ("atom/models/m.py", "x = 1", True),
        ("atom/model_ops/l.py", "self.a = ColumnParallelLinear(h, o, prefix=p)", True),
        ("atom/models/tests/test_m.py", "self.a = ColumnParallelLinear(h, o)", False),
        ("atom/config.py", "self.a = ColumnParallelLinear(h, o)", False),
    ],
)
def test_b7_is_derived_from_the_path_alone(tmp_path, path, line, b7):
    """B7 asks the reviewer about every parallel-linear constructor in model
    construction code (atom/models/, atom/model_ops/, not a test); what the added
    lines say does not decide it."""
    facts = facts_of(tmp_path, {path: "a\n"}, {path: line + "\n"})
    assert ("B7" in facts["rules"]) is b7


@pytest.mark.parametrize(
    "path", ["tests/test_m.py", "atom/models/m.py", "CMakeLists.txt"]
)
def test_every_review_md_check_is_asked_of_a_pr_with_code(tmp_path, path):
    """REVIEW.md's K1 to K13 for a tests-only PR as for a product one: K4 (a test its
    suite skips, order-dependent, setting private state) and K13 (a test in the wrong
    suite) are about tests, and K11 (the code is wrong) and K12 (a lint check silenced)
    about any code."""
    facts = facts_of(tmp_path, {path: "a\n"}, {path: "b\n"})
    assert {f"K{i}" for i in range(1, 14)} <= set(facts["rules"])
    assert "review-md" in facts["families"]


@pytest.mark.parametrize(
    "path, line, j1",
    [
        ("atom/config.py", "x = 1", True),
        ("atom/plugin/vllm/x.py", 'os.environ["X"] = "1"', False),
        ("atom/process_env.py", 'os.environ["X"] = "1"', False),
        ("tests/test_x.py", 'os.environ["X"] = "1"', False),
        ("atom/ops/test_k.py", 'os.environ["X"] = "1"', False),
        ("scripts/x.py", 'os.environ["X"] = "1"', False),
    ],
)
def test_j1_is_derived_from_the_path_alone(tmp_path, path, line, j1):
    """J1 asks the reviewer about every product file under atom/ but process_env.py
    and atom/plugin/; no reading of the added lines decides it."""
    facts = facts_of(tmp_path, {path: "a\n"}, {path: line + "\n"})
    assert ("J1" in facts["rules"]) is j1


@pytest.mark.parametrize(
    "base, head",
    [
        ("x = cast(y, fp8)\nz = 1\n", "z = 1\nx = cast(y, fp8)\n"),  # a line moved
        ("z = 1\n", "z = 2\n"),  # no fp8 token at all
        (
            '"""os.getenv("MONO_X")"""\n',
            'x = getenv("MONO_X")\n',
        ),  # docstring / bare call
    ],
)
def test_no_files_text_decides_a_family(tmp_path, base, head):
    """The families are the path's and its imports': what a file's lines say -- a token
    moved, absent, in a docstring, or reached through another name -- derives nothing
    more or less (neither a moved `.item()` nor a renamed file's old text changes
    the families)."""
    paths = ("atom/model_engine/model_runner.py", "atom/model_engine/scheduler.py")
    got = facts_of(tmp_path, {p: base for p in paths}, {p: head for p in paths})
    want = {"dispatch-and-state", "cpu-gpu-sync", "atom-env-var-outside-registry"}
    assert want <= set(got["families"])
    no_imports = {p: frozenset() for p in paths}
    files = {p: {"added": 1, "status": "M"} for p in paths}
    assert got["families"] == [n for n, _ in triage.derive(files, no_imports)]


def test_derive_emits_the_table_rows_in_order():
    """derive looks every family up in FAMILIES, nothing else."""
    every = families_of(
        "atom/config.py",
        "atom/model_ops/attentions/x.py",
        "atom/plugin/vllm/x.py",
        "atom/kv_transfer/offload/x.py",
        "atom/mesh/src/x.rs",
        "atom/entrypoints/openai/x.py",
        "atom/mono/x.py",
        "atom/model_engine/model_runner.py",
        "atom/model_engine/state_pool.py",
        "atom/utils/envs.py",
        "atom/models/a.py",
        "atom/models/b.py",
        "atom/models/c.py",
        "run.sh",
        "docs/x.md",
    )
    names = [f.name for f in triage.FAMILIES]
    assert every == names, set(names) - set(every)


def test_every_family_names_a_real_area():
    """A row keyed on an area kind() never gives fires on nothing."""
    areas = {name for name, _ in triage._atom_triage.AREAS}
    areas |= {name for name, _ in triage._atom_triage.NAME_AREAS}
    for f in (triage.TEXT_ONLY,) + triage.FAMILIES:
        assert f.area is None or f.area in areas, f
        assert f.unless <= areas, f


@pytest.mark.parametrize(
    "paths, hk2",
    [
        (("atom/x.py", "tests/test_x.py", "docs/x.md"), True),
        (("atom/a/x.py", "atom/b/y.py", "atom/c/z.py"), False),
        (("atom/x.py", "setup.py", "pyproject.toml"), True),
        (("atom/x.py", "tests/a.py", "tests/b.py"), False),
    ],
)
def test_scattered_diff_counts_top_level_directories(paths, hk2):
    """HK2 for three or more top-level directories (kind()'s `top`), a top-level file
    counting as its own."""
    assert ("scattered-diff" in families_of(*paths)) is hk2


@pytest.mark.parametrize(
    "paths, n4",
    [
        (("atom/models/a.py", "atom/models/b.py", "atom/models/c.py"), True),
        (("atom/models/a.py", "atom/models/b.py", "atom/model_ops/c.py"), False),
    ],
)
def test_n4_counts_model_files(paths, n4):
    assert ("repeated-per-model-change" in families_of(*paths)) is n4


def test_both_tiers_are_asked_when_both_are_in_the_diff():
    got = families_of("atom/config.py", "atom/model_ops/moe.py")
    assert "tier1-every-request" in got and "tier2-shared-op" in got
    assert "tier2-shared-op" not in families_of("atom/config.py")


def test_every_rule_id_has_one_record_and_expands_under_its_heading():
    """Every id has one record, and is carried by a family; an expansion is the records' text, each under its category's heading."""
    ids = [r["id"] for r in triage._rules_data.RULES]
    assert len(ids) == len(set(ids))
    keys = {c["key"] for c in triage._rules_data.CATEGORIES}
    assert {r["category"] for r in triage._rules_data.RULES} <= keys
    text, emitted, missing = triage.expand_rules(["J1", "HK2", "K1"])
    assert emitted == ["K1", "J1", "HK2"] and missing == []
    assert text.startswith("### K — ") and "\n### J — " in text
    assert "| Check | Trigger | Flag |\n|---|---|---|\n| HK2 " in text
    assert set(ids) == set(triage.ALL_RULES.split())


@pytest.mark.parametrize(
    "data",
    [
        None,  # no scope.json
        b"\xff\xfe not utf-8",
        b"{not json",
        b"[]",
        json.dumps({"root": "/r", "head": "h"}).encode(),  # no files
        json.dumps({"files": {"a.py": 3}, "root": "/r", "head": "h"}).encode(),
    ],
    ids=[
        "missing",
        "not-utf8",
        "not-json",
        "not-an-object",
        "no-files",
        "a-file-no-record",
    ],
)
def test_a_scope_json_this_cannot_read_falls_back_to_every_rule(tmp_path, data):
    """A scope.json that is missing, no UTF-8 JSON or not of the shape
    _scope.record writes (read_scope) is the full rule set, exit 0."""
    scope = tmp_path / "scope.json"
    if data is not None:
        scope.write_bytes(data)
    facts = tmp_path / "rules.json"
    argv = [
        sys.executable,
        str(HERE / "triage.py"),
        "rules",
        str(facts),
        str(scope),
    ]
    got = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert got.returncode == 0, got.stderr
    assert "DERIVATION FAILED" in got.stderr
    kept = json.loads(facts.read_text(encoding="utf-8"))
    assert kept["rules"] == sorted(triage.ALL_RULES.split())


@pytest.mark.parametrize("drop", [None, "head", "review-depth"])
def test_a_scope_json_missing_one_field_alone_falls_back_to_every_rule(tmp_path, drop):
    """A real scope.json with one field gone, and nothing else wrong -- its
    `head` (which may be null, but must be there) or a file's review-depth -- is the
    full rule set; the same record whole is derived."""
    work = scoped_pr.scoped(tmp_path / "pr", {"atom/m.py": "x = 2\n"})
    scope = work / "scope.json"
    kept = json.loads(scope.read_text(encoding="utf-8"))
    if drop == "head":
        del kept["head"]
    elif drop:
        for change in kept["files"].values():
            del change[drop]
    scope.write_text(json.dumps(kept), encoding="utf-8")
    facts = work / "rules.json"
    argv = [
        sys.executable,
        str(HERE / "triage.py"),
        "rules",
        str(facts),
        str(scope),
    ]
    got = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert got.returncode == 0, got.stderr
    assert ("DERIVATION FAILED" in got.stderr) == bool(drop), got.stderr
    derived = json.loads(facts.read_text(encoding="utf-8"))["rules"]
    assert (derived == sorted(triage.ALL_RULES.split())) == bool(drop)


@pytest.mark.parametrize("bug", [KeyError, ValueError])
def test_a_bug_in_the_deriver_fails_the_run(tmp_path, monkeypatch, bug):
    """An exception the code raises on a scope.json it read whole is its
    own bug: the run fails, never a quiet fall back to every rule."""
    work = scoped_pr.scoped(tmp_path / "pr", {"atom/m.py": "x = 2\n"})

    def broken(*_args):
        raise bug("a bug")

    monkeypatch.setattr(triage, "derive", broken)
    with pytest.raises(bug):
        triage.main(["rules", str(work / "x.json"), str(work / "scope.json")])


@pytest.mark.parametrize("limit", [RecursionError, MemoryError])
def test_a_blob_past_the_parsers_limits_did_not_parse(monkeypatch, limit):
    """A blob ast.parse gives up on (RecursionError,
    MemoryError: how deep a CPython nests is its own, 3.14 parses what 3.11 refuses) is
    a blob that did not parse: _parsed is None, and content_facts None for it."""

    def gives_up(*_args, **_kwargs):
        raise limit("too deep")

    monkeypatch.setattr(triage.ast, "parse", gives_up)
    assert triage._parsed(b"x = 1\n") is None
    facts = triage.content_facts(
        {"atom/model_ops/deep_gen.py": {}}, lambda _path: b"x = 1\n"
    )
    assert facts == {"atom/model_ops/deep_gen.py": None}


def test_a_file_that_does_not_parse_is_deep(tmp_path):
    """A head blob that does not parse, on every Python: the PR is Deep
    for it, never a crash (its imports: test_a_module_the_pr_adds_resolves_...)."""
    broken = "import atom.x\ndef (:\n"
    work = scoped_pr.scoped(tmp_path / "pr", {"atom/model_ops/deep_gen.py": broken})
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert facts["depth"] == "Deep"
    assert "unparsed Python: atom/model_ops/deep_gen.py" in facts["depth_why"]


@pytest.mark.parametrize(
    "link, target, line, unresolved",
    [
        ("atom/lnk.py", "real.py", "import atom.lnk", False),
        ("atom/lnk.py", "real.py", "from atom import lnk", False),
        ("atom/lnk.py", "real.py", "from atom.lnk import g", False),
        ("atom/lnk.py", "real.py", "from atom.lnk import h", True),
        ("atom/pkg", "realpkg", "import atom.pkg.mod", False),
        ("atom/pkg", "./realpkg/", "from atom.pkg import mod", False),
        ("atom/pkg", "../atom/realpkg", "from atom.pkg.mod import x", False),
        ("atom/lnk.py", "nowhere.py", "import atom.lnk", True),
        ("atom/lnk.py", "lnk.py", "import atom.lnk", True),
        ("atom/lnk.py", "../../real.py", "import atom.lnk", True),
        ("atom/lnk.py", "/etc/hostname", "import atom.lnk", True),
        ("atom/lnk.py", "real.py/", "import atom.lnk", True),
        ("atom/lnk.py", "real.py/.", "import atom.lnk", True),
        ("atom/lnk.py", "real.py/../real.py", "import atom.lnk", True),
        ("atom/lnk", "", "from atom.lnk import real", True),
    ],
)
def test_an_import_through_a_link_resolves_where_the_link_leads(
    tmp_path, link, target, line, unresolved
):
    """A module or package the tree holds as a symbolic link is where Python's import
    finds it: the link followed from its directory (a module's names read there), and
    one to nothing, to itself, or out of the tree is no module the tree holds."""
    root = tmp_path / "repo"
    scoped_pr.git(tmp_path, "init", "-q", str(root))
    files = {
        "atom/__init__.py": "",
        "atom/real.py": "def g():\n    pass\n",
        "atom/realpkg/__init__.py": "",
        "atom/realpkg/mod.py": "x = 1\n",
    }
    base = scoped_pr.commit(root, files, "base")
    scoped_pr.write_tree(root, {**files, "atom/new.py": line + "\n"})
    scoped_pr.git(root, "add", "-A")
    made = subprocess.run(
        ["git", "-C", str(root), "hash-object", "-w", "--stdin"],
        input=target.encode(),
        capture_output=True,
        check=True,
    )
    oid = made.stdout.decode().strip()
    scoped_pr.git(
        root,
        "update-index",
        "--add",
        "--cacheinfo",
        f"{_scope._panel.SYMLINK},{oid},{link}",
    )
    scoped_pr.git(root, "commit", "-q", "-m", "head")
    head = scoped_pr.git(root, "rev-parse", "HEAD").decode().strip()
    tree = scoped_pr.git(root, "rev-parse", "HEAD^{tree}").decode().strip()
    change = {"status": "A", "additions": 1, "deletions": 0, "from": None}
    scope = {
        "root": str(root),
        "head": head,
        "merge_base": base,
        "files": {"atom/new.py": change},
    }
    symbols = triage.render_symbols(scope, {"merged_tree": tree})
    assert ("UNRESOLVED" in symbols) == unresolved, symbols


def test_a_module_in_a_submodule_is_not_checked_never_unresolved(tmp_path):
    """A gitlink (`commit` in the tree) holds another repository's tree.
    An import of a module in it, or of it, is not checked; a gitlink among the PR's
    files is `a submodule`; none is UNRESOLVED-IMPORT."""
    root = tmp_path / "repo"
    scoped_pr.git(tmp_path, "init", "-q", str(root))
    base = scoped_pr.commit(root, {"atom/a.py": "a = 1\n"}, "base")
    head_text = "import atom.sub.x\nfrom atom import sub\nfrom atom.sub.y import z\n"
    scoped_pr.write_tree(root, {"atom/a.py": head_text})
    scoped_pr.git(root, "add", "-A")
    for link in ("atom/sub", "atom/sub2.py"):
        scoped_pr.git(
            root, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},{link}"
        )
    scoped_pr.git(root, "commit", "-q", "-m", "head")
    head = scoped_pr.git(root, "rev-parse", "HEAD").decode().strip()
    tree = scoped_pr.git(root, "rev-parse", "HEAD^{tree}").decode().strip()
    change = {"status": "A", "additions": 1, "deletions": 0, "from": None}
    scope = {
        "root": str(root),
        "head": head,
        "merge_base": base,
        "files": {
            "atom/a.py": dict(change, status="M"),
            "atom/sub": change,
            "atom/sub2.py": change,
        },
    }
    symbols = triage.render_symbols(scope, {"merged_tree": tree})
    assert "UNRESOLVED-IMPORT" not in symbols
    assert "`import atom.sub.x`: in the submodule atom/sub" in symbols
    assert "`from atom import sub`: in the submodule atom/sub" in symbols
    assert "`from atom.sub.y import z`: in the submodule atom/sub" in symbols
    assert "  not checked: atom/sub2.py: a submodule" in symbols
