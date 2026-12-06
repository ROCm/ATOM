# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""triage.py's inputs are git's, never pr.diff, and what it says about a PR's imports
and comments is what `ast` and `tokenize` decide, on the hostile fixture
(testdata/scoped_pr.py --hostile: a space, a non-ASCII name, a directory that became a
file, a rename, a deletion and a symbolic link)."""

import json
import os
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

# Run before triage.py by every python3 that has it on its path: CPython's audit hook
# (PEP 578) logs each file opened and each command started, as JSON lines, to the file
# TRIAGE_AUDIT names.
AUDIT = r"""
import json, os, sys
_fd = os.open(os.environ["TRIAGE_AUDIT"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
def _hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        row = {"open": os.path.abspath(os.fsdecode(args[0]))}
    elif event == "subprocess.Popen":
        row = {"exec": [os.fsdecode(a) for a in args[1]]}
    else:
        return
    row["argv"] = sys.argv
    os.write(_fd, (json.dumps(row) + "\n").encode())
sys.addaudithook(_hook)
"""
# What fetch.sh's triage step leaves (_fetch_lib.sh triage_artifacts).
ARTIFACTS = ("rules.txt", "rules.json", "rules_expanded.txt", "symbols.txt")


@pytest.fixture
def hostile(tmp_path):
    """(WORK, the fetch step) of the hostile PR, applies.json written by applies_check."""
    work = scoped_pr.scoped_trees(
        tmp_path / "pr", scoped_pr.HOSTILE_BASE, scoped_pr.HOSTILE_HEAD
    )
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(AUDIT, encoding="utf-8")
    step = (
        "set -euo pipefail\n"
        f"WORK={work}\nPROJECT_ROOT={tmp_path / 'pr' / 'repo'}\nSKILLS_ROOT={HERE.parent}\n"
        f"BASE_SHA={meta['baseRefOid']}\nHEAD_SHA={meta['headRefOid']}\nPR_TITLE=t\n"
        f". {HERE / '_fetch_lib.sh'}\napplies_check > /dev/null\ntriage_artifacts > /dev/null\n"
    )

    def run(log):
        env = dict(os.environ, PYTHONPATH=str(hook), TRIAGE_AUDIT=str(log))
        subprocess.run(["bash", "-c", step], env=env, check=True, capture_output=True)
        return {name: (work / name).read_bytes() for name in ARTIFACTS}

    return work, run


def test_triage_never_reads_pr_diff(hostile, tmp_path):
    """Every artifact of fetch.sh's triage step is the same byte for byte with pr.diff
    as git made it, unreadable (mode 000) and replaced by garbage; no triage.py process
    opens it or names it in its argv or in a command it runs."""
    work, run = hostile
    diff = work / "pr.diff"
    first = run(tmp_path / "audit1")
    diff.chmod(0o000)
    unreadable = run(tmp_path / "audit2")
    diff.chmod(0o600)
    diff.write_bytes(b"diff --git a/atom/x.py b/atom/x.py\n+import nothing_real\n")
    garbage = run(tmp_path / "audit3")
    assert first == unreadable == garbage
    rows = [
        json.loads(r)
        for n in (1, 2, 3)
        for r in (tmp_path / f"audit{n}").read_text().splitlines()
    ]
    triage_rows = [r for r in rows if any(a.endswith("triage.py") for a in r["argv"])]
    assert {r["argv"][1] for r in triage_rows} == {"rules", "expand", "symbols"}
    named = [
        r
        for r in triage_rows
        if r.get("open") == str(diff)
        or any(str(diff) in a for a in r["argv"] + r.get("exec", []))
    ]
    assert named == []


def test_the_hostile_pr_is_read_whole(hostile, tmp_path):
    """What the closing test compares is not empty: every file is tiered, the new comment
    derives N6, and the import of a module that exists nowhere is reported."""
    work, run = hostile
    out = run(tmp_path / "audit")
    facts = json.loads(out["rules.json"])
    assert set(facts["tiers"]) == {
        "x",
        "x/y",
        "old.py",
        "r2.py",
        "atom/fast path.py",
        "atom/café.py",
        "link.py",
        ".gitattributes",
    }
    assert "N6" in facts["rules"] and "self-described-workaround" in facts["families"]
    symbols = out["symbols.txt"].decode()
    assert (
        "UNRESOLVED-IMPORT: module 'atom.does_not_exist' is not in the merged tree"
        in symbols
    )
    assert "added by atom/fast path.py: import atom.does_not_exist" in symbols
    assert "checked 1 first-party import(s) the PR adds, in 3 Python file(s)" in symbols
    # The link is git's, never a Python file to read: a file holding its target.
    kept = json.loads((work / "scope.json").read_text(encoding="utf-8"))
    assert _scope.entry(kept["root"], kept["head"], "link.py")[0] == _scope.SYMLINK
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


@pytest.mark.parametrize(
    "base, head, n6",
    [
        ("x = 1\n", "x = 1  # a workaround for now\n", True),
        ("x = 1  # temporary\n", "y = 2\nx = 1  # temporary\n", False),  # not new
        ("x = 1\n", 'x = "# hack in a string, no comment"\n', False),
        ("x = 1\n", "x = 1\n# TEMPORARY until the fix lands\n", True),
    ],
)
@pytest.mark.parametrize(
    "path, scanned", [("atom/m.py", True), (".claude/skills/x/m.py", False)]
)
def test_n6_is_a_new_comment_in_python(tmp_path, base, head, n6, path, scanned):
    """A comment tokenize reads, new at head, outside this skill's own source."""
    work = scoped_pr.scoped_trees(tmp_path, {path: base}, {path: head})
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert ("N6" in facts["rules"]) is (n6 and scanned)


def test_n6_reads_no_prose(tmp_path):
    """A doc or the skill's own prose saying "workaround" is no comment in code."""
    files = {"docs/x.md": "# a workaround for now\n", "atom/m.py": "x = 2\n"}
    work = scoped_pr.scoped_trees(tmp_path, {p: "a\n" for p in files}, files)
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    assert "N6" not in facts["rules"]


def test_expand_reads_the_rules_rules_json_names(tmp_path):
    facts = tmp_path / "rules.json"
    facts.write_text(json.dumps({"rules": ["K1", "J1"]}), encoding="utf-8")
    argv = [
        sys.executable,
        str(HERE / "triage.py"),
        "expand",
        str(facts),
        str(HERE / "rules.md"),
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


@pytest.mark.parametrize(
    "path, fires",
    [
        ("atom/model_ops/k.py", True),
        ("tests/test_k.py", False),
        ("atom/ops/tests/test_k.py", False),
        ("atom/ops/test_k.py", False),
        ("atom/configs/k.py", False),
    ],
)
def test_a_launch_knob_in_a_test_is_no_hardcoded_knob(path, fires):
    """T8's test exemption is _atom_triage's test kind, wherever the test lives."""
    files = {path: {"add": ["    num_warps = 4"]}}
    assert triage.hardcoded_launch_knob(files) is fires
