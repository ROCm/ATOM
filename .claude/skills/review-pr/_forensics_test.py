# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 1's forensics (maincallers, staletext, provenance) on the shapes a review of
ATOM#4238 found them wrong on, and the siblings each root cause also produced.

Small git repos are built under pytest's tmp_path; nothing reads the reviewer's
checkout or the network. selftest.sh drives the same modules end to end on
testdata/merged_tree_fixture.sh; these pin single behaviours.

Usage: python3 -m pytest .claude/skills/review-pr/_forensics_test.py
"""

import ast
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _binding as bd
import _diff as df
import _env_claims as ec
import _merged_tree as mt
import _must_run as mr
import _provenance as pv
import _py_source as ps
import _required_modules as rm
import _rust_calls as rc
import _stale_text as st
import triage

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]


def _git(root, *args, env=None):
    out = subprocess.run(
        [*GIT, "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return out.stdout.strip()


def _commit(root, files, msg="c"):
    """Write `files` (path -> text, None deletes) and commit; the new sha."""
    for path, text in files.items():
        p = root / path
        if text is None:
            _git(root, "rm", "-q", path)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        _git(root, "add", path)
    _git(root, "commit", "-q", "-m", msg)
    return _git(root, "rev-parse", "HEAD")


def _repo(tmp_path, files):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    return root, _commit(root, files, "A")


def _github_diff(root, a, b):
    return _git(root, "diff", "-U3", "--inter-hunk-context=0", "-M", a, b) + "\n"


class FakeReader:
    """A Reader with no tree: every Python line is code, nothing is bound."""

    root = head = mbase = None
    unparsed = frozenset()

    def py_spans(self, path, rev=None):
        return {}

    def text(self, path, rev=None):
        return ""

    def flags(self, path, rev=None):
        return {}


# 1. One diff parser ----------------------------------------------------------------
DELETED = """\
diff --git a/atom/gone.py b/atom/gone.py
deleted file mode 100644
index 1111111..0000000
--- a/atom/gone.py
+++ /dev/null
@@ -1,3 +0,0 @@
-import argparse
--- a comment line starting with two dashes
-def gone_helper(x):
"""
HEADERS_AS_CONTENT = """\
diff --git a/src/a.c b/src/a.c
--- a/src/a.c
+++ b/src/a.c
@@ -1,2 +1,2 @@
--- x;
+++x;
 y;
\\ No newline at end of file
diff --git "a/docs/with space \\303\\251.md" "b/docs/with space \\303\\251.md"
--- "a/docs/with space \\303\\251.md"
+++ "b/docs/with space \\303\\251.md"
@@ -1 +1 @@
-old
+new
diff --git a/atom/old_name.py b/atom/new_name.py
similarity index 90%
rename from atom/old_name.py
rename to atom/new_name.py
--- a/atom/old_name.py
+++ b/atom/new_name.py
@@ -4,2 +4,2 @@ def f():
-    if ATOM_X:
+    if ATOM_Y:
     return 1
diff --git a/img.png b/img.png
index 1111111..2222222 100644
Binary files a/img.png and b/img.png differ
"""


def test_a_deleted_file_keeps_every_removed_line_in_order():
    fd = df.parse_diff(DELETED)["atom/gone.py"]
    assert fd.status == "deleted"
    assert [(ln.old, ln.kind, ln.text) for ln in fd.lines] == [
        (1, "-", "import argparse"),
        (2, "-", "-- a comment line starting with two dashes"),
        (3, "-", "def gone_helper(x):"),
    ]
    # A deleted file has no head tree: a finding cites the line it had.
    toks = st.stale_tokens(df.parse_diff(DELETED), FakeReader())
    assert toks.get("gone_helper") == ("removed", "atom/gone.py", 3)


def test_header_shaped_content_quoted_paths_renames_and_binaries():
    files = df.parse_diff(HEADERS_AS_CONTENT)
    c = files["src/a.c"]
    assert [(ln.kind, ln.text) for ln in c.lines] == [
        ("-", "-- x;"),
        ("+", "++x;"),
        (" ", "y;"),
        ("\\", "\\ No newline at end of file"),
    ]
    assert "docs/with space é.md" in files
    moved = files["atom/new_name.py"]
    assert (moved.status, moved.old_path) == ("renamed", "atom/old_name.py")
    assert [(ln.old, ln.new, ln.kind) for ln in moved.lines] == [
        (4, 4, "-"),
        (5, 4, "+"),
        (5, 5, " "),
    ]
    assert files["img.png"].binary and not files["img.png"].hunks
    assert pv.diff_stats(HEADERS_AS_CONTENT) == (4, 3, 3)


def test_a_renamed_file_s_removed_lines_are_read_under_its_old_path():
    fd = df.parse_diff(HEADERS_AS_CONTENT)["atom/new_name.py"]
    sides = st._changed_side(fd, FakeReader())
    assert [(p, n) for p, n, *_ in sides] == [
        ("atom/new_name.py", 4),
        ("atom/old_name.py", 4),
    ]


# 2. An envs.py entry's old comment block, in diff order ---------------------------
ENV_EDIT = """\
diff --git a/atom/utils/envs.py b/atom/utils/envs.py
--- a/atom/utils/envs.py
+++ b/atom/utils/envs.py
@@ -1,5 +1,5 @@
 environment_variables = {
-    # Rows per step; PAGE path only.
-    # Caps at max_num_batched_tokens.
-    "ATOM_CAP": lambda: int(os.getenv("ATOM_CAP", "8")),
+    # Rows per step on every path.
+    # Caps at prefill_budget.
+    "ATOM_CAP": lambda: int(os.getenv("ATOM_CAP", "16")),
 }
"""


def test_an_entry_s_removed_comment_block_is_its_old_definition():
    edit = ec.env_def_edits(df.parse_diff(ENV_EDIT))["ATOM_CAP"]
    assert edit["old"].startswith("    # Rows per step; PAGE path only.")
    assert "max_num_batched_tokens" in edit["old"]
    row = "| ATOM_CAP | 8 | Rows per step, caps at max_num_batched_tokens. |"
    assert ec.stale_claim("ATOM_CAP", "changed", row, True, edit) == "replaced"
    row = "| ATOM_CAP | 8 | Rows per step; PAGE path only. |"
    assert ec.stale_claim("ATOM_CAP", "changed", row, True, edit) == "widened"


# 3. Whether a call binds ----------------------------------------------------------
def _sig(src):
    return mt.py_sigs(src, "atom/k.py", mt.Scan(None, None))["f"][0]


def test_a_signature_narrows_iff_some_call_binds_before_and_not_after():
    narrowed = [
        ("def f(a, b): pass", "def f(a, *, b): pass"),
        ("def f(a, b=1): pass", "def f(a, **kw): pass"),
        ("def f(a, b=1): pass", "def f(a, *, b=1): pass"),
        # f(1, 2) leaves the new keyword-only b unset: parameter counts missed it.
        ("def f(a, b): pass", "def f(a, *args, b): pass"),
        ("def f(a, b): pass", "def f(b, a): pass"),
        ("def f(a, b): pass", "def f(a, b, /): pass"),
        ("def f(a, **kw): pass", "def f(a): pass"),
        ("def f(a, *args): pass", "def f(a, b=1): pass"),
    ]
    for old, new in narrowed:
        assert mt.narrows(_sig(old), _sig(new)), new
    kept = [
        ("def f(a): pass", "def f(a, b=1): pass"),
        ("def f(a, b): pass", "def f(a, b, *, c=None): pass"),
        ("def f(a, b, **kw): pass", "def f(a, b, **kw): pass"),
        ("def f(a, b, /): pass", "def f(a, b): pass"),
        ("def f(a, *, b): pass", "def f(a, b): pass"),
    ]
    for old, new in kept:
        assert not mt.narrows(_sig(old), _sig(new)), new


def _shape(text):
    return bd.call_shape(ast.parse(text).body[0].value)[0]


def test_a_call_binds_as_inspect_signature_bind_decides():
    sig = _sig("def f(a, /, b, *, c=1): pass")
    assert bd.bind_problem(_shape("f(1, 2)"), sig) is None
    assert "positional-only" in bd.bind_problem(_shape("f(a=1, b=2)"), sig)
    twice = bd.bind_problem(_shape("f(1, 2, b=3)"), sig)
    assert "both by position and by name" in twice
    assert "does not take" in bd.bind_problem(_shape("f(1, 2, d=3)"), sig)
    assert bd.bind_problem(_shape("f(*xs)"), sig) is None
    assert bd.bind_problem(_shape("f(1, **kw)"), sig) is None
    assert "required b" in bd.bind_problem(_shape("f(1, **kw)"), sig, {"c"})


def test_a_main_caller_of_a_parameter_made_keyword_only_is_found(tmp_path):
    root, a = _repo(tmp_path, {"atom/k.py": "def kwfn(a, b):\n    return a\n"})
    use = "from atom.k import kwfn\n\nkwfn(1, 2)\nkwfn(1, 2, 3)\n"
    b = _commit(root, {"atom/use.py": use}, "B: main adds a caller")
    _git(root, "checkout", "-q", "-b", "pr", a)
    c = _commit(root, {"atom/k.py": "def kwfn(a, *, b):\n    return a\n"}, "C")
    diff = _github_diff(root, a, c)
    _, rows, partial = mt.main_callers(diff, str(root), b, c, a)
    callers = [t for k, t in rows if k == "MAIN-CALLER"]
    assert not partial
    # kwfn(1, 2, 3) never bound: not this PR's break.
    assert len(callers) == 1
    assert callers[0].startswith("atom/use.py:3 passes 2 positional argument(s)")


# 4. Every git call on git's own defaults -------------------------------------------
def _two_hunks(tmp_path):
    lines = [f"line {i}" for i in range(1, 21)]
    root, a = _repo(tmp_path, {"a.txt": "\n".join(lines) + "\n"})
    lines[4], lines[14] = "changed 5", "changed 15"
    c = _commit(root, {"a.txt": "\n".join(lines) + "\n"}, "C")
    return root, a, c


HOSTILE = (
    ("diff.context", "6"),
    ("diff.interHunkContext", "10"),
    ("diff.noprefix", "true"),
    ("diff.mnemonicPrefix", "true"),
    ("grep.lineNumber", "true"),
    ("grep.column", "true"),
    ("grep.patternType", "perl"),
)


def test_a_runner_s_git_config_changes_no_forensic_output(tmp_path, monkeypatch):
    root, a, c = _two_hunks(tmp_path)
    diff = _github_diff(root, a, c)
    assert diff.count("\n@@ ") == 2
    clean = (pv.scope_of(diff, str(root), a, c), mt.tree_defs(str(root), c))
    user = tmp_path / "user.gitconfig"
    user.write_text("[diff]\n\tcontext = 9\n[grep]\n\tlineNumber = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(user))
    monkeypatch.setenv("GIT_DIFF_OPTS", "--unified=7")
    for key, value in HOSTILE:
        _git(root, "config", key, value)
    mt._TREE_DEFS.clear()
    hostile = (pv.scope_of(diff, str(root), a, c), mt.tree_defs(str(root), c))
    assert hostile == clean
    assert clean[0][0] == "full"


# 5. The PR's base is what GitHub diffs it against ---------------------------------
def _merged_pr(tmp_path):
    """A -> B -> M (merges C, first parent B) -> E on main; the PR is A -> C."""
    files = {"atom/x.py": "def xfn(a, b):\n    return a\n", "atom/y.py": "y = 1\n"}
    root, a = _repo(tmp_path, files)
    _git(root, "checkout", "-q", "-b", "pr")
    c = _commit(root, {"atom/x.py": "def xfn(a):\n    return a\n"}, "C")
    _git(root, "checkout", "-q", "main")
    b = _commit(root, {"atom/y.py": "y = 2\n"}, "B")
    _git(root, "merge", "-q", "--no-ff", "-m", "M", "pr")
    m = _git(root, "rev-parse", "HEAD")
    e = _commit(root, {"atom/z.py": "from atom.x import xfn\n\nxfn(1, 2)\n"}, "E")
    return root, a, b, c, m, e


def test_a_merged_pr_is_diffed_from_its_recorded_base_everywhere(tmp_path):
    root, a, b, c, _, e = _merged_pr(tmp_path)
    diff = _github_diff(root, a, c)
    meta = {"number": 7, "headRefOid": c, "baseRefOid": b}
    first = pv.provenance(diff.encode(), meta, str(root)).splitlines()[0]
    assert first == (
        f"Scope: full -- PR #7 at head {c[:12]}, merge base {a[:12]}: 1 files +1 -1"
    )
    # The callers' old signatures come from the same base: main's tip already holds
    # the head, so from there the PR changed nothing.
    _, rows, _ = mt.main_callers(diff, str(root), e, c, b)
    assert [k for k, _ in rows] == ["CHANGED-SIGNATURE", "MAIN-CALLER"]
    reader = st.Reader(str(root), mt.pr_merge_base(str(root), b, c), c)
    assert reader.mbase == a


def test_an_unverifiable_scope_says_why_and_never_passes(tmp_path):
    root, a, _, c, _, _ = _merged_pr(tmp_path)
    diff = _github_diff(root, a, c)
    meta = {"number": 7, "headRefOid": c}
    text = pv.provenance(diff.encode(), meta, str(root))
    first, _, why = text.splitlines()
    assert first.startswith("Scope: unverified -- PR #7")
    assert why == "unverified: baseRefOid `` is not a commit sha"
    work = tmp_path / "work"
    work.mkdir()
    (work / "provenance.txt").write_text(text)
    (work / "pr_meta.json").write_text(json.dumps(meta))
    (work / "pr.diff").write_text(diff)
    probs = pv.audit_scope(f"Review: OK\n{first}\n", work)
    assert [p.split(":")[0] for p in probs] == ["UNVERIFIED-SCOPE"]
    assert "UNVERIFIED-SCOPE" in pv.SCOPE_KINDS


# 6. Flags are what add_argument registers ------------------------------------------
ARGS_OLD = """\
import argparse

p = argparse.ArgumentParser()
p.add_argument("--kv_cache_dtype", type=str)
p.add_argument("-O", "--level", type=int)
p.add_argument("--moved-flag")
raise SystemExit("launch with --disable-cuda-graph")
"""
ARGS_NEW = """\
import argparse

p = argparse.ArgumentParser()
raise SystemExit("relaunch")
"""


def test_a_removed_flag_is_one_an_add_argument_call_no_longer_registers(tmp_path):
    root, a = _repo(tmp_path, {"atom/args.py": ARGS_OLD, "atom/other.py": "x = 1\n"})
    other = "def g(p):\n    p.add_argument('--moved-flag')\n"
    c = _commit(root, {"atom/args.py": ARGS_NEW, "atom/other.py": other}, "C")
    files = df.parse_diff(_github_diff(root, a, c))
    toks = st.stale_tokens(files, st.Reader(str(root), a, c))
    flags = {t: v for t, v in toks.items() if t.startswith("--")}
    assert flags == {
        "--kv_cache_dtype": ("removed", "atom/args.py", 4),
        "--level": ("removed", "atom/args.py", 4),
    }


# 7. An artifact's status and its findings, read apart -------------------------------
def test_status_and_findings_derive_independently():
    diff = (
        "diff --git a/atom/a.py b/atom/a.py\n--- a/atom/a.py\n+++ b/atom/a.py\n"
        "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    )
    cases = {
        "STATUS: partial -- the merge conflicts\nMAIN-CALLER: a\n": {"f", "n"},
        "STATUS: complete\nMAIN-CALLER: a\n": {"f"},
        "MAIN-CALLER: a\n": {"f", "n"},  # no status line: it did not finish
        "STATUS: complete\nCALLERS BIND: x\n": set(),
        "STATUS: not-run -- git 2.34 < 2.38\n": {"n"},
    }
    for text, want in cases.items():
        arts = {
            "main_callers.txt": text,
            "stale_text.txt": text.replace("MAIN-CALLER", "STALE-TEXT"),
        }
        fams = {f for f, _ in triage.derive(triage.parse(diff), "", diff, arts)}
        for fam in ("callers-on-main", "text-outside-diff"):
            got = {"f"} if fam in fams else set()
            got |= {"n"} if f"{fam}-not-run" in fams else set()
            assert got == want, (text, fam)


# 8. One Rust lexer and bracket walker -----------------------------------------------
def test_rust_generics_literals_and_comments_do_not_split_arguments():
    src = (
        "fn two<F: Fn(u8, u8) -> u8>(a: F, b: HashMap<K, V>) {}\n"
        "fn g() {\n"
        "    two(x.collect::<HashMap<K, V>>(), 2);\n"
        "    two(Vec::<(u8, u8)>::new(), a < b);\n"
        "    two(a < b, c > d);\n"
        "    two(y as Pair<u8, u8>, ',');\n"
        "    two('\\'', /* a, /* nested, */ b */ 1);\n"
        "    two::<(u8, u8)>(1, 2, 3);\n"
        "}\n"
    )
    assert rc.rs_sigs(src)["two"][0].arity == 2
    target = {
        "kind": "rs",
        "sig": rc.RsSig(2, False, 1),
        "scope": "all",
        "where": "src/lib.rs:1",
    }
    bad = rc.rs_bad_calls(src, {"two": target}, {}, "src/lib.rs")
    assert bad == [(8, "two", "passes 3 argument(s); it takes 2")]
    assert len(rc.split_top("x.f::<A, B>(), 1, |a, b| a")) == 3


# 9. Code or text, by ast ------------------------------------------------------------
def test_an_fstring_s_text_is_text_and_its_fields_are_code():
    src = 'x = f"see {ATOM_X} here"  # ATOM_Y, not "a string"\ny = "ATOM_Z"\n'
    spans = ps.py_text_spans(src)
    line = src.split("\n")[0]
    words = ("see", "ATOM_X", "ATOM_Y")
    kinds = {w: ps.kind_at(spans, 1, line.index(w)) for w in words}
    assert kinds == {"see": "text", "ATOM_X": "code", "ATOM_Y": "text"}
    assert ps.kind_at(spans, 2, 5) == "code"  # a string that is one name
    assert ps.code_only(spans, 1, line).split() == ["x", "=", "ATOM_X"]


def test_columns_are_characters_and_a_hash_in_a_string_is_not_a_comment():
    src = 'a = "é#"; b = f"{ATOM_X}"  # ATOM_Y\n'
    spans = ps.py_text_spans(src)
    line = src.rstrip("\n")
    assert ps.kind_at(spans, 1, line.index("ATOM_X")) == "code"
    assert ps.kind_at(spans, 1, line.index("ATOM_Y")) == "text"
    assert ps.kind_at(spans, 1, line.index("b =")) == "code"


# 10. One definition of the product ---------------------------------------------------
def test_the_review_tooling_is_never_a_def_caller_builder_or_stale_line(tmp_path):
    tool = ".claude/skills/review-pr/y.py"
    root, a = _repo(
        tmp_path,
        {
            "atom/x.py": "def helper_fn(a):\n    return a\n",
            tool: "def helper_fn(a, b):\n    return a\n# helper_fn\n",
            ".claude/skills/other/SKILL.md": "helper_fn\n",
        },
    )
    assert mt.tree_defs(str(root), a)["helper_fn"] == ["atom/x.py"]
    assert mt.files_naming(str(root), a, ["helper_fn"]) == ["atom/x.py"]
    hits = st.grep_names(st.Reader(str(root), a, a), ["helper_fn"])
    assert set(hits) == {"atom/x.py"}
    c = _commit(root, {tool: "def helper_fn(a):\n    return a\n"}, "C")
    files = df.parse_diff(_github_diff(root, a, c))
    scan = mt.Scan(str(root), c)
    assert mt.changed_signatures(files, scan, a, c) == []


# 11. Reads on every path --------------------------------------------------------------
def _reads(body):
    src = "def m(self):\n" + "".join(f"    {x}\n" for x in body.split("\n"))
    return mr.always_reads(ast.parse(src).body[0])[0]


def test_a_read_counts_only_where_every_path_makes_it():
    match_one = "match self.mode:\n    case 1:\n        x = self.one\n    case _:\n"
    match_all = match_one.replace("self.one", "self.both") + "        y = self.both"
    match_one += "        x = 0"
    cases = {
        match_one: {"mode"},
        match_all: {"mode", "both"},
        "try:\n    x = 1\nexcept E:\n    x = self.e\nfinally:\n    y = self.f": {"f"},
        "if self.t:\n    x = self.both\nelse:\n    y = self.both": {"t", "both"},
        "if self.t:\n    return 0\nx = self.after": {"t"},
        # A raising path does not complete: the reads after a guard are on every
        # run that returns (ATOM#3353's preprocess).
        "if self.n > 1:\n    raise ValueError\nx = self.after": {"n", "after"},
        "try:\n    x = self.a\nexcept E:\n    x = 0": set(),
        "for i in self.items:\n    x = self.inside": {"items"},
        "x = [y for y in self.items if self.cond]": {"items"},
        "assert self.ok, self.msg": {"ok"},
        "self.count += 1": {"count"},
        "self.f = 1\nx = self.g or self.h": {"g"},
        "with self.lock:\n    x = self.body": {"lock", "body"},
    }
    for body, want in cases.items():
        assert _reads(body) == want, body


# 12. Preflight derives what must be present -----------------------------------------
def test_preflight_requires_every_imported_module_and_names_a_missing_one(tmp_path):
    need = rm.required(HERE, HERE.parents[2])
    imported = {p.name for p in HERE.glob("_*.py") if not p.name.endswith("_test.py")}
    imported -= {"_required_modules.py"}  # preflight.sh runs it, so it is named there
    assert imported <= set(need)
    copy = tmp_path / "repo" / ".claude" / "skills" / "review-pr"
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE.parents[2] / ".github", tmp_path / "repo" / ".github")
    (copy / "_rust_calls.py").unlink()
    text = (HERE / "preflight.sh").read_text(encoding="utf-8")
    block = text.split("# >>> preflight-skill-files", 1)[1].split("# <<<", 1)[0]
    script = f"ok=0; bad=0; S={copy}\n{block.split(chr(10), 1)[1]}\necho bad=$bad"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    cmd = ["bash", "-c", script]
    out = subprocess.run(
        cmd, capture_output=True, text=True, env=env, check=False
    ).stdout
    assert "❌ missing _rust_calls.py (imported by _merged_tree.py)" in out
    assert out.rstrip().endswith("bad=1")
