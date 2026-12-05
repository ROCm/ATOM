# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 1's forensics (maincallers, staletext, provenance) on the shapes a review of
ATOM#4238 found them wrong on. Each case failed before its fix.

Small git repos are built under pytest's tmp_path; nothing reads the reviewer's
checkout or the network. selftest.sh drives the same modules end to end on
testdata/merged_tree_fixture.sh; these pin single behaviours.

Usage: python3 -m pytest .claude/skills/review-pr/_forensics_test.py
"""

import ast
import json
import pathlib
import re
import subprocess
import sys
import tokenize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _gitobj as gitobj
import _init_bypass as ib
import _merged_tree as mt
import _provenance as pv
import _rust_calls as rc
import _stale_text as st
import triage

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]


def _git(root, *args):
    out = subprocess.run(
        [*GIT, "-C", str(root), *args], capture_output=True, text=True, check=True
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

    def py_spans(self, path, rev=None):
        return {}

    def text(self, path, rev=None):
        return ""


# 1. A deleted file's lines -------------------------------------------------------
DELETED = """\
diff --git a/atom/gone.py b/atom/gone.py
deleted file mode 100644
index 1111111..0000000
--- a/atom/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-import argparse
-parser.add_argument("--gone-flag")
"""


def test_a_deleted_file_s_removed_lines_are_read():
    f = gitobj.diff_lines(DELETED)["atom/gone.py"]
    assert f["del_old"] == [
        (1, "import argparse"),
        (2, 'parser.add_argument("--gone-flag")'),
    ]
    assert [t for _, t in f["del"]] == [t for _, t in f["del_old"]]
    toks = st.stale_tokens(DELETED, FakeReader())
    assert toks.get("--gone-flag") == ("removed", "atom/gone.py", 2)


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
    edit = st.env_def_edits(ENV_EDIT)["ATOM_CAP"]
    assert edit["old"].startswith("    # Rows per step; PAGE path only.")
    assert "max_num_batched_tokens" in edit["old"]
    row = "| ATOM_CAP | 8 | Rows per step, caps at max_num_batched_tokens. |"
    assert st.stale_claim("ATOM_CAP", "changed", row, True, edit) == "replaced"
    row = "| ATOM_CAP | 8 | Rows per step; PAGE path only. |"
    assert st.stale_claim("ATOM_CAP", "changed", row, True, edit) == "widened"


# 3. Narrowed positional parameters ------------------------------------------------
def _sig(src):
    return mt.py_sigs(src, "atom/k.py", mt.Scan(None, None))["f"][0]


def test_fewer_positional_slots_without_star_args_narrow():
    narrowed = [
        ("def f(a, b): pass", "def f(a, *, b): pass"),
        ("def f(a, b=1): pass", "def f(a, **kw): pass"),
        ("def f(a, b=1): pass", "def f(a, *, b=1): pass"),
    ]
    for old, new in narrowed:
        assert mt.narrows(_sig(old), _sig(new)), new
    kept = [
        ("def f(a): pass", "def f(a, b=1): pass"),
        ("def f(a, b): pass", "def f(a, *args, b): pass"),
        ("def f(a, b): pass", "def f(a, b, *, c=None): pass"),
        ("def f(a, b, **kw): pass", "def f(a, b, **kw): pass"),
    ]
    for old, new in kept:
        assert not mt.narrows(_sig(old), _sig(new)), new


def test_a_main_caller_of_a_parameter_made_keyword_only_is_found(tmp_path):
    root, a = _repo(tmp_path, {"atom/k.py": "def kwfn(a, b):\n    return a\n"})
    use = "from atom.k import kwfn\n\nkwfn(1, 2)\n"
    b = _commit(root, {"atom/use.py": use}, "B: main adds a caller")
    _git(root, "checkout", "-q", "-b", "pr", a)
    c = _commit(root, {"atom/k.py": "def kwfn(a, *, b):\n    return a\n"}, "C")
    _, rows, partial = mt.main_callers(_github_diff(root, a, c), str(root), b, c)
    callers = [t for k, t in rows if k == "MAIN-CALLER"]
    assert not partial
    assert len(callers) == 1
    assert callers[0].startswith("atom/use.py:3 passes 2 positional argument(s)")


# 4. The local diff pins its context ----------------------------------------------
def _two_hunks(tmp_path):
    lines = [f"line {i}" for i in range(1, 21)]
    root, a = _repo(tmp_path, {"a.txt": "\n".join(lines) + "\n"})
    lines[4], lines[14] = "changed 5", "changed 15"
    c = _commit(root, {"a.txt": "\n".join(lines) + "\n"}, "C")
    return root, a, c


def test_a_runner_s_diff_config_does_not_make_a_pr_partial(tmp_path):
    root, a, c = _two_hunks(tmp_path)
    diff = _github_diff(root, a, c)
    assert diff.count("\n@@ ") == 2
    for key, value in (("diff.context", "6"), ("diff.interHunkContext", "10")):
        _git(root, "config", key, value)
        assert pv.scope_of(diff, str(root), a, c)[0] == "full", key
        _git(root, "config", "--unset", key)


# 5. A PR merged by a merge commit -------------------------------------------------
def _merged_pr(tmp_path):
    """A -> B -> M (merges C, first parent B) -> E on main; the PR is A -> C."""
    root, a = _repo(tmp_path, {"atom/x.py": "x = 1\n", "atom/y.py": "y = 1\n"})
    _git(root, "checkout", "-q", "-b", "pr")
    c = _commit(root, {"atom/x.py": "x = 2\n"}, "C")
    _git(root, "checkout", "-q", "main")
    b = _commit(root, {"atom/y.py": "y = 2\n"}, "B")
    _git(root, "merge", "-q", "--no-ff", "-m", "M", "pr")
    m = _git(root, "rev-parse", "HEAD")
    e = _commit(root, {"atom/z.py": "z = 1\n"}, "E")
    return root, a, b, c, m, e


def _provenance(root, diff, meta, base):
    return pv.provenance(diff.encode(), meta, str(root), base)


def test_a_pr_merged_by_merge_commit_is_scoped_from_main_before_the_merge(tmp_path):
    root, a, b, c, m, e = _merged_pr(tmp_path)
    diff = _github_diff(root, a, c)
    want = f"Scope: full -- PR #7 at head {c[:12]}, merge base {a[:12]}: 1 files +1 -1"
    for extra in ({"mergeCommit": {"oid": m}}, {"baseRefOid": b}):
        meta = {"number": 7, "headRefOid": c, **extra}
        assert _provenance(root, diff, meta, e).splitlines()[0] == want, extra


def test_an_unverifiable_scope_says_why_and_never_passes(tmp_path):
    root, a, _, c, _, e = _merged_pr(tmp_path)
    diff = _github_diff(root, a, c)
    meta = {"number": 7, "headRefOid": c}
    text = _provenance(root, diff, meta, e)
    first, _, why = text.splitlines()
    assert first.startswith("Scope: unverified -- PR #7")
    assert why.startswith(f"unverified: head {c[:12]} is already in main's history")
    work = tmp_path / "work"
    work.mkdir()
    (work / "provenance.txt").write_text(text)
    (work / "pr_meta.json").write_text(json.dumps(meta))
    (work / "pr.diff").write_text(diff)
    (work / "base_head.txt").write_text(e + "\n")
    probs = pv.audit_scope(f"Review: OK\n{first}\n", work)
    assert [p.split(":")[0] for p in probs] == ["UNVERIFIED-SCOPE"]
    assert "already in main's history" in probs[0]
    assert "UNVERIFIED-SCOPE" in pv.SCOPE_KINDS


# 6. CLI flags with underscores or one segment -------------------------------------
def test_a_removed_flag_with_underscores_or_one_segment_is_a_name():
    for flag in ("--kv_cache_dtype", "--level", "--kv-cache-dtype"):
        line = f'parser.add_argument("{flag}", type=str)'
        assert st._removed_names("atom/a.py", line) == [flag]
    for line in ('x = "a -- b"', 'x = "--"', 'x = "---"', 'x = "use --level here"'):
        assert st._removed_names("atom/a.py", line) == [], line


# 7. A PARTIAL artifact with finding rows ------------------------------------------
def test_a_partial_artifact_s_findings_keep_its_not_run_signal():
    diff = (
        "diff --git a/atom/a.py b/atom/a.py\n--- a/atom/a.py\n+++ b/atom/a.py\n"
        "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    )
    arts = {
        "main_callers.txt": "MAIN-CALLER: a\nPARTIAL -- the merge conflicts\n",
        "stale_text.txt": "STALE-TEXT: b\nPARTIAL -- 1 Python file(s)\n",
    }
    fams = {f for f, _ in triage.derive(triage.parse(diff), "", diff, arts)}
    for fam in ("callers-on-main", "text-outside-diff"):
        assert {fam, f"{fam}-not-run"} <= fams
    arts = {"main_callers.txt": "MAIN-CALLER: a\n", "stale_text.txt": "STALE-TEXT: b\n"}
    fams = {f for f, _ in triage.derive(triage.parse(diff), "", diff, arts)}
    assert not {"callers-on-main-not-run", "text-outside-diff-not-run"} & fams


# 8. A Rust turbofish's commas -----------------------------------------------------
def test_a_turbofish_s_commas_do_not_split_an_argument():
    src = (
        "fn two(a: u32, b: u32) {}\n"
        "fn g() {\n"
        "    two(x.collect::<HashMap<K, V>>(), 2);\n"
        "    two(Vec::<(u8, u8)>::new(), a < b);\n"
        "    two(a < b, c > d);\n"
        "}\n"
    )
    target = {
        "kind": "rs",
        "sig": rc.RsSig(2, False, 1),
        "scope": "all",
        "where": "src/lib.rs:1",
    }
    assert rc.rs_bad_calls(src, {"two": target}, {}, "src/lib.rs") == []
    assert len(rc.split_top("x.f::<A, B>(), 1, |a, b| a")) == 3


# 9. Python 3.12's f-string tokens -------------------------------------------------
def test_an_fstring_is_text_under_3_12_tokens(monkeypatch):
    """3.12 tokenizes `f"see {ATOM_X} here"` as FSTRING_START, FSTRING_MIDDLE, OP,
    NAME ATOM_X, OP, FSTRING_MIDDLE, FSTRING_END; 3.11 as one STRING. The stream
    below is 3.12's, with the f-string types faked, so this runs on either."""
    fake = {990: "FSTRING_START", 991: "FSTRING_MIDDLE", 992: "FSTRING_END"}
    for num, name in fake.items():
        monkeypatch.setitem(tokenize.tok_name, num, name)
    src = 'x = f"see {ATOM_X} here"\n'
    stream = [
        (tokenize.NAME, "x", (1, 0), (1, 1)),
        (tokenize.OP, "=", (1, 2), (1, 3)),
        (990, 'f"', (1, 4), (1, 6)),
        (991, "see ", (1, 6), (1, 10)),
        (tokenize.OP, "{", (1, 10), (1, 11)),
        (tokenize.NAME, "ATOM_X", (1, 11), (1, 17)),
        (tokenize.OP, "}", (1, 17), (1, 18)),
        (991, " here", (1, 18), (1, 23)),
        (992, '"', (1, 23), (1, 24)),
        (tokenize.NEWLINE, "\n", (1, 24), (1, 25)),
    ]
    toks = [tokenize.TokenInfo(t, s, a, b, src) for t, s, a, b in stream]
    monkeypatch.setattr(st.tokenize, "generate_tokens", lambda readline: iter(toks))
    assert st.py_text_spans(src)[1] == [(4, 24, True)]
    # A whole-identifier f-string is code, as 3.11's one STRING token is.
    src = 'x = f"ATOM_X"\n'
    toks = [
        tokenize.TokenInfo(t, s, a, b, src)
        for t, s, a, b in [
            (tokenize.NAME, "x", (1, 0), (1, 1)),
            (990, 'f"', (1, 4), (1, 6)),
            (991, "ATOM_X", (1, 6), (1, 12)),
            (992, '"', (1, 12), (1, 13)),
        ]
    ]
    assert st.py_text_spans(src)[1] == [(4, 13, False)]


def test_a_real_string_still_tokenizes_on_this_python():
    spans = st.py_text_spans('x = f"see {ATOM_X}"  # ATOM_Y\ny = "ATOM_Z"\n')
    assert spans[1] == [(4, 19, True), (21, 29, True)]
    assert spans[2] == [(4, 12, False)]


# 10. The skill's own defs are not product defs ------------------------------------
def test_tree_defs_leave_out_the_review_tooling(tmp_path):
    root, a = _repo(
        tmp_path,
        {
            "atom/x.py": "def helper_fn(a):\n    return a\n",
            ".claude/skills/review-pr/y.py": "def helper_fn(a, b):\n    return a\n",
        },
    )
    assert mt.tree_defs(str(root), a)["helper_fn"] == ["atom/x.py"]


# 11. Reads a method always makes --------------------------------------------------
def _reads(body):
    src = "def m(self):\n" + "".join(f"    {x}\n" for x in body.split("\n"))
    return ib.always_reads(ast.parse(src).body[0])[0]


def test_a_read_in_one_match_case_is_a_branch_and_finally_always_runs():
    reads = _reads(
        "match self.mode:\n"
        "    case 1:\n"
        "        return self.only_one\n"
        "    case _:\n"
        "        return 0"
    )
    assert reads == {"mode"}
    reads = _reads(
        "try:\n"
        "    x = 1\n"
        "except ValueError:\n"
        "    x = self.e\n"
        "finally:\n"
        "    y = self.f"
    )
    assert reads == {"f"}


# 12. Preflight checks every module the gates import -------------------------------
def test_preflight_lists_every_skill_module():
    text = (HERE / "preflight.sh").read_text(encoding="utf-8")
    m = re.search(r"^for s in (.*?); do$", text, re.MULTILINE | re.DOTALL)
    listed = set(m.group(1).replace("\\\n", " ").split())
    modules = {p.name for p in HERE.glob("_*.py") if not p.name.endswith("_test.py")}
    assert modules - listed == set()
