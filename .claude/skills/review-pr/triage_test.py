# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""triage.py's inputs are git's, never pr.diff; its families are FAMILIES' rows for the
kinds of path a PR changes, never what a file's text says; and what it says about a PR's
imports is what `ast` decides, on the hostile fixture (testdata/scoped_pr.py --hostile: a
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
ARTIFACTS = ("rules.txt", "rules.json", "rules_expanded.txt", "symbols.txt")


@pytest.fixture
def hostile(tmp_path):
    """(WORK, the fetch step) of the hostile PR, applies.json written by applies_check."""
    work = scoped_pr.scoped_trees(
        tmp_path / "pr", scoped_pr.HOSTILE_BASE, scoped_pr.HOSTILE_HEAD
    )
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    step = (
        "set -euo pipefail\n"
        f"WORK={work}\nPROJECT_ROOT={tmp_path / 'pr' / 'repo'}\nSKILLS_ROOT={HERE.parent}\n"
        f"BASE_SHA={meta['baseRefOid']}\nHEAD_SHA={meta['headRefOid']}\nPR_TITLE=t\n"
        f". {HERE / '_fetch_lib.sh'}\napplies_check > /dev/null\ntriage_artifacts > /dev/null\n"
    )

    def run():
        subprocess.run(["bash", "-c", step], check=True, capture_output=True)
        return {name: (work / name).read_bytes() for name in ARTIFACTS}

    return work, run


def test_triage_artifacts_do_not_depend_on_pr_diff(hostile):
    """Every artifact of fetch.sh's triage step is the same byte for byte with pr.diff
    as git made it, unreadable (mode 000) and replaced by garbage."""
    work, run = hostile
    diff = work / "pr.diff"
    first = run()
    diff.chmod(0o000)
    unreadable = run()
    diff.chmod(0o600)
    diff.write_bytes(b"diff --git a/atom/x.py b/atom/x.py\n+import nothing_real\n")
    garbage = run()
    assert first == unreadable == garbage


def test_the_hostile_pr_is_read_whole(hostile):
    """What the closing test compares is not empty: every file is tiered, its product
    files derive N6, and the import of a module that exists nowhere is reported."""
    work, run = hostile
    out = run()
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
    assert "N6" in facts["rules"] and "workaround-not-root-fix" in facts["families"]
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


def families_of(*paths):
    """The families derive gives a PR changing `paths`."""
    return [name for name, _ in triage.derive({p: {"added": 1} for p in paths})]


@pytest.mark.parametrize(
    "head, path, n6",
    [
        ("x = 1  # a workaround for now\n", "atom/m.py", True),
        ("x = 2\n", "atom/m.py", True),  # an unlabelled workaround is asked about too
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


@pytest.mark.parametrize(
    "path, text, t1, t8",
    [
        ("atom/model_ops/v4_kernels/k.py", "import triton\n", True, True),
        # A kernel outside the directories a list once named (hostile12: T8 missed it).
        (
            "atom/model_ops/triton_mrope.py",
            "import triton.language as tl\n",
            True,
            True,
        ),
        (
            "atom/kv_transfer/disaggregation/g.py",
            "from triton import jit\n",
            True,
            True,
        ),
        ("atom/ops/test_k.py", "import triton\n", False, False),
        # A file that imports no triton is no Triton kernel, wherever it lives.
        ("atom/kv_transfer/disaggregation/g.py", "import time\n", False, False),
        ("atom/model_ops/k.py", "tl = 'import triton'\n", False, False),
        # A blob that does not parse may hold one: included, never dropped.
        ("atom/model_ops/k.py", "def (:\n", True, True),
        ("scripts/k.py", "import triton\n", True, True),
        ("atomrl/trainer/kernels/k.py", "import triton\n", True, True),
        ("tests/test_k.py", "import triton\n", False, False),
    ],
)
def test_the_triton_families_are_the_product_files_importing_triton(
    tmp_path, path, text, t1, t8
):
    """T1 T3 T6 T8 for a product file, under atom/ or not, whose head blob `ast` finds
    importing triton (a string saying so is no import); none for a test, which pins a
    knob on purpose."""
    got = facts_of(tmp_path, {path: "a = 1\n"}, {path: text})["families"]
    assert ("triton-mask-bounds" in got) is t1
    assert ("triton-launch-cfg" in got) is t1 and ("triton-grid-map" in got) is t1
    assert ("triton-launch-knob-hardcoded" in got) is t8


@pytest.mark.parametrize(
    "text, want",
    [
        ("import aiter\n", {"aiter"}),
        ("from aiter import dtypes\nx = dtypes.fp8\n", {"aiter", "fp8"}),
        ("from aiter import *\n", {"aiter"}),
        ("import torch\nx = torch.float8_e4m3fnuz\n", {"fp8"}),
        ("from torch.cuda import graph\n", {"cudagraph"}),
        ("import torch\ng = torch.cuda.CUDAGraph()\ng.replay()\n", {"cudagraph"}),
        ("import torch\nh = torch.cuda.graph_pool_handle()\n", {"cudagraph"}),
        ("import torch\nb = torch.cuda.is_current_stream_capturing()\n", {"cudagraph"}),
        ("from torch.cuda import make_graphed_callables\n", {"cudagraph"}),
        ("import torch\ntorch.cuda.synchronize()\n", {"stream"}),
        ("import torch\ns = torch.cuda.Stream()\n", {"stream"}),
        ("import torch\ne = torch.cuda.Event()\n", {"stream"}),
        ("import torch\nwith torch.cuda.stream(s): pass\n", {"stream"}),
        ("import torch\ns = torch.cuda.current_stream()\n", {"stream"}),
        ("import torch\ntorch.cuda.set_stream(s)\n", {"stream"}),
        ("import os\nv = os.environ.get('X')\n", {"env"}),
        ("from os import getenv\n", {"env"}),
        ("from atom.utils import envs\n", {"env"}),
        ("import queue\n", {"queue"}),
        ("from atom.model_engine.scheduler import ScheduledBatch\n", {"batch"}),
        ("from atom.model_engine.scheduler import ScheduledBatchOutput\n", set()),
        ('s = "import triton; torch.cuda.graph"\n', set()),
        # A name that merely contains graph, capture, stream, event or quant is no API
        # (hostile14 I3): only FACT_NAMES' exact names carry a fact.
        ("from atom.structured_output.grammar_graph import G\n", set()),
        ("import atom.utils.screen_capture\n", set()),
        ("from atom.kv_transfer.kv_events import KVEvent\n", set()),
        ("from vllm.config import capture_config\n", set()),
        ("from atom.utils.region_graph import token_graph\n", set()),
        ("from .region_graph import eager_region\n", set()),
        ("from atom.model_ops.quant_utils import dtypes_note\n", set()),
        ("import torch\nx = torch.cuda.graphs_note\n", set()),
        ("import torch\nx = torch.cuda.device_count()\n", set()),
        # An alias is read through the import that binds it (hostile14 N2).
        ("import torch.cuda as tc\ng = tc.CUDAGraph()\n", {"cudagraph"}),
        ("from torch import cuda\nwith cuda.graph(g): pass\n", {"cudagraph"}),
        ("from torch.cuda import graph as g\n", {"cudagraph"}),
        ("import torch.cuda as tc\ns = tc.Stream()\n", {"stream"}),
        ("import triton.language as tl\n", {"triton", "kernel"}),
        # A name also bound otherwise is not known to be the import's: no fact.
        ("import torch.cuda as tc\ntc = object()\ng = tc.CUDAGraph()\n", set()),
        ("from torch import cuda\ndef f(cuda):\n    return cuda.graph\n", set()),
        # What `ast` cannot bind is undecidable here, so no fact.
        ("import importlib\nt = importlib.import_module('triton')\n", set()),
        ("cuda = __import__('torch.cuda')\ncuda.graph\n", set()),
    ],
)
def test_content_facts_are_what_ast_reads(text, want):
    """A fact is an exact FACT_NAMES name `ast` finds imported or reached through an
    import's binding, never a part of a name and never a string."""
    got = triage.content_facts({"atom/utils/m.py": {}}, lambda p: text.encode())
    assert got == {"atom/utils/m.py": frozenset(want)}


def test_a_product_file_outside_atom_has_facts_and_depth():
    """imported_facts reads every product Python file (hostile14 I2): an atomrl kernel
    importing triton is Deep and carries the triton families; a test there is neither.
    """
    path = "atomrl/trainer/kernels/k.py"
    files = {path: {"added": 10}}
    facts = triage.content_facts(files, lambda p: b"import triton\n")
    assert facts == {path: frozenset({"triton", "kernel"})}
    assert triage._atom_triage.depth(files, facts) == (
        "Deep",
        f"imports triton: {path}",
    )
    got = [f for f, _ in triage.derive(files, facts=facts)]
    for fam in (
        "triton-mask-bounds",
        "triton-launch-cfg",
        "triton-grid-map",
        "triton-launch-knob-hardcoded",
    ):
        assert fam in got
    test = "atomrl/tests/test_k.py"
    tfacts = triage.content_facts({test: {"added": 1}}, lambda p: b"import triton\n")
    assert tfacts == {}
    assert "triton-mask-bounds" not in [
        f for f, _ in triage.derive({test: {"added": 1}}, facts=tfacts)
    ]


def test_content_facts_of_no_regular_file_and_of_no_tree():
    """No regular file at head holds nothing; with no tree, a Python file is unparsed."""
    files = {"atom/m.py": {}, "atom/k/kernels/x.cu": {}, "docs/x.md": {}}
    assert triage.content_facts(files, lambda p: None) == {
        "atom/m.py": frozenset(),
        "atom/k/kernels/x.cu": frozenset({"kernel"}),
    }
    assert triage.content_facts(files, None)["atom/m.py"] is None


def facts_of(tmp_path, base, head):
    work = scoped_pr.scoped_trees(tmp_path, base, head)
    return json.loads((work / "rules.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "path, line, b7",
    [
        ("atom/models/m.py", "x = 1", True),
        ("atom/model_ops/l.py", "self.a = ColumnParallelLinear(h, o, prefix=p)", True),
        (
            "atom/models/m.py",
            "self.a = ColumnParallelLinear(h, o,\n    prefix=p)",
            True,
        ),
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
    "path, line, j1",
    [
        ("atom/config.py", "x = 1", True),
        ("atom/models/m.py", 'n = total // 2; os.environ["ATOM_X"] = str(n)', True),
        ("atom/m.py", 's = """\n    os.environ["ATOM_Y"] = "1"\n"""', True),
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
    more or less (hostile12: a moved `.item()` lost G2, a renamed file's old text derived
    aiter-dep)."""
    paths = ("atom/model_engine/model_runner.py", "atom/model_engine/scheduler.py")
    got = facts_of(tmp_path, {p: base for p in paths}, {p: head for p in paths})
    want = {"atom-code", "cpu-gpu-sync", "atom-env-var-outside-registry"}
    assert want <= set(got["families"])
    no_imports = {p: frozenset() for p in paths}
    files = {p: {"added": 1} for p in paths}
    assert got["families"] == [n for n, _ in triage.derive(files, "", no_imports)]


def test_derive_emits_the_table_rows_in_order_and_mapping_renders_the_table():
    """derive looks every family up in FAMILIES, nothing else; MAPPING.md is that table
    (hostile12: a family named by an expression, or one call deeper, left the mapping).
    """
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
    rendered = [
        l.split("`")[1]
        for l in triage.render_mapping().splitlines()
        if l.startswith("| `")
    ]
    assert rendered == [triage.TEXT_ONLY.name] + names
    assert families_of("docs/x.md", "atom/README.md") == [triage.TEXT_ONLY.name]


def test_every_family_names_a_real_area_and_rules_with_bodies():
    """A row keyed on an area kind() never gives fires on nothing; every rule a row
    carries has a body for `expand`."""
    areas = {name for name, _ in triage._atom_triage.AREAS}
    areas |= {name for name, _ in triage._atom_triage.NAME_AREAS}
    for f in (triage.TEXT_ONLY,) + triage.FAMILIES:
        assert f.area is None or f.area in areas, f
        assert f.unless <= areas, f
    _, _, missing = triage.expand_rules(triage.ALL_RULES.split())
    assert missing == []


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


def test_rendered_files_are_their_renders_and_an_edit_is_red(tmp_path):
    """rules.md and MAPPING.md are rendered from data (`triage.py render`); `triage.py
    rendered` passes on the committed copies, and fails naming any copy edited by hand.
    """
    cmd = [sys.executable, str(HERE / "triage.py"), "rendered"]
    subprocess.run(cmd, capture_output=True, check=True)
    for name in ("rules.md", "MAPPING.md"):
        for other in ("rules.md", "MAPPING.md"):
            (tmp_path / other).write_bytes((HERE / other).read_bytes())
        subprocess.run(cmd + [str(tmp_path)], capture_output=True, check=True)
        edited = tmp_path / name
        edited.write_text(
            edited.read_text(encoding="utf-8").replace("K1", "K1x", 1), encoding="utf-8"
        )
        got = subprocess.run(
            cmd + [str(tmp_path)], capture_output=True, text=True, check=False
        )
        assert got.returncode == 1 and f"NOT-RENDERED: {edited}" in got.stdout


def test_rules_md_is_the_rule_records_rendered():
    """Every id has one record; each derivable id's expansion is that record's text,
    under its category's heading; rules.md holds every record's text."""
    ids = [r["id"] for r in triage._rules_data.RULES]
    assert len(ids) == len(set(ids))
    keys = {c["key"] for c in triage._rules_data.CATEGORIES}
    assert {r["category"] for r in triage._rules_data.RULES} <= keys
    rules_md = (HERE / "rules.md").read_text(encoding="utf-8")
    for rule in triage._rules_data.RULES:
        assert triage.rule_text(rule) in rules_md
    text, emitted, missing = triage.expand_rules(["J1", "HK2", "K1"])
    assert emitted == ["K1", "J1", "HK2"] and missing == []
    assert text.startswith("### K — ") and "\n### J — " in text
    assert "| Check | Trigger | Flag |\n|---|---|---|\n| HK2 " in text
    assert set(ids) - set(triage.UNREACHABLE_BY_DESIGN) == set(triage.ALL_RULES.split())
