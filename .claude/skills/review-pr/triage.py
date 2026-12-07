#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 1b triage: derive which rule families apply, and check the PR's new imports.

Replaces Step 3's self-applied prose checklist. Emits only the matching rules so
the model reads the families a diff's paths call for instead of all of them.
Conservative: when a family cannot be decided from a path it is INCLUDED, never dropped.

Its input is git's, never pr.diff: the PR's files, their status and their added-line
counts are scope.json's (_scope.py, git's `-z` lists and numstat); its imports `ast` over
the blobs git holds at the merge base, the head and the merged tree (applies.json). No
file's text decides a family: every family is FAMILIES' row for the kinds of path the PR
changes, and every path is classified by `_atom_triage.kind`, the one classifier: its
type, its areas and its top-level directory. A text scan of source lines decided what a
line is -- a call, a comment, a string -- without parsing the language, and was wrong
both ways (it read a write inside a docstring, missed `getenv` imported from `os`, a
knob split over lines, a line moved into `forward`); which of those a diff holds is the
reviewer's to read in the rule bodies the families expand to.
"""

import ast
import collections
import difflib
import json
import pathlib
import sys
from collections import OrderedDict
from typing import NamedTuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _atom_triage  # ATOM-only and linted: file type, areas, depth, STEPn sections
import _panel  # the PR's paths on stdout as git's bytes (git_stdio)
import _rules_data  # the rules, one record per id: rules.md is rendered from it
import _scope  # the PR's files and their blobs, from git

# scope.json's fields triage.py reads, each with the types _scope.record writes it as.
SCOPE_FIELDS = {"files": (dict, type(None)), "root": (str,), "head": (str, type(None))}
# A file's fields in scope.json `files`, each with its types.
CHANGE_FIELDS = {
    "additions": (int,),
    "status": (str,),
    "binary": (bool,),
    # {path: attribute value}, for exactly the change's paths (_atom_triage.change_paths).
    _scope.REVIEW_DEPTH: (dict,),
    "from": (str, type(None)),
}
# git's status letters whose record names a source path (scope.json `from`).
TWO_PATHS = frozenset("RC")


def read_scope(scope_path):
    """scope.json as _scope.record writes it, or ScopeError naming the field that is
    missing or not of its type (SCOPE_FIELDS, CHANGE_FIELDS): no reader below meets a
    KeyError or a TypeError from a record it was handed, so one it raises is its own
    bug. OSError and a file that is no UTF-8 JSON propagate as they are."""
    kept = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8"))
    if not isinstance(kept, dict):
        raise _scope.ScopeError("scope.json is no JSON object")
    for field, types in SCOPE_FIELDS.items():
        if not isinstance(kept.get(field, ()), types):
            raise _scope.ScopeError(f"scope.json `{field}` is missing or no {types}")
    for path, change in (kept["files"] or {}).items():
        if not isinstance(change, dict) or not all(
            isinstance(change.get(f, ()), t) for f, t in CHANGE_FIELDS.items()
        ):
            raise _scope.ScopeError(f"scope.json `files` {path!r} is no file record")
        if (change["from"] is not None) != (change["status"] in TWO_PATHS):
            raise _scope.ScopeError(
                f"scope.json `files` {path!r}: a `from` with status "
                f"{change['status']!r} (a rename or copy has one, nothing else does)"
            )
        depths = change[_scope.REVIEW_DEPTH]
        if set(depths) != set(_atom_triage.change_paths(path, change)) or not all(
            isinstance(v, str) for v in depths.values()
        ):
            raise _scope.ScopeError(
                f"scope.json `files` {path!r}: `{_scope.REVIEW_DEPTH}` is no attribute "
                "value for each of its paths"
            )
    return kept


def scoped_files(scope_path):
    """`rules`' input: the PR's files as _scope.py recorded them (scope.json `files`,
    git's own list, read from `-z` output), each with its added-line count (git's
    numstat), status letter (`--raw`), whether git reads it as binary (numstat's
    `-`), each of its paths' `review-depth` attribute (_scope.depth_attrs) and the path
    a rename was made from (`from`), as read_scope checked them; None when git could
    not name them.
    A name with a space, or one git quotes, is as it is."""
    kept = read_scope(scope_path)
    if kept["files"] is None:
        return None
    return OrderedDict(
        (
            path,
            {
                "added": change["additions"],
                "status": change["status"],
                "binary": change["binary"],
                "review_depth": change[_scope.REVIEW_DEPTH],
                "from": change["from"],
            },
        )
        for path, change in kept["files"].items()
    )


def head_source(scope_path):
    """content_facts' `source`: a path's blob at the PR's head (_scope.blob, git's), or
    None when scope.json names no head to read."""
    kept = read_scope(scope_path)
    if not kept["root"] or not kept["head"]:
        return None
    return lambda path: _scope.blob(kept["root"], kept["head"], path)


# Measured over 40 merged ATOM PRs (2026-11), counting only NON-TEST added lines: median
# 139, p75 324, p90 519, p95 908, max 1950. Tests are excluded because they are the part
# of a diff that is long without being hard -- a 300-line change with 900 lines of table
# -driven tests is not the thing a reviewer loses track of, and counting them would flag
# the PRs that are best covered.
#
# The bar is 500 non-test added lines, or 11 files. Three numbers were in play and the
# spread is worth recording, because the next person to touch this will want to know
# whether it was measured or guessed:
#
#   200   the effective-review ceiling in the human code-review literature (SmartBear's
#         2500-review study, Google's eng-practices guidance). Fires on 40% here.
#   400   where that literature puts the drop in defect-detection rate -- and, separately,
#         where this bot's own output saturates: 385 lines already yields 5 findings, the
#         same count 16,647 lines yields. Fires on 20%.
#   519   this repo's p90 of non-test added lines. Fires on 7%.
#
# 500 was chosen between them: close to p90, so it stays the top of normal practice rather
# than a routine annotation, while sitting near the point where the evidence says one pass
# stops sweeping. It is a judgement between 400 and 519, not a measurement -- the
# measurements are the three numbers above, and 400 is the one the evidence argues for if
# the 20% firing rate turns out to be worth paying.
#
# Earlier this was 3500 lines / 20 files, anchored on "larger than anything ever merged".
# That fires on 0 of 40 PRs: a warning that never warns, which is the failure this whole
# line exists to prevent one level up.
BIG_FILES, BIG_ADDED = 11, 500


def coverage_line(files):
    """One line for the card: whether a single pass can cover this diff."""
    return "  coverage: " + coverage_text(files)


def coverage_text(files):
    """coverage_line's verdict, which rules.json carries as data."""
    # Both counts exclude tests, for the same reason and so they cannot disagree: a diff
    # of three source files and nine test files is three files of review surface, and
    # counting the nine would flag exactly the PRs that are best covered.
    code = {
        path: f
        for path, f in files.items()
        if any(k.type != "test" for k in _atom_triage.change_kinds(path, f))
    }
    nf = len(code)
    na = sum(f["added"] for f in code.values())
    if nf <= BIG_FILES and na <= BIG_ADDED:
        return f"{nf} files / {na} added lines -- within one review pass"
    over = []
    if nf > BIG_FILES:
        over.append(f"{nf} files (p90 across 40 merged ATOM PRs is 11)")
    if na > BIG_ADDED:
        over.append(f"{na} non-test added lines (p90 across 40 merged ATOM PRs is 519)")
    return (
        "BEYOND ONE PASS -- " + "; ".join(over) + ". Findings below are a "
        "sample, not a sweep: re-reviews of a diff this size return a similar count each "
        "time without converging. Recommend splitting along the seams the diff already "
        "has -- a reader cannot tell a complete review from a partial one by reading it."
    )


# The path types a family counts (_atom_triage.kind's `type`).
CODE = frozenset(("product", "test", "build"))
PRODUCT = frozenset(("product",))
EVERY = frozenset(("prose", "product", "test", "build"))


# A Triton launch's knobs, passed to a call as keywords (launch_knobs), and the content
# facts of a file that launches a Triton kernel, whether or not it imports triton.
LAUNCH_KNOBS = ("num_warps", "num_stages")
TRITON_LAUNCH = ("triton", *(f"{k}=" for k in LAUNCH_KNOBS))


class Family(NamedTuple):
    """One rule family: its rules, and the paths that derive it, by `_atom_triage.kind`
    and, with `facts` (content facts: a top-level package, or a launch knob's `<name>=`),
    by content_facts. It is derived when at least `at_least` of the PR's paths -- or of
    their top-level directories, with `per_top` -- have a type in `types`, are in area
    `area` (None: any path), in none of the areas `unless`, with `facts` hold one of
    them (or their head blob did not parse), and
    with `new_only` are added by the PR (is_new). `why` says why a family asked of
    product code is asked of only part of it (an area or `unless`): the ATOM-only
    symbol or file its rules are about, which product code elsewhere (atomrl/) cannot
    reach; every such family carries one (triage_test)."""

    name: str
    rules: str
    area: str | None = None
    types: frozenset = CODE
    unless: frozenset = frozenset()
    at_least: int = 1
    per_top: bool = False
    facts: tuple = ()
    new_only: bool = False
    why: str = ""

    def narrower_than_product(self):
        """Whether the family is asked of product code, but not of all of it."""
        return self.types == PRODUCT and (self.area is not None or bool(self.unless))


# git's status letters for a path the merge base already has: modified, type changed,
# deleted. Any other status -- added, copied, renamed, one git may add later, or none
# known -- names a path new to the tree.
EXISTING = frozenset("MTD")


def is_new(change):
    """Whether the PR adds the path whose change (scoped_files' value) is `change`."""
    return change.get("status") not in EXISTING


# A diff with no code in it -- docs, the skill's own prose -- has no surface for any code
# family, but docs can lie and every PR has squash text: this row, when every path is
# prose (_atom_triage.text_only), and NEW_FILE's when it adds one (derive).
TEXT_ONLY = Family("text-only", "K1 K2", types=frozenset(("prose",)))
# A temporary file is named however its author likes, a notes .md included: no name list
# holds them all. Asked of every file the PR adds (any status but git's M, T and D, the
# three that name a path already in the tree; no status known counts as added), prose
# alone or not.
NEW_FILE = Family("new-file", "HK1", types=EVERY, new_only=True)

# Every family derive can emit, in the order it emits them; MAPPING.md is rendered from
# this table and nothing else. Where a family's defect cannot be told from a path, the
# row names the widest area its rules can apply to: a wrong family costs a rule body the
# reviewer finds does not apply, a missing one a check never asked.
FAMILIES = (
    Family("tier1-every-request", "STEP4 A2 D4", "tier1"),
    Family("tier2-shared-op", "A1 A2 B6", "tier2"),
    # atom/plugin/{sglang,vllm} are hot but Tier 3 by SKILL.md's Q4: this family's E2/E3
    # are the rules that cover them.
    Family("plugin-bridge", "E2 E3", "plugin"),
    # What a diff branches on, shards, compares against a sentinel or keeps in a tracking
    # set is in its text, which triage does not read: one checklist row, asked of every
    # product file, atomrl/ too -- none of its defects is about an ATOM-only symbol (it
    # decides no depth).
    Family("dispatch-and-state", "B1 B2 B6 A3 D10 F2", None, PRODUCT),
    # An aiter call needs no import of aiter: torch.ops.aiter.<op> reaches it through
    # torch (hostile16), and a module handed in reaches it through neither. Asked of
    # every product file, under atom/ or not (atomrl/ too).
    Family("aiter-dep", "E1 B5", None, PRODUCT),
    # What these defects use -- an fp8 dtype, a CUDA graph, the process environment, a
    # stream, a blocking queue, a ScheduledBatch -- is reached through names no list
    # holds whole (an alias, a re-export, a method of an object passed in): every such
    # list had a gap. Asked of every product file, atomrl/ too, unless the defect is
    # about an ATOM-only symbol (`why`).
    Family("fp8-quant", "C1 C2", None, PRODUCT),
    Family("cudagraph-capture", "D1 D4", None, PRODUCT),
    Family(
        "env-var-registry",
        "HK5",
        "atom",
        PRODUCT,
        why="HK5 asks for a variable's entry in `atom/utils/envs.py`, ATOM's registry",
    ),
    Family("stream-sync", "G1", None, PRODUCT),
    Family("blocking-queue", "G1b", None, PRODUCT),
    Family(
        "scheduledbatch-mutation",
        "H1",
        "atom",
        PRODUCT,
        why="H1 is about `ScheduledBatch`, `atom/model_engine/scheduler.py`'s class",
    ),
    NEW_FILE,
    Family("incomplete-code", "HK4"),
    # Three or more top-level directories.
    Family("scattered-diff", "HK2", types=EVERY, at_least=3, per_top=True),
    # A4/D10/F2's citations are in atom/kv_transfer/{offload,disaggregation}
    # (ATOM#2305, #2146, #2000 and the #2315 revert).
    Family("kv-transfer", "A4 D10 F2", "kv-transfer"),
    # A5: ATOM#2351, #1886, both in atom/mesh/src.
    Family("mesh-routing", "A5", "mesh"),
    # A1: ATOM#1803; B6: ATOM#2041, both in atom/entrypoints/openai.
    Family("openai-entrypoint", "A1 B6", "openai-entrypoint"),
    # D11: PR#2683 (e1e8cb034), ATOM's FlyDSL kernel surface.
    Family("flydsl-unbounded-descriptor", "D11", "flydsl"),
    Family("cpu-gpu-sync", "G2", "model-code"),
    Family("batch-consumer-purity", "H2", "model-runner"),
    # E4 (ATOM#2465, #1104, #2510, #1593): a kernel landed in ATOM's product code instead
    # of aiter. A kernel is written in more ways than a path or an import names (a
    # FlyDSL builder, an inline HIP string): asked of every product file, atomrl/ too
    # (atomrl/atomrl/lumen/kernels/ holds Triton kernels of its own).
    Family("production-kernel-belongs-in-aiter", "E4", None, PRODUCT),
    # B7 (ATOM#755): a parallel-linear constructor with no prefix= -- a call spans hunks,
    # so the reviewer is asked about every one in model construction code.
    Family(
        "model-construction-code",
        "B7",
        "model-construction",
        PRODUCT,
        why="B7's `prefix=` is an argument of the parallel-linear constructors of "
        "`atom/model_ops/linear.py`, which ATOM's models build",
    ),
    # I1 (issue #1417, PR #1423, #1573): today's locus of the stateful-cache invariant.
    Family("stateful-prefix-cache", "I1", "stateful-cache"),
    # J1, the iron rule (user, 2026-12-01): product code under atom/ must not leave the
    # process environment changed. process_env.py is the home of the allowed forms;
    # atom/plugin/ runs in a host engine's process, which ATOM does not own.
    Family(
        "atom-process-code",
        "J1",
        "atom",
        PRODUCT,
        frozenset(("plugin", "process-env-module")),
        why="J1's allowed forms are `atom/process_env.py`'s, for the process ATOM's "
        "engine owns; atom/plugin/ runs in a host engine's process",
    ),
    # N1 (ATOM#2535): an engine tunable read outside atom/utils/envs.py.
    Family("atom-env-var-outside-registry", "N1", "engine"),
    # N2 (ATOM#741): a new switch in the registry that defaults off.
    Family("new-env-var-defaults-off", "N2", "env-registry"),
    # N3 (ATOM#2116): model-specific logic in the common path.
    Family("model-specific-logic-in-common-path", "N3", "common-path"),
    # N4 (ATOM#126, #262, #401): three or more model files in one PR.
    Family("repeated-per-model-change", "N4", "models", at_least=3),
    # N5 (ATOM#1910): a vLLM/SGLang symbol in native model code.
    Family("plugin-symbol-outside-plugin-dir", "N5", "model-construction"),
    # N6 (ATOM#741, "i would like to fix it instead of workaround for special cases"):
    # whether a product change stops at the symptom is asked of every one; a comment
    # saying so was only the case the author admitted.
    Family("workaround-not-root-fix", "N6", types=PRODUCT),
    # Triton (T1 T3 T6 T8), ported from aiter's own review-pr skill, for a product file
    # that imports triton, wherever it lives (atomrl/ too); a test is none -- it pins a
    # launch knob on purpose. A launch's config, knobs and grid are also where a kernel
    # another file defines is launched, which need not import triton: T3, T6 and T8 are
    # asked too of a file passing a call a launch knob (LAUNCH_KNOBS; minimax_m3's
    # prefill_policy.py). A mask is in the kernel's body, whose file imports triton.
    Family("triton-mask-bounds", "T1", None, PRODUCT, facts=("triton",)),
    Family("triton-launch-cfg", "T3", None, PRODUCT, facts=TRITON_LAUNCH),
    Family("triton-grid-map", "T6", None, PRODUCT, facts=TRITON_LAUNCH),
    Family("triton-launch-knob-hardcoded", "T8", None, PRODUCT, facts=TRITON_LAUNCH),
    Family("generic-code", "A1 B1 D4"),
    # Family K (rules.md § K): REVIEW.md's checklist. Which file is code is
    # _atom_triage.py's; whether each check applies is the reviewer's.
    Family("review-text", "K1 K2", types=EVERY),
    Family("review-evidence", "K5 K8", types=EVERY),
    Family("product-code", "K3 K4 K6 K7 K9 K10", types=PRODUCT),
)


def _holds(facts, got):
    """Whether a path whose content facts are `got` (None: its blob did not parse) holds
    one of `facts` (none asked: every path)."""
    return not facts or got is None or not got.isdisjoint(facts)


def fires(family, files, kinds, facts):
    """Whether `family` is derived for the PR's `files` ({path: change}), whose kinds
    are `kinds` ({path: its Kinds}, _atom_triage.change_kinds: a rename counts by its
    source and its destination) and content facts `facts` (content_facts)."""
    counted = {
        k.top if family.per_top else path
        for path, ks in kinds.items()
        for k in ks
        if k.type in family.types
        and (family.area is None or family.area in k.areas)
        and not family.unless & k.areas
        and _holds(family.facts, facts.get(path, frozenset()))
        and (not family.new_only or is_new(files[path]))
    }
    return len(counted) >= family.at_least


# ------------------------------------------------------------------ content facts
# What a family or the depth needs of a file's content, read by `ast` from its head blob:
# the top-level packages a product Python file imports, the root of each absolute
# `import x.y` and `from x.y import z` (`x`), and `<name>=` for each LAUNCH_KNOBS name a
# call in it passes as a keyword. Nothing else is read: no attribute chain, no binding,
# no list of APIs -- every list of names once had a gap the next round found. A relative
# import names the file's own package, no top-level one. What `ast` cannot name
# (importlib.import_module, __import__, a keyword in a **mapping) is no fact.
def imported_roots(tree):
    """The top-level package of every absolute import in the module `tree`."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            out.add(node.module.split(".")[0])
    return out


def launch_knobs(tree):
    """`<name>=` for each LAUNCH_KNOBS name a call in the module `tree` passes as a
    keyword (`=` is in no package name, so no import reads as one)."""
    return {
        f"{kw.arg}="
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg in LAUNCH_KNOBS
    }


def content_facts(files, source):
    """{path: frozenset of content facts, or None when its head blob did not parse} for
    the PR's product files: imported_roots and launch_knobs of a Python file's head blob
    (`source(path)`: bytes, or None for no regular file there, which imports nothing).
    With no `source` -- no tree to read -- every product Python file is None: a family
    that needs an import is included, never dropped, and it counts toward depth."""
    out = {}
    for path, change in files.items():
        # A rename by its source and its destination alike (change_kinds).
        product = [
            k for k in _atom_triage.change_kinds(path, change) if k.type == "product"
        ]
        if not product:
            continue
        if not any("python" in k.areas for k in product):
            out[path] = frozenset()
            continue
        data = source(path) if source else None
        tree = _parsed(data)
        if tree is None and (data is not None or source is None):
            out[path] = None
            continue
        found = imported_roots(tree) | launch_knobs(tree) if tree is not None else ()
        out[path] = frozenset(found)
    return out


def derive(files, title="", facts=None):
    """[(family, rules)] for the PR's files: for a diff of prose alone TEXT_ONLY's row
    and NEW_FILE's where it adds a file, else every FAMILIES row the paths' kinds and
    content facts (content_facts; None: none read, so every product Python file is
    unparsed) derive, in table order."""
    kinds = {p: _atom_triage.change_kinds(p, c) for p, c in files.items()}
    if _atom_triage.text_only(_atom_triage.named_paths(files)):
        rows = [TEXT_ONLY] + ([NEW_FILE] if fires(NEW_FILE, files, kinds, {}) else [])
        return [(f.name, f.rules) for f in rows]
    facts = content_facts(files, None) if facts is None else facts
    return [(f.name, f.rules) for f in FAMILIES if fires(f, files, kinds, facts)]


# Rules deliberately absent from every derivation, with the reason. A rule not on this
# list and not emitted by any family is unreachable: documented, and read by nobody, ever.
# The failure is invisible from inside a review -- the ledger only ever sees rules that
# were derived -- so MAPPING.md (`triage.py render`) is what surfaces it.
#
# These 12 ids are rules.md bodies no FAMILIES row carries: the P0 minimal deriver emits
# only ALL_RULES's ids, and these are the rest. Carried over verbatim from
# the pre-pipeline SKILL.md prose, same as every rule here -- they are not dead weight, they
# are P1's raw material for regrowing ATOM's own rule-family axis from real review history.
# Do not trim rules.md to make this list shrink; the gap is the thing to see, not to hide.
_P1_FAMILY_AXIS = (
    "the P0 minimal deriver does not emit this family; P1 owns regrowing "
    "ATOM's full rule-family axis from real ATOM review history, and this "
    "body is its raw material, not dead text"
)
UNREACHABLE_BY_DESIGN = {
    rid: _P1_FAMILY_AXIS
    for rid in (
        "B3",
        "B4",
        "C3",
        "D1b",
        "D5",
        "D6",
        "D8",
        "D9",
        "F1",
        "HK3",
        "HK6",
        "HK7",
    )
}

# Every rule id a family carries: the fallback set when derivation fails, and the
# ids rules.md must hold a body for.
ALL_RULES = " ".join(
    dict.fromkeys(r for f in (TEXT_ONLY,) + FAMILIES for r in f.rules.split())
)


def derived_for(rule_id):
    """The sentence saying which paths derive `rule_id`, from the FAMILIES rows that
    carry it (and TEXT_ONLY's), or '' for none: the one source of every rule's
    derivation, never written by hand in _rules_data."""
    rows = [f for f in (TEXT_ONLY,) + FAMILIES if rule_id in f.rules.split()]
    said = [f"`{f.name}` ({condition(f)}{'; ' + f.why if f.why else ''})" for f in rows]
    return f"Derived by {', '.join(said)}.\n" if said else ""


def rule_text(rule):
    """One rule as rules.md shows it: a housekeeping table row, else its bold heading
    line, the families that derive it (derived_for) and its body."""
    if "trigger" in rule:
        return (
            f"| {rule['id']} {rule['title']} | {rule['trigger']} | {rule['flag']} |\n"
        )
    return f"**{rule['id']} — {rule['title']}\n{derived_for(rule['id'])}{rule['body']}"


def render_rules():
    """rules.md, rendered from _rules_data: the preamble, then each category's heading,
    its intro, its rules in table order and its outro."""
    out = [_rules_data.PREAMBLE]
    for cat in _rules_data.CATEGORIES:
        out.append(f"{cat['heading']}\n{cat['intro']}")
        out += [rule_text(r) for r in _rules_data.RULES if r["category"] == cat["key"]]
        out.append(cat["outro"])
    return "".join(out)


def expand_rules(rule_ids):
    """(text, emitted, unresolved): exactly the derived rules, looked up by id in
    _rules_data, each under its category heading; housekeeping rows under their table's.

    The derivation cuts which rules the reviewer is TOLD to check: over the 20 merged
    ATOM PRs of hostile13 (2026-12), a median of 34.5 of the 53 derivable ids, and every
    rule's text still shipped in SKILL.md once and loaded on every review. Telling a
    reader to ignore what is in front of them is not the same as not putting it there.
    """
    want = set(rule_ids)
    cats = {c["key"]: c for c in _rules_data.CATEGORIES}
    out, emitted, last = [], [], None
    rows = [r for r in _rules_data.RULES if r["id"] in want and "trigger" in r]
    for rule in _rules_data.RULES:
        if rule["id"] not in want or "trigger" in rule:
            continue
        if rule["category"] != last:
            last = rule["category"]
            out.append(f"{cats[last]['heading']}\n\n")
        out.append(rule_text(rule))
        emitted.append(rule["id"])
    if rows:
        head = cats[rows[0]["category"]]
        out.append(f"\n{head['heading']}\n{head['intro']}")
        out += [rule_text(r) for r in rows]
        emitted += [r["id"] for r in rows]
    unresolved = sorted(want - set(emitted))
    return "".join(out).rstrip() + "\n", emitted, unresolved


# ------------------------------------------------------------------- mapping
def condition(family):
    """The paths that derive `family`, in words, for MAPPING.md."""
    if family is TEXT_ONLY:
        return "every path prose"
    where = f"area `{family.area}`" if family.area else "any path"
    out = f"{where}, {'/'.join(sorted(family.types))}"
    if family.unless:
        out += ", not " + "/".join(f"`{a}`" for a in sorted(family.unless))
    if family.facts:
        held = [
            f"passes a call `{f}`" if f.endswith("=") else f"imports `{f}`"
            for f in family.facts
        ]
        out += ", head blob " + " or ".join(held)
    if family.new_only:
        out += ", added by the PR"
    if family.at_least > 1:
        out += f", {family.at_least}+ {'top-level directories' if family.per_top else 'paths'}"
    return out


def render_mapping():
    """MAPPING.md: TEXT_ONLY and FAMILIES, the table derive looks families up in.

    Step 3 carried this table by hand and it drifted: it claimed D9 was derived (D9 is
    scanner-backed and deliberately is not) and omitted 21 rules that are. A mapping
    read out of derive's source drifted the other way: a family named by an expression,
    or emitted one call deeper, was silently left out. Both now read the one table."""
    rows = (TEXT_ONLY,) + FAMILIES
    width = max(len(f.name) for f in rows)
    lines = [
        "# Family -> rule mapping",
        "",
        "Generated by `triage.py render`. Do not edit — regenerate with",
        "`python3 triage.py render`; `triage.py rendered` (the selftest lane) fails",
        "on a copy that differs, which is how a disagreement with the deriver is caught.",
        "",
        f"{len(rows)} families, {len(ALL_RULES.split())} distinct rule ids.",
        "",
        "| family | rules | derived for |",
        "|---|---|---|",
    ]
    for f in rows:
        lines.append(
            f"| `{f.name}`{' ' * (width - len(f.name))} | {f.rules} | {condition(f)}"
            + (f"; {f.why} |" if f.why else " |")
        )
    excl = sorted(UNREACHABLE_BY_DESIGN)
    if excl:
        lines += ["", "Documented but deliberately never derived:", ""]
        for rid in excl:
            lines.append(f"- **{rid}** — {UNREACHABLE_BY_DESIGN[rid]}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- symbol sweep
# The first-party imports the PR adds, resolved against the tree git merged the PR's head
# into its merge target (applies.json `merged_tree`, git merge-tree --write-tree): the
# tree the PR lands as. A module the PR itself adds is in that tree; one deleted on the
# merge target since the PR's base is not. aiter#4994 is the worked example: it imported
# `aiter.ops.flydsl.utils`, which #5116 had deleted from main 19 hours earlier; it merged
# green and was reverted (283e1d4b). A hit is a rebase signal, not an accusation that the
# import was invented. Only what `ast` decides is said: an import, a file or a module it
# cannot decide is counted as not checked, never as resolved.
IMPORT_NODES = (ast.Import, ast.ImportFrom)
# What a module defines that makes its exports undecidable from its own text.
DYNAMIC = ("__getattr__", "__all__")


def _parsed(data):
    """The module `data` (bytes, or None for no file) parses to, or None: also for a
    file nested deeper than this Python's parser reaches (RecursionError, MemoryError:
    each CPython's own limit), which did not parse -- its file is Deep (content_facts)
    and not checked (sweep)."""
    if data is None:
        return None
    try:
        return ast.parse(data)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _key(node):
    return ast.dump(node, include_attributes=False)


def new_imports(head_tree, base_tree):
    """The import statements of `head_tree` that `base_tree` (None: no file) does not
    hold as often, compared as `ast.dump` without positions: an import moved or merely
    reformatted is not new."""
    old = collections.Counter(
        _key(n)
        for n in (ast.walk(base_tree) if base_tree else ())
        if isinstance(n, IMPORT_NODES)
    )
    out = []
    for node in ast.walk(head_tree):
        if not isinstance(node, IMPORT_NODES):
            continue
        if old[_key(node)]:
            old[_key(node)] -= 1
        else:
            out.append(node)
    return out


def module_of(path, node):
    """The absolute module an ImportFrom in the file at `path` names (a relative one
    from the file's own package, its directory), or None when its dots climb past the
    top-level package (Python's "attempted relative import beyond top-level package":
    more dots than the package has parts)."""
    if not node.level:
        return node.module
    parts = list(pathlib.PurePosixPath(path).parent.parts)
    up = node.level - 1
    if up >= len(parts):
        return None
    base = parts[: len(parts) - up]
    return ".".join(base + ([node.module] if node.module else [])) or None


class Tree:
    """One commit's tree, as git ls-tree and cat-file report it (_scope.py)."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev

    def kind(self, path):
        """'blob', 'tree', 'commit' (a submodule) or None."""
        found = _scope.entry(self.root, self.rev, path)
        return found[1] if found else None

    def source(self, path):
        return _scope.blob(self.root, self.rev, path)

    def module(self, name):
        """The file that defines module `name`; '' for a namespace package (a directory
        with no __init__.py); None when the tree holds no such module."""
        rel = name.replace(".", "/")
        for cand in (f"{rel}.py", f"{rel}/__init__.py"):
            if self.kind(cand) == "blob":
                return cand
        return "" if self.kind(rel) == "tree" else None

    def submodule(self, name):
        """The submodule (a gitlink, `commit` in the tree) that holds module `name` or
        one of its packages, or None: what it holds is another repository's tree, which
        this one does not show."""
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            rel = "/".join(parts[:i])
            for cand in (rel, f"{rel}.py"):
                if self.kind(cand) == "commit":
                    return cand
        return None

    def first_party(self, name):
        """Whether `name`'s top-level package or module is in this tree."""
        top = name.split(".")[0]
        return self.kind(top) == "tree" or self.kind(f"{top}.py") == "blob"


def bindings(tree):
    """The names a module binds at its top level (under a top-level if, try, with or
    for included), or None when what it exports is not decidable from its own text: a
    star import, a module `__getattr__`, an `__all__`."""
    names, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, IMPORT_NODES):
            if any(a.name == "*" for a in node.names):
                return None
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                names.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.comprehension)):
            todo.extend(ast.iter_child_nodes(node))
    return None if names.intersection(DYNAMIC) else names


def check_import(path, node, merged):
    """(state, [why it does not resolve]) of one import the PR adds: state `checked`, or
    `other` (not first-party), or `not checked: <why>`. A module in a submodule is not
    checked (Tree.submodule), never unresolved."""
    if isinstance(node, ast.Import):
        mods = [a.name for a in node.names if merged.first_party(a.name)]
        if not mods:
            return "other", []
        absent = [m for m in mods if merged.module(m) is None]
        subs = [s for s in map(merged.submodule, absent) if s]
        whys = [
            f"module '{m}' is not in the merged tree"
            for m in absent
            if not merged.submodule(m)
        ]
        if subs:
            return f"not checked: in the submodule {', '.join(subs)}", whys
        return "checked", whys
    mod = module_of(path, node)
    if mod is None:
        return "not checked: its dots climb out of the tree", []
    if not merged.first_party(mod):
        return "other", []
    where = merged.module(mod)
    if where is None and merged.submodule(mod):
        return f"not checked: in the submodule {merged.submodule(mod)}", []
    if where is None:
        return "checked", [f"module '{mod}' is not in the merged tree"]
    names = [a.name for a in node.names]
    if "*" in names:
        return "not checked: a star import", []
    defined = set()
    if where:
        tree = _parsed(merged.source(where))
        defined = bindings(tree) if tree is not None else None
        if defined is None:
            return f"not checked: what {where} exports is not decidable from it", []
    missing = [
        n for n in names if n not in defined and merged.module(f"{mod}.{n}") is None
    ]
    subs = [s for s in (merged.submodule(f"{mod}.{n}") for n in missing) if s]
    if subs:
        return f"not checked: in the submodule {', '.join(subs)}", []
    return "checked", [
        f"'{n}' is bound neither in {where or mod.replace('.', '/') + '/'} "
        "nor as its submodule"
        for n in missing
    ]


def sweep(scope, merged_tree):
    """(unresolved [(path, import, why)], checked, files read, not checked [(path,
    why)], not first-party) over the PR's Python files at head."""
    root = scope["root"]
    head, base = Tree(root, scope["head"]), Tree(root, scope["merge_base"])
    merged = Tree(root, merged_tree)
    bad, checked, read, skipped, other = [], 0, 0, [], 0
    for path, change in scope["files"].items():
        if change["status"] == "D" or "python" not in _atom_triage.kind(path).areas:
            continue
        if head.kind(path) == "commit":
            skipped.append((path, "a submodule"))
            continue
        tree = _parsed(head.source(path))
        if tree is None:
            skipped.append((path, "no regular file at head that parses as Python"))
            continue
        read += 1
        # A rename's imports at the merge base are its source's (_scope.base_path).
        was = _parsed(base.source(_scope.base_path(path, change)))
        for node in new_imports(tree, was):
            state, whys = check_import(path, node, merged)
            text = ast.unparse(node)
            bad += [(path, text, why) for why in whys]
            if state == "checked":
                checked += 1
            elif state == "other":
                other += 1
            else:
                skipped.append(
                    (path, f"`{text}`: {state.removeprefix('not checked: ')}")
                )
    return bad, checked, read, skipped, other


def render_symbols(scope, applies):
    """symbols.txt: each unresolved import, then what was checked and what was not."""
    if scope.get("files") is None:
        return "NOT CHECKED: git could not name the PR's files (scope.json)\n"
    tree = applies.get("merged_tree")
    if not tree:
        return (
            "NOT CHECKED: git did not merge the PR's head into its merge target "
            "(applies.json), so there is no merged tree to resolve its imports in\n"
        )
    bad, checked, read, skipped, other = sweep(scope, tree)
    out = [
        f"UNRESOLVED-IMPORT: {why}\n  added by {path}: {text}"
        for path, text, why in bad
    ]
    out.append(
        f"checked {checked} first-party import(s) the PR adds, in {read} Python "
        f"file(s), against the merged tree {tree[:12]}; {other} not first-party; "
        f"{len(skipped)} not checked" + (":" if skipped else "")
    )
    out += [f"  not checked: {path}: {why}" for path, why in skipped]
    return "\n".join(out) + "\n"


USAGE = """usage: triage.py rules <title> <rules.json> <scope.json>
       triage.py symbols <scope.json> <applies.json>
       triage.py expand <rules.json>
       triage.py render [<dir>]
       triage.py rendered [<dir>]"""


def rules_mode(title, facts, scope_path):
    """rules.txt on stdout and the same facts as rules.json (for _panel.py, so no reader
    has to find them in the text again). The PR's files are scope.json's, git's own list
    (_scope.py), each read from git path by path."""
    try:
        files = scoped_files(scope_path)
        content = content_facts(files or {}, head_source(scope_path))
        types = derive(files, title, content) if files else []
    except (
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        _scope.ScopeError,
    ) as exc:
        # Never take the review down for its input, and never silently narrow it: a
        # scope.json or a blob this cannot read (a file, its JSON, a field read_scope
        # refused, git itself) falls back to the full rule set, the pre-derivation
        # behaviour. Anything else is this code's bug, and fails the run.
        print(
            f"  DERIVATION FAILED ({type(exc).__name__}: {exc}) -- falling back to all rules",
            file=sys.stderr,
        )
        print(f"    [derivation-failed     ] {ALL_RULES}")
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    if not types:
        print("    [underivable           ] " + ALL_RULES)
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    rules = sorted({r for _, rs in types for r in rs.split()})
    print(
        f"  files={len(files)}  types={len(types)}  rules={len(rules)}/{len(ALL_RULES.split())}"
    )
    depth = _atom_triage.depth(files, content)
    print(coverage_line(files))
    print(f"  depth: {depth[0]} -- {depth[1]}")
    # A rename's tier is the stricter of its source's and its destination's.
    areas = {
        p: frozenset().union(*(k.areas for k in _atom_triage.change_kinds(p, c)))
        for p, c in files.items()
    }
    tiers = {
        p: "TIER1" if "tier1" in a else "TIER2" if "tier2" in a else "TIER3"
        for p, a in areas.items()
    }
    _atom_triage.write_facts(
        facts, coverage_text(files), depth, rules, [n for n, _ in types], tiers
    )
    for n, rs in types:
        print(f"    [{n:20s}] {rs}")
    return 0


def expand_mode(facts):
    """The bodies of rules.json's rules; exit 1 naming any _rules_data lacks."""
    rule_ids = json.loads(pathlib.Path(facts).read_text(encoding="utf-8"))["rules"]
    text, emitted, missing = expand_rules(rule_ids)
    sys.stdout.write(text)
    if missing:
        # A derived rule with no body is a rule table that drifted from the deriver.
        # Say so loudly: silently emitting 11 of 12 reads exactly like emitting 12.
        print(
            f"\nMISSING-RULE-TEXT: {' '.join(missing)} derived but not found in "
            "_rules_data.py",
            file=sys.stderr,
        )
        return 1
    print(f"\n({len(emitted)} rule bodies)", file=sys.stderr)
    return 0


# The files rendered from data, each with its renderer: never edited by hand.
RENDERED = (("rules.md", render_rules), ("MAPPING.md", render_mapping))
HERE = pathlib.Path(__file__).resolve().parent


def render_mode(where, check):
    """Write each RENDERED file into `where`, or with `check` compare it there and exit
    1 naming every one that differs from its render (difflib's unified diff)."""
    bad = 0
    for name, render in RENDERED:
        path, want = pathlib.Path(where) / name, render()
        if not check:
            path.write_text(want, encoding="utf-8")
            continue
        have = path.read_text(encoding="utf-8") if path.is_file() else ""
        if have != want:
            bad += 1
            sys.stdout.writelines(
                difflib.unified_diff(
                    have.splitlines(True),
                    want.splitlines(True),
                    str(path),
                    f"{name} (rendered)",
                )
            )
            print(f"NOT-RENDERED: {path} differs from `triage.py render`")
    return 1 if bad else 0


def main(argv):
    _panel.git_stdio()
    if argv[:1] in (["render"], ["rendered"]) and len(argv) <= 2:
        return render_mode(argv[1] if len(argv) == 2 else HERE, argv[0] == "rendered")
    if len(argv) == 4 and argv[0] == "rules":
        return rules_mode(*argv[1:])
    if len(argv) == 2 and argv[0] == "expand":
        return expand_mode(argv[1])
    if len(argv) == 3 and argv[0] == "symbols":
        scope, applies = (
            json.loads(pathlib.Path(a).read_text(encoding="utf-8")) for a in argv[1:]
        )
        sys.stdout.write(render_symbols(scope, applies))
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
