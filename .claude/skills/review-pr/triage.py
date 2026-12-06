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
import ast, collections, json, re, sys, pathlib  # re: rules.md's own anchors, expand_rules
from collections import OrderedDict
from typing import NamedTuple, Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _atom_triage  # ATOM-only and linted: file type, areas, depth, STEPn sections
import _scope  # the PR's files and their blobs, from git

def scoped_files(scope_path):
    """`rules`' input: the PR's files as _scope.py recorded them (scope.json `files`,
    git's own list, read from `-z` output), each with its added-line count, git's
    numstat; None when git could not name them. A name with a space, or one git
    quotes, is as it is."""
    kept = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8"))
    if kept.get("files") is None:
        return None
    return OrderedDict((path, {"added": change["additions"]})
                       for path, change in kept["files"].items())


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
    code = {path: f for path, f in files.items() if _atom_triage.kind(path).type != "test"}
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


class Family(NamedTuple):
    """One rule family: its rules, and the paths that derive it, by `_atom_triage.kind`
    alone. It is derived when at least `at_least` of the PR's paths -- or of their
    top-level directories, with `per_top` -- have a type in `types`, are in area `area`
    (None: any path) and in none of the areas `unless`."""

    name: str
    rules: str
    area: Optional[str] = None
    types: frozenset = CODE
    unless: frozenset = frozenset()
    at_least: int = 1
    per_top: bool = False


# A diff with no code in it -- docs, the skill's own prose -- has no surface for any code
# family, but docs can lie and every PR has squash text: this row alone, when every path
# is prose (_atom_triage.text_only).
TEXT_ONLY = Family("text-only", "K1 K2", types=frozenset(("prose",)))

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
    # What a diff calls, branches on, casts, captures, shards, reads from the environment,
    # compares against a sentinel, keeps in a tracking set, hands between streams or
    # mutates on a batch is in its text, which triage does not read: every one of these is
    # asked of every change to code under atom/.
    Family("aiter-dep", "E1 B5", "atom"),
    Family("dispatch-change", "B1 B2 B6", "atom"),
    Family("fp8-quant", "C1 C2", "atom"),
    Family("cudagraph-capture", "D1 D4", "atom"),
    Family("ep-tp-shapes", "A3 B2", "atom"),
    Family("env-var-registry", "HK5", "atom"),
    Family("temp-script", "HK1", "temp-script"),
    Family("incomplete-code", "HK4"),
    # Three or more top-level directories.
    Family("scattered-diff", "HK2", types=EVERY, at_least=3, per_top=True),
    Family("sentinel-value", "D10", "atom"),
    Family("unbounded-tracking-set", "F2", "atom"),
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
    Family("stream-lifetime", "G1 G1b", "atom"),
    Family("scheduledbatch-mutation", "H1", "atom"),
    Family("batch-consumer-purity", "H2", "model-runner"),
    # E4 (ATOM#2465, #1104, #2510, #1593): a kernel or a kernel-switching env var landed
    # in ATOM's product code instead of aiter.
    Family("production-kernel-belongs-in-aiter", "E4", "atom", PRODUCT),
    # B7 (ATOM#755): a parallel-linear constructor with no prefix= -- a call spans hunks,
    # so the reviewer is asked about every one in model construction code.
    Family("model-construction-code", "B7", "model-construction", PRODUCT),
    # I1 (issue #1417, PR #1423, #1573): today's locus of the stateful-cache invariant.
    Family("stateful-prefix-cache", "I1", "stateful-cache"),
    # J1, the iron rule (user, 2026-12-01): product code under atom/ must not leave the
    # process environment changed. process_env.py is the home of the allowed forms;
    # atom/plugin/ runs in a host engine's process, which ATOM does not own.
    Family("atom-process-code", "J1", "atom", PRODUCT,
           frozenset(("plugin", "process-env-module"))),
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
    # Triton (T1 T3 T6 T8), ported from aiter's own review-pr skill; T8 exempts tests,
    # where a pinned launch knob is pinned on purpose.
    Family("triton-mask-bounds", "T1", "triton"),
    Family("triton-launch-cfg", "T3", "triton"),
    Family("triton-grid-map", "T6", "triton"),
    Family("triton-launch-knob-hardcoded", "T8", "triton", PRODUCT),
    Family("generic-code", "A1 B1 D4"),
    # Family K (rules.md § K): REVIEW.md's checklist. Which file is code is
    # _atom_triage.py's; whether each check applies is the reviewer's.
    Family("review-text", "K1 K2", types=EVERY),
    Family("review-evidence", "K5 K8", types=EVERY),
    Family("product-code", "K3 K4 K6 K7 K9 K10", types=PRODUCT),
)


def fires(family, kinds):
    """Whether `family` is derived for the paths `kinds` ({path: Kind})."""
    counted = {k.top if family.per_top else path for path, k in kinds.items()
               if k.type in family.types
               and (family.area is None or family.area in k.areas)
               and not family.unless & k.areas}
    return len(counted) >= family.at_least


def derive(files, title=""):
    """[(family, rules)] for the PR's files: TEXT_ONLY's row for a diff of prose alone,
    else every FAMILIES row the paths' kinds derive, in table order."""
    if _atom_triage.text_only(list(files)):
        return [(TEXT_ONLY.name, TEXT_ONLY.rules)]
    kinds = {p: _atom_triage.kind(p) for p in files}
    return [(f.name, f.rules) for f in FAMILIES if fires(f, kinds)]


# Rules deliberately absent from every derivation, with the reason. A rule not on this
# list and not emitted by any family is unreachable: documented, and read by nobody, ever.
# The failure is invisible from inside a review -- the ledger only ever sees rules that
# were derived -- so `triage.py mapping` is what surfaces it.
#
# These 12 ids are rules.md bodies no FAMILIES row carries: the P0 minimal deriver emits
# only ALL_RULES's ids, and these are the rest. Carried over verbatim from
# the pre-pipeline SKILL.md prose, same as every rule here -- they are not dead weight, they
# are P1's raw material for regrowing ATOM's own rule-family axis from real review history.
# Do not trim rules.md to make this list shrink; the gap is the thing to see, not to hide.
_P1_FAMILY_AXIS = ("the P0 minimal deriver does not emit this family; P1 owns regrowing "
                   "ATOM's full rule-family axis from real ATOM review history, and this "
                   "body is its raw material, not dead text")
UNREACHABLE_BY_DESIGN = {rid: _P1_FAMILY_AXIS for rid in (
    "B3", "B4", "C3", "D1b", "D5", "D6", "D8", "D9", "F1",
    "HK3", "HK6", "HK7",
)}

# Every rule id a family carries: the fallback set when derivation fails, and the
# ids rules.md must hold a body for.
ALL_RULES = " ".join(dict.fromkeys(
    r for f in (TEXT_ONLY,) + FAMILIES for r in f.rules.split()))


def expand_rules(rule_ids, rules_md):
    """Full text of exactly the derived rules, each under its category heading.

    The derivation cut which rules the reviewer is TOLD to check from 44 to a median
    of 12, but every rule's text still shipped in SKILL.md and loaded on every review:
    383 lines of rule bodies against a median need of 103. Telling a reader to ignore
    73% of what is in front of them is not the same as not putting it there."""
    want = set(rule_ids)
    lines = rules_md.split("\n")
    starts = [(i, m.group(1)) for i, l in enumerate(lines)
              if (m := re.match(r"\*\*([A-Z]+\d+[a-z]?) — ", l))]
    heading, head_at = None, {}
    for i, l in enumerate(lines):
        if l.startswith("### "):
            heading = l
        head_at[i] = heading
    # Housekeeping rules are documented as table rows, not `**HKn — **` blocks. Treating
    # them as a missing body reported 277 of 600 PRs as drifted when nothing had drifted.
    # (STEP4 is an ordinary body, under rules.md's `### STEP` heading.)
    table_rows, table_head = {}, []
    # Both assignments of this flag are equivalent mutants today and that is contingent,
    # not safe: the flag is closed by the first `###` before any table row appears, and
    # nothing after Housekeeping carries a table, so flipping either changes no output.
    # Move a table into the span this scan walks and the equivalence ends -- rows from
    # another section would be emitted as housekeeping rules. No test can distinguish the
    # two today; writing one that passes regardless would only have flattered the score.
    in_hk = False
    for i, l in enumerate(lines):
        if l.startswith("### Housekeeping"):
            in_hk = True
            continue
        if in_hk and l.startswith("### "):
            in_hk = False
        if not in_hk:
            continue
        if l.startswith("|") and len(table_head) < 2:
            table_head.append(l)
        for rid in re.findall(r"\b(HK\d+[a-z]?)\b", l):
            if l.startswith("|"):
                table_rows.setdefault(rid, l)

    out, emitted, last_head = [], [], None
    for (i, rid), (j, _) in zip(starts, starts[1:] + [(len(lines), "")]):
        if rid not in want:
            continue
        k = i
        while k < j and not lines[k].startswith(("### ", "## ")):
            k += 1
        if head_at[i] and head_at[i] != last_head:
            last_head = head_at[i]
            out.append(head_at[i])
            out.append("")
        out.extend(lines[i:k])
        emitted.append(rid)

    hk = [r for r in sorted(want) if r in table_rows]
    if hk:
        out += ["", "### Housekeeping (quick scan)", ""] + table_head
        out += [table_rows[r] for r in hk]
        emitted += hk

    unresolved = sorted(want - set(emitted))
    return "\n".join(out).rstrip() + "\n", emitted, unresolved


# ------------------------------------------------------------------- mapping
def condition(family):
    """The paths that derive `family`, in words, for MAPPING.md."""
    if family is TEXT_ONLY:
        return "every path prose"
    where = f"area `{family.area}`" if family.area else "any path"
    out = f"{where}, {'/'.join(sorted(family.types))}"
    if family.unless:
        out += ", not " + "/".join(f"`{a}`" for a in sorted(family.unless))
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
    lines = ["# Family -> rule mapping",
             "",
             "Generated by `triage.py mapping`. Do not edit — regenerate with",
             "`python3 triage.py mapping > MAPPING.md` and diff, which is how a",
             "disagreement between this file and the deriver is caught.",
             "",
             f"{len(rows)} families, {len(ALL_RULES.split())} distinct rule ids.",
             "",
             "| family | rules | derived for |",
             "|---|---|---|"]
    for f in rows:
        lines.append(f"| `{f.name}`{' ' * (width - len(f.name))} | {f.rules} | {condition(f)} |")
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
    """The module `data` (bytes, or None for no file) parses to, or None."""
    if data is None:
        return None
    try:
        return ast.parse(data)
    except (SyntaxError, ValueError):
        return None


def _key(node):
    return ast.dump(node, include_attributes=False)


def new_imports(head_tree, base_tree):
    """The import statements of `head_tree` that `base_tree` (None: no file) does not
    hold as often, compared as `ast.dump` without positions: an import moved or merely
    reformatted is not new."""
    old = collections.Counter(
        _key(n) for n in (ast.walk(base_tree) if base_tree else ())
        if isinstance(n, IMPORT_NODES))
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
    `other` (not first-party), or `not checked: <why>`."""
    if isinstance(node, ast.Import):
        mods = [a.name for a in node.names if merged.first_party(a.name)]
        if not mods:
            return "other", []
        return "checked", [f"module '{m}' is not in the merged tree"
                           for m in mods if merged.module(m) is None]
    mod = module_of(path, node)
    if mod is None:
        return "not checked: its dots climb out of the tree", []
    if not merged.first_party(mod):
        return "other", []
    where = merged.module(mod)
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
    missing = [n for n in names
               if n not in defined and merged.module(f"{mod}.{n}") is None]
    return "checked", [f"'{n}' is bound neither in {where or mod.replace('.', '/') + '/'} "
                       "nor as its submodule" for n in missing]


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
        tree = _parsed(head.source(path))
        if tree is None:
            skipped.append((path, "no regular file at head that parses as Python"))
            continue
        read += 1
        for node in new_imports(tree, _parsed(base.source(path))):
            state, whys = check_import(path, node, merged)
            text = ast.unparse(node)
            bad += [(path, text, why) for why in whys]
            if state == "checked":
                checked += 1
            elif state == "other":
                other += 1
            else:
                skipped.append((path, f"`{text}`: {state.removeprefix('not checked: ')}"))
    return bad, checked, read, skipped, other


def render_symbols(scope, applies):
    """symbols.txt: each unresolved import, then what was checked and what was not."""
    if scope.get("files") is None:
        return "NOT CHECKED: git could not name the PR's files (scope.json)\n"
    tree = applies.get("merged_tree")
    if not tree:
        return ("NOT CHECKED: git did not merge the PR's head into its merge target "
                "(applies.json), so there is no merged tree to resolve its imports in\n")
    bad, checked, read, skipped, other = sweep(scope, tree)
    out = [f"UNRESOLVED-IMPORT: {why}\n  added by {path}: {text}" for path, text, why in bad]
    out.append(f"checked {checked} first-party import(s) the PR adds, in {read} Python "
               f"file(s), against the merged tree {tree[:12]}; {other} not first-party; "
               f"{len(skipped)} not checked" + (":" if skipped else ""))
    out += [f"  not checked: {path}: {why}" for path, why in skipped]
    return "\n".join(out) + "\n"


USAGE = """usage: triage.py rules <title> <rules.json> <scope.json>
       triage.py symbols <scope.json> <applies.json>
       triage.py expand <rules.json> <rules.md>
       triage.py mapping"""


def rules_mode(title, facts, scope_path):
    """rules.txt on stdout and the same facts as rules.json (for _panel.py, so no reader
    has to find them in the text again). The PR's files are scope.json's, git's own list
    (_scope.py), each read from git path by path."""
    try:
        files = scoped_files(scope_path)
        types = derive(files, title) if files else []
    except Exception as exc:
        # Never take the review down, and never silently narrow it: files this cannot
        # read fall back to the full rule set, which is the pre-derivation behaviour.
        print(f"  DERIVATION FAILED ({type(exc).__name__}: {exc}) -- falling back to all rules",
              file=sys.stderr)
        print(f"    [derivation-failed     ] {ALL_RULES}")
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    if not types:
        print("    [underivable           ] " + ALL_RULES)
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    rules = sorted({r for _, rs in types for r in rs.split()})
    print(f"  files={len(files)}  types={len(types)}  rules={len(rules)}/{len(ALL_RULES.split())}")
    depth = _atom_triage.depth(files, types)
    print(coverage_line(files))
    print(f"  depth: {depth[0]} -- {depth[1]}")
    areas = {p: _atom_triage.kind(p).areas for p in files}
    tiers = {p: "TIER1" if "tier1" in a else "TIER2" if "tier2" in a else "TIER3"
             for p, a in areas.items()}
    _atom_triage.write_facts(facts, coverage_text(files), depth, rules,
                             [n for n, _ in types], tiers)
    for n, rs in types:
        print(f"    [{n:20s}] {rs}")
    return 0


def expand_mode(facts, rules_md):
    """The bodies of rules.json's rules; exit 1 naming any rules.md lacks."""
    rule_ids = json.loads(pathlib.Path(facts).read_text(encoding="utf-8"))["rules"]
    text, emitted, missing = expand_rules(rule_ids, pathlib.Path(rules_md).read_text())
    sys.stdout.write(text)
    if missing:
        # A derived rule with no body is a rules.md that drifted from the deriver.
        # Say so loudly: silently emitting 11 of 12 reads exactly like emitting 12.
        print(f"\nMISSING-RULE-TEXT: {' '.join(missing)} derived but not found in "
              f"{rules_md}", file=sys.stderr)
        return 1
    print(f"\n({len(emitted)} rule bodies)", file=sys.stderr)
    return 0


def main(argv):
    if argv == ["mapping"]:
        sys.stdout.write(render_mapping())
        return 0
    if len(argv) == 4 and argv[0] == "rules":
        return rules_mode(*argv[1:])
    if len(argv) == 3 and argv[0] == "expand":
        return expand_mode(*argv[1:])
    if len(argv) == 3 and argv[0] == "symbols":
        scope, applies = (json.loads(pathlib.Path(a).read_text(encoding="utf-8"))
                          for a in argv[1:])
        sys.stdout.write(render_symbols(scope, applies))
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
