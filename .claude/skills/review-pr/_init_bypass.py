# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""B5's INIT-BYPASS rows (`_merged_tree.py`): a field this PR's `Cls.__init__`
starts setting, on a class that the merged tree builds with `Cls.__new__`.

ATOM#3353 -> #3921: two tests main had added while the PR was open built
InputOutputProcessor with __new__, never set the new `_greedy_ids_only`, and main
went red after the merge. ATOM#3810 -> #4139: the prefill token-graph test's helper
built SparseMHAPagedAttentionImpl with `object.__new__` and never set
`qkv_chain_codes`. A row needs a method that always reads the field on a path the
builder's object reaches; reads inside a branch are not counted. ATOM-only, linted.
"""

import ast
import collections
import re

from _gitobj import blob, grep
from triage import TEST_PATH, parse

ASSIGNS = (ast.Assign, ast.AnnAssign, ast.AugAssign)
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
# `try` and, from 3.11, `try` with `except*`.
TRIES = (ast.Try, getattr(ast, "TryStar", ast.Try))
LAZY = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _self_targets(node):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [
        t.attr
        for t in targets
        if isinstance(t, ast.Attribute) and getattr(t.value, "id", "") == "self"
    ]


def _body_names(cls):
    names = set()
    for s in cls.body:
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            tgts = s.targets if isinstance(s, ast.Assign) else [s.target]
            names |= {t.id for t in tgts if isinstance(t, ast.Name)}
    return names


def init_fields(src, path, scan):
    """{class: (fields its __init__ sets on self, names its body sets, __init__
    line, field -> methods that always read it)}."""
    tree = scan.parse_py(src, path)
    out = {}
    for c in [n for n in tree.body if isinstance(n, ast.ClassDef)] if tree else []:
        try:
            readers = field_readers(c)
        except RecursionError:
            scan.unparsed.add(path)
            return {}
        for fn in c.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                fields = set()
                for n in ast.walk(fn):
                    if isinstance(n, ASSIGNS):
                        fields.update(_self_targets(n))
                out[c.name] = (fields, _body_names(c), fn.lineno, readers)
    return out


def _is_self_attr(e):
    return isinstance(e, ast.Attribute) and getattr(e.value, "id", "") == "self"


def always_reads(fn):
    """(self fields read, self methods called) on EVERY run of `fn`: its
    straight-line statements (with/try bodies and `finally` included), an `if`'s
    test, a `match`'s subject, the first operand of `and`/`or`. A field read only
    inside a branch -- an `if` body, one `case` -- raises only when that branch runs;
    measured on main, "read anywhere" flagged a test on most PRs that add an
    __init__ field, all green."""
    reads, calls = set(), set()

    def expr(e):
        if isinstance(e, ast.BoolOp):
            expr(e.values[0])
            return
        if isinstance(e, ast.IfExp):
            expr(e.test)
            return
        if isinstance(e, LAZY):
            return
        if _is_self_attr(e) and isinstance(e.ctx, ast.Load):
            reads.add(e.attr)
        if isinstance(e, ast.Call) and _is_self_attr(e.func):
            calls.add(e.func.attr)
        for c in ast.iter_child_nodes(e):
            expr(c)

    def stmts(body):
        for st in body:
            if isinstance(st, (ast.If, ast.While)):
                expr(st.test)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                expr(st.iter)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for it in st.items:
                    expr(it.context_expr)
                stmts(st.body)
            elif isinstance(st, TRIES):
                stmts(st.body)
                stmts(st.finalbody)
            elif isinstance(st, ast.Match):
                expr(st.subject)
            elif not isinstance(st, FUNCS + (ast.ClassDef,)):
                expr(st)

    stmts(fn.body)
    return reads, calls


def field_readers(cls):
    """field -> the class's methods (other than __init__) that read `self.field` on
    every run, directly or through a `self.method()` they always call."""
    reads, calls = {}, {}
    for fn in cls.body:
        if isinstance(fn, FUNCS) and fn.name != "__init__":
            reads[fn.name], calls[fn.name] = always_reads(fn)
    for _ in range(4):  # a few hops of self.m() -> self.n() is all a test reaches
        for m in reads:
            for callee in calls[m]:
                reads[m] |= reads.get(callee, set())
    out = collections.defaultdict(set)
    for m, fields in reads.items():
        for f in fields:
            out[f].add(m)
    return out


def _enclosing_fn(tree, line):
    best = None
    for n in ast.walk(tree):
        if (
            isinstance(n, FUNCS)
            and n.lineno <= line <= (n.end_lineno or n.lineno)
            and (best is None or n.lineno > best.lineno)
        ):
            best = n
    return best


def _base_init(parent, node):
    """`Base.__init__(obj, ...)` initialises obj itself; it hands nothing on."""
    func = getattr(parent, "func", None)
    return (
        isinstance(parent, ast.Call)
        and isinstance(func, ast.Attribute)
        and func.attr == "__init__"
        and bool(parent.args)
        and parent.args[0] is node
    )


def _built_var(fn, line):
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Assign)
            and n.lineno == line
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
        ):
            return n.targets[0].id
    return None


def builder_use(src, line, scan, path):
    """(text of the function holding `line`, how the object built there leaves it):
    "handed" when passed to a call or stored anywhere but its own attributes
    (ATOM#3353's fixture put it in the engine state a route then drove), "returned"
    when returned or yielded (a helper; its caller is in the same file), "kept"
    otherwise. `Base.__init__(obj)` on the object itself hands nothing on: counting
    it made ATOM#3810's fused_index_select helper, whose tests never reach the
    field, read like its prefill token-graph helper, whose tests do."""
    tree = scan.parse_py(src, path)
    fn = _enclosing_fn(tree, line) if tree is not None else None
    if fn is None:
        return src, "handed"
    text = "\n".join(src.split("\n")[fn.lineno - 1 : fn.end_lineno])
    var = _built_var(fn, line)
    if var is None:
        return text, "handed"
    parents = {c: p for p in ast.walk(fn) for c in ast.iter_child_nodes(p)}
    mode = "kept"
    for n in ast.walk(fn):
        if not (isinstance(n, ast.Name) and n.id == var):
            continue
        if not isinstance(n.ctx, ast.Load):
            continue
        p = parents.get(n)
        if (isinstance(p, ast.Attribute) and p.value is n) or _base_init(p, n):
            continue
        if isinstance(p, (ast.Return, ast.Yield)):
            mode = "returned"
            continue
        return text, "handed"
    return text, mode


def _new_builders(scan, cls):
    pat = rf"\b{cls}\.__new__\(|object\.__new__\(\s*(\w+\.)*{cls}\b"
    out = grep(scan.root, "-n", "-E", "-e", pat, scan.tree, "--", "*.py")
    for hit in out.splitlines():
        parts = hit.split(":", 3)
        if len(parts) == 4 and parts[2].isdigit():
            yield parts[1], int(parts[2]), parts[3]


def _at_head(scan, head, hpath, htext):
    """Whether the PR's head has this builder line: its own CI ran that one."""
    src = blob(scan.root, head, hpath)
    return src is not None and htext.strip() in {x.strip() for x in src.split("\n")}


def _lost(fresh, body, readers, mode, called):
    """Fields a reader can reach and the builder never sets. Lost only where
    something can read the field: the builder calls a method that reads it, or hands
    the object on. A test that builds the object to call one unrelated method is
    fine."""
    return [
        f
        for f in fresh
        if not re.search(rf"\b{re.escape(f)}\b", body)
        and readers.get(f)
        and (mode == "handed" or readers[f] & called)
    ]


def _bypass_rows(scan, head, where, cls, fresh, readers):
    rows = []
    for hpath, hline, htext in _new_builders(scan, cls):
        # Only builders the PR's head does not have: the ones main added since are
        # what nothing has run against the new __init__ (ATOM#3353's two).
        if _at_head(scan, head, hpath, htext):
            continue
        hsrc = blob(scan.root, scan.tree, hpath) or ""
        body, mode = builder_use(hsrc, hline, scan, hpath)
        # A helper that returns the object: its callers are in this file.
        called = set(re.findall(r"\.(\w+)\(", hsrc if mode == "returned" else body))
        lost = _lost(fresh, body, readers, mode, called)
        if not lost:
            continue
        via = sorted({m for f in lost for m in readers.get(f, set()) & called})
        how = f"calls {', '.join(via)}" if via else "hands the object on"
        text = (
            f"builds {cls} with __new__, {how}, and never sets {', '.join(lost)}, "
            f"which this PR's {cls}.__init__ ({where}) now sets"
        )
        rows.append((hpath, hline, text))
    return rows


def init_bypass(diff_text, scan, mbase, head):
    """[(path, line, text)]: `Cls.__new__` builders in the merged tree that never
    set a field this PR's `Cls.__init__` starts setting (no class default covers)."""
    rows = []
    for path in parse(diff_text):
        if not path.endswith(".py") or TEST_PATH.search(path):
            continue
        old_src, new_src = blob(scan.root, mbase, path), blob(scan.root, head, path)
        if not old_src or not new_src:
            continue
        old, new = init_fields(old_src, path, scan), init_fields(new_src, path, scan)
        for cls, (fields, names, line, readers) in new.items():
            if cls not in old:
                continue
            fresh = sorted(fields - old[cls][0] - names)
            if fresh:
                where = f"{path}:{line}"
                rows += _bypass_rows(scan, head, where, cls, fresh, readers)
    return rows
