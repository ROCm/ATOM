# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a Python method does on every run, for B5's INIT-BYPASS rows
(`_init_bypass.py`): the `self.x` it reads and the `self.m()` it calls on every path
through its body that completes -- by `return` or by running off its end.

A path that raises does not complete, so a guard (`if n > 1: raise ...`) leaves the
reads after it on every path (ATOM#3353: `preprocess` raises on n > 1, then calls
`preprocess_fanout`, which reads the new field). Any statement of a `try` body may
raise into a handler, so each handler is one more way through the `try`.

One walk, one rule for every compound statement: a flow maps each way a statement
can end -- `fall` (on to the next statement), `ret` (return from the method), `brk`
(break or continue out of a loop) -- to what every path ending that way does. A
sequence carries `fall` into the next statement; alternatives (an `if`'s branches,
`match` cases, a `try`'s body and handlers) keep what all of them do; a loop's body
may run no times; `finally` runs on every way out. Inside an expression only what is
always evaluated counts: the first operand of `and`/`or`, a conditional
expression's test, a comprehension's first iterable -- never a lambda's body or an
`assert`'s message. ATOM-only code, linted.
"""

import ast
import functools

FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LOOPS = (ast.For, ast.AsyncFor, ast.While)
TRIES = (ast.Try, getattr(ast, "TryStar", ast.Try))
MATCH = getattr(ast, "Match", ())  # 3.10's
NOTHING = frozenset()
FALL = {"fall": NOTHING}


def _self_attr(e):
    return isinstance(e, ast.Attribute) and getattr(e.value, "id", "") == "self"


def _eager_children(e):
    """The sub-expressions evaluated whenever `e` is."""
    if isinstance(e, ast.BoolOp):
        return e.values[:1]
    if isinstance(e, ast.IfExp):
        return [e.test]
    if isinstance(e, FUNCS):
        return []
    if isinstance(e, COMPREHENSIONS):
        return [e.generators[0].iter]
    return list(ast.iter_child_nodes(e))


def expr_does(e):
    """("read", field) and ("call", method) evaluating `e` always makes."""
    does, todo = set(), [e]
    while todo:
        n = todo.pop()
        if _self_attr(n) and isinstance(n.ctx, ast.Load):
            does.add(("read", n.attr))
        if isinstance(n, ast.Call) and _self_attr(n.func):
            does.add(("call", n.func.attr))
        todo += _eager_children(n)
    return frozenset(does)


def _both(a, b):
    return b if a is None else a & b


def _alternatives(*flows):
    """One of several flows runs: per way out, what every one ending that way does."""
    out = {}
    for flow in flows:
        for end, does in flow.items():
            out[end] = _both(out.get(end), does)
    return out


def _then(first, second):
    """`first`, and where it falls through, `second`."""
    out = {end: does for end, does in first.items() if end != "fall"}
    if "fall" in first:
        for end, does in second.items():
            out[end] = _both(out.get(end), first["fall"] | does)
    return out


def _after(does, flow):
    return {end: does | d for end, d in flow.items()}


def block_flow(body):
    return functools.reduce(lambda f, st: _then(f, stmt_flow(st)), body, FALL)


def _catches_all(p):
    """A pattern every subject matches: `_`, a bare name, or an `|` holding one."""
    if isinstance(p, ast.MatchAs):
        return p.pattern is None or _catches_all(p.pattern)
    return isinstance(p, ast.MatchOr) and any(_catches_all(x) for x in p.patterns)


def _match_flow(st):
    ways = [block_flow(c.body) for c in st.cases]
    if not any(c.guard is None and _catches_all(c.pattern) for c in st.cases):
        ways.append(FALL)  # no case matches
    return _after(expr_does(st.subject), _alternatives(*ways))


def _loop_flow(st):
    """The body may run no times: only what returns from inside it carries it."""
    head = expr_does(st.test if isinstance(st, ast.While) else st.iter)
    out = {"fall": head}
    for part in (block_flow(st.body), block_flow(st.orelse)):
        if "ret" in part:
            out["ret"] = _both(out.get("ret"), head | part["ret"])
    return out


def _try_flow(st):
    ran = _then(block_flow(st.body), block_flow(st.orelse))
    tried = _alternatives(ran, *(block_flow(h.body) for h in st.handlers))
    final, out = block_flow(st.finalbody), {}
    for end, does in tried.items():
        for end2, does2 in _then({"fall": does}, final).items():
            way = end if end2 == "fall" else end2
            out[way] = _both(out.get(way), does2)
    return out


def _simple_flow(st):
    if isinstance(st, ast.Raise):
        return {}  # a raising path does not complete
    if isinstance(st, ast.Return):
        return {"ret": expr_does(st)}
    if isinstance(st, (ast.Break, ast.Continue)):
        return {"brk": NOTHING}
    if isinstance(st, FUNCS):
        return FALL
    if isinstance(st, ast.Assert):
        return {"fall": expr_does(st.test)}
    if isinstance(st, ast.AugAssign) and _self_attr(st.target):
        return {"fall": expr_does(st.value) | {("read", st.target.attr)}}
    return {"fall": expr_does(st)}


def stmt_flow(st):
    """The flow of one statement, every compound statement by the same rule."""
    if isinstance(st, ast.If):
        branches = _alternatives(block_flow(st.body), block_flow(st.orelse))
        return _after(expr_does(st.test), branches)
    if isinstance(st, MATCH):
        return _match_flow(st)
    if isinstance(st, LOOPS):
        return _loop_flow(st)
    if isinstance(st, TRIES):
        return _try_flow(st)
    if isinstance(st, (ast.With, ast.AsyncWith)):
        items = frozenset().union(*(expr_does(i.context_expr) for i in st.items))
        return _after(items, block_flow(st.body))
    return _simple_flow(st)


def always_reads(fn):
    """(self fields read, self methods called) on every completing run of `fn`."""
    flow = block_flow(fn.body)
    ends = [flow[end] for end in ("fall", "ret") if end in flow]
    does = functools.reduce(frozenset.intersection, ends) if ends else NOTHING
    return {n for k, n in does if k == "read"}, {n for k, n in does if k == "call"}
