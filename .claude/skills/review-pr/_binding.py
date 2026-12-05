# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether a Python call binds to a signature, decided the way `inspect.Signature.bind`
decides it, for B5 (`_merged_tree.py`).

A call is reduced to its shape: how many positional arguments, which keyword names,
and whether a `*` or `**` spread fills slots no one can count. `bind_problem` says why
a shape cannot bind to a signature. Both of B5's questions are that one check:

  a caller is broken by a signature change iff its shape binds to the old signature
  and not to the new one; a signature narrows iff some shape does.

`narrows` asks it of the finite set of shapes `shapes(old)` that stands for every call
binding to `old` (per positional count: the required keywords, each optional one, an
unknown one where `**kw` takes it). Counting parameters instead missed a parameter
made keyword-only and a defaulted one dropped under `**kw`. ATOM-only code, linted.
"""

import ast
import collections

from _call_names import SAFE_DECOS

# pos / kwonly: ((name, has_default), ...), self/cls dropped; posonly: how many of
# pos are positional-only; varargs / varkw: whether it takes `*a` / `**k`.
Sig = collections.namedtuple(
    "Sig", "name path line pos varargs kwonly varkw kind posonly"
)
CallShape = collections.namedtuple("CallShape", "npos keywords star dstar")
# A keyword no signature names: what a call passing anything through `**kw` uses.
UNKNOWN = "\0unnamed"


def _deco_name(d):
    d = d.func if isinstance(d, ast.Call) else d
    return d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", "?")


def _kind(decos, cls):
    if "staticmethod" in decos:
        return "static"
    if "classmethod" in decos:
        return "classm"
    return "method" if cls else "def"


def py_sig(fn, cls, path):
    """The signature a call to `fn` binds to (self/cls dropped), or None when a
    decorator outside SAFE_DECOS may change it."""
    decos = {_deco_name(d) for d in fn.decorator_list}
    if decos - SAFE_DECOS:
        return None
    a = fn.args
    params = list(a.posonlyargs) + list(a.args)
    nd = len(a.defaults)
    pos = tuple((x.arg, i >= len(params) - nd) for i, x in enumerate(params))
    kw = tuple((x.arg, d is not None) for x, d in zip(a.kwonlyargs, a.kw_defaults))
    kind, posonly = _kind(decos, cls), len(a.posonlyargs)
    if kind in ("method", "classm") and pos:
        pos, posonly = pos[1:], max(posonly - 1, 0)
    varargs, varkw = a.vararg is not None, a.kwarg is not None
    return Sig(fn.name, path, fn.lineno, pos, varargs, kw, varkw, kind, posonly)


def sig_text(s):
    parts = [n + ("=…" if d else "") for n, d in s.pos]
    if s.posonly:
        parts.insert(s.posonly, "/")
    if s.varargs:
        parts.append("*args")
    elif s.kwonly:
        parts.append("*")
    parts += [n + ("=…" if d else "") for n, d in s.kwonly]
    if s.varkw:
        parts.append("**kw")
    return f"{s.name}({', '.join(parts)})"


def call_shape(call):
    """(CallShape, the values its `**` spreads pass) of an ast.Call."""
    star = any(isinstance(a, ast.Starred) for a in call.args)
    npos = sum(not isinstance(a, ast.Starred) for a in call.args)
    keywords = tuple(k.arg for k in call.keywords if k.arg is not None)
    spreads = [k.value for k in call.keywords if k.arg is None]
    return CallShape(npos, keywords, star, bool(spreads)), spreads


def _keyword_problem(name, sig, by_name, filled, star):
    params = [n for n, _ in sig.pos]
    if name not in by_name:
        if sig.varkw:
            return None
        if name in params:
            return f"passes {name}=, which is positional-only"
        return f"passes {name}=, which it does not take"
    if name in filled and not star:
        return f"passes {name} both by position and by name"
    return None


def bind_problem(shape, sig, spread_names=None):
    """Why a call of `shape` cannot bind to `sig`, or None. A `*` spread may fill any
    positional slot; a `**` spread may pass any of `spread_names` (None: any name)."""
    params = [n for n, _ in sig.pos]
    if not shape.star and shape.npos > len(params) and not sig.varargs:
        return f"passes {shape.npos} positional argument(s); it takes {len(params)}"
    filled = set(params) if shape.star else set(params[: shape.npos])
    by_name = set(params[sig.posonly :]) | {n for n, _ in sig.kwonly}
    for name in shape.keywords:
        why = _keyword_problem(name, sig, by_name, filled, shape.star)
        if why:
            return why
        filled |= {name} & by_name
    if shape.dstar:
        if spread_names is None:
            return None
        filled |= set(spread_names) & by_name
    missing = [n for n, d in sig.pos + sig.kwonly if not d and n not in filled]
    return f"does not pass required {', '.join(missing)}" if missing else None


def shapes(sig, most):
    """Spread-free call shapes that bind to `sig`, one family per positional count up
    to `most` (past its own parameters only with `*args`): the required keywords
    alone, plus each optional one, plus an unknown name when `**kw` takes it. Any
    call that binds to `sig` and fails against a signature of at most `most - 1`
    positional parameters fails for a reason one of these shows."""
    params = [n for n, _ in sig.pos]
    posonly = set(params[: sig.posonly])
    for k in range((most if sig.varargs else len(params)) + 1):
        rest = sig.pos[k:] + sig.kwonly
        required = tuple(n for n, d in rest if not d)
        if posonly & set(required):
            continue  # a positional-only parameter left unfilled: no call does that
        base = CallShape(k, required, False, False)
        yield base
        for n, d in rest:
            if d and n not in posonly:
                yield base._replace(keywords=required + (n,))
        if sig.varkw:
            yield base._replace(keywords=required + (UNKNOWN,))


def narrows(old, new):
    """True when some call that binds to `old` does not bind to `new`."""
    most = max(len(old.pos), len(new.pos)) + 1
    return any(
        bind_problem(s, old) is None and bind_problem(s, new) is not None
        for s in shapes(old, most)
    )
