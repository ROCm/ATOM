# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""B5 on the merged tree (`triage.py maincallers`): does every call in the tree that
ships still bind?

A PR's CI ran on a merge ref from whenever it last ran; main has moved since. The tree
that ships is main's tip with the head merged in, and nothing runs on it before the
merge button. Two directions, one question:
 (a) a signature this PR narrows or a def it removes, against every caller in the
     merged tree, tests included (ATOM#4082: main's #3676 added local/tests.rs:394
     with the arity the PR drops);
 (b) every call this PR adds, against the signature main has now (ATOM#3718: main's
     #3618 made flush_arrivals/flush_wait required while the PR's new test omitted
     them).
Plus one shape that is not a call: a field this PR's __init__ starts setting, on a
class that callers in the merged tree build with __new__ (ATOM#3353 -> #3921;
ATOM#3810 -> #4139).

Blind spots, by construction (the artifact header repeats them): a name with more
than one def in the old file or the merged tree (`forward`, `build`, ...); dunders; a
def or class under a decorator outside _SAFE_DECOS (`@support_torch_compile`,
`@property`, `@dataclass`, functools wrappers); a narrowed method whose name is a
builtin or tensor method (`reshape`); indirect calls (`partial`, callbacks). Rust is
arity only.

`merged_tree` needs git >= 2.38. Without it, without the base or head object, or
with no merge base, the artifact is `NOT RUN -- <cause>`; a conflicted merge or a
file that does not parse makes it `PARTIAL -- <cause>`. Only a complete check prints
`CALLERS BIND`. ATOM-only code, linted (pyproject.toml exempts triage.py only).
"""

import ast
import collections
import re

from _gitobj import (
    OID,
    NotRun,
    blob,
    first_line,
    git,
    grep,
    merge_base,
    not_run,
    require_commits,
    require_merge_tree,
)
from _init_bypass import init_bypass
from _rust_calls import RsSig, removed_hits, rs_bad_calls, rs_sigs
from triage import parse

Sig = collections.namedtuple("Sig", "name path line pos varargs kwonly varkw kind")
_SAFE_DECOS = frozenset(
    [
        "staticmethod",
        "classmethod",
        "no_grad",
        "inference_mode",
        "lru_cache",
        "cache",
        "abstractmethod",
        "override",
        "final",
        "disable",
    ]
)
_PY_NOT_CALLS = frozenset(
    [
        "if",
        "elif",
        "while",
        "for",
        "return",
        "not",
        "and",
        "or",
        "in",
        "is",
        "print",
        "len",
        "isinstance",
        "super",
        "type",
        "str",
        "int",
        "float",
        "bool",
        "dict",
        "list",
        "set",
        "tuple",
        "range",
        "getattr",
        "setattr",
        "hasattr",
        "enumerate",
        "zip",
        "min",
        "max",
        "sorted",
    ]
)
# A narrowed METHOD is matched by name on any receiver, so a name every tensor, list
# or dict also has would match every `.reshape(` in the tree. Those are not checked.
TENSOR_METHODS = frozenset(
    [
        "reshape",
        "view",
        "permute",
        "transpose",
        "contiguous",
        "to",
        "cuda",
        "cpu",
        "item",
        "tolist",
        "size",
        "numel",
        "sum",
        "mean",
        "max",
        "min",
        "expand",
        "repeat",
        "copy_",
        "fill_",
        "zero_",
        "add",
        "mul",
        "sub",
        "div",
        "clone",
        "detach",
        "float",
        "half",
        "bfloat16",
        "int",
        "long",
        "bool",
        "type",
        "flatten",
        "squeeze",
        "unsqueeze",
        "split",
        "chunk",
        "narrow",
        "index_select",
        "gather",
        "scatter",
        "masked_fill",
        "argmax",
        "topk",
        "sort",
        "stride",
        "dim",
        "forward",
        "update",
        "get",
        "pop",
        "append",
        "extend",
        "insert",
        "keys",
        "values",
        "items",
        "setdefault",
        "format",
        "encode",
        "decode",
        "join",
        "strip",
        "read",
        "write",
        "close",
        "run",
        "start",
        "stop",
        "reset",
        "build",
        "apply",
        "register",
        "load",
        "save",
    ]
)
COMMON_METHODS = TENSOR_METHODS | frozenset(
    n for t in (list, dict, str, set, tuple, bytes) for n in dir(t)
)
BLIND_SPOTS = (
    "not checked by construction: names with more than one def (old file or merged "
    "tree), dunders, defs/classes under decorators other than "
    "staticmethod/classmethod/no_grad/lru_cache/..., narrowed methods named like a "
    "builtin or tensor method, indirect calls (partial, callbacks); Rust by arity only"
)


def merged_tree(root, base, head):
    """(tree, conflicted paths): main's tip with the PR merged in, as `git merge`
    builds it. Conflicted paths are read with their conflict markers in place."""
    require_merge_tree()
    rc, out, err = git(
        root, "merge-tree", "--write-tree", "--no-messages", "--name-only", base, head
    )
    lines = out.splitlines()
    oid = lines[0].strip() if lines else ""
    if rc not in (0, 1) or not OID.fullmatch(oid):
        raise NotRun(f"git merge-tree failed: {first_line(err)}")
    conflicted = []
    for ln in lines[1:] if rc == 1 else []:
        if not ln.strip():
            break
        conflicted.append(ln.strip())
    return oid, conflicted


class Scan:
    """The trees one check reads, and the Python files it could not parse."""

    def __init__(self, root, tree):
        self.root = root
        self.tree = tree
        self.unparsed = set()

    def parse_py(self, src, path):
        try:
            return ast.parse(src)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            self.unparsed.add(path)
            return None


def _deco_name(d):
    d = d.func if isinstance(d, ast.Call) else d
    return d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", "?")


def _py_sig(fn, cls, path):
    """The signature a call to `fn` binds to (self/cls dropped), or None when a
    decorator outside _SAFE_DECOS may change it."""
    decos = {_deco_name(d) for d in fn.decorator_list}
    if decos - _SAFE_DECOS:
        return None
    a = fn.args
    params = list(a.posonlyargs) + list(a.args)
    nd = len(a.defaults)
    pos = tuple((x.arg, i >= len(params) - nd) for i, x in enumerate(params))
    kw = tuple((x.arg, d is not None) for x, d in zip(a.kwonlyargs, a.kw_defaults))
    if "staticmethod" in decos:
        kind = "static"
    elif "classmethod" in decos:
        kind = "classm"
    else:
        kind = "method" if cls else "def"
    if kind in ("method", "classm"):
        pos = pos[1:]
    varargs, varkw = a.vararg is not None, a.kwarg is not None
    return Sig(fn.name, path, fn.lineno, pos, varargs, kw, varkw, kind)


def py_sigs(src, path, scan):
    """{name: [Sig]}: module functions, class methods and classes (by __init__)."""
    tree = scan.parse_py(src, path)
    out = {}
    if tree is None:
        return out
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        members = [(node, None)] if isinstance(node, funcs) else []
        if isinstance(node, ast.ClassDef):
            members = [(ch, node) for ch in node.body if isinstance(ch, funcs)]
        for fn, cls in members:
            sig = _py_sig(fn, cls, path)
            if sig is None:
                continue
            out.setdefault(fn.name, []).append(sig)
            if cls is not None and fn.name == "__init__" and not cls.decorator_list:
                init = sig._replace(name=cls.name, kind="init")
                out.setdefault(cls.name, []).append(init)
    return out


def sig_text(s):
    parts = [n + ("=…" if d else "") for n, d in s.pos]
    if s.varargs:
        parts.append("*args")
    elif s.kwonly:
        parts.append("*")
    parts += [n + ("=…" if d else "") for n, d in s.kwonly]
    if s.varkw:
        parts.append("**kw")
    return f"{s.name}({', '.join(parts)})"


def _required(s):
    return {n for n, d in s.pos + s.kwonly if not d}


def _param_names(s):
    return {n for n, _ in s.pos + s.kwonly}


def narrows(old, new):
    """True when a call valid against `old` can fail against `new`."""
    if isinstance(old, RsSig):
        return old.arity != new.arity
    on = [n for n, _ in old.pos]
    nn = [n for n, _ in new.pos]
    return (
        on[: len(nn)] != nn[: len(on)]
        or bool(_param_names(old) - _param_names(new) and not new.varkw)
        or bool(_required(new) - _required(old))
        or (old.varargs and not new.varargs)
        or (old.varkw and not new.varkw)
    )


def _py_call_problem(call, sig, file_names, fwd_kw):
    """Why `call` cannot bind to `sig`, or None. `**d` of a local dict may carry any
    name the calling file mentions; `**kw` forwarded from the caller's own
    signature, anything."""
    star = any(isinstance(a, ast.Starred) for a in call.args)
    dstar = [k.value for k in call.keywords if k.arg is None]
    params = [n for n, _ in sig.pos]
    if not star and len(call.args) > len(params) and not sig.varargs:
        return f"passes {len(call.args)} positional argument(s); it takes {len(params)}"
    given = set(params) if star else set(params[: len(call.args)])
    names = set(params) | {n for n, _ in sig.kwonly}
    for k in call.keywords:
        if k.arg is None:
            continue
        if k.arg not in names and not sig.varkw:
            return f"passes {k.arg}=, which it does not take"
        given.add(k.arg)
    if any(not isinstance(v, ast.Name) or v.id in fwd_kw for v in dstar):
        return None
    missing = [
        n
        for n, d in sig.pos + sig.kwonly
        if not d and n not in given and not (dstar and n in file_names)
    ]
    return f"does not pass required {', '.join(missing)}" if missing else None


def _py_file_facts(tree):
    """(every name and string the file mentions; the names whose `**name` can carry
    keys this file never spells -- `**kw` parameters, and dicts built from anything
    but a literal, e.g. `dict.fromkeys(signature(f).parameters)`; the names it binds
    locally: a variable, parameter or import alias by a def's name shadows it)."""
    names, fwd, bound = set(), set(), set()
    for n in ast.walk(tree):
        literal = isinstance(getattr(n, "value", None), (ast.Dict, ast.DictComp))
        if isinstance(n, ast.Assign) and not literal:
            fwd.update(t.id for t in n.targets if isinstance(t, ast.Name))
        if isinstance(n, ast.Name):
            names.add(n.id)
            if isinstance(n.ctx, ast.Store):
                bound.add(n.id)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.alias) and n.asname:
            bound.add(n.asname)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            names.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            names.add(n.value)
        elif isinstance(n, ast.arguments) and n.kwarg:
            fwd.add(n.kwarg.arg)
    return names, fwd, bound


def module_of(path):
    m = path[:-3].replace("/", ".") if path.endswith(".py") else path
    return m.removesuffix(".__init__")


def _from_module(node, path):
    """The dotted module an ImportFrom names, relative imports resolved."""
    pkg = path.rsplit("/", 1)[0].split("/") if "/" in path else []
    base = pkg[: len(pkg) - node.level + 1] if node.level else []
    return ".".join(base + ([node.module] if node.module else []))


def py_imports(tree, path):
    """local name -> the dotted name it was imported as (`m` -> `atom.x.m`)."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                top = a.name.split(".")[0]
                out[a.asname or top] = a.name if a.asname else top
        elif isinstance(n, ast.ImportFrom):
            mod = _from_module(n, path)
            for a in n.names:
                out[a.asname or a.name] = f"{mod}.{a.name}"
    return out


def dotted(node):
    """`a.b.c` for a Name/Attribute chain, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id] + parts[::-1])
    return None


def _same_module(name, defmod):
    return name == defmod or defmod.endswith("." + name)


def _receiver_module(recv, imports):
    head, _, rest = recv.partition(".")
    return imports.get(head, head) + ("." + rest if rest else "")


def _resolves(call, t, imports, path):
    """Whether `call` provably reaches target `t`'s def. A module function or class:
    the name or its module is imported from the def's module, or the call sits in
    that module. A method: any `obj.m(...)` (the PR narrowed it, its name is unique
    in the tree and no builtin's), except calls that pass self by hand (`Cls.m(obj)`,
    `cls.m(obj)`, `type(x).m(obj)`)."""
    f, sig = call.func, t["sig"]
    defmod = module_of(t["where"].rsplit(":", 1)[0])
    if sig.kind in ("def", "init"):
        if isinstance(f, ast.Name):
            if f.id in imports:
                imp = imports[f.id]
                stem = imp[: -(len(sig.name) + 1)]
                return imp.endswith("." + sig.name) and _same_module(stem, defmod)
            return module_of(path) == defmod
        recv = dotted(f.value)
        if recv is None:
            return False
        return _same_module(_receiver_module(recv, imports), defmod)
    if not isinstance(f, ast.Attribute) or t["scope"] != "all":
        return False
    if isinstance(f.value, ast.Call):
        return getattr(f.value.func, "id", "") == "super"
    last = (dotted(f.value) or "").rsplit(".", 1)[-1]
    by_hand = last[:1].isupper() or last.endswith(("cls", "class", "klass"))
    return not (sig.kind == "method" and (by_hand or last == "owner"))


def sigs_of(src, path, scan):
    return rs_sigs(src) if path.endswith(".rs") else py_sigs(src, path, scan)


_TREE_DEFS = {}


def tree_defs(root, tree):
    """name -> [paths], one entry per definition in `tree` (Python def/class, Rust
    fn). Two plain greps for every definition, not one alternation of the names
    wanted: git's regex engine takes seconds over a 150-name alternation."""
    if (root, tree) not in _TREE_DEFS:
        defs = collections.defaultdict(list)
        for pat, spec, rx in (
            (
                r"^\s*(async\s+)?(def|class)\s+\w",
                "*.py",
                r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)",
            ),
            (r"\bfn\s+\w", "*.rs", r"\bfn\s+(\w+)"),
        ):
            for ln in grep(root, "-n", "-E", "-e", pat, tree, "--", spec).splitlines():
                parts = ln.split(":", 3)
                if len(parts) == 4:
                    for m in re.finditer(rx, parts[3]):
                        defs[m.group(1)].append(parts[1])
        _TREE_DEFS.clear()
        _TREE_DEFS[(root, tree)] = defs
    return _TREE_DEFS[(root, tree)]


def files_naming(root, tree, names, pathspec=("*.py", "*.rs")):
    names, found = sorted(names), set()
    for i in range(0, len(names), 150):
        alt = "|".join(re.escape(n) for n in names[i : i + 150])
        out = grep(root, "-l", "-w", "-E", "-e", alt, tree, "--", *pathspec)
        found |= {ln.split(":", 1)[1] for ln in out.splitlines() if ":" in ln}
    return sorted(found)


def changed_signatures(diff_text, scan, mbase, head):
    """[(name, old, new_or_None, path, line)] for defs this PR narrows or removes.

    Not triage.dropped_parameter(): that one reads only the diff's lines (it runs
    with no tree, for `api-signature`) and sees a parameter deleted from a
    multi-line def. This compares whole signatures, parsed at the merge base and
    the head, which is what a call has to bind against."""
    out = []
    for path in parse(diff_text):
        if not path.endswith((".py", ".rs")):
            continue
        old_src = blob(scan.root, mbase, path)
        new_src = blob(scan.root, head, path)
        if old_src is None:
            continue
        olds = sigs_of(old_src, path, scan)
        news = sigs_of(new_src, path, scan) if new_src else {}
        for name, osigs in olds.items():
            if len(osigs) != 1 or name.startswith("__"):
                continue
            o, nsig = osigs[0], news.get(name, [])
            if not nsig:
                out.append((name, o, None, path, o.line))
            elif len(nsig) == 1 and narrows(o, nsig[0]):
                out.append((name, o, nsig[0], path, nsig[0].line))
    return out


def added_calls(diff_text):
    """(path -> {stripped added line}), {names called on added lines}."""
    texts, names = {}, set()
    for path, f in parse(diff_text).items():
        if not path.endswith((".py", ".rs")) or path.startswith(".claude/"):
            continue
        texts[path] = {x.strip() for x in f["add"] if x.strip()}
        for x in f["add"]:
            code = x.split("#")[0] if path.endswith(".py") else x.split("//")[0]
            names |= set(re.findall(r"(?<![\w])([A-Za-z_]\w{3,})\s*\(", code))
    return texts, names - _PY_NOT_CALLS


def _raising_spans(tree):
    """Line spans of `with pytest.raises(...)` / assertRaises blocks: a call a test
    makes to see it raise is not a caller."""
    spans = []
    for w in ast.walk(tree):
        if not isinstance(w, (ast.With, ast.AsyncWith)):
            continue
        for item in w.items:
            ctx = item.context_expr
            if not isinstance(ctx, ast.Call):
                continue
            name = getattr(ctx.func, "attr", getattr(ctx.func, "id", ""))
            if name in ("raises", "assertRaises", "assertRaisesRegex"):
                spans.append((w.lineno, w.end_lineno or w.lineno))
    return spans


def py_bad_calls(src, path, targets, added, scan):
    """[(line, name, why)] for calls in one Python file that cannot bind."""
    tree = scan.parse_py(src, path)
    if tree is None:
        return []
    file_names, fwd, bound = _py_file_facts(tree)
    imports = py_imports(tree, path)
    lines, out = src.split("\n"), []
    raising = _raising_spans(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(a <= node.lineno <= b for a, b in raising):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        t = targets.get(name)
        if t is None or t["kind"] == "rs":
            continue
        if isinstance(f, ast.Name) and name in bound and name not in imports:
            continue
        line_text = lines[node.lineno - 1].strip()
        if t["scope"] == "added" and line_text not in added.get(path, ()):
            continue
        if not _resolves(node, t, imports, path):
            continue
        why = _py_call_problem(node, t["sig"], file_names, fwd)
        if why:
            out.append((node.lineno, name, why))
    return out


# --------------------------------------------------------------- the check itself
def _targets(changed, called, ndefs):
    """name -> what to check: a narrowed signature against every caller ("all"),
    or a name the PR's added lines call against the merged tree's def ("added")."""
    targets, skipped = {}, []
    for name, _, new, path, line in changed:
        if new is None or ndefs[name] != 1:
            continue
        method = isinstance(new, Sig) and new.kind == "method"
        if method and name in COMMON_METHODS:
            skipped.append(name)
            continue
        targets[name] = {
            "sig": new,
            "scope": "all",
            "kind": "rs" if path.endswith(".rs") else "py",
            "where": f"{path}:{line}",
            "by": "this PR",
        }
    for name in sorted(called - set(targets)):
        if ndefs[name] == 1:
            targets[name] = {"sig": None, "scope": "added", "kind": None}
    return targets, skipped


def resolve_added_targets(scan, targets):
    """Fill the merged tree's signature for each name the PR's added lines call."""
    want = [n for n, t in targets.items() if t["sig"] is None]
    if not want:
        return
    defs = tree_defs(scan.root, scan.tree)
    for path in sorted({p for n in want for p in defs.get(n, ())}):
        sigs = sigs_of(blob(scan.root, scan.tree, path) or "", path, scan)
        for n in want:
            if n in sigs and len(sigs[n]) == 1 and targets[n]["sig"] is None:
                s = sigs[n][0]
                targets[n].update(
                    sig=s,
                    kind="rs" if path.endswith(".rs") else "py",
                    where=f"{path}:{s.line}",
                    by="main's tip",
                )
    for n in want:
        if targets[n]["sig"] is None:
            del targets[n]


def check_calls(scan, targets, added):
    rows = []
    if not targets:
        return rows
    # A name the PR's added lines call is checked only on those lines, so only the
    # files holding them are read; a narrowed signature against every caller.
    every = [n for n, t in targets.items() if t["scope"] == "all"]
    files = set(files_naming(scan.root, scan.tree, every)) if every else set()
    files |= {p for p in added if blob(scan.root, scan.tree, p) is not None}
    for path in sorted(files):
        if path.startswith(".claude/"):
            continue
        src = blob(scan.root, scan.tree, path) or ""
        if path.endswith(".rs"):
            bad = rs_bad_calls(src, targets, added, path)
        else:
            bad = py_bad_calls(src, path, targets, added, scan)
        lines = src.split("\n")
        for line, name, why in bad:
            text = lines[line - 1].strip() if line <= len(lines) else ""
            t = targets[name]
            if t["kind"] == "rs":
                sig = f"{t['sig'].arity} parameter(s)"
            else:
                sig = sig_text(t["sig"])
            rows.append(
                (
                    "MAIN-CALLER",
                    (
                        f"{path}:{line} {why} -- {sig} at {t['where']} "
                        f"({t['by']}) -- `{text[:80]}`"
                    ),
                )
            )
    return rows


def via_module(node, imports, defmod):
    """Whether `node` (an Attribute) is `<the def's module>.<name>`."""
    recv = dotted(node.value)
    return recv is not None and _same_module(_receiver_module(recv, imports), defmod)


def removed_imports(tree, path, gone, where):
    """(line, name) for `from <def's module> import <removed name>` in one file."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = _from_module(n, path)
            for a in n.names:
                if a.name in gone:
                    defmod = module_of(where[a.name].split(":")[0])
                    if _same_module(mod, defmod):
                        out.append((n.lineno, a.name))
    return out


def _removed_hits_py(src, path, gone, where, scan):
    tree = scan.parse_py(src, path)
    if tree is None:
        return []
    imports = py_imports(tree, path)
    # Only references that provably mean the removed def: imported from its
    # module, or reached as `module.name` -- a bare word of the same name is anything.
    hits = set(removed_imports(tree, path, gone, where))
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Attribute)
            and n.attr in gone
            and via_module(n, imports, module_of(where[n.attr].split(":")[0]))
        ):
            hits.add((n.lineno, n.attr))
    return sorted(hits)


def removed_refs(scan, changed, ndefs):
    """References in the merged tree to a def this PR deletes and nothing defines."""
    gone = sorted(
        {c[0] for c in changed if c[2] is None and ndefs[c[0]] == 0 and len(c[0]) >= 4}
    )
    where = {c[0]: f"{c[3]}:{c[4]}" for c in changed}
    out = []
    for path in files_naming(scan.root, scan.tree, gone) if gone else []:
        if path.startswith(".claude/"):
            continue
        src = blob(scan.root, scan.tree, path) or ""
        if path.endswith(".py"):
            hits = _removed_hits_py(src, path, gone, where, scan)
        else:
            hits = removed_hits(src, gone)
        out += [
            f"{path}:{ln} still names {nm}, which this PR removes ({where[nm]}) and "
            "nothing in the merged tree defines"
            for ln, nm in hits[:6]
        ]
    return out


def _changed_rows(changed):
    rows = []
    for name, old, new, path, line in changed:
        if new is None:
            continue
        if isinstance(new, RsSig):
            what = f"{name}: {old.arity} -> {new.arity} parameter(s)"
        else:
            what = f"{sig_text(old)} -> {sig_text(new)}"
        rows.append(("CHANGED-SIGNATURE", f"{path}:{line} {what}"))
    return rows


def _partial(conflicted, unparsed):
    """Why the check is incomplete: it then prints PARTIAL, never CALLERS BIND."""
    out = []
    if conflicted:
        out.append(
            f"the merge conflicts in {len(conflicted)} file(s) "
            f"({', '.join(conflicted[:5])}); they were read with conflict markers"
        )
    if unparsed:
        names = sorted(unparsed)
        out.append(
            f"{len(names)} Python file(s) did not parse and were not checked "
            f"({', '.join(names[:5])})"
        )
    return out


def main_callers(diff_text, root, base, head):
    """(header lines, [(kind, text)], partial reasons). Raises NotRun."""
    require_commits(root, base=base, head=head)
    mbase = merge_base(root, base, head)
    tree, conflicted = merged_tree(root, base, head)
    scan = Scan(root, tree)
    changed = changed_signatures(diff_text, scan, mbase, head)
    added, called = added_calls(diff_text)
    cand = {c[0] for c in changed} | called
    ndefs = collections.Counter()
    if cand:
        defs = tree_defs(root, tree)
        ndefs = collections.Counter({n: len(defs.get(n, ())) for n in cand})
    targets, skipped = _targets(changed, called, ndefs)
    rows = _changed_rows(changed)
    resolve_added_targets(scan, targets)
    rows += check_calls(scan, targets, added)
    rows += [("REMOVED-NAME", t) for t in removed_refs(scan, changed, ndefs)]
    for p, n, t in init_bypass(diff_text, scan, mbase, head):
        rows.append(("INIT-BYPASS", f"{p}:{n} {t}"))
    nall = sum(1 for t in targets.values() if t["scope"] == "all")
    nadd = sum(1 for t in targets.values() if t["scope"] == "added")
    header = [
        f"merged tree: main {base[:12]} + head {head[:12]} -> {tree[:12]}",
        (
            f"checked: {nall} signature(s) this PR narrows against every caller, "
            f"{nadd} name(s) its added lines call against the merged tree's "
            "definition"
        ),
    ]
    if skipped:
        header.append(
            "not checked (a builtin or tensor method name; every `.x(` would match): "
            + ", ".join(sorted(skipped))
        )
    header.append(BLIND_SPOTS)
    return header, rows, _partial(conflicted, scan.unparsed)


def render(header, rows, partial):
    out = list(header)
    out += [f"{kind}: {text}" for kind, text in rows]
    if partial:
        out.append("PARTIAL -- " + "; ".join(partial))
    elif not any(k != "CHANGED-SIGNATURE" for k, _ in rows):
        out.append(
            "CALLERS BIND: every checked call in the merged tree binds to the "
            "signature it will meet after the merge"
        )
    return "\n".join(out) + "\n"


def cli(mode, args):
    """`maincallers <diff> <git-root> <base-sha> <head-sha>`. A failure it can name
    (missing objects, an old git, an unreadable diff, a missing argument) is the
    artifact's `NOT RUN` line; anything else exits non-zero, which fetch.sh's
    forensic() also writes as `NOT RUN` before it carries on to derive rules."""
    try:
        diff_path, root, base, head = args[:4]
        with open(diff_path, errors="replace") as fh:
            diff_text = fh.read()
        text = render(*main_callers(diff_text, root, base, head))
    except (NotRun, OSError, ValueError) as exc:
        text = not_run("callers on the merged tree", exc)
    print(text, end="")
    return 0
