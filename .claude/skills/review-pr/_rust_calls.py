# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rust signatures and call sites for B5 (`_merged_tree.py`), by arity only.

No Rust parser: comments and literals are blanked, offsets kept, and a call's
arguments are its top-level commas. Types, generics and trait dispatch are not
resolved, so a method call is checked only for a narrowed method whose name is
unique in the tree. ATOM-only code, linted.
"""

import collections
import re

RsSig = collections.namedtuple("RsSig", "arity takes_self line")
RS_FN = re.compile(r"\bfn\s+(\w+)\s*(?:<[^({;]*>)?\s*\(")
SELF_PARAM = re.compile(r"&?\s*(?:'\w+\s+)?(?:mut\s+)?self\b")
RAW_STRING = re.compile(r'r(#*)"')


def balanced(text, i):
    """Text inside the bracket opening at text[i], or None if it never closes."""
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def split_top(s, angle=False):
    """Top-level comma-separated items. A closure's `|a, b|` parameter list, opened
    at an argument's start, is one item, not two; so is a turbofish's `::<K, V>`
    (`x.collect::<HashMap<K, V>>()`), whose `<` cannot be a comparison."""
    s = s.replace("->", "  ").replace("=>", "  ")
    out, depth, cur, pipe, fish = [], 0, "", False, 0
    opens, closes = ("([{<", ")]}>") if angle else ("([{", ")]}")
    for i, c in enumerate(s):
        if c == "|" and not angle and (pipe or cur.strip() in ("", "move")):
            pipe = not pipe
        if not angle and c == "<" and (fish or s[max(i - 2, 0) : i] == "::"):
            fish += 1
        elif not angle and c == ">" and fish:
            fish -= 1
        depth += c in opens
        depth -= c in closes
        if c == "," and depth == 0 and not pipe and not fish:
            out.append(cur)
            cur = ""
        else:
            cur += c
    out.append(cur)
    return [x for x in (y.strip() for y in out) if x]


def _blank(body):
    return re.sub(r"[^\n]", " ", body)


def _raw_string_end(src, i):
    """(end of the opening, end of the closing) of a raw string at src[i], or None."""
    m = RAW_STRING.match(src, i)
    if not m or (i and (src[i - 1].isalnum() or src[i - 1] == "_")):
        return None
    close = '"' + m.group(1)
    j = src.find(close, m.end())
    return m.end(), (len(src) if j < 0 else j + len(close))


def rs_code(src):
    """Rust source with comments and string/char contents blanked, offsets kept.

    Strings too: `"http://d"` read as a comment cut the call it sat in, and a `,` or
    `)` inside a literal is not an argument boundary. Raw strings (`r#"…"#`) and
    block comments (`/* … */`) included."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        raw = _raw_string_end(src, i) if c == "r" else None
        if raw:
            opened, j = raw
            out.append(src[i:opened] + _blank(src[opened:j]))
            i = j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(_blank(src[i:j]))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            out.append('"' + _blank(src[i + 1 : min(j, n)]) + ('"' if j < n else ""))
            i = j + 1
        elif c == "'" and i + 2 < n and src[i + 2] == "'":  # a char literal, e.g. '"'
            out.append("' '")
            i += 3
        else:
            out.append(c)
            i += 1
    return "".join(out)


def rs_sigs(src):
    """{name: [RsSig]} -- arity includes self."""
    code, out = rs_code(src), {}
    for m in RS_FN.finditer(code):
        inner = balanced(code, m.end() - 1)
        if inner is None:
            continue
        ps = split_top(inner, angle=True)
        has_self = bool(ps) and SELF_PARAM.match(ps[0]) is not None
        line = code.count("\n", 0, m.start()) + 1
        out.setdefault(m.group(1), []).append(RsSig(len(ps), has_self, line))
    return out


def _home(where):
    """The module a def lives in: its file stem, or its directory for mod.rs."""
    stem = where.rsplit("/", 1)[-1][:-3]
    return where.rsplit("/", 2)[-2] if stem == "mod" and "/" in where else stem


def _shadowed(code, name):
    """A closure, local or parameter of the same name shadows the fn in this file."""
    n = re.escape(name)
    return re.search(rf"\blet\s+(?:mut\s+)?{n}\b|[(,]\s*(?:mut\s+)?{n}\s*:(?!:)", code)


def _after_fn(code, start):
    return re.search(r"\bfn\s+$", code[max(0, start - 8) : start]) is not None


def _call_sites(code, name, home):
    """(match, is_method, path segments) for each call of `name` that can be the
    def's: `axum::serve(...)` is not this crate's `serve`, so a path qualifies only
    as crate/super/self or the def's own module (`local::f`, `utils::f`)."""
    n = re.escape(name)
    pat = rf"(?:(?<![\w:.])((?:\w+::)*)|(\.)\s*){n}\s*(?:::<[^(]*>)?\s*\("
    for m in re.finditer(pat, code):
        if _after_fn(code, m.start()):
            continue
        segs = [x for x in (m.group(1) or "").split("::") if x]
        if segs and segs[-1] not in ("crate", "super", "self", home):
            continue
        yield m, m.group(2) == ".", segs


def rs_bad_calls(src, targets, added, path):
    """[(line, name, why)] for calls in one Rust file whose arity does not bind."""
    code, out = rs_code(src), []
    src_lines = src.split("\n")
    for name, t in targets.items():
        if t["kind"] != "rs" or _shadowed(code, name):
            continue
        sig, home = t["sig"], _home(t["where"].rsplit(":", 1)[0])
        for m, method, segs in _call_sites(code, name, home):
            if method and t["scope"] != "all":
                continue  # a receiver's type is not resolved; only a narrowed method
            # `.f(` cannot be a free fn, and a bare `f(` cannot be a method taking self.
            if method != sig.takes_self and not segs:
                continue
            inner = balanced(code, m.end() - 1)
            if inner is None:
                continue
            line = code.count("\n", 0, m.start()) + 1
            text = src_lines[line - 1].strip()
            if t["scope"] == "added" and text not in added.get(path, ()):
                continue
            n = len(split_top(inner))
            want = sig.arity - (1 if method and sig.takes_self else 0)
            if n != want:
                out.append((line, name, f"passes {n} argument(s); it takes {want}"))
    return out


def removed_hits(src, gone):
    """(line, name) for each reference in one Rust file to a name in `gone`."""
    code, hits = rs_code(src), set()
    for nm in gone:
        rx = rf"(?:::|(?<![\w.]))({re.escape(nm)})\s*(?:\(|::<|\b(?=\s*[,;}}]))"
        for m in re.finditer(rx, code):
            if not _after_fn(code, m.start()):
                hits.add((code.count("\n", 0, m.start()) + 1, m.group(1)))
    return sorted(hits)
