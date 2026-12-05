# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rust signatures and call sites for B5 (`_merged_tree.py`), by arity only.

No Rust parser, but one lexer and one bracket walker every parser here shares.
`rs_code` blanks comments (nested block comments too), strings (raw, byte) and char
literals (`'\\''`, `'\\u{1F600}'`), keeping lifetimes and every offset. `_walk` tracks
brackets: `(`, `[`, `{` always, and `<` where it opens generic arguments -- in a type
(a signature, inside other generics, after `as`) or after `::` (a turbofish) -- never
where it compares. An argument list is its top-level commas; a closure's `|a, b|`
at an argument's start is one item. Types, generics and trait dispatch are not
resolved, so a method call is checked only for a narrowed method whose name is unique
in the tree. ATOM-only code, linted.
"""

import collections
import re

RsSig = collections.namedtuple("RsSig", "arity takes_self line")
FN_NAME = re.compile(r"\bfn\s+(\w+)")
SELF_PARAM = re.compile(r"&?\s*(?:'\w+\s+)?(?:mut\s+)?self\b")
RAW_STRING = re.compile(r'(?:b|c)?r(#*)"')
CLOSERS = {")": "(", "]": "[", "}": "{"}


def _opens_generic(code, i, in_type):
    """Whether the `<` at code[i] opens generic arguments rather than compares."""
    if in_type:
        return True
    before = code[max(0, i - 80) : i].rstrip()
    return before.endswith("::") or re.search(r"\bas\s+[\w:]+$", before) is not None


def _arrow(code, i):
    """Whether the `>` at code[i] ends `->` or `=>`."""
    return i > 0 and code[i - 1] in "-="


def _walk(code, start, types=False):
    """(index, bracket depth after it) for each character from `start`; `types`: the
    text is a type (a signature), where every `<` opens generics."""
    stack = []
    for i in range(start, len(code)):
        c = code[i]
        if c in "([{":
            stack.append(c)
        elif c in CLOSERS:
            while stack and stack[-1] == "<":
                stack.pop()  # a `<` left open was a comparison after all
            if stack:
                stack.pop()
        elif c == "<" and _opens_generic(code, i, types or "<" in stack):
            stack.append("<")
        elif c == ">" and stack and stack[-1] == "<" and not _arrow(code, i):
            stack.pop()
        yield i, len(stack)


def balanced(code, i, types=False):
    """(text inside the bracket opening at code[i], index of its closer), or None if
    it never closes."""
    for j, depth in _walk(code, i, types):
        if depth == 0:
            return code[i + 1 : j], j
    return None


def split_top(s, types=False):
    """Top-level comma-separated items of an argument or parameter list."""
    out, cur, pipe = [], "", False
    depths = dict(_walk(s, 0, types))
    for i, c in enumerate(s):
        if c == "|" and not types and (pipe or cur.strip() in ("", "move")):
            pipe = not pipe
        if c == "," and depths[i] == 0 and not pipe:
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


def _block_comment_end(src, i):
    """End of the block comment opening at src[i]; Rust's nest."""
    depth, j = 0, i
    while j < len(src):
        if src.startswith("/*", j):
            depth, j = depth + 1, j + 2
        elif src.startswith("*/", j):
            depth, j = depth - 1, j + 2
            if depth == 0:
                return j
        else:
            j += 1
    return len(src)


def _char_end(src, i):
    """End of a char literal at src[i] (`'x'`, `'\\n'`, `'\\u{..}'`), or None for a
    lifetime or label (`'a`)."""
    if src.startswith("\\", i + 1):
        j = src.find("'", i + 3)
        return j + 1 if 0 < j <= i + 12 else None
    return i + 3 if src[i + 2 : i + 3] == "'" else None


def _string_end(src, i):
    j = i + 1
    while j < len(src) and src[j] != '"':
        j += 2 if src[j] == "\\" else 1
    return min(j + 1, len(src))


def _literal_at(src, i):
    """(end, kept opening) of a comment or literal starting at src[i], or None."""
    raw = _raw_string_end(src, i) if src[i] in "bcr" else None
    if raw:
        return raw[1], raw[0] - i
    if src.startswith("//", i):
        j = src.find("\n", i)
        return (len(src) if j < 0 else j), 0
    if src.startswith("/*", i):
        return _block_comment_end(src, i), 0
    if src[i] == '"':
        return _string_end(src, i), 1
    if src[i] == "'":
        end = _char_end(src, i)
        return (end, 1) if end else None
    return None


def rs_code(src):
    """Rust source with comments and string/char contents blanked, offsets kept: a
    `,` or `)` inside a literal is not an argument boundary, and `"http://d"` read
    as a comment cut the call it sat in."""
    out, i = [], 0
    while i < len(src):
        lit = _literal_at(src, i)
        if lit is None:
            out.append(src[i])
            i += 1
            continue
        end, keep = lit
        body = _blank(src[i + keep : end])
        if src[i] in "\"'" and end - i > 1 and src[end - 1] == src[i]:
            body = body[:-1] + src[i]
        out.append(src[i : i + keep] + body)
        i = end
    return "".join(out)


def _params_open(code, i, types=False):
    """Index of the `(` after a name ending at code[i], skipping whitespace and one
    generic argument list (`<T: Fn(u8)>`, a turbofish `::<A, B>`), or None."""
    j = len(code) - len(code[i:].lstrip())
    if code.startswith("::<", j):
        j += 2
    if code.startswith("<", j) and (types or code[j - 2 : j] == "::"):
        closed = balanced(code, j, types=True)
        if closed is None:
            return None
        j = closed[1] + 1
        j = len(code) - len(code[j:].lstrip())
    return j if code.startswith("(", j) else None


def rs_sigs(src):
    """{name: [RsSig]} -- arity includes self."""
    code, out = rs_code(src), {}
    for m in FN_NAME.finditer(code):
        start = _params_open(code, m.end(), types=True)
        inner = balanced(code, start, types=True) if start is not None else None
        if inner is None:
            continue
        ps = split_top(inner[0], types=True)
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
    """(start, index of its `(`, is_method, path segments) for each call of `name`
    that can be the def's: `axum::serve(...)` is not this crate's `serve`, so a path
    qualifies only as crate/super/self or the def's own module (`local::f`)."""
    n = re.escape(name)
    for m in re.finditer(rf"(?:(?<![\w:.])((?:\w+::)*)|(\.)\s*){n}\b", code):
        paren = _params_open(code, m.end())
        if paren is None or _after_fn(code, m.start()):
            continue
        segs = [x for x in (m.group(1) or "").split("::") if x]
        if segs and segs[-1] not in ("crate", "super", "self", home):
            continue
        yield m.start(), paren, m.group(2) == ".", segs


def rs_bad_calls(src, targets, added, path):
    """[(line, name, why)] for calls in one Rust file whose arity does not bind."""
    code, out = rs_code(src), []
    src_lines = src.split("\n")
    for name, t in targets.items():
        if t["kind"] != "rs" or _shadowed(code, name):
            continue
        sig, home = t["sig"], _home(t["where"].rsplit(":", 1)[0])
        for start, paren, method, segs in _call_sites(code, name, home):
            if method and t["scope"] != "all":
                continue  # a receiver's type is not resolved; only a narrowed method
            # `.f(` cannot be a free fn, and a bare `f(` cannot be a method taking self.
            if method != sig.takes_self and not segs:
                continue
            inner = balanced(code, paren)
            if inner is None:
                continue
            line = code.count("\n", 0, start) + 1
            text = src_lines[line - 1].strip()
            if t["scope"] == "added" and text not in added.get(path, ()):
                continue
            n = len(split_top(inner[0]))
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
