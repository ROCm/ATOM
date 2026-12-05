# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a Python file says, read with `ast` rather than guessed from its text.

S1 (`_stale_text.py`) asks two things of Python source. Which characters of a line
are code and which are text: a comment or a string's words are text, an f-string's
replacement field (`f"{envs.ATOM_X}"`) is code, on every Python the same way -- a
token stream answered it differently on 3.11 (one STRING) and 3.12 (FSTRING_START,
code, FSTRING_END). And which command-line flags a file registers: the `--x` strings
its `add_argument(...)` calls pass, not whatever a pattern takes for a flag.
ATOM-only code, linted.
"""

import ast
import collections
import re

# A string that is exactly one name (`os.getenv("ATOM_X")`, a dict key, `"--flag"`)
# is how code spells that name, not prose about it.
NAME_STRING = re.compile(r"[\w.-]*")
WHOLE_LINE = 10**6


def parse(src):
    """The module's tree, or None when it does not parse."""
    try:
        return ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


class _Columns:
    """ast's UTF-8 byte offsets as character offsets into `src`'s lines."""

    def __init__(self, src):
        self.lines = src.split("\n")

    def char(self, line, byte_col):
        text = self.lines[line - 1] if 0 < line <= len(self.lines) else ""
        return len(text.encode("utf-8")[:byte_col].decode("utf-8", "ignore"))

    def span(self, node):
        """(line0, col0, line1, col1) of `node`, in characters."""
        l0, l1 = node.lineno, node.end_lineno or node.lineno
        c0 = self.char(l0, node.col_offset)
        c1 = self.char(l1, node.end_col_offset or 0)
        return l0, c0, l1, c1


def _is_name_string(node):
    """A literal whose whole text is one name: code, not prose."""
    if isinstance(node, ast.JoinedStr):
        if any(isinstance(v, ast.FormattedValue) for v in node.values):
            return False
        text = "".join(v.value for v in node.values if isinstance(v, ast.Constant))
    else:
        text = node.value
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return NAME_STRING.fullmatch(text) is not None


def _literals(tree):
    """(string or f-string node, [replacement-field expressions]) for each literal.
    An f-string's own parts are not literals of their own."""
    parts = {
        id(v)
        for n in ast.walk(tree)
        if isinstance(n, ast.JoinedStr)
        for v in n.values
    }
    for n in ast.walk(tree):
        if id(n) in parts:
            continue
        if isinstance(n, ast.JoinedStr):
            fields = [v.value for v in n.values if isinstance(v, ast.FormattedValue)]
            yield n, fields
        elif isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)):
            yield n, []


def _rows(span, is_text):
    """One (line, col0, col1, is_text) row per line a span covers."""
    l0, c0, l1, c1 = span
    for ln in range(l0, l1 + 1):
        yield ln, c0 if ln == l0 else 0, c1 if ln == l1 else WHOLE_LINE, is_text


def _comment_rows(lines, covered):
    """A `#` outside every string literal starts a comment to the end of its line."""
    for ln, text in enumerate(lines, 1):
        start = 0
        while (col := text.find("#", start)) >= 0:
            if not any(a <= col < b for a, b in covered.get(ln, ())):
                yield ln, col, WHOLE_LINE, True
                break
            start = col + 1


def py_text_spans(src):
    """line -> [(col0, col1, is_text)] in characters, or None when `src` does not
    parse. Rows are ordered so that a later one overrides an earlier one where they
    overlap: an f-string is text, its replacement fields code inside it."""
    tree = parse(src)
    if tree is None:
        return None
    cols, spans = _Columns(src), collections.defaultdict(list)
    covered = collections.defaultdict(list)
    for node, fields in _literals(tree):
        for ln, c0, c1, is_text in _rows(cols.span(node), not _is_name_string(node)):
            spans[ln].append((c0, c1, is_text))
            covered[ln].append((c0, c1))
        for field in fields:
            for ln, c0, c1, _ in _rows(cols.span(field), False):
                spans[ln].append((c0, c1, False))
    for ln, c0, c1, is_text in _comment_rows(cols.lines, covered):
        spans[ln].append((c0, c1, is_text))
    return spans


def kind_at(spans, line, col):
    """"text" or "code" for the character at (line, col), the last row covering it
    deciding."""
    kind = "code"
    for c0, c1, is_text in spans.get(line, ()):
        if c0 <= col < c1:
            kind = "text" if is_text else "code"
    return kind


def code_only(spans, line, text):
    """`text` (line `line` of the file) with every text character blanked."""
    chars = list(text)
    for col in range(len(chars)):
        if kind_at(spans, line, col) == "text":
            chars[col] = " "
    return "".join(chars)


def cli_flags(tree):
    """flag -> line for each `--flag` an `add_argument(...)` call in `tree` passes."""
    out = {}
    for n in ast.walk(tree):
        if getattr(getattr(n, "func", None), "attr", "") != "add_argument":
            continue
        for a in n.args:
            value = a.value if isinstance(a, ast.Constant) else None
            if isinstance(value, str) and value.startswith("--") and len(value) > 2:
                out.setdefault(value, a.lineno)
    return out
