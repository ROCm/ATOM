# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one reader of a unified git diff for Step 1's forensics.

Every forensic module (maincallers, staletext, provenance, init bypass) reads a diff
through `parse_diff`; none walks hunks itself. A file's lines come back in diff order,
each a `Line(old, new, kind, text)`:

  kind "+"  an added line: `new` is its head line, `old` the base line it sat above;
  kind "-"  a removed line: `old` is its base line, `new` the head line it sat above;
  kind " "  a context line: both are its own lines;
  kind "\\" git's "\\ No newline at end of file" marker for the line before it.

A hunk ends when its header's line counts are used up, so a removed `-- x` or an added
`++ x` is content, never a `---` / `+++` file header. A whole-file delete (`@@ -1,N
+0,0 @@`) keeps every removed line; a binary file has no hunks and says so.
ATOM-only code, linted.
"""

import collections
import dataclasses
import re

Line = collections.namedtuple("Line", "old new kind text")
Hunk = collections.namedtuple("Hunk", "old_start old_len new_start new_len lines")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DIFF_GIT = "diff --git "


@dataclasses.dataclass(frozen=True)
class FileDiff:
    """One file's part of a diff. `path` is the head side's path (a deleted file's
    own), `old_path` the base side's; `status` is added, deleted, renamed, copied or
    modified."""

    path: str
    old_path: str
    status: str
    binary: bool
    hunks: tuple

    @property
    def lines(self):
        return tuple(ln for h in self.hunks for ln in h.lines)

    def of_kind(self, kind):
        return [ln for ln in self.lines if ln.kind == kind]

    def new_ranges(self):
        """(first, last) head line of each hunk."""
        return [(h.new_start, h.new_start + max(h.new_len, 1) - 1) for h in self.hunks]

    def anchor(self, ln):
        """The line a finding cites for `ln`: where it shows in the head tree (a
        removed line, at the head line it sat above), or, for a file the diff
        deletes, which has no head tree, its base line."""
        return ln.old if self.status == "deleted" else ln.new


def unquote(path):
    """A path as git prints it, with C-style quoting (`"a/f\\303\\251.py"`) undone."""
    if len(path) > 1 and path.startswith('"') and path.endswith('"'):
        # The quoted form is ASCII; its octal escapes are the path's UTF-8 bytes.
        chars = path[1:-1].encode("ascii", "backslashreplace").decode("unicode_escape")
        return chars.encode("latin-1").decode("utf-8", "replace")
    return path


def _strip_side(path):
    path = unquote(path.rstrip("\t"))
    return path[2:] if path[:2] in ("a/", "b/") else path


def _git_line_paths(line):
    """(old, new) from `diff --git a/X b/Y`. Unquoted and equal, the two halves have
    the same length, so a path with spaces still splits at the middle."""
    rest = line[len(DIFF_GIT) :]
    mid = (len(rest) - 1) // 2
    if rest[mid : mid + 1] == " " and rest[:mid][2:] == rest[mid + 1 :][2:]:
        return _strip_side(rest[:mid]), _strip_side(rest[mid + 1 :])
    m = re.match(r'^("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$', rest)
    if m:
        return _strip_side(m.group(1)), _strip_side(m.group(2))
    return _strip_side(rest), _strip_side(rest)


class _Header:
    """What a file's header lines (before its first hunk) say."""

    def __init__(self, line):
        self.old, self.new = _git_line_paths(line)
        self.status, self.binary = "modified", False

    def read(self, line):
        for prefix, status in (("rename ", "renamed"), ("copy ", "copied")):
            if line.startswith(prefix + "from "):
                self.old, self.status = unquote(line[len(prefix) + 5 :]), status
            elif line.startswith(prefix + "to "):
                self.new, self.status = unquote(line[len(prefix) + 3 :]), status
        if line.startswith("new file mode"):
            self.status = "added"
        elif line.startswith("deleted file mode"):
            self.status = "deleted"
        elif line.startswith(("Binary files ", "GIT binary patch")):
            self.binary = True
        elif line.startswith("--- ") and line[4:].rstrip("\t") != "/dev/null":
            self.old = _strip_side(line[4:])
        elif line.startswith("+++ ") and line[4:].rstrip("\t") != "/dev/null":
            self.new = _strip_side(line[4:])

    def file_diff(self, hunks):
        path = self.old if self.status == "deleted" else self.new
        return FileDiff(path, self.old, self.status, self.binary, tuple(hunks))


def _read_hunk(header, body):
    """(Hunk, lines consumed) from a hunk header and the lines after it."""
    m = HUNK.match(header)
    old_no, new_no = int(m.group(1)), int(m.group(3))
    old_len = int(m.group(2)) if m.group(2) is not None else 1
    new_len = int(m.group(4)) if m.group(4) is not None else 1
    # A side of length 0 numbers its gap after `start`, the line it follows.
    old_at = old_no + (old_len == 0)
    new_at = new_no + (new_len == 0)
    old_left, new_left, out, used = old_len, new_len, [], 0
    for raw in body:
        if raw.startswith("\\"):
            out.append(Line(None, None, "\\", raw))
            used += 1
            continue
        if old_left == 0 and new_left == 0:
            break
        kind, text = (raw[0], raw[1:]) if raw else (" ", "")
        if kind not in "+- ":
            break
        out.append(Line(old_at, new_at, kind, text))
        old_at, old_left = old_at + (kind != "+"), old_left - (kind != "+")
        new_at, new_left = new_at + (kind != "-"), new_left - (kind != "-")
        used += 1
    return Hunk(old_no, old_len, new_no, new_len, tuple(out)), used


def _read_file(block):
    head, hunks, i = _Header(block[0]), [], 1
    while i < len(block):
        if HUNK.match(block[i]):
            hunk, used = _read_hunk(block[i], block[i + 1 :])
            hunks.append(hunk)
            i += 1 + used
            continue
        if not hunks:
            head.read(block[i])
        i += 1
    return head.file_diff(hunks)


def parse_diff(diff_text):
    """path -> FileDiff, in the diff's file order."""
    files, block = {}, None
    for line in diff_text.splitlines():
        if line.startswith(DIFF_GIT):
            if block:
                fd = _read_file(block)
                files[fd.path] = fd
            block = [line]
        elif block is not None:
            block.append(line)
    if block:
        fd = _read_file(block)
        files[fd.path] = fd
    return files
