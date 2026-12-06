# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""scan_index_width.py, as fetch.sh runs it (`--scope scope.json`, after `_scope.py
record` wrote it): its files are git's, its lines the head blob's that the merge base's
does not hold, and a file it cannot read or parse is NOT SCANNED while the scan exits 0
(hostile20 N1/P1/P2, hostile21 I1/I2)."""

import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
# A kernel whose `idx * stride` (line 7) is a D9 candidate.
KERNEL = b"""import triton
import triton.language as tl


@triton.jit
def k(ptr, idx, stride, BLOCK: tl.constexpr):
    tl.load(ptr + idx * stride)
"""
KERNEL_LINE = 7


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], env=ENV, check=True, capture_output=True
    ).stdout


def commit(root, files, message):
    """Write `files` ({name: bytes, a PurePath a symbolic link's target, or None to
    delete}) under `root` and commit them; the new commit's oid."""
    for name, data in files.items():
        path = os.path.join(os.fsencode(root), name)
        if data is None:
            os.remove(path)
        elif isinstance(data, pathlib.PurePath):
            os.symlink(data, path)
        else:
            with open(path, "wb") as handle:
                handle.write(data)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD").decode().strip()


def record(tmp_path, base_files, head_files):
    """A repository with a base and a head commit, and the scope.json `_scope.py
    record` writes for them at that historical head (no GitHub list)."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    git(root, "init", "-q")
    base = commit(root, base_files, "base")
    head = commit(root, head_files, "head")
    meta = {
        "number": 1,
        "baseRefOid": base,
        "headRefOid": head,
        "asOf": {"later_head": False},
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "reviews.jsonl").write_text("", encoding="utf-8")
    scope = [sys.executable, str(HERE / "_scope.py")]
    diff = subprocess.run(
        [*scope, "pr-diff", str(work), str(root)], check=True, capture_output=True
    ).stdout
    (work / "pr.diff").write_bytes(diff)
    subprocess.run(
        [*scope, "record", str(work), str(root)], check=True, capture_output=True
    )
    return work / "scope.json"


def scan(scope_json, *extra):
    return subprocess.run(
        [sys.executable, str(HERE / "scan_index_width.py"), "--scope", str(scope_json)]
        + list(extra),
        capture_output=True,
        check=False,
    )


def scan_json(scope_json):
    got = scan(scope_json, "--json")
    assert got.returncode == 0, got.stderr
    return json.loads(got.stdout)


def found(payload):
    return sorted((c["path"], c["line"]) for c in payload["candidates"])


def unscanned(payload):
    return {u["path"]: u["reason"] for u in payload["unscanned"]}


def test_every_name_git_quotes_or_spaces_is_scanned(tmp_path):
    names = [
        b"plain.py",
        "café.py".encode(),
        b'q"uote.py',
        b"sp ace.py",
        b"tab\there.py",
    ]
    names.append(b"\xff-latin.py")  # no UTF-8: git quotes it, scope.json escapes it
    scope_json = record(tmp_path, {b"README": b"x\n"}, dict.fromkeys(names, KERNEL))
    payload = scan_json(scope_json)
    want = [(os.fsdecode(n), KERNEL_LINE) for n in names]
    assert found(payload) == sorted(want)
    assert payload["unscanned"] == []
    text = scan(scope_json)
    assert text.returncode == 0, text.stderr
    assert b"\xff-latin.py:7" in text.stdout  # the bytes git names it by


def test_lines_that_end_in_a_lone_carriage_return_are_counted_as_ast_counts_them(
    tmp_path,
):
    head = KERNEL.replace(b"\n", b"\r")
    scope_json = record(tmp_path, {b"README": b"x\n"}, {b"k.py": head})
    assert found(scan_json(scope_json)) == [("k.py", KERNEL_LINE)]


def test_an_added_line_that_starts_with_plus_plus_space_is_a_line(tmp_path):
    base = b"import triton\nimport triton.language as tl\n"
    head = base + b'NOTE = """\n++ counts are int32 here\n"""\n' + KERNEL[len(base) :]
    scope_json = record(tmp_path, {b"k.py": base}, {b"k.py": head})
    assert found(scan_json(scope_json)) == [("k.py", 10)]


def test_only_the_lines_the_pr_adds_are_reported(tmp_path):
    base = KERNEL + b"    tl.load(ptr + stride * idx)\n"
    head = (
        KERNEL
        + b"    x = 1\n    tl.load(ptr + stride * idx)\n    tl.load(ptr + idx * idx)\n"
    )
    scope_json = record(tmp_path, {b"k.py": base}, {b"k.py": head})
    assert found(scan_json(scope_json)) == [("k.py", 10)]


def test_a_kernel_line_the_pr_replaces_is_reported(tmp_path):
    """A modified line (difflib's `replace`, not an insert) is a line the PR adds
    (hostile22 N2)."""
    base = KERNEL.replace(b"idx * stride", b"idx + stride")
    scope_json = record(tmp_path, {b"k.py": base}, {b"k.py": KERNEL})
    files = json.loads(scope_json.read_text(encoding="ascii"))["files"]
    assert files["k.py"]["status"] == "M"
    assert found(scan_json(scope_json)) == [("k.py", KERNEL_LINE)]


def test_a_renamed_file_reports_only_the_lines_its_edit_adds(tmp_path):
    """A rename's base blob is its source's (scope.json `from`), so only the lines the
    edit adds are scanned (hostile22 I3: every line of the file was)."""
    edit = b"    tl.load(ptr + idx * idx)\n"
    scope_json = record(
        tmp_path, {b"old.py": KERNEL}, {b"old.py": None, b"new.py": KERNEL + edit}
    )
    files = json.loads(scope_json.read_text(encoding="ascii"))["files"]
    assert (files["new.py"]["status"], files["new.py"]["from"]) == ("R", "old.py")
    assert files["new.py"]["additions"] == 1
    assert found(scan_json(scope_json)) == [("new.py", KERNEL_LINE + 1)]


def test_a_pure_rename_reports_nothing(tmp_path):
    """A file moved unedited adds no line, so the scan reports none of its lines."""
    scope_json = record(
        tmp_path, {b"old.py": KERNEL}, {b"old.py": None, b"new.py": KERNEL}
    )
    files = json.loads(scope_json.read_text(encoding="ascii"))["files"]
    assert files["new.py"]["status"] == "R" and files["new.py"]["additions"] == 0
    payload = scan_json(scope_json)
    assert payload["candidates"] == [] and payload["unscanned"] == []


def test_a_non_utf8_line_keeps_the_line_numbers(tmp_path):
    head = b"# -*- coding: latin-1 -*-\nname = '\xe9'\n" + KERNEL
    scope_json = record(tmp_path, {b"README": b"x\n"}, {b"k.py": head})
    assert found(scan_json(scope_json)) == [("k.py", KERNEL_LINE + 2)]


def test_a_deleted_file_and_a_file_that_is_no_python_are_not_scanned(tmp_path):
    scope_json = record(
        tmp_path,
        {b"gone.py": KERNEL, b"README": b"x\n"},
        {b"gone.py": None, b"kernel.txt": b"tl.load(ptr + idx * stride)\n"},
    )
    payload = scan_json(scope_json)
    assert payload["candidates"] == [] and payload["unscanned"] == []


def test_a_file_that_does_not_parse_is_not_scanned_and_the_scan_goes_on(tmp_path):
    head = {
        # deeper than the parser nests: RecursionError
        b"deep.py": b"x = " + b"1+" * 10000 + b"1\n",
        # no UTF-8 and no coding line: SyntaxError
        b"bytes.py": b"a = 2\ns = '\xff'\n",
        # a NUL in git's first 8000 bytes: git reads it as binary
        b"binary.py": b"a = 1\0\n",
        # a NUL past them: a text diff, and ast.parse refuses it
        b"late_nul.py": b"#" * 9000 + b"\n" + b"a = 1\0\n",
        b"plain.py": KERNEL,
    }
    scope_json = record(tmp_path, {b"bytes.py": b"a = 1\n"}, head)
    payload = scan_json(scope_json)
    files = json.loads(scope_json.read_text(encoding="ascii"))["files"]
    assert files["binary.py"]["binary"] and not files["late_nul.py"]["binary"]
    reasons = unscanned(payload)
    assert sorted(reasons) == ["binary.py", "bytes.py", "deep.py", "late_nul.py"]
    assert "does not parse: RecursionError" in reasons["deep.py"]
    assert "does not parse: SyntaxError" in reasons["bytes.py"]
    for name in ("binary.py", "late_nul.py"):
        assert "does not parse" in reasons[name]
    assert found(payload) == [("plain.py", KERNEL_LINE)]
    text = scan(scope_json)
    assert text.returncode == 0, text.stderr
    assert b"NOT SCANNED -- these files were not checked: 4 ==" in text.stdout


def test_a_symbolic_link_at_the_head_is_not_scanned(tmp_path):
    link = {b"link.py": pathlib.PurePath("README")}
    scope_json = record(tmp_path, {b"README": b"x\n"}, link)
    reasons = unscanned(scan_json(scope_json))
    assert "holds no regular file" in reasons["link.py"]


def test_a_scope_without_files_is_not_scanned(tmp_path):
    scope_json = tmp_path / "scope.json"
    scope_json.write_text(json.dumps({"files": None}), encoding="ascii")
    payload = scan_json(scope_json)
    assert list(unscanned(payload)) == ["(every file)"]


def test_an_unreadable_scope_stops_the_scan(tmp_path):
    got = scan(tmp_path / "missing.json")
    assert got.returncode != 0
    assert b"unreadable" in got.stderr
