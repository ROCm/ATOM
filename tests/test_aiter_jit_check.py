# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
import logging
import os
import subprocess
import sys
import time
from types import SimpleNamespace as ns
from unittest.mock import Mock

from atom.utils import aiter_jit_check
from atom.utils.aiter_jit_check import check_aiter_jit, stale_modules

T = 1_000_000_000  # the first commit's time


def _git(root, *args, when=T):
    env = dict(os.environ, GIT_AUTHOR_DATE=f"@{when} +0000")
    env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"]
    cmd = ["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@t", *args]
    subprocess.run(cmd, check=True, env=env, capture_output=True)


def _commit(root, when=T):  # into a new repository or an existing one
    for args in (("init", "-q"), ("add", "."), ("commit", "-qm", "c")):
        _git(root, *args, when=when)


def _checkout(tmp_path, files, when=T):  # files committed in a git checkout; a JIT dir
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    jit.mkdir()
    for f, text in files.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(text)
    _commit(root, when)
    return root, jit


def _built(jit, name, t):
    (jit / f"{name}.so").write_text("")
    os.utime(jit / f"{name}.so", (t, t))


def _stale(jit, root, srcs, **kw):  # ([(name, newest)], checked, total)
    stale, *n = stale_modules(str(jit), str(root), getattr(srcs, "get", srcs), **kw)
    return [(m, int(c)) for m, _, c in stale], *n


def test_stale_modules(tmp_path, caplog):
    # includes: one resolving nowhere, one of a header in another folder (not dated)
    cu = '#include "op.cuh"\n#include "nowhere.h"\n#include "../inc/x.h"\n'
    files = {"op/op.cu": cu, "op/op.cuh": "#include <sub/deep.cuh>\n", "inc/x.h": "x"}
    files |= {"op/sub/deep.cuh": '#include "lds.cuh"\n'}
    files["op/sub/lds.cuh"] = '#include "top.cuh"\n'  # found in op/, not op/sub/
    files["op/top.cuh"] = '#include "op.cuh"\n'  # back to the first header: a cycle
    root, jit = _checkout(tmp_path, files)
    src, outside = root / "op" / "op.cu", tmp_path / "outside.cu"
    outside.write_text("x")  # a source outside the checkout is not dated
    for n, t in (("module_old", T - 1000), ("module_new", T + 1000), ("module_u", 1)):
        _built(jit, n, t)
    srcs = {"module_old": [str(src)], "module_new": [str(src)]}
    assert _stale(jit, root, srcs) == ([("module_old", T)], 2, 3)
    # a generator's module: checked only where a dated source shows it stale
    assert _stale(jit, root, srcs, generated=set(srcs)) == ([("module_old", T)], 1, 3)
    # not counted: a new header it does not include, a changed one from another folder
    (root / "op" / "other.cuh").write_text("x")
    (root / "inc" / "x.h").write_text("y")
    _commit(root, when=T + 1500)
    assert _stale(jit, root, srcs) == ([("module_old", T)], 2, 3)
    # a change to a header it includes through two in a subfolder counts
    (root / "op/top.cuh").write_text("c")
    _commit(root, when=T + 2000)
    both = [("module_new", T + 2000), ("module_old", T + 2000)]
    assert _stale(jit, root, srcs)[0] == both
    # an uncommitted change to a source counts by its mtime
    src.write_text("d")
    os.utime(src, (T + 3000,) * 2)
    for name in ("module_old", "module_new"):
        _built(jit, name, T + 2500)
    assert _stale(jit, root, srcs)[0] == [(n, T + 3000) for n, _ in both]
    os.utime(src, (T + 2400,) * 2)  # older than the builds: module_old not stale
    # a source outside the checkout: not checked, unless a dated one shows it stale
    out = srcs | {n: [str(src), str(outside)] for n in ("module_u", "module_new")}
    assert _stale(jit, root, out) == ([("module_u", T + 2400)], 2, 3)
    assert _stale(jit, root, {"module_old": [str(outside)]}) == ([], 0, 3)
    # no budget: no module's sources asked for, nothing compared
    asked = []
    assert _stale(jit, root, asked.append, budget=0) == ([], 0, 3) and asked == []
    # no git checkout: nothing compared, and git's reason logged at debug
    with caplog.at_level(logging.DEBUG, logger="atom"):
        assert _stale(jit, tmp_path / "nowhere", srcs) == ([], 0, 3)
    assert any("git rev-parse failed: fatal" in r.getMessage() for r in caplog.records)


def test_a_directory_source_is_dated_by_the_files_under_it(tmp_path):
    root, jit = _checkout(tmp_path, {"op/a.cu": "a", "op/m.cu": "m"})
    op, new = root / "op", root / "new"
    _built(jit, "module_op", T + 1000)
    srcs = {"module_op": [str(op)]}
    assert _stale(jit, root, srcs) == ([], 1, 1)
    # a committed move out of it, to a path another module lists: by the move
    _built(jit, "module_m", T + 1000)
    _git(root, "mv", "op/m.cu", "m.cu")
    _commit(root, when=T + 1500)
    moved = srcs | {"module_m": [str(root / "m.cu")]}
    assert _stale(jit, root, moved)[0] == [(m, T + 1500) for m in sorted(moved)]
    # a commit to a file under the directory
    (op / "b.cu").write_text("b")
    _commit(root, when=T + 2000)
    assert _stale(jit, root, srcs)[0] == [("module_op", T + 2000)]
    # an uncommitted file under it counts by its mtime
    _built(jit, "module_op", T + 2500)
    (op / "c.cu").write_text("c")
    os.utime(op / "c.cu", (T + 3000,) * 2)
    assert _stale(jit, root, srcs)[0] == [("module_op", T + 3000)]
    # a committed file deleted from the working tree: dated by the others
    (op / "a.cu").unlink()
    assert _stale(jit, root, srcs)[0] == [("module_op", T + 3000)]
    # a staged rename, then an edit: by the renamed file's mtime
    _git(root, "mv", "op/b.cu", "op/b2.cu")
    (op / "b2.cu").write_text("b2")
    os.utime(op / "b2.cu", (T + 4500,) * 2)
    assert _stale(jit, root, srcs)[0] == [("module_op", T + 4500)]
    # a wholly untracked directory: by its files' mtimes, not the directory's own
    new.mkdir()
    (new / "a.cu").write_text("a")
    os.utime(new / "a.cu", (T + 5000,) * 2)
    os.utime(new, (T + 3000,) * 2)
    _built(jit, "module_op", T + 4000)
    assert _stale(jit, root, {"module_op": [str(new)]})[0] == [("module_op", T + 5000)]
    # AITER untracked inside another repository (an installed package): not checked
    assert _stale(jit, new, {"module_op": [str(new / "a.cu")]}) == ([], 0, 2)


def test_a_source_committed_after_the_build_is_dated_by_its_mtime(tmp_path):
    # edited, built, then committed: the module holds what was committed
    root, jit = _checkout(tmp_path, {"op.cu": "a"}, when=T + 2000)
    src, index = root / "op.cu", root / ".git" / "index"
    os.utime(src, (T,) * 2)
    _built(jit, "module_op", T + 1000)
    before = index.read_bytes()
    assert _stale(jit, root, {"module_op": [str(src)]}) == ([], 1, 1)
    assert index.read_bytes() == before  # read-only: git status refreshes no index
    # a later commit that changes it (a pull: its mtime is the pull's) still counts
    src.write_text("b")
    _commit(root, when=T + 3000)
    assert _stale(jit, root, {"module_op": [str(src)]})[0] == [("module_op", T + 3000)]
    # two edits, built, then only one committed: dated by the file's mtime alone
    src.write_text("bc")
    _commit(root, when=T + 5000)
    src.write_text("bcd")
    os.utime(src, (T + 3500,) * 2)
    _built(jit, "module_op", T + 4000)
    assert _stale(jit, root, {"module_op": [str(src)]}) == ([], 1, 1)
    # a merge that changes it against both parents, after the build: by the merge
    _git(root, "checkout", "-qb", "side")
    _commit(root, when=T + 6000)
    _git(root, "checkout", "-q", "-")
    _built(jit, "module_op", T + 6500)
    _git(root, "merge", "-q", "--no-commit", "-s", "ours", "side")
    src.write_text("merged")
    _commit(root, when=T + 7000)
    assert _stale(jit, root, {"module_op": [str(src)]})[0] == [("module_op", T + 7000)]


def test_a_shallow_clone_dates_a_file_from_its_oldest_commit_by_mtime(tmp_path):
    # its one commit holds a.cu, c.cu, b/x.cu unchanged; b/b.cu changed after the builds
    up, jit = _checkout(tmp_path, {f"{f}.cu": f for f in ("a", "c", "b/b", "b/x")})
    (up / "b/b.cu").write_text("B")
    _commit(up, when=T + 2000)
    root = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--depth=1", f"file://{up}", str(root))
    srcs = {f"module_{f[0]}": [str(root / f)] for f in ("a.cu", "b", "c.cu")}
    for name in srcs:
        _built(jit, name, T + 1000)
    os.utime(root / "b/b.cu", (T,) * 2)  # dated, but b/x.cu has none: b/ not checked
    assert _stale(jit, root, srcs) == ([], 0, 3)  # the others: mtimes after the builds
    # an mtime older than the build dates it; edited: its mtime; deleted: no date
    os.utime(root / "a.cu", (T,) * 2)
    (root / "b/b.cu").write_text("BB")
    os.utime(root / "b/b.cu", (T + 4000,) * 2)
    (root / "c.cu").unlink()
    assert _stale(jit, root, srcs) == ([("module_b", T + 4000)], 2, 3)
    _commit(root, when=T + 3000)  # a later commit is dated
    assert _stale(jit, root, srcs) == ([(f"module_{f}", T + 3000) for f in "bc"], 3, 3)


def test_a_module_with_a_source_git_cannot_date_is_not_checked(tmp_path):
    # git-ignored, or in a submodule (a gitlink), checked out or not: git has no date,
    # and it may be newer. A listed source deleted is dated by its last commit
    sub = tmp_path / "aiter" / "sub"
    sub.mkdir(parents=True)
    (sub / "op.cu").write_text("a")
    _commit(sub)
    files = {".gitignore": "i.cu\n", "op.cu": "a", "i.cu": "a", "gone.cu": "a"}
    root, jit = _checkout(tmp_path, files)
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},ck")
    (root / "gone.cu").unlink()
    src, ignored, gone = (str(root / f) for f in ("op.cu", "i.cu", "gone.cu"))
    srcs = {"module_op": [src], "module_ignored": [ignored], "module_gone": [gone]}
    srcs |= {"module_sub": [str(sub / "op.cu")], "module_ck": [src, f"{root}/ck/x.cu"]}
    for name in srcs:
        _built(jit, name, T - 1000 if name == "module_gone" else T + 1000)
    assert _stale(jit, root, srcs) == ([("module_gone", T)], 2, 5)


def test_a_failed_or_late_git_call_checks_nothing(tmp_path, monkeypatch):
    # a stale module, so a git call that went through would report it
    root, jit = _checkout(tmp_path, {"op.cu": "a"})
    _built(jit, "module_op", T - 1000)
    srcs = {"module_op": [str(root / "op.cu")]}
    assert _stale(jit, root, srcs) == ([("module_op", T)], 1, 1)
    # `git log` or `git status` fails after `git rev-parse` worked
    git = aiter_jit_check._git
    for cmd in ("log", "status"):
        fails = lambda r, a, d, cmd=cmd: None if a[0] == cmd else git(r, a, d)
        monkeypatch.setattr(aiter_jit_check, "_git", fails)
        assert _stale(jit, root, srcs) == ([], 0, 1)
    monkeypatch.undo()
    # a git call that outlasts what is left of the budget is cut off there
    run = Mock(side_effect=subprocess.TimeoutExpired("git", 5))
    monkeypatch.setattr(aiter_jit_check.subprocess, "run", run)
    assert _stale(jit, root, srcs, budget=5) == ([], 0, 1)
    assert run.call_count == 1 and 0 < run.call_args.kwargs["timeout"] <= 5
    # a budget the listing spent: no git call at all (the one above only)
    slow = lambda n: time.sleep(0.05) or srcs.get(n)
    assert _stale(jit, root, slow, budget=0.01) == ([], 0, 1) and run.call_count == 1


def test_a_config_without_pipeline_or_local_rank_fields_skips_quietly(caplog):
    caplog.set_level(logging.DEBUG, logger="atom")
    no_rank = ns(pipeline_parallel_size=1, parallel_config=ns(pipeline_parallel_rank=0))
    for config in (ns(parallel_config=ns(data_parallel_rank_local=0)), no_rank):
        assert check_aiter_jit(config, 0) == []
    got = [(r.levelno, r.getMessage(), r.exc_info[0]) for r in caplog.records]
    assert got == [(logging.DEBUG, "AITER JIT check skipped", AttributeError)] * 2


def test_only_the_first_device_on_each_machine_warns(tmp_path, monkeypatch, caplog):
    # a stand-in AITER checkout. Only `srcs` is evaluated (module_old's other field
    # raises); module_gen has a generator; module_bad's `srcs` fail; module_other: none
    entries = {
        "module_old": {"srcs": ["SRC"], "flags_extra_hip": ["1 / 0"]},
        "module_new": {"srcs": ["SRC"], "blob_gen_cmd": "''"},
        "module_gen": {"srcs": ["SRC"], "blob_gen_cmd": ["f'{SRC} --out {{}}'"]},
        "module_bad": {"srcs": ["UNDEFINED"]},
    }
    files = {"aiter/jit/optCompilerConfig.json": json.dumps(entries), "op.cu": "a"}
    root, jit = _checkout(tmp_path, files)
    for name in [*entries, "module_other"]:
        _built(jit, name, T - 1000 if name == "module_old" else T + 1000)
    core = ns(__file__=str(root / "aiter" / "jit" / "core.py"), SRC=str(root / "op.cu"))
    core.get_user_jit_dir = lambda: str(jit)
    monkeypatch.setitem(sys.modules, "aiter.jit", ns(core=core))
    # a checkout another user owns (a bind mount), with no safe.directory configured
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    pc = ns(data_parallel_rank_local=0, pipeline_parallel_rank=0)
    config = ns(pipeline_parallel_size=1, tp_world_size=2, pcp_group_size=1)
    config.tp_rank_start, config.parallel_config = 0, pc
    with caplog.at_level(logging.DEBUG, logger="atom"):
        assert check_aiter_jit(config, 1) == []
        assert caplog.records == []
        assert check_aiter_jit(config, 0) == ["module_old"]
    # nothing else at debug: no git call failed
    (d, dm), (i, im), (w, wm) = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert (d, dm) == (logging.DEBUG, "AITER JIT check: no sources for module_bad")
    assert i == logging.INFO and "2 of 5 modules checked" in im
    assert "(not compared: build flags, headers outside" in im
    assert "put back after the build at a commit made before it: a pull, a" in im
    assert w == logging.WARNING
    assert f"Delete {jit}/module_old.so and {jit}/build/module_old to rebuild" in wm
