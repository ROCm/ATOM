# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom.utils.aiter_jit_check: a JIT module older than its sources' last commit is
reported, a directory source dated by the files under it, a header by the sources
that include it; one built after it, one built before its unchanged source was
committed, one whose sources are unknown, cannot be resolved or that git cannot
date, or a checkout that is not a git repository are not; a failed git call, or one
the time budget cuts off, checks nothing; the check leaves the checkout's index as
it was and trusts a checkout another user owns; a config without the pipeline or
local rank fields skips the check quietly."""

import logging
import os
import subprocess
import sys
import time
import types

from atom.utils import aiter_jit_check
from atom.utils.aiter_jit_check import check_aiter_jit
from atom.utils.aiter_jit_check import stale_modules as _stale


def stale_modules(*a, **kw):
    return _stale(*a, **kw)[0]


def _git(root, *args, when=1_000_000_000):
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE=f"@{when} +0000",
        GIT_COMMITTER_DATE=f"@{when} +0000",
    )
    subprocess.run(["git", "-C", root, *args], check=True, env=env, capture_output=True)


def test_stale_modules(tmp_path, caplog):
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    (root / "csrc" / "op").mkdir(parents=True)
    jit.mkdir()
    src, hdr = root / "csrc" / "op" / "op.cu", root / "csrc" / "op" / "op.cuh"
    deep = root / "csrc" / "op" / "deep.cuh"
    src.write_text('#include "op.cuh"\n')
    hdr.write_text("#include <deep.cuh>\n")
    deep.write_text("b")
    _git(root, "init", "-q")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "op")
    old, new, unknown = (jit / f"module_{n}.so" for n in ("old", "new", "unknown"))
    for so, t in ((old, 999_999_000), (new, 1_000_001_000), (unknown, 1)):
        so.write_text("")
        os.utime(so, (t, t))
    outside = tmp_path / "outside.cu"  # a source outside the checkout is not dated
    outside.write_text("x")
    srcs = {"module_old": [str(src), str(outside)], "module_new": [str(src)]}
    found = stale_modules(str(jit), str(root), srcs.get)
    assert [(n, int(c)) for n, _, c in found] == [("module_old", 1_000_000_000)]
    # a new header beside the source that it does not include does not count
    (root / "csrc" / "op" / "other.cuh").write_text("x")
    _commit(root, when=1_000_001_500)
    found = stale_modules(str(jit), str(root), srcs.get)
    assert [n for n, _, _ in found] == ["module_old"]
    # a change to a header it includes (here through another header) counts
    deep.write_text("c")
    _commit(root, when=1_000_002_000)
    assert [n for n, _, _ in stale_modules(str(jit), str(root), srcs.get)] == [
        "module_new",
        "module_old",
    ]
    # an uncommitted change to a source counts by its mtime
    src.write_text("d")
    os.utime(src, (1_000_003_000, 1_000_003_000))
    for so in (old, new):
        os.utime(so, (1_000_002_500, 1_000_002_500))
    assert [n for n, _, _ in stale_modules(str(jit), str(root), srcs.get)] == [
        "module_new",
        "module_old",
    ]
    os.utime(src, (1_000_002_400, 1_000_002_400))
    assert stale_modules(str(jit), str(root), srcs.get) == []
    # how many were compared: the two with known sources, of three
    assert _stale(str(jit), str(root), srcs.get)[1:] == (2, 3)
    # a module whose only source is outside the checkout is not checked
    srcs["module_unknown"] = [str(outside)]
    assert _stale(str(jit), str(root), srcs.get)[1:] == (2, 3)
    away = {"module_old": [str(outside)]}
    assert _stale(str(jit), str(root), away.get) == ([], 0, 3)
    # no budget: no module's sources asked for, nothing compared
    asked = []
    assert _stale(str(jit), str(root), asked.append, budget=0) == ([], 0, 3)
    assert asked == []
    # no git checkout: nothing reported, and git's reason logged at debug
    with caplog.at_level(logging.DEBUG, logger="atom"):
        assert stale_modules(str(jit), str(tmp_path / "nowhere"), srcs.get) == []
    assert any("git rev-parse failed: fatal" in r.getMessage() for r in caplog.records)


def _commit(root, when=1_000_000_000):
    for args in (("add", "."), ("commit", "-qm", "c")):
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", *args, when=when)


def test_a_directory_source_is_dated_by_the_files_under_it(tmp_path):
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    op = root / "csrc" / "op"
    op.mkdir(parents=True)
    jit.mkdir()
    (op / "a.cu").write_text("a")
    _git(root, "init", "-q")
    _commit(root)
    so = jit / "module_op.so"
    so.write_text("")
    os.utime(so, (1_000_001_000, 1_000_001_000))
    srcs = {"module_op": [str(op)]}.get
    assert stale_modules(str(jit), str(root), srcs) == []
    # a commit to a file under the directory
    (op / "b.cu").write_text("b")
    _commit(root, when=1_000_002_000)
    found = stale_modules(str(jit), str(root), srcs)
    assert [(n, int(c)) for n, _, c in found] == [("module_op", 1_000_002_000)]
    # an uncommitted file under it counts by its mtime
    os.utime(so, (1_000_002_500, 1_000_002_500))
    assert stale_modules(str(jit), str(root), srcs) == []
    (op / "c.cu").write_text("c")
    os.utime(op / "c.cu", (1_000_003_000, 1_000_003_000))
    found = stale_modules(str(jit), str(root), srcs)
    assert [(n, int(c)) for n, _, c in found] == [("module_op", 1_000_003_000)]
    # a committed file deleted from the working tree: dated by the others
    (op / "a.cu").unlink()
    found = stale_modules(str(jit), str(root), srcs)
    assert [(n, int(c)) for n, _, c in found] == [("module_op", 1_000_003_000)]
    # a wholly untracked directory: by the files under it, edited in place after the
    # build, not by the directory's own mtime
    new = root / "csrc" / "new"
    new.mkdir()
    (new / "a.cu").write_text("a")
    so = jit / "module_new.so"
    so.write_text("")
    os.utime(so, (1_000_004_000, 1_000_004_000))
    os.utime(new / "a.cu", (1_000_005_000, 1_000_005_000))
    os.utime(new, (1_000_003_000, 1_000_003_000))
    found = stale_modules(str(jit), str(root), {"module_new": [str(new)]}.get)
    assert [(n, int(c)) for n, _, c in found] == [("module_new", 1_000_005_000)]


def test_a_source_committed_after_the_build_is_dated_by_its_mtime(tmp_path):
    # edited, built, then committed: the module holds what was committed
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    root.mkdir()
    jit.mkdir()
    src = root / "op.cu"
    src.write_text("a")
    os.utime(src, (1_000_000_000, 1_000_000_000))
    so = jit / "module_op.so"
    so.write_text("")
    os.utime(so, (1_000_001_000, 1_000_001_000))
    _git(root, "init", "-q")
    _commit(root, when=1_000_002_000)
    srcs = {"module_op": [str(src)]}.get
    assert _stale(str(jit), str(root), srcs) == ([], 1, 1)
    # a later commit that changes it (a pull: its mtime is the pull's) still counts
    src.write_text("b")
    _commit(root, when=1_000_003_000)
    found = stale_modules(str(jit), str(root), srcs)
    assert [(n, int(c)) for n, _, c in found] == [("module_op", 1_000_003_000)]


def test_a_module_with_a_source_git_cannot_date_is_not_checked(tmp_path):
    # a git-ignored source and one in a submodule: git has no date for either, and
    # either may be newer than the module
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    sub = root / "sub"
    sub.mkdir(parents=True)
    jit.mkdir()
    (root / ".gitignore").write_text("ignored.cu\n")
    src, ignored, in_sub = root / "op.cu", root / "ignored.cu", sub / "op.cu"
    for f in (src, ignored, in_sub):
        f.write_text("a")
    _git(sub, "init", "-q")
    _commit(sub)
    _git(root, "init", "-q")
    _commit(root)  # `sub` is a gitlink, as a submodule is
    srcs = {
        "module_op": [str(src)],
        "module_ignored": [str(ignored)],
        "module_both": [str(src), str(ignored)],
        "module_sub": [str(in_sub)],
    }
    for name in srcs:
        so = jit / f"{name}.so"
        so.write_text("")
        os.utime(so, (1_000_001_000, 1_000_001_000))
    assert _stale(str(jit), str(root), srcs.get) == ([], 1, 4)


def test_a_failed_or_late_git_call_checks_nothing(tmp_path, monkeypatch):
    # a stale module, so a git call that went through would report it
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    root.mkdir()
    jit.mkdir()
    src = root / "op.cu"
    src.write_text("a")
    _git(root, "init", "-q")
    _commit(root)
    so = jit / "module_op.so"
    so.write_text("")
    os.utime(so, (999_999_000, 999_999_000))
    srcs = {"module_op": [str(src)]}.get
    assert stale_modules(str(jit), str(root), srcs) != []
    # `git log` fails after `git rev-parse` worked
    git = aiter_jit_check._git

    def no_log(root, args, deadline):
        return None if args[0] == "log" else git(root, args, deadline)

    monkeypatch.setattr(aiter_jit_check, "_git", no_log)
    assert _stale(str(jit), str(root), srcs) == ([], 0, 1)
    monkeypatch.undo()
    # a git call that outlasts what is left of the budget is cut off there
    timeouts = []

    def run(cmd, timeout=None, **kw):
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(aiter_jit_check.subprocess, "run", run)
    assert _stale(str(jit), str(root), srcs, budget=5) == ([], 0, 1)
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 5

    # a budget the listing spent: no git call at all
    def slow(name):
        time.sleep(0.05)
        return srcs(name)

    timeouts.clear()
    assert _stale(str(jit), str(root), slow, budget=0.01) == ([], 0, 1)
    assert timeouts == []


def test_a_touched_source_leaves_the_checkouts_index_as_it_was(tmp_path):
    # touched, not changed: not reported, and `git status` (no optional locks)
    # does not refresh the index for it
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    root.mkdir()
    jit.mkdir()
    src = root / "op.cu"
    src.write_text("a")
    _git(root, "init", "-q")
    _commit(root)
    so = jit / "module_op.so"
    so.write_text("")
    os.utime(so, (1_000_001_000, 1_000_001_000))
    os.utime(src, (1_000_002_000, 1_000_002_000))
    index = (root / ".git" / "index").read_bytes()
    assert stale_modules(str(jit), str(root), {"module_op": [str(src)]}.get) == []
    assert (root / ".git" / "index").read_bytes() == index


def test_a_config_without_pipeline_or_local_rank_fields_skips_quietly(caplog):
    no_pipeline = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(data_parallel_rank_local=0)
    )
    no_local_rank = types.SimpleNamespace(
        pipeline_parallel_size=1,
        parallel_config=types.SimpleNamespace(pipeline_parallel_rank=0),
    )
    for config in (no_pipeline, no_local_rank):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="atom"):
            assert check_aiter_jit(config, 0) == []
        assert [(r.levelno, r.getMessage(), r.exc_info[0]) for r in caplog.records] == [
            (logging.DEBUG, "AITER JIT check skipped", AttributeError)
        ]


def test_only_the_first_device_on_each_machine_warns(tmp_path, monkeypatch, caplog):
    # a stand-in AITER: a git checkout holding aiter/jit's build config and one source
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    (root / "aiter" / "jit").mkdir(parents=True)
    jit.mkdir()
    (root / "aiter" / "jit" / "optCompilerConfig.json").write_text(
        '{"module_old": {}, "module_bad": {}}'
    )
    src = root / "op.cu"
    src.write_text("a")
    _git(root, "init", "-q")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "op")
    # module_other: not in the config; module_bad: in it, but AITER cannot resolve it
    for name in ("module_old", "module_other", "module_bad"):
        so = jit / f"{name}.so"
        so.write_text("")
        os.utime(so, (999_999_000, 999_999_000))

    def get_args_of_build(name):
        if name == "module_bad":
            raise KeyError(name)
        return {"srcs": [str(src)]}

    core = types.SimpleNamespace(
        __file__=str(root / "aiter" / "jit" / "core.py"),
        get_user_jit_dir=lambda: str(jit),
        get_args_of_build=get_args_of_build,
    )
    monkeypatch.setitem(sys.modules, "aiter.jit", types.SimpleNamespace(core=core))
    # a checkout another user owns (a bind mount), with no safe.directory configured
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    config = types.SimpleNamespace(
        pipeline_parallel_size=1,
        tp_world_size=2,
        pcp_group_size=1,
        tp_rank_start=0,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank_local=0, pipeline_parallel_rank=0
        ),
    )
    with caplog.at_level(logging.DEBUG, logger="atom"):
        assert check_aiter_jit(config, 1) == []
        assert caplog.records == []
        assert check_aiter_jit(config, 0) == ["module_old"]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "module_old" in warned[0]
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG] == [
        "AITER JIT check: no sources for module_bad"
    ]
    assert any(
        "1 of 3 modules checked" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.INFO
    )
