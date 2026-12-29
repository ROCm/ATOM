# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom.utils.aiter_jit_check: a JIT module older than its sources' last commit is
reported; one built after it, one whose sources are unknown, or a checkout that is
not a git repository are not; a config without the pipeline or local rank fields
skips the check quietly."""

import logging
import os
import subprocess
import sys
import types

from atom.utils.aiter_jit_check import check_aiter_jit
from atom.utils.aiter_jit_check import stale_modules as _stale


def stale_modules(*a, **kw):
    return _stale(*a, **kw)[0]


def _git(root, *args):
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE="@1000000000 +0000",
        GIT_COMMITTER_DATE="@1000000000 +0000",
    )
    subprocess.run(["git", "-C", root, *args], check=True, env=env, capture_output=True)


def test_stale_modules(tmp_path):
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    (root / "csrc" / "op").mkdir(parents=True)
    jit.mkdir()
    src, hdr = root / "csrc" / "op" / "op.cu", root / "csrc" / "op" / "op.cuh"
    src.write_text("a")
    hdr.write_text("b")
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
    # a change to a header beside a source counts too
    hdr.write_text("c")
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE="@1000002000 +0000",
        GIT_COMMITTER_DATE="@1000002000 +0000",
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qam",
            "hdr",
        ],
        check=True,
        env=env,
    )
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
    # no budget: nothing compared, nothing reported
    assert _stale(str(jit), str(root), srcs.get, budget=0) == ([], 0, 3)
    # no git checkout: nothing reported
    assert stale_modules(str(jit), str(tmp_path / "nowhere"), srcs.get) == []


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
        assert [(r.levelno, r.getMessage()[:26]) for r in caplog.records] == [
            (logging.DEBUG, "AITER JIT check skipped: A")
        ]


def test_only_a_machines_first_device_warns(tmp_path, monkeypatch, caplog):
    # a stand-in AITER: a git checkout holding aiter/jit's build config and one source
    root, jit = tmp_path / "aiter", tmp_path / "jit"
    (root / "aiter" / "jit").mkdir(parents=True)
    jit.mkdir()
    (root / "aiter" / "jit" / "optCompilerConfig.json").write_text('{"module_old": {}}')
    src = root / "op.cu"
    src.write_text("a")
    _git(root, "init", "-q")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "op")
    for name in ("module_old", "module_other"):  # module_other: not in the config
        so = jit / f"{name}.so"
        so.write_text("")
        os.utime(so, (999_999_000, 999_999_000))
    core = types.SimpleNamespace(
        __file__=str(root / "aiter" / "jit" / "core.py"),
        get_user_jit_dir=lambda: str(jit),
        get_args_of_build=lambda name: {"srcs": [str(src)]},
    )
    monkeypatch.setitem(sys.modules, "aiter.jit", types.SimpleNamespace(core=core))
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
