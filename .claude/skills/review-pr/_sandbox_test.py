# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_sandbox_reaped, the check run_one.sh makes after each phase: a sandbox is gone only
when its pid 1 is (ENOENT, ESRCH) or now belongs to another pid namespace; any answer
that does not say so -- EACCES, an info file that is not bwrap's -- counts as running.
And _sandbox_run's verdict on the cgroup it runs in: bounded only on cgroup v2, with
the limits it was asked for."""

import errno
import json
import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _sandbox_reaped
import _sandbox_run


def info(tmp_path, pid=4242, ns=777, name="a.info"):
    p = tmp_path / name
    p.write_text(json.dumps({"child-pid": pid, "pid-namespace": ns}), encoding="utf-8")
    return str(p)


def raises(code):
    def readlink(path):
        raise OSError(code, os.strerror(code), path)

    return readlink


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ESRCH])
def test_a_pid_that_is_gone_is_reaped(tmp_path, code):
    assert _sandbox_reaped.running([info(tmp_path)], raises(code)) == []


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO])
def test_a_pid_that_cannot_be_read_counts_as_running(tmp_path, code):
    assert _sandbox_reaped.running([info(tmp_path)], raises(code)) != []


def test_its_namespace_still_there_is_running_and_another_is_not(tmp_path):
    paths = [info(tmp_path)]
    assert _sandbox_reaped.running(paths, lambda p: "pid:[777]") == paths
    assert _sandbox_reaped.running(paths, lambda p: "pid:[778]") == []


def test_a_sandbox_that_never_started_is_reaped(tmp_path):
    empty = tmp_path / "b.info"
    empty.write_text("", encoding="utf-8")
    paths = [str(tmp_path / "none.info"), str(empty)]
    assert _sandbox_reaped.running(paths, lambda p: "pid:[777]") == []


@pytest.mark.parametrize("text", ["{not json", '{"child-pid": "x"}', "[]"])
def test_an_info_file_that_is_not_bwraps_counts_as_running(tmp_path, text):
    p = tmp_path / "c.info"
    p.write_text(text, encoding="utf-8")
    assert _sandbox_reaped.running([str(p)], raises(errno.ENOENT)) != []


def test_an_info_file_that_cannot_be_read_counts_as_running(tmp_path):
    d = tmp_path / "d.info"
    d.mkdir()
    assert _sandbox_reaped.running([str(d)], raises(errno.ENOENT)) != []


def test_the_script_exits_by_the_verdict(tmp_path):
    """What _sandbox.sh runs: 0 when every sandbox is gone, 1 and the reason otherwise."""
    script = [sys.executable, str(HERE / "_sandbox_reaped.py")]
    gone = subprocess.run(
        [*script, str(tmp_path / "none.info")], capture_output=True, check=False
    )
    bad = tmp_path / "e.info"
    bad.write_text("{not json", encoding="utf-8")
    alive = subprocess.run(
        [*script, str(bad)], capture_output=True, text=True, check=False
    )
    assert gone.returncode == 0
    assert alive.returncode == 1
    assert "not bwrap's info" in alive.stderr


# _sandbox_run: the cgroup v2 limits a sandbox runs under, read back from the kernel.
SCOPE = "/user.slice/user-1.slice/user@1.service/app.slice/run-x.scope"


def kernel(files):
    """A read(path) answering from `files`, as the kernel would; a missing one raises."""

    def read(path):
        if path not in files:
            raise FileNotFoundError(errno.ENOENT, "No such file", path)
        return files[path]

    return read


def v2(memory="1073741824\n", tasks="512\n", cgroup=f"0::{SCOPE}\n", swap="0\n"):
    root = f"/sys/fs/cgroup{SCOPE}"
    files = {
        "/proc/self/cgroup": cgroup,
        f"{root}/memory.max": memory,
        f"{root}/memory.swap.max": swap,
        f"{root}/pids.max": tasks,
    }
    return {k: v for k, v in files.items() if v is not None}


def test_a_v2_scope_with_its_limits_is_bounded():
    assert _sandbox_run.unbounded(1 << 30, 512, kernel(v2())) == ""


@pytest.mark.parametrize(
    "files, why",
    [
        # cgroup v1 (or hybrid): the scope is in the name=systemd tree, memory is not.
        (
            v2(cgroup=f"12:memory:/user.slice\n1:name=systemd:{SCOPE}\n"),
            "not in a cgroup v2 scope",
        ),
        (v2(cgroup="0::/\n"), "not in a cgroup v2 scope"),
        # hybrid: a unified line beside the v1 controllers, which still hold memory
        (
            v2(cgroup=f"0::{SCOPE}\n4:memory:/user.slice\n1:name=systemd:{SCOPE}\n"),
            "not in a cgroup v2 scope",
        ),
        (v2(memory="max\n"), "memory.max"),
        (v2(memory="2147483648\n"), "memory.max"),
        (v2(tasks="max\n"), "pids.max"),
        (v2(swap="max\n"), "memory.swap.max"),
        (v2(swap="1048576\n"), "memory.swap.max"),
        (v2(swap=None), "No such file"),
        ({"/proc/self/cgroup": f"0::{SCOPE}\n"}, "No such file"),
        ({}, "No such file"),
    ],
)
def test_anything_short_of_every_limit_is_unbounded(files, why):
    assert why in _sandbox_run.unbounded(1 << 30, 512, kernel(files))
