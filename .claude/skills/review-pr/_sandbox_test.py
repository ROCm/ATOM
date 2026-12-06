# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_sandbox_run, the part of an agent's sandbox between its cgroup and bwrap: its verdict
on the cgroup it runs in (bounded only on cgroup v2, with the limits it was asked
for), its arguments, that it dies with its parent, and that the copy back leaves the
host directory exactly what the agent left. The real sandbox -- every bound enforced,
and no process outliving it -- is _bounds_test.sh's and _panel_test.sh's, on a
cgroup v2 runner."""

import errno
import pathlib
import signal
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _sandbox_run

# prctl(2)
PR_GET_PDEATHSIG = 2


@pytest.mark.parametrize(
    "argv, name",
    [
        (["8x", "64", "1024"], "ATOM_SANDBOX_MEMORY"),
        (["1024", "", "1024"], "ATOM_SANDBOX_TASKS"),
        (["1024", "64", "0"], "ATOM_SANDBOX_FS"),
        (["1024", "-1", "1024"], "ATOM_SANDBOX_TASKS"),
    ],
)
def test_a_bound_that_is_not_a_positive_number_is_a_setup_failure(argv, name, capsys):
    """125 and the bound it names, before anything else: never a traceback."""
    assert _sandbox_run.main([*argv, "/nonexistent", "--", "true"]) == 125
    assert name in capsys.readouterr().err


def test_it_asks_to_die_with_its_parent_before_bwrap_runs(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(_sandbox_run, "unbounded", lambda m, t: "")
    monkeypatch.setattr(_sandbox_run, "die_with_parent", lambda: order.append("pdeath"))
    monkeypatch.setattr(_sandbox_run, "mount_fs", lambda own, size: order.append("fs"))
    monkeypatch.setattr(_sandbox_run, "copy_back", lambda fs, own: order.append("back"))

    class Done:
        returncode = 7

    def run(argv, check):
        order.append("bwrap")
        return Done()

    monkeypatch.setattr(_sandbox_run.subprocess, "run", run)
    assert _sandbox_run.main(["1024", "64", "1024", str(tmp_path), "--", "bwrap"]) == 7
    assert order == ["pdeath", "fs", "bwrap", "back"]


def test_die_with_parent_sets_sigkill_as_the_parent_death_signal():
    """In a child of its own, so this test's process keeps its own setting."""
    code = (
        "import ctypes, sys; sys.path.insert(0, sys.argv[1]); import _sandbox_run; "
        "_sandbox_run.die_with_parent(); libc = ctypes.CDLL(None); "
        "sig = ctypes.c_int(); libc.prctl(int(sys.argv[2]), ctypes.byref(sig), 0, 0, 0); "
        "sys.exit(sig.value)"
    )
    argv = [sys.executable, "-c", code, str(HERE), str(PR_GET_PDEATHSIG)]
    rc = subprocess.run(argv, check=False).returncode
    assert rc == signal.SIGKILL


def test_the_copy_back_leaves_exactly_what_the_agent_left(monkeypatch, tmp_path):
    """The host directory is emptied, then filled from the agent's copy: what the
    agent deleted is gone, what it wrote is there, its link is a link."""
    own, fs = tmp_path / "own", tmp_path / "own.fs"
    (own / "sub").mkdir(parents=True)
    (own / "old.txt").write_text("deleted by the agent", encoding="utf-8")
    (own / "sub" / "stale").write_text("x", encoding="utf-8")
    (fs / "own").mkdir(parents=True)
    (fs / "own" / "new.txt").write_text("written", encoding="utf-8")
    (fs / "own" / "link").symlink_to("/etc/passwd")

    def run(*argv):
        if argv[0] == "umount" and argv[1] == str(fs):
            _sandbox_run.empty(fs)  # what unmounting the tmpfs leaves of it
        elif argv[0] != "umount":
            subprocess.run(argv, check=True)

    monkeypatch.setattr(_sandbox_run, "run", run)
    _sandbox_run.copy_back(str(fs), str(own))
    assert sorted(p.name for p in own.iterdir()) == ["link", "new.txt"]
    assert (own / "link").is_symlink() and not fs.exists()


# _sandbox_run: the cgroup v2 limits a sandbox runs under, read back from the kernel.
SCOPE = "/user.slice/user-1.slice/user@1.service/app.slice/run-x.scope"


def kernel(files):
    """A read(path) answering from `files`, as the kernel would; a missing one raises."""

    def read(path):
        if path not in files:
            raise FileNotFoundError(errno.ENOENT, "No such file", path)
        return files[path]

    return read


def v2(
    memory="1073741824\n",
    tasks="512\n",
    cgroup=f"0::{SCOPE}\n",
    swap="0\n",
    group="1\n",
):
    root = f"/sys/fs/cgroup{SCOPE}"
    files = {
        "/proc/self/cgroup": cgroup,
        f"{root}/memory.max": memory,
        f"{root}/memory.swap.max": swap,
        f"{root}/pids.max": tasks,
        f"{root}/memory.oom.group": group,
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
        # An OOM kill that does not take the whole scope (OOMPolicy is not kill).
        (v2(group="0\n"), "memory.oom.group is 0, not 1"),
        (v2(group=None), "No such file"),
        ({"/proc/self/cgroup": f"0::{SCOPE}\n"}, "No such file"),
        ({}, "No such file"),
    ],
)
def test_anything_short_of_every_limit_is_unbounded(files, why):
    assert why in _sandbox_run.unbounded(1 << 30, 512, kernel(files))
