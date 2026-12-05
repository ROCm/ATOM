# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""sandbox_reaped, the check run_one.sh makes after each phase, on the python it runs
(the bytes between its heredoc markers in _sandbox.sh): a sandbox is gone only when
its pid 1 is (ENOENT, ESRCH) or now belongs to another pid namespace; any answer that
does not say so -- EACCES, an info file that is not bwrap's -- counts as running."""

import errno
import json
import os
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent
SRC = (HERE / "_sandbox.sh").read_text(encoding="utf-8")
CHECK = SRC.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def reaped(readlink):
    """The check's exit code over sys.argv, os.readlink answering as `readlink` says."""
    real = os.readlink
    os.readlink = readlink
    try:
        exec(compile(CHECK, "sandbox_reaped", "exec"), {"__name__": "__main__"})
    except SystemExit as exc:
        return exc.code
    finally:
        os.readlink = real
    raise AssertionError("the check did not exit")


def info(tmp_path, pid=4242, ns=777, name="a.info"):
    p = tmp_path / name
    p.write_text(json.dumps({"child-pid": pid, "pid-namespace": ns}), encoding="utf-8")
    return str(p)


def raises(code):
    def readlink(path):
        raise OSError(code, os.strerror(code), path)

    return readlink


@pytest.fixture
def argv(monkeypatch):
    def set_(paths):
        monkeypatch.setattr("sys.argv", ["sandbox_reaped", *paths])

    return set_


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ESRCH])
def test_a_pid_that_is_gone_is_reaped(tmp_path, argv, code):
    argv([info(tmp_path)])
    assert reaped(raises(code)) == 0


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO])
def test_a_pid_that_cannot_be_read_counts_as_running(tmp_path, argv, code):
    argv([info(tmp_path)])
    assert reaped(raises(code)) == 1


def test_its_namespace_still_there_is_running_and_another_is_not(tmp_path, argv):
    argv([info(tmp_path)])
    assert reaped(lambda p: "pid:[777]") == 1
    assert reaped(lambda p: "pid:[778]") == 0


def test_a_sandbox_that_never_started_is_reaped(tmp_path, argv):
    empty = tmp_path / "b.info"
    empty.write_text("", encoding="utf-8")
    argv([str(tmp_path / "none.info"), str(empty)])
    assert reaped(lambda p: "pid:[777]") == 0


@pytest.mark.parametrize("text", ["{not json", '{"child-pid": "x"}', "[]"])
def test_an_info_file_that_is_not_bwraps_counts_as_running(tmp_path, argv, text):
    p = tmp_path / "c.info"
    p.write_text(text, encoding="utf-8")
    argv([str(p)])
    assert reaped(raises(errno.ENOENT)) == 1


def test_an_info_file_that_cannot_be_read_counts_as_running(tmp_path, argv):
    d = tmp_path / "d.info"
    d.mkdir()
    argv([str(d)])
    assert reaped(raises(errno.ENOENT)) == 1
