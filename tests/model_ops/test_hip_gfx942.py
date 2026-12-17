# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared gfx942 HIP helper (hip_gfx942.py) on CPU, with hipcc stubbed:
the code-object cache, its key and its directory, and a failed build."""

import os
import subprocess

import pytest

from atom.model_ops import hip_gfx942


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def builds(monkeypatch):
    """hipcc stubbed: each build's command, its output a fixed object."""
    cmds = []

    def hipcc(cmd, **kwargs):
        cmds.append(cmd)
        with open(cmd[cmd.index("-o") + 1], "wb") as f:
            f.write(b"co")

    monkeypatch.setattr(hip_gfx942.subprocess, "run", hipcc)
    return cmds


def test_code_object_built_once_per_source_and_command(
    monkeypatch, tmp_path, home, builds
):
    src = tmp_path / "k.hip"
    src.write_text("// v1")
    first = hip_gfx942._code_object(str(src), ())
    assert first.startswith(str(home / ".cache" / "atom" / "hip"))
    assert hip_gfx942._code_object(str(src), ()) == first
    assert len(builds) == 1
    assert hip_gfx942._code_object(str(src), ("-DX",)) != first
    src.write_text("// v2")
    assert hip_gfx942._code_object(str(src), ()) != first
    # another hipcc is another command
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    assert hip_gfx942._code_object(str(src), ()) != first
    assert len(builds) == 4


def test_failed_build_leaves_no_temp_file_and_says_why(monkeypatch, tmp_path, home):
    def hipcc(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"k.hip:1: error: boom")

    src = tmp_path / "k.hip"
    src.write_text("// v1")
    monkeypatch.setattr(hip_gfx942.subprocess, "run", hipcc)
    with pytest.raises(subprocess.CalledProcessError, match="error: boom"):
        hip_gfx942._code_object(str(src), ())
    assert os.listdir(hip_gfx942._cache_dir()) == []


def test_cache_dir_is_private(home):
    path = hip_gfx942._cache_dir()
    assert path == str(home / ".cache" / "atom" / "hip")
    assert os.stat(path).st_mode & 0o077 == 0


def test_cache_dir_writable_by_others_is_refused(home):
    os.chmod(hip_gfx942._cache_dir(), 0o777)
    with pytest.raises(PermissionError, match="writable by group or others"):
        hip_gfx942._cache_dir()


def test_cache_dir_of_another_user_is_refused(home, monkeypatch):
    hip_gfx942._cache_dir()
    uid = os.geteuid()
    monkeypatch.setattr(hip_gfx942.os, "geteuid", lambda: uid + 1)
    with pytest.raises(PermissionError, match="not a directory owned"):
        hip_gfx942._cache_dir()
