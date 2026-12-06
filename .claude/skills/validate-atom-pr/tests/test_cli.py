# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""validate_pr.sh's CLI errors: exit 2 and no report, before anything runs (SKILL.md)."""

import os
import pathlib
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "validate_pr.sh"
FLAGS = ("--repo", "--patch", "--head-sha", "--target", "--label", "--out")


def validate(*args, env=None):
    """validate_pr.sh's exit code and stderr; a non-zero exit is the answer here."""
    got = subprocess.run(
        ["bash", str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return got.returncode, got.stderr


def valid_flags(tmp_path):
    """{flag: value} for a run whose every flag is valid: a git checkout, a readable
    patch, and an --out that does not exist yet."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    patch = tmp_path / "pr.diff"
    patch.write_text("", encoding="utf-8")
    return {
        "--repo": str(repo),
        "--patch": str(patch),
        "--head-sha": "0" * 40,
        "--target": "tests/test_x.py",
        "--label": "t",
        "--out": str(tmp_path / "report.json"),
    }


def argv(flags):
    return [part for pair in flags.items() for part in pair]


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_with_no_value_is_a_cli_error(flag):
    """hostile18: `--repo` last on the line hit set -u's unbound $2 and exited 1, the
    BLOCK/NEEDS_WORK code, where SKILL.md says a CLI error is exit 2."""
    rc, err = validate(flag)
    assert rc == 2, err
    assert f"{flag} needs a value" in err


@pytest.mark.parametrize(
    "args, said",
    [
        ([], "--repo is required"),
        (["--bogus", "x"], "unknown argument: --bogus"),
        (["--repo", "/nonexistent"], "--patch is required"),
    ],
    ids=["no-arguments", "unknown-flag", "missing-required-flag"],
)
def test_missing_or_unknown_arguments_are_cli_errors(args, said):
    rc, err = validate(*args)
    assert rc == 2, err
    assert said in err


def test_a_repo_that_is_not_a_checkout_is_a_cli_error(tmp_path):
    """Every other flag valid; --repo a directory in no repository (git looks no
    higher than tmp_path): exit 2, said, no report."""
    flags = valid_flags(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    flags["--repo"] = str(plain)
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp_path))
    rc, err = validate(*argv(flags), env=env)
    assert rc == 2, err
    assert f"--repo {plain} is not a git checkout" in err
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize(
    "make",
    [
        lambda p: None,
        lambda p: p.mkdir(),
        pytest.param(
            lambda p: p.write_text("") or p.chmod(0o000),
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root reads a mode-000 file"
            ),
        ),
    ],
    ids=["missing", "a-directory", "mode-000"],
)
def test_a_patch_that_is_no_readable_file_is_a_cli_error(tmp_path, make):
    """Every other flag valid; --patch names no file, a directory (readable, and no
    patch: hostile20 N4) or a file this user cannot read: exit 2, said, no report."""
    flags = valid_flags(tmp_path)
    patch = tmp_path / "bad.diff"
    make(patch)
    flags["--patch"] = str(patch)
    rc, err = validate(*argv(flags))
    assert rc == 2, err
    assert f"--patch {patch} is not a readable file" in err
    assert not (tmp_path / "report.json").exists()
