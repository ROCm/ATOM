# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""validate_pr.sh's CLI errors: exit 2 and no report, before anything runs (SKILL.md)."""

import pathlib
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "validate_pr.sh"
FLAGS = ("--repo", "--patch", "--head-sha", "--target", "--label", "--out")


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_with_no_value_is_a_cli_error(flag):
    """hostile18: `--repo` last on the line hit set -u's unbound $2 and exited 1, the
    BLOCK/NEEDS_WORK code, where SKILL.md says a CLI error is exit 2."""
    got = subprocess.run(["bash", str(SCRIPT), flag], capture_output=True, text=True)
    assert got.returncode == 2, got.stderr
    assert f"{flag} needs a value" in got.stderr


@pytest.mark.parametrize("args", [[], ["--bogus", "x"], ["--repo", "/nonexistent"]])
def test_missing_or_unknown_arguments_are_cli_errors(args):
    got = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True)
    assert got.returncode == 2, got.stderr
