# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""validate_pr.sh's CLI errors: exit 2 and no report, before anything runs (SKILL.md)."""

import pathlib
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "validate_pr.sh"
FLAGS = ("--repo", "--patch", "--head-sha", "--target", "--label", "--out")


def validate(*args):
    """validate_pr.sh's exit code and stderr; a non-zero exit is the answer here."""
    got = subprocess.run(
        ["bash", str(SCRIPT), *args], check=False, capture_output=True, text=True
    )
    return got.returncode, got.stderr


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_with_no_value_is_a_cli_error(flag):
    """hostile18: `--repo` last on the line hit set -u's unbound $2 and exited 1, the
    BLOCK/NEEDS_WORK code, where SKILL.md says a CLI error is exit 2."""
    rc, err = validate(flag)
    assert rc == 2, err
    assert f"{flag} needs a value" in err


@pytest.mark.parametrize("args", [[], ["--bogus", "x"], ["--repo", "/nonexistent"]])
def test_missing_or_unknown_arguments_are_cli_errors(args):
    rc, err = validate(*args)
    assert rc == 2, err
