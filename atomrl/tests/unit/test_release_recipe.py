# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Check the release build arguments without starting Docker."""

import os
import shutil
import subprocess
from pathlib import Path


def test_archive_build_preserves_atom_commit(tmp_path):
    release = Path(__file__).resolve().parents[2] / "release"
    target = tmp_path / "atomrl" / "release"
    target.mkdir(parents=True)
    for name in ("build_image.sh", "versions.env"):
        shutil.copyfile(release / name, target / name)

    commit = "1234567890abcdef" * 2 + "12345678"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'docker() { printf "%s\\n" "$@"; }\nsource "$1"',
            "bash",
            str(target / "build_image.sh"),
        ],
        cwd=tmp_path,
        env={**os.environ, "ATOM_COMMIT": commit},
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"ATOM_COMMIT={commit}" in result.stdout.splitlines()
