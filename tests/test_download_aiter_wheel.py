# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "scripts"
    / "download_aiter_wheel.sh"
)
DEFAULT_WHEEL = "amd_aiter-0.1.1+g1-cp312-cp312-linux_x86_64.whl"
ROCM103_WHEEL = "amd_aiter-0.1.1+rocm10.3.g1-cp312-cp312-linux_x86_64.whl"

# `docker` is faked below; curl and jq are real, as on a GitHub runner.
pytestmark = pytest.mark.skipif(
    not (shutil.which("jq") and shutil.which("curl")),
    reason="the download script reads its manifest with curl and jq",
)


def _download(tmp_path, label=None, with_rocm103=True, **env):
    """Run the script against a file:// manifest; ``label`` is the base image's
    ROCm label (None: an image without labels, False: unreadable)."""
    wheels = {}
    for name in (DEFAULT_WHEEL, ROCM103_WHEEL):
        (tmp_path / name).write_bytes(b"wheel")
        wheels[name] = {"wheel_name": name, "wheel_url": (tmp_path / name).as_uri()}
    manifest = {"branch": "main", "timestamp": "2026-12-21T00:00:00Z", "commit": "c1"}
    manifest["wheels"] = {"cp312": wheels[DEFAULT_WHEEL]}
    if with_rocm103:
        manifest["rocm"] = {"10.3": {"cp312": wheels[ROCM103_WHEEL]}}
    (tmp_path / "latest.json").write_text(json.dumps(manifest))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/bin/sh\nexit 1\n"
        if label is False
        else f"#!/bin/sh\necho '{label or ''}'\n"
    )
    docker.chmod(0o755)

    out = tmp_path / "out"
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        check=False,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ATOM_PYTHON_TAG": "cp312",
            "GITHUB_TOKEN": "unused",
            "API_URL": "file:///nonexistent",
            "S3_MAIN_MANIFEST_URL": (tmp_path / "latest.json").as_uri(),
            "AITER_WHEEL_OUTPUT_DIR": str(out),
            "AITER_WHEEL_DOWNLOAD_MAX_ATTEMPTS": "1",
            "AITER_WHEEL_RETRY_DELAY_SECONDS": "0",
            "ATOM_BASE_IMAGE": "rocm/atom-dev:latest",
            **env,
        },
        capture_output=True,
        text=True,
    )
    downloaded = sorted(p.name for p in out.glob("*.whl")) if out.exists() else []
    return result, downloaded


@pytest.mark.parametrize("label", ["7.2.4", None])
def test_a_rocm7_or_unlabeled_image_keeps_the_default_wheel(tmp_path, label):
    result, downloaded = _download(tmp_path, label)
    assert result.returncode == 0, result.stderr
    assert downloaded == [DEFAULT_WHEEL]


def test_a_rocm10_image_takes_its_line_from_the_manifest(tmp_path):
    result, downloaded = _download(tmp_path, "10.3.0rc0")
    assert result.returncode == 0, result.stderr
    assert downloaded == [ROCM103_WHEEL]


def test_aiter_rocm_overrides_the_label(tmp_path):
    result, downloaded = _download(tmp_path, "7.2.4", AITER_ROCM="10.3")
    assert result.returncode == 0, result.stderr
    assert downloaded == [ROCM103_WHEEL]


def test_a_missing_rocm10_wheel_stops_instead_of_taking_the_rocm7_one(tmp_path):
    result, downloaded = _download(tmp_path, "10.3.0rc0", with_rocm103=False)
    assert result.returncode != 0
    assert "no ROCm 10.3 wheel" in result.stderr
    assert downloaded == []


def test_an_unreadable_label_stops(tmp_path):
    result, downloaded = _download(tmp_path, False)
    assert result.returncode != 0
    assert "cannot read the ROCm label" in result.stderr
    assert downloaded == []
