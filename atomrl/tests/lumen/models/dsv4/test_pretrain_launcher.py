# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Exercise the pretrain scripts with a shell function in place of Docker."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[4] / "lumen/examples/dsv4/fp8_pretrain"
TRACKER = "latest_checkpointed_iteration.txt"
ITER = "iter_0000007"
METADATA = ("common.pt", "metadata.json", ".metadata")


@pytest.fixture
def launch(tmp_path):
    shared = tmp_path / "runs/data"
    shared.mkdir(parents=True)
    for split in ("train", "valid"):
        for ext in ("bin", "idx"):
            (shared / f"dapo_{split}_text_document.{ext}").touch()
    (shared / "manifest.json").write_text("{}")
    (tmp_path / "raw.parquet").touch()
    env = {
        "PATH": os.environ["PATH"],
        "IMAGE": "test-image",
        "IFNAME": "test",
        "PRECISION": "fp8",
        "CKPT_DIR": tmp_path,
        "DATA_DIR": tmp_path / "data",
        "RUNS_DIR": tmp_path / "runs",
        "LOCAL_DIR": tmp_path / "local",
        "RAW_DAPO": tmp_path / "raw.parquet",
    }

    def invoke(*args, **overrides):
        # Capture only the Docker arguments, even when the launcher redirects stdout.
        return subprocess.run(
            [
                "bash",
                "-c",
                r"""exec 3>&1; docker() { printf '%s\0' "$@" >&3; }; source "$@" >/dev/null""",
                "_",
                *args,
            ],
            env=env | overrides,
            cwd=SCRIPTS,
            check=False,
            capture_output=True,
            text=True,
        )

    invoke("prepare_data.sh", "build").check_returncode()
    invoke("prepare_data.sh", "install").check_returncode()
    return invoke


@pytest.mark.parametrize("external", [False, True])
def test_megatron_source_for_build_and_training(launch, tmp_path, external):
    tree = tmp_path / "prepared"
    (tree / "megatron/core").mkdir(parents=True)
    (tree / "megatron/core/__init__.py").touch()
    env = {"MEGATRON_DIR": tree} if external else {}
    build = launch("prepare_data.sh", "build", **env)
    train = launch("run_pretrain.sh", "run", "main", "master", "1", SAVE="1", **env)
    for result in (build, train):
        result.check_returncode()
        args = result.stdout.split("\0")
        assert (f"{tree}:/workspace/Megatron-LM:ro" in args) == external
        assert ("MEGATRON_PATH=/workspace/Megatron-LM" in args) == external
    assert "PYTHONPATH" in build.stdout
    assert "/runs/ckpt_meta/main" not in train.stdout


def test_rejects_stale_runs_and_different_installed_data(launch, tmp_path):
    args = ("run_pretrain.sh", "run", "main", "master", "0")
    sums = tmp_path / "runs/data/SHA256SUMS"
    original = sums.read_bytes()
    sums.write_bytes(b"another build")
    assert "prepare_data.sh install" in launch(*args).stderr
    sums.write_bytes(original)
    launch(*args).check_returncode()
    assert "fresh RUN_ID" in launch(*args).stderr
    (tmp_path / "runs/ckpt_meta/old").mkdir(parents=True)
    old = launch("run_pretrain.sh", "run", "old", "master", "1", SAVE="1")
    assert old.returncode and "fresh RUN_ID" in old.stderr
    assert not old.stdout


def _checkpoint(path):
    (path / ITER).mkdir(parents=True)
    (path / TRACKER).write_text("7")
    for name in METADATA:
        (path / ITER / name).write_text(name)


def test_load_checks_local_tracker_and_restores_missing_metadata(launch, tmp_path):
    _checkpoint(tmp_path / "runs/ckpt_meta/main")
    load = tmp_path / "local/ckpt/main"
    (load / ITER).mkdir(parents=True)
    (load / TRACKER).write_text("3")
    args = ("run_pretrain.sh", "run", "next", "master", "1")
    stale = launch(*args, LOAD_RUN="main")
    assert stale.returncode and TRACKER in stale.stderr and not stale.stdout
    (load / TRACKER).unlink()
    result = launch(*args, LOAD_RUN="main")
    result.check_returncode()
    assert f"{load}:/load:ro" in result.stdout.split("\0")
    assert (load / TRACKER).read_text() == "7"
    for name in METADATA:
        assert (load / ITER / name).read_text() == name


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("", 0),
        ("make", 9),
        ("torchrun", 23),
        ("metadata", 1),
        ("terminated", 143),
        ("incomplete", 1),
    ],
)
def test_container_build_exit_and_publication(launch, tmp_path, failure, expected):
    tree = tmp_path / "prepared"
    datasets = tree / "megatron/core/datasets"
    datasets.mkdir(parents=True)
    (tree / "pretrain_gpt.py").touch()
    (datasets / "helpers_cpp.host.so").touch()
    ckpt = tmp_path / "ckpt"
    _checkpoint(ckpt)
    if failure == "metadata":
        (ckpt / ITER / ".metadata").unlink()

    result = launch(
        "run_pretrain.sh", "run", "main", "master", "0", SAVE="1", NNODES="1", STEPS="7"
    )
    result.check_returncode()
    args = result.stdout.split("\0")
    assert "/runs/ckpt_meta/main" in args
    assert "EXPECTED_STEP=7" in args
    # Run the actual container command with scratch paths and stand-ins for the toolchain.
    mocks = """
    mktemp() { command mktemp -d "$ROOT/copy.XXXXXXXX"; }
    cd() { if [[ $1 = /ckpt ]]; then builtin cd "$ROOT/ckpt"; else builtin cd "$@"; fi; }
    make() {
        [[ $PWD = "$ROOT"/copy.*/megatron/core/datasets && ! -e helpers_cpp.host.so ]]
        if [[ $FAILURE = make ]]; then return 9; fi
        touch helpers_cpp.image.so
    }
    python3() { test -f helpers_cpp.image.so; }
    torchrun() {
        [[ $PYTHONPATH = *":$MEGATRON_PATH" && -f $MEGATRON_PATH/pretrain_gpt.py ]]
        [[ -f $MEGATRON_PATH/megatron/core/datasets/helpers_cpp.image.so ]]
        if [[ $FAILURE = torchrun ]]; then return 23; fi
        echo ' iteration        1/       7 | lm loss: 12.0'
        if [[ $FAILURE = terminated ]]; then kill -TERM "$$"; return 0; fi
        if [[ $FAILURE = incomplete ]]; then return 0; fi
        echo ' iteration        7/       7 | lm loss: 10.0'
    }
    """
    publish = tmp_path / "published"
    command = mocks + args[args.index("-c") + 1]
    container = subprocess.run(
        ["bash", "-c", command, "_", tmp_path / "node0", publish],
        env={
            "PATH": os.environ["PATH"],
            "ROOT": tmp_path,
            "MEGATRON_PATH": tree,
            "FAILURE": failure,
            "EXPECTED_STEP": "7",
        },
        cwd=SCRIPTS.parents[2],
        check=False,
    )
    assert container.returncode == expected, (tmp_path / "node0.log").read_text()
    assert int((tmp_path / "node0.exit").read_text()) == expected
    assert (datasets / "helpers_cpp.host.so").exists()
    if failure:
        assert not (publish / TRACKER).exists()
    else:
        assert (publish / TRACKER).read_text() == "7"
        for name in METADATA:
            assert (publish / ITER / name).read_text() == name


@pytest.mark.parametrize(
    "rank,stop,target", [("0", "6", ""), ("3", "6", "6"), ("3", "101", "100")]
)
def test_only_last_rank_checks_requested_step(launch, rank, stop, target):
    result = launch(
        "run_pretrain.sh",
        "run",
        "main",
        "master",
        rank,
        EXIT_STEP=stop,
        LUMEN_BLOCKSCALE_BACKEND="triton",
    )
    result.check_returncode()
    args = result.stdout.split("\0")
    assert f"EXPECTED_STEP={target}" in args
    assert "LUMEN_BLOCKSCALE_BACKEND=triton" in args
