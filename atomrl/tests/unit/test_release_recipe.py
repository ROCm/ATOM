# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Check the release build arguments without starting Docker."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def _release_script(tmp_path):
    release = Path(__file__).resolve().parents[2] / "release"
    target = tmp_path / "atomrl" / "release"
    target.mkdir(parents=True)
    for name in ("build_image.sh", "versions.env"):
        shutil.copyfile(release / name, target / name)

    return target / "build_image.sh"


def _clean_env():
    # A parent checkout or CI job can export Git settings and a pinned commit.
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") and k != "ATOM_COMMIT"
    }


def _build_args(script, **overrides):
    env = _clean_env()
    env.update(overrides)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'docker() { printf "%s\\n" "$@"; }\nsource "$1"',
            "bash",
            str(script),
        ],
        cwd=script.parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_archive_build_preserves_atom_commit(tmp_path):
    script = _release_script(tmp_path)
    commit = "1234567890abcdef" * 2 + "12345678"
    assert f"ATOM_COMMIT={commit}" in _build_args(script, ATOM_COMMIT=commit)


def test_export_inside_another_work_tree_keeps_atom_commit(tmp_path):
    # An export unpacked in a CI workspace or a parent repository is not a
    # checkout of its own: the outer repository's HEAD is not its commit.
    for args in (
        ["init", "-q"],
        ["commit", "-q", "--allow-empty", "-m", "outer", "--no-gpg-sign"],
    ):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
            cwd=tmp_path,
            env=_clean_env(),
            check=True,
        )
    script = _release_script(tmp_path / "export")
    commit = "1234567890abcdef" * 2 + "12345678"
    assert f"ATOM_COMMIT={commit}" in _build_args(script, ATOM_COMMIT=commit)


def test_build_detects_clean_and_dirty_checkout(tmp_path):
    script = _release_script(tmp_path)

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
            cwd=tmp_path,
            env=_clean_env(),
            text=True,
        ).strip()

    git("init", "-q")
    git("add", "atomrl")
    git("commit", "-qm", "fixture", "--no-gpg-sign")
    head = git("rev-parse", "HEAD")
    assert f"ATOM_COMMIT={head}" in _build_args(script)
    with script.open("a") as f:
        f.write("\n# local edit\n")
    assert f"ATOM_COMMIT={head}-dirty" in _build_args(script)


def test_checkout_build_refuses_a_different_atom_commit(tmp_path):
    script = _release_script(tmp_path)

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
            cwd=tmp_path,
            env=_clean_env(),
            text=True,
        ).strip()

    git("init", "-q")
    git("add", "atomrl")
    git("commit", "-qm", "fixture", "--no-gpg-sign")
    head = git("rev-parse", "HEAD")
    assert f"ATOM_COMMIT={head}" in _build_args(script, ATOM_COMMIT=head)
    with script.open("a") as f:
        f.write("\n# local edit\n")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _build_args(script, ATOM_COMMIT=head)
    assert "unset ATOM_COMMIT" in raised.value.stderr


def test_release_uses_pinned_aiter_with_system_triton(tmp_path):
    args = _build_args(_release_script(tmp_path), ATOM_COMMIT="fixture")
    path = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile.release"
    recipe = path.read_text().replace("\\\n", " ")
    for key in ("BASE_IMAGE", "AITER_SHA"):
        default = re.search(rf"^ARG ({key}=\S+)$", recipe, re.MULTILINE)
        assert default and default.group(1) in args
    install = 'pip install --no-build-isolation --no-deps -e "${AITER_DIR}"'
    runs = [line for line in recipe.splitlines() if line.startswith("RUN ")]
    (layer,) = [run for run in runs if install in run]
    assert "export AITER_USE_SYSTEM_TRITON=1;" in layer.split(install)[0]


@pytest.mark.parametrize(
    "recipe_path",
    [
        "docker/Dockerfile.release",
        # Copies the release recipe's AITER step.
        "examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile",
    ],
)
def test_release_moves_aiter_with_its_submodules(recipe_path):
    # The image is judged after its AITER checkout moves to the pin with its
    # submodules; a checkout at a new revision keeps the old submodules
    # unless they are updated too.
    path = Path(__file__).resolve().parents[2] / recipe_path
    recipe = path.read_text().replace("\\\n", " ")
    install = 'pip install --no-build-isolation --no-deps -e "${AITER_DIR}"'
    runs = [line for line in recipe.splitlines() if line.startswith("RUN ")]
    (layer,) = [run for run in runs if install in run]
    move = layer.split(install)[0]
    checkout = 'git -C "${AITER_DIR}" checkout --detach "${AITER_SHA}";'
    update = 'git -C "${AITER_DIR}" submodule update --init --recursive;'
    assert checkout in move and update in move
    assert move.index(checkout) < move.index(update)
    # A shallow clone holds only the default branch's tip, so the pin is
    # fetched by its SHA instead.
    assert "git clone" not in move
    assert 'fetch --depth=1 origin "${AITER_SHA}"' in move


def test_every_aiter_move_updates_submodules_and_drops_old_kernels():
    # A checkout that moves AITER to a new revision keeps the old submodules,
    # and a plain clone has none, unless they are updated after the move. The
    # kernels the base image compiled stay in aiter/jit, untracked, and AITER
    # loads them from there when AITER_JIT_DIR is unset.
    atomrl = Path(__file__).resolve().parents[2]
    install = 'pip install --no-build-isolation --no-deps -e "${AITER_DIR}"'
    update = 'git -C "${AITER_DIR}" submodule update --init --recursive;'
    drop = 'rm -rf "${AITER_DIR}"/aiter/jit/*.so "${AITER_DIR}"/aiter/jit/build;'
    moved = []
    for path in sorted(atomrl.rglob("Dockerfile*")):
        recipe = path.read_text().replace("\\\n", " ")
        if install not in recipe:
            continue
        runs = [line for line in recipe.splitlines() if line.startswith("RUN ")]
        (layer,) = [run for run in runs if install in run]
        move = layer.split(install)[0]
        last = max(move.rfind("checkout --detach"), move.rfind("git clone"))
        if last < 0:
            continue
        moved.append(path.relative_to(atomrl).as_posix())
        assert update in move[last:] and drop in move[last:], path
    assert {
        "docker/Dockerfile.release",
        "docker/Dockerfile.dev",
        "docker/Dockerfile.lumen",
        "examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile",
    } <= set(moved)


def test_every_aiter_install_keeps_the_base_triton():
    # Every recipe under atomrl that installs AITER this way, copies included.
    atomrl = Path(__file__).resolve().parents[2]
    install = 'pip install --no-build-isolation --no-deps -e "${AITER_DIR}"'
    found = []
    for path in sorted(atomrl.rglob("Dockerfile*")):
        recipe = path.read_text().replace("\\\n", " ")
        if install not in recipe:
            continue
        found.append(path.relative_to(atomrl).as_posix())
        runs = [line for line in recipe.splitlines() if line.startswith("RUN ")]
        (layer,) = [run for run in runs if install in run]
        assert "export AITER_USE_SYSTEM_TRITON=1;" in layer.split(install)[0], path
    assert {
        "docker/Dockerfile.release",
        "docker/Dockerfile.dev",
        "docker/Dockerfile.lumen",
        "examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile",
    } <= set(found)


@pytest.mark.parametrize(
    "recipe",
    [
        "docker/Dockerfile.release",
        "docker/Dockerfile.dev",
        "docker/Dockerfile.lumen",
        "examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile",
    ],
)
def test_atomrl_install_keeps_the_base_pytorch(recipe):
    # The atom-dev base's PyTorch requires a Triton build the base does not
    # ship, so pip swaps in a CUDA wheel from PyPI whenever a resolution
    # reaches torch. AtomRL therefore goes in without its dependencies, which
    # the same layer installs: Accelerate, which requires torch, without its
    # own.
    atomrl = Path(__file__).resolve().parents[2]
    with (atomrl / "pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    text = (atomrl / recipe).read_text().replace("\\\n", " ")
    runs = [line for line in text.splitlines() if line.startswith("RUN ")]
    (layer,) = [run for run in runs if "-e ./atomrl" in run]
    assert "pip install --no-build-isolation --no-deps -e ./atomrl" in layer
    for dependency in dependencies:
        spec = f'"{dependency}"'
        if dependency.startswith("accelerate"):
            spec = f"--no-deps {spec}"
        assert spec in layer, dependency


@pytest.mark.parametrize(
    "recipe",
    [
        "docker/Dockerfile.release",
        "docker/Dockerfile.lumen",
        "examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile",
    ],
)
def test_atomrl_install_stops_if_pytorch_changes(recipe):
    # The layer that installs AtomRL records PyTorch's version before its first
    # pip install and fails the build if it differs after its last one.
    atomrl = Path(__file__).resolve().parents[2]
    text = (atomrl / recipe).read_text().replace("\\\n", " ")
    runs = [line for line in text.splitlines() if line.startswith("RUN ")]
    (layer,) = [run for run in runs if "-e ./atomrl" in run]
    version = "\"$(python -c 'import torch; print(torch.__version__)')\""
    before, after = f"torch_before={version};", f"torch_after={version};"
    compare = 'if [ "${torch_before}" != "${torch_after}" ]; then'
    assert layer.startswith("RUN set -eux;"), recipe
    assert layer.index(before) < layer.index("pip install"), recipe
    assert layer.rindex("pip install") < layer.index(after), recipe
    tail = layer[layer.index(after) :]
    assert compare in tail and "exit 1;" in tail.split(compare, 1)[1], recipe


def test_every_documented_aiter_install_keeps_the_base_triton():
    # The shell steps in the docs, the fallback install included.
    atomrl = Path(__file__).resolve().parents[2]
    export = "export AITER_USE_SYSTEM_TRITON=1"
    found = []
    for path in sorted(atomrl.rglob("*.md")):
        for line in path.read_text().splitlines():
            if not line.startswith('cd "$AITER_DIR"'):
                continue
            found.append(path.relative_to(atomrl).as_posix())
            assert export in line, path
            for install in ("setup.py develop", "pip install -e ."):
                if install in line:
                    assert line.index(export) < line.index(install), path
    assert {
        "examples/docs/02-dependencies.md",
        "examples/docs/02-dependencies_cn.md",
    } <= set(found)
