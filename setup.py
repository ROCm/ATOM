from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.editable_wheel import editable_wheel as _editable_wheel

_ATOMESH_BUILT = False


def get_build_env(name: str):
    """Read build-time envs without importing the atom package."""
    envs_path = Path(__file__).resolve().parent / "atom" / "utils" / "envs.py"
    return runpy.run_path(str(envs_path))["environment_variables"][name]()


def build_atomesh() -> None:
    global _ATOMESH_BUILT

    if not get_build_env("ATOM_MESH_BUILD"):
        return
    if _ATOMESH_BUILT:
        return

    root = Path(__file__).resolve().parent
    mesh_dir = root / "atom" / "mesh"
    command = ["cargo", "build", "--release"]
    features = get_build_env("ATOM_MESH_FEATURES")
    if features:
        command.extend(["--features", features])
    print(f"Building atomesh from {mesh_dir}...", flush=True)
    subprocess.run(
        command,
        cwd=mesh_dir,
        check=True,
        text=True,
    )
    _ATOMESH_BUILT = True


class install_atomesh(_build_py):
    def run(self) -> None:
        build_atomesh()
        super().run()


class editable_install_atomesh(_editable_wheel):
    def run(self) -> None:
        build_atomesh()
        super().run()


setup(
    use_scm_version=True,
    ext_modules=(
        [
            Extension(
                "atom.distributed._shm_dp_sync",
                sources=["atom/distributed/_shm_dp_sync.c"],
                extra_compile_args=["-O3", "-fno-strict-aliasing"],
                optional=True,
            ),
        ]
        if sys.platform == "linux"
        else []
    ),
    cmdclass={
        "build_py": install_atomesh,
        "editable_wheel": editable_install_atomesh,
    },
)
