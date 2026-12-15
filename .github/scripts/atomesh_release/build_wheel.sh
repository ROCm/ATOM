#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Builds the atomesh wheel. Runs as root inside a `python:3.12-slim-bookworm`
# container (its Python only runs maturin and this script's helpers):
#
#   /src   the ATOM checkout to build from; read-only is enough
#   /out   receives the wheel, the Cargo.lock it was built from and build.json
#   /lock  optional: the Cargo.lock to build from where the commit tracks none
#
#   ATOMESH_VERSION   the wheel's version (resolve_version.py)
#   ATOMESH_COMMIT    the commit to build, a full sha reachable in /src
#   RUST_VERSION, MATURIN_VERSION, MANYLINUX (2_34)   the pinned toolchain
#   BUILD_IMAGE       recorded in build.json; CARGO_BUILD_JOBS is cargo's own
#
# The wheel is maturin's `bin` kind: the `atomesh` executable in the scripts
# directory, no Python module and no dependency, so installing it changes no
# other package. The executable is the release build of atom/mesh the ATOM
# images run (setup.py's ATOM_MESH_BUILD hook), with the same profile and no
# target-cpu flag, less one feature: `python`, the token bridge to a
# Python-owned engine, whose pyo3 links libpython (router_features.py). So
# there is one wheel, tagged py3-none: it runs beside any Python, and
# maturin's audit holds its glibc symbols to manylinux_${MANYLINUX}.
set -euo pipefail

: "${ATOMESH_VERSION:?}" "${ATOMESH_COMMIT:?}" "${RUST_VERSION:?}" "${MATURIN_VERSION:?}"
MANYLINUX="${MANYLINUX:-2_34}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DEBIAN_FRONTEND=noninteractive

# protoc for smg-grpc-client's build script, and the well-known .proto files it
# imports: libprotobuf-dev is only a recommendation of protobuf-compiler.
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential ca-certificates curl git protobuf-compiler libprotobuf-dev >/dev/null
curl --proto '=https' --tlsv1.2 --silent --show-error --fail https://sh.rustup.rs \
  | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}" >/dev/null
# shellcheck disable=SC1091
. "${HOME}/.cargo/env"
python3 -m pip install --quiet --root-user-action=ignore "maturin==${MATURIN_VERSION}"

# A clone of our own at the commit: the mount is left as it is, and build.rs
# reads the commit and a clean tree from it. The checkout belongs to another
# user, which git refuses to read from unless told it is safe.
git config --global --add safe.directory '*'
git clone --quiet --no-checkout /src /work/ATOM
cd /work/ATOM
git checkout --quiet --detach "${ATOMESH_COMMIT}"
test "$(git rev-parse HEAD)" = "${ATOMESH_COMMIT}"
cd atom/mesh

features="$(python3 "${here}/router_features.py" Cargo.toml)"
echo "Router features: ${features:-(none)}"

lock_source=committed
if ! git ls-files --error-unmatch Cargo.lock >/dev/null 2>&1; then
  # A commit without a tracked lockfile is built from one resolution, made
  # once and mounted at /lock (alone, this script resolves its own). It is
  # published beside the wheel, which is what makes the wheel repeatable.
  # Cargo.lock is ignored in atom/mesh, so the tree stays clean.
  if [ -f /lock/Cargo.lock ]; then
    cp /lock/Cargo.lock Cargo.lock
  else
    cargo generate-lockfile
  fi
  lock_source=generated
fi

# maturin takes the wheel's name, version and metadata from a pyproject.toml
# beside Cargo.toml. It is written here and ignored through the clone's own
# exclude file, so the tree the executable reports stays clean.
if git ls-files --error-unmatch pyproject.toml >/dev/null 2>&1; then
  echo "atom/mesh/pyproject.toml is tracked: this script writes the release's own" >&2
  exit 1
fi
echo "/atom/mesh/pyproject.toml" >> "$(git rev-parse --git-dir)/info/exclude"
cat > pyproject.toml <<EOF
[build-system]
requires = ["maturin==${MATURIN_VERSION}"]
build-backend = "maturin"

[project]
name = "atomesh"
version = "${ATOMESH_VERSION}"
description = "ATOMesh, the router of ROCm/ATOM: load balancing and prefill/decode disaggregation for ATOM, vLLM and SGLang servers"
readme = "README.md"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">=3.8"

[project.urls]
Homepage = "https://github.com/ROCm/ATOM/tree/main/atom/mesh"
Source = "https://github.com/ROCm/ATOM/tree/${ATOMESH_COMMIT}/atom/mesh"
Releases = "https://github.com/ROCm/ATOM/releases"

[tool.maturin]
bindings = "bin"
EOF

# cargo runs one rustc a crate in parallel and runs out of descriptors on
# docker's default limit (os error 24).
ulimit -n 65536 2>/dev/null || true
export ATOMESH_RELEASE_VERSION="${ATOMESH_VERSION}"
maturin build --release --locked \
  --no-default-features ${features:+--features "${features}"} \
  --compatibility "manylinux_${MANYLINUX}" \
  --out /out

if [ -n "$(git status --porcelain)" ]; then
  echo "The build changed the tree it was built from:" >&2
  git status --porcelain >&2
  exit 1
fi

cp Cargo.lock "/out/atomesh-${ATOMESH_VERSION}.Cargo.lock"
LOCK_SOURCE="${lock_source}" FEATURES="${features}" python3 - <<'PY'
import hashlib
import json
import os
import subprocess
from pathlib import Path


def run(*command):
    return subprocess.check_output(command, text=True).strip()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


out = Path("/out")
version = os.environ["ATOMESH_VERSION"]
(wheel,) = out.glob(f"atomesh-{version}-*.whl")
lock = out / f"atomesh-{version}.Cargo.lock"
build = {
    "version": version,
    "commit": os.environ["ATOMESH_COMMIT"],
    "wheel": wheel.name,
    "wheel_sha256": sha256(wheel),
    "features": os.environ["FEATURES"],
    "rustc": run("rustc", "--version"),
    "cargo": run("cargo", "--version"),
    "maturin": run("maturin", "--version"),
    "protoc": run("protoc", "--version"),
    "manylinux": os.environ.get("MANYLINUX", "2_34"),
    "build_image": os.environ.get("BUILD_IMAGE", ""),
    "cargo_lock": lock.name,
    "cargo_lock_sha256": sha256(lock),
    "cargo_lock_source": os.environ["LOCK_SOURCE"],
}
(out / "build.json").write_text(json.dumps(build, indent=2) + "\n")
print(json.dumps(build, indent=2))
PY

# Hand what was written back to whoever owns the mount.
chown -R "$(stat -c '%u:%g' /out)" /out
