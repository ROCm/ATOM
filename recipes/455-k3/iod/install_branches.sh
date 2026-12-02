#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# install_branches.sh: inside a Kimi-K3 container, check out the IOD A/B code on the image's editable /app/aiter and
# /app/ATOM, then clear ATOM's compile cache. Only Python sources change, so aiter's prebuilt JIT modules stay valid;
# FlyDSL compiles the new kernels on first use.
#
#   bash install_branches.sh                       # both repos at $REF from GitHub
#   AITER_SRC=/root/.cache/aiter.bundle ATOM_SRC=/root/.cache/atom.bundle bash install_branches.sh
#
# Env: REF (default zejun/k3-455-dev-1201), AITER_REF (default zejun/k3-455-dev-1201-iod), ATOM_REF (default $REF), AITER_SRC / ATOM_SRC (a remote URL or
# a git bundle; default the GitHub repos), AITER_DIR / ATOM_DIR (default /app/aiter, /app/ATOM), FORCE=1 to check out
# over uncommitted changes to tracked files (they are lost).
# Without GitHub access in the container, bundle the branches on a host that has the clones, based on the commit the
# container already has (git -C /app/aiter rev-parse HEAD in the container), and pass the bundle as the source:
#   git -C <aiter clone> bundle create aiter.bundle <container's aiter HEAD>..<branch>   (same for ATOM)
set -euo pipefail

REF=${REF:-zejun/k3-455-dev-1201}
AITER_REF=${AITER_REF:-zejun/k3-455-dev-1201-iod}   # the IOD code; the megakernel is on $REF
ATOM_REF=${ATOM_REF:-$REF}
AITER_SRC=${AITER_SRC:-https://github.com/ROCm/aiter.git}
ATOM_SRC=${ATOM_SRC:-https://github.com/ROCm/ATOM.git}
AITER_DIR=${AITER_DIR:-/app/aiter}
ATOM_DIR=${ATOM_DIR:-/app/ATOM}

checkout() {  # checkout <repo dir> <source> <ref>
  local dir=$1 src=$2 ref=$3 old
  git -C "$dir" rev-parse --git-dir >/dev/null
  if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "$dir has uncommitted changes to tracked files; commit or stash them, or rerun with FORCE=1" >&2
    git -C "$dir" status --short --untracked-files=no >&2
    exit 1
  fi
  old=$(git -C "$dir" rev-parse --short=12 HEAD)
  git -C "$dir" fetch -q "$src" "$ref"
  git -C "$dir" checkout -q -f --detach FETCH_HEAD
  echo "$dir: $old -> $(git -C "$dir" log -1 --format='%h %s' HEAD) ($ref from $src)"
}

checkout "$AITER_DIR" "$AITER_SRC" "$AITER_REF"
checkout "$ATOM_DIR" "$ATOM_SRC" "$ATOM_REF"

# What the A/B needs from each side; a ref without it would run the old code silently.
test -f "$AITER_DIR/aiter/ops/flydsl/iod_locality.py" || {
  echo "$AITER_REF of aiter has no aiter/ops/flydsl/iod_locality.py (ROCm/aiter#8728)" >&2
  exit 1
}
grep -q -- '--sim_ep' "$AITER_DIR/op_tests/multigpu_tests/bench_mega_moe.py" || \
  echo "note: this aiter's bench_mega_moe.py has no --act / --sim_ep; bench_k3_moe_iod.sh needs them" >&2
grep -q '_place_moe_weights_iod' "$ATOM_DIR/atom/model_ops/moe.py" || {
  echo "$ATOM_REF of ATOM does not place the MoE weights (ROCm/ATOM#3144 port)" >&2
  exit 1
}

rm -rf /root/.cache/atom
echo "cleared /root/.cache/atom; the FlyDSL / Triton caches stay (new kernels compile on first use)"
