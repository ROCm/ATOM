#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Build the AtomRL release image from release/versions.env.
#
#   bash atomrl/release/build_image.sh                    # full image, incl. example 7
#   WITH_MEGATRON=0 bash atomrl/release/build_image.sh    # skip Megatron/Apex/TE
#
# Run from the ATOM repository root. Expect 60-90 min for the full build; the long
# pole is TransformerEngine's AOTriton step.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
# shellcheck disable=SC1091
source "$HERE/versions.env"

TAG=${TAG:-atomrl:release-$(date +%Y%m%d)}
ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
WITH_MEGATRON=${WITH_MEGATRON:-1}

echo "==> building $TAG"
echo "    base        $BASE_IMAGE"
echo "    arch        $ARCH"
echo "    aiter       $AITER_SHA (official ROCm)"
echo "    mori        $MORI_PACKAGE_VERSION (official ROCm package)"
echo "    ATOM/AtomRL current checkout"
echo "    Lumen       in-tree atomrl/atomrl/lumen"
echo "    megatron    $MEGATRON_CORE_VERSION (WITH_MEGATRON=$WITH_MEGATRON)"
echo "    flash_attn  $FLASH_ATTN_REF (source build)"

cd "$REPO_ROOT"
# A `git archive` export has no .git: pass its commit in ATOM_COMMIT. A
# checkout names its own commit, and a different ATOM_COMMIT stops the build.
if [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ]; then
  checkout_commit=$(git rev-parse HEAD)
  git diff --quiet HEAD || checkout_commit="$checkout_commit-dirty"
  if [ -n "${ATOM_COMMIT:-}" ] && [ "$ATOM_COMMIT" != "$checkout_commit" ]; then
    echo "ATOM_COMMIT=$ATOM_COMMIT, but the checkout is $checkout_commit;" \
      "unset ATOM_COMMIT to build from the checkout" >&2
    exit 1
  fi
  ATOM_COMMIT=$checkout_commit
else
  ATOM_COMMIT=${ATOM_COMMIT:-unknown}
fi
echo "    commit      $ATOM_COMMIT"
docker build -f atomrl/docker/Dockerfile.release -t "$TAG" \
  --build-arg ATOM_COMMIT="$ATOM_COMMIT" \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg PYTORCH_ROCM_ARCH="$ARCH" \
  --build-arg AITER_REPO="$AITER_REPO" \
  --build-arg AITER_SHA="$AITER_SHA" \
  --build-arg APEX_SHA="$APEX_SHA" \
  --build-arg TE_SHA="$TE_SHA" \
  --build-arg FLASH_ATTN_REF="$FLASH_ATTN_REF" \
  --build-arg MEGATRON_CORE_VERSION="$MEGATRON_CORE_VERSION" \
  --build-arg WITH_MEGATRON="$WITH_MEGATRON" \
  .

echo
echo "==> built $TAG"
echo "    Next, bake the aiter JIT kernels (needs GPUs, ~25 min once):"
echo "      TAG=$TAG bash atomrl/release/precompile_kernels.sh"
