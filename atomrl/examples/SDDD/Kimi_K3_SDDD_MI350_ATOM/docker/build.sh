#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Build the image for the Kimi K3 DSpark recipe from this checkout.
#
# Usage:
#   bash docker/build.sh
#   BASE_IMAGE=rocm/atom-dev@sha256:<digest> bash docker/build.sh
#   IMAGE_TAG=kimi_k3_dspark_atom:test bash docker/build.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-rocm/atom-dev:latest}"
# TRAIN_IMAGE is the name the launch scripts start; IMAGE_TAG overrides it for
# a one-off build.
IMAGE_TAG="${IMAGE_TAG:-${TRAIN_IMAGE:-kimi_k3_dspark_atom:latest}}"

if [[ ! -d "${REPO_ROOT}/atom" || ! -d "${REPO_ROOT}/atomrl" ]]; then
    echo "ERROR: ${REPO_ROOT} is not an ATOM checkout with atom/ and atomrl/" >&2
    exit 1
fi

cd "${REPO_ROOT}"
echo "Building ${IMAGE_TAG} on ${BASE_IMAGE}"
docker build \
    -f atomrl/examples/SDDD/Kimi_K3_SDDD_MI350_ATOM/docker/Dockerfile \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    -t "${IMAGE_TAG}" \
    .

# Every node has to run this exact image; run_multinode_rank.sh compares the
# image IDs and refuses to start when they differ. Building on each node is
# not enough, because a rolling base tag can resolve differently each time.
echo
echo "Image ID: $(docker image inspect --format '{{.Id}}' "${IMAGE_TAG}")"
echo "Base    : $(docker image inspect --format '{{index .RepoDigests 0}}' "${BASE_IMAGE}" 2>/dev/null || echo "${BASE_IMAGE}")"
echo "Copy it to the other nodes, for example:"
echo "  docker save ${IMAGE_TAG} | ssh <node> docker load"
