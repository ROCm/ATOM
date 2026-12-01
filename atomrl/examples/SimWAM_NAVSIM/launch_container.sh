#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Start the AtomRL release image with this ATOM checkout mounted over the copy inside and
# $WORK (SimWAM, weights, NAVSIM data, runs) mounted at the same path.
# Usage (host): WORK=/path/to/work [CUDA_VISIBLE_DEVICES=4,5,6,7] bash launch_container.sh
set -euo pipefail
: "${WORK:?set WORK to the directory holding SimWAM, its weights and the NAVSIM data}"
ATOM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
NAME=${CONTAINER_NAME:-simwam-navsim}
IMAGE=${IMAGE:-rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119}
GPU_ENV=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU_ENV=(-e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" -e "HIP_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi

docker run -d --init --name "$NAME" \
  --network host --ipc host --shm-size 256g \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$ATOM_ROOT:/opt/atomrl/ATOM" \
  -v "$WORK:$WORK" -e WORK="$WORK" -e HF_HOME="$WORK/hf_home" \
  "${GPU_ENV[@]}" -w "$WORK" \
  --entrypoint "" "$IMAGE" sleep infinity
docker inspect -f 'started {{.Name}} image={{.Config.Image}}' "$NAME"
