#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

set -euo pipefail
EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXAMPLE_DIR
export ATOMRL_TEACHER_ACTOR_PREFIX="${ATOMRL_TEACHER_ACTOR_PREFIX:-kimi-k3-1-pro-sddd-teacher}"
: "${DATA_ROOT:?Set DATA_ROOT to node-local storage holding the model}"
export TOKEN_CACHE_DIR="${TOKEN_CACHE_DIR:-${DATA_ROOT}/cache/kimi_k3_1_pro_dspark_atom}"
exec bash "${EXAMPLE_DIR}/../Kimi_K3_SDDD_MI350_ATOM/scripts/launch_multinode.sh" "$@"
