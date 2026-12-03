#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

set -euo pipefail
EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_PATH:?Set MODEL_PATH to the Kimi K3.1 Pro model directory}"
export ATOMRL_TEACHER_ACTOR_PREFIX="${ATOMRL_TEACHER_ACTOR_PREFIX:-kimi-k3-1-pro-sddd-teacher}"
exec bash "${EXAMPLE_DIR}/../Kimi_K3_SDDD_MI350_ATOM/run_multinode_rank.sh" "$EXAMPLE_DIR"
