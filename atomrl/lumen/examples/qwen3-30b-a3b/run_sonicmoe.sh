#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Qwen3-30B-A3B end-to-end SonicMoE training.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOE_IMPL=sonic bash "${SCRIPT_DIR}/run_qwen3_30b_a3b_megatron.sh"
