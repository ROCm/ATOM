#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Qwen3-30B-A3B DAPO 4k smoke on slime with AtomRL actor, ATOM rollout, and
# ATOM weight sync; see ../megatron_dapo_atom_smoke.sh for the recipe.
#
# Usage: DATA_ROOT=/data bash examples/plugin/slime/run.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRAMEWORK=slime exec bash "${HERE}/megatron_dapo_atom_smoke.sh"
