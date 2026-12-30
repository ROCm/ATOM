#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Idempotently prepare the pinned policy, official DSpark draft, and 4K-filtered data.
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the model/data root}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/prepare_data.py" "$DATA_ROOT"
