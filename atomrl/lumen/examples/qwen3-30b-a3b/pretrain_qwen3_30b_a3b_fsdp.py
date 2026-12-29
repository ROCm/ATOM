#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3-30B-A3B Transformers + FSDP2 training entry point."""

from atomrl.lumen.models.qwen3_30b_a3b.fsdp import main

if __name__ == "__main__":
    main()
