# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 model fixtures of `tests/models/deepseek_v41/conftest.py` the GPU
suite's V4.1 attention tests take: one definition, shared by both suites."""

from tests.models.deepseek_v41.conftest import single_rank, small_config

__all__ = ["single_rank", "small_config"]
