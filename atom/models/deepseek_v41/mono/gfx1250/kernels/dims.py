# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""Rank-local indexer geometry, independent of the EP group size."""
HID, Q_RANK = 5120, 1280
INDEX_HEADS, INDEX_DIM = 32, 128
CTAS, THREADS, WAVES = 256, 256, 8
