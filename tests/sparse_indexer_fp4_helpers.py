# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What `test_sparse_indexer_fp4` and `gpu.test_sparse_indexer_fp4` both hold
the FP4 indexer's planes to."""


def expect_scale_row(rows, block):
    """The e8m0 row swizzle, written out so tests don't ask the code under test."""
    return (rows % 16) * (block // 16) + rows // 16
