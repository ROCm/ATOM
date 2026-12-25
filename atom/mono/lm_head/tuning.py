# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Measured K splits for gfx950 heads with row-major bf16 weights.

The shard dimensions are part of every build key. Models with the same
shard share a reduction order across ranks, token counts and request slots.
"""

# (vocabulary rows per rank, hidden width) -> waves per row group
_K_SPLITS = {(16160, 5120): 2}


def k_split(vocab_shard_size: int, hidden: int) -> int:
    """Use one wave until a split has been measured for this shard."""
    return _K_SPLITS.get((vocab_shard_size, hidden), 1)
