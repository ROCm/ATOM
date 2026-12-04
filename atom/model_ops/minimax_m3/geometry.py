# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's sparse block size, in a module that imports nothing: the startup
checks of `Config` (which must not import aiter) and the page layouts read it
beside the kernels that own it."""

# One sparse block == one KV page == one MXFP4 page of tokens.
SPARSE_BLOCK_SIZE = 128


def split_index_slots(slot_mapping, splits: int, rank: int):
    """Where each token's index key goes in a rank's split index cache.

    ``slot_mapping`` is the KV slot ``p * 128 + t`` (-1 for a pad row). Split
    ``splits`` ways (`index_cache_splits`), rank ``rank`` keeps page ``p`` only
    when ``p % splits == rank``, at row ``p // splits``: its tokens move to that
    row and every other token, like a pad row, is -1 and not written. Tensor
    methods only, so this module still imports nothing.
    """
    page = slot_mapping.div(SPARSE_BLOCK_SIZE, rounding_mode="floor")
    local = slot_mapping + (page // splits - page) * SPARSE_BLOCK_SIZE
    owned = (slot_mapping >= 0) & (page % splits == rank)
    return local.masked_fill(~owned, -1)
