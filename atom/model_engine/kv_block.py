# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import array

# Bytes per token in `Block.token_bytes`: an `array("i")` item, int32.
TOKEN_ITEMSIZE = array.array("i").itemsize


def pack_tokens(token_ids) -> bytes:
    """`token_ids` as `Block.token_bytes` holds them: the raw int32 bytes of an
    `array("i")` slice of `Sequence.token_ids` (or such bytes already)."""
    if type(token_ids) is bytes:
        return token_ids
    # Pinned rather than accepted as any sequence: a list here would pack to
    # nothing comparable, and every hit on this block would read as a
    # collision with no error anywhere.
    assert (
        isinstance(token_ids, array.array) and token_ids.typecode == "i"
    ), f"Block tokens must be an array('i') or bytes, got {type(token_ids).__name__}"
    return token_ids.tobytes()


class Block:
    """One physical KV cache block of the compressed pool (BlockManager).

    Lives in its own module because `block_pool.py` and `block_manager.py` both
    need it and would otherwise import each other."""

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        # The tokens this block holds, kept only so a hash hit can be checked
        # against the tokens it claims to stand for: the int32 bytes of a slice
        # of `Sequence.token_ids` (`pack_tokens`), compared as
        # `block.token_bytes != tokens.tobytes()`.
        #
        # `bytes`, not the `array("i")` slice itself, because the cyclic GC
        # never tracks a bytes object. The pool hands every block
        # new tokens each time it is reused, so whatever object is stored here
        # was born after the startup `gc.freeze()`; an array is a tracked
        # object, and a turned-over pool leaves one per block (944K per rank at
        # c2048) for every gen-2 pass to walk: ~50 ms of stop-the-world each,
        # growing with uptime. Bytes cost the collector nothing.
        self.token_bytes: bytes = b""

    @property
    def token_ids(self) -> array.array:
        """A fresh `array("i")` of the held tokens, for readers that want ids.
        Off the hot paths, which compare `token_bytes` directly."""
        out = array.array("i")
        out.frombytes(self.token_bytes)
        return out

    def update(self, hash: int, token_ids: array.array | bytes):
        self.token_bytes = pack_tokens(token_ids)
        self.hash = hash

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_bytes = b""


# Name of the sub-pool sizing class backing the per-request state slots
# (GDN/Mamba recurrent state, the DeepSeek-V4 compressor ring). Owned next to
# the block/slot machinery that consumes the count, not in the sizing layer.
STATE_SLOT_CLASS = "state"
