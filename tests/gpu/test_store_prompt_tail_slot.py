# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A prompt tail's object (``ATOM_STORE_PROMPT_TAIL``) through the dense codec: the
tail's 1-3 blocks packed as a chunk of that many blocks at the start of one Store
slot, the way the worker copies it in place, and unpacked into other blocks byte
for byte, every other block and the slot's rest left alone."""

from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

BLOCKS, PER_CHUNK, PAGE = 512, 4, 4096
# Three layers of a block of 64 tokens: FP8 keys and values, FP4 index keys, their scales.
SEGMENTS = [bytes_ for _ in range(3) for bytes_ in (36864, 4096, 256)]
BLOCK_BYTES = sum(SEGMENTS)
SLOT = -(-PER_CHUNK * BLOCK_BYTES // PAGE) * PAGE


def _codec(values):
    caches = {
        i: SimpleNamespace(k_cache=v, extra_planes=()) for i, v in enumerate(values)
    }
    return DenseKVByteCodec(caches, num_blocks=BLOCKS)


@pytest.fixture
def kv():
    g = torch.Generator("cuda").manual_seed(5)
    return [
        torch.randint(
            0, 256, (BLOCKS, n), dtype=torch.uint8, device="cuda", generator=g
        )
        for n in SEGMENTS
    ]


@pytest.mark.parametrize("tail_blocks", [1, 2, 3])
def test_a_tail_slot_round_trips_its_own_blocks(kv, tail_blocks):
    codec, stream = _codec(kv), torch.cuda.Stream()
    ids = [[17 + 5 * b for b in range(tail_blocks)]]
    owner = codec.prepare_block_id_groups([ids], device=codec.device, stream=stream)
    slot = torch.full((SLOT,), 171, dtype=torch.uint8, device="cuda")
    codec.gpu_to_chunk_major_device_buffer_prepared(slot, owner, 0, stream=stream)
    stream.synchronize()
    size = tail_blocks * BLOCK_BYTES
    want = torch.cat([kv[s][ids[0]].flatten() for s in range(len(SEGMENTS))])
    assert torch.equal(slot[:size], want)
    assert bool((slot[size:] == 171).all())

    other = [torch.full_like(v, 7) for v in kv]
    back = _codec(other)
    dest = [[300 + b for b in range(tail_blocks)]]
    owner = back.prepare_block_id_groups([dest], device=back.device, stream=stream)
    back.chunk_major_device_buffer_to_gpu_prepared(slot, owner, 0, stream=stream)
    stream.synchronize()
    used = torch.zeros(BLOCKS, dtype=torch.bool, device="cuda")
    used[dest[0]] = True
    for got, source in zip(other, kv):
        assert torch.equal(got[dest[0]], source[ids[0]])
        assert bool((got[~used] == 7).all())
