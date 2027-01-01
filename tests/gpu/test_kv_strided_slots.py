# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The dense codec fills and drains padded Store slots in place."""

from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

BLOCKS, PER_CHUNK, PAGE = 512, 4, 4096
# Three layers of a block of 64 tokens: FP8 keys and values, FP4 index keys, their scales.
SEGMENTS = [bytes_ for _ in range(3) for bytes_ in (36864, 4096, 256)]
CHUNK = PER_CHUNK * sum(SEGMENTS)
STRIDE = -(-CHUNK // PAGE) * PAGE


def _codec(values):
    caches = {
        i: SimpleNamespace(k_cache=v, extra_planes=()) for i, v in enumerate(values)
    }
    return DenseKVByteCodec(caches, num_blocks=BLOCKS)


@pytest.mark.parametrize("chunks", [1, 2])
def test_padded_slots_hold_what_a_tight_run_holds(chunks):
    kv = [
        torch.randint(0, 256, (BLOCKS, n), dtype=torch.uint8, device="cuda")
        for n in SEGMENTS
    ]
    codec, stream = _codec(kv), torch.cuda.Stream()
    order = torch.randperm(BLOCKS)
    ids = order[: chunks * PER_CHUNK].view(chunks, PER_CHUNK).tolist()
    owner = codec.prepare_block_id_groups([ids], device=codec.device, stream=stream)
    tight = torch.empty(chunks * CHUNK, dtype=torch.uint8, device="cuda")
    slots = torch.full((chunks * STRIDE,), 171, dtype=torch.uint8, device="cuda")
    run = slots[: (chunks - 1) * STRIDE + CHUNK]  # as the pool's strided view ends
    how = {"stream": stream, "items_per_chunk": PER_CHUNK, "chunk_stride_bytes": STRIDE}
    stream.wait_stream(torch.cuda.current_stream())  # the fills above
    codec.gpu_to_chunk_major_device_buffer_prepared(tight, owner, 0, stream=stream)
    codec.gpu_to_chunk_major_strided_buffer_prepared(run, owner, 0, **how)
    stream.synchronize()
    rows = slots.view(chunks, STRIDE)
    assert torch.equal(rows[:, :CHUNK], tight.view(chunks, CHUNK))
    assert bool((rows[:, CHUNK:] == 171).all())  # the padding is not written
    other = [torch.full_like(v, 7) for v in kv]
    back = _codec(other)
    owner = back.prepare_block_id_groups([ids], device=back.device, stream=stream)
    stream.wait_stream(torch.cuda.current_stream())  # the fill of `other`
    back.chunk_major_strided_buffer_to_gpu_prepared(run, owner, 0, **how)
    stream.synchronize()
    used = torch.zeros(BLOCKS, dtype=torch.bool, device="cuda")
    used[order[: chunks * PER_CHUNK].to("cuda")] = True
    for got, source in zip(other, kv):
        assert torch.equal(got[used], source[used]) and bool((got[~used] == 7).all())
