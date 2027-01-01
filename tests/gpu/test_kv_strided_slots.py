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


def _codec(kv):
    layers = {i: SimpleNamespace(k_cache=v, extra_planes=()) for i, v in enumerate(kv)}
    return DenseKVByteCodec(layers, num_blocks=BLOCKS)


@pytest.mark.parametrize("chunks", [1, 2])
def test_padded_slots_hold_what_a_tight_run_holds(chunks):
    torch.manual_seed(chunks)
    kv = [torch.randint(256, (BLOCKS, n), dtype=torch.uint8).cuda() for n in SEGMENTS]
    codec, stream = _codec(kv), torch.cuda.Stream()
    used = torch.randperm(BLOCKS)[: chunks * PER_CHUNK]
    groups = [used.view(chunks, PER_CHUNK).tolist()]
    owner = codec.prepare_block_id_groups(groups, device=codec.device, stream=stream)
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

    back = [torch.full_like(v, 7) for v in kv]
    codec = _codec(back)
    owner = codec.prepare_block_id_groups(groups, device=codec.device, stream=stream)
    stream.wait_stream(torch.cuda.current_stream())  # the fill of `back`
    codec.chunk_major_strided_buffer_to_gpu_prepared(run, owner, 0, **how)
    stream.synchronize()
    for got, source in zip(back, kv):
        want = torch.full_like(source, 7)  # all other blocks are left alone
        want[used] = source[used]
        assert torch.equal(got, want)
