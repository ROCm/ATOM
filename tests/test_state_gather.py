# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A KDA state shard packs to the bytes the direct path would write."""

import numpy as np
import pytest
import torch

from atom.kv_transfer.disaggregation import state_gather as gs
from atom.kv_transfer.disaggregation.state_gather import (
    copy_state_pieces,
    plan_state_shard,
)

# One conv layer: 2 rows of [q | k | v], each run `run` bytes, then an SSM
# unit and a replicated 4-byte cursor; 2 source slots each. The consumer is
# TP2, rank 1, slot 3.
_ROWS = 2


def _layout(run=4, ssm=16, cursor=4):
    conv = _ROWS * 3 * run
    shard = plan_state_shard(
        src_units=[conv, ssm, cursor],
        dst_bases=[1000, 2000, 3000],
        dst_units=[conv // 2, ssm // 2, cursor],
        tp_segments=[(run,) * (3 * _ROWS), (ssm,), None],
        tp_replicated=[False, False, True],
        slot_map=[0, 1, 2],
        tp_ratio=2,
        tp_part=1,
        dst_slot=3,
    )
    rng = np.random.default_rng(run)
    host = [rng.integers(0, 256, (2, n), dtype=np.uint8) for n in (conv, ssm, cursor)]
    # What the direct descriptors write for source slot 1, region by region.
    direct = [
        host[0][1].reshape(_ROWS, 3, run)[:, :, run // 2 :].ravel(),
        host[1][1][ssm // 2 :],
        host[2][1],
    ]
    return shard, host, direct


def test_the_shard_packs_the_direct_bytes_in_one_segment_per_region():
    shard, host, direct = _layout()
    assert shard.total == sum(d.size for d in direct)
    assert [seg[3] for seg in shard.segments] == [d.size for d in direct]
    assert [seg[2] for seg in shard.segments] == [1000 + 3 * 12, 2000 + 3 * 8, 3012]
    staging = torch.zeros(shard.total, dtype=torch.uint8)
    copy_state_pieces(staging, [torch.from_numpy(h) for h in host], 1, shard.pieces)
    assert staging.numpy().tolist() == np.concatenate(direct).tolist()


def test_gather_segments_split_long_pieces_and_copy_the_same_bytes():
    shard, host, direct = _layout()
    # One flat "address space" holding the three regions back to back.
    memory = np.concatenate([h.ravel() for h in host])
    bases = np.cumsum([0] + [h.size for h in host[:-1]])
    addrs = [int(b) + h.shape[1] for b, h in zip(bases, host)]  # slot 1
    region, src, dst, nbytes = gs.gather_segments(addrs, shard.pieces, max_bytes=4)
    assert sorted(set(region.tolist())) == [0, 1, 2]
    assert nbytes.max() == 4 and nbytes.sum() == shard.total
    got = np.zeros(shard.total, dtype=np.uint8)
    for s, d, n in zip(src, dst, nbytes):
        got[d : d + n] = memory[s : s + n]
    assert got.tolist() == np.concatenate(direct).tolist()


def test_a_cuda_gather_is_one_launch_with_the_per_copy_bytes():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("triton")
    # 8-byte runs, so rank 1's 4-byte half is int32-aligned (2-byte halves
    # are not, and keep the per-copy path); the SSM spans several segments.
    shard, host, direct = _layout(run=8, ssm=gs.GATHER_SEGMENT_BYTES * 3)
    views = [torch.from_numpy(h).cuda() for h in host]  # separate allocations
    got = torch.zeros(shard.total, dtype=torch.uint8, device="cuda")
    assert gs._gather_on_gpu(got, views, 1, shard.pieces)
    torch.cuda.synchronize()
    assert got.cpu().numpy().tolist() == np.concatenate(direct).tolist()
    # Slot 0 reuses the cached table with the slot as a kernel argument.
    tables = len(gs._GATHER_TABLES)
    want = torch.zeros(shard.total, dtype=torch.uint8)
    copy_state_pieces(want, [torch.from_numpy(h) for h in host], 0, shard.pieces)
    assert gs._gather_on_gpu(got, views, 0, shard.pieces)
    assert len(gs._GATHER_TABLES) == tables
    # A 2-byte piece cannot be addressed in int32 words.
    assert not gs._gather_on_gpu(got, views, 1, [(0, 2, 2, 0)])
    torch.cuda.synchronize()
    assert torch.equal(got.cpu(), want)
