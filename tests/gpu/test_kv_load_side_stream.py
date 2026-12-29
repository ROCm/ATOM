# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A load unpacked beside the forward (`ATOM_STORE_LOAD_SIDE_STREAM`): on a stream of
its own, once the pass that still reads its blocks is done. That pass reads what the
blocks held before, the next pass over them what the load brought, and the load does
not wait for the passes launched meanwhile."""

import time
from concurrent.futures import ThreadPoolExecutor

import torch

from atom.kv_transfer.offload.atom_lmcache_staging import fence_submitted_work
from atom.kv_transfer.offload.dense import triton_kv_staging as staging

BLOCK, BLOCKS, LOADED, ROUNDS = 8640, 4096, 256, 24


def test_a_load_beside_the_forward_waits_for_the_pass_that_reads_its_blocks():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    forward, own = torch.cuda.current_stream(device), torch.cuda.Stream(device)
    a = torch.randn(6144, 6144, device=device)
    columns = torch.arange(BLOCK, device=device)
    order = torch.randperm(BLOCKS)

    def bytes_of(value, segment, ids):
        """What round `value` puts into the blocks `ids`."""
        return ((columns + value * 7 + segment + ids[:, None]) % 251).to(torch.uint8)

    every = torch.arange(BLOCKS, device=device)
    others = order[2 * LOADED : 3 * LOADED].to(device)
    kv = [bytes_of(0, s, every).flatten() for s in range(2)]
    # As a load's slots, filled by the NIC before the unpack: chunk, segment, block.
    rounds = []
    for value in range(1, ROUNDS + 1):
        ids = order[:LOADED] if value % 2 else order[LOADED : 2 * LOADED]
        on_device = ids.to(device)
        packed = torch.stack([bytes_of(value, s, on_device) for s in range(2)], dim=1)
        packed = packed.view(LOADED // 2, 2, 2, BLOCK).transpose(1, 2).flatten()
        rounds.append((value, ids.tolist(), on_device, packed.clone()))
    waits, reads = [], []

    def one_pass(ids, products):
        """A pass on the forward's stream: work, then it reads the blocks `ids`."""
        x = a
        for _ in range(products):
            x = (x @ a).clamp_(-1, 1)
        got = [segment.view(BLOCKS, BLOCK)[ids] for segment in kv]
        done = torch.cuda.Event()
        done.record(forward)
        return got, done

    def load(ids, slots, user, later):
        torch.cuda.set_device(device)
        user.synchronize()
        with torch.cuda.stream(own):
            prepared = staging.prepare_chunk_major_groups(
                kv, [BLOCK, BLOCK], [([2] * (LOADED // 2), ids)], device
            )
            staging.fused_unpack_chunk_major_prepared(prepared, 0, slots)
        fence_submitted_work(own)
        waits.append(not later.query())

    held = {0: 0, 1: 0}  # by half of `order`: the round its blocks are from
    one_pass(every[:1], 1)[1].synchronize()  # warm
    t0 = time.perf_counter()
    # One stream for all loads, as a worker has. HIP spreads the streams over a few
    # hardware queues, and one that shares the forward's waits in it.
    with ThreadPoolExecutor(1) as loader:
        for value, ids, on_device, slots in rounds:
            before, user = one_pass(on_device, 12)
            _got, later = one_pass(others, 24)
            loader.submit(load, ids, slots, user, later).result()
            after, _ = one_pass(on_device, 1)
            reads += [(held[value % 2], on_device, before), (value, on_device, after)]
            held[value % 2] = value
    print(
        f"{ROUNDS} loads in {time.perf_counter() - t0:.1f} s, "
        f"{sum(waits)} done before the pass launched after their blocks' last user"
    )
    for value, ids, got in reads:
        for s in range(2):
            assert torch.equal(got[s], bytes_of(value, s, ids)), (value, s)
    # Behind the forward no load ends first. Beside it most do; how many depends on
    # what else the node runs.
    assert sum(waits) >= ROUNDS // 2
