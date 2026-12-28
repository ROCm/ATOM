# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A save packed beside the forward (`ATOM_STORE_SAVE_SIDE_STREAM`): on a stream of
its own, once the pass that wrote its blocks is done, it reads what that pass wrote
and does not wait for the passes launched after it."""

import time
from concurrent.futures import ThreadPoolExecutor

import torch

from atom.kv_transfer.offload.atom_lmcache_staging import fence_submitted_work
from atom.kv_transfer.offload.dense import triton_kv_staging as staging

BLOCK, BLOCKS, SAVED, ROUNDS = 8640, 4096, 256, 24


def test_a_save_beside_the_forward_reads_what_its_pass_wrote():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    kv = [
        torch.zeros(BLOCKS * BLOCK, dtype=torch.uint8, device=device) for _ in range(2)
    ]
    forward = torch.cuda.current_stream(device)
    a = torch.randn(6144, 6144, device=device)
    results, waits = [], []

    def one_pass(value, blocks, products):
        """A pass on the forward's stream: work, and its KV at the end of it."""
        x = a
        for _ in range(products):
            x = (x @ a).clamp_(-1, 1)
        rows = torch.arange(BLOCK, device=device)
        for s, segment in enumerate(kv):
            segment.view(BLOCKS, BLOCK)[blocks] = (
                (rows + value * 7 + s + blocks[:, None]) % 251
            ).to(torch.uint8)
        done = torch.cuda.Event()
        done.record(forward)
        return done

    def save(value, ids, produced, later):
        torch.cuda.set_device(device)
        out = slots[value - 1]
        produced.synchronize()
        with torch.cuda.stream(own):
            prepared = staging.prepare_chunk_major_groups(
                kv, [BLOCK, BLOCK], [([2] * (SAVED // 2), ids)], device
            )
            staging.fused_pack_chunk_major_prepared(prepared, 0, out)
        fence_submitted_work(own)
        waits.append(not later.query())
        results.append((value, ids, out))

    own = torch.cuda.Stream(device)
    # As a save's slots: memory of their own from the start, never a temporary that
    # work still queued on the forward's stream may write.
    slots = [
        torch.empty(2 * SAVED * BLOCK, dtype=torch.uint8, device=device)
        for _ in range(ROUNDS)
    ]
    order = torch.randperm(BLOCKS)
    turns = [order.roll(value * 97).to(device) for value in range(ROUNDS + 1)]
    one_pass(0, turns[0][:SAVED], 1).synchronize()  # warm
    t0 = time.perf_counter()
    # One thread and one stream for all saves, as a worker's save thread has. HIP
    # spreads the streams over a few hardware queues, and one that shares the
    # forward's waits in it.
    with ThreadPoolExecutor(1) as saver:
        for value in range(1, ROUNDS + 1):
            # The next pass writes over the last one's blocks only after its save.
            produced = one_pass(value, turns[value][:SAVED], 12)
            later = one_pass(value + 1000, turns[value][SAVED : 2 * SAVED], 24)
            ids = order.roll(value * 97)[:SAVED].tolist()  # nothing read from the GPU
            saver.submit(save, value, ids, produced, later).result()
    print(
        f"{ROUNDS} saves in {time.perf_counter() - t0:.1f} s, "
        f"{sum(waits)} done before the pass launched after theirs"
    )
    rows = torch.arange(BLOCK, device=device)
    for value, ids, out in results:
        ids = torch.tensor(ids, device=device)
        got = out.view(SAVED // 2, 2, 2, BLOCK)  # chunk, segment, block of it
        for s in range(2):
            want = ((rows + value * 7 + s + ids[:, None]) % 251).to(torch.uint8)
            assert torch.equal(got[:, s].reshape(SAVED, BLOCK), want), (value, s)
    # Behind the forward no save ends first. Beside it most do; how many depends on what
    # else the node runs.
    assert sum(waits) >= ROUNDS // 2
