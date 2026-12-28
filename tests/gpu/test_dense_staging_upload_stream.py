# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_STORE_SAVE_SIDE_STREAM`: the tables of a chunk-major transfer do not hold
the stream its kernels run on: a load prepared while passes are queued there returns
before they are done, and another thread launches on that stream meanwhile."""

import threading
import time

import torch

from atom.kv_transfer.offload.dense import triton_kv_staging as staging

BLOCK, BLOCKS, SEGMENTS = 65536, 2048, 2  # 256 MiB: a table of 2 MB


def _work(a, n):
    """`n` matrix products on the current stream, a few hundred ms of the GPU."""
    for _ in range(n):
        a = (a @ a).clamp_(-1, 1)
    return a


def test_a_load_does_not_hold_the_launches_of_another_thread(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_SAVE_SIDE_STREAM", "1")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    pools = [
        torch.zeros(BLOCKS * BLOCK, dtype=torch.uint8, device=device)
        for _ in range(SEGMENTS)
    ]
    gen = torch.Generator(device=device).manual_seed(3)
    counts = [2] * (BLOCKS // 2)
    order = torch.randperm(BLOCKS).tolist()
    source = torch.randint(
        0,
        256,
        (BLOCKS * BLOCK * SEGMENTS,),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    a = torch.randn(8192, 8192, device=device, generator=gen)
    main = torch.cuda.current_stream(device)

    def load():
        torch.cuda.set_device(device)
        with torch.cuda.stream(main):
            t = time.perf_counter()
            prepared = staging.prepare_chunk_major_groups(
                pools, [BLOCK] * SEGMENTS, [(counts, order)], device
            )
            took.append(time.perf_counter() - t)
            queued.append(not done.query())
            staging.fused_unpack_chunk_major_prepared(prepared, 0, source)
            fence = torch.cuda.Event()
            fence.record(main)
            fence.synchronize()

    _work(a, 2)  # compiled and warm
    for rounds in range(2):
        took, queued, launch = [], [], []
        done = torch.cuda.Event()
        t0 = time.perf_counter()
        b = _work(a, 120)
        done.record(main)
        thread = threading.Thread(target=load)
        thread.start()
        while not done.query():
            t = time.perf_counter()
            b.add_(0.0)
            launch.append(time.perf_counter() - t)
            time.sleep(0.0005)
        busy = time.perf_counter() - t0
        thread.join()
        print(
            f"GPU busy {1e3 * busy:.0f} ms; the load's tables took {1e3 * took[0]:.1f} ms, "
            f"the longest launch beside it {1e3 * max(launch):.1f} ms of {len(launch)}"
        )
    assert queued[0], "the tables waited for the work queued before them"
    assert took[0] < 0.3 * busy and max(launch) < 0.3 * busy
    # The bytes: chunk c holds its two blocks of segment 0, then of segment 1.
    want = source.view(BLOCKS // 2, SEGMENTS, 2, BLOCK)
    ids = torch.tensor(order, device=device).view(-1, 2)
    for s, pool in enumerate(pools):
        assert torch.equal(pool.view(BLOCKS, BLOCK)[ids], want[:, s])
