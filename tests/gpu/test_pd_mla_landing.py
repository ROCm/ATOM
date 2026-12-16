# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MLA landing's GPU scatter kernel writes exactly the landed rows, across
allocations and slot reuse. The landing through the Mooncake connector on CPU
tensors is tests/compile_only/test_pd_mla_landing.py; the planning, the
producer credits and the receiver alone are tests/test_pd_mla_landing.py.
"""

import numpy as np
import torch
from pd_mla_helpers import BLOCK_SIZE, PAGE_BYTES, TOKEN_BYTES

# ---------------------------------------------------------------------------
# GPU scatter kernel
# ---------------------------------------------------------------------------


def test_gpu_scatter_matches_rows_across_allocations_and_slot_reuse():
    from atom.kv_transfer.disaggregation import landing_scatter as ls

    dev = torch.device("cuda", 0)
    arena = torch.zeros((3, 64 * PAGE_BYTES), dtype=torch.uint8, device=dev)
    extra = torch.zeros(64 * PAGE_BYTES, dtype=torch.uint8, device=dev)
    regions = [arena[0], arena[1], arena[2], extra]
    bases = np.array([r.data_ptr() for r in regions], dtype=np.int64)
    origin = int(bases.min())
    landing = torch.zeros((2, 1 << 20), dtype=torch.uint8, device=dev)
    table = torch.zeros((3, 4096), dtype=torch.int64, device=dev)
    host = np.zeros((3, 4096), dtype=np.int64)
    rng = np.random.default_rng(1)
    dst_blocks = rng.permutation(64)[:10]
    rows_per_region = 150  # partial last page
    for rep in range(6):  # slot reuse with no torch read in between
        slot = rep % 2
        src_rows = torch.randint(
            0, 256, (4, rows_per_region, TOKEN_BYTES), dtype=torch.uint8, device=dev
        )
        landing[slot, : src_rows.numel()].copy_(src_rows.reshape(-1))
        region = np.arange(4)
        src, dst, nbytes = ls.landing_segments(
            np.zeros(4, dtype=np.int64),
            np.full(4, rows_per_region),
            slot * (1 << 20) + region * rows_per_region * TOKEN_BYTES,
            bases[region],
            np.full(4, PAGE_BYTES),
            dst_blocks,
            BLOCK_SIZE,
            origin,
        )
        n = ls.segment_table(src, dst, nbytes, host)
        table[:, :n].copy_(torch.from_numpy(host[:, :n]))
        ls.scatter_segments(landing, ls.DevicePointer(origin, dev), table, n)
        torch.cuda.synchronize()
        j = np.arange(rows_per_region)
        tokens = torch.as_tensor(
            dst_blocks[j // BLOCK_SIZE] * BLOCK_SIZE + j % BLOCK_SIZE, device=dev
        )
        for r in range(4):
            got = regions[r].view(-1, TOKEN_BYTES)[tokens]
            assert torch.equal(got, src_rows[r]), (rep, r)
