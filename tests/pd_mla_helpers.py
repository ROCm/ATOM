# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""What both halves of the MLA landing / staging tests share: the MLA page
geometry, the transfer plan of a DCP token run, and a consumer whose landing
scatter is a memmove (tests/test_pd_mla_{landing,staging}.py on the CPU
runner, tests/compile_only/test_pd_mla_{landing,staging}.py beside the
Mooncake connector, tests/gpu/test_pd_mla_{landing,staging}.py beside the
scatter / gather kernels)."""

import ctypes
from types import SimpleNamespace

import msgpack
import numpy as np
import torch

from atom.kv_transfer.disaggregation.landing_scatter import segment_table_capacity
from atom.kv_transfer.disaggregation.mooncake.landing import (
    MSG_LANDING_CREDIT,
    LandingReceiver,
)
from atom.kv_transfer.disaggregation.transfer_plan import (
    RegionLayout,
    TransferTopology,
    build_transfer_plan,
)

BLOCK_SIZE = 16
TOKEN_BYTES = 576
PAGE_BYTES = BLOCK_SIZE * TOKEN_BYTES


def _expand(starts, lengths):
    if len(starts) == 0:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.arange(s, s + n) for s, n in zip(starts, lengths)])


def _token_plan(src_ids, dst_ids, *, dcp_size, dcp_rank, interleave=1, token_bytes=4):
    page_bytes = BLOCK_SIZE * token_bytes
    return build_transfer_plan(
        TransferTopology(
            target_dcp=dcp_size, target_dcp_rank=dcp_rank, interleave=interleave
        ),
        [RegionLayout(0, 0, 0, page_bytes, page_bytes)],
        src_ids,
        dst_ids,
        BLOCK_SIZE,
    )


class _Dest:
    """Consumer MLA regions plus a CPU receiver whose scatter is a memmove."""

    def __init__(
        self,
        num_regions=2,
        num_blocks=48,
        pool_slots=8,
        slot_rows=64,
    ):
        gen = torch.Generator().manual_seed(11)
        self.regions = [
            torch.randint(0, 256, (num_blocks, PAGE_BYTES), generator=gen).to(
                torch.uint8
            )
            for _ in range(num_regions)
        ]
        self.sent = []
        self.finished = []
        self.recv = LandingReceiver(
            device=None,
            pool_slots=pool_slots,
            slot_bytes=slot_rows * TOKEN_BYTES,
            units_per_page=BLOCK_SIZE,
            consumer_key="consumer:1",
            region_bases=[t.data_ptr() for t in self.regions],
            region_block_bytes=[PAGE_BYTES] * num_regions,
            region_indices=list(range(num_regions)),
            send=lambda addr, parts: self.sent.append((addr, parts)),
            finish=lambda req, failed, started_writes: self.finished.append(
                (req, failed)
            ),
            table_segments=segment_table_capacity(pool_slots * 64),
        )
        pool = self.recv.pool

        def copy(src, dst, nbytes, _events):
            # The GPU kernel reads any offset: one outside the pool is a fault.
            assert ((src >= 0) & (src <= pool.numel() - nbytes)).all()
            for s, d, n in zip(src, dst, nbytes):
                ctypes.memmove(
                    self.recv._dst_origin + int(d), pool.data_ptr() + int(s), int(n)
                )

        self.recv._copy_segments = copy

    def credits(self):
        out = []
        for addr, (kind, payload) in self.sent:
            assert kind == MSG_LANDING_CREDIT
            out.append((addr, msgpack.loads(payload)["slots"]))
        self.sent.clear()
        return out

    def pump(self):
        self.recv._process(self.recv._drain(block=False))


def _ready(req, slot, seq, items, pp=0, nonce=5):
    return {
        "request_id": req,
        "write_nonce": nonce,
        "pp_rank": pp,
        "seq": seq,
        "slot": slot,
        "items": items,
    }


def _land(dest, slot, region, row_start, rows):
    """Put ``rows`` (uint8 [n, 576]) into a landing slot as the NIC would."""
    dest.recv.pool[slot, : rows.numel()].copy_(rows.reshape(-1))
    return [[region, row_start, rows.shape[0], 0]]


def _config(transfer, dcp=4, kv_lora_rank=512, block_size=1, **hf):
    return SimpleNamespace(
        kv_transfer_config=transfer,
        decode_context_parallel_size=dcp,
        kv_cache_block_size=block_size,
        hf_config=SimpleNamespace(kv_lora_rank=kv_lora_rank, **hf),
    )


# A block_size=1 rank: 32 slots of 8 MiB, and a scatter table with one
# segment per 512-byte page plus 64 splits per slot, 24 bytes each.
LANDING_RESERVE = (256 << 20) + 24 * segment_table_capacity(32 * (16384 + 64))
