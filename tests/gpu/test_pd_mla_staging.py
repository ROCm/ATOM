# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Staged MLA sends through the Mooncake connector gather on the GPU and write
exactly the per-token bytes.

The producer's per-token path (one RDMA descriptor per 576-byte MLA token) is
the reference; the staged path gathers a DCP rank's tokens on the GPU into
destination page order. This half also holds the producer stand-ins both
halves use. The staged sends on CPU tensors with a memmove stand-in for the
NIC are tests/compile_only/test_pd_mla_staging.py; the plan alone is
tests/test_pd_mla_staging.py.
"""

import ctypes
import threading

import pytest
import torch
from pd_mla_helpers import BLOCK_SIZE, PAGE_BYTES, TOKEN_BYTES

from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
from atom.kv_transfer.disaggregation.types import MLA_KV_ROLE

# ---------------------------------------------------------------------------
# connector: old vs new destination bytes
# ---------------------------------------------------------------------------


class _Nic:
    """RDMA stand-in: memmove every descriptor and count them."""

    def __init__(self):
        self.descriptors = 0
        self.labels = []
        self.dst_spans = []

    def write(
        self, _target, src, dst, sizes, _req, label, *, engine=None, deadline=None
    ):
        assert len(src) == len(dst) == len(sizes)
        for s, d, n in zip(src, dst, sizes):
            ctypes.memmove(d, s, n)
            self.dst_spans.append((d, n))
        self.descriptors += len(src)
        self.labels.append(label)
        return True


class _Stream:
    def __init__(self):
        self.waited = []
        self.synchronized = 0

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        self.synchronized += 1


def _source_regions(num_regions, num_blocks):
    """MLA regions whose every token is distinct: (region, block, token) tag."""
    gen = torch.Generator().manual_seed(num_regions * 1000 + num_blocks)
    regions = []
    for r in range(num_regions):
        t = torch.randint(0, 256, (num_blocks, PAGE_BYTES), generator=gen).to(
            torch.uint8
        )
        tag = t.view(num_blocks * BLOCK_SIZE, TOKEN_BYTES)[:, :4].view(torch.int32)
        tag[:, 0] = torch.arange(num_blocks * BLOCK_SIZE, dtype=torch.int32) + (r << 20)
        regions.append(t)
    return regions


def _producer(mc, regions, *, pool_size=0, slot_pages=0):
    conn = object.__new__(mc.MooncakeConnector)
    conn.tp_size = conn.dcp_size = 1
    conn.block_size = BLOCK_SIZE
    conn.kv_caches_base_addr = [t.data_ptr() for t in regions]
    conn._per_block_bytes_list = [PAGE_BYTES] * len(regions)
    conn._block_region_roles = [MLA_KV_ROLE] * len(regions)
    conn._block_region_consumer_indices = None
    conn._block_unit_specs = None
    conn._block_head_major_runs = ()
    conn._unit_layout = None
    conn._consumer_region_map = lambda *_a, **_k: list(range(len(regions)))
    conn._prepare_sharded_index = None
    conn._gather_sharded_index = None
    conn._index_staging_chunk_pages = 0
    conn._nic = _Nic()
    conn._rdma_write = conn._nic.write
    if pool_size:
        conn._kv_staging = torch.empty(
            (pool_size, slot_pages * PAGE_BYTES), dtype=torch.uint8
        )
        conn._kv_staging_slots = mc.SlotPool(pool_size)
        conn._stream = _Stream()
        conn._send_worker_stream = lambda: conn._stream
        conn._kv_source_views = {
            i: t.view(-1, TOKEN_BYTES) for i, t in enumerate(regions)
        }
    return conn


def _request(num_regions, dcp_size, dcp_rank, interleave, dst_bufs):
    return {
        "consumer_base_addrs": [t.data_ptr() for t in dst_bufs],
        "consumer_num_layers": num_regions,
        "consumer_region_roles": [MLA_KV_ROLE] * num_regions,
        "consumer_block_bpb": [PAGE_BYTES] * num_regions,
        "consumer_dcp_size": dcp_size,
        "consumer_dcp_rank": dcp_rank,
        "consumer_dcp_interleave": interleave,
    }


def _run(mc, conn, request, src_ids, dst_ids, event):
    return mc.MooncakeConnector._execute_block_transfer(
        conn, request, "consumer:1", list(src_ids), list(dst_ids), "req", event
    )


class _DeviceNic:
    """RDMA stand-in for device memory: resolve addresses to tensor bytes."""

    def __init__(self, tensors):
        self.spans = [(t.data_ptr(), t.view(torch.uint8).view(-1)) for t in tensors]
        self.labels = []

    def _at(self, addr, n):
        for base, flat in self.spans:
            if base <= addr and addr + n <= base + flat.numel():
                return flat[addr - base : addr - base + n]
        raise AssertionError(f"address {addr:#x}+{n} outside every buffer")

    def write(
        self, _target, src, dst, sizes, _req, label, *, engine=None, deadline=None
    ):
        for s, d, n in zip(src, dst, sizes):
            self._at(d, n).copy_(self._at(s, n))
        # Synchronous like the real write: the caller reuses the staging
        # slot as soon as this returns, from another stream.
        torch.cuda.current_stream().synchronize()
        self.labels.append(label)
        return True


@pytest.mark.parametrize("dcp_rank", [0, 3])
def test_staged_mla_gathers_on_the_gpu(dcp_rank):
    device = torch.device("cuda", torch.cuda.current_device())
    num_regions, src_blocks, dcp_size = 2, 24, 4
    regions = [t.to(device) for t in _source_regions(num_regions, src_blocks)]
    src_ids = list(range(src_blocks - 1, 0, -2))  # 12 blocks, reversed
    dst_ids = [5, 6, 1]
    dst_old = [torch.zeros(8, PAGE_BYTES, dtype=torch.uint8, device=device)]
    dst_old.append(torch.zeros_like(dst_old[0]))
    dst_new = [torch.zeros_like(t) for t in dst_old]
    old = _producer(mc, regions)
    new = _producer(mc, regions, pool_size=1, slot_pages=2)
    new._kv_staging = new._kv_staging.to(device)
    new._cuda_device = device.index
    new._send_worker_streams = threading.local()
    del new._send_worker_stream  # the real per-worker stream
    old._rdma_write = _DeviceNic(regions + dst_old).write
    nic = _DeviceNic(regions + dst_new + [new._kv_staging])
    new._rdma_write = nic.write
    event = torch.cuda.Event()
    event.record()
    for conn, dst in ((old, dst_old), (new, dst_new)):
        assert _run(
            mc,
            conn,
            _request(num_regions, dcp_size, dcp_rank, 1, dst),
            src_ids,
            dst_ids,
            event,
        )
    torch.cuda.synchronize()
    assert set(nic.labels) == {"staged-kv"}
    for a, b in zip(dst_old, dst_new):
        assert torch.equal(a, b)
        assert a.any()
