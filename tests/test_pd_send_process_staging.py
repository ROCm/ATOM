# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""O1's send process (`ATOM_PD_SEND_PROCESS`) sends whole blocks, as a TP1 or
DEP decode takes them, straight from the KV pool it registered (#115), or from
its staging slots like head cuts when it could not register the pool (#110)."""

import logging
import sys
import threading
from unittest.mock import patch

import pytest
import torch
from test_mha_landing import (  # noqa: F401 - autouse CPU stream and gather
    LAST,
    STAGES,
    Harness,
    byte_view,
    host_gather,
    host_streams,
    mc,
)
from test_page_unit_layout import LAYERS, MTP, stage_pages

from atom.kv_transfer.disaggregation.mooncake import send_process

SRC, DST = [3, 1, 2], [2, 0, 3]
# Built over the connector module the harness was imported with (under a stub
# AITER, then dropped from sys.modules).
with patch.dict(sys.modules, {mc.__name__: mc}):
    SendProcessConnector = send_process._connector_class()


def in_send_process(h, slots=1):
    """``h``'s producer as the send process's connector, staging ``slots``
    slots each a whole source PAGE wide."""
    c = h.c
    c.__class__ = SendProcessConnector
    c._transfer = threading.local()
    width = max(c._per_block_bytes_list)
    c._kv_staging = torch.empty((slots, width), dtype=torch.uint8, device=h.device)
    c._kv_staging_slots = mc.SlotPool(slots)
    return h


def whole_block_harness(stage, device="cpu", slots=1):
    """A producer stage sending to a TP1 decode, which holds every KV head."""
    h = in_send_process(Harness(stage, 0, offer=False, device=device), slots)
    h.theirs = stage_pages([*range(LAYERS), MTP], 4, draft=True)
    h.dst_views = [p.view.to(h.device).zero_() for p in h.theirs]
    h.req.update(
        consumer_tp_size=1,
        consumer_base_addrs=[v.data_ptr() for v in h.dst_views],
        consumer_region_roles=[p.region.semantic_role for p in h.theirs],
        consumer_block_bpb=[p.region.unit_bytes for p in h.theirs],
        consumer_unit_layout=mc._pack_unit_layout(h.theirs),
    )

    def write(target, srcs, dsts, sizes):
        h.writes.append((srcs, dsts, sizes))
        for src, dst, n in zip(srcs, dsts, sizes):
            source = byte_view([h.c._kv_staging, *h.src_views], src, n)
            byte_view(h.dst_views, dst, n).copy_(source)
        if h.device.type == "cuda":
            torch.cuda.synchronize()
        return 0

    h.c.transfer_engine.batch_transfer_sync_write = write
    return h


def check_whole_blocks(h, src, dst):
    by_spec = dict(zip((p.unit_spec for p in h.theirs), h.dst_views))
    for page, view in zip(h.ours, h.src_views):
        got = by_spec[page.unit_spec]
        for s, d in zip(src, dst):
            assert torch.equal(got[d], view[s]), page.unit_spec
    untouched = [i for i in range(h.dst_views[0].shape[0]) if i not in dst]
    assert all(not v[untouched].any() for v in h.dst_views)
    low = h.c._kv_staging.data_ptr()
    high = low + h.c._kv_staging.numel()
    sources = [a for srcs, _, _ in h.writes for a in srcs]
    assert sources and all(low <= a < high for a in sources)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU"),
        ),
    ],
)
@pytest.mark.parametrize("stage", STAGES)
def test_whole_block_sends_go_through_staging(stage, device):
    h = whole_block_harness(stage, device)
    assert h.send(SRC, DST)
    check_whole_blocks(h, SRC, DST)
    assert h.c._kv_staging_slots.free == [0]
    # A DCP decode's token relayout is not a whole-block send.
    h.req["consumer_dcp_size"] = 2
    assert h.c._block_plan(h.req, len(h.dst_views), 21).cuts is None


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("rank", [0, 3])
def test_head_cuts_keep_their_plan_in_the_send_process(stage, rank):
    h = in_send_process(Harness(stage, rank, offer=False))
    n = len(h.dst_views)
    base = mc.MooncakeConnector._block_plan(h.c, h.req, n, 21)
    assert base.cuts is not None
    assert h.c._block_plan(h.req, n, 21) is base
    assert h.send(SRC, DST)
    h.check(SRC, DST)


def test_whole_blocks_wait_for_a_free_staging_slot():
    h = whole_block_harness(LAST)
    held = h.c._kv_staging_slots.acquire()
    result = []
    sender = threading.Thread(target=lambda: result.append(h.send(SRC, DST)))
    sender.start()
    sender.join(0.5)
    assert sender.is_alive() and not h.writes
    h.c._kv_staging_slots.release(held)
    sender.join(30)
    assert result == [True]
    check_whole_blocks(h, SRC, DST)


def check_from_pool(h):
    """Every write went out from the KV views, none from staging."""
    sources = [(a, n) for srcs, _, sizes in h.writes for a, n in zip(srcs, sizes)]
    assert sources and all(
        any(
            v.data_ptr() <= a and a + n <= v.data_ptr() + v.numel() for v in h.src_views
        )
        for a, n in sources
    )


@pytest.mark.parametrize("stage", STAGES)
def test_whole_block_sends_go_out_from_the_registered_pool(stage):
    h = whole_block_harness(stage)
    h.c._kv_pool_registered = True
    with patch.object(mc, "gather_units", side_effect=AssertionError("gathered")):
        assert h.send(SRC, DST)
    by_spec = dict(zip((p.unit_spec for p in h.theirs), h.dst_views))
    for page, view in zip(h.ours, h.src_views):
        for s, d in zip(SRC, DST):
            assert torch.equal(by_spec[page.unit_spec][d], view[s]), page.unit_spec
    check_from_pool(h)
    assert h.c._kv_staging_slots.free == [0]  # no slot taken


@pytest.mark.parametrize("rank", [0, 3])
def test_head_cuts_still_stage_with_the_pool_registered(rank):
    h = in_send_process(Harness(LAST, rank, offer=False))
    h.c._kv_pool_registered = True
    assert h.send(SRC, DST)
    h.check(SRC, DST)
    low = h.c._kv_staging.data_ptr()
    sources = [a for srcs, _, _ in h.writes for a in srcs]
    assert sources and all(low <= a < low + h.c._kv_staging.numel() for a in sources)


def test_writes_from_unregistered_memory_are_refused():
    h = whole_block_harness(LAST)
    c, pool = h.c, h.src_views[0]
    outside = torch.empty(64, dtype=torch.uint8)
    for registered, src, refused in (
        (False, pool.data_ptr(), True),
        (True, pool.data_ptr(), False),
        (True, outside.data_ptr(), True),
        # Starts in the pool, ends past it.
        (True, pool.data_ptr() + pool.numel() - 8, True),
    ):
        c._kv_pool_registered = registered
        with patch.object(mc.MooncakeConnector, "_rdma_write", return_value=True):
            if refused:
                with pytest.raises(RuntimeError, match="not from registered memory"):
                    c._rdma_write("cpu:1", [src], [0], [16], 21, "block")
            else:
                assert c._rdma_write("cpu:1", [src], [0], [16], 21, "block")


def test_pool_is_registered_in_chunks_or_left_to_staging(caplog, monkeypatch):
    h = whole_block_harness(LAST)
    c = h.c
    monkeypatch.setattr(
        type(c), "_MAX_RDMA_CHUNK_BYTES", 2 * max(c._per_block_bytes_list)
    )
    calls = []
    c.transfer_engine.batch_register_memory = lambda p, s: calls.append((p, s)) or 0
    c.transfer_engine.unregister_memory = calls.append
    c._register_kv_pool()
    assert c._kv_pool_registered
    ptrs, sizes = calls.pop()
    want = []
    for region, view in sorted(c._kv_source_views.items()):
        offset = 0
        for n in c._rdma_chunk_sizes(view.numel(), c._per_block_bytes_list[region]):
            want.append((view.data_ptr() + offset, n))
            offset += n
    assert list(zip(ptrs, sizes)) == want and len(want) > len(c._kv_source_views)
    # The NIC refuses the mapping: whole blocks are staged, loudly.
    del c._kv_pool_registered
    c.transfer_engine.batch_register_memory = lambda p, s: calls.append(p) or -1
    with caplog.at_level(logging.ERROR, logger="atom"):
        c._register_kv_pool()
    assert not c._kv_pool_registered
    assert calls[1:] == ptrs  # every chunk unregistered
    assert "could not register the KV pool" in caplog.text
    assert h.send(SRC, DST)
    check_whole_blocks(h, SRC, DST)


def test_direct_writes_wait_for_ready_and_precede_write_done(monkeypatch):
    h = whole_block_harness(LAST)
    c = h.c
    c._kv_pool_registered = True
    c._ready, c._ready_event = send_process.ReadyTable(8), h.event
    c._transfer_refcount, c._transfer_refcount_lock = {}, threading.Lock()
    c._completed_prefills = {}
    c._done = lambda tid: order.append("released")
    order = []
    write = c.transfer_engine.batch_transfer_sync_write
    c.transfer_engine.batch_transfer_sync_write = lambda *a: (
        order.append("write") or write(*a)
    )
    c._notify_transfer_result = lambda req, *, success, **kw: order.append(success)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, h.partition)))
    req = dict(
        h.req,
        request_id=21,
        transfer_id="t21",
        consumer_host="cpu",
        consumer_rpc_port=1,
        src_block_ids=SRC,
        dst_block_ids=DST,
    )
    sender = threading.Thread(target=c._execute_transfer, args=(req,))
    sender.start()
    sender.join(0.5)
    # No RDMA reads the pool before the stage reports the forward complete.
    assert sender.is_alive() and not order
    c._ready.mark(["t21"])
    sender.join(30)
    # Write-done (which the decode's release, and so the free, waits on)
    # follows the last write; a PP stage frees nothing before that release.
    assert order and order[-1] is True and set(order[:-1]) == {"write"}
    check_from_pool(h)
