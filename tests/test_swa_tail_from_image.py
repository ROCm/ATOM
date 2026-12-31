# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the Store tail read out of the window image (the unified pool + the Mooncake Store offload): a finishing request's prompt-end window
image is leased to the offload workers, which gather it into the tail objects the old path packed from pinned window pages.

The oracles:

* `old_pack` is what `DenseKVByteCodec` / `fused_pack_chunk_major` make of window pages (`[seg0: page 0 | page 1 | ..][seg1: ..]` per object), written out of the
  Triton kernel's addressing; the export's descriptor rows are executed as real `memmove`s over absolute addresses, so the test checks the very rows the GPU
  kernel would be handed, byte for byte against it, with the codec's segments in an order that is not the window pool's region order;
* the fake device of `test_swa_window_checkpoint.py` runs the checkpoint's own copies, and the scheduler side is the real `BlockManager` / `SwaWindowCheckpoints` /
  `PageUnitCheckpointStore` with a `MuseSwaScheduler` built around it;
* the worker's job is the real `MuseSwaMooncakeConnector._swa_tail_job` over a fake slot pool and client (no GPU: the stream calls are no-ops).
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
from collections import Counter, OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from kv_store_test_support import FakeGPUConnector, engine_config
from test_swa_window_checkpoint import (
    GEOS,
    Device,
    decode,
    gen_of,
    make_bm,
    prefill,
    toks,
    turn,
)
from wait_helpers import wait_until

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    LoadOperationId,
    StateStoreOperationId,
)
from atom.kv_transfer.offload import muse_swa
from atom.kv_transfer.offload._offload_common import OffloadExecutor, ProducerFence
from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.kv_store.pool import TransferSlotPool
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.kv_store.worker import _LoadSlotReaper
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.model_engine.swa_window import HOLD_SLOTS, swa_pool_plan
from atom.model_engine.swa_window_checkpoint import WindowStoreOp
from atom.model_ops.attentions.pool_layout.layer_major_page_unit_geometry import (
    layer_major_page_unit_bases,
)
from atom.model_ops.attentions.swa_window_copy import (
    SwaWindowExport,
    SwaWindowExportMismatch,
    window_descriptor,
    window_image_geometry,
)

# --------------------------------------------------------------------------------------------------------------------------------
# a flat memory with absolute addresses, the window pool's regions and the paged pool's units in it
# --------------------------------------------------------------------------------------------------------------------------------


class Flat:
    """The SWA pool (`n_pages` pages of regions with the given strides), the paged pool (`n_units` units of regions with the given strides) and a staging area."""

    def __init__(
        self, swa_strides, unit_strides, n_pages, n_units, stage_bytes, seed=0
    ):
        self.swa_strides = np.asarray(swa_strides, dtype=np.int64)
        self.unit_strides = np.asarray(unit_strides, dtype=np.int64)
        total = int(
            n_pages * self.swa_strides.sum()
            + n_units * self.unit_strides.sum()
            + stage_bytes
        )
        self.mem = np.zeros(total, dtype=np.uint8)
        self.addr = self.mem.ctypes.data
        pos = 0
        swa_base, unit_base = [], []
        for stride in self.swa_strides:
            swa_base.append(self.addr + pos)
            pos += int(n_pages * stride)
        for stride in self.unit_strides:
            unit_base.append(self.addr + pos)
            pos += int(n_units * stride)
        self.stage_addr = self.addr + pos
        self.stage = self.mem[pos : pos + stage_bytes]
        self.swa_regions = (np.asarray(swa_base, dtype=np.int64), self.swa_strides)
        self.page_regions = (np.asarray(unit_base, dtype=np.int64), self.unit_strides)
        self.n_pages, self.n_units = n_pages, n_units
        rng = np.random.default_rng(seed)
        # window pool content: random bytes everywhere but the scratch page 0, which is zero (what a padded object of the old path read here)
        for r, stride in enumerate(self.swa_strides):
            off = swa_base[r] - self.addr
            self.mem[off + int(stride) : off + int(n_pages * stride)] = rng.integers(
                0, 256, int((n_pages - 1) * stride), dtype=np.uint8
            )

    def run(self, rows):
        for src, dst, length in rows:
            ctypes.memmove(int(dst), int(src), int(length))

    def page_bytes(self, page, region):
        a = (
            int(self.swa_regions[0][region])
            - self.addr
            + page * int(self.swa_strides[region])
        )
        return self.mem[a : a + int(self.swa_strides[region])]


def old_pack(flat, seg_ptrs, seg_bytes, pages_of_object):
    """One tail object as `fused_pack_chunk_major` makes it: per segment, the object's pages one after the other."""
    out = bytearray()
    for ptr, size in zip(seg_ptrs, seg_bytes):
        for page in pages_of_object:
            a = int(ptr) - flat.addr + page * size
            out += flat.mem[a : a + size].tobytes()
    return bytes(out)


def make_export(flat, window_blocks, units, order, ppo):
    """A `SwaWindowExport` over `flat` (a stand-in for the runner's copier) bound to a codec whose segments are the window regions in `order`."""
    image = window_blocks * int(flat.swa_strides.sum())
    plan = window_image_geometry(
        flat.swa_regions, flat.page_regions, window_blocks, units, image
    )
    copier = SimpleNamespace(
        window_blocks=window_blocks,
        units=units,
        num_units=flat.n_units,
        spec=SimpleNamespace(
            layout_id="test-layout", op_bytes=image, image_bytes=image
        ),
        device=torch.device("cpu"),
        plan=plan,
        _regions=lambda: (flat.swa_regions, flat.page_regions),
    )
    export = SwaWindowExport(copier)
    ptrs = [int(flat.swa_regions[0][r]) for r in order]
    sizes = [int(flat.swa_strides[r]) for r in order]
    export.bind(ptrs, sizes, ppo)
    return export, copier, ptrs, sizes


def store_window(flat, copier, pages, units):
    """The checkpoint's own store of a window into its units, as the runner executes it."""
    op = WindowStoreOp(
        tuple(pages), tuple(units), copier.spec.op_bytes, copier.spec.layout_id
    )
    rows = np.zeros((copier.plan.num_spans, 3), dtype=np.int64)
    window_descriptor(
        copier.plan, flat.swa_regions, flat.page_regions, [op], True, rows
    )
    flat.run(rows)


# five regions of different strides (a K and a V plane and their scales, as a layer's fields), a window of five pages over 14 units of 120 B
SWA_STRIDES = (96, 32, 96, 32, 64)
UNIT_STRIDES = (60, 40, 20)
WINDOW = 5
UNITS = -(-WINDOW * sum(SWA_STRIDES) // sum(UNIT_STRIDES))
ORDERS = [(0, 1, 2, 3, 4), (2, 0, 4, 1, 3), (4, 3, 2, 1, 0)]


@pytest.fixture
def flat():
    return Flat(SWA_STRIDES, UNIT_STRIDES, n_pages=40, n_units=60, stage_bytes=1 << 16)


# --------------------------------------------------------------------------------------------------------------------------------
# bytes: the object a tail is made of, from the image, equals what the old path packs from the window pages
# --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ppo", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("order", ORDERS)
def test_the_objects_from_the_image_are_the_objects_packed_from_the_window_pages(
    flat, order, ppo
):
    pages = [7, 3, 20, 11, 15]
    units = [41, 2, 9, 30, 17, 5, 22, 38, 1, 12, 49, 33, 26, 8][:UNITS]
    export, copier, ptrs, sizes = make_export(flat, WINDOW, UNITS, order, ppo)
    store_window(flat, copier, pages, units)
    obj_bytes = ppo * sum(sizes)
    assert export.object_bytes == obj_bytes and export.objects == -(-WINDOW // ppo)
    # whole window in one gather (the gather zeroes a short last object's missing pages first, as the old path's scratch page was)
    flat.stage[:] = 0xEE
    flat.stage[: export.objects * obj_bytes] = 0
    rows, _ = export.describe(units, 0, export.objects, flat.stage_addr)
    flat.run(rows)
    objects = [
        pages[i : i + ppo] + [0] * (ppo - len(pages[i : i + ppo]))
        for i in range(0, WINDOW, ppo)
    ]
    for o, obj in enumerate(objects):
        assert bytes(flat.stage[o * obj_bytes : (o + 1) * obj_bytes]) == old_pack(
            flat, ptrs, sizes, obj
        ), f"object {o}"
    # and window by window (the worker puts a few objects at a time): any cut gives the same bytes
    for first in range(export.objects):
        for last in range(first + 1, export.objects + 1):
            flat.stage[:] = 0xEE
            flat.stage[: (last - first) * obj_bytes] = 0
            rows, _ = export.describe(units, first, last, flat.stage_addr)
            flat.run(rows)
            for o in range(first, last):
                lo = (o - first) * obj_bytes
                assert bytes(flat.stage[lo : lo + obj_bytes]) == old_pack(
                    flat, ptrs, sizes, objects[o]
                ), f"objects {first}..{last}: {o}"
            assert not (
                flat.stage[(last - first) * obj_bytes : (last - first) * obj_bytes + 64]
                != 0xEE
            ).any(), "a gather wrote past its objects"


def test_a_codec_that_is_not_the_window_pool_is_refused(flat):
    _export, copier, ptrs, sizes = make_export(flat, WINDOW, UNITS, ORDERS[1], 2)
    fresh = SwaWindowExport(copier)
    with pytest.raises(SwaWindowExportMismatch):
        fresh.bind(ptrs[:-1], sizes[:-1], 2)  # a segment short
    with pytest.raises(SwaWindowExportMismatch):
        fresh.bind([p + 16 for p in ptrs], sizes, 2)  # not the pool's bases
    with pytest.raises(SwaWindowExportMismatch):
        fresh.bind(ptrs, [s + 8 for s in sizes], 2)  # not the pool's strides
    with pytest.raises(SwaWindowExportMismatch):
        fresh.bind(
            ptrs + [ptrs[0]], sizes + [sizes[0]], 2
        )  # two segments at one address
    assert not fresh.bound
    with pytest.raises(RuntimeError):
        fresh.describe(list(range(UNITS)), 0, 1, flat.stage_addr)


def test_the_gather_checks_the_units_and_the_object_range(flat):
    export, *_ = make_export(flat, WINDOW, UNITS, ORDERS[0], 2)
    ok = list(range(UNITS))
    with pytest.raises(RuntimeError):
        export.describe(ok[:-1], 0, 1, flat.stage_addr)  # a unit short
    with pytest.raises(RuntimeError):
        export.describe(
            ok[:-1] + [flat.n_units], 0, 1, flat.stage_addr
        )  # a unit outside the pool
    with pytest.raises(ValueError):
        export.describe(ok, 0, export.objects + 1, flat.stage_addr)
    with pytest.raises(ValueError):
        export.describe(ok, 2, 2, flat.stage_addr)


# --------------------------------------------------------------------------------------------------------------------------------
# the scheduler side over the real block manager and checkpoint store
# --------------------------------------------------------------------------------------------------------------------------------
CHUNK_BLOCKS = 2


def sched(bm, geo, image=True):
    s = muse_swa.MuseSwaScheduler.__new__(muse_swa.MuseSwaScheduler)
    s.chunk_size = CHUNK_BLOCKS * geo.bs
    s.virtual_block_size = geo.bs
    s._swa_on = True
    s._swa_image = image
    s._swa_wants = {}
    s._swa_tail_ops = {}
    s._swa_tails = OrderedDict()
    s._swa_pending = {}
    s._swa_inflight = set()
    s.swa_stats = Counter()
    s._block_manager = bm
    if image:
        bm.swa_tail_hook = s._on_windows_filed
    return s


@pytest.fixture(params=GEOS, ids=[g.name for g in GEOS])
def geo(request):
    return request.param


@pytest.fixture
def world(geo):
    bm = make_bm(geo, blocks=400, swa_pages=320)
    dev = Device(geo, 320, 400)
    return geo, bm, dev, sched(bm, geo)


def turn_keeping_the_table(bm, dev, seq_factory, tokens, gen):
    """`turn`, but the block table the request had is returned too (the deallocation clears it)."""
    seq = seq_factory(tokens, block_size=dev.g.bs)
    prefill(bm, dev, seq)
    decode(bm, dev, seq, gen)
    seq.hashes = [bm.kv.block(b).hash for b in seq.block_table]
    table = list(seq.block_table)
    bm.deallocate(seq)
    return seq, table


def leased_image(s, bm, st):
    """The checkpoint id of the image a lease pins."""
    h = s._swa_tail_ops[st.operation][0]
    return next(
        cid
        for cid, rec in bm.swa_checkpoints.store.records.items()
        if rec.prefix_hash == h
    )


def make_ready(bm, dev):
    """The pass that begins the queued image copies, and the one after the batch that carried them was issued."""
    dev.drain(bm)
    dev.begin(bm)


def lease(s):
    meta = muse_swa.MuseSwaOffloadMetadata()
    s._lease_tail_images(meta)
    return meta.swa_tail_stores


def test_a_finished_request_leaves_a_want_at_its_tail_boundary(world, seq_factory):
    geo, bm, dev, s = world
    seq, _ = turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    boundary = (seq.num_prompt_tokens // geo.bs) * geo.bs
    assert s._tail_boundary(seq) == boundary if boundary % s.chunk_size == 0 else True
    h, want = next(iter(s._swa_wants.items()))
    assert len(s._swa_wants) == 1
    assert want.boundary_tokens == boundary and boundary % s.chunk_size == 0
    assert want.digest == s._digest(prompt_chunk_hashes(seq, s.chunk_size), boundary)
    # the hash is the image's: the image of the prompt-end window is asked for under it
    assert bm.swa_checkpoints.fate(h) == "pending"
    assert (
        s.swa_stats["img_wanted"] == 1 and s.swa_stats["img_filed"] == 2
    )  # prompt end and output end were filed, one is the tail's


def test_the_image_is_leased_once_it_is_ready_and_only_then(world, seq_factory):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    ckpt = bm.swa_checkpoints
    (h,) = list(s._swa_wants)
    assert (
        lease(s) == [] and h in s._swa_wants
    )  # asked for, not copied: nothing to read yet
    dev.drain(bm)
    assert (
        lease(s) == [] and ckpt.fate(h) == "pending"
    )  # the copy is queued in a batch that has not been issued
    dev.begin(bm)
    assert ckpt.fate(h) == "ready"
    (st,) = lease(s)
    assert not s._swa_wants and st.operation in s._swa_tail_ops
    record = ckpt.store.records[ckpt.store.lookup(h)]
    assert (
        st.unit_ids == record.unit_ids
        and len(st.unit_ids) == geo.units
        and record.pin_count == 1
    )
    assert st.digest in s._swa_inflight and ckpt.leases_out() == 1
    assert s.swa_stats["img_leased"] == 1 and s.swa_stats["tail_saves"] == 1


def test_the_units_of_a_leased_image_hold_the_window_the_request_left(
    world, seq_factory
):
    """What the worker gathers is the window's bytes: the prompt-end window's pages, page major region minor, over the image's units."""
    geo, bm, dev, s = world
    seq, table = turn_keeping_the_table(
        bm, dev, seq_factory, toks(geo, 1000), gen_of(geo)
    )
    k = seq.num_prompt_tokens // geo.bs
    pages = [dev.map[table[i]] for i in range(k - geo.back, k)]
    make_ready(bm, dev)
    (st,) = lease(s)
    want = b"".join(
        dev.mem[
            dev.swa_regions[0][r]
            + p * geo.plane : dev.swa_regions[0][r]
            + (p + 1) * geo.plane
        ].tobytes()
        for p in pages
        for r in (0, 1)
    )
    seg_base = layer_major_page_unit_bases(dev.page_regions, [list(st.unit_ids)])[0]
    stream = b"".join(
        dev.mem[a : a + int(n)].tobytes()
        for a, n in zip(seg_base, np.tile(dev.page_regions[1], len(st.unit_ids)))
    )
    assert stream[: len(want)] == want


def test_a_leased_image_cannot_be_evicted_or_overwritten(world, seq_factory):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    make_ready(bm, dev)
    ckpt, kv = bm.swa_checkpoints, bm.kv
    (st,) = lease(s)
    cid = leased_image(s, bm, st)
    # everything evictable goes, this image does not: its units are neither free nor taken by a block
    assert ckpt.store.ensure_free_units(kv.num_usable_blocks) is False
    assert cid in ckpt.store.records and ckpt.store.records[cid].state == "READY"
    assert not (set(st.unit_ids) & kv._free) and set(st.unit_ids) <= set(
        kv._raw_unit_owner
    )
    # the block that names it leaves the index: it is unreachable now, but its units stay until the readers are done
    h = ckpt.store.records[cid].prefix_hash
    ckpt.unindex(h)
    assert ckpt.store.records[cid].state == "EVICTING" and not (
        set(st.unit_ids) & kv._free
    )
    ckpt.release_source(
        st.operation
    )  # the device stopped reading: the pin is back, and an evicting image goes with its last pin
    assert cid not in ckpt.store.records and set(st.unit_ids) <= kv._free
    ckpt.settle_source(st.operation)  # the report, later, settles nothing more
    assert cid not in ckpt.store.records and set(st.unit_ids) <= kv._free


def test_release_then_settle_returns_the_pin_once_and_settle_alone_is_the_backstop(
    world, seq_factory
):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    make_ready(bm, dev)
    ckpt = bm.swa_checkpoints
    (st,) = lease(s)
    cid = leased_image(s, bm, st)
    ckpt.release_source(st.operation)
    ckpt.release_source(st.operation)  # idempotent
    assert (
        ckpt.store.records[cid].pin_count == 0 and ckpt.leases_out() == 1
    )  # the operation is still dispatched-but-unreported
    ckpt.settle_source(st.operation)
    ckpt.settle_source(st.operation)  # a second report settles nothing
    assert ckpt.leases_out() == 0 and ckpt.store.records[cid].pin_count == 0


def test_the_completions_index_the_tail_and_end_the_lease(world, seq_factory):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    make_ready(bm, dev)
    ckpt = bm.swa_checkpoints
    (st,) = lease(s)
    assert (
        s.has_pending_work.__func__ is muse_swa.MuseSwaScheduler.has_pending_work
    )  # (the scheduler keeps polling while a lease is out)
    src = ConnectorCompletion(muse_swa.SWA_TAIL_SOURCE_CHANNEL, st.operation, True)
    done = ConnectorCompletion(muse_swa.SWA_TAIL_STORED_CHANNEL, st.operation, True)
    assert s.connector_completion(src) is None
    assert (
        ckpt.leases_out() == 1
        and st.digest in s._swa_inflight
        and st.digest not in s._swa_tails
    )
    assert s.connector_completion(done) is None
    assert (
        ckpt.leases_out() == 0
        and st.digest in s._swa_tails
        and st.digest not in s._swa_inflight
        and not s._swa_tail_ops
    )
    assert s.swa_stats["tail_saved"] == 1
    # a duplicate report and one of an operation nobody leased are ignored
    assert s.connector_completion(done) is None and s.swa_stats["tail_saved"] == 1
    assert (
        s.connector_completion(
            ConnectorCompletion(
                muse_swa.SWA_TAIL_STORED_CHANNEL, StateStoreOperationId(1, 99), True
            )
        )
        is None
    )


def test_a_failed_store_forgets_nothing_and_indexes_nothing(world, seq_factory):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    make_ready(bm, dev)
    ckpt = bm.swa_checkpoints
    (st,) = lease(s)
    # the stored report before the source report (they come from different quorums): the lease still ends once, the late source report is a no-op
    assert (
        s.connector_completion(
            ConnectorCompletion(muse_swa.SWA_TAIL_STORED_CHANNEL, st.operation, False)
        )
        is None
    )
    assert (
        ckpt.leases_out() == 0
        and st.digest not in s._swa_tails
        and st.digest not in s._swa_inflight
        and s.swa_stats["tail_failed"] == 1
    )
    assert (
        s.connector_completion(
            ConnectorCompletion(muse_swa.SWA_TAIL_SOURCE_CHANNEL, st.operation, True)
        )
        is None
    )
    assert all(
        rec.pin_count == 0 for rec in ckpt.store.records.values()
    )  # the image is back in the LRU: the next turn of the conversation can still restore it
    # ... and a conversation that comes back finds the want gone, so a later finish asks again
    assert not s._swa_wants


def test_a_lease_no_report_ended_is_counted_stuck_and_stays_pinned(world, seq_factory):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    make_ready(bm, dev)
    (st,) = lease(s)
    assert not s._swa_stuck
    h, digest, _t = s._swa_tail_ops[st.operation]
    s._swa_tail_ops[st.operation] = (
        h,
        digest,
        time.monotonic() - muse_swa._TAIL_OP_TTL_S - 1,
    )
    assert (
        lease(s) == []
        and st.operation in s._swa_stuck
        and s.swa_stats["img_stuck_leases"] == 1
    )
    # it no longer keeps the engine polling, but the units stay pinned: a reader that did not report may still be reading
    assert bm.swa_checkpoints.leases_out() == 1 and not (set(st.unit_ids) & bm.kv._free)
    # a late report still ends it
    s.connector_completion(
        ConnectorCompletion(muse_swa.SWA_TAIL_STORED_CHANNEL, st.operation, True)
    )
    assert bm.swa_checkpoints.leases_out() == 0
    assert lease(s) == [] and not s._swa_stuck and s.swa_stats["img_stuck_leases"] == 0


def test_a_tail_that_is_stored_or_on_its_way_or_wanted_is_not_asked_for_twice(
    world, seq_factory
):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    assert len(s._swa_wants) == 1
    turn(
        bm, dev, seq_factory, toks(geo, 1000), gen_of(geo, 2100)
    )  # the same prompt again
    assert len(s._swa_wants) == 1 and s.swa_stats["img_dup"] >= 1


def test_only_so_many_images_are_leased_at_once(world, seq_factory, monkeypatch):
    geo, bm, dev, s = world
    monkeypatch.setattr(muse_swa, "_TAIL_INFLIGHT_MAX", 2)
    n = (
        3 * geo.plen // s.chunk_size
    ) * s.chunk_size + 2  # a prompt whose last full block ends on the chunk grid
    for i in range(4):
        turn(bm, dev, seq_factory, toks(geo, 1000 + 70000 * i, n=n), gen_of(geo))
    assert len(s._swa_wants) == 4
    make_ready(bm, dev)
    first = lease(s)
    assert (
        len(first) == 2 and len(s._swa_wants) == 2 and s.swa_stats["img_deferred"] == 1
    )
    assert lease(s) == []  # both slots are out
    for st in first:
        s.connector_completion(
            ConnectorCompletion(muse_swa.SWA_TAIL_STORED_CHANNEL, st.operation, True)
        )
    assert len(lease(s)) == 2 and not s._swa_wants


def test_a_want_whose_image_was_never_made_or_was_evicted_is_dropped(
    world, seq_factory
):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    (h,) = list(s._swa_wants)
    make_ready(bm, dev)
    bm.swa_checkpoints.unindex(
        h
    )  # the boundary's KV block was evicted before the lease: the image is gone with it
    assert lease(s) == [] and not s._swa_wants and s.swa_stats["img_lost"] == 1


def test_a_want_waiting_for_its_image_expires(world, seq_factory, monkeypatch):
    geo, bm, dev, s = world
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    (h,) = list(s._swa_wants)
    s._swa_wants[h].since -= muse_swa._TAIL_WANT_TTL_S + 1
    assert lease(s) == [] and not s._swa_wants and s.swa_stats["img_expired"] == 1


def test_a_prompt_whose_window_is_not_worth_an_image_gets_no_tail(seq_factory):
    geo = GEOS[0]
    bm = make_bm(geo, blocks=400, swa_pages=320)
    dev = Device(geo, 320, 400)
    s = sched(bm, geo)
    turn(
        bm, dev, seq_factory, toks(geo, 1000, n=9), gen_of(geo)
    )  # 9 tokens: the checkpoint refuses the window (`admit`)
    assert not s._swa_wants and s.swa_stats["img_wanted"] == 0


def test_a_boundary_off_the_chunk_grid_gets_no_tail(world, seq_factory):
    geo, bm, dev, s = world
    s.chunk_size = (
        CHUNK_BLOCKS * geo.bs
    ) * 3 + geo.bs  # no block boundary of the prompt is on this grid
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    assert not s._swa_wants
    assert s.swa_stats["img_offgrid"] + s.swa_stats["img_wanted"] >= 1


def test_the_tail_hook_failing_does_not_fail_the_free(world, seq_factory):
    geo, bm, dev, _s = world

    def boom(seq, filed):
        raise RuntimeError("boom")

    bm.swa_tail_hook = boom
    seq, _ = turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    assert not seq.block_table  # the request's blocks went back all the same


def test_without_the_images_no_hook_runs_and_the_old_path_is_the_old_path(
    world, seq_factory
):
    geo, bm, dev, _ = world
    bm.swa_tail_hook = None
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    s = sched(bm, geo, image=False)
    assert not s._swa_wants
    # a scheduler that reads the tails from the images saves none beside a chunk save; the other still does (`_build_save_request` is the same call)
    assert muse_swa.MuseSwaScheduler._swa_image is False
    assert s.has_pending_work.__func__ is muse_swa.MuseSwaScheduler.has_pending_work


# --------------------------------------------------------------------------------------------------------------------------------
# the pool plan
# --------------------------------------------------------------------------------------------------------------------------------
def test_the_swa_pool_plan_reserves_no_holds_when_the_tails_are_read_from_the_images():
    chunk = -(-24576 // 64)
    per_req, extra = swa_pool_plan(
        28, 24576, 2048, 64, checkpoint=True, tail_from_image=True
    )
    # the lanes at their worst (a window and the prompt-end window each), the two prefill chunks, and a lane's worth of slack four times
    assert (
        per_req == 70 and 28 * per_req + extra == 28 * 70 + 2 * chunk + 4 * 70 == 3_008
    )
    _, extra_held = swa_pool_plan(28, 24576, 2048, 64, checkpoint=True)
    assert (
        28 * per_req + extra_held == 3_008 + HOLD_SLOTS * 32
        and extra_held - extra == HOLD_SLOTS * 32
    )  # without the tails read from the images: the 64 holds of 32 pages the Store saves may pin
    _, extra_v11 = swa_pool_plan(28, 24576, 2048, 64, checkpoint=True)
    # without the checkpoint the plan is v9's whatever the flag says
    assert swa_pool_plan(28, 24576, 2048, 64, tail_from_image=True) == swa_pool_plan(
        28, 24576, 2048, 64
    )
    assert (
        swa_pool_plan(28, 24576, 2048, 64)[1] - 2 * chunk - 4 * 70 - 64 * (32 + 16)
        == HOLD_SLOTS * 32
    )
    assert extra_v11 == extra_held
    # block 256: the windows are 8 pages
    per_req256, extra256 = swa_pool_plan(
        28, 24576, 2048, 256, checkpoint=True, tail_from_image=True
    )
    assert 28 * per_req256 + extra256 == 28 * (2 * 8 + 3 + 3) + 2 * 96 + 4 * (
        2 * 8 + 3 + 3
    )


def test_the_floor_of_the_pool_is_a_window_pair_per_lane_and_the_prefill_chunks():
    # what a lane pins at its worst is the plan's floor: nothing is left over for the saves because no save pins one
    for lanes in (1, 4, 28):
        per_req, extra = swa_pool_plan(
            lanes, 24576, 2048, 64, checkpoint=True, tail_from_image=True
        )
        assert lanes * per_req + extra >= lanes * 2 * 32 + 2 * 384


# --------------------------------------------------------------------------------------------------------------------------------
# the worker's job
# --------------------------------------------------------------------------------------------------------------------------------
class FakeSlot:
    def __init__(self, nbytes):
        self.tensor = torch.zeros(nbytes, dtype=torch.uint8)
        self.ptr = self.tensor.data_ptr()


class FakePool:
    def __init__(self, obj_bytes, slots=64, window=3):
        self.obj_bytes = obj_bytes
        self._window = window
        self.released = []
        self.quarantined = []

    def window(self, kind, workers):
        return self._window

    def acquire(self, kind, n):
        return [FakeSlot(self.obj_bytes) for _ in range(n)]

    def release(self, slots):
        self.released += list(slots)

    def quarantine(self, slots, reason=""):
        self.quarantined += list(slots)


class FakeClient:
    def __init__(self, fail=None):
        self.puts = []  # (keys, group ids, the bytes of every slot at put time)
        self.fail = fail

    def put(self, keys, ptrs, sizes, group_ids=None):
        if self.fail is not None:
            raise self.fail
        blobs = []
        for ptr, size in zip(ptrs, sizes):
            buf = (ctypes.c_ubyte * size).from_address(ptr)
            blobs.append(bytes(buf))
        self.puts.append((list(keys), list(group_ids), blobs))
        return [0] * len(keys)


class CpuExport(SwaWindowExport):
    """The real descriptor, executed on the CPU: what `launch_copy_descriptor` does on the device."""

    def __init__(self, copier, flat, fail_at=None):
        super().__init__(copier)
        self.flat = flat
        self.fail_at = fail_at
        self.gathers = 0

    def gather(self, unit_ids, first, last, stage):
        self.gathers += 1
        if self.fail_at is not None and self.gathers == self.fail_at:
            raise RuntimeError("gather failed")
        stage.zero_()
        rows, _ = self.describe(unit_ids, first, last, int(stage.data_ptr()))
        for src, dst, length in rows:
            ctypes.memmove(int(dst), int(src), int(length))


@pytest.fixture
def worker_env(monkeypatch, flat):
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(
        muse_swa.atom_lmcache_staging, "fence_submitted_work", lambda stream: None
    )
    return flat


def make_worker(
    flat,
    ppo=2,
    order=ORDERS[1],
    client=None,
    fail_at=None,
    window=3,
    cls=muse_swa.MuseSwaMooncakeConnector,
):
    export, copier, ptrs, sizes = make_export(flat, WINDOW, UNITS, order, ppo)
    export = CpuExport(copier, flat, fail_at)
    export.bind(ptrs, sizes, ppo)
    w = cls.__new__(cls)
    obj_bytes = ppo * sum(sizes)
    w._swa_export = export
    w._swa_on = w._swa_image = True
    w._swa_object_bytes = obj_bytes
    w._swa_stats = Counter()
    w._namespace, w._rank, w._world = "ns-test", 1, 4
    w.save_workers = 2
    w._do_save = True
    w.producer_fence = ProducerFence()
    w._codec = SimpleNamespace(device=torch.device("cpu"))
    w._pool, w._client = FakePool(obj_bytes, window=window), client or FakeClient()
    w._registered = lambda: (w._pool, w._client, None)
    w._pin_in_place_stream = lambda: None
    w._in_place_stream = lambda: SimpleNamespace(wait_event=lambda e: None)
    w._swa_tail_stream = lambda: SimpleNamespace(
        wait_event=lambda e: None, wait_stream=lambda s: None
    )
    w._profile_enabled = lambda: False
    w._release_once_device_idle = lambda pool, slots: pool.release(slots)
    w._settle_put = lambda pool, slots, answer: (
        (pool.release(slots), None)[1] if all(c == 0 for c in answer[0]) else "failed"
    )
    w._distrust_store = lambda why: None
    w._warn_rate_limited = lambda *a, **k: None
    w._swa_log_stats = lambda: None
    w.reports = []
    w._swa_tail_report = lambda channel, op, ok: w.reports.append((channel, op, ok))
    return w, ptrs, sizes, obj_bytes


def a_store(flat, pages, units, order, ppo):
    _export, copier, _ptrs, _sizes = make_export(flat, WINDOW, UNITS, order, ppo)
    store_window(flat, copier, pages, units)
    return muse_swa.SwaTailStore(
        StateStoreOperationId(77, 1), b"\xd1" * DIGEST_BYTES, 4096, tuple(units)
    )


PAGES = [7, 3, 20, 11, 15]
UNIT_IDS = [41, 2, 9, 30, 17, 5, 22, 38, 1, 12, 49, 33, 26, 8][:UNITS]


@pytest.mark.parametrize("ppo,window", [(2, 3), (2, 1), (1, 8), (3, 2)])
def test_the_worker_puts_the_objects_the_old_path_put_under_the_keys_it_used(
    worker_env, ppo, window
):
    flat = worker_env
    w, ptrs, sizes, obj_bytes = make_worker(flat, ppo=ppo, window=window)
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], ppo)
    w._swa_tail_job(st, fence=object())
    nobj = -(-WINDOW // ppo)
    keys = muse_swa.tail_keys("ns-test", 1, 4, st.digest, nobj)
    group = muse_swa.tail_group("ns-test", st.digest)
    put_keys = [k for p in w._client.puts for k in p[0]]
    assert put_keys == keys and all(g == group for p in w._client.puts for g in p[1])
    blobs = [b for p in w._client.puts for b in p[2]]
    objects = [
        PAGES[i : i + ppo] + [0] * (ppo - len(PAGES[i : i + ppo]))
        for i in range(0, WINDOW, ppo)
    ]
    assert blobs == [old_pack(flat, ptrs, sizes, obj) for obj in objects]
    # the source is reported once, before the store terminal, and both are successes
    assert [(c, ok) for c, _, ok in w.reports] == [
        (muse_swa.SWA_TAIL_SOURCE_CHANNEL, True),
        (muse_swa.SWA_TAIL_STORED_CHANNEL, True),
    ]
    assert all(op == st.operation for _, op, _ in w.reports)
    assert (
        w._swa_stats["image_saved"] == 1
        and w._swa_stats["put_bytes"] == nobj * obj_bytes
    )


def test_the_host_copies_go_on_the_tail_stream(worker_env, monkeypatch):
    flat = worker_env
    w, *_ = make_worker(flat, ppo=2, window=2)
    forward = SimpleNamespace(wait_event=None)
    side = SimpleNamespace(wait_event=None, wait_stream=None)
    fwd_waits, side_waits, fences, contexts = [], [], [], []
    forward.wait_event = lambda e: fwd_waits.append(e)
    side.wait_stream = lambda s: side_waits.append(s)
    w._pin_in_place_stream = lambda: None
    w._in_place_stream = lambda: forward
    w._swa_tail_stream = lambda: side

    def stream_ctx(stream):
        contexts.append(stream)
        return contextlib.nullcontext()

    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(
        muse_swa.atom_lmcache_staging,
        "fence_submitted_work",
        lambda stream: fences.append(stream),
    )
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)
    fence = object()
    w._swa_tail_job(st, fence=fence)
    # the gather still waits for the step's producer fence on the forward's stream
    assert fwd_waits == [fence]
    # every window's host copies wait for that window's gather on the forward's stream, and are enqueued on the side stream
    assert side_waits and all(s is forward for s in side_waits)
    assert any(s is forward for s in contexts) and any(s is side for s in contexts)
    # the put is host-fenced behind the copies, on the side stream
    assert fences and all(s is side for s in fences)
    assert w._swa_stats["image_saved"] == 1


def test_the_source_is_released_before_the_last_put_not_after(worker_env):
    flat = worker_env
    w, *_ = make_worker(flat, ppo=1, window=2)  # five objects in three windows
    order = []
    real_put = w._client.put

    def put(keys, ptrs, sizes, group_ids=None):
        order.append(("put", len(keys)))
        return real_put(keys, ptrs, sizes, group_ids=group_ids)

    w._client.put = put
    w._swa_tail_report = lambda channel, op, ok: order.append((channel, ok))
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 1)
    w._swa_tail_job(st, fence=object())
    # the last window is gathered (the device stopped reading the units), the lease is handed back, then that window is put
    assert order.index((muse_swa.SWA_TAIL_SOURCE_CHANNEL, True)) == len(order) - 3
    assert order[-2:] == [("put", 1), (muse_swa.SWA_TAIL_STORED_CHANNEL, True)]


@pytest.mark.parametrize(
    "failure", ["put_raises", "refused", "gather_raises", "settle_fails"]
)
def test_a_failing_job_gives_the_lease_back_and_reports_the_tail_not_stored(
    worker_env, failure
):
    flat = worker_env
    kw = {}
    if failure == "put_raises":
        kw["client"] = FakeClient(fail=OSError("down"))
    elif failure == "refused":
        kw["client"] = FakeClient(fail=CallRefused("no"))
    elif failure == "gather_raises":
        kw["fail_at"] = 2
    w, *_ = make_worker(flat, ppo=2, window=1, **kw)
    if failure == "settle_fails":
        w._settle_put = lambda pool, slots, answer: "the put gave up"
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)
    w._swa_tail_job(st, fence=object())
    kinds = [(c, ok) for c, _, ok in w.reports]
    assert (muse_swa.SWA_TAIL_SOURCE_CHANNEL, True) in kinds and kinds[-1] == (
        muse_swa.SWA_TAIL_STORED_CHANNEL,
        False,
    )
    assert sum(c == muse_swa.SWA_TAIL_SOURCE_CHANNEL for c, _ in kinds) == 1
    assert w._swa_stats["image_failed"] == 1 and w._swa_stats["image_saved"] == 0


def test_a_device_that_will_not_fence_after_an_error_does_not_release_the_units(
    worker_env, monkeypatch
):
    flat = worker_env
    w, *_ = make_worker(flat, ppo=2, window=1, fail_at=1)

    def broken(device=None):
        raise RuntimeError("hip error")

    monkeypatch.setattr(torch.cuda, "synchronize", broken)
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)
    w._swa_tail_job(st, fence=object())
    # the read is unconfirmed: no source report (the lease is left to the store report), the tail is reported not stored
    assert [(c, ok) for c, _, ok in w.reports] == [
        (muse_swa.SWA_TAIL_STORED_CHANNEL, False)
    ]


def test_a_worker_that_cannot_read_images_fails_the_tails_it_is_handed_without_touching_the_units(
    worker_env, monkeypatch
):
    flat = worker_env
    w, *_ = make_worker(flat)
    st = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)
    w._swa_export = None
    w._start_swa_tail_stores([st])
    assert [(c, ok) for c, _, ok in w.reports] == [
        (muse_swa.SWA_TAIL_SOURCE_CHANNEL, True),
        (muse_swa.SWA_TAIL_STORED_CHANNEL, False),
    ]
    # a fence that cannot be recorded does the same
    w2, *_ = make_worker(flat)
    w2._swa_store_ex = SimpleNamespace(submit=lambda *a: pytest.fail("a job went out"))
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: (_ for _ in ()).throw(RuntimeError("hip"))
    )
    w2._start_swa_tail_stores([st])
    assert [(c, ok) for c, _, ok in w2.reports] == [
        (muse_swa.SWA_TAIL_SOURCE_CHANNEL, True),
        (muse_swa.SWA_TAIL_STORED_CHANNEL, False),
    ]


def test_a_tail_whose_submit_raised_reads_no_units(
    worker_env, monkeypatch, refuse_next_thread
):
    """`ThreadPoolExecutor.submit` can raise with the job queued. The lease went back then: the units may hold another image by the time it runs."""
    flat = worker_env
    w, *_ = make_worker(flat, ppo=2)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda stream: None)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    refused = a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)
    later = muse_swa.SwaTailStore(
        StateStoreOperationId(78, 2), b"\xd2" * DIGEST_BYTES, 8192, refused.unit_ids
    )
    w._swa_store_ex = None
    refuse_next_thread()
    w._start_swa_tail_stores([refused])
    assert w.reports == [
        (muse_swa.SWA_TAIL_SOURCE_CHANNEL, refused.operation, True),
        (muse_swa.SWA_TAIL_STORED_CHANNEL, refused.operation, False),
    ]
    w.reports.clear()
    w._start_swa_tail_stores([later])
    w._swa_store_ex.shutdown(wait=True)
    assert w.reports == [
        (muse_swa.SWA_TAIL_SOURCE_CHANNEL, later.operation, True),
        (muse_swa.SWA_TAIL_STORED_CHANNEL, later.operation, True),
    ]
    group = muse_swa.tail_group("ns-test", later.digest)
    assert {g for _, groups, _ in w._client.puts for g in groups} == {group}


def test_a_tail_load_whose_submit_raised_writes_no_page(
    monkeypatch, refuse_next_thread
):
    """The load was reported failed, so its pages are written by the prefill or belong to another request."""
    w = muse_swa.MuseSwaMooncakeConnector.__new__(muse_swa.MuseSwaMooncakeConnector)
    w._swa_tail_ex = OffloadExecutor(max_workers=2)
    w._swa_stats, w._swa_log_stats = Counter(), lambda: None
    written, reports = [], []
    w._swa_load_tail = lambda req, sl: written.append(req.req_id) or True
    monkeypatch.setattr(
        muse_swa.MooncakeStoreOffloadConnector,
        "_report_load_terminal",
        lambda self, req, ok: reports.append((req.req_id, ok)),
    )

    def reaper():
        refuse_next_thread()
        for name in ("refused", "later"):
            sl = muse_swa.SwaLoadSpec(b"\xd1" * DIGEST_BYTES, 4096, (3, 4))
            w._report_load_terminal(SimpleNamespace(req_id=name, swa_load=sl), True)

    thread = threading.Thread(target=reaper, name="kv-load-slot-reaper")
    thread.start()
    thread.join(timeout=30)
    w._swa_tail_ex.shutdown(wait=True)
    assert reports == [("refused", False), ("later", True)]
    assert written == ["later"]


class HeldGets:
    """A Store client whose gets stay inside until `go_on`, and which notes a close under one of them."""

    master_server_addr = "10.0.0.1:26051"

    def __init__(self):
        self.go_on = threading.Event()
        self.inside, self.gets, self.closes = [], [], []  # what each close met inside

    def register(self, ptr, nbytes):
        pass

    def unregister(self, ptr):
        pass

    def exists(self, keys):
        return [0] * len(keys)

    def get(self, keys, ptrs, sizes):
        self.gets.append(keys)
        self.inside.append(keys)
        assert self.go_on.wait(30)
        self.inside.remove(keys)
        return list(sizes)

    def close(self):
        self.closes.append(list(self.inside))


@pytest.fixture(
    params=[muse_swa.MuseSwaMooncakeConnector, muse_swa.MuseSwaStateConnector]
)
def tcp_worker(request, worker_env, monkeypatch):
    """A real worker as registration leaves it over tcp: a slot pool, a slot reaper, and `HeldGets`. `hand_over` ends a load as the load thread does."""
    extra = {
        "mooncake_store.master": HeldGets.master_server_addr,
        "mooncake_store.metadata": "http://10.0.0.1:26080/metadata",
        "mooncake_store.local_hostname": "10.0.0.2",
        "mooncake_store.protocol": "tcp",
        "mooncake_store.chunk_tokens": 8,
    }
    w = request.param(engine_config("mooncake_store", extra))
    w._client, w._gpu_connector = HeldGets(), FakeGPUConnector()
    w._pool = TransferSlotPool(
        device="cpu", chunk_bytes=64, save_bytes=8192, load_bytes=8192, client=w._client
    )
    w._namespace, w._rank, w._world = "ns-test", 0, 1
    w._swa_pages_per_object, w._swa_object_bytes = 2, 64
    w._codec = SimpleNamespace(device=torch.device("cpu"))
    w._in_place_stream, w._swa_unpack = lambda: None, lambda stage, objects: None
    reaper = w._load_reaper = _LoadSlotReaper("test", torch.device("cpu"))
    w.terminals = []
    monkeypatch.setattr(
        muse_swa.MooncakeStoreOffloadConnector,
        "_report_load_terminal",
        lambda self, req, ok: self.terminals.append((req.req_id, ok)),
    )

    def hand_over(name, synchronize=lambda: None):
        sl = muse_swa.SwaLoadSpec(b"\xd1" * DIGEST_BYTES, 4096, (3, 4))
        req = SimpleNamespace(
            req_id=name, swa_load=sl, load_operation=LoadOperationId(name, 0)
        )
        reaper.submit_after(
            SimpleNamespace(synchronize=synchronize),
            lambda ok: w._report_load_terminal(req, ok),
        )

    client, w.hand_over = w._client, hand_over
    yield w
    client.go_on.set()
    w.close()


def _tail_load_threads():
    return [t for t in threading.enumerate() if t.name.startswith("swa-tail-load")]


def test_close_waits_for_the_tail_loads_before_it_closes_the_client(tcp_worker):
    """Three on a pool of two threads: the one still queued counts too."""
    w, client = tcp_worker, tcp_worker._client
    for name in ("a", "b", "c"):
        w.hand_over(name)
    wait_until(
        lambda: len(client.inside) == len(_tail_load_threads()) == 2,
        "two tail loads inside their gets",
    )
    closer = threading.Thread(target=w.close)
    closer.start()
    closer.join(timeout=0.3)  # time enough to close the client under the gets
    assert client.closes == [] and closer.is_alive()
    client.go_on.set()
    closer.join(timeout=30)
    assert client.closes == [[]] and not closer.is_alive()
    assert len(client.gets) == 3
    assert sorted(w.terminals) == [("a", True), ("b", True), ("c", True)]
    assert _tail_load_threads() == []


def test_a_load_that_ends_while_close_drains_the_reaper_still_gets_its_tail(tcp_worker):
    w, client, unpacked = tcp_worker, tcp_worker._client, threading.Event()
    client.go_on.set()
    w.hand_over("a", unpacked.wait)
    closer = threading.Thread(target=w.close)
    closer.start()
    closer.join(timeout=0.3)  # `close` is at the reaper by now
    unpacked.set()
    closer.join(timeout=30)
    assert w.terminals == [("a", True)] and client.closes == [[]]


def test_a_tail_handed_over_after_close_is_reported_failed_once(tcp_worker):
    """By a reaper that outlived `close`'s wait for it."""
    w, client = tcp_worker, tcp_worker._client
    w._load_reaper, reaper = None, w._load_reaper
    w.close()
    w.close()
    assert client.closes == [[]] and _tail_load_threads() == []
    w.hand_over("late")
    assert reaper.close()
    assert w.terminals == [("late", False)] and client.gets == []
    assert _tail_load_threads() == []


def test_another_call_inside_the_client_still_keeps_it_open(tcp_worker):
    w, client = tcp_worker, tcp_worker._client
    w._taint_marker = SimpleNamespace(close=lambda: False)
    w.close()
    assert client.closes == []


def test_a_steps_tails_and_saves_share_its_one_producer_fence(worker_env, monkeypatch):
    flat = worker_env
    w, *_ = make_worker(flat, cls=muse_swa.MuseSwaStateConnector)
    submitted, others, fences = [], [], []

    class Event:
        def record(self, stream):
            fences.append(self)

    class Inline:
        def submit(self, fn, *args):
            submitted.append(args)
            return fn(*args)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    w._swa_store_ex = Inline()
    w._do_load, w._source_read_window_s = False, 60.0
    w._track_job, w._remove_queue = lambda *a: None, ()
    w._save_executor = SimpleNamespace(
        submit=lambda *a, producer_event: others.append(producer_event)
    )
    w._state_tier = SimpleNamespace(
        submit_store=lambda op, units, event, deadline: others.append(event)
    )
    stores = [a_store(flat, PAGES, UNIT_IDS, ORDERS[1], 2)]
    stores.append(
        muse_swa.SwaTailStore(
            StateStoreOperationId(78, 2), b"\xd2" * DIGEST_BYTES, 8192, tuple(UNIT_IDS)
        )
    )
    for step in (0, 1):
        meta = muse_swa.MuseSwaOffloadMetadata()
        meta.swa_tail_stores = list(stores)
        # a chunk save and the draft ring's image, in the same step
        meta.requests.append(LMCacheReqMeta("r", [], [], save_spec=SaveSpec(0)))
        meta.state_stores = [(StateStoreOperationId(79, step), (4, 5))]
        w.start_load_kv(meta)
        assert len(fences) == step + 1, "one event a step, and a new one each step"
        assert [a[0] for a in submitted] == stores and len(others) == 2
        assert {a[1] for a in submitted} == set(others) == {fences[step]}
        submitted.clear()
        others.clear()
    assert len(w._client.puts) >= 4


def test_the_metadata_carries_the_stores_as_work():
    meta = muse_swa.MuseSwaOffloadMetadata()
    assert not meta.has_work()
    meta.swa_tail_stores.append(
        muse_swa.SwaTailStore(
            StateStoreOperationId(1, 1), b"\x01" * DIGEST_BYTES, 256, (1, 2)
        )
    )
    assert meta.has_work()
    assert muse_swa.MuseSwaScheduler._step_meta_type is muse_swa.MuseSwaOffloadMetadata
    # a plain metadata (no field) is read as no stores by the worker
    assert getattr(SimpleNamespace(), "swa_tail_stores", None) is None


def test_the_flag_defaults_on_and_turns_off():
    import argparse

    from atom.model_engine.arg_utils import EngineArgs

    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    assert parser.parse_args(["--model", "m"]).swa_tail_from_image is True
    assert (
        parser.parse_args(
            ["--model", "m", "--no-swa-tail-from-image"]
        ).swa_tail_from_image
        is False
    )
    from atom.config import Config

    assert Config.__dataclass_fields__["swa_tail_from_image"].default is True
