# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The state tier's gather and scatter are built and loaded when the tier is
(`StagedTransfer.warm`), in the geometry its stores and loads take.

On a production PP producer the last stage, which holds the DSpark draft's rings,
built ``_pack_chunk_major_kernel`` at its first checkpoint store and
``_unpack_chunk_major_kernel`` at its first load, each on a tier thread holding
the GIL against the forward thread. Each is keyed on its segment count, a
constexpr: an image's PAGE-unit segments for a store, a slot's state views for
a load. Ported from the P/D fork; the kernel
stub below counts the builds this tree's tests have no JIT counter for.
"""

from __future__ import annotations

import ctypes
import sys
import types

import numpy as np
import torch

from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer

UNITS, REGIONS, UNIT = 3, 2, 64


class _Kernels:
    """`triton_kv_staging`'s launchers, each launch keyed by its kernel and
    NUM_SEGMENTS (a build the first time a key launches); the scatter moves
    the bytes, so a round trip can be checked."""

    def __init__(self):
        self.built: set[tuple[str, int]] = set()
        self.built_serving: list[tuple[str, int]] = []
        self.serving = False
        self.prepared = 0

    def _launch(self, kernel, segments):
        key = (kernel, segments)
        if key not in self.built:
            self.built.add(key)
            if self.serving:
                self.built_serving.append(key)

    def module(self):
        module = types.ModuleType("atom.kv_transfer.offload.dense.triton_kv_staging")

        def prepare_segment_gather(sizes, device):
            self.prepared += 1
            return types.SimpleNamespace(
                nbytes=int(np.sum(sizes)), n=len(sizes), sizes=list(sizes)
            )

        def fused_pack_segments(prepared, ptrs, device_buf):
            self._launch("_pack_chunk_major_kernel", prepared.n)

        def fused_pack_chunk_major(segments, seg_bytes, counts, ids, device_buf):
            self._launch("_pack_chunk_major_kernel", len(segments))

        def fused_unpack_chunk_major(device_buf, segments, seg_bytes, counts, ids):
            self._launch("_unpack_chunk_major_kernel", len(segments))
            at = 0
            for seg, n in zip(segments, seg_bytes):
                seg.reshape(-1).view(torch.uint8).copy_(device_buf[at : at + n])
                at += n

        def fused_unpack_segments(prepared, ptr_device, device_buf):
            self._launch("_unpack_chunk_major_kernel", prepared.n)
            at = 0
            for ptr, n in zip(ptr_device.tolist(), prepared.sizes):
                ctypes.memmove(ptr, device_buf[at:].data_ptr(), n)
                at += n

        module.prepare_segment_gather = prepare_segment_gather
        module.fused_pack_segments = fused_pack_segments
        module.fused_pack_chunk_major = fused_pack_chunk_major
        module.fused_unpack_chunk_major = fused_unpack_chunk_major
        module.fused_unpack_segments = fused_unpack_segments
        return module


class _Rings:
    """A draft window's state: an image is read from its PAGE units as segments
    (`page_unit_segments`), and loaded into a slot's two ring planes."""

    def __init__(self):
        g = torch.Generator().manual_seed(7)
        self.slots = torch.randint(0, 256, (4, 2, UNIT * UNITS), generator=g)
        self.slots = self.slots.to(torch.uint8)

    def page_unit_segments(self, unit_ids):
        ptrs = [1000 * u + r for u in unit_ids for r in range(REGIONS)]
        return np.asarray(ptrs, np.int64), np.full(len(ptrs), UNIT, np.int64)

    def state_entry_views(self, slot):
        return [self.slots[slot, 0], self.slots[slot, 1]]


class _Kda(_Rings):
    """Kimi-K3's state: an image read as unit views, one per (unit, region)."""

    def __init__(self):
        super().__init__()
        self.units = torch.zeros((8, REGIONS, UNIT), dtype=torch.uint8)

    page_unit_segments = None

    def page_unit_views(self, unit_ids):
        return [self.units[u, r] for u in unit_ids for r in range(REGIONS)]


def _stub(monkeypatch) -> _Kernels:
    kernels = _Kernels()
    module = kernels.module()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return kernels


def test_no_store_or_load_builds_while_serving_and_no_state_moves(monkeypatch):
    kernels = _stub(monkeypatch)
    rings, entry = _Rings(), 2 * UNIT * UNITS
    staged = StagedTransfer(torch.device("cpu"), staging_buffer_bytes=entry)
    slot0 = rings.slots[0].clone()

    staged.warm(rings, range(UNITS), entry)
    assert torch.equal(rings.slots[0], slot0)  # its state went through unchanged
    kernels.serving = True

    lane = types.SimpleNamespace(tensor=torch.zeros(entry, dtype=torch.uint8))
    staged.pack_segments(*rings.page_unit_segments([9, 4, 7]), lane)  # a store
    staged.scatter_on(lane.tensor, rings.state_entry_views(2), None)  # a load
    staged.unpack(lane, rings.state_entry_views(1))  # a waited-for load
    assert kernels.built_serving == []
    assert kernels.built == {
        ("_pack_chunk_major_kernel", UNITS * REGIONS),
        ("_unpack_chunk_major_kernel", 2),
    }


def test_a_queued_scatter_takes_its_geometry_from_warm(monkeypatch):
    """`scatter_on`, a Store load's: its metadata comes from warm, whichever
    thread loads, and a load uploads only the slot's addresses."""
    kernels = _stub(monkeypatch)
    rings, entry = _Rings(), 2 * UNIT * UNITS
    staged = StagedTransfer(torch.device("cpu"), staging_buffer_bytes=entry)
    staged.warm(rings, range(UNITS), entry)
    built = kernels.prepared

    image = torch.arange(entry, dtype=torch.int64).to(torch.uint8)
    owner = staged.scatter_on(image, rings.state_entry_views(3), None)
    assert kernels.prepared == built
    assert torch.equal(rings.slots[3].reshape(-1), image)
    # What the kernel reads besides the image: the slot's addresses.
    _host, device = owner
    assert device.tolist() == [v.data_ptr() for v in rings.state_entry_views(3)]


def test_a_state_read_as_unit_views_warms_the_same_two(monkeypatch):
    kernels = _stub(monkeypatch)
    kda, entry = _Kda(), 2 * UNIT * UNITS
    staged = StagedTransfer(torch.device("cpu"), staging_buffer_bytes=entry)
    staged.warm(kda, range(UNITS), entry)
    assert kernels.built == {
        ("_pack_chunk_major_kernel", UNITS * REGIONS),
        ("_unpack_chunk_major_kernel", 2),
    }
