# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Store offload's PAGE copy kernels are built and loaded at registration, in
every form a transfer of the pool's chunk geometry takes (`page_copy_variants`,
`KVStoreOffloadConnector._warm_copies`).

Otherwise each stage builds its gather at its first save and its scatter at its
first Store load, on the thread that copies, holding the GIL against the
forward thread. A MiniMax-M3.1-Flash stage's 2,488,320-byte chunk (one
128-token block) sits in a 2,490,368-byte slot, so it packs and restores strided
with one item a chunk; a chunk that fills its slots copies unstrided.
"""

from __future__ import annotations

import logging
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from test_dsv4_page_slot_triton import _triton_page_slot_cpu_contract

from atom.kv_transfer.offload.kv_store.pool import TransferSlotPool
from atom.kv_transfer.offload.kv_store.worker import (
    KVStoreOffloadConnector,
    page_copy_variants,
)

# (bytes a block, blocks a chunk) of one PP stage's Store chunk.
FLASH = (2488320, 1)  # M3.1-Flash: one 128-token block a 128-token chunk, padded
FILLED = (41472, 16)  # 663,552 bytes: fills its 4096-aligned slot
PADDED = (46656, 16)  # 746,496 bytes in a 749,568-byte slot


class _Client:
    def register(self, ptr, size):
        pass


def _pool(geometry, slots=4):
    bytes_per_block, blocks_per_chunk = geometry
    chunk = bytes_per_block * blocks_per_chunk
    stride = -(-chunk // 4096) * 4096
    return TransferSlotPool(
        device="cpu",
        chunk_bytes=chunk,
        save_bytes=slots * stride,
        load_bytes=slots * stride,
        client=_Client(),
    )


def _variants(pool, blocks_per_chunk, *, in_place=True, strided=True):
    return page_copy_variants(
        in_place=in_place,
        strided=strided,
        slot_stride=pool.slot_stride,
        chunk_bytes=pool.chunk_bytes,
        blocks_per_chunk=blocks_per_chunk,
    )


def test_the_pool_geometry_names_the_copies_it_takes():
    filled, padded, flash = _pool(FILLED), _pool(PADDED), _pool(FLASH)
    assert filled.slot_stride == filled.chunk_bytes == 663552
    assert (padded.chunk_bytes, padded.slot_stride) == (746496, 749568)
    assert (flash.chunk_bytes, flash.slot_stride) == (2488320, 2490368)
    # Slots that are no run go through the connector's staging buffer.
    assert _variants(filled, 16) == [("staging", 1, None), ("pool", 1, None)]
    assert _variants(padded, 16) == [("staging", 1, None), ("pool", 16, 749568)]
    assert _variants(flash, 1) == [("staging", 1, None), ("pool", 1, 2490368)]
    assert _variants(padded, 16, strided=False) == [("staging", 1, None)]
    assert _variants(filled, 16, in_place=False) == [("staging", 1, None)]


class _Compiled:
    def __init__(self, jit, binary):
        self.jit, self.hash, self.loaded = jit, binary, False

    def _init_handles(self):
        if not self.loaded:
            self.loaded = True
            self.jit.events[("load", self.jit.phase)] += 1


class _Jit:
    """A Triton JIT function as it keys and loads: per argument a tensor's dtype,
    16-byte divisibility and 32-bit pointer range, an int's 1 / multiple of 16 /
    neither, constexprs and options; built by `warmup` or a launch, loaded by a
    binary's first launch or `_init_handles`."""

    def __init__(self, name, events):
        self.name, self.events, self.cache = name, events, {}
        self.phase = "warmup"

    @staticmethod
    def _one(arg):
        if isinstance(arg, torch.Tensor):
            storage = arg.untyped_storage().size()
            return (str(arg.dtype), arg.data_ptr() % 16 == 0, storage < 2**31)
        if isinstance(arg, int):
            return 1 if arg == 1 else ("D" if arg % 16 == 0 else "i32")
        return type(arg).__name__

    def _compiled(self, args, kwargs):
        key = (tuple(self._one(a) for a in args), tuple(sorted(kwargs.items())))
        if key not in self.cache:
            self.cache[key] = _Compiled(self, f"{self.name}#{len(self.cache)}")
            self.events[("build", self.phase)] += 1
        return self.cache[key]

    def warmup(self, *args, grid, **kwargs):
        return self._compiled(args, kwargs)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self._compiled(args, kwargs)._init_handles()


def _plan(module, bytes_per_block):
    def small(dtype):
        return torch.zeros(4, dtype=dtype)

    return module._DeviceRegionPlan(
        region_base=small(torch.int64),
        region_total_bytes=small(torch.int64),
        region_unit_bytes=small(torch.int64),
        tile_region=small(torch.int32),
        tile_unit_offset=small(torch.int64),
        tile_output_offset=small(torch.int64),
        tile_valid_bytes=small(torch.int32),
        bytes_per_item=bytes_per_block,
        item_count=64,
        device=torch.device("cpu"),
        reverse=False,
    )


@pytest.mark.parametrize("geometry", [FLASH, FILLED, PADDED])
def test_no_copy_a_transfer_makes_builds_or_loads_while_serving(monkeypatch, geometry):
    bytes_per_block, blocks_per_chunk = geometry
    module = _triton_page_slot_cpu_contract()
    events: Counter = Counter()
    gather = _Jit("_gather_region_items_kernel", events)
    scatter = _Jit("_scatter_region_items_kernel", events)
    monkeypatch.setattr(module, "_gather_region_items_kernel", gather)
    monkeypatch.setattr(module, "_scatter_region_items_kernel", scatter)
    pool = _pool(geometry)
    plan = _plan(module, bytes_per_block)
    staging_bytes = 4 * pool.chunk_bytes

    # Registration: what `_warm_copies` hands the codec for each variant.
    slots = pool.acquire_run("save", 1)
    for kind, per_chunk, stride in _variants(pool, blocks_per_chunk):
        buffer = (
            pool.strided_view(slots)
            if kind == "pool"
            else torch.empty(staging_bytes, dtype=torch.uint8)
        )
        for is_gather in (True, False):
            module.warm_region_items(
                plan,
                buffer,
                gather=is_gather,
                items_per_chunk=per_chunk,
                chunk_stride_bytes=stride,
            )
    pool.release(slots)
    gather.phase = scatter.phase = "serving"

    # Serving: an in-place save and load on a run of slots, as `_copy_in_place`
    # makes them, and a staged one through a staging buffer's head.
    run = pool.acquire_run("load", 2)
    view = pool.strided_view(run)
    items = 2 * blocks_per_chunk
    ids = torch.arange(items, dtype=torch.int64)
    if pool.slot_stride == pool.chunk_bytes:
        geometry_kwargs = {}
    else:
        geometry_kwargs = {
            "items_per_chunk": blocks_per_chunk,
            "chunk_stride_bytes": pool.slot_stride,
        }
    for copy in (
        module._gather_region_items_unchecked,
        module._scatter_region_items_unchecked,
    ):
        copy(
            plan,
            tuple(range(items)),
            view,
            buffer_offset=0,
            stream=None,
            prepared_item_ids=ids,
            **geometry_kwargs,
        )
        staging = torch.empty(staging_bytes, dtype=torch.uint8)
        copy(
            plan,
            (5, 6, 7),
            staging[: 3 * bytes_per_block],
            buffer_offset=0,
            stream=None,
        )
    assert events[("build", "serving")] == 0
    assert events[("load", "serving")] == 0
    assert events[("build", "warmup")] == len(gather.cache) + len(scatter.cache)
    assert events[("load", "warmup")] == events[("build", "warmup")]


class _Codec:
    device = SimpleNamespace(type="cuda")
    supports_strided_pack = supports_strided_restore = True

    def __init__(self, calls, fail=False):
        self.calls, self.fail = calls, fail

    def warm_page_copies(self, buffer, *, items_per_chunk, chunk_stride_bytes):
        if self.fail:
            raise RuntimeError("no Triton here")
        self.calls.append((buffer.numel(), items_per_chunk, chunk_stride_bytes))
        return True


def _bare_worker(codec, *, chunk_size, virtual_block_size):
    worker = KVStoreOffloadConnector.__new__(KVStoreOffloadConnector)
    worker._codec = codec
    worker._in_place = True
    worker.chunk_size, worker.virtual_block_size = chunk_size, virtual_block_size
    return worker


def test_registration_warms_each_variant_on_the_codec():
    calls = []
    worker = _bare_worker(_Codec(calls), chunk_size=256, virtual_block_size=16)
    pool = _pool(PADDED)
    worker._warm_copies(pool, SimpleNamespace(gpu_staging_buffer_bytes=1 << 20))
    assert calls == [(1 << 20, 1, None), (pool.chunk_bytes, 16, 749568)]
    # The slot it borrowed is free again.
    assert len(pool.acquire_run("save", pool.capacity("save"))) == 4


def test_registration_warms_the_flash_geometry_strided_one_item_a_chunk(caplog):
    calls = []
    worker = _bare_worker(_Codec(calls), chunk_size=128, virtual_block_size=128)
    pool = _pool(FLASH)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._warm_copies(pool, SimpleNamespace(gpu_staging_buffer_bytes=1 << 20))
    assert calls == [(1 << 20, 1, None), (pool.chunk_bytes, 1, 2490368)]
    assert "staging(items=1, stride=None), pool(items=1, stride=2490368)" in (
        caplog.text
    )


def test_a_warmup_that_fails_is_logged_and_returns_its_slot(caplog):
    worker = _bare_worker(_Codec([], fail=True), chunk_size=128, virtual_block_size=128)
    pool = _pool(FLASH)
    worker._warm_copies(pool, SimpleNamespace(gpu_staging_buffer_bytes=1 << 20))
    assert "could not be warmed" in caplog.text
    assert len(pool.acquire_run("save", pool.capacity("save"))) == 4


def test_a_codec_off_the_gpu_warms_nothing():
    calls = []
    codec = _Codec(calls)
    codec.device = SimpleNamespace(type="cpu")
    worker = _bare_worker(codec, chunk_size=128, virtual_block_size=128)
    worker._warm_copies(_pool(FLASH), SimpleNamespace(gpu_staging_buffer_bytes=1))
    assert calls == []
