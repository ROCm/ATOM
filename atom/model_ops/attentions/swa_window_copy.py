# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The device side of the SWA window checkpoint: scatter window pages into PAGE units, gather them back.

A checkpoint image is the bytes of `window_blocks` pages of the window pool in window order, page major and region minor (every page is one
entry of each layer's field region, `layer_major_page_unit_regions`), cut into `units` PAGE units, each of which is one entry of each of the
paged pool's regions.  The two streams are not the same shape (a unit holds the full-attention layers' bytes of a block, a page the sliding
layers'), so the copy is the intersection of the two segmented streams, one descriptor row per span: `plan_segmented_copy`, the same planner
and kernel that move a GDN or DeepSeek-V4 state between its slot and PAGE units.  Only the source differs: where a state's slot is a base
address, the source of a window is a list of pages.

Stores and restores of one batch are two launches, stores first.  A restore may write a page that a store of the same batch reads (the page of
a request that finished, taken for the window of one that resumes), and the spans of one launch have no order between them.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Iterable, Sequence

import numpy as np
import torch

from atom.model_engine.swa_window import SwaWindowManager
from atom.model_engine.swa_window_checkpoint import WindowRestoreOp, WindowStoreOp

from .pool_layout.layer_major_page_unit_geometry import (
    layer_major_page_unit_bases,
    layer_major_page_unit_regions,
    layer_major_page_unit_stream_sizes,
)
from .pool_layout.paged_state_copy import (
    DescriptorStaging,
    SegmentedCopyPlan,
    _tiling,
    launch_copy_descriptor,
    plan_segmented_copy,
)

logger = logging.getLogger("atom")

#: Seconds between the copier's own report line (what the window copies cost the forward's stream)
_REPORT_EVERY_S = 120.0

#: Descriptor buffers the copier rotates over, so that a launch never waits for the upload of the one before it
_STAGING_SLOTS = 4


def window_image_geometry(
    swa_regions: tuple[np.ndarray, np.ndarray],
    page_regions: tuple[np.ndarray, np.ndarray],
    window_blocks: int,
    units: int,
    image_bytes: int,
) -> SegmentedCopyPlan:
    """The copy plan of one image: `window_blocks` window pages (page major, region minor) against `units` PAGE units.

    Raises if the image is not exactly the window's pages, or does not fit the units: either is a spec the two pools were not sized by.
    """
    swa_stride = swa_regions[1]
    if int(swa_stride.sum()) * window_blocks != image_bytes:
        raise ValueError(
            f"a window of {window_blocks} pages is {int(swa_stride.sum()) * window_blocks} B, not the {image_bytes} B the spec names"
        )
    if int(page_regions[1].sum()) * units < image_bytes:
        raise ValueError(
            f"{units} PAGE units hold {int(page_regions[1].sum()) * units} B, less than the {image_bytes} B image"
        )
    return plan_segmented_copy(
        np.tile(swa_stride, window_blocks),
        layer_major_page_unit_stream_sizes(page_regions, units),
        image_bytes,
    )


def window_source_bases(
    swa_regions: tuple[np.ndarray, np.ndarray], pages: Sequence[Sequence[int]]
) -> np.ndarray:
    """`[image, segment]` address of every window-pool segment of the images whose pages are `pages`, in the order `window_image_geometry`
    cut the source stream: page major, region minor."""
    base, stride = swa_regions
    ids = np.asarray(pages, dtype=np.int64)
    return (base[None, None, :] + ids[:, :, None] * stride[None, None, :]).reshape(
        len(ids), -1
    )


def window_descriptor(
    plan: SegmentedCopyPlan,
    swa_regions: tuple[np.ndarray, np.ndarray],
    page_regions: tuple[np.ndarray, np.ndarray],
    ops: Sequence[WindowStoreOp | WindowRestoreOp],
    storing: bool,
    out: np.ndarray,
) -> None:
    """Fill `out` (`len(ops) * plan.num_spans` rows of source, destination, length) with the copies of `ops`: window pages to PAGE units when
    `storing`, the other way round when not."""
    plan.write_descriptor(
        out,
        window_source_bases(swa_regions, [op.pages for op in ops]),
        layer_major_page_unit_bases(page_regions, [op.unit_ids for op in ops]),
        forward=storing,
    )


class SwaWindowCopier:
    """Executes the window stores and restores of a batch over the window pool's and the paged pool's regions."""

    def __init__(
        self,
        window_pools: Iterable,
        page_pools: Iterable,
        spec,
        window_blocks: int,
        max_ops: int,
        device: torch.device,
        num_window_pages: int,
        num_units: int,
    ):
        self.spec = spec
        self.window_blocks = window_blocks
        self.units = spec.units_per_checkpoint
        self.num_window_pages = num_window_pages
        self.num_units = num_units
        self.device = device
        self._window_pools = list(window_pools)
        self._page_pools = list(page_pools)
        regions = self._regions()
        self.plan = window_image_geometry(
            *regions, window_blocks, self.units, spec.image_bytes
        )
        # ops per descriptor: the staging holds this many images of `num_spans` rows
        self.max_ops = max(1, int(max_ops))
        self._staging = DescriptorStaging(self.max_ops * self.plan.num_spans, device)
        self._next_slot = 0
        # what the copies cost (`_poll_timers`)
        self._timers: deque = deque()
        self._reported_at = time.monotonic()
        self.stats_batches = 0
        self.stats_stores = 0
        self.stats_restores = 0
        self.stats_device_ms = 0.0
        self.stats_host_s = 0.0

    def _regions(self):
        return (
            layer_major_page_unit_regions(self._window_pools),
            layer_major_page_unit_regions(self._page_pools),
        )

    def _validate(self, op) -> None:
        spec = self.spec
        if op.layout_id != spec.layout_id:
            raise RuntimeError(
                f"window checkpoint layout mismatch: op {op.layout_id!r} against this worker's {spec.layout_id!r}"
            )
        if op.total_bytes != spec.op_bytes:
            raise RuntimeError(
                f"a window image is {spec.op_bytes} B but the op names {op.total_bytes}"
            )
        if len(op.pages) != self.window_blocks:
            raise RuntimeError(
                f"a window is {self.window_blocks} pages but the op names {len(op.pages)}"
            )
        if len(op.unit_ids) != self.units:
            raise RuntimeError(
                f"a window image takes {self.units} PAGE units but the op names {len(op.unit_ids)}"
            )
        if any(
            page < SwaWindowManager.NULL_PAGE or page >= self.num_window_pages
            for page in op.pages
        ):
            raise RuntimeError("window checkpoint page is out of range")
        if any(unit < 0 or unit >= self.num_units for unit in op.unit_ids):
            raise RuntimeError("window checkpoint PAGE unit is out of range")

    def execute(
        self, stores: Sequence[WindowStoreOp], restores: Sequence[WindowRestoreOp]
    ) -> None:
        host_start = time.perf_counter()
        timed = self.device.type == "cuda"
        if timed:
            begin = torch.cuda.Event(enable_timing=True)
            begin.record()
        for ops, storing in ((stores, True), (restores, False)):
            for op in ops:
                self._validate(op)
            for i in range(0, len(ops), self.max_ops):
                self._launch(ops[i : i + self.max_ops], storing)
        self.stats_host_s += time.perf_counter() - host_start
        self.stats_batches += 1
        self.stats_stores += len(stores)
        self.stats_restores += len(restores)
        if timed:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._timers.append((begin, end))
        self._poll_timers()

    def _poll_timers(self) -> None:
        """Add up the device time of the copies that have finished (never waits: an event the stream has not reached yet is read at a later batch)
        and say what the copies of the last `_REPORT_EVERY_S` cost the forward's stream: they run on it, before the forward, so this is time the
        forward did not have."""
        timers = self._timers
        while timers and timers[0][1].query():
            begin, end = timers.popleft()
            self.stats_device_ms += begin.elapsed_time(end)
        now = time.monotonic()
        if now - self._reported_at >= _REPORT_EVERY_S:
            self._reported_at = now
            logger.info(
                "[SWA-COPY] window copies on the forward stream: %d batches, %d stores, %d restores, device %.1f ms in all (%.3f ms a batch), host %.1f ms in all",
                self.stats_batches,
                self.stats_stores,
                self.stats_restores,
                self.stats_device_ms,
                self.stats_device_ms / max(1, self.stats_batches),
                self.stats_host_s * 1e3,
            )

    def _launch(self, ops, storing: bool, warm: bool = False) -> None:
        swa_regions, page_regions = self._regions()
        per_op = self.plan.num_spans
        slot = self._next_slot
        self._next_slot = (slot + 1) % _STAGING_SLOTS
        rows = self._staging.rows(slot)[: len(ops) * per_op]
        window_descriptor(self.plan, swa_regions, page_regions, ops, storing, rows)
        if warm:
            # a copy onto itself: the kernel is compiled and the staging allocated, no byte changes
            rows[:, 1] = rows[:, 0]
        launch_copy_descriptor(self._staging.upload(slot, len(rows)), self.plan)

    def warm(self) -> None:
        """Compile the copy kernel and allocate the staging before serving, copying the scratch page onto itself."""
        op = WindowStoreOp(
            (SwaWindowManager.NULL_PAGE,) * self.window_blocks,
            (0,) * self.units,
            self.spec.op_bytes,
            self.spec.layout_id,
        )
        self._launch([op], True, warm=True)

    def export(self) -> SwaWindowExport:
        """The reader of this copier's images for the offload worker (`SwaWindowExport`; bind it to the tail codec before use)."""
        return SwaWindowExport(self)


def select_spans(plan: SegmentedCopyPlan, keep: np.ndarray) -> SegmentedCopyPlan:
    """The plan of the spans `keep` (a boolean mask over them) only, segment numbers unchanged.

    A reader of part of an image (`SwaWindowExport`: the objects of one Store window) describes just those spans; its descriptor is filled from the same
    `src_bases` / `dst_bases` rows as the whole image's, indexed by the same segment numbers.
    """
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != plan.length.shape:
        raise ValueError("a span mask must name every span of the plan")
    length = plan.length[keep]
    span_of_tile, tile_start = _tiling(length)
    return SegmentedCopyPlan(
        src_seg=plan.src_seg[keep],
        src_off=plan.src_off[keep],
        dst_seg=plan.dst_seg[keep],
        dst_off=plan.dst_off[keep],
        length=length,
        span_of_tile=span_of_tile,
        tile_start=tile_start,
    )


class SwaWindowExportMismatch(RuntimeError):
    """The Store tail codec's segments are not the window pool's regions: the image cannot be read out as tail objects."""


class SwaWindowExport:
    """Reads a window image out of its PAGE units as the objects of a Store tail, without a copy of the window in the SWA pool in between.

    A tail object is `pages_per_object` window pages packed by `DenseKVByteCodec` (muse_swa.py): segment major, page minor,
    `[seg0: page 0 | page 1 | ..][seg1: ..]`, where the segments are the SWA tensors of the offload codec and a segment is one region of the
    window pool.  The image is the same pages' bytes page major and region minor, cut over `units` PAGE units (`window_image_geometry`).  Both are
    cuts of the same bytes, so the spans of the image's plan (window page, region <-> unit, region) need only a different address on the window side:
    where the restore writes the page `p` region `r`, this writes the byte `object(p) * object_bytes + prefix[seg(r)] * ppo + (p % ppo) *
    seg_bytes[seg(r)]` of a staging buffer.  The kernel and the descriptor builder are the checkpoint copies' (`launch_copy_descriptor`).

    `bind` matches the window pool's regions to the codec's segments by base address and size; anything that does not match raises
    `SwaWindowExportMismatch`, because the bytes it would write are not a tail the old reader can unpack.  The geometry is read-only after `bind`; the
    descriptor staging and its launch are under one lock (the offload worker's threads share them).
    """

    def __init__(self, copier: SwaWindowCopier):
        self._copier = copier
        self._swa_regions, self._page_regions = copier._regions()
        self._lock = threading.Lock()
        self._bound = False
        self._ppo = 0
        self._obj_bytes = 0
        self._stage_off: np.ndarray | None = None
        self._page_of_span: np.ndarray | None = None
        self._subplans: dict[tuple[int, int], object] = {}
        self._staging: DescriptorStaging | None = None
        self._next_slot = 0

    @property
    def window_blocks(self) -> int:
        return self._copier.window_blocks

    @property
    def units(self) -> int:
        return self._copier.units

    @property
    def layout_id(self) -> str:
        return self._copier.spec.layout_id

    @property
    def bound(self) -> bool:
        return self._bound

    def bind(self, segment_ptrs, segment_block_bytes, pages_per_object: int) -> None:
        """Match the codec's `segment_ptrs` / `segment_block_bytes` (base address and bytes of one page of each segment, in the codec's order) to the
        window pool's regions, and lay the objects of `pages_per_object` pages out in the order the codec packs them.
        """
        base, stride = self._swa_regions
        ptrs = [int(p) for p in segment_ptrs]
        sizes = [int(s) for s in segment_block_bytes]
        ppo = int(pages_per_object)
        if ppo < 1 or len(ptrs) != len(sizes):
            raise SwaWindowExportMismatch("bad tail object geometry")
        by_ptr = {p: i for i, p in enumerate(ptrs)}
        if len(by_ptr) != len(ptrs):
            raise SwaWindowExportMismatch("two codec segments share a base address")
        seg_of_region = []
        for r in range(len(base)):
            s = by_ptr.get(int(base[r]))
            if s is None or sizes[s] != int(stride[r]):
                raise SwaWindowExportMismatch(
                    f"window region {r} (base {int(base[r]):#x}, {int(stride[r])} B a page) is no segment of the tail codec"
                )
            seg_of_region.append(s)
        if sorted(seg_of_region) != list(range(len(ptrs))):
            raise SwaWindowExportMismatch(
                f"the tail codec has {len(ptrs)} segments, the window pool {len(base)} regions: not one for one"
            )
        prefix = np.cumsum([0] + sizes[:-1]).astype(np.int64)
        sizes_a = np.asarray(sizes, dtype=np.int64)
        seg_a = np.asarray(seg_of_region, dtype=np.int64)
        regions = len(base)
        g = np.arange(self.window_blocks * regions, dtype=np.int64)
        page, region = g // regions, g % regions
        seg = seg_a[region]
        self._ppo = ppo
        self._obj_bytes = ppo * int(sizes_a.sum())
        self._stage_off = (
            (page // ppo) * self._obj_bytes
            + prefix[seg] * ppo
            + (page % ppo) * sizes_a[seg]
        )
        self._subplans.clear()
        plan = self._copier.plan
        self._page_of_span = plan.src_seg // regions
        self._staging = DescriptorStaging(max(1, plan.num_spans), self._copier.device)
        self._bound = True

    @property
    def objects(self) -> int:
        """Objects of one window (the last one is short of pages when `pages_per_object` does not divide the window)."""
        return -(-self.window_blocks // self._ppo)

    @property
    def object_bytes(self) -> int:
        return self._obj_bytes

    def _subplan(self, first: int, last: int):
        key = (first, last)
        sub = self._subplans.get(key)
        if sub is None:
            lo, hi = first * self._ppo, min(self.window_blocks, last * self._ppo)
            keep = (self._page_of_span >= lo) & (self._page_of_span < hi)
            sub = self._subplans[key] = select_spans(self._copier.plan, keep)
        return sub

    def describe(
        self,
        unit_ids: Sequence[int],
        first: int,
        last: int,
        stage_address: int,
        out: np.ndarray | None = None,
    ):
        """The descriptor rows (source, destination, length; numpy) that gather objects `first` .. `last - 1` of the image in `unit_ids` into a staging
        buffer at `stage_address`, object after object, and the sub-plan they belong to.
        """
        if not self._bound:
            raise RuntimeError("the window export is not bound to the tail codec")
        if len(unit_ids) != self.units:
            raise RuntimeError(
                f"a window image takes {self.units} PAGE units but {len(unit_ids)} were named"
            )
        if any(int(u) < 0 or int(u) >= self._copier.num_units for u in unit_ids):
            raise RuntimeError("window export PAGE unit is out of range")
        if not 0 <= first < last <= self.objects:
            raise ValueError("object range outside the window")
        sub = self._subplan(first, last)
        rows = (
            np.zeros((sub.num_spans, 3), dtype=np.int64)
            if out is None
            else out[: sub.num_spans]
        )
        bases = (int(stage_address) - first * self._obj_bytes) + self._stage_off
        sub.write_descriptor(
            rows,
            bases[None, :],
            layer_major_page_unit_bases(self._page_regions, [list(map(int, unit_ids))]),
            forward=False,
        )
        return rows, sub

    def gather(
        self, unit_ids: Sequence[int], first: int, last: int, stage: torch.Tensor
    ) -> None:
        """Launch the gather of objects `first` .. `last - 1` into `stage` (a uint8 device tensor of that many objects) on the current stream.

        A page the window does not have (the last object of a window that `pages_per_object` does not divide) is zeroed; the scratch page of the old
        path was whatever the pool held there."""
        need = (last - first) * self._obj_bytes
        if stage.dtype != torch.uint8 or int(stage.numel()) < need:
            raise ValueError("the staging buffer must hold the objects")
        if last == self.objects and self.window_blocks % self._ppo:
            stage[:need].zero_()
        with self._lock:
            slot = self._next_slot
            self._next_slot = (slot + 1) % _STAGING_SLOTS
            rows_buf = self._staging.rows(slot)
            rows, sub = self.describe(
                unit_ids, first, last, int(stage.data_ptr()), rows_buf
            )
            launch_copy_descriptor(self._staging.upload(slot, len(rows)), sub)
