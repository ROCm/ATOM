# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PAGE-backed global keys and complete, relocatable CSA2 request state."""

import numpy as np
import torch

from atom.model_ops.attentions.deepseek_v41.planes import (
    gather_window_planes,
    gather_windows,
    prefill_window,
    prefill_window_views,
    reset_windows,
    split_source,
    write_window_planes,
)
from atom.model_ops.attentions.pool_layout.entry_arena import EntryMajorArena
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
    INDEX_FP8_SCALE_FMT,
)
from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE
from atom.model_ops.deepseek_v41.candidate_table import bind_candidates
from atom.model_ops.deepseek_v41.compressor import compress_batch
from atom.model_ops.deepseek_v41.dspark import gather_window_rows
from atom.model_ops.deepseek_v41.index_plane import (
    FP4_MFMA,
    IndexUnits,
)
from atom.model_ops.deepseek_v41.index_write import (
    write_index_rows,
    write_index_rows_fp4,
)
from atom.model_ops.deepseek_v41.rope_window import (
    norm_rope_quant_window,
    rope_quant_window,
)
from atom.model_ops.deepseek_v41.unit_table import unit_table
from atom.model_ops.v4_kernels import make_compress_plans
from atom.model_ops.v4_kernels.state_writes import swa_write
from atom.utils import CpuGpuBuffer, upload_numpy

from .fp8_attention import native_fp8_attention
from .indices import (
    build_indices,
    build_window_rows,
    fill_step_indptrs,
    splits_window,
)
from .metadata import prepare_batch_step
from .speculative import TentativeState


def cut_slab(allocate, sizes, align=1):
    """One allocation cut into consecutive views of `sizes`: `(slab, views)`.

    Each view starts at a multiple of `align`; `allocate(n)` returns the slab
    of `n` bytes. For a frontend that owns the pool as a single allocation
    while the cache's quantized layout wants one source buffer per part.
    """
    starts, end = [], 0
    for size in sizes:
        starts.append(end)
        end += -(-size // align) * align
    slab = allocate(end)
    return slab, tuple(slab[start : start + size] for start, size in zip(starts, sizes))


def _deferred_norm_prefill_window(cache, layer, step, options):
    source, window = cache._fp8_prefill_window(layer, step)
    options["values"], options["scales"] = window
    return source, window


def _committing_norm_prefill_window(cache, layer, step, options):
    if not step.prefill_window_fusion and layer >= step.bounded_producer_end:
        return _deferred_norm_prefill_window(cache, layer, step, options)
    source, current = prefill_window_views(
        step, cache.geometry.head_dim, cache.geometry.ring_slots
    )
    options.update(
        values=current[0].view(FP8_DTYPE),
        scales=current[1],
        ring=cache._window_ring(layer, step),
        prefill_history=source,
    )
    return source, None


class PagedAttentionCache:
    def _allocate_backing(self, size, device):
        """BF16's flat arena, or a frontend-owned slab for source buffers.

        PAGE and STATE share a single address space here because
        :meth:`V41PoolGeometry.window` states a slot's ring as an offset past
        the absolute end of the paged region, and the ``_indices`` kernels
        dereference page rows and window rows against one base -- so the pool
        is handed over whole or not at all. What an override returns has to be
        zeroed, flat uint8, contiguous, on ``device`` and exactly ``size``
        elements.

        `allocate_backing` is that override for a caller that cannot subclass:
        a pool-providing KV connector's memory (UMBP), which then backs PAGE
        and STATE alike. Without it the cache allocates as it always has.
        """
        if self._allocate_external is not None:
            self.arena = self._allocate_external(size, torch.device(device))
            return self.arena
        return torch.zeros(size, dtype=torch.uint8, device=device)

    # Where each source buffer starts inside an external arena.
    _BUFFER_ALIGN = 4096

    def _allocate_buffers(self, sizes, device):
        """The quantized pool's separate source buffers.

        Cut from one arena when `allocate_backing` is set: a pool another
        process manages is one allocation it addresses by offset, so the
        buffers are aligned slices of it rather than allocations of their own.
        """
        if self._allocate_external is None:
            return tuple(
                torch.zeros(size, dtype=torch.uint8, device=device) for size in sizes
            )
        self.arena, views = cut_slab(
            lambda n: self._allocate_external(n, torch.device(device)),
            sizes,
            self._BUFFER_ALIGN,
        )
        return views

    def _allocate_quantized(self, device):
        g, pages, slots = self.geometry, self.num_pages, self.num_slots
        main_sizes = [
            pages * g.rows_per_page(ratio) * g.main_row_bytes for _, ratio in g.owners
        ]
        window_size = slots * g.ring_slots * g.window_row_bytes
        # Compressor rings and cursor retain the original entry-major layout.
        fields = g.state_fields[1:]
        state_size = g._aligned_bytes(fields)
        page_pad = g.page_bytes - sum(size // pages for size in main_sizes)
        state_pad = (
            g.state_bytes - g.layers * g.ring_slots * g.window_row_bytes - state_size
        )
        offsets, boundary = g.paged_extents(pages)
        index_bytes = boundary - pages * g.page_bytes
        auxiliary = (
            index_bytes + slots * state_size + pages * page_pad + slots * state_pad
        )
        self.allocations = self._allocate_buffers(
            [auxiliary, *main_sizes, *([window_size] * g.layers)], device
        )
        # Index rows, compressor state, cursor and alignment padding.
        self.backing = self.allocations[0]
        self.main_sources = dict(
            zip(g.compress_owners, self.allocations[1 : 1 + len(main_sizes)])
        )
        self.window_sources = self.allocations[1 + len(main_sizes) :]
        self.index_planes = {
            owner: tuple(
                self._index_plane(
                    offset - pages * g.page_bytes, g.rows_per_page(ratio), width
                )
                for offset, (_, width) in zip(offsets[owner], g.index_planes)
            )
            for owner, ratio in g.owners
        }
        state_end = index_bytes + slots * state_size
        self.state = EntryMajorArena(
            fields,
            slots,
            device,
            buf=self.backing[index_bytes:state_end],
            slot_stride=state_size,
        )
        self.state_bytes = self.backing[index_bytes:state_end].view(slots, state_size)
        self.pages = self.page_bytes = None
        self.page_regions = [
            (f"main_{owner}.{part}", plane.view(pages, -1))
            for owner, source in self.main_sources.items()
            for part, plane in zip(
                ("data", "scale"), split_source(source, g.head_dim, self.packed)
            )
        ]
        self.state_regions = [
            (f"window.{layer}.{part}", plane.view(slots, -1))
            for layer, source in enumerate(self.window_sources)
            for part, plane in zip(("data", "scale"), split_source(source, g.head_dim))
        ]
        offset = state_end
        for name, count, width, regions in (
            ("page.padding", pages, page_pad, self.page_regions),
            ("state.padding", slots, state_pad, self.state_regions),
        ):
            if width:
                regions.append(
                    (
                        name,
                        self.backing[offset : offset + count * width].view(
                            count, width
                        ),
                    )
                )
                offset += count * width
        self.state_regions.append(("state_slot", self.state_bytes))
        self.state_aux_regions = self.state_regions[2 * g.layers :]
        # Layer pointers let DSpark gather several separately allocated windows
        # in one kernel, without joining or duplicating the persistent sources.
        self.window_layer_ids = torch.arange(g.layers, dtype=torch.int64, device=device)
        # a layer set's ids, made once (``window_target``)
        self.window_ids = {}
        self.window_ptrs = torch.tensor(
            [
                [v.data_ptr() for v in self.ring_view(layer)]
                for layer in range(g.layers)
            ],
            dtype=torch.int64,
            device=device,
        )

    def __init__(
        self,
        geometry,
        pages,
        slots,
        device,
        max_tokens=0,
        workspace=None,
        prefill_window_staging=None,
        allocate_backing=None,
        fuse_norm_prefill=False,
    ):
        if pages < 1 or slots < 1:
            raise ValueError("A paged cache needs positive PAGE and STATE capacities")
        # Choose the prefill destination once. Keep no bound-method reference
        # to this cache: warmup caches own temporary device allocations.
        self._norm_prefill_window = (
            _committing_norm_prefill_window
            if fuse_norm_prefill
            else _deferred_norm_prefill_window
        )
        self._allocate_external = allocate_backing
        # The one allocation `allocate_backing` returned, whichever layout.
        self.arena = None
        self.geometry, self.num_pages, self.num_slots = geometry, pages, slots
        index_layout = geometry.index_layout
        if index_layout == FP4_MFMA and (
            geometry.index_dim != 128
            or any(geometry.rows_per_page(ratio) % 64 for _, ratio in geometry.owners)
        ):
            raise ValueError(
                "gfx950 OPUS FP4 index cache requires dim=128 and complete "
                "64-row groups in every PAGE (block_size multiple of 128 "
                "for ratio-2 owners)"
            )
        # The scorer's `ScoreWorkspace`, owned by the builder so the startup
        # profile's throwaway cache and the serving one share it.
        self.workspace = workspace
        # Native serving supplies pre-profiled scratch. Other frontends reserve
        # it at begin_step and retain it across layers and subsequent forwards.
        self.prefill_window_staging = prefill_window_staging
        self.packed = geometry.packed
        self.window_fp8 = geometry.window_fp8
        # MXFP8 rows everywhere, read by `sparse_attn_v41_paged_2src`, or by
        # `sparse_attn_v41_paged_2src_bf16` where AITER has no MXFP8 attention
        self.kv_fp8 = geometry.kv_dtype == "fp8"
        # Whether the FP8 cache's queries are MXFP8 (`query_fp8`); asked of
        # AITER once, at the first query, which carries the heads and dim.
        self.mxfp8_query = None
        self.indptr_device, self.max_tokens, self.indptr_buffers = device, 0, {}
        if self.window_fp8:
            self._allocate_quantized(device)
        else:
            index_offsets, boundary = geometry.paged_extents(pages)
            size = boundary + slots * geometry.state_bytes
            self.backing = self._allocate_backing(size, device)
            main_bytes = self.num_pages * geometry.page_bytes
            self.pages = EntryMajorArena(
                geometry.page_fields,
                self.num_pages,
                device,
                buf=self.backing[:main_bytes],
                slot_stride=geometry.page_bytes,
            )
            # Each owner's `geometry.index_planes`, each `[pages, rows, width]` and
            # dense in its own rows: the stride a paged reader is handed is the
            # rows' and not the PAGE's. Both sides of the index plane take the
            # views from here.
            self.index_planes = {
                owner: tuple(
                    self._index_plane(offset, geometry.rows_per_page(ratio), width)
                    for offset, (_, width) in zip(
                        index_offsets[owner], geometry.index_planes
                    )
                )
                for owner, ratio in geometry.owners
            }
        # The same bytes as `[tiles, tile rows, width]`, which is what a block
        # id addresses and what the scorer is handed.
        self.index_units = {
            owner: IndexUnits(
                *(
                    plane.view(-1, geometry.index_block_rows, plane.shape[-1])
                    for plane in planes
                ),
                layout=index_layout,
            )
            for owner, planes in self.index_planes.items()
        }
        if not self.window_fp8:
            self.state = EntryMajorArena(
                geometry.state_fields,
                slots,
                device,
                buf=self.backing[boundary:],
                slot_stride=geometry.state_bytes,
            )
            self.state_bytes = self.backing[boundary:].view(slots, geometry.state_bytes)
            self.page_bytes = self.backing[:main_bytes].view(
                self.num_pages, geometry.page_bytes
            )
            self.page_regions = [("page", self.page_bytes)]
            self.state_regions = [("state_slot", self.state_bytes)]
            self.allocations = (self.backing,)
        self.cursor = self.state.view("cursor")[0]
        self.cursor[:, 1:].fill_(-1)
        # `[slot count, end + history]`, staged rather than built per step: a
        # fresh `torch.as_tensor` per forward is a fresh allocation and a fresh
        # pageable copy, and a batch can hold at most one request per slot.
        pinned = torch.device(device).type != "cpu"
        self._cursor_staging = CpuGpuBuffer(
            slots,
            self.cursor.shape[1],
            dtype=self.cursor.dtype,
            device=device,
            pin_memory=pinned,
        )
        # The same, for a verify step's candidate cursors: one row per prefix
        # a request could have accepted.
        self.tentative_staging = CpuGpuBuffer(
            slots,
            geometry.speculative_tokens + 1,
            self.cursor.shape[1],
            dtype=self.cursor.dtype,
            device=device,
            pin_memory=pinned,
        )
        # One H2D for every slot a forward recycles, so the two resets below are
        # two launches rather than two per fresh request. int64 because
        # `index_fill_` takes no other width, unlike the `index_select` above.
        self._reset_slots = CpuGpuBuffer(
            slots, dtype=torch.int64, device=device, pin_memory=pinned
        )
        # The Engram history each of those starts at (`BatchStep.start_histories`).
        self._reset_histories = CpuGpuBuffer(
            slots,
            self.cursor.shape[1] - 1,
            dtype=self.cursor.dtype,
            device=device,
            pin_memory=pinned,
        )
        # Where a caller that wants no history lands its cursor rows: the copy
        # is issued and judged a step later, so nothing waits for it. See
        # `prepare_state`.
        self._probe = torch.zeros(
            slots,
            self.cursor.shape[1],
            dtype=self.cursor.dtype,
            device="cpu",
            pin_memory=pinned,
        )
        self._probe_done = torch.cuda.Event() if pinned else None
        self._probe_claim = None
        # The requests of the last step whose state was prepared, in batch
        # order: what a device-round step must continue.
        self._prepared_requests = None
        if self.window_fp8:
            # Device/allocation handle only. Quantized readers use main_view/ring_view.
            self.pool = self.backing
        else:
            self.pool = self.backing.view(torch.bfloat16).view(-1, geometry.head_dim)
        # Owner -> its row in the compressor rings, which hold the raw
        # projections a pool window reaching back before this forward needs.
        self.compress_indices = {
            owner: i for i, owner in enumerate(geometry.compress_owners)
        }
        self.pending = None
        # Last, after the pool itself: these are kilobytes against the pool's
        # gigabytes, and taking them first moves the base every reader of the
        # pool computes its offsets from.
        self._reserve_indptrs(max_tokens)

    def unit_regions(self):
        """`(base address, bytes)` of every region one PAGE unit owns.

        A unit is its main page and that page's rows in each index plane --
        `paged_bytes` in as many pieces as there are planes, since the two
        scale together but are laid out apart. Every plane is dense in pages,
        so a region's stride is its own size and unit `u` is at `base + u *
        bytes`. This is the destination stream a checkpoint image is cut into.
        """
        regions = [(view.data_ptr(), view.shape[1]) for _, view in self.page_regions]
        regions += [
            (plane.data_ptr(), plane.stride(0) * plane.element_size())
            for planes in self.index_planes.values()
            for plane in planes
        ]
        return regions

    def unit_views(self, unit):
        """The same regions for one unit, named as `uint8` views."""
        return [view[unit] for _, view in self.page_regions] + [
            plane[unit].flatten().view(torch.uint8)
            for planes in self.index_planes.values()
            for plane in planes
        ]

    def _index_plane(self, offset, rows, width):
        """`[pages, rows, width]` bytes at `offset`, untyped.

        A preshuffled row interleaves its bytes across the tile (and an FP8
        one carries its scale past the block's data), so a row has no element
        type to take a view in -- the writer and the scorer both address it as
        bytes.

        `as_strided`'s storage offset is absolute, so the retyped view's own has
        to be added -- omit it and every plane addresses from the front of the
        pool, over the main pages.
        """
        typed = self.backing.view(torch.uint8)
        return typed.as_strided(
            (self.num_pages, rows, width),
            (rows * width, width, 1),
            typed.storage_offset() + offset,
        )

    def _reserve_indptrs(self, tokens):
        """One `(prefix, extend)` pair per ratio, at an address that stays put.

        Every forward refills these rather than allocating its own, because a
        replay reruns no host code, so the kernels a capture recorded hold
        these addresses for good. Serving reserves its widest forward up
        front; only the isolated callers grow, and the guard says why they
        may.
        """
        if tokens <= self.max_tokens and self.indptr_buffers:
            return
        if (
            torch.device(self.indptr_device).type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Indptr buffers cannot be reallocated under capture")
        self.max_tokens = max(tokens, self.max_tokens)
        self._a8w4_graph_indptr_buffers = None
        self.indptr_buffers = {
            ratio: tuple(
                torch.empty(
                    self.max_tokens + 1, dtype=torch.int32, device=self.indptr_device
                )
                for _ in range(2)
            )
            for ratio in self.geometry.layer_ratios
        }

    def require_committed(self):
        if self.pending is not None:
            raise RuntimeError(
                "Commit the accepted prefix before reusing or checkpointing state"
            )

    def _reserve_prefill_window(self, step):
        """Bind parent scratch before any layer launches; TBO binds child storage.

        Attention and the ring commit finish on the compute stream before the
        next layer reuses these bytes. A larger eager step may grow the buffer;
        native serving reserves its configured maximum before profiling.
        """
        if not self.window_fp8 or step.decode:
            return
        batches = step.cu_seqlens_q.numel() - 1
        size = (batches * self.geometry.ring_slots + step.running_tokens) * (
            self.geometry.window_row_bytes
        )
        source = self.prefill_window_staging
        if source is None or source.numel() < size:
            if self.pool.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Prefill window staging must be reserved before capture"
                )
            source = self.prefill_window_staging = torch.empty(
                size, dtype=torch.uint8, device=self.pool.device
            )
        step.prefill_window_staging = source

    def begin_step(
        self,
        requests,
        *,
        block_tables,
        tentative=False,
        is_prefill=False,
        buffers=None,
        running_bs=None,
        running_tokens=None,
        max_q_len=None,
        state_slot_out=None,
        plans=None,
        publication_group=None,
        query_prefix_ready=False,
        planners=(),
        floors=None,
        cached_until=None,
        finals=None,
        start_histories=None,
        lean=False,
        replay_layout=None,
    ):
        """`floors`, `cached_until`, `finals`, `start_histories`: per request,
        on the host, `BatchStep`'s `request_*` and `start_histories`; None for
        a forward recomputing nothing, ending every prompt.

        `lean`: the step runs no layer that reads a compress plan or a step
        planner's tables -- the model's decode round runs them all
        (`AttentionMetaData.served_by_round` `LEAN` and above) -- so it gets
        neither."""
        self.require_committed()
        requests = tuple(requests)
        if tentative and (
            self.geometry.speculative_tokens == 0
            or not requests
            or any(
                span.position == 0 or span.length > self.geometry.speculative_tokens + 1
                for span in requests
            )
        ):
            raise ValueError(
                "Tentative verification needs a prefix and sufficient window slack"
            )
        offset = 0
        seen = set()
        if len(block_tables) != len(requests):
            raise ValueError("One PAGE table is required per request")
        for span, row in zip(requests, block_tables):
            if span.length <= 0 or span.position < 0 or span.offset != offset:
                raise ValueError(
                    "Request spans must be nonempty and partition the token batch"
                )
            if not 0 <= span.slot < self.num_slots or span.slot in seen:
                raise ValueError("Each request needs its own valid STATE slot")
            needed = -(-span.end // self.geometry.block_size)
            if len(row) < needed:
                raise ValueError("Request PAGE table is incomplete or out of range")
            seen.add(span.slot)
            offset += span.length
        step = prepare_batch_step(
            requests,
            self.pool.device,
            block_tables=block_tables,
            page_limit=self.num_pages,
            tentative=tentative,
            is_prefill=is_prefill,
            buffers=buffers,
            running_bs=running_bs,
            running_tokens=running_tokens,
            max_q_len=max_q_len,
            state_slot_out=state_slot_out,
            ratios=tuple(ratio for ratio, _ in self.geometry.compress_ratios),
            publication_group=publication_group,
            query_prefix_ready=query_prefix_ready,
            planners=() if lean else planners,
        )
        if lean:
            step.plans = {}
        else:
            step.plans = (
                self._private_plans(requests, tentative) if plans is None else plans
            )
        count = len(requests)
        zeros = np.zeros(count, np.int32)
        step.request_floors = zeros if floors is None else floors
        step.request_cached_until = zeros if cached_until is None else cached_until
        step.request_finals = (
            np.ones(count, np.bool_) if finals is None else np.asarray(finals)
        )
        step.start_histories = start_histories
        if replay_layout is not None:
            step.swa_replay_start, step.swa_cached_until = replay_layout
        self._reserve_prefill_window(step)
        # Per-forward and layer-invariant, so built here rather than by the
        # first layer to want one, exactly as V4 builds its own three. Triton,
        # like every reader of them, so a CPU pool has neither.

        # Held so a reader that cannot be handed this object still finds it.
        # Under vLLM's breakable capture an eager break is replayed with the
        # arguments it was captured with, so attention cannot take `step` as a
        # parameter and see this step -- it would see the one recorded with the
        # graph. The cache outlives every step, so reading it from here is live.
        self.current_step = step
        if not step.positions.is_cuda:
            return step
        self._reserve_indptrs(step.running_tokens)
        # Before the indptrs, which count each row's window from its floor.
        if replay_layout is None:
            self.publish_replay_layout(
                step, count if running_bs is None else running_bs
            )
        return step

    def publish_replay_layout(self, step, running_bs, floors=None):
        """`step.swa_replay_start` and `swa_cached_until` from its host
        `request_floors` and `request_cached_until`, indexed by the step's own
        batch rows: the fixed zeros unless a request recomputes rows below
        where it resumed. ``floors``: the floors already published at fixed
        addresses, a bounded-replay tail's, whose rows no ring holds."""
        zeros = self._replay_start_zeros(running_bs)
        step.swa_replay_start = step.swa_cached_until = zeros
        if floors is not None:
            step.swa_replay_start = floors
        elif not step.decode and (
            step.request_floors.any() or step.request_cached_until.any()
        ):
            # The fused window producer indexes by the padded query row.
            # Only live requests have host boundaries, including on resume.
            count = len(step.request_floors)
            bounds = np.zeros((2, running_bs), dtype=np.int32)
            bounds[0, :count] = step.request_floors
            bounds[1, :count] = step.request_cached_until
            step.swa_replay_start, step.swa_cached_until = upload_numpy(
                bounds, step.positions.device
            )

    def _replay_start_zeros(self, running_bs):
        """Every request's window from position 0: what a step that is not a
        bounded-replay tail reads as `swa_replay_start`, indexed by batch id up
        to `running_bs - 1`. One fixed buffer, sized for every slot up front,
        so the index kernels a capture records keep reading it on replay."""
        rows = max(running_bs, self.num_slots, 1)
        zeros = getattr(self, "_replay_zeros", None)
        if zeros is None or zeros.numel() < rows:
            if (
                torch.device(self.indptr_device).type == "cuda"
                and torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError("The replay-start buffer cannot grow under capture")
            zeros = self._replay_zeros = torch.zeros(
                rows, dtype=torch.int32, device=self.indptr_device
            )
        return zeros

    def _private_plans(self, requests, tentative):
        """Plans into freshly allocated buffers, for a caller without any.

        The serving builder owns fixed-address ones and passes them in; this is
        the isolated path, alongside the private metadata buffers above.
        """
        if not requests:
            return {}
        lengths = np.asarray([span.length for span in requests], dtype=np.int32)
        rows = max(int(lengths.sum()) + len(requests), 1)
        device = self.pool.device

        def buffer(*shape, dtype=torch.int32):
            return CpuGpuBuffer(
                *shape, dtype=dtype, device=device, pin_memory=device.type != "cpu"
            )

        # The same three the serving builder declares, under the same keys.
        buffers = {
            ratio: {
                "compress": buffer(rows, 4),
                "write": buffer(rows, 4),
                "key_rope": buffer(rows, dtype=torch.int64),
            }
            for ratio, _ in self.geometry.compress_ratios
        }
        return make_compress_plans(
            lengths,
            np.asarray([span.end for span in requests], dtype=np.int32),
            self.geometry.compress_ratios,
            plan_buffers=buffers,
            extra_write=self.geometry.speculative_tokens if tentative else 0,
        )

    def _report_stale_state(self, cursors, starts, requests, fresh):
        """Raise on the first request whose state is not where it is wanted.

        Fresh requests are excluded: the slot they are about to reuse holds
        whatever the last tenant left, and the reset below is what makes it
        theirs.
        """
        wrong = np.flatnonzero(~fresh & (cursors[:, 0] != starts))
        if not wrong.size:
            return
        first = int(wrong[0])

        raise ValueError(
            f"Request {requests[first]} needs state at {starts[first]}, "
            f"found {int(cursors[first, 0])}; replay from a recoverable boundary"
        )

    def _judge_previous_probe(self):
        """Check the rows the last deferred `prepare_state` shipped, if they landed.

        Not ready yet means the verdict waits another step rather than blocking
        for it -- which is the whole point of having deferred it.
        """
        if self._probe_claim is None:
            return
        if self._probe_done is not None and not self._probe_done.query():
            return
        starts, requests, fresh = self._probe_claim
        self._probe_claim = None
        self._report_stale_state(
            self._probe[: starts.size].numpy(), starts, requests, fresh
        )

    def _reset_state_slots(self, slots):
        """Clear fresh request slots without a launch for each window plane."""
        if not slots.numel():
            return
        regions = self.state_regions
        if self.packed or self.kv_fp8:
            reset_windows(
                self.window_sources,
                self.window_ptrs,
                slots,
                self.geometry.ring_slots,
                self.geometry.head_dim,
            )
            regions = self.state_aux_regions
        for _, region in regions:
            region.index_fill_(0, slots, 0)

    def continues_previous(self, step):
        """Whether ``step`` serves the requests the previous prepared step
        served, in the same order, none starting over (fresh) or resuming:
        their slots and cursors are the ones that step left."""
        count = step.scheduled_bs
        resumes = step.request_cached_until[:count]
        fresh = (step.request_positions[:count] == step.request_floors[:count]) & (
            resumes == 0
        )
        return (
            not (fresh.any() or resumes.any())
            and [span.request_id for span in step.requests] == self._prepared_requests
        )

    def prepare_device_round_state(self, step, *, histories=True):
        """`prepare_state` for a device-round step (`RoundService.DEVICE`: the
        model's decode round advanced its positions on the device from the
        previous verdict): a steady decode of the requests the previous step
        served, so no slot restarts and no probe (its start is the device's),
        only the tentative state its verdict commits.

        What makes skipping them safe is checked on the host instead, as hard
        as the probe: the step's requests are the previous step's, in the same
        order, none of them starting over (fresh) or resuming. A recycled slot
        raises here rather than reading its last tenant's state."""
        if histories:
            raise RuntimeError("A device-round step on the host Engram path")
        self.require_committed()
        self._judge_previous_probe()
        if not self.continues_previous(step):
            count = step.scheduled_bs
            ids = [span.request_id for span in step.requests]
            resumes = step.request_cached_until[:count]
            fresh = (step.request_positions[:count] == step.request_floors[:count]) & (
                resumes == 0
            )
            raise RuntimeError(
                f"A device-round step of requests {ids} (fresh "
                f"{np.flatnonzero(fresh).tolist()}, resuming "
                f"{np.flatnonzero(resumes).tolist()}) does not continue the "
                f"previous step's {self._prepared_requests}"
            )
        if step.tentative:
            self.pending = TentativeState(self, step)

    def prepare_state(self, step, *, histories=True):
        """Read restored cursors; reset recycled slots before any layer writes.

        `histories=False` says the caller does not need this step's committed
        history -- the device path works it out of the cursor itself -- and so
        does not need this step's verdict either. The rows are then shipped
        into pinned memory without waiting and judged on the next call, which
        takes the one blocking D2H a decode step still had off the critical
        path. What it gives up is that a stale slot is named one step late; it
        is still a hard failure, and it is a "should never happen" bound, not
        an expected outcome.

        Whether a request is fresh and whether its state is where the scheduler
        thinks are both decided over the whole batch at once -- the per-request
        walk this replaced was 58 us of every decode step, spent branching on
        `span.position` one Python attribute at a time.

        A step that `continues_previous` with ``histories`` False ships no
        probe: as for a device-round step (`prepare_device_round_state`), its
        slots and cursors are the ones the previous step left, which the host
        has just checked.
        """
        self.require_committed()
        self._judge_previous_probe()
        if not histories and self.continues_previous(step):
            if step.tentative:
                self.pending = TentativeState(self, step)
            return None
        count = step.scheduled_bs
        starts = step.request_positions[:count]
        ids = self._prepared_requests = [span.request_id for span in step.requests]
        # A slot starts over at its floor: 0, or where a request rebuilds its
        # state below a prefix hit (`BatchStep.request_floors`). One
        # recomputing rows below where its state is keeps the state, and its
        # cursor steps back to the forward's start.
        resumes = step.request_cached_until[:count]
        fresh = (starts == step.request_floors[:count]) & (resumes == 0)
        restarted = np.concatenate((np.flatnonzero(fresh), np.flatnonzero(resumes)))
        # where each state has to be
        wanted = np.where(resumes > 0, resumes, starts)
        if histories:
            cursors = (
                torch.index_select(self.cursor, 0, step.slots[:count]).cpu().numpy()
            )
            self._report_stale_state(cursors, wanted, ids, fresh)
        else:
            # Issued before the reset below, so a recycled slot is captured as
            # its old tenant left it -- which is why the judge skips fresh ones.
            self._probe[:count].copy_(
                torch.index_select(self.cursor, 0, step.slots[:count]),
                non_blocking=True,
            )
            if self._probe_done is not None:
                self._probe_done.record()
            self._probe_claim = (wanted, ids, fresh.copy())
            cursors = None
        if restarted.size:
            # The resets take one index, fresh slots first, so the slots cross
            # once.
            slots = self._reset_slots.np[: restarted.size]
            slots[:] = [step.requests[i].slot for i in restarted]
            index = self._reset_slots.copy_to_gpu(slots.size)
            self._reset_state_slots(index[: int(fresh.sum())])
            if step.start_histories is None:
                self.cursor[:, 1:].index_fill_(0, index, -1)
                started = -1
            else:
                started = step.start_histories[:count][restarted]
                self._reset_histories.np[: restarted.size] = started
                self.cursor[:, 1:].index_copy_(
                    0, index, self._reset_histories.copy_to_gpu(restarted.size)
                )
            if cursors is not None:
                cursors[restarted, 0] = starts[restarted]
                cursors[restarted, 1:] = started
        if cursors is None:
            if step.tentative:
                self.pending = TentativeState(self, step)
            return None
        if step.tentative:
            self.pending = TentativeState(self, step, cursors[:, 1:])
        return cursors[:, 1:]

    def advance_cursor(self, step, histories):
        """Move every request's cursor to where this forward will leave it.

        Before the forward rather than after it: the model is a captured graph
        whose replay runs no host code, so a cursor written from Python inside
        it would be written once, at capture, and never again. Nothing between
        here and the next `prepare_state` reads the cursor -- checkpoint stores
        run ahead of the batch, so the image they take pairs the ring and the
        cursor of the step before this one, which is the pair that agrees.

        A tentative step has no business here: its cursor is the accepted
        prefix's, which only the sampler knows. `commit_tentative` writes it.
        """
        if step.tentative:
            raise RuntimeError("A tentative step's cursor is committed, not advanced")
        count = step.scheduled_bs
        if not count:
            return
        rows = self._cursor_staging.np[:count]
        rows[:, 0] = [span.end for span in step.requests]
        rows[:, 1:] = histories
        self.cursor[step.slots[:count].long()] = self._cursor_staging.copy_to_gpu(count)

    def commit_tentative(self, step, anchors):
        if self.pending is None or self.pending.step is not step:
            raise RuntimeError("Tentative state was not prepared for this step")
        self.pending.commit(anchors)
        self.pending = None

    def compressed_rows(self, owner, ratio):
        """Where an owner's compressor writes its rows: (pages [page, row,
        width], the scale plane alike or None, the quantization mode
        ``fused_compress_attn`` names)."""
        if not self.window_fp8:
            return self.pages.view(f"main_{owner}")[0], None, "none"
        pages, scale = (
            plane.view(self.num_pages, self.geometry.rows_per_page(ratio), -1)
            for plane in self.main_view(owner)
        )
        return pages, scale, "planar_fp4" if self.packed else "planar_fp8"

    def compress(self, owner, compressor, values, scores, step, rope):
        pages, scale, mode = self.compressed_rows(owner, compressor.ratio)
        return compress_batch(
            self,
            owner,
            compressor,
            values,
            scores,
            step,
            rope,
            scatter=(pages, step.block_tables),
            quant_mode=mode,
            cache_scale=scale,
        )

    def write_index(self, owner, step, index, ratio):
        """One pass quantizes, preshuffles and scatters.

        The kernel resolves a row's address from the plan and the PAGE table
        itself, so nothing here computes one -- `ratio` is all it needs to
        turn the plan's position into a compressed row.
        """
        (plane,) = self.index_planes[owner]
        write_index_rows(
            index[0],
            plane,
            step.plans[ratio].compress_plan_gpu,
            step.block_tables,
            self.geometry.rows_per_page(ratio),
            ratio=ratio,
            rows_per_block=self.geometry.index_block_rows,
            scale_fmt=INDEX_FP8_SCALE_FMT,
        )

    def write_index_fp4(self, owner, step, keys, ratio, norm, rope):
        """`write_index` on the FP4 plane, from the keys before their norm:
        the same pass norms and rotates them as `Indexer.project_keys` does."""
        write_index_rows_fp4(
            keys,
            self.index_units[owner],
            step.plans[ratio].compress_plan_gpu,
            step.block_tables,
            self.geometry.rows_per_page(ratio),
            ratio=ratio,
            norm=norm,
            rope=rope,
        )

    def indptrs(self, step, *, a8w4=False):
        """`step`'s `{ratio: (prefix indptr, extend indptr, reserved top-k)}`
        (`fill_step_indptrs`), into its fixed buffers: a TBO microbatch's own,
        else the cache's. Memoized as `unit_tiles` is, so a forward that builds
        no index (mono's) fills none."""
        if a8w4:
            if not step.a8w4_indptrs:
                # Owned by this step, inside its attention capture region.
                # A TBO child or bounded query step must not overwrite the
                # parent's BF16 adapter indptrs or another child's buffers.
                buffers = (
                    self._prefill_graph_indptrs(a8w4=True)
                    if step.prefill_attention_graph
                    else {
                        ratio: torch.empty(
                            (2, step.running_tokens + 1),
                            dtype=torch.int32,
                            device=step.positions.device,
                        ).unbind()
                        for ratio in self.geometry.layer_ratios
                    }
                )
                step.a8w4_indptrs = fill_step_indptrs(
                    step, self.geometry, buffers, split=True
                )
            return step.a8w4_indptrs
        if not step.indptrs:
            step.indptrs = fill_step_indptrs(
                step, self.geometry, step.indptr_buffers or self.indptr_buffers
            )
        return step.indptrs

    def unit_tiles(self, step, ratio):
        """Tile ids per query token: one table per ratio, shared by its owners.

        Memoized on the step and dropped by `begin_forward` rather than built
        with it: a table built outside the graph is one a replay reads without
        rebuilding. With a `workspace` the table is its
        ratio's fixed rows, rewritten each step; without one, a fresh
        allocation.
        """
        table = step.tiles.get(ratio)
        if table is None:
            block_tables = step.block_tables
            if not step.decode and step.requests:
                # Expand only pages visible to a nonempty prefill step,
                # including the cached prefix of a chunk/TBO microbatch. The
                # persistent table can hold a 1M context even for an 8k prompt.
                # Decode/verify and empty steps retain the full table width.
                end = max(request.end for request in step.requests)
                columns = (
                    end + self.geometry.block_size - 1
                ) // self.geometry.block_size
                block_tables = block_tables[:, :columns]
            table = step.tiles[ratio] = unit_table(
                block_tables,
                step.batch_ids,
                self.geometry.index_blocks_per_page(ratio),
                workspace=step.tile_workspace or self.workspace,
                ratio=ratio,
            )
        return table

    def candidate_blocks(self, step, source, ratio):
        """Layer `source`'s candidates bound to their requests' PAGEs at this
        ratio: one per forward, shared by every REINDEX layer they bound.
        Memoized on the step for the reason `unit_tiles` is."""
        bound = step.candidate_blocks.get(source)
        if bound is None:
            bound = step.candidate_blocks[source] = bind_candidates(
                step.candidates[source],
                step.block_tables,
                step.batch_ids,
                self.geometry.index_blocks_per_page(ratio),
                step.visible[ratio],
                rows_per_block=self.geometry.index_block_rows,
            )
        return bound

    def compress_state(self, owner):
        """This owner's `(kv_state, score_state)`, each `[slots, ring, dim]`.

        Straight out of the arena, so a relocated request carries its
        incomplete group with the rest of its state.
        """
        index = self.compress_indices[owner]
        return (
            self.state.view("compress_kv")[index],
            self.state.view("compress_score")[index],
        )

    def rope_positions(self, step):
        return step.positions

    def read_window(self, layer, slots):
        """Materialize only these requests' bounded context for block drafting."""
        self.require_committed()
        if not self.window_fp8:
            return self.state.view("window")[layer, slots.long()]
        return self._decode_windows(layer, slots)

    def read_windows(self, layers, slots):
        """Every stage's window for these requests, in one gather.

        The draft's stages read the same rows of the same tensor and differ
        only in which layer they read, so indexing them one at a time spent a
        gather and a `.long()` cast per stage on work that broadcasts.

        `layers` is a device tensor so it can be built once and kept; the
        result is `[len(layers), len(slots), ring_slots, head_dim]`.
        """
        self.require_committed()
        if self.window_fp8:
            return self._decode_windows(layers.long()[:, None, None], slots)
        # No `.long()`: the slot table is int32 and the kernel widens each
        # index itself, so casting the whole tensor first was a copy of it.
        return gather_window_rows(self.state.view("window"), layers, slots)

    def _decode_windows(self, layers, slots):
        """FP8 windows decoded to BF16: `[slots, ring, dim]` for an int layer,
        `[layers, slots, ring, dim]` for a `[layers, 1, 1]` device column.

        The device pointer table selects each layer's allocation without a
        host read, so a draft graph can capture changing layer/slot IDs.
        """
        return gather_windows(
            self.window_sources,
            self.window_ptrs,
            self.window_layer_ids,
            layers,
            slots,
            self.geometry.ring_slots,
            self.geometry.head_dim,
        )

    def read_window_planes(self, layers, slots):
        """Gather raw MXFP8 draft windows with live layer and slot IDs."""
        self.require_committed()
        if not self.window_fp8:
            raise ValueError("A8W8 drafting requires MXFP8 window storage")
        return gather_window_planes(
            self.window_ptrs,
            layers,
            slots,
            self.geometry.ring_slots,
            self.geometry.head_dim,
        )

    def query_fp8(self, query, *, a8w4=False):
        """MXFP8 Q for A8W8 or A8W4 attention; None for the BF16 adapter."""
        if not a8w4:
            if self.mxfp8_query is None:
                self.mxfp8_query = self.kv_fp8 and native_fp8_attention(query)
            if not self.mxfp8_query:
                return None
        *rows, dim = query.shape
        return (
            torch.empty_like(query, dtype=FP8_DTYPE),
            torch.empty(
                (*rows, dim // 32), device=query.device, dtype=torch.float8_e8m0fnu
            ),
        )

    def _window_ring(self, layer, step):
        """The decode writer's storage and addressing, shared by both epilogues."""
        return (
            self.ring_view(layer) if self.window_fp8 else self.pool,
            step,
            self.geometry.window(layer, self.num_pages),
        )

    def _fp8_prefill_window(self, layer, step):
        source, (values, scales) = prefill_window(
            self.ring_view(layer), step, self.geometry.ring_slots
        )
        return source, (values.view(FP8_DTYPE), scales.view(torch.float8_e8m0fnu))

    def _window_prefill(self, layer, kv, step, *, quantized_attn):
        """Attention source and deferred ring rows, preserving KV's leading dims."""
        dim = self.geometry.head_dim
        source = None if quantized_attn else torch.empty_like(kv)
        if not self.window_fp8:
            return source, source
        if quantized_attn:
            source, (values, scales) = self._fp8_prefill_window(layer, step)
            return source, (values.view_as(kv), scales.view(*kv.shape[:-1], dim // 32))
        else:
            current = split_source(
                torch.empty(
                    step.running_tokens * self.geometry.window_row_bytes,
                    dtype=torch.uint8,
                    device=kv.device,
                ),
                dim,
            )
        return source, (
            current[0].view(FP8_DTYPE).view_as(kv),
            current[1].view(torch.float8_e8m0fnu).view(*kv.shape[:-1], dim // 32),
        )

    def rope_quant_window(
        self, layer, query, kv, rope, step, query_fp8=None, *, a8w4=False
    ):
        """Rotate the query, quantize the KV row, and store it where it can be.

        A decode writes the ring directly. Fused native quantized prefill
        snapshots the old ring and commits the new rows in the same producer;
        attention reads staging, either captured or live for DPA. Other paths
        leave the commit behind attention, in `write_window`, to preserve its
        historical reads.

        Returns the attention's second source -- BF16 current KV, or for
        A8W8/A8W4 a contiguous pair with batch-local history and current KV -- and
        whatever the window still owes, `None` for each the caller has no use
        for. `query` None: the KV row alone, for a prefill whose queries are
        not its rows (`rotate_query`). `query_fp8`: `query_fp8(query)`, the
        rotated query's MXFP8 destination.
        """
        dim, window_fp8 = self.geometry.head_dim, self.window_fp8

        if not step.running_tokens:
            return (None, None) if step.decode else (torch.empty_like(kv), None)
        seam = (
            (
                kv.new_empty(step.running_tokens, 0, dim)
                if query is None
                else query.view(step.running_tokens, -1, dim)
            ),
            kv.view(step.running_tokens, dim),
            rope.cos_cache,
            rope.sin_cache,
            step.positions,
        )
        if step.decode:
            # An FP8 window is stored as bytes, a BF16 one into the
            # `[rows, head_dim]` pool, which is the whole difference.
            rope_quant_window(
                *seam,
                rope_dim=rope.rope_dim,
                ring=self._window_ring(layer, step),
                query_fp8=query_fp8,
            )
            return None, None
        quantized_attn = self.kv_fp8 or a8w4
        if (
            quantized_attn
            and window_fp8
            and (
                step.prefill_attention_graph
                or step.prefill_window_fusion
                or layer < step.bounded_producer_end
            )
        ):
            source, current = prefill_window_views(step, dim, self.geometry.ring_slots)
            assert step.swa_cached_until.numel() >= step.cu_seqlens_q.numel() - 1
            rope_quant_window(
                *seam,
                rope_dim=rope.rope_dim,
                query_fp8=query_fp8,
                values=current[0].view(FP8_DTYPE),
                scales=current[1],
                ring=self._window_ring(layer, step),
                prefill_history=source,
            )
            # History was snapshotted before the fused producer committed.
            # Quantized MLA reads this staging source, so no later write is owed.
            return source, None
        attention_source, window_kv = self._window_prefill(
            layer, kv, step, quantized_attn=quantized_attn
        )
        values, scales = window_kv if window_fp8 else (None, None)
        rope_quant_window(
            *seam,
            rope_dim=rope.rope_dim,
            qat=None if quantized_attn else attention_source,
            values=values,
            scales=scales,
            query_fp8=query_fp8,
        )
        return attention_source, window_kv

    def norm_rope_quant_window(self, layer, qk_norm, q, kv, rope, step, *, q_out=None):
        """`qk_norm` and `rope_quant_window`'s KV half in one launch, for an
        attention that rotates the query itself; FP8 pool only.

        Returns `(qr, qr_scale)` as `qk_norm` does, then the KV pair
        `rope_quant_window(layer, None, ...)` returns: a decode stores its row,
        a prefill gets the extend rows and the window's `(values, scales)`.
        With `q_out`, write into those caller-owned planes and return views
        of the same storage; the caller can retain its original graph buffers.
        """
        dim = self.geometry.head_dim
        seam = (
            q.reshape(-1, q.shape[-1]),
            kv.reshape(-1, dim),
            qk_norm.q_norm,
            qk_norm.k_norm,
            rope.cos_cache,
            rope.sin_cache,
            step.positions,
        )
        options = {"rope_dim": rope.rope_dim, "q_amax_floor": qk_norm.amax_floor}
        if q_out is not None:
            options["q_out"] = tuple(part.reshape(-1, part.shape[-1]) for part in q_out)
        if step.decode:
            qr, qr_scale = norm_rope_quant_window(
                *seam, ring=self._window_ring(layer, step), **options
            )
            kv_out, window_kv = None, None
        else:
            kv_out, window_kv = self._norm_prefill_window(self, layer, step, options)
            qr, qr_scale = norm_rope_quant_window(*seam, **options)
        lead = q.shape[:-1]
        return qr.view(*lead, -1), qr_scale.view(*lead, -1), kv_out, window_kv

    def rotate_query(self, query, rope, positions, query_fp8=None):
        """`rope_quant_window`'s query half alone, at `positions`."""
        if positions.numel():
            rope_quant_window(
                query.view(positions.numel(), -1, self.geometry.head_dim),
                None,
                rope.cos_cache,
                rope.sin_cache,
                positions,
                rope_dim=rope.rope_dim,
                query_fp8=query_fp8,
            )

    def write_window(self, layer, kv, step):
        # `None` is `rope_quant_window` reporting that it already stored the
        # row, not an empty batch: those two differ in whether `step.running_tokens` is
        # zero, and only this one can reach here after a real forward.
        if kv is not None and step.running_tokens:
            window = self.geometry.window(layer, self.num_pages)
            # rows below where a request's ring already holds them stay
            cached = step.swa_cached_until if step.request_cached_until.any() else None
            if self.window_fp8:
                write_window_planes(
                    *kv,
                    self.ring_view(layer),
                    step,
                    window,
                    self.geometry.head_dim,
                    cached,
                )
                return
            swa_write(
                kv.flatten(0, 1),
                step.positions,
                step.cu_seqlens_q,
                step.slots,
                self.pool,
                window,
                # The bucket, not the batch: this is the kernel's grid, and a
                # replay runs the one capture recorded. A padding request is
                # zero-length in `cu_seqlens_q`, which is what keeps it from
                # writing anything at all.
                min(step.max_q_len, window.ring_slots),
                cached_until=cached,
            )

    def window_target(self, layers, step):
        """Where a kernel writing ``layers``' fp8 windows itself puts a step's
        rows (``write_window``'s rule): ``(window_ptrs, the layers' ids, the
        ring, cached_until or None)``; None when the windows are not fp8 or
        their rings differ (``write_window`` a layer at a time then)."""
        rings = {
            self.geometry.window(layer, self.num_pages).ring_slots for layer in layers
        }
        if not (self.window_fp8 and len(rings) == 1):
            return None
        cached = step.swa_cached_until if step.request_cached_until.any() else None
        key = tuple(layers)
        ids = self.window_ids.get(key)
        if ids is None:
            ids = self.window_ids[key] = self.window_layer_ids[list(layers)]
        return self.window_ptrs, ids, rings.pop(), cached

    def attention_indices(self, spec, step, *, a8w4=False):
        """This layer's `(prefix, pptr, second, sptr)`: rows into the pool, and
        rows into the attention's second source.

        Quantized sources use layer-local row IDs, so all layers in an index
        group share one list. The FP4 BF16 adapter retains its mixed tagged
        prefix; A8W4 and A8W8 separate CSA and SWA: prefill SWA uses compact
        batch-local rings plus current KV; decode reads the ring directly.
        BF16 keeps its existing pool addressing.

        The group's first layer is also the layer that owns its selection, so
        by the time anyone asks, every input the run shares already exists.
        Later layers find theirs written and launch nothing.
        """
        # a spec that declares no group never names a start: its own
        first = spec.index_group_start if spec.index_group_size > 1 else spec.layer_id
        split = a8w4 or splits_window(step, self.geometry)
        key = (first, "a8w4") if a8w4 else first
        built = step.group_indices.get(key)
        if built is None:
            layers = 1 if split or self.window_fp8 else spec.index_group_size
            built = self._index_group(spec, step, first, layers, a8w4=a8w4)
            step.group_indices[key] = built
        prefix, pptr, extend, eptr = built
        if not split:
            return (
                prefix[0 if self.window_fp8 else spec.layer_id - first],
                pptr,
                extend,
                eptr,
            )
        if (self.kv_fp8 or a8w4) and not step.decode:
            return prefix[0], pptr, extend, eptr
        if step.window_rows is None:
            window = self.geometry.window(first, self.num_pages)
            step.window_rows = build_window_rows(step, self.geometry, window, eptr)
        return prefix[0], pptr, step.window_rows, eptr

    def main_view(self, owner):
        if not self.window_fp8:
            return self.pool
        source = self.backing[:0] if owner is None else self.main_sources[owner]
        return split_source(source, self.geometry.head_dim, self.packed)

    def ring_view(self, layer):
        if self.window_fp8:
            return split_source(self.window_sources[layer], self.geometry.head_dim)
        return self.pool[self.geometry.window(layer, self.num_pages).ring_start :]

    def window_view(self, layer):
        """The layer's window data as [slots, ring, dim], for state inspection."""
        if not self.window_fp8:
            return self.state.view("window")[layer]
        return self.ring_view(layer)[0].view(
            self.num_slots, self.geometry.ring_slots, self.geometry.head_dim
        )

    def state_views(self, slot, *, checkpoint=False):
        self.require_committed()
        if not 0 <= slot < self.num_slots:
            raise IndexError(f"STATE slot {slot} is out of range")
        if self.window_fp8:
            if not checkpoint:
                return [region[slot] for _, region in self.state_regions]
            windows = [
                region[slot]
                for name, region in self.state_regions
                if name.startswith("window.")
            ]
            return windows + [self.state.view("cursor")[0, slot].view(torch.uint8)]
        if checkpoint:
            return [
                self.state_bytes[slot, start : start + size]
                for start, size in self.geometry.checkpoint_image_ranges
            ]
        return [self.state_bytes[slot]]

    def _prefill_graph_indptrs(self, *, a8w4=False):
        """Fixed CSR pointers for native prefill graphs only.

        Keep A8W4 separate from the BF16 adapter's pointers. Allocate once
        before the graph's first live fill; eager, TBO and bounded-query
        steps keep their existing per-step A8W4 allocations.
        """
        if not a8w4:
            return self.indptr_buffers
        if self._a8w4_graph_indptr_buffers is None:
            self._a8w4_graph_indptr_buffers = {
                ratio: tuple(torch.empty_like(p) for p in pair)
                for ratio, pair in self.indptr_buffers.items()
            }
        return self._a8w4_graph_indptr_buffers

    def prefill_graph_buffers(self, spec, step, *, a8w4=False):
        """Graph-owned CSR lists, shared by an index group.

        The caller records one eager fill for the first layer. It writes these
        lists directly from the live selection; MLA replays their fixed addresses.
        No per-replay CSR allocation or copy is needed. Ring boundaries have
        already been published at fixed addresses with the step metadata.
        """
        first = spec.index_group_start if spec.index_group_size > 1 else spec.layer_id
        key = (first, "graph_a8w4" if a8w4 else "graph_fp8")
        built = step.group_indices.get(key)
        if built is not None:
            return built, False
        buffers = self._prefill_graph_indptrs(a8w4=a8w4)
        prefix_ptr, extend_ptr = buffers[spec.ratio]
        tokens = step.running_tokens
        built = (
            torch.empty(
                tokens * self.geometry.batch_topk(spec.ratio),
                dtype=torch.int32,
                device=step.positions.device,
            ),
            prefix_ptr[: tokens + 1],
            torch.empty(
                tokens * self.geometry.window_size,
                dtype=torch.int32,
                device=step.positions.device,
            ),
            extend_ptr[: tokens + 1],
        )
        step.group_indices[key] = built
        return built, True

    def _index_group(self, spec, step, first, layers, *, a8w4=False, out=None):
        """One build covering `layers` consecutive layers from `first`.

        The per-layer ring offset is read off the geometry rather than
        rebuilt here, so the kernel's stride and `window()` cannot drift.
        """
        window = self.geometry.window(first, self.num_pages)
        stride = (
            0
            if layers == 1
            else self.geometry.window(first + 1, self.num_pages).ring_start
            - window.ring_start
        )
        return build_indices(
            step.selected[spec.topk_owner] if spec.ratio else None,
            self.indptrs(step, a8w4=a8w4)[spec.ratio],
            step,
            self.geometry,
            window,
            spec.kv_owner,
            spec.ratio,
            layers,
            stride,
            split=True if a8w4 else None,
            out=out,
        )
