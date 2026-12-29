# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window draft's KV as per-request rings (`draft_window.py`): copy
checkpoints in the target's PAGE units; a P/D transfer moves a ring as a slot."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from typing import NamedTuple

import numpy as np
import torch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.page_unit_checkpoint import (
    STORES_BEHIND_DESCRIPTORS,
    checkpoint_copy_ops_per_batch,
)
from atom.model_engine.state_runtime import StateTransfer
from atom.model_ops.attentions.pool_layout.layer_major_page_unit_geometry import (
    layer_major_page_unit_bases,
    layer_major_page_unit_segments,
    layer_major_page_unit_stream_sizes,
)
from atom.model_ops.attentions.pool_layout.paged_state_copy import (
    DescriptorStaging,
    launch_copy_descriptor,
    plan_segmented_copy,
)
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    SubPoolSpec,
    state_pool,
)
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS, DraftKvBuilder
from atom.spec_decode.draft_window import DraftWindow
from atom.utils import CpuGpuBuffer, envs
from atom.utils.region_graph import TokenGraph

logger = logging.getLogger("atom")

# The step buffers this builder publishes, as one H2D group of its own: the
# target's metadata group is already up by the time a step's slots are known.
DRAFT_STATE_GROUP = "draft_state"

# ATOM_STATE_IMAGE_VERIFY: the images whose sums are kept, and how many copy
# batches pass between two reports.
_VERIFY_IMAGES = 4096
_VERIFY_REPORT_BATCHES = 256

# Rows the kept rows of a step are padded to whole multiples of (`RingRows`): the
# M tile of the context write's GEMMs at a prefill's row counts, which costs the
# same in part.
_ROW_TILE = 256
# Consecutive rows of a step `ReadRows` keeps or leaves together: the most the
# target's sparse prefill attention takes as one tile, whose rows it sums in an
# order that follows from all of them (aiter `pa_sparse_prefill_nvfp4`).
READ_TILE = 8


class RingRows(NamedTuple):
    """The rows of a prefill step that go to a ring, for a context write that
    computes no others (`DraftWindowStateBuilder.ring_rows`)."""

    index: torch.Tensor
    """``[n]`` int64: the rows, ascending, then the last one again as padding."""
    positions: torch.Tensor
    """``[n]`` int64: each row's position."""
    slots: torch.Tensor
    """``[n]`` int64: each row's ring slot, -1 for the padding."""
    step_rows: int
    """The row count of the whole step."""


class ReadRows(NamedTuple):
    """The rows of a prefill step that are read behind the target's last layer: by
    the draft, the ones that go to a ring, and by the LM head, each request's last
    one (`minimax_m3.last_rows`). In whole tiles of `READ_TILE` rows of the step, so
    a request may have two runs of them: its last rows, and its first few where the
    request in front of it ends in their tile."""

    index: torch.Tensor
    """``[n]`` int64: the rows, ascending, then the last one again as padding to a
    recorded token-graph bucket."""
    rows: int
    """The rows without the padding."""
    count: torch.Tensor
    """``[1]`` int32: ``rows`` on the device."""
    cu_seqlens: torch.Tensor
    """``[runs + 1]`` int32: where each run starts in ``index``, and the end."""
    seq_lens: torch.Tensor
    """``[runs]`` int32: the request's tokens up to each run's last row."""
    requests: torch.Tensor
    """``[runs]`` int32: the batch row of each run's request."""
    longest: int
    """The rows of the longest run."""


class DraftWindowStateBuilder(DraftKvBuilder):
    """A draft's KV as per-request rings; `make_pool` None on a stage without
    the draft's layers."""

    # Copy checkpoints of this state may span PP stages: a stage holding none
    # of it takes part with no image of its own.
    paged_checkpoints_span_pipeline = True
    # And may run over a pool other ranks read and fill
    # (`kv_block_pool.shared_pool_state_refusal`). A block another rank hands
    # over carries no ring, but no hit resumes without one: the gate keeps a
    # hit only up to a boundary whose image this rank holds, and the ring holds
    # trailing positions alone, so a prefill from a fresh slot far enough
    # before the prompt's end writes all of it (`StateRebuild`).
    checkpoints_ride_shared_pool = True

    def __init__(
        self,
        model_runner,
        make_pool,
        window: DraftWindow,
        block_size: int | None = None,
        kv_scale: float | None = None,
    ):
        if model_runner.config.decode_context_parallel_size > 1:
            raise ValueError(
                "a draft window kept as per-request state is one ring per rank "
                "of every position; DCP shards positions across ranks"
            )
        super().__init__(model_runner, make_pool, block_size, kv_scale)
        self.window = window
        self.num_state_slots = 0
        self._slot_regions_cache = None
        self._target_regions_cache = None
        self._target_units_cache = None
        self._copy_plan_cache = None
        self._staging = None
        self._ring_columns = None  # j % ring_blocks for each table column j
        # `ring_rows`: the rows staged for this step and those of all of it, or None
        self._ring_rows: tuple[int, int] | None = None
        # The step's `ReadRows`, which its metadata carries to the target
        # (`AttentionMetadataBuilder.build`); None: the last layer computes every row.
        self.read_rows: ReadRows | None = None
        # ATOM_STATE_IMAGE_VERIFY (`_verify_copies`): each image's sums by
        # (region, entry) as stored, by prefix hash; on the device, the
        # restores whose ring disagreed; restores of an image never summed
        # here; and copy batches since the last report.
        self._verify = envs.ATOM_STATE_IMAGE_VERIFY
        self._image_sums: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._verify_mismatches = None
        self.images_unverified = 0
        self._verify_batches = 0
        # The same for images a state tier loads straight into a slot
        # (`verify_loaded_image`, on the tier's load thread): loads checked,
        # on the device those whose ring disagreed, loads of an image never
        # summed here.
        self._load_verify_lock = threading.Lock()
        self.loads_verified = 0
        self._load_mismatches = None
        self.loads_unverified = 0

    @property
    def has_pool(self) -> bool:
        return self._make_pool is not None

    @property
    def kv_pool(self):
        return super().kv_pool if self.has_pool else None

    def build_kv_cache_tensor(self, module):
        return super().build_kv_cache_tensor(module) if self.has_pool else None

    def _pooled_models(self) -> list:
        return super()._pooled_models() if self.has_pool else []

    def release_kv_pools(self) -> None:
        if self.has_pool:
            super().release_kv_pools()

    def ring_entry_bytes(self) -> int:
        """Bytes of one request's ring: 0 on a stage without the draft."""
        if not self.has_pool:
            return 0
        return self.kv_pool.entry_bytes * self.window.ring_blocks

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        return [
            state_pool(STATE_SLOT_CLASS, self.ring_entry_bytes(), entries_per_req=1)
        ]

    def paged_pool_bytes(self, blocks: int) -> int:
        return 0

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        self.num_blocks = blocks
        return {}

    def per_req_pool_bytes(self, entries: dict[str, int]) -> int:
        """The rings as `allocate_per_req_cache` lays them out, the null entry
        included. The runner puts them at the end of its paged allocation when
        a transport registers that allocation whole: MoRI-IO's FABRIC moves a
        ring as a slot (`slot_regions`) and maps nothing else. None of it on a
        stage without the draft."""
        if not self.has_pool:
            return 0
        slots = int(entries.get(STATE_SLOT_CLASS, 0))
        return self.kv_pool.pool_bytes(self.window.first_entry(slots))

    def allocate_per_req_cache(self, entries: dict[str, int], *, buf=None) -> dict:
        """The rings: entry 0 is the null page, then `ring_blocks` a slot. In
        `buf`, zeroed, when the runner set their region of its paged allocation
        aside (`per_req_pool_bytes`); else in memory of their own."""
        self.num_state_slots = int(entries.get(STATE_SLOT_CLASS, 0))
        if not self.has_pool:
            return {}
        runner, pool = self.model_runner, self.kv_pool
        pages = {
            pool.block_size if m.page_tokens is None else m.page_tokens
            for m in self.pool_rows[DRAFT_KV_ROWS]
        }
        if pages != {self.window.read_page}:
            raise ValueError(
                f"the draft reads its window from {sorted(pages)}-token pages; "
                f"its ring is sized for {self.window.read_page}"
            )
        if pool.block_size != runner.block_size:
            raise ValueError(
                f"the draft ring's entries are {pool.block_size} tokens and the "
                f"scheduler's blocks {runner.block_size}; a ring entry is one block"
            )
        # The null entry and every slot's ring: up to the first entry past them.
        pool.allocate(
            self.window.first_entry(self.num_state_slots), runner.device, buf=buf
        )
        logger.info(
            "Allocated draft window rings: %d slots x %d entries of %d B "
            "(window %d)%s",
            self.num_state_slots,
            self.window.ring_blocks,
            pool.entry_bytes,
            self.window.window,
            "" if buf is None else ", at the end of the paged pool's allocation",
        )
        return {}

    def invalidate_pool_rows(self) -> None:
        """Also the addresses read off the pools: a rollout wake rebuilds them."""
        super().invalidate_pool_rows()
        self._slot_regions_cache = None
        self._target_regions_cache = None
        self._target_units_cache = None
        self._copy_plan_cache = None

    def warmup_per_req_cache(self) -> None:
        """As the base warms its copies: one image's spans each onto itself, so
        the first live checkpoint pays no compile or pageable upload."""
        spec = self.model_runner.state_runtime.checkpoint_spec
        if spec is None or not self.has_pool:
            return
        plan = self._copy_plan()
        staging = self._checkpoint_staging()
        rows = staging.rows(0)[: plan.num_spans]
        slots = layer_major_page_unit_bases(_unit_regions(self.slot_regions()), [[0]])
        (bases, _), _ = self._target_units()
        units = np.zeros((1, self._own_units() * len(bases)), np.int64)
        plan.write_descriptor(rows, slots, units)
        rows[:, 1] = rows[:, 0]
        launch_copy_descriptor(staging.upload(0, plan.num_spans), plan)
        if envs.ATOM_PREFILL_JOIN_LAST_BLOCK:
            staging.reserve([STORES_BEHIND_DESCRIPTORS])

    def state_transfer(self) -> StateTransfer:
        window = self.window
        return StateTransfer.copy(
            f"dspark-window-v1:w{window.window}r{window.ring_blocks}"
        )

    def state_transfer_slots(self) -> int:
        return 0

    def checkpoint_image_bytes(self) -> int | None:
        """A ring's published bytes, its fields without their alignment: what
        the slot regions cover and a checkpoint copies."""
        if not self.has_pool:
            return None
        from atom.model_ops.attentions.pool_layout.entry_arena import (
            published_bytes_for,
        )

        per_entry = sum(published_bytes_for(g) for g in self.kv_pool.field_groups)
        return self.window.ring_blocks * per_entry

    def _slot_rows(self, slot: int) -> slice:
        first = self.window.first_entry(slot)
        return slice(first, first + self.window.ring_blocks)

    def _region_tensors(self) -> list[torch.Tensor]:
        return (
            [] if not self.has_pool else [t for _, t in self.kv_pool.region_tensors()]
        )

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        rows = self._slot_rows(slot)
        return [t[rows].reshape(-1).view(torch.uint8) for t in self._region_tensors()]

    def relocate_state_slots(self, pairs: Sequence[tuple[int, int]]) -> None:
        tensors = self._region_tensors()
        if not tensors or not pairs:
            return
        dsts, srcs = [], []
        for src, dst in pairs:
            dsts += [t[self._slot_rows(dst)] for t in tensors]
            srcs += [t[self._slot_rows(src)] for t in tensors]
        torch._foreach_copy_(dsts, srcs)

    def page_unit_segments(self, unit_ids) -> tuple[np.ndarray, np.ndarray]:
        """`(addresses, sizes)` int64 arrays of an image's bytes in the target's
        PAGE units, in copy order: what a state tier puts from."""
        if not self.has_pool:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        regions, entries = self._target_units()
        return layer_major_page_unit_segments(
            regions,
            np.asarray(unit_ids, dtype=np.int64)[: self._own_units()],
            entries=entries,
            image_bytes=self.checkpoint_image_bytes(),
        )

    def page_unit_views(self, unit_ids):
        """A draft window's images are read as `page_unit_segments`."""
        raise NotImplementedError("a draft window's images are read as segments")

    def slot_regions(self):
        """Each pool region's per-slot ring, slot-indexed past the null entry:
        what a checkpoint copies from and a P/D transfer moves."""
        if self._slot_regions_cache is None:
            from atom.kv_transfer.disaggregation.types import KVTransferRegion

            window = self.window
            # A slot's ring is `ring_blocks` entries from `first_entry(slot)`.
            first, ring = window.first_entry(0), window.ring_blocks
            regions = []
            if self.has_pool:
                roles = [role for role, _ in self.kv_pool.region_tensors()]
                for role, (base, entry_bytes) in zip(
                    roles, self.kv_pool.region_layout(), strict=True
                ):
                    regions.append(
                        KVTransferRegion(
                            base_addr=base + first * entry_bytes,
                            total_bytes=self.num_state_slots * ring * entry_bytes,
                            unit_bytes=ring * entry_bytes,
                            semantic_role=f"draft-ring:{role}",
                        )
                    )
            self._slot_regions_cache = regions
        return self._slot_regions_cache

    def _target_regions(self):
        """The target's PAGE regions, block-indexed: where an image is stored."""
        if self._target_regions_cache is None:
            tensors = self.model_runner.attn_metadata_builder.get_kv_transfer_tensors()
            if tensors is None or not tensors.pages:
                raise RuntimeError(
                    "the draft window's checkpoints are stored in the target's "
                    "PAGE units, but the target publishes no PAGE regions"
                )
            self._target_regions_cache = [page.region for page in tensors.pages]
        return self._target_regions_cache

    def _target_units(self) -> tuple[tuple[np.ndarray, np.ndarray], int]:
        """`_target_regions` as the layer-major helpers' `(base, stride)` arrays,
        and the blocks each region holds."""
        if self._target_units_cache is None:
            regions = self._target_regions()
            self._target_units_cache = (
                _unit_regions(regions),
                min(r.total_bytes // r.unit_bytes for r in regions),
            )
        return self._target_units_cache

    def _copy_plan(self):
        if self._copy_plan_cache is None:
            spec = self.model_runner.state_runtime.checkpoint_spec
            regions, _ = self._target_units()
            if int(regions[1].sum()) != spec.page_unit_bytes:
                raise RuntimeError(
                    f"the target publishes {int(regions[1].sum())} B a block but "
                    f"its checkpoint unit is {spec.page_unit_bytes} B"
                )
            self._copy_plan_cache = plan_segmented_copy(
                [r.unit_bytes for r in self.slot_regions()],
                layer_major_page_unit_stream_sizes(regions, self._own_units()),
                spec.image_bytes,
            )
        return self._copy_plan_cache

    def _own_units(self) -> int:
        """Units of an op this stage's image fills; under PP an op names the
        stages' joint count and a smaller image leaves the tail unwritten."""
        spec = self.model_runner.state_runtime.checkpoint_spec
        return -(-spec.image_bytes // spec.page_unit_bytes)

    def _checkpoint_staging(self) -> DescriptorStaging:
        if self._staging is None:
            max_ops = checkpoint_copy_ops_per_batch(
                self.model_runner.config.max_num_seqs
            )
            self._staging = DescriptorStaging(
                max_ops * self._copy_plan().num_spans, self.model_runner.device
            )
        return self._staging

    def reserve_checkpoint_descriptors(self, descriptor_slots) -> None:
        if self.has_pool:
            self._checkpoint_staging().reserve(descriptor_slots)

    def execute_paged_state_copies(
        self, store_ops, restore_ops, descriptor_slot: int = 0
    ) -> None:
        """Copy images between rings and the target's PAGE units, every op of
        both directions in one descriptor and one launch."""
        if not self.has_pool or not (store_ops or restore_ops):
            return
        spec = self.model_runner.state_runtime.checkpoint_spec
        for op in (*store_ops, *restore_ops):
            if op.layout_id != spec.layout_id or op.total_bytes != spec.op_bytes:
                raise RuntimeError(
                    f"draft window checkpoint {op.layout_id!r}/{op.total_bytes} B "
                    f"does not match this worker's {spec.layout_id!r}/"
                    f"{spec.op_bytes} B"
                )
        units = self._own_units()
        plan = self._copy_plan()
        per_op = plan.num_spans
        total = (len(store_ops) + len(restore_ops)) * per_op
        staging = self._checkpoint_staging()
        rows = staging.rows(descriptor_slot)
        if total > rows.shape[0]:
            raise RuntimeError(
                f"a step asked to copy {total // per_op} draft window "
                f"checkpoints, more than its descriptor holds"
            )
        slot_regions = _unit_regions(self.slot_regions())
        (unit_regions, _), at = self._target_units(), 0
        for ops, storing in ((store_ops, True), (restore_ops, False)):
            if not ops:
                continue
            slots = [[op.src_slot if storing else op.dst_slot] for op in ops]
            slot_bases = layer_major_page_unit_bases(slot_regions, slots)
            unit_bases = layer_major_page_unit_bases(
                unit_regions, [op.unit_ids[:units] for op in ops]
            )
            end = at + len(ops) * per_op
            plan.write_descriptor(rows[at:end], slot_bases, unit_bases, forward=storing)
            at = end
        if self._verify:
            # The slots a store reads hold the image now, and still once the
            # launch below has read them: same stream.
            for op in store_ops:
                self._remember_image(op.prefix_hash, op.src_slot)
        launch_copy_descriptor(staging.upload(descriptor_slot, total), plan)
        if self._verify:
            self._check_restores(restore_ops)

    # ----------------------- ATOM_STATE_IMAGE_VERIFY ------------------------ #
    def _image_sums_of(self, slot: int) -> torch.Tensor:
        """A ring's bytes summed by (region, entry), int64, on its device."""
        ring = self.window.ring_blocks
        return torch.stack(
            [
                torch.sum(view.view(ring, -1), dim=1, dtype=torch.int64)
                for view in self.state_entry_views(slot)
            ]
        )

    def _remember_image(self, prefix_hash: int, slot: int) -> None:
        if prefix_hash < 0:
            return
        self._image_sums.pop(prefix_hash, None)
        self._image_sums[prefix_hash] = self._image_sums_of(slot)
        while len(self._image_sums) > _VERIFY_IMAGES:
            self._image_sums.popitem(last=False)

    def _check_restores(self, restore_ops) -> None:
        """Compare each restored ring with its image's sums as stored, on the
        device; report every `_VERIFY_REPORT_BATCHES` copy batches."""
        for op in restore_ops:
            want = self._image_sums.get(op.prefix_hash)
            if want is None:
                self.images_unverified += 1
                continue
            self._image_sums.move_to_end(op.prefix_hash)
            if self._verify_mismatches is None:
                self._verify_mismatches = torch.zeros(
                    (), dtype=torch.int64, device=want.device
                )
            self._verify_mismatches += torch.ne(
                self._image_sums_of(op.dst_slot), want
            ).any()
        self._verify_batches += 1
        if self._verify_batches % _VERIFY_REPORT_BATCHES == 0:
            logger.info(
                "draft window images: %d restores disagreed with their image, "
                "%d restored without sums here; %d of %d state tier loads "
                "disagreed, %d loaded without sums here",
                self.image_mismatches,
                self.images_unverified,
                self.load_mismatches,
                self.loads_verified,
                self.loads_unverified,
            )

    def verify_loaded_image(self, prefix_hash: int, slot: int, stream) -> None:
        """ATOM_STATE_IMAGE_VERIFY: compare a ring a state tier loaded into
        `slot` with its image's sums as stored, on the device, behind the
        load's scatter: on `stream`, where the tier queued it (None: the
        thread's current stream, after a load that waited for its scatter).
        Called on the tier's load thread; a no-op without the flag."""
        if not self._verify or not self.has_pool:
            return
        want = self._image_sums.get(int(prefix_hash))
        if want is None:
            with self._load_verify_lock:
                self.loads_unverified += 1
            return
        with nullcontext() if stream is None else torch.cuda.stream(stream):
            if stream is not None and want.is_cuda:
                # Summed on the forwards' stream: kept from reuse until read.
                want.record_stream(stream)
            disagrees = torch.ne(self._image_sums_of(slot), want).any()
            with self._load_verify_lock:
                if self._load_mismatches is None:
                    self._load_mismatches = torch.zeros(
                        (), dtype=torch.int64, device=want.device
                    )
                self._load_mismatches += disagrees
                self.loads_verified += 1

    @property
    def load_mismatches(self) -> int:
        """State tier loads whose ring disagreed with its image (reads the
        device)."""
        with self._load_verify_lock:
            mismatches = self._load_mismatches
        return 0 if mismatches is None else int(mismatches.item())

    @property
    def image_mismatches(self) -> int:
        """Restores whose ring disagreed with its image (reads the device)."""
        if self._verify_mismatches is None:
            return 0
        return int(self._verify_mismatches.item())

    def get_kv_transfer_tensors(self):
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        regions = list(self.slot_regions())
        ring = self.window.ring_blocks
        # Cut as the writer pages an entry (`page_tokens`, 16 for M3.1): a decode at
        # k times this TP takes the k-th of every page's heads.
        pages = super().get_kv_transfer_tensors().pages if self.has_pool else []
        segments = [
            tuple(heads * width for width in widths) * ring
            for heads, widths in (page.head_major_runs for page in pages)
        ]
        return KVTransferTensors(
            slot_regions=regions,
            num_slots=self.num_state_slots,
            # The same list on every TP size and PP stage that holds the draft.
            slot_region_consumer_indices=list(range(len(regions))),
            slot_region_tp_segments=segments,
            slot_region_tp_replicated=[False] * len(regions),
            tp_replication_factor=1,
        )

    def declare_step_buffers(self, forward_vars: dict) -> None:
        """Each row's ring start and the context slots, under a group of their
        own, and the device-only ring table; before the runner clones its
        forward variables and builds its H2D groups."""
        tables = forward_vars["block_tables"]
        rows, cols = tables.cpu.shape
        tokens = forward_vars["slot_mapping"].cpu.shape[0]
        device = torch.device(self.model_runner.device)
        kwargs = {
            "device": device,
            "pin_memory": device.type == "cuda",
            "publication_group": DRAFT_STATE_GROUP,
        }
        # (first ring entry, holds a ring) a row: the table is built from these on the GPU
        forward_vars["draft_ring_starts"] = CpuGpuBuffer(
            rows, 2, dtype=torch.int32, **kwargs
        )
        forward_vars["draft_ring_slots"] = CpuGpuBuffer(
            tokens, dtype=torch.int64, **kwargs
        )
        if envs.ATOM_DSPARK_CTX_RING_ROWS:
            # `RingRows`' index, positions and slots, one behind the other
            forward_vars["draft_ring_rows"] = CpuGpuBuffer(
                3 * tokens, dtype=torch.int64, **kwargs
            )
        if envs.ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS:
            forward_vars["draft_read_index"] = CpuGpuBuffer(
                tokens, dtype=torch.int64, **kwargs
            )
            # `ReadRows`' count, cu_seqlens, seq_lens and requests, a row each: at
            # most two runs a request, every row 16-byte aligned
            forward_vars["draft_read_runs"] = CpuGpuBuffer(
                4, -(-(2 * rows + 1) // 4) * 4, dtype=torch.int32, **kwargs
            )
        # device-only: the stream orders each step's build after earlier readers
        forward_vars["draft_block_tables"] = torch.zeros(
            rows, cols, dtype=torch.int32, device=device
        )
        self._ring_columns = self.window.entry_offset(
            torch.arange(cols, dtype=torch.int32, device=device)
        ).unsqueeze(0)

    def stage_step(self, batch, running_bs: int, running_tokens: int) -> None:
        """Publish each row's ring start and the ring slot of every target row,
        after the target's metadata (`AttentionMetadataBuilder.build`), then
        build the rows' ring table from the starts on the GPU. A stage without
        the draft has nothing that reads them."""
        if not self.has_pool:
            return
        runner = self.model_runner
        var = runner.forward_vars
        group = runner.h2d_groups[DRAFT_STATE_GROUP]
        # Lists of `batch` index state-holding seqs; `state_rows` maps them to
        # batch rows. A row holding none keeps -1 and writes no ring.
        slots = self.window.request_slots(batch, running_bs)
        starts = var["draft_ring_starts"]
        starts.acquire_write()
        starts.np[:running_bs, 0] = self.window.ring_starts(slots)
        starts.np[:running_bs, 1] = slots >= 0
        group.set_count(starts, running_bs)

        ring_slots = var["draft_ring_slots"]
        ring_slots.acquire_write()
        # Request b's rows are [cu[b], cu[b + 1]) (`build_query_layout`), at ascending
        # positions (`prefill_positions`, `decode_positions`); the rest are padding.
        cu = var["cu_seqlens_q"].np[: running_bs + 1]
        scheduled = int(cu[running_bs])
        positions, row_seq = var["positions"].np, var["batch_id_per_q_token"].np
        seq_ends = positions[np.maximum(cu[1:] - 1, 0)] + 1
        ring_slots.np[:scheduled] = self.window.context_slots(
            positions[:scheduled], row_seq[:scheduled], seq_ends, slots
        )
        ring_slots.np[scheduled:running_tokens] = -1
        group.set_count(ring_slots, running_tokens)
        self._stage_ring_rows(var, group, scheduled, running_tokens)
        self._stage_read_rows(var, group, cu, running_tokens)
        group.publish()
        # Column j of a row holding a ring: start + j % ring_blocks; all 0 without
        # one. On the stream the starts went up on, ahead of the draft reading it.
        rows = starts.gpu[:running_bs]
        table = var["draft_block_tables"][:running_bs]
        torch.mul(rows[:, 1:], self._ring_columns, out=table)
        table.add_(rows[:, :1])

    def _stage_ring_rows(self, var, group, scheduled: int, running_tokens: int) -> None:
        """Count this step's `ring_rows` into ``group``, where leaving the others
        out saves a tile of rows, from the slots `stage_step` staged."""
        self._ring_rows = None
        buffer = var.get("draft_ring_rows")
        # Only a request of more rows than its ring drops any: no decode step has one.
        ring = self.window.ring_tokens
        if buffer is None or scheduled <= ring:
            return
        slots = var["draft_ring_slots"].np[:scheduled]
        kept = np.flatnonzero(slots >= 0)
        rows = -(-kept.size // _ROW_TILE) * _ROW_TILE
        # Under a ring's rows (requests that hold no slot) the GEMMs may take kernels
        # that sum in another order.
        if kept.size < ring or rows >= running_tokens:
            return
        buffer.acquire_write()
        index, positions, to = buffer.np[: 3 * rows].reshape(3, rows)
        index[: kept.size] = kept
        index[kept.size :] = kept[-1]
        positions[:] = var["positions"].np[index]
        to[: kept.size] = slots[kept]
        to[kept.size :] = -1
        group.set_count(buffer, 3 * rows)
        self._ring_rows = rows, running_tokens

    def ring_rows(self, step_rows: int) -> RingRows | None:
        """The rows of the step `stage_step` last staged, of ``step_rows``, that go
        to a ring; None where its context write takes every row: the switch is off,
        too few rows drop, or it is not that step's."""
        if self._ring_rows is None or self._ring_rows[1] != step_rows:
            return None
        rows, _ = self._ring_rows
        staged = self.model_runner.forward_vars["draft_ring_rows"].gpu[: 3 * rows]
        return RingRows(*staged.view(3, rows), step_rows)

    def _stage_read_rows(self, var, group, cu: np.ndarray, running_tokens: int) -> None:
        """Set `read_rows` for this step and count its buffers into ``group``, where
        a smaller recorded pass holds them; ``cu``: where each batch row's rows
        start (`stage_step`)."""
        self.read_rows = None
        index = var.get("draft_read_index")
        scheduled, ring = int(cu[-1]), self.window.ring_tokens
        if index is None or scheduled <= ring:
            return
        read = var["draft_ring_slots"].np[:scheduled] >= 0
        # As `_stage_ring_rows`: fewer rows may take kernels of another sum order.
        if np.count_nonzero(read) < ring:
            return
        read[cu[1:][np.diff(cu) > 0] - 1] = True
        tiles = np.logical_or.reduceat(read, np.arange(0, scheduled, READ_TILE))
        rows = np.flatnonzero(np.repeat(tiles, READ_TILE)[:scheduled])
        # A size the server recorded has every kernel built.
        size = TokenGraph.bucket(rows.size, "prefill")
        size = size or -(-rows.size // _ROW_TILE) * _ROW_TILE
        if size >= running_tokens:
            return
        index.acquire_write()
        index.np[: rows.size] = rows
        index.np[rows.size : size] = rows[-1]
        seq, at = var["batch_id_per_q_token"].np[rows], var["positions"].np[rows]
        starts = np.flatnonzero(
            np.concatenate(([True], (np.diff(seq) != 0) | (np.diff(at) != 1)))
        )
        n = starts.size
        runs = var["draft_read_runs"]
        runs.acquire_write()
        runs.np[0, 0] = rows.size
        runs.np[1, :n], runs.np[1, n] = starts, rows.size
        ends = runs.np[1, 1 : n + 1]
        runs.np[2, :n] = at[ends - 1] + 1
        runs.np[3, :n] = seq[starts]
        group.set_count(index, size)
        group.set_count(runs, 4)
        self.read_rows = ReadRows(
            index=index.gpu[:size],
            rows=rows.size,
            count=runs.gpu[0, :1],
            cu_seqlens=runs.gpu[1, : n + 1],
            seq_lens=runs.gpu[2, :n],
            requests=runs.gpu[3, :n],
            longest=int((ends - starts).max()),
        )


def _unit_regions(regions) -> tuple[np.ndarray, np.ndarray]:
    """`KVTransferRegion`s as `(base, stride)` arrays: unit i of region r at
    `base[r] + i * stride[r]`, which a reverse-indexed region is not."""
    if any(r.reverse_indexed for r in regions):
        raise RuntimeError("a draft window checkpoint addresses its units forward")
    return (
        np.array([r.base_addr for r in regions], dtype=np.int64),
        np.array([r.unit_bytes for r in regions], dtype=np.int64),
    )


__all__ = ["DRAFT_STATE_GROUP", "DraftWindowStateBuilder", "ReadRows", "RingRows"]
