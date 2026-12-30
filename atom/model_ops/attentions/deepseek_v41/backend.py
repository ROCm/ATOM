# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM scheduling adapter for the eager CSA2 paged runtime."""

import logging
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.model_hooks import CaptureBatch, DecodeRound
from atom.model_engine.state_runtime import StateTransfer
from atom.model_loader.weight_utils import local_model_dir
from atom.model_ops.attentions.backends import (
    AttentionBackend,
    AttentionMetadataBuilder,
    CommonAttentionBuilder,
)
from atom.model_ops.attentions.deepseek_v4_attn import (
    DeepseekV4AttentionMetadataBuilder,
)
from atom.model_ops.attentions.deepseek_v41.prefill_tile import _prefill_query_tile
from atom.model_ops.attentions.pool_layout.sub_pool_spec import page_pool, state_pool
from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace
from atom.model_ops.engram.device.hashing import (
    EngramBatch,
    engram_compress,
    engram_cursor_rows,
)
from atom.model_ops.engram.device.runtime import EngramInputPreparer
from atom.model_ops.engram.device.staging import (
    EngramRowsView,
    EngramStep,
    engram_staging,
)
from atom.model_ops.v4_kernels import make_compress_plans, move_compress_plans
from atom.models.deepseek_v41.bounded_replay import (
    DecoderGraphSelector,
    ReplayPlan,
    decoder_replay_unsupported,
    lay_out_tail,
    tail_spans,
    tail_width,
)
from atom.models.deepseek_v41.pool_geometry import build_v41_pool_geometry
from atom.utils import CpuGpuBuffer, envs
from atom.utils.forward_context import (
    AttentionMetaData,
    AttnState,
    Context,
    RoundService,
)
from atom.utils.tbo import NUM_TBO_UBATCHES

from .a8w4_attention import configured_a8w4_attention
from .cache import PagedAttentionCache
from .checkpoints import StateCopies
from .fp8_attention import native_fp8_attention_on
from .metadata import (
    RequestSpan,
    prepare_batch_step,
    stage_positions,
    visible_buffer_name,
)
from .score_planner import ScorePlanner

logger = logging.getLogger("atom")


def _single_step_planned(model_runner) -> bool:
    """Whether the gfx1250 single-launch decode step will wrap this runner's
    model (``mono.gfx1250``). Taken once, here: its install, right after this
    builder is made, reads the builder's copy."""
    from atom.models.deepseek_v41.mono import gfx1250

    return gfx1250.single_step_planned(
        model_runner.config, getattr(model_runner, "drafter", None)
    )


# the forward_vars buffer of Engram's live count and dead flags (``EngramStep``)
ENGRAM_ROWS = "v41_engram_rows"
# the prefix of the step buffers a bounded replay's decoder rows publish into
DECODER_ROWS = "tail_"


def _compress_plan_buffer_names(ratio):
    return {
        "compress": f"v4_compress_plan_{ratio}",
        "write": f"v4_write_plan_{ratio}",
        "key_rope": f"v41_key_rope_positions_{ratio}",
    }


@dataclass
class _Unsettled:
    """A step staged before the previous verify's status (`_prepare_step`),
    finished once it is taken (`take_spec_status`): its requests' final heads
    (``final_heads`` takes the status), what restages over them, and the
    group that publishes the step. ``state_owed``: `prepare_model_inputs`
    left the state that reads the heads (`prepare_state`) to the settle."""

    batch: object
    spans: list
    metadata: object
    final_heads: Callable
    planners: tuple
    group: object
    state_owed: bool = False


class DeepseekV41Backend(AttentionBackend):
    @staticmethod
    def get_name():
        return "CSA2"

    @staticmethod
    def get_builder_cls():
        return DeepseekV41MetadataBuilder


# Where the fused SWA window producer was measured (`_prefill_window_fusion`).
_WINDOW_FUSION_ARCHES = ("gfx950", "gfx1250")


def _gfx_runtime():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def _validate_mixed_fp8(config, device):
    """The BF16-query fallback over MXFP8 planes serves separate steps only."""
    if config.plugin_config is not None or config.kv_cache_dtype != "fp8":
        return
    if not config.enable_mixed_prefill_decode:
        return
    tp = 1 if config.enable_dp_attention else config.tensor_parallel_size
    model = config.hf_config
    if not native_fp8_attention_on(
        torch.device(device), model.num_attention_heads // tp, model.head_dim
    ):
        raise ValueError(
            "DeepSeek-V4.1 mixed scheduling with FP8 KV requires native MXFP8 "
            "sparse attention. Disable mixed scheduling or use BF16 KV."
        )


class DeepseekV41MetadataBuilder(CommonAttentionBuilder):
    tbo_comm_stream_priority = -1
    # the step staged before the previous verify's status, until it is taken
    # (`take_spec_status`)
    _unsettled: _Unsettled | None = None

    # Reuse V4's publisher and staging contract, including fixed addresses and
    # running_bs padding. Only pool-slot -> physical-row geometry differs.
    _stage = DeepseekV4AttentionMetadataBuilder._stage
    _populate_state_slot_mappings = (
        DeepseekV4AttentionMetadataBuilder._populate_state_slot_mappings
    )

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        # Plans, state slots and step rows: one group for a prefill's and a
        # decode's step alike; a prefill TBO microbatch's step and plans its
        # own. Derived from their producer groups.
        def members(groups, extra=()):
            return tuple(
                name
                for name, buffer in self.model_runner.forward_vars.items()
                if isinstance(buffer, CpuGpuBuffer)
                and (buffer.publication_group in groups or name in extra)
            )

        groups = super().h2d_group_members()
        groups["step_metadata"] = members(
            ("v4_plans", "v4_state", "v41_step", "mixed_v41_step"), ("block_tables",)
        )
        if self.model_runner.config.enable_tbo:
            for i in range(NUM_TBO_UBATCHES):
                groups[f"ub{i}_prefill_metadata"] = members(
                    (f"ub{i}_v4_plans", f"ub{i}_v41_step")
                )
        return groups

    @staticmethod
    def _physical_slots(pool_slots):
        # V4's unified plane reverses pool slots. V4.1's EntryMajorArena uses
        # the scheduler's slot index directly.
        return pool_slots

    def __init__(self, model_runner):
        self.block_size = model_runner.block_size
        super().__init__(model_runner)
        _validate_mixed_fp8(model_runner.config, self.device)
        model_runner.forward_vars.update(
            DeepseekV4AttentionMetadataBuilder._state_slot_buffers(
                self.max_bs, self.device, read_side=False
            )
        )
        # The V4.1 step producer fills it together with per-ratio visibility.
        model_runner.forward_vars["positions"].publication_group = "v41_step"
        if getattr(model_runner.config, "enable_mixed_prefill_decode", False):
            # Token assembly uses the common prefix for decode rows only.
            # The extend attention reads both request kinds in the same step.
            model_runner.forward_vars.update(
                self._step_buffer_copies(
                    "mixed_", ("cu_seqlens_q", "batch_id_per_q_token")
                )
            )
        self.config = model_runner.config.hf_config
        speculative = model_runner.config.speculative_config
        num_drafts = 0 if speculative is None else speculative.num_speculative_tokens
        # Whether a serving prefill gets a decoder tail (`_publish_decoder`):
        # the runtime model replays exactly when this holds
        # (`DeepseekV41RuntimeModel.__init__`).
        self._decoder_replays = (
            getattr(model_runner.config, "enable_decoder_swa_bounded_replay", False)
            and decoder_replay_unsupported(self.config) is None
        )
        self.geometry = build_v41_pool_geometry(
            self.config,
            self.block_size,
            kv_dtype=model_runner.config.kv_cache_dtype,
            speculative_tokens=num_drafts,
            index_fp4=model_runner.config.index_cache_dtype == "fp4",
            index_layout=model_runner.config.index_cache_layout,
        )
        model_runner.forward_vars.update(
            self._compress_plan_buffers(
                self.geometry, self.max_num_batched_tokens, self.max_bs, self.device
            )
            | self._visible_buffers(
                self.geometry, self.max_num_batched_tokens, self.device
            )
            | self._engram_rows_buffer(self.max_num_batched_tokens, self.device)
        )
        # The planner's fixed rows and their child copies count against the
        # PAGE budget too. Bind the scorer after its storage has been sized.
        score_planner = None
        if self.geometry.index_fp4:
            score_planner = ScorePlanner(
                None,
                (ratio for ratio, _ in self.geometry.compress_ratios),
                self.max_num_batched_tokens,
            )
            self.add_step_planner(score_planner)
        # Producer-side SWA window fusion for FP8 KV and A8W4 (FP4 KV) prefill,
        # TP or DP attention, decoder bounded replay on or off, on the arches it
        # was measured on. Plugins publish their own steps, and TBO and
        # disaggregated decode were not measured: those keep the plain snapshot
        # and the deferred commit.
        fp8 = self.geometry.kv_dtype == "fp8"
        self._prefill_window_fusion = (
            model_runner.config.plugin_config is None
            and not model_runner.config.disagg_is_decode
            and not model_runner.config.enable_tbo
            and _gfx_runtime() in _WINDOW_FUSION_ARCHES
            and (fp8 or configured_a8w4_attention(model_runner.config, self.device))
        )
        # Prefill TBO microbatches publish their steps into `ub{i}_` copies of
        # the step buffers, owned by the runner like every other builder's
        # (V4, MLA, MHA): one set per microbatch. Reuse is fenced twice. The
        # pinned host sources wait for the H2D publication owner's completion
        # event. The device copies, and each microbatch's indptr fill (by its
        # first reader), are issued on the compute stream, after every reader
        # of the last forward's: the workers' side streams
        # rejoin it inside attention, and `UBatchWrapper._run_ubatches` orders
        # the comm stream before it however the microbatches exit. These fixed
        # allocations precede the memory profile: get_num_blocks accounts
        # for them in peak/current PyTorch bytes, outside the KV pool. They
        # remain resident across KV release, like the parent forward buffers.
        # One SWA staging source per execution owner, not per attention layer.
        # Layers consume it serially; TBO children overlap and need disjoint
        # sources. Reserve before profiling so this scratch is in the budget.
        self._prefill_window_staging = (
            torch.empty(
                (self.max_bs * self.geometry.ring_slots + self.max_num_batched_tokens)
                * self.geometry.window_row_bytes,
                dtype=torch.uint8,
                device=self.device,
            )
            if self.geometry.window_fp8
            else None
        )
        if model_runner.config.enable_tbo:
            self._ubatch_prefill_window_staging = [
                (
                    torch.empty_like(self._prefill_window_staging)
                    if self._prefill_window_staging is not None
                    else None
                )
                for _ in range(NUM_TBO_UBATCHES)
            ]
            model_runner.forward_vars.update(self._ubatch_step_buffers())
            self._ubatch_indptrs = [
                {
                    ratio: tuple(
                        torch.empty(
                            self.max_num_batched_tokens + 1,
                            dtype=torch.int32,
                            device=self.device,
                        )
                        for _ in range(2)
                    )
                    for ratio in self.geometry.layer_ratios
                }
                for _ in range(NUM_TBO_UBATCHES)
            ]
        # A replaying prefill's decoder runs on rows of its own, the tail,
        # published as a step at addresses of its own (`_publish_decoder`), so
        # a recording of the decoder reads what every replay of it publishes.
        # Fenced like the `ub{i}_` copies.
        if self._decoder_replays:
            model_runner.forward_vars.update(
                self._step_buffer_copies(DECODER_ROWS, self._step_buffer_names())
                | self._decoder_layout_buffers()
            )
        # Before the memory profile, so the budget counts it; and so before
        # the pool is sized, which its packed logits follow: the weights are
        # in, so what is left of the budget bounds the PAGEs from above.
        self.score_workspace = ScoreWorkspace(
            self.geometry,
            self.max_num_batched_tokens,
            self.block_table_cols,
            self.device,
            pages=self._page_bound(model_runner.config.gpu_memory_utilization),
            # A candidate-consuming layer's plane is as wide as the candidate
            # list, which the checkpoint fixes and `max_model_len` does not
            # bound. Short contexts make it the widest plane in the model.
            candidate_blocks=int(getattr(self.config, "candidate_topk_blocks", 0) or 0),
        )
        logger.info(
            "V4.1 score workspace: %s logits, %.2f GiB",
            "packed" if self.score_workspace.packed else "plane",
            self.score_workspace.capacity * 4 / (1 << 30),
        )
        if score_planner is not None:
            score_planner.workspace = self.score_workspace
        # the single-launch decode step's one verdict: the Engram staging below
        # and the step's install (``install_single_step``) both read it
        self.single_step_planned = _single_step_planned(model_runner)
        self.cache = self.copies = self.engram = None
        self.dummy_weights = bool(model_runner.config.load_dummy)
        if not self.dummy_weights and self.config.engram_layer_ids:
            self.engram = EngramInputPreparer.from_checkpoint(
                local_model_dir(model_runner.config.model),
                self.config,
                self.max_num_batched_tokens,
                self.device,
                # a persistent single-launch decode step (gfx1250 mono) cannot
                # share the GPU with a side-stream collective: decided here,
                # before the staging's storage and IPC registration
                side_stream_collective=not self.single_step_planned,
            )

    step_planners = ()
    _decoder_replays = False
    # The model's decode round (`use_decode_round`), None for a model without
    # one.
    decode_round: DecodeRound | None = None

    def use_decode_round(self, decode_round: DecodeRound) -> None:
        """Have a model's decode round (`model_hooks.DecodeRound`, from its
        install) take part in every step: the device verdict a step consumes,
        its routing decision, its layout and its commit."""
        self.decode_round = decode_round

    def consumes_device_verdict(self, batch, max_seqlen_q) -> bool:
        """The model's decode round's answer, False without one."""
        return self.decode_round is not None and (
            self.decode_round.consumes_device_verdict(batch, max_seqlen_q)
        )

    def add_step_planner(self, planner):
        """Have `planner` lay its per-step tables out of each step's staged rows
        (`prepare_batch_step`), in buffers of its own published with the step,
        and hand the step what it works out on the host (`StepPlan`). Before
        the forward buffers are bound to their publication."""
        self.model_runner.forward_vars.update(planner.buffers(self.device, "v41_step"))
        self.step_planners = (*self.step_planners, planner)

    @staticmethod
    def _compress_plan_buffers(geometry, max_num_batched_tokens, max_bs, device):
        """Fixed-address plan buffers, sized for prefill.

        A forward writes into these and slices the grid down; the pointers
        never move, which is what lets a captured graph replay another step's
        plan. Static so a hand-assembled `forward_vars` declares them from here
        rather than from a second copy of the sizing.
        """
        retained = max(geometry.speculative_tokens + 1, 1)
        buffers = {}
        for ratio, _ in geometry.compress_ratios:
            names = _compress_plan_buffer_names(ratio)
            # Whichever regime is larger: a prefill's tight grid over its own
            # tokens, or the fixed `running_bs * per-seq bound` a CUDAGraph
            # decode cuts, which does not shrink with the batch. Sizing off
            # the tokens alone is how the write plan came out four rows short
            # of the six a six-token verify step declares.
            sizes = {
                # One boundary per `ratio` tokens, plus the partial group each
                # request can open; at most `ceil(q / ratio)` per request.
                names["compress"]: max(
                    max_num_batched_tokens // ratio + max_bs,
                    max_bs * -(-retained // ratio),
                ),
                # A bound, not a token count: the plan keeps a request's last
                # `max(K_pool, 1 + speculative_tokens)` positions.
                names["write"]: max(
                    min(max_num_batched_tokens, max_bs * max(ratio, retained)),
                    max_bs * retained,
                ),
            }
            for name, rows in sizes.items():
                buffer = CpuGpuBuffer(
                    rows,
                    4,
                    dtype=torch.int32,
                    device=device,
                    pin_memory=device != "cpu",
                    publication_group="v4_plans",
                )
                # Sentinel, so a capture before the first real forward reads
                # rows the kernels skip rather than zeros -- which would name
                # request 0 at position 0.
                buffer.cpu.fill_(-1)
                buffer.copy_to_gpu()
                buffers[name] = buffer
            # Beside the plan, never a fifth column in it: the fused kernel's
            # row is a 16-byte 4xi32 struct it loads once. int64 so the RoPE
            # ABI's own cast to int64 is a no-op.
            key_rope = CpuGpuBuffer(
                sizes[names["compress"]],
                dtype=torch.int64,
                device=device,
                pin_memory=device != "cpu",
                publication_group="v4_plans",
            )
            # What a sentinel row works out to, so a pre-forward capture reads
            # the value every forward writes.
            key_rope.cpu.fill_(-ratio)
            key_rope.copy_to_gpu()
            buffers[names["key_rope"]] = key_rope
        return buffers

    def _plan_buffers(self, buffers):
        """`make_compress_plans`'s ``plan_buffers`` among ``buffers``, by ratio
        and role."""
        return {
            ratio: {
                role: buffers[name]
                for role, name in _compress_plan_buffer_names(ratio).items()
            }
            for ratio, _ in self.geometry.compress_ratios
        }

    def _compress_plans(
        self,
        spans,
        buffers,
        *,
        group,
        extra_write,
        write_from,
        running_bs=None,
        max_q_len=None,
    ):
        """``spans``' compression plans (`make_compress_plans`), staged into
        ``buffers``' plan buffers and counted into ``group``. ``running_bs`` /
        ``max_q_len``: the fixed grid of a step a graph records; neither for a
        prefill's tight one."""
        return make_compress_plans(
            np.asarray([span.length for span in spans], dtype=np.int32),
            np.asarray([span.end for span in spans], dtype=np.int32),
            self.geometry.compress_ratios,
            plan_buffers=self._plan_buffers(buffers),
            group=group,
            running_bs=running_bs,
            max_q_len=max_q_len,
            extra_write=extra_write,
            write_from=write_from,
        )

    @staticmethod
    def _engram_rows_buffer(max_num_batched_tokens, device):
        """Engram's per-forward inputs the forward's graph cannot take as
        arguments: word 0 the live tokens (0: the kernels touch nothing), then
        each token's no-own-id flag (``EngramStep``). Published with the step."""
        return {
            ENGRAM_ROWS: CpuGpuBuffer(
                max_num_batched_tokens + 1,
                dtype=torch.int32,
                device=device,
                pin_memory=device != "cpu",
                publication_group="v41_step",
            )
        }

    @staticmethod
    def _visible_buffers(geometry, max_num_batched_tokens, device):
        """Fixed-address per-ratio visibility, one row per query token.

        Every indexer layer at a ratio reads the same rows, so it is the
        forward's metadata and not any layer's working set.
        """
        return {
            visible_buffer_name(ratio): CpuGpuBuffer(
                max_num_batched_tokens,
                dtype=torch.int32,
                device=device,
                pin_memory=device != "cpu",
                publication_group="v41_step",
            )
            for ratio, _ in geometry.compress_ratios
        }

    def sub_pool_specs(self):
        return [
            page_pool(self.geometry.paged_bytes),
            state_pool(STATE_SLOT_CLASS, self.geometry.state_bytes, entries_per_req=1),
        ]

    def _page_bound(self, utilization):
        """PAGEs the pool can reach at most: the budget the weights leave.

        The pool is sized later from what the memory profile leaves, which
        starts from at least what is allocated now.
        """
        total = torch.cuda.mem_get_info(self.device)[1]
        left = int(total * utilization) - torch.cuda.memory_allocated(self.device)
        return max(1, left // self.geometry.paged_bytes)

    def dp_step_rows(self, batch):
        """Only a native mixed rank runs a compact bounded decoder tail."""
        if not (
            self._decoder_replays
            and self.model_runner.config.enable_mixed_prefill_decode
        ):
            return None
        if batch.is_dummy_run or not batch.is_mixed:
            return 0
        lengths = batch.num_scheduled_tokens[: batch.total_seqs_num_prefill]
        finals = batch.is_final_chunk
        return batch.total_seqs_num_decode + sum(
            min(int(n), self.geometry.window_size)
            for i, n in enumerate(lengths)
            if finals is None or finals[i]
        )

    def step_needs_eager(self, batch):
        """An image prefill or a step needing several score bands runs eagerly.

        A text mixed extend uses the prefill token graph: its eager attention
        regions read the live request layout, including the one-token decodes.

        A row sees at most its request's context; shared prefixes, counted
        once in the pool, are why the pool-sized buffer can fall short.
        """
        if batch.total_tokens_num_prefill > 0 and batch.multimodal_data:
            return True
        return not self.score_workspace.fits(
            batch.num_scheduled_tokens, batch.context_lens
        )

    def state_transfer(self):
        # Encoder SWA bounded replay: a hit rebuilds the state from the PAGE
        # below it instead of restoring a checkpoint (`BlockManager.
        # replay_start`).
        if self.model_runner.config.enable_encoder_swa_bounded_replay:
            return StateTransfer.replay()
        return StateTransfer.copy(self.geometry.layout_id)

    def checkpoint_image_bytes(self):
        return self.geometry.checkpoint_image_bytes

    def allocate_kv_cache_tensors(self, *, blocks, buf):
        self.num_blocks = blocks
        return {}

    def allocate_per_req_cache(self, entries):
        # The arena is allocated here rather than carved from the runner's
        # paged buffer (`paged_pool_bytes` is zero), so this is where a pool a
        # KV connector provides has to be taken from. ATOM's own pool keeps
        # the cache's allocations as they are.
        memory = self.model_runner._kv_pool_memory()
        self.cache = self._allocate_cache(
            self.num_blocks,
            entries[STATE_SLOT_CLASS],
            allocate_backing=memory.allocate if memory.single_allocation else None,
        )
        self.copies = StateCopies(
            self.cache, self.model_runner.state_runtime.checkpoint_spec, self.max_bs
        )
        return {}

    def _allocate_cache(self, blocks, slots, *, allocate_backing=None):
        return PagedAttentionCache(
            self.geometry,
            blocks,
            slots,
            self.device,
            max_tokens=self.max_num_batched_tokens,
            workspace=self.score_workspace,
            prefill_window_staging=self._prefill_window_staging,
            allocate_backing=allocate_backing,
        )

    def owned_pool_layout(self):
        """`(arena, PAGE regions)` of the pool this builder allocated itself.

        A PAGE unit is one scheduler block: its main page and its rows in every
        index plane (`PagedAttentionCache.unit_regions`). The STATE slots after
        the paged extent are not in any region -- a block's bytes are the PAGE
        alone, which is all a prefix hit reuses under encoder bounded replay.
        """
        from atom.kv_transfer.disaggregation.types import KVTransferRegion

        cache = self.cache
        # `arena` is the one allocation a connector's memory handed out (the
        # BF16 arena, or the slab the quantized source buffers are cut from);
        # None when the pool is ATOM's own.
        if cache is None or cache.arena is None:
            return None
        regions = [
            KVTransferRegion(base, cache.num_pages * unit, unit)
            for base, unit in cache.unit_regions()
        ]
        return cache.arena, regions

    def copy_paged_blocks(self, copies):
        """Every region of a PAGE unit (`unit_regions`: its main pages and its
        rows in each index plane), from `copies[i][0]` to `copies[i][1]`: one
        gather and one scatter per region."""
        # Staged through pinned memory: a pageable host-to-device copy waits
        # for the device, which here would stall the step's whole launch.
        ids = torch.tensor(copies, dtype=torch.int64).t().contiguous()
        if self.device != "cpu":
            ids = ids.pin_memory()
        ids = ids.to(self.device, non_blocking=True)
        src, dst = ids[0], ids[1]
        cache = self.cache
        planes = [view for _, view in cache.page_regions] + [
            plane for owned in cache.index_planes.values() for plane in owned
        ]
        for plane in planes:
            plane.index_copy_(0, dst, plane.index_select(0, src))

    def state_entry_views(self, slot):
        return self.copies.entries(slot)

    def relocate_state_slots(self, pairs):
        self.copies.relocate(pairs)

    def execute_paged_state_copies(self, stores, restores, descriptor_slot=0):
        self.copies.execute(stores, restores, descriptor_slot=descriptor_slot)

    def reserve_checkpoint_descriptors(self, descriptor_slots):
        self.copies.staging.reserve(descriptor_slots)

    def get_kv_transfer_tensors(self):
        """PAGE units and the native checkpoint contract, for `lmcache_mp` and
        `mooncake_store`.

        A PAGE unit is its main page plus that page's rows in each index plane
        (`PagedAttentionCache.unit_regions`; an FP4 owner has two, its values
        and its scales). Each plane is published whole as one region, in that
        order -- the order `StateCopies` cuts a checkpoint
        image into, which `build_native_state_mp_layout` aliases unit by unit.

        For P/D (`slot_regions`): all regions belonging to a STATE slot.
        Quantized windows use one data/scale region per layer. Together they hold every
        layer's window ring -- the decoder's bounded-replay tail and the DSpark
        context layers included -- plus the compressor rings and the cursor, so
        it is all a consumer needs to decode and draft from the prompt's end.
        """
        runner = self.model_runner
        if not getattr(runner.config, "kv_transfer_config", None):
            return None
        from atom.kv_transfer.disaggregation.page_region import page_region
        from atom.kv_transfer.disaggregation.types import (
            KVTransferRegion,
            KVTransferTensors,
        )

        if self.cache is None:
            raise RuntimeError(
                "DeepSeek-V4.1 publishes transfer regions after allocation"
            )
        names = [name for name, _ in self.cache.geometry.index_planes]
        if self.cache.geometry.index_fp4:
            # Equal byte widths do not imply equal physical layout. Mooncake
            # checks these roles before writing any PAGE.
            names = [f"{name}_fp4_{self.cache.geometry.index_layout}" for name in names]
        planes = [(f"dsv41.{name}", view) for name, view in self.cache.page_regions] + [
            (f"dsv41.{name}_plane.{owner}", plane)
            for owner, owned in self.cache.index_planes.items()
            for name, plane in zip(names, owned)
        ]
        pages = [page_region(plane, semantic_role=role) for role, plane in planes]
        # None under encoder SWA bounded replay, which keeps no checkpoint
        # (`state_transfer`); P/D needs none -- it moves the live STATE slot.
        spec = runner.state_runtime.checkpoint_spec
        published = [page.region.unit_bytes for page in pages]
        if published != [size for _, size in self.cache.unit_regions()] or (
            spec is not None and sum(published) != spec.page_unit_bytes
        ):
            raise RuntimeError(
                "DeepSeek-V4.1 transfer regions do not match the PAGE unit: "
                f"regions={published}, cache={self.cache.unit_regions()}, "
                f"checkpoint={None if spec is None else spec.page_unit_bytes}"
            )
        # No cache dimension is split across TP: every rank holds the same PAGE
        # and STATE bytes, as DeepSeek-V4's compressed cache does.
        tp_size = int(getattr(runner.config, "tensor_parallel_size", 1) or 1)
        # The STATE slot travels as one slot-indexed region the connector
        # writes straight across (`src_slot * unit` to `dst_slot * unit`). The
        # consumer posts the write only once its device ran the in-flight step
        # of the slot's previous tenant
        # (`MooncakeConnector._post_queued_write_requests`,
        # `MoRIIOFabricConnector._start_gated_recvs`).
        from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
        from atom.models.deepseek_v41.config import V41_PD_CONNECTORS

        states = self.cache.state_regions
        # MoRIIO is admitted only with `moriio_backend` fabric (`moriio_fabric`),
        # which moves these in the PAGE batch.
        leaves = KVConnectorFactory.leaf_connectors(runner.config) or ()
        p_d = not V41_PD_CONNECTORS.isdisjoint(name for name, _ in leaves)
        return KVTransferTensors(
            pages=pages,
            # `lmcache_mp` moves STATE through `execute_paged_state_copies`.
            slot_regions=(
                [
                    KVTransferRegion(
                        state.data_ptr(),
                        state.numel(),
                        state.shape[1],
                        semantic_role=f"dsv41.{name}",
                    )
                    for name, state in states
                ]
                if p_d
                else []
            ),
            num_slots=self.cache.num_slots if p_d else 0,
            tp_replication_factor=tp_size,
            native_state_tp_replication_factor=tp_size,
            paged_state_checkpoint_spec=spec,
            # Under encoder SWA bounded replay there is no checkpoint to copy:
            # `lmcache_mp` moves PAGE alone and every hit replays.
            execute_paged_state_copies=(
                None if spec is None else self.execute_paged_state_copies
            ),
            paged_state_region_count=len(pages),
        )

    def warmup_per_req_cache(self):
        self.copies.warmup()

    @property
    def kv_release_refusal(self) -> str | None:
        return (
            "DeepSeek-V4.1's arena and runner-held buffers sit outside what "
            "a release frees"
        )

    @contextmanager
    def temporary_profile_cache(self, blocks: int):
        """Private PAGE/STATE for the real mixed sweep before serving KV is sized."""
        runner = self.model_runner
        if self.cache is not None:
            raise RuntimeError("Mixed profiling must precede serving KV allocation")
        # No connector owns this scratch allocation. Probes read and write it
        # through exactly the same cache API as a serving forward.
        try:
            self.cache = self._allocate_cache(
                blocks, runner.pool_plan.entries[STATE_SLOT_CLASS]
            )
            yield
        finally:
            torch.cuda.synchronize()
            self._clear_staged_engram_step()
            self.cache = None

    def seed_mixed_profile_state(self, batch, pages):
        """Install the synthetic prefix cursor in the currently bound cache.

        Both workspace profiling and post-KV priming start each request at
        an arbitrary cached prefix whose preceding steps never ran.
        """
        cache = self.cache
        previous_pages, previous_slots = cache.mixed_profile_extent
        cache.mixed_profile_extent = (
            max(previous_pages, pages),
            max(previous_slots, max(batch.state_slots_committed) + 1),
        )
        cursor = cache.cursor
        slots = torch.as_tensor(batch.state_slots_committed, device=cursor.device)
        starts = np.asarray(batch.context_lens) - batch.num_scheduled_tokens
        cursor[slots, 0] = torch.as_tensor(
            starts, device=cursor.device, dtype=cursor.dtype
        )
        cursor[slots, 1:] = -1

    def _clear_staged_engram_step(self):
        if self.engram is not None and self.engram.host.overlap is not None:
            # The staged step points into the pool through its cursor.
            self.engram.host.overlap.step = None

    def reset_cache_after_capture(self) -> None:
        """Undo post-KV priming's writes. A regular graph capture has no such extent."""
        if self.cache is not None and self.cache.mixed_profile_extent[0]:
            self.cache.clear_mixed_profile()
            self._clear_staged_engram_step()

    def release_kv_pools(self):
        # Release PAGE/STATE views only. Runner-owned forward buffers and
        # ubatch indptrs are persistent, already counted in the KV budget.
        # H2D publication retains their fixed addresses across sleep/wake.
        self.cache = self.copies = None

    def recapture_block_reason(self) -> str | None:
        if self.cache is None:
            return "KV cache is not bound (e.g. engine is sleeping)"
        return None

    def close(self):
        if self.engram is not None:
            self.engram.close()
            self.engram = None
        self.release_kv_pools()

    def _prepare(
        self,
        batch,
        running_bs,
        running_tokens,
        *,
        max_q_len=None,
        tentative=False,
        is_prefill=False,
        start_positions=None,
        engram_live=True,
        ubatch_slices=None,
        final_heads=None,
        buffers=None,
        uniform_decoder_tail=False,
        decoder_tail_rows=0,
    ):
        """``engram_live`` False: Engram's forward kernels run on no token (a
        capture: they record on serving's buffers, touching none).
        ``ubatch_slices``: a TBO prefill's micro-batches, each a step of its
        own staged and published with this one.
        ``final_heads``: returns the requests' heads once they are known; the
        step is staged at ``start_positions`` until then (`_settle_heads`)."""
        spans, rows, offset, next_page = [], [], 0, 0
        slots = batch.state_slots_committed
        if not batch.is_dummy_run and len(slots) != batch.total_seqs_num:
            raise ValueError("CSA2 requires a STATE slot for every scheduled request")
        for i, (request_id, length, end) in enumerate(
            zip(batch.req_ids, batch.num_scheduled_tokens, batch.context_lens)
        ):
            length, end = int(length), int(end)
            # A fabricated request stands where its batch puts it (a warmup
            # verify comes with its prefix): it has no previous verdict to
            # shift its start (`start_positions`) or settle it later.
            position = (
                end - length
                if start_positions is None or batch.is_dummy_run
                else int(start_positions[i])
            )
            if batch.is_dummy_run:
                # Only its storage differs: private scratch, since a dummy
                # rank may never mutate a live slot or PAGE, even when its
                # fabricated block ID is 0.
                count = -(-(position + length) // self.block_size)
                blocks = np.arange(next_page, next_page + count, dtype=np.int32)
                next_page += count
                slot = len(spans)
            else:
                blocks = batch.block_tables[i]
                slot = slots[i]
            spans.append(RequestSpan(request_id, position, offset, length, slot))
            rows.append(blocks)
            offset += length
        if offset != batch.total_tokens_num or running_tokens < offset:
            raise ValueError("CSA2 batch token spans disagree with the runner")
        resumes, floors, cached_until, histories = (
            (None,) * 4
            if batch.is_dummy_run or not batch.replaying
            else self._replay_layout(batch.replaying, spans)
        )
        # Fabricated requests get private scratch.
        cache = (
            PagedAttentionCache(
                self.geometry,
                max(next_page, 1),
                max(len(spans), 1),
                self.device,
                max_tokens=running_tokens,
                workspace=self.score_workspace,
                prefill_window_staging=self._prefill_window_staging,
            )
            if batch.is_dummy_run
            else self.cache
        )
        if cache is None:
            raise RuntimeError("CSA2 cache must be allocated before serving")
        return self._prepare_step(
            batch,
            spans,
            rows,
            cache,
            running_bs,
            running_tokens,
            max_q_len=max_q_len,
            tentative=tentative,
            is_prefill=is_prefill,
            engram_live=engram_live,
            replay_layout=(resumes, floors, cached_until, histories),
            ubatch_slices=ubatch_slices,
            final_heads=final_heads,
            buffers=buffers,
            uniform_decoder_tail=uniform_decoder_tail,
            decoder_tail_rows=decoder_tail_rows,
        )

    def _step_group(self, name):
        """The group a step is staged into; none for an
        isolated caller with no runner registry, whose step uploads each
        buffer as it stages it (`prepare_batch_step`)."""
        if getattr(self.model_runner, "h2d_groups", None) is None:
            return None
        return self.model_runner.h2d_groups[name]

    def _prepare_step(
        self,
        batch,
        spans,
        rows,
        cache,
        running_bs,
        running_tokens,
        *,
        max_q_len,
        tentative,
        is_prefill,
        engram_live=True,
        replay_layout=(None, None, None, None),
        uniform_decoder_tail=False,
        decoder_tail_rows=0,
        ubatch_slices=None,
        final_heads=None,
        buffers=None,
    ):
        """``replay_layout``: ``_replay_layout``'s (resumes, floors,
        cached_until, histories) for a resumed prefill, else all None.
        ``final_heads``: `_prepare`'s, taken before the step is published."""
        resumes, floors, cached_until, histories = replay_layout
        offset = sum(span.length for span in spans)
        token_mask = self._token_mask(batch, spans, offset)
        verifying = tentative and bool(spans)
        # The step's one routing decision (`AttentionMetaData.served_by_round`):
        # how much of it the model's decode round takes over.
        decode_round = self.decode_round
        service = (
            RoundService.NONE
            if decode_round is None
            else decode_round.service(
                batch,
                spans,
                running_bs,
                running_tokens,
                max_q_len=max_q_len,
                decode=(verifying and not batch.is_dummy_run)
                or (not is_prefill and all(span.length == 1 for span in spans)),
                tentative=tentative,
                is_prefill=is_prefill,
                resumes=resumes,
                image_rows=not token_mask.all(),
            )
        )
        # The step's one upload, after everything below is staged into it.
        group = self._step_group("step_metadata")
        # Published in span order, including the private dummy slots used at
        # startup.
        state_slot_out = self._populate_state_slot_mappings(
            SimpleNamespace(state_slots_committed=[span.slot for span in spans]),
            len(spans),
            running_bs,
            publication_group=group,
        )
        # One plan per ratio for the whole batch, into the fixed-address
        # buffers. `running_bs` / `max_q_len` cut both plans to a capacity that
        # depends on neither the batch nor its content -- the shape a capture
        # records and every replay has to dispatch -- and sentinel the tail.
        # A prefill passes neither and gets the tight grid.
        # `extra_write`: CSA2's K_pool is 1 or 2, narrower than a verify step,
        # so without the slack the plan drops what a rejection re-exposes.
        # A lean step (`RoundService.LEAN`) has none: nothing it runs reads them.
        lean = service >= RoundService.LEAN
        plans = (
            None
            if lean
            else self._compress_plans(
                spans,
                self.model_runner.forward_vars,
                group=group,
                # Idle ranks replay the same write grid as verifying peers.
                extra_write=self.geometry.speculative_tokens if tentative else 0,
                write_from=resumes,
                running_bs=None if max_q_len is None else running_bs,
                max_q_len=max_q_len,
            )
        )
        live = offset if engram_live and not batch.is_dummy_run else 0
        self._stage(
            ENGRAM_ROWS,
            np.concatenate(([live], ~token_mask)).astype(np.int32),
            publication_group=group,
        )
        step = cache.begin_step(
            spans,
            block_tables=rows,
            tentative=verifying,
            is_prefill=is_prefill,
            buffers=self.model_runner.forward_vars if buffers is None else buffers,
            running_bs=running_bs,
            running_tokens=running_tokens,
            max_q_len=max_q_len,
            state_slot_out=state_slot_out,
            plans=plans,
            planners=self.step_planners,
            lean=lean,
            floors=floors,
            cached_until=cached_until,
            finals=(
                None
                if batch.is_final_chunk is None or batch.is_dummy_run
                else np.asarray(batch.is_final_chunk)
            ),
            start_histories=histories,
            publication_group=group,
            query_prefix_ready=True,
        )
        step.prefill_window_fusion = self._prefill_window_fusion and is_prefill
        step.request_resumes = resumes
        if not step.decode:
            step.query_tile = _prefill_query_tile(running_bs)
        ubatch_slices = ubatch_slices or ()
        ubatch_groups = tuple(
            f"ub{i}_prefill_metadata" for i in range(len(ubatch_slices))
        )
        self._check_metadata_writable(*ubatch_groups)
        ubatch_steps = [
            self._stage_ubatch_step(step, rows, cache, ub_idx, ub)
            for ub_idx, ub in enumerate(ubatch_slices)
        ]
        # A step owing the previous verify's status is published once its heads
        # settle (`take_spec_status`), the rest of its preparation first
        if final_heads is None:
            for staged in (group, *map(self._step_group, ubatch_groups)):
                if staged is not None:
                    staged.publish()
        # A serving prefill, an idle rank's included; not a warmup's, which
        # computes every row.
        if self._decoder_replays and is_prefill and cache is self.cache:
            # A native scheduled batch supplies the prefill/decode boundary.
            # Plugin prefills and synthetic capture batches contain only prefills.
            num_prefills = getattr(batch, "total_seqs_num_prefill", len(spans))
            step.decoder = self._publish_decoder(
                step,
                rows,
                cache,
                running_bs,
                num_prefills=num_prefills,
                uniform_decoder_tail=uniform_decoder_tail,
                decoder_tail_rows=decoder_tail_rows,
            )
        metadata = self._assemble_metadata(
            cache,
            step,
            rows,
            dummy=batch.is_dummy_run,
            token_mask=token_mask,
            served_by_round=service,
        )
        if ubatch_slices:
            metadata.ubatches = [
                self._finish_ubatch_step(metadata, ub_idx, ub, ub_step)
                for ub_idx, (ub, ub_step) in enumerate(zip(ubatch_slices, ubatch_steps))
            ]
        if decode_round is not None:
            decode_round.laid_out(metadata)
        # every step's: none left over from one that never reached the take
        planners = () if lean else self.step_planners
        self._unsettled = (
            None
            if final_heads is None
            else _Unsettled(batch, spans, metadata, final_heads, planners, group)
        )
        return metadata, step.positions

    def take_spec_status(self, processor) -> None:
        """The status the step owes, then the step finished with it
        (`_settle`)."""
        unsettled, self._unsettled = self._unsettled, None
        if unsettled is not None:
            self._settle(unsettled)
        processor.take_deferred_spec_status()

    def _settle(self, u: "_Unsettled") -> None:
        """An unsettled step at its final heads: the requests moved there
        (`_settle_heads`), the step published, then the state that reads where
        they start prepared (``state_owed``: `prepare_model_inputs` left it)."""
        metadata = u.metadata
        step = metadata.step
        self._settle_heads(u.batch, u.spans, step, u.final_heads(), u.planners)
        metadata.max_seqlen_k = max((span.end for span in step.requests), default=0)
        if u.group is not None:
            u.group.publish()
        if u.state_owed:
            self._prepare_state(metadata, on_device=True)

    def _settle_heads(self, batch, spans, step, heads, planners):
        """Move ``spans`` (in place) and their staged ``step`` to ``heads``,
        before the step is published, restaging what a position decides: the
        positions, visible counts and the planners' tables over them
        (`stage_positions`), and the compress plans' positions and boundaries
        (`move_compress_plans`). Nothing else a step stages depends on where
        its requests start."""
        if batch.is_dummy_run:  # fabricated requests have no verdict to move them
            return
        moved = False
        for i, (span, head) in enumerate(zip(spans, heads.tolist())):
            if span.position != head:
                spans[i] = replace(span, position=head)
                moved = True
        if not moved:
            return
        buffers = self.model_runner.forward_vars
        step.request_positions, _, step.planned_host = stage_positions(
            spans,
            buffers,
            buffers["cu_seqlens_q"].np,
            np.asarray([span.length for span in spans], dtype=np.int32),
            step.running_tokens,
            tuple(ratio for ratio, _ in self.geometry.compress_ratios),
            planners,
        )
        if step.plans:
            step.plans = move_compress_plans(
                step.plans,
                self._plan_buffers(buffers),
                buffers["positions"].np[: step.scheduled_tokens],
                step.request_resumes,
            )
        step.requests = tuple(spans)

    def _publish_decoder(
        self,
        step,
        rows,
        cache,
        running_bs,
        *,
        num_prefills=None,
        uniform_decoder_tail=False,
        decoder_tail_rows=0,
    ):
        """The `ReplayPlan` of finishing prefill tails and appended decode
        rows (`tail_spans`), laid out at their live shape on a native mixed
        step without a decoder recording. A shared recording and pure
        prefill both use the request bucket. All paths reuse the
        `DECODER_ROWS` buffers -- one set of
        addresses per request bucket, so its recording (`DecoderGraph`) reads
        what every replay publishes. No compress plan: the forward's
        compression ran over every row."""
        window = self.geometry.window_size
        if num_prefills is None:
            num_prefills = len(step.requests)
        picks = tail_spans(step, window, num_prefills)
        lengths = np.asarray([n for _, n, _ in picks], dtype=np.int32)
        if decoder_tail_rows:
            width = decoder_tail_rows
            if width > self.max_num_batched_tokens or int(lengths.sum()) > width:
                raise ValueError("V4.1 decoder tail does not fit the selected graph")
        elif not uniform_decoder_tail and 0 < num_prefills < len(step.requests):
            # Without a decoder recording, only the last window
            # of a finishing prompt and each decode's anchor reach the tail.
            running_bs = len(picks)
            width = int(lengths.sum())
        else:
            width = tail_width(running_bs, window, self.max_num_batched_tokens)
        layout = lay_out_tail(picks, running_bs, width)
        spans = tuple(
            RequestSpan(span.request_id, span.end - n, int(offset), n, span.slot)
            for (span, n, _), offset in zip(picks, np.cumsum(lengths) - lengths)
        )
        group = self._step_group(f"{DECODER_ROWS}v41_step")

        def stage(name, values, pad_to=None):
            return self._stage(
                f"{DECODER_ROWS}{name}",
                np.asarray(values, dtype=np.int32),
                pad_to,
                publication_group=group,
            )

        slots = stage("state_slot_out", [span.slot for span in spans], running_bs)
        # A finishing prefill rebuilds its decoder ring from the tail. An
        # appended decode continues the ring the previous forward committed.
        window_starts = np.asarray(
            [span.end - n if i < num_prefills else 0 for span, n, i in picks],
            dtype=np.int32,
        )
        floors = stage("replay_start", window_starts, running_bs)
        plan = {
            name: stage(name, getattr(layout, name))
            for name in ("rows", "query_ids", "last", "query_ptrs", "last_rows")
        }
        # The decoder passes' real row counts -- the tail's rows, then layer
        # 39's one per request -- read in place like the step's
        # `scheduled_tokens_gpu`: a recording replays every step of its bucket.
        filled_gpu = stage("filled", [layout.filled])
        finishing_gpu = stage("finishing", [len(picks)])
        tail = prepare_batch_step(
            spans,
            self.device,
            block_tables=[rows[i] for _, _, i in picks],
            is_prefill=True,
            buffers=self._prefixed_buffers(DECODER_ROWS),
            buffer_prefix=DECODER_ROWS,
            running_bs=running_bs,
            running_tokens=width,
            max_q_len=window,
            state_slot_out=slots,
            ratios=tuple(ratio for ratio, _ in self.geometry.compress_ratios),
            publication_group=group,
        )
        if group is not None:
            group.publish()
        tail.request_floors = window_starts
        tail.request_cached_until = np.zeros(len(spans), np.int32)
        # The tile the whole step took: the tail's last layer queries one row a
        # request of ``running_bs``, not of the finishing requests alone.
        tail.query_tile = step.query_tile
        # This tail runs prefill attention, but bypasses cache.begin_step().
        # Bind the same reserved source before eager execution or graph capture.
        cache._reserve_prefill_window(tail)
        cache.publish_replay_layout(tail, running_bs, floors=floors)
        return ReplayPlan(
            tail=tail,
            tail_rows=plan["rows"],
            query_ids=plan["query_ids"],
            last=plan["last"],
            query_ptrs=plan["query_ptrs"],
            last_rows=plan["last_rows"],
            filled=layout.filled,
            filled_gpu=filled_gpu,
            finishing_gpu=finishing_gpu,
            bucket_rows=decoder_tail_rows,
        )

    @staticmethod
    def _assemble_metadata(
        cache,
        step,
        rows,
        *,
        dummy,
        token_mask,
        image_mask=None,
        engram_embeddings=None,
        served_by_round=RoundService.NONE,
    ):
        metadata = AttentionMetaData(
            cu_seqlens_q=step.cu_seqlens_q,
            max_seqlen_q=step.max_q_len,
            max_seqlen_k=max((span.end for span in step.requests), default=0),
            state=AttnState.DECODE if step.decode else AttnState.PREFILL_PREFIX,
        )
        metadata.cache, metadata.step = cache, step
        metadata.served_by_round = served_by_round
        metadata.block_table_rows = rows
        # A bounded replay's `QueryRows`, while a layer runs on some rows only
        metadata.queries = None
        metadata.state_slot_out = step.slots
        metadata.dummy = dummy
        metadata.token_mask = token_mask
        metadata.image_mask = image_mask
        if image_mask is None and not token_mask.all():
            metadata.image_mask = (
                torch.from_numpy(~token_mask).to(step.positions.device).unsqueeze(0)
            )
        metadata.engram_embeddings = (
            {} if engram_embeddings is None else engram_embeddings
        )
        return metadata

    @staticmethod
    def _token_mask(batch, spans, tokens):
        """False where a token carries no id of its own (an image row)."""
        token_mask = np.ones(tokens, dtype=np.bool_)
        for span in spans:
            data = getattr(batch, "multimodal_data", {}).get(span.request_id)
            if data is not None:
                for start, count in data.get("embedding_spans", ()):
                    first, end = max(start, span.position), min(start + count, span.end)
                    if first < end:
                        at = span.offset + first - span.position
                        token_mask[at : at + end - first] = False
        return token_mask

    def _replay_layout(self, replaying, spans):
        """Per span, for the forwards starting below where they resumed
        (`ScheduledBatch.replaying`), 0 for every other: that point, below
        which it writes no global KV; its window floor, the forward's start;
        that point again where its state came along, its ring exact below it;
        and, with Engram, the history its cursor starts at, as a full prefill
        leaves it there."""
        resumes, floors, cached = np.zeros((3, len(spans)), np.int32)
        histories = (
            None
            if self.engram is None
            else np.full((len(spans), self.geometry.history_size), -1, np.int64)
        )
        for k, replay in replaying.items():
            resumes[k], floors[k] = replay.until, spans[k].position
            cached[k] = 0 if replay.rebuilds else replay.until
            if histories is not None:
                mapping = self.engram.mapping
                ids = np.asarray(replay.history_ids, np.int64)
                # An image position, which carries the image id, is DEAD.
                image = getattr(self.config, "image_token_id", None)
                compressed = mapping.compress_tokens(
                    ids, None if image is None else (ids != image)[None]
                )
                histories[k] = mapping.advance_history(None, compressed)[0]
        return resumes, floors, cached, histories

    def query_lengths(self, batch, is_prefill, running_tokens):
        # A step lays out its scheduled spans alone (`_prepare`), a prefill
        # with none included: no padding request.
        return AttentionMetadataBuilder.query_lengths(
            self, batch, is_prefill, running_tokens
        )

    def prepare_request_graph(
        self,
        key,
        batch,
        running_bs,
        running_tokens,
        max_seqlen_q,
        is_prefill,
        ubatch_slices,
        pcp_groups,
    ):
        """Stage the same decoder key on mixed, prefill, decode and idle peers."""
        width = key[1] if isinstance(key, tuple) else 0
        if batch.is_mixed:
            return self.prepare_mixed(
                batch,
                running_bs,
                running_tokens,
                ubatch_slices,
                uniform_decoder_tail=True,
                decoder_tail_rows=width,
            )
        if is_prefill:
            return self.prepare_prefill(
                batch,
                running_bs,
                running_tokens,
                ubatch_slices,
                pcp_groups,
                decoder_tail_rows=width,
            )
        metadata, positions = self.prepare_decode(
            batch, running_bs, running_tokens, max_seqlen_q, ubatch_slices
        )
        self.prepare_decoder_peer(metadata, running_bs, decoder_tail_rows=width)
        return metadata, positions

    def prepare_prefill(
        self,
        batch,
        running_bs,
        running_tokens,
        ubatch_slices=None,
        pcp_groups=None,
        *,
        decoder_tail_rows=0,
    ):
        return self._prepare(
            batch,
            running_bs,
            running_tokens,
            is_prefill=True,
            ubatch_slices=ubatch_slices,
            decoder_tail_rows=decoder_tail_rows,
        )

    def prepare_mixed(
        self,
        batch,
        running_bs,
        running_tokens,
        ubatch_slices=None,
        *,
        uniform_decoder_tail=False,
        decoder_tail_rows=0,
    ):
        """A decode anchor is a one-token extend of its own committed prefix."""
        if self.geometry.speculative_tokens or (
            batch.total_tokens_num_decode != batch.total_seqs_num_decode
        ):
            raise ValueError("CSA2 mixed batches require ordinary one-token decode")
        # Token assembly has already published the decode-local layout.
        # Stage the full extend in this forward slot's step metadata group.
        buffers = self.model_runner.forward_vars
        group = self._step_group("step_metadata")
        cu = buffers["mixed_cu_seqlens_q"]
        ids = buffers["mixed_batch_id_per_q_token"]
        if group is not None:
            group.check_writable()
        else:
            cu.acquire_write()
            ids.acquire_write()
        build_query_layout(
            np.asarray(batch.num_scheduled_tokens, np.int32),
            running_bs,
            running_tokens,
            cu_seqlens_q=cu.np,
            batch_ids=ids.np,
        )
        if group is not None:
            group.set_counts(
                {
                    "mixed_cu_seqlens_q": running_bs + 1,
                    "mixed_batch_id_per_q_token": running_tokens,
                }
            )
        else:
            cu.copy_to_gpu(running_bs + 1)
            ids.copy_to_gpu(running_tokens)
        metadata, positions = self._prepare(
            batch,
            running_bs,
            running_tokens,
            is_prefill=True,
            buffers={**buffers, "cu_seqlens_q": cu, "batch_id_per_q_token": ids},
            uniform_decoder_tail=uniform_decoder_tail,
            decoder_tail_rows=decoder_tail_rows,
        )
        metadata.is_mixed = True
        metadata.batch_id_per_q_token = metadata.step.batch_ids
        metadata.sampled_token_indices = (
            metadata.cu_seqlens_q[1 : batch.total_seqs_num + 1] - 1
        )
        return metadata, positions

    def prepare_decoder_peer(self, metadata, running_bs, *, decoder_tail_rows=0):
        """Stage a decode-only rank's ordinary rows in the group's recorded
        decoder tail. Its encoder, compression and sampler keep the local
        decode layout. Every tail row sees its own committed window."""
        metadata.step.decoder = self._publish_decoder(
            metadata.step,
            metadata.block_table_rows,
            metadata.cache,
            running_bs,
            num_prefills=0,
            decoder_tail_rows=decoder_tail_rows,
        )

    # Every launch outside the model's eager regions is sized by the token
    # count alone, so a prefill may pad to a recorded token-graph bucket.
    supports_token_graph = True

    def _ubatch_step_buffers(self):
        """`ub{i}_` copies of every buffer a V4.1 step and its compress plans
        are staged into, with the parent's shapes and dtypes."""
        var = self.model_runner.forward_vars
        names = self._step_buffer_names()
        for ratio, _ in self.geometry.compress_ratios:
            names += _compress_plan_buffer_names(ratio).values()
        # Step planners (including packed FP4 score offsets) need independent
        # published rows for each child, just like positions and visibility.
        names += [
            name
            for name, buffer in var.items()
            if isinstance(buffer, CpuGpuBuffer)
            and buffer.publication_group == "v41_step"
            and name not in names
            and name != ENGRAM_ROWS
        ]
        buffers = {}
        for i in range(NUM_TBO_UBATCHES):
            buffers |= self._step_buffer_copies(f"ub{i}_", names)
        return buffers

    def _step_buffer_names(self):
        """The buffers `prepare_batch_step` stages a step into."""
        names = ["positions", "cu_seqlens_q", "batch_id_per_q_token", "block_tables"]
        return names + [
            visible_buffer_name(r) for r, _ in self.geometry.compress_ratios
        ]

    def _step_buffer_copies(self, prefix, names):
        """A row domain's own copies of ``names``, as ``{prefix}name`` with the
        parent's shapes and dtypes: a step of other rows than the forward's,
        published at addresses of its own (`prepare_batch_step`)."""
        var = self.model_runner.forward_vars
        buffers = {}
        for name in names:
            src = var[name]
            group = "v4_plans" if src.publication_group == "v4_plans" else "v41_step"
            buffers[f"{prefix}{name}"] = CpuGpuBuffer(
                *src.cpu.shape,
                dtype=src.cpu.dtype,
                device=self.device,
                pin_memory=self.device != "cpu",
                publication_group=f"{prefix}{group}",
            )
        return buffers

    def _decoder_layout_buffers(self):
        """What a tail publishes beside its step (`_publish_decoder`): its
        slots and window starts, one per request, and its `TailLayout`."""
        bs, tokens = self.max_bs, self.max_num_batched_tokens
        sizes = {
            "state_slot_out": bs,
            "replay_start": bs,
            "rows": tokens,
            "query_ids": tokens,
            "last": bs,
            "query_ptrs": bs + 1,
            "last_rows": bs,
            "filled": 1,
            "finishing": 1,
        }
        return {
            f"{DECODER_ROWS}{name}": CpuGpuBuffer(
                size,
                dtype=torch.int32,
                device=self.device,
                pin_memory=self.device != "cpu",
                publication_group=f"{DECODER_ROWS}v41_step",
            )
            for name, size in sizes.items()
        }

    def _prefixed_buffers(self, prefix):
        """A row domain's step buffers under their parent names."""
        var = self.model_runner.forward_vars
        return {
            name[len(prefix) :]: buffer
            for name, buffer in var.items()
            if name.startswith(prefix)
        }

    def _ubatch_buffers(self, ubatch_idx):
        """This microbatch's step buffers under their parent names."""
        return self._prefixed_buffers(f"ub{ubatch_idx}_")

    @contextmanager
    def ubatch_forward(self, metadata):
        with engram_staging(metadata.engram_embeddings, tbo=True):
            yield

    def _stage_ubatch_step(self, parent, rows, cache, ubatch_idx, ub_slice):
        """Micro-batch ``ub_slice``'s step of ``parent``'s requests, and its
        compression plans, staged into its ``ub{i}_prefill_metadata`` group."""
        if parent.tentative:
            raise ValueError("V4.1 TBO supports prefill only")
        ts, rs = ub_slice.token_slice, ub_slice.request_slice
        if not 0 <= rs.start <= rs.stop <= len(parent.requests):
            raise ValueError("V4.1 microbatch request slice is outside its parent")
        if not 0 <= ts.start < ts.stop <= parent.running_tokens:
            raise ValueError("V4.1 microbatch token slice is outside its parent")
        spans = []
        for span in parent.requests[rs]:
            first, end = (
                max(span.offset, ts.start),
                min(span.offset + span.length, ts.stop),
            )
            if first < end:
                spans.append(
                    replace(
                        span,
                        position=span.position + first - span.offset,
                        offset=first - ts.start,
                        length=end - first,
                    )
                )
        width = ub_slice.running_tokens
        if sum(span.length for span in spans) != ub_slice.scheduled_tokens:
            raise ValueError("V4.1 microbatch request and token slices disagree")
        # A resumed prefill keeps its replay layout in each microbatch: the
        # window floor, the ring rows it already holds exact (never rewritten),
        # and the compressed rows below where it resumed (never recompressed).
        # Per request, in absolute positions, so a request split across both
        # microbatches carries the same values into each.
        resumes = None if parent.request_resumes is None else parent.request_resumes[rs]
        buffers = self._ubatch_buffers(ubatch_idx)
        prefix = f"ub{ubatch_idx}_"
        # The microbatch's step and plans go up with the parent's.
        group = self._step_group(f"{prefix}prefill_metadata")
        step = prepare_batch_step(
            tuple(spans),
            self.device,
            block_tables=rows[rs],
            is_prefill=True,
            buffers=buffers,
            buffer_prefix=prefix,
            planners=self.step_planners,
            running_bs=ub_slice.running_bs,
            running_tokens=width,
            state_slot_out=parent.slots[rs],
            ratios=tuple(ratio for ratio, _ in self.geometry.compress_ratios),
            publication_group=group,
        )
        if cache.workspace is not None:
            step.tile_workspace = cache.workspace.tile_slice(ts)
        step.query_tile = parent.query_tile
        step.prefill_window_staging = self._ubatch_prefill_window_staging[ubatch_idx]
        step.plans = self._compress_plans(
            spans, buffers, group=group, extra_write=0, write_from=resumes
        )
        step.request_floors = parent.request_floors[rs].copy()
        step.request_cached_until = parent.request_cached_until[rs].copy()
        step.request_resumes = None if resumes is None else resumes.copy()
        return step

    def _finish_ubatch_step(self, metadata, ubatch_idx, ub_slice, step):
        """Micro-batch ``ub_slice``'s metadata over its uploaded ``step``, its
        rows of the parent ``metadata``'s."""
        ts, rs = ub_slice.token_slice, ub_slice.request_slice
        if step.positions.is_cuda:
            # Indexed by this microbatch's rows, not the parent's. Before the
            # indptrs, which count each row's window from its floor.
            metadata.cache.publish_replay_layout(step, ub_slice.running_bs)
            step.indptr_buffers = self._ubatch_indptrs[ubatch_idx]
        child = self._assemble_metadata(
            metadata.cache,
            step,
            metadata.block_table_rows[rs],
            dummy=metadata.dummy,
            token_mask=metadata.token_mask[ts],
            image_mask=(
                None if metadata.image_mask is None else metadata.image_mask[:, ts]
            ),
        )
        # Its Engram rows are the parent's, once `prepare_model_inputs` has
        # them.
        child.parent_tokens = ts
        return child

    def prepare_decode(
        self, batch, running_bs, running_tokens, max_seqlen_q, decode_ubatch_slices=None
    ):
        # The config refuses decode TBO (`deepseek_v41.config`): never sliced.
        heads = final_heads = None
        if self.geometry.speculative_tokens and batch.total_seqs_num:
            # The scheduler reserves a full draft span, including placeholders
            # from the previous step. Ragged verification takes its head.
            processor = self.model_runner.tokenID_processor
            span_heads = np.asarray(batch.context_lens) - (batch.num_spec_step + 1)
            heads = processor.verify_ctx_lens(span_heads)
            if (
                processor.spec_status_owed
                and not self.model_runner.spec_status_deferred
            ):
                # `heads` count no draft rejected until the status is taken.
                def final_heads():
                    processor.take_deferred_spec_status()
                    return processor.verify_ctx_lens(span_heads)

        return self._prepare(
            batch,
            running_bs,
            running_tokens,
            max_q_len=max_seqlen_q,
            tentative=bool(self.geometry.speculative_tokens),
            start_positions=heads,
            final_heads=final_heads,
        )

    def settles_spec_status(self, batch, max_seqlen_q) -> bool:
        """A decode verify is staged before the previous verify's status and
        moves its requests' heads once that is taken (`_settle_heads`)."""
        return bool(self.geometry.speculative_tokens) and not batch.has_prefill

    def _engram_batch(self, step, cache, metadata, tokens):
        """This forward on the device, for the Engram kernels.

        `None` whenever the hashing has to stay on the host: a synthetic batch,
        whose cursor belongs to whoever owns those slots, or a build without
        the UVA lookup, where the gather reads the tables on the host and so
        wants the rows there too.

        `image_mask` goes in as it stands -- true where a token carries no id
        of its own, which is the DEAD sense `engram_compress` takes.
        """
        if metadata.dummy or self.engram is None or not self.engram.host.uva:
            return None
        tables = self.engram.host.hash_tables
        dead = metadata.image_mask
        return EngramBatch(
            compressed=engram_compress(
                tables,
                tokens,
                None if dead is None else dead[0, : step.scheduled_tokens],
            ),
            batch_ids=step.batch_ids[: step.scheduled_tokens],
            cu_seqlens=step.cu_seqlens_q,
            history=cache.cursor[:, 1:],
            history_index=step.slots[: step.scheduled_bs],
        )

    def _engram_step(self, step, cache, input_ids, served_by_round):
        """This forward's Engram inputs at fixed addresses, for the forward to
        run on (overlap only; a synthetic batch's live count is 0)."""
        if self.engram is None or self.engram.host.overlap is None:
            return None
        rows = self.model_runner.forward_vars[ENGRAM_ROWS].gpu
        return EngramStep(
            input_ids=input_ids,
            live=rows[:1],
            dead=rows[1:],
            batch_ids=step.batch_ids,
            cu_seqlens=step.cu_seqlens_q,
            positions=step.positions,
            cursor=cache.cursor,
            history_index=step.slots,
            candidates=cache.tentative_staging.gpu if step.tentative else None,
            served_by_round=bool(served_by_round),
        )

    def _write_engram_cursor(self, step, cache, batch):
        """Advance the cursor, or stage every prefix a verify step may accept
        (its cursor is the sampler's: `commit_tentative` picks one)."""
        tentative = step.tentative
        engram_cursor_rows(
            self.engram.host.hash_tables,
            batch.compressed,
            batch.cu_seqlens,
            step.positions,
            cache.cursor[:, 1:],
            batch.history_index,
            (
                cache.tentative_staging.gpu[: step.scheduled_bs]
                if tentative
                else cache.cursor
            ),
            candidates=step.max_q_len if tentative else 0,
        )

    def prepare_model_inputs(self, input_ids, metadata):
        step, cache = metadata.step, metadata.cache
        # The rows the requests own, not the rows the forward runs: the padding
        # tail is zeroed inside `run_model`, after this, so what stands there
        # now is the previous step's ids. The width goes separately.
        tokens = input_ids[: step.scheduled_tokens]
        # Before `prepare_state`: a device path defers its history readback.
        # A synthetic batch's slots are someone else's: it never moves them.
        staged = self._engram_step(step, cache, input_ids, metadata.served_by_round)
        batch = (
            None
            if staged is not None
            else self._engram_batch(step, cache, metadata, tokens)
        )
        on_device = not metadata.dummy and (staged is not None or batch is not None)
        # A step staged for the forward to look its rows up (``staged``) runs
        # nothing here that reads its published buffers or where its requests
        # start but its state: that waits for the heads (`take_spec_status`).
        # Any other path reads them here (the host its histories, the device
        # batch its positions): the step settles now, the status with it.
        unsettled = self._unsettled
        if unsettled is not None and staged is None:
            self._unsettled = None
            self._settle(unsettled)
        if unsettled is not None and staged is not None:
            unsettled.state_owed = True
            histories = None
        else:
            histories = self._prepare_state(metadata, on_device)
        if self.engram is not None:
            prepared = self.engram.prepare(
                step.requests,
                tokens,
                histories,
                dummy=metadata.dummy,
                token_mask=metadata.token_mask,
                padded_rows=step.running_tokens,
                batch=batch,
                staged=staged,
            )
            embeddings, histories = prepared.embeddings, prepared.histories
            if not on_device and cache.pending is not None:
                for span, compressed in zip(step.requests, prepared.compressed_rows):
                    cache.pending.stage_history(span, compressed)
        else:
            width = (
                (self.config.engram_max_ngram_size - 1)
                * self.config.engram_n_heads
                * self.config.engram_head_dim
            )
            embeddings = {
                layer: torch.zeros(
                    1,
                    step.running_tokens,
                    width,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for layer in self.config.engram_layer_ids
            }
            if cache.pending is not None:
                for span in step.requests:
                    cache.pending.stage_history(span, [-1] * span.length)
        metadata.engram_embeddings = embeddings
        for child in metadata.ubatches or ():
            child.engram_embeddings = EngramRowsView(embeddings, child.parent_tokens)
        # Last: every reader of the cursor this overwrites has run (`staged`:
        # the forward advances it, after its snapshot).
        if batch is not None:
            self._write_engram_cursor(step, cache, batch)
        elif staged is None and not metadata.dummy and not step.tentative:
            cache.advance_cursor(step, histories)

    def _prepare_state(self, metadata, on_device: bool):
        """The step's state before any layer writes it
        (`PagedAttentionCache.prepare_state`): its restored histories, None
        where the device works them out (``on_device``), a tentative step's
        pending state told so."""
        step, cache = metadata.step, metadata.cache
        if metadata.dummy:
            return np.full(
                (step.scheduled_bs, self.geometry.history_size), -1, np.int64
            )
        if metadata.served_by_round is RoundService.DEVICE:
            # its start is the device's: no probe (`prepare_device_round_state`)
            histories = cache.prepare_device_round_state(step, histories=not on_device)
        else:
            histories = cache.prepare_state(step, histories=not on_device)
        if on_device and step.tentative:
            cache.pending.staged_on_device = True
        return histories

    def commit_speculative_state(self, metadata, last_token_indices):
        # A served step whose forward committed it already, at these anchors
        # (the model's decode round's word on its own step).
        if metadata.served_by_round and self.decode_round.committed(
            metadata, last_token_indices
        ):
            return
        if metadata.cache.pending is not None:
            metadata.cache.commit_tentative(metadata.step, last_token_indices)

    def build_for_cudagraph_capture(
        self, bs, max_q_len=1, *, decode_ubatch_slices=None
    ):
        # Binds the serving allocation, as V4 does: a scratch cache would bake
        # the wrong window address into the shared draft graph. Runtime idle
        # ranks also use this pool; startup dummies use private scratch.
        if self.cache is None:
            raise RuntimeError("Allocate the serving cache before graph capture")
        if bs < 1 or max_q_len < 1 or bs * max_q_len > self.max_num_batched_tokens:
            raise ValueError("CSA2 capture shape exceeds the token buffer")
        tokens = bs * max_q_len
        # A full window in, not position 0: there the compressor reads no
        # history and captures a cold branch replay never takes. `tentative` is
        # what makes a multi-token bucket a decode step -- otherwise the
        # capture records the prefill FFN while replay runs `decode_ffn` eager.
        # The bound cache's geometry, since that is the pool being captured.
        geometry = self.cache.geometry
        start = geometry.window_size
        pages = -(-(start + max_q_len) // self.block_size)
        batch = CaptureBatch(
            is_dummy_run=False,
            req_ids=tuple(range(bs)),
            num_scheduled_tokens=(max_q_len,) * bs,
            context_lens=(start + max_q_len,) * bs,
            state_slots_committed=tuple(range(bs)),
            # Block 0 for every entry of every request, which is what V4's
            # capture builds: a placeholder whose values capture reads and
            # throws away. One page rather than a run of them is the point --
            # naming `pages` distinct pages makes capture write that many, and
            # those are the ones the block pool hands out first.
            block_tables=((0,) * pages,) * bs,
            total_seqs_num=bs,
            total_tokens_num=tokens,
            is_final_chunk=None,
            replaying={},
        )
        metadata, positions = self._prepare(
            batch,
            bs,
            tokens,
            max_q_len=max_q_len,
            tentative=bool(geometry.speculative_tokens),
            engram_live=False,
        )
        metadata.dummy = True  # No host Engram lookup for synthetic tokens.
        self.prepare_model_inputs(
            self.model_runner.forward_vars["input_ids"].gpu[:tokens], metadata
        )
        return metadata, Context(
            positions=positions,
            is_prefill=False,
            is_dummy_run=False,
            scheduled_bs=bs,
            scheduled_tokens=tokens,
            running_bs=bs,
            running_tokens=tokens,
        )

    def bind_request_graphs(self, model):
        """Only advertise recordings the model made on this capture pass."""
        recorded = getattr(model, "decoder_peer_graph_sizes", None)
        self.select_request_graph = (
            DecoderGraphSelector(recorded()) if recorded else None
        )

    @property
    def prefill_req_graph_sizes(self):
        """Decoder recordings in descending row order to share input buffers.

        The FP8 index plane's tile tables depend on the current context.
        Only the FP4 index layout can replay a recording.
        """
        if not (self._decoder_replays and self.geometry.index_fp4):
            return ()
        window = self.geometry.window_size
        capacity = self.max_num_batched_tokens
        widths = {
            n: n * window
            for n in envs.ATOM_DECODER_GRAPH_SIZES
            if 0 < n <= self.max_bs and n * window <= capacity
        }
        # Extra shapes have been validated on the FP8 KV path with
        # gfx950 FP4 index layouts. Preserve the existing graphs elsewhere.
        if (
            self.model_runner.config.enable_mixed_prefill_decode
            and self.geometry.kv_dtype == "fp8"
            and self.geometry.index_layout in ("mfma", "preshuffle")
        ):
            # Capture runs before capture_sizes_np is populated. A request
            # count below the last rung rounds up, one above it stays exact.
            ladder = self.model_runner.capture_sizes
            largest = max(ladder, default=0)
            for bs, rows in envs.ATOM_MIXED_DECODER_GRAPH_SIZES:
                if bs in widths:
                    raise ValueError(
                        f"ATOM_MIXED_DECODER_GRAPH_SIZES={bs}x{rows} conflicts with "
                        f"the full-window ATOM_DECODER_GRAPH_SIZES entry {bs}"
                    )
                if (
                    # A mixed rank needs a prefill and a decode. Wider
                    # padded tails still need numerical validation.
                    2 <= bs <= self.max_bs
                    and bs <= rows <= min(capacity, bs * window, 576)
                    and (bs in ladder or bs > largest)
                ):
                    widths[bs, rows] = rows
        return tuple(sorted(widths, key=widths.__getitem__, reverse=True))

    def build_for_token_graph_capture(self, tokens):
        """A prefill of ``tokens`` rows for recording that token-graph bucket:
        final requests from position 0 of one window each (the last takes the
        remainder). On the serving pool for the reason
        `build_for_cudagraph_capture` binds it, every row on placeholder PAGE
        0. The regions run for real on it; the segments only need its shape."""
        if not 0 < tokens <= self.max_num_batched_tokens:
            raise ValueError("CSA2 token-graph shape exceeds the token buffer")
        window = self.geometry.window_size
        lengths = (window,) * (tokens // window) + (
            (tokens % window,) * bool(tokens % window)
        )
        if len(lengths) > self.max_bs:
            lengths = (tokens,)
        return self._build_for_prefill_capture(lengths, finishing=True)

    def build_for_req_graph_capture(self, running_bs):
        """Capture one window per request or distribute a mixed key's
        row budget across its slots. Each replay publishes its own live rows,
        including an empty tail on an idle rank."""
        if isinstance(running_bs, tuple):
            requests, width = running_bs
            if running_bs not in self.prefill_req_graph_sizes:
                raise ValueError("Invalid mixed decoder capture shape")
            # Exercise all request slots and exactly width live rows. Real
            # replays publish their own lengths, offsets and finishing counts.
            q, rem = divmod(width, requests)
            lengths = (q + 1,) * rem + (q,) * (requests - rem)
            return self._build_for_prefill_capture(
                lengths, finishing=True, decoder_tail_rows=width
            )
        if running_bs * self.geometry.window_size > self.max_num_batched_tokens:
            raise ValueError("CSA2 request-graph shape exceeds the token buffer")
        return self._build_for_prefill_capture(
            (self.geometry.window_size,) * running_bs, finishing=True
        )

    def _build_for_prefill_capture(self, lengths, finishing, *, decoder_tail_rows=0):
        """A prefill of requests of ``lengths`` from position 0, each
        ``finishing`` its prompt or not, on the serving pool."""
        if self.cache is None:
            raise RuntimeError("Allocate the serving cache before graph capture")
        count, tokens = len(lengths), sum(lengths)
        pages = -(-max(lengths) // self.block_size)
        batch = CaptureBatch(
            is_dummy_run=False,
            req_ids=tuple(range(count)),
            num_scheduled_tokens=lengths,
            context_lens=lengths,
            state_slots_committed=tuple(range(count)),
            block_tables=((0,) * pages,) * count,
            total_seqs_num=count,
            total_tokens_num=tokens,
            total_tokens_num_prefill=tokens,
            is_final_chunk=None if finishing else (False,) * count,
            replaying={},
        )
        self.publish_query_metadata(np.asarray(lengths, np.int32), count, tokens)
        metadata, positions = self._prepare(
            batch,
            count,
            tokens,
            is_prefill=True,
            engram_live=False,
            decoder_tail_rows=decoder_tail_rows,
        )
        metadata.dummy = True
        self.prepare_model_inputs(
            self.model_runner.forward_vars["input_ids"].gpu[:tokens], metadata
        )
        context = Context(
            positions=positions,
            is_prefill=True,
            is_dummy_run=False,
            scheduled_bs=count,
            scheduled_tokens=tokens,
            running_bs=count,
            running_tokens=tokens,
        )
        return metadata, context
