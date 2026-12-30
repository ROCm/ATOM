# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math

import numpy as np
import torch
from aiter.dist.parallel_state import get_tp_group

from atom.kv_transfer.disaggregation.types import DRAFT_RING_ROLE, INDEX_CACHE_ROLE
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.state_runtime import StateTransfer, midstep_rerun_rows
from atom.model_ops.attention_mla import MLAAttention
from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
    MQA_LOGITS_PRESHUFFLE_ROWS,
)
from atom.model_ops.glm5_next.geometry import (
    effective_kpool_size,
    pooled_path_enabled,
    speculative_kpool_history_size,
)
from atom.model_ops.sparse_indexer_fp4 import fp4_index_groups
from atom.spec_decode.dspark_window_ring import WindowRingPlanner, dspark_window_ring
from atom.utils import CpuGpuBuffer, envs

from .aiter_mla import (
    MLA_ROWS,
    AiterMLAMetadataBuilder,
    aligned_index_cache_dim,
)
from .backends import AttentionBackend
from .device_verdict import TABLE, DeviceVerdict
from .gdn_attn import LINEAR_STATE_ROWS, GDNStateMixin, slot_indexed_caches
from .pool_layout.page_unit_geometry import PageUnitGeometryMixin
from .pool_layout.sub_pool_spec import SubPoolSpec, page_pool, state_pool
from .token_layout.slots import slot_mapping
from .triton_mla import TritonMLAMetadataBuilder

# A scratch slot is held from scheduling until the batch after its forward has
# issued the store, so two steps' checkpoints are out at once.
# This adds room for two targets per step, not two prefills: one prefill can
# need both a rung and an anchor. Other free runtime slots are also available.
# A full shared pool drops optional targets and cuts at an unbacked anchor.
MIDSTEP_SCRATCH_SLOTS = 4


class KimiMLAGDNBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "KIMI_MLA_GDN"

    @staticmethod
    def get_builder_cls() -> type["_KimiMLAGDNCommon"]:
        if envs.ATOM_USE_TRITON_MLA:
            return KimiTritonMLAGDNMetadataBuilder
        return KimiAiterMLAGDNMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["MLAAttention"]:
        return MLAAttention


class _KimiMLAGDNCommon(PageUnitGeometryMixin, GDNStateMixin):
    # The released DSpark draft's window ring in the KDA state slot, and its
    # host-side planner; None without that draft (`dspark_window_ring`).
    window_ring = None
    ring_planner = None

    def __init__(self, model_runner):
        ring = dspark_window_ring(model_runner.config)
        if (
            ring is not None
            and model_runner.config.pipeline_parallel_size > 1
            and getattr(model_runner, "drafter", None) is None
        ):
            # Only the drafter's stage (the last) writes the ring; the others
            # keep their slots, images and layout as without it.
            ring = None
        if ring is not None:
            self.window_ring = ring
            self.ring_planner = WindowRingPlanner(ring)
        super().__init__(model_runner=model_runner)
        if ring is not None:
            self._check_window_ring()
        self._declare_draft_ctx_slots(model_runner)
        # None: every step waits for the last verify's status on the host.
        self.verdict = DeviceVerdict.declare(self)

    def _declare_draft_ctx_slots(self, model_runner) -> None:
        """A draft that declares a pool of its own stores every token of the
        target forward at that pool's entry size. Under DCP that is not what
        the target's slots address (DCP-filtered, `block_size` tokens), so it
        gets slots of its own; at DCP 1 it writes through the target's."""
        drafter = getattr(model_runner, "drafter", None)
        spec = getattr(getattr(drafter, "model", None), "kv_pool_spec", None)
        ring = spec is not None and self.window_ring is not None
        if ring or (spec is not None and spec.needs_own_ctx_slots(model_runner.config)):
            model_runner.forward_vars["draft_ctx_slots"] = CpuGpuBuffer(
                self.max_num_batched_tokens,
                dtype=torch.int64,
                device=self.device,
                publication_group="draft_ctx_slots",
            )
        if ring:
            # Each batch row's state slot, the ring the draft block reads.
            model_runner.forward_vars["draft_window_ring_rows"] = CpuGpuBuffer(
                self.max_bs,
                dtype=torch.int32,
                device=self.device,
                publication_group="draft_ctx_slots",
            )

    # ---- the released DSpark draft's window ring (`dspark_window_ring`) ------

    def _check_window_ring(self) -> None:
        """Refuse a deployment where the ring would not follow the request.

        It lives in the committed state slot and travels as a PAGE checkpoint
        plane, so it needs the PAGE path, one slot per request (a rollback
        slot set would leave it behind), and no PCP, which no ring path covers.
        P/D over Mooncake moves it with the slot (`state_slot_regions`); MoRIIO
        registers the KDA pools itself and would leave it behind. Under PP only
        a P/D producer is served: its last stage writes the ring from the taps
        the earlier stages relay, and it never drafts.
        """
        from atom.kv_transfer.disaggregation.factory import resolve_pd_backend
        from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role

        runner = self.model_runner
        cfg = runner.config
        backend = resolve_pd_backend(cfg.kv_transfer_config)
        problems = []
        if not self._uses_paged_checkpoints():
            problems.append("no PAGE checkpoints (RapidServe)")
        if self.slots_per_req() != 1:
            problems.append(f"{self.slots_per_req()} state slots per request")
        # ATOM_BENCH_DSPARK_RING_PP=1 (benchmark only): a PP prefill stage's draft
        # cost without a P/D producer; the ring's checkpoint/restore and verify
        # paths under PP are not covered there.
        if (
            cfg.pipeline_parallel_size != 1
            and not (
                backend == "mooncake" and disaggregated_kv_role(cfg) == "kv_producer"
            )
            and not envs.ATOM_BENCH_DSPARK_RING_PP
        ):
            problems.append(f"PP {cfg.pipeline_parallel_size} without a P/D producer")
        if cfg.prefill_context_parallel_size != 1:
            problems.append(f"PCP {cfg.prefill_context_parallel_size}")
        if backend not in (None, "mooncake"):
            problems.append(f"P/D over {backend}")
        if problems:
            raise ValueError(
                "the released Kimi-K3.1 DSpark draft keeps its window in the "
                "Kimi-K3 KDA state slot, which needs PAGE checkpoints, ReplaySSM "
                "(one slot per request), PP=1 but for a Mooncake P/D producer, "
                "PCP=1 and no P/D transport but Mooncake; this deployment has "
                + ", ".join(problems)
            )

    def _global_num_draft_layers(self) -> int:
        """None in the MLA pool when the draft keeps a window ring: on every PP
        stage, not only the one whose `draft_kv_builder` says so, or a stage
        without the drafter would number its index regions past rows no peer
        has."""
        if dspark_window_ring(self.model_runner.config) is not None:
            return 0
        return super()._global_num_draft_layers()

    # ---- the ring's half of the P/D slot regions ---------------------------

    def _ring_slot_regions(self) -> int:
        """How many slot regions the ring adds: each layer's K and V, the tags."""
        return 0 if self.window_ring is None else 2 * self.window_ring.layers + 1

    def state_slot_regions(self):
        """The KDA pools' regions, then the window ring's: the draft's window
        ends where the state does, so a decode needs both of one position."""
        regions, num_slots = super().state_slot_regions()
        if self.ring_planner is None:
            return regions, num_slots
        from atom.kv_transfer.disaggregation.types import KVTransferRegion

        runner = self.model_runner
        for plane in self.ring_planner.planes(
            runner.dspark_ring_kv, runner.dspark_ring_tag
        ):
            assert plane.is_contiguous() and plane.shape[1] == num_slots, (
                f"window ring plane {tuple(plane.shape)} is not one contiguous "
                f"run of {num_slots} slots a layer"
            )
            unit = math.prod(plane.shape[2:]) * plane.element_size()
            for layer in range(plane.shape[0]):
                regions.append(
                    KVTransferRegion(
                        base_addr=plane[layer].data_ptr(),
                        total_bytes=num_slots * unit,
                        unit_bytes=unit,
                        semantic_role=DRAFT_RING_ROLE,
                    )
                )
        return regions, num_slots

    def _ring_slot_tp_segments(self) -> list[tuple[int, ...] | None]:
        """How the ring's regions split over a larger decode TP: a K or V plane
        is one row of this rank's KV heads a position, cut by contiguous head
        blocks as the KDA state is; the tags are positions, the same on every
        rank."""
        ring = self.window_ring
        if ring is None:
            return []
        row = ring.kv_heads * ring.head_dim * ring.kv_dtype.itemsize
        return [(row,) * ring.ring_tokens] * (2 * ring.layers) + [None]

    def _stage_ring_slots(self, batch, seqlens_q, rows, running_bs, group) -> None:
        """The ring's half of `_stage_draft_ctx_slots` (`WindowRingPlanner.stage`):
        each scheduled token's ring slot, each batch row's state slot, and the
        step's write plan."""
        var = self.model_runner.forward_vars
        buf, row_buf = var["draft_ctx_slots"], var["draft_window_ring_rows"]
        width = max(running_bs, len(seqlens_q))
        self.ring_planner.stage(
            batch, var["positions"].np, seqlens_q, buf.np, row_buf.np, rows, width
        )
        group.set_count(buf, rows)
        group.set_count(row_buf, width)

    def spec_honours_state_fork(self) -> bool:
        # K3's KDA forward reads the fork table; glm5_next's does not.
        return self.model_runner.hf_text_config.model_type == "kimi_linear"

    @functools.cached_property
    def _kda_off_main(self) -> bool:
        """Whether Kimi-K3.1's prefill may leave main's path: the tile conv and
        FlashKDA on the fp32 state pool. Measured on Kimi-K3.1 only (its MLA
        layers carry a DSA indexer) and without pipeline parallelism, so
        Kimi-K3, GLM-5.3-Flash and PP stages (the P/D prefill) keep main's
        path."""
        runner = self.model_runner
        return (
            runner.hf_text_config.model_type == "kimi_linear"
            and runner.has_mla_indexer
            and runner.config.pipeline_parallel_size == 1
            and self._state_dtypes()[1] == torch.float32
        )

    def _kda_route(self, gdn_metadata) -> str:
        """This step's KDA prefill route (`kimi_k3.model._kda_route`), set on
        its GDN metadata by `finish_prefill`. A state fork reads one
        slot and writes another, and interior checkpoints the builder could
        not cut need the heads' final states: both keep main's path."""
        if not self._kda_off_main or gdn_metadata.has_state_fork:
            return "main"
        ckpt = gdn_metadata.ssm_checkpoints or {}
        if "kda_split" in ckpt:
            return "split"
        return "main" if "kda_tokens" in ckpt else "paged"

    def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
        super().finish_prefill(batch, attn_metadata, running_bs, running_tokens)
        md = attn_metadata.gdn_metadata
        if md is not None:
            # Kimi's own attribute: the shared GDN metadata declares no field
            # for it, and the model reads it with main's as the default.
            md.kda_route = self._kda_route(md)

    def _module_kinds(self, module) -> tuple:
        """Two row spaces: the MLA pool's rows, and the KDA state slots.

        A K3 layer is one or the other, so which layers of the hybrid are full
        attention -- and where a shared draft's stack begins -- is read off the
        modules instead of off two config lists that have to agree.
        """
        if hasattr(module, "base_linear_attention"):
            return (LINEAR_STATE_ROWS,)
        if hasattr(module, "base_attention") and getattr(module, "use_mla", False):
            return (MLA_ROWS,)
        return ()

    def get_kv_transfer_tensors(self):
        """MLA PAGE regions plus the native checkpoint contract, for `lmcache_mp`.

        K3 keeps its KDA checkpoint images in ordinary MLA PAGE units, laid out
        by `_page_unit_regions` -- one region per MLA row, then each index
        layer. Those are exactly the leading regions the MLA builder publishes,
        in the same order and per-unit size, so publishing the checkpoint spec
        and copy callback over them lets `lmcache_mp` store and restore the KDA
        state with the KV. Without them the MP worker refuses K3 rather than
        restoring KV under stale recurrent state.

        KDA heads are TP-sharded, so every rank's image differs: STATE is never
        TP-replicated even though the MLA KV beside it is.
        """
        transfer = super().get_kv_transfer_tensors()
        # Under PP an op names every stage's image at once, which a per-stage
        # LMCache MP worker cannot store; it keeps refusing K3 there.
        if (
            transfer is None
            or not self._uses_paged_checkpoints()
            or self.model_runner.config.pipeline_parallel_size > 1
        ):
            return self._with_kda_disagg_regions(transfer)
        spec = self.model_runner.state_runtime.checkpoint_spec
        if spec is None:
            return self._with_kda_disagg_regions(transfer)
        bases, sizes = self._page_unit_regions()
        count = len(bases)
        published = [
            (page.region.base_addr, page.region.unit_bytes)
            for page in transfer.pages[:count]
        ]
        if published != list(zip(bases.tolist(), sizes.tolist(), strict=True)):
            raise RuntimeError(
                "Kimi-K3 transfer regions do not match its checkpoint PAGE unit: "
                f"{len(transfer.pages)} published, {count} in a unit"
            )
        transfer.paged_state_checkpoint_spec = spec
        transfer.execute_paged_state_copies = self.execute_paged_state_copies
        transfer.paged_state_region_count = count
        transfer.native_state_tp_replication_factor = 1
        return self._with_kda_disagg_regions(transfer)

    def _with_kda_disagg_regions(self, tensors):
        """The MLA base's block regions, plus the KDA state pool it omits.

        This backend's cache is in two halves and the base class describes one:
        the full-attention layers sit in the paged pool it walks, the KDA
        layers in the slot-indexed recurrent-state pool `build_kv_cache_tensor`
        tags `per_request_state=True`. A request's KDA state is not derivable
        from its MLA blocks, so shipping only the base's answer would leave
        decode running most of the model on a zeroed state -- fluently, and
        with nothing downstream able to tell. The connector transfers whatever
        regions it is handed and reports success either way, which is why the
        two halves have to be joined here rather than checked later.

        Joined in this class rather than in `GDNStateMixin` because only a
        hybrid has a base answer to extend; the pure-GDN backends own no block
        regions. The slot half itself comes from the mixin, next to the other
        two methods that name the same bytes.
        """
        from atom.kv_transfer.disaggregation.factory import resolve_pd_backend

        if tensors is None:
            return None

        # A non-empty `kv_transfer_config` alone does not mean disaggregation:
        # the aggregated LMCache offload tier configures one too, and it reads
        # the state pool through `state_backend` instead of through regions.
        connector = resolve_pd_backend(self.model_runner.config.kv_transfer_config)
        if connector is None:
            return tensors

        config = self.model_runner.config
        model_type = config.hf_config.model_type

        # Mooncake moves the slot regions published below; MoRIIO registers the
        # same pools itself, from the `per_request_state` tensors in kv_caches.
        if connector not in ("mooncake", "moriio"):
            raise NotImplementedError(
                f"{model_type} disaggregated serving requires the mooncake or "
                f"moriio connector, but kv_connector={connector!r} is configured. "
                "Only those two move the slot-indexed KDA recurrent state; any "
                "other connector would move the full-attention layers and "
                "silently drop the state of the KDA layers."
            )

        if connector == "moriio":
            # MoRIIO reads none of the placement the Mooncake path below
            # publishes for a PP stage's MLA rows and KDA slots.
            if config.pipeline_parallel_size > 1:
                raise NotImplementedError(
                    f"{model_type} disaggregated serving over moriio does not "
                    "support pipeline parallelism (pipeline_parallel_size="
                    f"{config.pipeline_parallel_size}). Use the mooncake "
                    "connector, or run the P and D instances with PP=1."
                )
            tensors.slot_regions, tensors.num_slots = self.state_slot_regions()
            return tensors

        if config.pipeline_parallel_size > 1 and pooled_path_enabled(
            self._kpool_size()
        ):
            # A pooled indexer's tail keys (`kpool_tail_cache`) are no slot
            # region, so P/D leaves them behind; refused here only under PP.
            raise NotImplementedError(
                f"{model_type} disaggregated serving does not support pipeline "
                "parallelism with a pooled sparse indexer (index_kpool="
                f"{self._kpool_size()}): its kpool tail cache is not transferred."
            )

        tensors.slot_regions, tensors.num_slots = self.state_slot_regions()
        kda_regions = len(tensors.slot_regions) - self._ring_slot_regions()
        tensors.slot_region_tp_segments = (
            self._kda_slot_tp_segments(kda_regions) + self._ring_slot_tp_segments()
        )
        tensors.slot_region_tp_replicated = [False] * len(tensors.slot_regions)
        if self.replayssm and kda_regions:
            tensors.slot_region_tp_replicated[kda_regions - 1] = True
        if self.window_ring is not None:
            tensors.slot_region_tp_replicated[-1] = True  # the ring's tags
        # Only a decode at a larger TP reads the split, but the layout is the
        # model's and fixed by now: refuse here, on every deployment, rather
        # than on the first mixed-TP transfer.
        undescribed = [
            idx
            for idx, (segments, replicated) in enumerate(
                zip(tensors.slot_region_tp_segments, tensors.slot_region_tp_replicated)
            )
            if segments is None and not replicated
        ]
        if undescribed:
            raise RuntimeError(
                f"{model_type} slot regions {undescribed} have no TP split: "
                "`_kda_slot_tp_segments` does not recognise their unit layout "
                "(a conv unit is linear_conv_kernel_dim - 1 + num_spec rows of "
                "[q | k | v]), which a decode at another TP needs"
            )
        if config.pipeline_parallel_size > 1:
            # Without explicit indices, `consumer_region_indices` puts a
            # stage's region for layer l of group g at peer index
            # g * (peer regions / groups) + start_layer + l. The MLA rows and
            # KDA slots are each numbered over their own kind only, so that
            # placement would write one layer's KV or state over another's.
            block, slots = self._pp_consumer_region_indices(
                tensors.block_region_consumer_indices,
                len(tensors.block_regions),
                # An FP4 index's scale planes follow its key planes.
                sum(
                    r.semantic_role == INDEX_CACHE_ROLE
                    or (r.semantic_role or "").startswith("mla.index_scale.")
                    for r in tensors.block_regions
                ),
                len(tensors.slot_regions),
            )
            tensors.block_region_consumer_indices = block
            tensors.slot_region_consumer_indices = slots
        return tensors

    def _kda_slot_tp_segments(self, num_regions: int) -> list[tuple[int, ...] | None]:
        """How each KDA slot region's unit splits over TP ranks.

        A conv unit is `W` rows of `[q | k | v]`, each run as wide as its conv
        is built on this rank, an SSM unit is `(heads, dv, dk)` and a
        ReplaySSM record unit `(heads, cache_len, d)`, all sharded by
        contiguous head blocks, so a peer at k times this TP holds the same
        k-th of every q, k and v run and of the head axis. A conv unit not
        shaped as above is left undescribed, and `get_kv_transfer_tensors`
        refuses it. ReplaySSM's cursor, the last region, is the same on every
        rank; `slot_region_tp_replicated` says so.

        Units are read off the shapes of `slot_indexed_caches`, the caches
        `state_slot_regions` publishes, not a slot: a PP stage that holds no
        KDA layer has caches with a zero layer axis.
        """
        runner = self.model_runner
        hf = runner.config.hf_config
        segments: list[tuple[int, ...] | None] = [None] * num_regions
        caches = slot_indexed_caches(runner, self.replayssm)
        conv_cache = caches[0]
        n_kda = conv_cache.shape[0]
        width, channels = conv_cache.shape[2:]
        # As `_state_shape_for_runner` sized it: from the runner's count, which
        # a drafter's `mtp_k` (`self.num_spec`) can differ from.
        expected_width = hf.linear_conv_kernel_dim - 1 + runner.num_spec_tokens
        # How wide `KimiKDAAttention` builds each of its q, k and v convs on a
        # rank. A row that is not three such runs is not split by guessing.
        run = (
            hf.linear_num_key_heads // get_tp_group().world_size
        ) * hf.linear_key_head_dim
        if width == expected_width and channels == 3 * run:
            run_bytes = run * conv_cache.element_size()
            for i in range(min(n_kda, num_regions)):
                segments[i] = (run_bytes,) * (3 * width)
        for group, cache in enumerate(caches[1:], start=1):
            unit = math.prod(cache.shape[2:]) * cache.element_size()
            for i in range(group * n_kda, min((group + 1) * n_kda, num_regions)):
                segments[i] = (unit,)
        return segments

    def _pp_consumer_region_indices(
        self,
        base_block: list[int] | None,
        num_block_regions: int,
        num_index_regions: int,
        num_slot_regions: int,
    ) -> tuple[list[int], list[int]]:
        """This stage's MLA, index and KDA regions, placed in a PP=1 peer's lists.

        Each row is placed by its module's own layer number: the peer numbers
        its MLA rows over the full-attention layers and its slots over the KDA
        layers, group by group (conv, SSM, then ReplaySSM's records and its
        one cursor), then a windowed draft's ring, which only the last stage
        holds; the same order `state_slot_regions` publishes here. A
        sparse model's index regions, after every MLA row, keep the base
        builder's placement: `base_block` past the MLA rows.
        """
        runner = self.model_runner
        num_hidden_layers = runner.config.hf_config.num_hidden_layers
        full = sorted(set(runner.full_attention_layers))
        if not full:
            raise RuntimeError(
                "PP disaggregation needs the hybrid's full-attention layer "
                "list to place this stage's rows; it is empty"
            )
        mla_pos = {layer: i for i, layer in enumerate(full)}
        kda_pos = {
            layer: i
            for i, layer in enumerate(
                layer for layer in range(num_hidden_layers) if layer not in mla_pos
            )
        }

        def place(kind: str, positions: dict, drafts_from: int | None) -> list[int]:
            rows = self.pool_rows.get(kind, {})
            placed = [-1] * len(rows)
            drafts = 0
            for module, row in rows.items():
                layer = module.layer_num
                if layer in positions:
                    placed[row] = positions[layer]
                elif drafts_from is not None and layer >= num_hidden_layers:
                    placed[row] = drafts_from + drafts
                    drafts += 1
                else:
                    raise RuntimeError(
                        f"PP disaggregation cannot place {kind} row {row}: "
                        f"layer {layer} is not one of the model's "
                        f"{len(positions)} layers of that kind"
                    )
            return placed

        mla = place(MLA_ROWS, mla_pos, len(full))
        # The splice point is the base's MLA-region count; a miscount would
        # send one layer's KV to another's region or drop an index region.
        if len(mla) != num_block_regions - num_index_regions:
            raise RuntimeError(
                f"{num_block_regions - num_index_regions} MLA PAGE regions published "
                f"for {len(mla)} MLA rows; PP disaggregation places one region per row"
            )
        block = mla + (list(base_block[len(mla) :]) if base_block is not None else [])
        if len(block) != num_block_regions:
            raise RuntimeError(
                f"{num_block_regions} PAGE regions published for {len(block)} "
                "MLA and index rows; PP disaggregation places one region per row"
            )
        kda = place(LINEAR_STATE_ROWS, kda_pos, None)
        # Counted from the caches, not from the regions: a stage without a
        # KDA layer publishes no per-layer group, only ReplaySSM's cursor.
        groups = len(slot_indexed_caches(runner, self.replayssm))
        cursor = int(bool(self.replayssm))
        ring = self._ring_slot_regions()
        if num_slot_regions != groups * len(kda) + cursor + ring:
            raise RuntimeError(
                f"{num_slot_regions} slot regions over {len(kda)} KDA rows "
                f"(replayssm={self.replayssm}) are not {groups} per-layer "
                f"groups of {len(kda)} plus {cursor} cursor plus {ring} of the "
                "draft's window ring"
            )
        slots = [g * len(kda_pos) + pos for g in range(groups) for pos in kda]
        if cursor:
            slots.append(groups * len(kda_pos))
        first = groups * len(kda_pos) + cursor
        return block, slots + list(range(first, first + ring))

    def _supports_dcp_index_staging(self) -> bool:
        # One key per token is the base's preshuffled page, which the DCP
        # gather splits by token; a pooled key covers `index_kpool` tokens.
        return not pooled_path_enabled(self._kpool_size())

    # Every PP stage scatters its own layers' state into the unit ids the head
    # names; `ModelRunner._agree_pipeline_checkpoint_spec` sizes them.
    paged_checkpoints_span_pipeline = True

    def _uses_paged_checkpoints(self) -> bool:
        """Whether this run keeps checkpoints as PAGE images rather than slots.

        Off under RapidServe, which `get_num_blocks` *raises* on when the
        transfer copies. Answering yes there would turn "K3 under RapidServe
        keeps no state cache" into "K3 under RapidServe does not start".

        One predicate for both `state_transfer` and `state_spec`, because the
        two disagreeing would size a pool for one mechanism and run the other.
        """
        return not getattr(self.model_runner.config, "enable_rapidserve", False)

    def _reads_midstep(self) -> bool:
        """Whether a checkpoint inside a prefill forward is written in it.

        `chunk_kimi_delta_attn` returns only the final state, so K3's forward
        re-runs each interior target's head instead (`_checkpoint_targets`),
        or, on Kimi-K3.1's fp32 pool, cuts the recurrence at it
        (`kda_ckpt_split`); GLM-5.3's linear attention writes none. Without it the scheduler cuts
        the prefill at every checkpoint, and a prompt pays a second step for
        its prompt-end anchor. Not under PP: the scratch slot is handed back two
        scheduler passes after its forward, which no midstep path has checked
        against a deeper pipeline (Qwen's keeps PAGE off under PP).
        """
        runner = self.model_runner
        return (
            self._uses_paged_checkpoints()
            and runner.hf_text_config.model_type == "kimi_linear"
            and self._decode_image_is_conv_and_ssm()
            and runner.config.pipeline_parallel_size == 1
        )

    def state_transfer(self) -> StateTransfer:
        """A PAGE-image copy, not `GDNStateMixin`'s fork.

        A KDA slot is 53.6 MiB, so a checkpoint held as a slot competes with
        live requests for the pool that admits them. Held as PAGE units it is
        127 ordinary KV blocks — 0.112% of the paged pool — drawn from the same
        free list as everything else, and evicted by the same LRU.

        Midstep-readable on grid 1 (`_reads_midstep`): the re-run ends a head
        at any token, and the conv window needs `conv_kernel - 1` of the
        forward's tokens before the target.

        Interior SSM images use the head re-run's final state, converted by
        the shared checkpoint writer to the pool dtype (`ATOM_GDN_SSM_DTYPE`),
        or, where the builder cuts the recurrence at them (Kimi-K3.1 on an fp32
        pool, `kda_ckpt_split`), the runtime state the block ending there left,
        copied as an end target. End targets copy the settled runtime state. PAGE storage and restore
        preserve those slot bytes exactly. Both pool dtypes are named in the
        layout id, so a build that changed either cannot read another's images.
        """
        if not self._uses_paged_checkpoints():
            return StateTransfer.fork(1)
        shape_k, shape_v = self._state_shape_for_runner()
        dt_k, dt_v = self._state_dtypes()
        # Everything a reader needs to reassemble the image at the same byte
        # offsets. `order` is the one thing the shapes cannot say, and getting
        # it wrong puts every layer but the first in the wrong place; `spec`
        # because the conv state is `(conv_kernel - 1 + num_spec, ...)`, so two
        # otherwise-identical builds disagree on the image's size; `carry`
        # is the narrowing rule, and dropping the conv tail later would be a
        # `v2` rather than a silent reinterpretation of a v1 image.
        tail_shape_fn = getattr(self, "_kpool_tail_plane_shape", None)
        tail_shape = None if tail_shape_fn is None else tail_shape_fn()
        version = "v2" if tail_shape is not None else "v1"
        order = "conv-all-layers,ssm-all-layers"
        tail_layout = ""
        if tail_shape is not None:
            tail_bytes, tail_layers = tail_shape
            order += ",kpool-tail-all-layers"
            tail_layout = (
                f":kpool-tail=layers:{tail_layers},bytes-per-layer:{tail_bytes},"
                f"dtype:{torch.bfloat16}"
            )
        if self.window_ring is not None:
            order += ",dspark-ring-kv-all-layers,dspark-ring-tag"
            tail_layout += self.window_ring.layout()
        layout_id = (
            f"kda-paged-state-{version}"
            f":layers={self.num_state_layers()}"
            f":conv={tuple(shape_k)},{dt_k}"
            f":ssm={tuple(shape_v)},{dt_v}"
            f":order={order}"
            f"{tail_layout}"
            f":tp={get_tp_group().world_size}"
            f":spec={self.num_spec}"
            ":carry=all"
        )
        if not self._reads_midstep():
            return StateTransfer.copy(layout_id, decode_keep=self._decode_keep())
        return StateTransfer.copy(
            layout_id,
            decode_keep=self._decode_keep(),
            readable_midstep=True,
            midstep_grid=1,
            midstep_min_offset=self._midstep_min_offset(),
        )

    def _checkpoint_targets(self, batch) -> dict | None:
        """This step's midstep checkpoints, as `midstep_rerun_rows` device
        tensors for the KDA forward to write them from."""
        if not any(batch.state_save_all):
            return None
        found = self._midstep_targets(batch, 1)
        if not found:
            return None
        if self.ring_planner is not None:
            self.ring_planner.plan_checkpoints(found)
        rows = midstep_rerun_rows(found, batch.num_scheduled_tokens)
        head_ranges = rows.pop("head_ranges", ())
        split = None
        if head_ranges and self._kda_off_main and not self._has_state_fork:
            from atom.model_ops.kimi_k3.kda_ckpt_split import plan_checkpoint_split

            split = plan_checkpoint_split(found, batch)
            if split is not None:
                rows.update(split.values)
        # One small metadata transfer; token-sized ranges are built on the device.
        flat = [value for values in rows.values() for value in values]
        if envs.ATOM_GDN_PREFILL_NO_WAIT:
            # Pinned: a pageable H2D waits for the stream.
            packed = torch.tensor(
                flat,
                dtype=torch.int32,
                pin_memory=torch.device(self.device).type == "cuda",
            ).to(self.device, non_blocking=True)
        else:
            packed = torch.tensor(flat, dtype=torch.int32, device=self.device)
        result, offset = {}, 0
        for name, values in rows.items():
            result[name] = packed[offset : offset + len(values)]
            offset += len(values)
        if split is not None:
            # The heads stay in the transfer; a split step does not read them.
            result["kda_split"] = split.bind(
                {name: result.pop(name) for name in split.values}
            )
        if head_ranges and split is None:
            # The head re-run's token list, read on main's route only.
            result["kda_tokens"] = torch.cat(
                [torch.arange(sum(batch.num_scheduled_tokens), device=self.device)]
                + [
                    torch.arange(start, start + length, device=self.device)
                    for start, length in head_ranges
                ]
            )
        return result

    def _needs_chunk_checkpoint_snapshots(self) -> bool:
        return False

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """MLA paged KV for the full-attention layers, plus the KDA/GDN
        per-request state pool (`GDNStateMixin.state_spec`)."""
        return [page_pool(self._declare_kv_pool().entry_bytes), self.state_spec()]

    def _aligned_index_dim(self) -> int:
        """Indexer entry width, padded to 16B so inductor sees aligned rows."""
        return aligned_index_cache_dim(self.model_runner.config.hf_config)

    # ---- kpool tail buffer -------------------------------------------------
    #
    # GLM-5.3-Flash's indexer caches one POOLED key per `index_kpool` tokens, so
    # the in-progress pool's raw K and gate score have to outlive the step that
    # produced them. They ride the per-request state slots KDA already owns
    # rather than a second paged cache: the buffer is `index_kpool - 1` useful
    # rows of 2 x head_dim bf16 per request per indexer layer -- well under a MB
    # for the whole engine -- and it inherits the state pool's lifetime, fork
    # and relocation semantics for free.

    def _kpool_size(self) -> int:
        """``index_kpool``, or 1 when this model does not pool indexer keys."""
        hf = self.model_runner.config.hf_config
        configured = int(getattr(hf, "index_kpool", 1) or 1)
        return effective_kpool_size(configured)

    def _index_rows_per_block(self) -> int:
        """Index-cache rows one scheduler block owns.

        With the pooled path on, one cached key covers ``index_kpool`` tokens,
        so a block of ``block_size`` tokens needs ``block_size // index_kpool``
        rows rather than one per token. `Config` picks the block size so this
        stays a multiple of the preshuffled row count that
        `deepgemm_fp8_paged_mqa_logits` requires.

        Sizing, allocation, binding and the transfer-region byte count all read
        this one method, so they cannot disagree about how large the cache is.
        """
        runner = self.model_runner
        kpool = self._kpool_size()
        if not pooled_path_enabled(kpool):
            return runner.block_size
        # Raised and not asserted: both are input validation on `--block-size`,
        # and `python -O` would drop them -- the first into a truncating floor
        # division, the second into a layout
        # `deepgemm_fp8_paged_mqa_logits` computes wrongly.
        if runner.block_size % kpool:
            raise ValueError(
                f"kv_cache_block_size={runner.block_size} is not divisible by "
                f"index_kpool={kpool}; Config sets the block size for exactly this"
            )
        rows = runner.block_size // kpool
        if rows % MQA_LOGITS_PRESHUFFLE_ROWS:
            raise ValueError(
                f"{rows} pooled rows per block is not a multiple of "
                f"{MQA_LOGITS_PRESHUFFLE_ROWS}, so deepgemm_fp8_paged_mqa_logits "
                "cannot stay in the preshuffled layout -- the only one it computes "
                "correctly. Raise kv_cache_block_size."
            )
        return rows

    def _kpool_history_size(self) -> int:
        """Return the documented ring bound for speculative rejection."""
        pool = self._kpool_size()
        spec = self.model_runner.config.speculative_config
        num_speculative_tokens = None if spec is None else spec.num_speculative_tokens
        return speculative_kpool_history_size(pool, num_speculative_tokens)

    def _kpool_tail_bytes(self) -> int:
        """Per-request tail bytes across every indexer-owning layer."""
        kpool = self._kpool_size()
        if kpool <= 1 or not getattr(self.model_runner, "has_mla_indexer", False):
            return 0
        hf = self.model_runner.config.hf_config
        index_cache_layer_ids, _ = self._index_cache_layout()
        per_layer = (
            2 * self._kpool_history_size() * hf.index_head_dim * torch.bfloat16.itemsize
        )
        return len(index_cache_layer_ids) * per_layer

    def _kpool_tail_plane_shape(self) -> tuple[int, int] | None:
        """``(bytes per indexer layer, layer count)`` for checkpoint geometry."""
        total = self._kpool_tail_bytes()
        if not total:
            return None
        index_cache_layer_ids, _ = self._index_cache_layout()
        layers = len(index_cache_layer_ids)
        if layers <= 0 or total % layers:
            raise RuntimeError(
                "kpool tail bytes do not form an equal per-layer checkpoint plane"
            )
        return total // layers, layers

    def _decode_image_is_conv_and_ssm(self) -> bool:
        # By the model's kpool, not this stage's planes: under PP only the
        # stages with indexer layers hold a tail.
        return self._kpool_size() <= 1

    def _checkpoint_plane_shapes(self) -> list[tuple[int, int]]:
        """KDA planes plus the partial kpool keys needed to resume exactly."""
        shapes = super()._checkpoint_plane_shapes()
        tail_shape = self._kpool_tail_plane_shape()
        if tail_shape is not None:
            shapes.append(tail_shape)
        if self.window_ring is not None:
            shapes += self.window_ring.plane_shapes()
        return shapes

    def _checkpoint_plane_tensors(self) -> list[torch.Tensor]:
        planes = super()._checkpoint_plane_tensors()
        if self._kpool_tail_plane_shape() is not None:
            planes.append(self.model_runner.kpool_tail_cache)
        if self.ring_planner is not None:
            runner = self.model_runner
            planes += self.ring_planner.planes(
                runner.dspark_ring_kv, runner.dspark_ring_tag
            )
        return planes

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        """The KDA state's views, then the window ring's in plane order, so the
        offload tier's load scatters the same byte stream a store gathers."""
        views = super().state_entry_views(slot)
        if self.ring_planner is not None:
            runner = self.model_runner
            views += self.ring_planner.entry_views(
                runner.dspark_ring_kv, runner.dspark_ring_tag, slot
            )
        return views

    def state_spec(self) -> SubPoolSpec:
        """KDA recurrent state, plus GLM-5.3's kpool tail in the same entry.

        Widening the existing entry rather than declaring a second class keeps
        one slot id per request: the tail must be addressed by exactly the
        index KDA's state is, or a request would read another's partial pool.

        Midstep checkpoints are written into scratch slots borrowed from this
        pool, which otherwise holds exactly one slot per admitted request:
        with every request in, there would be none to borrow.
        """
        base = super().state_spec()
        cfg = self.model_runner.config
        scratch = (
            MIDSTEP_SCRATCH_SLOTS
            if self._reads_midstep()
            and cfg.enable_prefix_caching
            and self._checkpoint_interval() != 0
            else 0
        )
        return state_pool(
            base.name,
            base.entry_bytes
            + self._kpool_tail_bytes()
            + (0 if self.window_ring is None else self.window_ring.slot_bytes),
            entries_per_req=base.entries_per_req,
            extra_entries=base.extra_entries + scratch,
        )

    def allocate_per_req_cache(self, entries: dict[str, int]) -> dict:
        out = super().allocate_per_req_cache(entries)
        num_slots = entries.get(STATE_SLOT_CLASS, 0)
        if self.ring_planner is not None:
            out.update(self.ring_planner.allocate(num_slots, "cuda"))
        if not self._kpool_tail_bytes():
            return out
        hf = self.model_runner.config.hf_config
        index_cache_layer_ids, _ = self._index_cache_layout()
        out["kpool_tail_cache"] = torch.zeros(
            (
                len(index_cache_layer_ids),
                num_slots,
                2,  # 0 = K, 1 = gate score
                self._kpool_history_size(),
                hf.index_head_dim,
            ),
            dtype=torch.bfloat16,
            device="cuda",
        )
        return out

    def relocate_state_slots(self, pairs) -> None:
        """Move the tail with the KDA state it shares a slot group with.

        Missing this would leave a relocated request reading the partial pool
        of whichever request previously held its new slot -- a corruption that
        only shows up once the pool boundary moves under load.
        """
        super().relocate_state_slots(pairs)
        if self.ring_planner is not None and pairs:
            runner = self.model_runner
            self.ring_planner.copy_slots(
                runner.dspark_ring_kv, runner.dspark_ring_tag, pairs
            )
        tail = getattr(self.model_runner, "kpool_tail_cache", None)
        if tail is None or not pairs:
            return
        dsts, srcs = [], []
        for src, dst in pairs:
            dsts.append(tail[:, dst])
            srcs.append(tail[:, src])
        torch._foreach_copy_(dsts, srcs)

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        self.num_blocks = blocks * self.block_ratio
        runner = self.model_runner
        self.kv_pool = self._declare_kv_pool()
        self.kv_pool.allocate(blocks, runner.device, buf=buf)
        out: dict = {}
        if runner.has_mla_indexer:
            self._drop_topk_launches_past(blocks * self._index_rows_per_block())
            index_cache_layer_ids, _ = self._index_cache_layout()
            out["aligned_index_dim"] = self._aligned_index_dim()
            out["index_cache_layer_ids"] = index_cache_layer_ids
            out["index_cache_layer_map"] = {
                global_layer_id: compact_layer_id
                for compact_layer_id, global_layer_id in enumerate(
                    index_cache_layer_ids
                )
            }
        return out

    def _page_unit_index_cache(self) -> tuple[torch.Tensor, ...]:
        """The indexer planes a PAGE unit owns, including FP4 scales.

        Read through the same predicate `sub_pool_specs` prices with, so the
        two cannot disagree: a unit owns index-cache bytes exactly when the
        pool was priced with them.
        """
        if not self.model_runner.has_mla_indexer or self.kv_pool.index is None:
            return ()
        return tuple(
            self.kv_pool.index.view(field.name) for field in self.kv_pool.index.fields
        )

    def build_kv_cache_tensor(self, module):
        from atom.config import KVCacheTensor

        runner = self.model_runner
        if hasattr(module, "base_linear_attention"):
            # This module's KDA slot: the state pool holds one per
            # linear-attention layer, and these modules are what those rows are.
            row = self.pool_rows[LINEAR_STATE_ROWS][module]
            return KVCacheTensor(
                layer_num=module.layer_num,
                k_cache=runner.mamba_k_cache[row],
                v_cache=runner.mamba_v_cache[row],
                k_scale=None,
                v_scale=None,
                replay_buf_k=(runner.replayssm_buf_k[row] if self.replayssm else None),
                replay_buf_u=(runner.replayssm_buf_u[row] if self.replayssm else None),
                replay_buf_g=(runner.replayssm_buf_g[row] if self.replayssm else None),
                replay_flush_arrivals=(
                    runner.replayssm_flush_arrivals[row] if self.replayssm else None
                ),
                replay_flush_wait=(
                    self.replayssm_flush_wait if self.replayssm else None
                ),
                # KDA recurrent state: slot-addressed, not paged. Registered
                # because the forward reads it from `kv_cache_data`, but
                # excluded from every block-addressed transfer.
                per_request_state=True,
            )

        if hasattr(module, "base_attention") and getattr(module, "use_mla", False):
            # This module's MLA row. K3's linear-attention layers are bound
            # above and take none, and a shared draft's layers simply continue
            # the numbering, which is what the pool was sized for.
            row = self.pool_rows[MLA_ROWS][module]
            kv_cache = self.kv_pool.layer("kv", row).view(-1, 1, self.kv_pool.entry_dim)
            module.max_model_len = runner.config.max_model_len
            index_cache = None
            index_scale = None
            if runner.has_mla_indexer and getattr(module, "indexer", None) is not None:
                # The module's own global layer number, not the bind
                # ordinal: the map is keyed globally, and on a non-first PP
                # stage local 0 may be global 39.
                if module.layer_num not in runner.index_cache_layer_map:
                    raise RuntimeError(
                        "Sparse MLA indexer layer is missing from the compact "
                        f"index cache layout: layer_num={module.layer_num}"
                    )
                index_cache = self.kv_pool.layer(
                    "index", runner.index_cache_layer_map[module.layer_num]
                )
                assert module.indexer._indexer_fp4 == self._indexer_fp4
                if self._indexer_fp4:
                    index_scale = self.kv_pool.layer(
                        "index_scale", runner.index_cache_layer_map[module.layer_num]
                    )
                    layout = self.kv_pool.index_layout
                    module.indexer.k_cache.kv_cache[0] = fp4_index_groups(
                        index_cache, layout
                    )
                    module.indexer.k_cache.kv_cache_scale = fp4_index_groups(
                        index_scale, layout
                    )
                else:
                    # FP8 addresses each slot as a flat row; FP4 stays packed.
                    module.indexer.k_cache.kv_cache[0] = index_cache.view(
                        index_cache.shape[0] * index_cache.shape[1],
                        1,
                        runner.aligned_index_dim,
                    )
                # kpool: this layer's slice of the per-request tail buffer,
                # bound here for the same reason the index cache is -- the
                # indexer has no other route to a runner-owned tensor.
                tail = getattr(runner, "kpool_tail_cache", None)
                if tail is not None:
                    module.indexer.kpool_tail_cache = tail[
                        runner.index_cache_layer_map[module.layer_num]
                    ]
            module.kv_cache = kv_cache
            return KVCacheTensor(
                layer_num=module.layer_num,
                k_cache=kv_cache,
                v_cache=None,
                k_scale=None,
                v_scale=None,
                index_cache=index_cache,
                index_scale=index_scale,
            )

        return None

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        # The draft's slots go up with either phase's attention metadata
        # (`stage_prefill` / `stage_decode`).
        members = super().h2d_group_members()
        for name in ("draft_ctx_slots", "draft_window_ring_rows"):
            if name in self.model_runner.forward_vars:
                for phase in ("prefill_metadata", "decode_metadata"):
                    members[phase] = members.get(phase, ()) + (name,)
        if TABLE in self.model_runner.forward_vars:
            members["decode_metadata"] = members.get("decode_metadata", ()) + (TABLE,)
        return members

    # ---- the last verify's verdict, taken on the device (`device_verdict`) ---

    def consumes_device_verdict(self, batch, max_seqlen_q: int) -> bool:
        return self.verdict is not None and self.verdict.consumes(batch, max_seqlen_q)

    def expects_device_verdict(self, batch) -> bool:
        return self.verdict is not None and self.verdict.expects(batch)

    def commit_speculative_state(self, metadata, last_token_indices):
        super().commit_speculative_state(metadata, last_token_indices)
        if self.verdict is not None:
            self.verdict.committed(last_token_indices)

    def _counts_on_device(self) -> bool:
        return self.verdict is not None and self.verdict.on  # `settle` stores them

    def prepare_num_accepted_tokens(self, batch):
        if not self._counts_on_device():
            super().prepare_num_accepted_tokens(batch)

    def finish_decode(
        self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
    ):
        moved = False
        if self.verdict is not None:
            self.verdict.settle()
            moved = self.verdict.on and self.verdict.moves_counts
        if (
            moved
        ):  # the plan it keeps is keyed by the host's counts (`_sparse_mtp_plan`)
            self._sparse_mtp_held = None
        super().finish_decode(
            batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        if moved:
            self._sparse_mtp_held = None

    def stage_prefill(self, batch, running_bs, running_tokens, group):
        built = super().stage_prefill(batch, running_bs, running_tokens, group)
        scheduled_bs = batch.total_seqs_num_prefill
        self._stage_draft_ctx_slots(
            batch,
            batch.num_scheduled_tokens[:scheduled_bs],
            running_tokens,
            group,
            running_bs,
        )
        return built

    def stage_decode(self, batch, running_bs, running_tokens, max_seqlen_q, group):
        built = super().stage_decode(
            batch, running_bs, running_tokens, max_seqlen_q, group
        )
        _, lengths, _ = self.decode_spans(batch)
        self._stage_draft_ctx_slots(batch, lengths, running_tokens, group, running_bs)
        if self.verdict is not None:
            self.verdict.stage(batch, running_bs, running_tokens, group)
        return built

    @property
    def prefill_token_graph_sizes(self) -> tuple[int, ...] | None:
        """A sparse model's (Kimi-K3.1): 256, 512, then every 256 rows from
        1024 to 1536. Past that a graph saves a prefill little (4% to 9% at
        2049 and 2304 new rows, TP8 + DCP8) for KV it costs: each bucket's
        graphs, and a pool that grows with the largest
        (`_prefill_token_graph_overhead`). None for a dense one: the default."""
        return (256, 512, 1024, 1280, 1536) if self.is_sparse else None

    @property
    def supports_token_graph(self) -> bool:
        """Every launch outside the model's eager regions -- the KDA recurrence,
        the MLA prefill core, a sparse layer's DSA indexer and attention -- is
        sized by the token count alone, so a prefill may pad to a recorded
        token-graph bucket. The dense regions (`_kda_recurrence`,
        `attention_mla._mla_prefill_core`) run the whole bucket. A pad row
        belongs to no request: its batch id and KV slot are -1, it lies past
        every request's `cu_seqlens` (a padding request there is zero long),
        and the KDA metadata names the requests' rows and state slots alone.
        Their kernels skip it. The sparse regions (`sparse_attn_indexer`,
        `base_attention._attention_live_rows`) run the scheduled rows alone,
        which is all a sparse step's metadata covers.

        Not under DP: a decoding or idle rank would replay the prefill
        recording (`ForwardMode._pad_to_token_graph`), whose regions serve a
        prefill alone. Nor under PCP, whose dummy recording leaves out the live
        step's query split and merge (`MLAAttention.prefill_split_supported`
        leaves PCP to this check). Only while the model opted every MLA
        layer of its own in (`MLAAttention.split_prefill_recording`) and each
        dense one can take the prefill split
        (`MLAAttention.prefill_split_supported`: no ``o_proj`` inside it, no
        ``ATOM_USE_TRITON_GEMM``).
        Any other dense layer would run as one region, which cannot serve a
        padded bucket: `forward_impl` takes no live row count, so its FP8
        prefill attention would quantize the bucket's pad rows with the step's.
        Kimi-K3 opts every layer in; Kimi-K3.1, whose layers all carry a DSA
        indexer, every layer whose query is unscaled, the rows its attention
        cuts; GLM-5.3-Flash, whose layers are all sparse, none. A drafter's
        layers, numbered past the target's (`layer_offset`), do not count: the
        recording runs the target alone."""
        config = self.model_runner.config
        if (
            config.parallel_config.data_parallel_size != 1
            or config.prefill_context_parallel_size > 1
        ):
            return False
        target_layers = config.hf_config.num_hidden_layers
        sfc = config.compilation_config.static_forward_context
        target_mla = [
            impl
            for module in sfc.values()
            if isinstance(impl := getattr(module, "impl", None), MLAAttention)
            and impl.layer_num < target_layers
        ]
        return bool(target_mla) and all(
            impl.split_prefill_recording
            and (impl.is_sparse_mla or impl.prefill_split_supported())
            for impl in target_mla
        )

    def _stage_draft_ctx_slots(
        self, batch, seqlens_q: np.ndarray, rows: int, group, running_bs: int = 0
    ) -> None:
        """The draft's own slot for each scheduled token, `-1` out to `rows`,
        the width the target's `slot_mapping` goes up at, counted into
        ``group``.

        Runs after the target's staging, whose host positions and packed
        block table it reads. No DCP filter, as the draft stores every token,
        and `entry_tokens` per block id. Under the window ring, slots in the
        requests' rings instead (`_stage_ring_slots`).
        """
        var = self.model_runner.forward_vars
        buf = var.get("draft_ctx_slots")
        if buf is None or batch.is_dummy_run:
            return
        if self.ring_planner is not None:
            self._stage_ring_slots(batch, seqlens_q, rows, running_bs, group)
            return
        n = int(seqlens_q.sum())
        buf.np[n:rows] = -1
        if batch.block_tables:
            slot_mapping(
                var["positions"].np[:n],
                seqlens_q,
                var["block_tables"].np,
                self.model_runner.draft_kv_builder.kv_pool.entry_tokens,
                out=buf.np[:n],
                scratch=self.token_axis_scratch,
            )
        else:
            buf.np[:n] = -1
        group.set_count(buf, rows)

    def build_for_cudagraph_capture(self, bs: int, *, decode_ubatch_slices=None):
        attn_metadata, context = super().build_for_cudagraph_capture(
            bs, decode_ubatch_slices=decode_ubatch_slices
        )
        attn_metadata.gdn_metadata = self._build_gdn_capture_metadata(bs)
        return attn_metadata, context


class KimiAiterMLAGDNMetadataBuilder(_KimiMLAGDNCommon, AiterMLAMetadataBuilder):
    pass


class KimiTritonMLAGDNMetadataBuilder(_KimiMLAGDNCommon, TritonMLAMetadataBuilder):
    pass
