# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import math

import numpy as np
import torch
from aiter.dist.parallel_state import get_tp_group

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
from atom.spec_decode.dspark_window_ring import (
    dspark_window_ring,
    ring_checkpoint_rows,
    ring_ctx_slots,
)
from atom.utils import CpuGpuBuffer, envs
from atom.utils.forward_context import AttentionMetaData, Context

from .aiter_mla import (
    MLA_ROWS,
    AiterMLAMetadataBuilder,
    aligned_index_cache_dim,
)
from .backends import AttentionBackend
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


def _window_ring(builder):
    """The released DSpark draft's window ring, kept in ``builder``'s state
    slots, or None for any other draft (`dspark_window_ring`)."""
    if "_dspark_ring" not in builder.__dict__:
        ring = dspark_window_ring(builder.model_runner.config)
        if ring is not None:
            builder._check_window_ring()
        builder.__dict__["_dspark_ring"] = ring
    return builder.__dict__["_dspark_ring"]


def _ring_slot_bytes(builder) -> int:
    ring = _window_ring(builder)
    return 0 if ring is None else ring.slot_bytes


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
    def __init__(self, model_runner):
        super().__init__(model_runner=model_runner)
        self._declare_draft_ctx_slots(model_runner)

    def _declare_draft_ctx_slots(self, model_runner) -> None:
        """A draft that declares a pool of its own stores every token of the
        target forward at that pool's entry size. Under DCP that is not what
        the target's slots address (DCP-filtered, `block_size` tokens), so it
        gets slots of its own; at DCP 1 it writes through the target's."""
        drafter = getattr(model_runner, "drafter", None)
        spec = getattr(getattr(drafter, "model", None), "kv_pool_spec", None)
        ring = spec is not None and _window_ring(self) is not None
        if ring or (spec is not None and spec.needs_own_ctx_slots(model_runner.config)):
            model_runner.forward_vars["draft_ctx_slots"] = CpuGpuBuffer(
                self.max_num_batched_tokens,
                dtype=torch.int64,
                device=self.device,
                publication_group="draft_ctx_slots",
            )
        if ring:
            # Each batch row's state slot, the ring the draft block reads.
            model_runner.forward_vars["draft_ring_slots"] = CpuGpuBuffer(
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
        slot set would leave it behind), and neither PP nor PCP, which no ring
        path covers. P/D moves `state_slot_regions`, which do not include it.
        """
        from atom.kv_transfer.disaggregation.factory import resolve_pd_backend

        runner = self.model_runner
        cfg = runner.config
        problems = []
        if runner.hf_text_config.model_type != "kimi_linear":
            problems.append(f"target {runner.hf_text_config.model_type}")
        if not self._uses_paged_checkpoints():
            problems.append("no PAGE checkpoints (RapidServe)")
        if self.slots_per_req() != 1:
            problems.append(f"{self.slots_per_req()} state slots per request")
        if cfg.pipeline_parallel_size != 1:
            problems.append(f"PP {cfg.pipeline_parallel_size}")
        if cfg.prefill_context_parallel_size != 1:
            problems.append(f"PCP {cfg.prefill_context_parallel_size}")
        if resolve_pd_backend(cfg.kv_transfer_config) is not None:
            problems.append("P/D disaggregation")
        if problems:
            raise ValueError(
                "the released Kimi-K3.1 DSpark draft keeps its window in the "
                "Kimi-K3 KDA state slot, which needs a kimi_linear target, PAGE "
                "checkpoints, ReplaySSM (one slot per request), PP=1, PCP=1 and "
                "no P/D; this deployment has " + ", ".join(problems)
            )

    def _copy_ring_slots(self, pairs) -> None:
        """Copy the ring of each `(src, dst)` slot pair, tags included."""
        runner = self.model_runner
        kv, tag = runner.dspark_ring_kv, runner.dspark_ring_tag
        dsts, srcs = [], []
        for src, dst in pairs:
            if src == dst:
                continue
            dsts += [kv[:, dst], tag[:, dst]]
            srcs += [kv[:, src], tag[:, src]]
        if dsts:
            torch._foreach_copy_(dsts, srcs)

    def _stage_ring_slots(self, batch, seqlens_q, rows, running_bs, group) -> None:
        """The ring's half of `_stage_draft_ctx_slots`: each scheduled token's
        ring slot when it is among its request's last ``R`` positions of this
        forward, each batch row's state slot, and the step's write plan."""
        ring = _window_ring(self)
        var = self.model_runner.forward_vars
        buf, row_buf = var["draft_ctx_slots"], var["draft_ring_slots"]
        reqs = len(seqlens_q)
        row_slots = np.full(reqs, -1, dtype=np.int64)
        for row, slot in zip(batch.state_rows, batch.state_slots_committed):
            if row < reqs:
                row_slots[row] = slot
        n = int(seqlens_q.sum())
        buf.np[n:rows] = -1
        written = ring_ctx_slots(
            var["positions"].np[:n], seqlens_q, row_slots, ring.ring_tokens, buf.np
        )
        group.set_count(buf, rows)
        width = max(running_bs, reqs)
        row_buf.np[:reqs] = row_slots
        row_buf.np[reqs:width] = -1
        group.set_count(row_buf, width)
        cu = np.concatenate(([0], np.cumsum(seqlens_q, dtype=np.int64)))
        # Each row's first position, which a midstep offset counts from.
        starts = (
            var["positions"].np[np.minimum(cu[:-1], max(n - 1, 0))].astype(np.int64)
        )
        self._ring_plan = {
            "rows": written,
            "ckpt_toks": None,
            "ckpt_slots": None,
            "ckpt_pairs": [],
            "starts": starts,
            "cu": cu,
        }

    def _plan_ring_checkpoints(self, found) -> None:
        """Add a midstep image's window to this step's ring plan."""
        plan = getattr(self, "_ring_plan", None)
        if plan is None:
            # The image would keep its scratch slot's last tenant's window.
            raise RuntimeError(
                "DSpark window ring: a midstep image with no staged write plan"
            )
        toks, slots, pairs = ring_checkpoint_rows(
            found, plan["cu"], plan["starts"], _window_ring(self).ring_tokens
        )
        plan["ckpt_toks"], plan["ckpt_slots"], plan["ckpt_pairs"] = toks, slots, pairs

    def take_dspark_ring_plan(self) -> dict:
        """This step's ring writes, for `DSparkProposer.compute_draft_kv`; once.

        ``rows``: the forward's token indices written into the live rings, or
        None for all of them. ``ckpt_pairs``: ``(runtime, image)`` slots
        copied before any write; ``ckpt_toks`` / ``ckpt_slots``: the image
        windows' rows and ring slots, written with the live rows. No ReplaySSM
        fork reaches here: under PAGE checkpoints admission never forks a slot
        (`BlockManager`), so a request's ring only moves by relocation.
        """
        plan = getattr(self, "_ring_plan", None)
        if plan is None:
            raise RuntimeError(
                "DSpark window ring: no staged write plan for this forward"
            )
        self._ring_plan = None
        return plan

    def copy_ring_slots_for_plan(self, plan) -> None:
        """The runtime rings into their midstep images, before any write."""
        self._copy_ring_slots(plan["ckpt_pairs"])

    def spec_honours_state_fork(self) -> bool:
        # K3's KDA forward reads the fork table; glm5_next's does not.
        return self.model_runner.hf_text_config.model_type == "kimi_linear"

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

        if config.pipeline_parallel_size > 1 and self.model_runner.has_mla_indexer:
            # A PP stage places its MLA rows and KDA slots by layer; a sparse
            # MLA model's indexer regions have no such placement.
            raise NotImplementedError(
                f"{model_type} disaggregated serving does not support pipeline "
                "parallelism with a sparse MLA indexer (pipeline_parallel_size="
                f"{config.pipeline_parallel_size}). Run the P and D instances "
                "with PP=1."
            )

        tensors.slot_regions, tensors.num_slots = self.state_slot_regions()
        tensors.slot_region_tp_segments = self._kda_slot_tp_segments(
            len(tensors.slot_regions)
        )
        tensors.slot_region_tp_replicated = [False] * len(tensors.slot_regions)
        if self.replayssm and tensors.slot_regions:
            tensors.slot_region_tp_replicated[-1] = True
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
            mla, slots = self._pp_consumer_region_indices(
                len(tensors.block_regions), len(tensors.slot_regions)
            )
            tensors.block_region_consumer_indices = mla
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
        self, num_block_regions: int, num_slot_regions: int
    ) -> tuple[list[int], list[int]]:
        """This stage's MLA and KDA regions, placed in a PP=1 peer's lists.

        Each row is placed by its module's own layer number: the peer numbers
        its MLA rows over the full-attention layers and its slots over the KDA
        layers, group by group (conv, SSM, then ReplaySSM's records and its
        one cursor), the same order `state_slot_regions` publishes here.

        Only dense MLA rows are placed, as Kimi-K3 has: `get_kv_transfer_tensors`
        refuses a sparse MLA model (`has_mla_indexer`, e.g. `glm5_next_text`)
        under PP before this.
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
        if len(mla) != num_block_regions:
            raise RuntimeError(
                f"{num_block_regions} PAGE regions published for {len(mla)} "
                "MLA rows; PP disaggregation places one region per row"
            )
        kda = place(LINEAR_STATE_ROWS, kda_pos, None)
        # Counted from the caches, not from the regions: a stage without a
        # KDA layer publishes no per-layer group, only ReplaySSM's cursor.
        groups = len(slot_indexed_caches(runner, self.replayssm))
        cursor = int(bool(self.replayssm))
        if num_slot_regions != groups * len(kda) + cursor:
            raise RuntimeError(
                f"{num_slot_regions} slot regions over {len(kda)} KDA rows "
                f"(replayssm={self.replayssm}) are not {groups} per-layer "
                f"groups of {len(kda)} plus {cursor} cursor"
            )
        slots = [g * len(kda_pos) + pos for g in range(groups) for pos in kda]
        if cursor:
            slots.append(groups * len(kda_pos))
        return mla, slots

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
        re-runs each interior target's head instead (`_checkpoint_targets`);
        GLM-5.3's linear attention writes none. Without it the scheduler cuts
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
        the shared checkpoint writer to the pool dtype (`ATOM_GDN_SSM_DTYPE`).
        End targets copy the settled runtime state. PAGE storage and restore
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
        ring = _window_ring(self)
        if ring is not None:
            order += ",dspark-ring-kv-all-layers,dspark-ring-tag"
            tail_layout += ring.layout()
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
            midstep_min_offset=self._conv_state_len(),
        )

    def _checkpoint_targets(self, batch) -> dict | None:
        """This step's midstep checkpoints, as `midstep_rerun_rows` device
        tensors for the KDA forward to write them from."""
        if not any(batch.state_save_all):
            return None
        found = self._midstep_targets(batch, 1)
        if not found:
            return None
        if self.__dict__.get("_dspark_ring") is not None:
            self._plan_ring_checkpoints(found)
        rows = midstep_rerun_rows(found, batch.num_scheduled_tokens)
        head_ranges = rows.pop("head_ranges", ())
        # One small metadata transfer; token-sized ranges are built on the device.
        packed = torch.tensor(
            [value for values in rows.values() for value in values],
            dtype=torch.int32,
            device=self.device,
        )
        result, offset = {}, 0
        for name, values in rows.items():
            result[name] = packed[offset : offset + len(values)]
            offset += len(values)
        if head_ranges:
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
        ring = _window_ring(self)
        if ring is not None:
            shapes += ring.plane_shapes()
        return shapes

    def _checkpoint_plane_tensors(self) -> list[torch.Tensor]:
        planes = super()._checkpoint_plane_tensors()
        if self._kpool_tail_plane_shape() is not None:
            planes.append(self.model_runner.kpool_tail_cache)
        if _window_ring(self) is not None:
            planes += [
                self.model_runner.dspark_ring_kv,
                self.model_runner.dspark_ring_tag,
            ]
        return planes

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        """The KDA state's views, then the window ring's in plane order, so the
        offload tier's load scatters the same byte stream a store gathers."""
        views = super().state_entry_views(slot)
        if _window_ring(self) is not None:
            for plane in (
                self.model_runner.dspark_ring_kv,
                self.model_runner.dspark_ring_tag,
            ):
                views += [
                    plane[layer, slot : slot + 1] for layer in range(plane.shape[0])
                ]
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
            base.entry_bytes + self._kpool_tail_bytes() + _ring_slot_bytes(self),
            entries_per_req=base.entries_per_req,
            extra_entries=base.extra_entries + scratch,
        )

    def allocate_per_req_cache(self, entries: dict[str, int]) -> dict:
        out = super().allocate_per_req_cache(entries)
        num_slots = entries.get(STATE_SLOT_CLASS, 0)
        ring = _window_ring(self)
        if ring is not None:
            R = ring.ring_tokens
            # Layer l's K is plane 2l and its V plane 2l+1, each a slot-major
            # run of `pages` pages the block read pages through.
            out["dspark_ring_kv"] = torch.zeros(
                (2 * ring.layers, num_slots, R, ring.kv_heads, ring.head_dim),
                dtype=ring.kv_dtype,
                device="cuda",
            )
            # One element past the plane: where a scatter with no slot lands.
            store = torch.full(
                (num_slots * R + 1,), -1, dtype=torch.int32, device="cuda"
            )
            out["dspark_ring_tag_store"] = store
            out["dspark_ring_tag"] = store[: num_slots * R].view(1, num_slots, R)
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
        if _window_ring(self) is not None and pairs:
            self._copy_ring_slots(pairs)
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
                    module.indexer.k_cache.kv_cache[0] = index_cache
                    module.indexer.k_cache.kv_cache_scale = index_scale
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
        for name in ("draft_ctx_slots", "draft_ring_slots"):
            if name in self.model_runner.forward_vars:
                for phase in ("prefill_metadata", "decode_metadata"):
                    members[phase] = members.get(phase, ()) + (name,)
        return members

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
        return built

    @property
    def supports_token_graph(self) -> bool:
        """Every launch outside the model's eager regions -- the KDA recurrence
        and the MLA prefill core -- is sized by the token count alone, so a
        prefill may pad to a recorded token-graph bucket. The regions
        (`_kda_recurrence`, `attention_mla._mla_prefill_core`) run the whole
        bucket too. A pad row belongs to no request: its batch id and KV slot
        are -1, it lies past every request's `cu_seqlens` (a padding request
        there is zero long), and the KDA metadata names the requests' rows and
        state slots alone. Their kernels skip it.

        Not under DP: a decoding or idle rank would replay the prefill
        recording (`ForwardMode._pad_to_token_graph`), whose regions serve a
        prefill alone. Only while the model opted every MLA layer of its own
        into the prefill split (`MLAAttention.split_prefill_recording`, which
        Kimi-K3 sets) and each can take it
        (`MLAAttention.prefill_split_supported`: no sparse layer, PCP or
        ``ATOM_USE_TRITON_GEMM``). Any other layer would run as one region,
        which cannot serve a padded bucket: `forward_impl` takes no live row
        count, so its FP8 prefill attention would quantize the bucket's pad
        rows with the step's. A sparse layer's DSA indexer is besides no
        eager region and returns on the recording's dummy step, so a replay
        would attend with a stale top-k. So no model on this builder with a
        sparse MLA layer records: Kimi-K3.1, whose layers opt in but all carry
        a DSA indexer, and GLM-5.3-Flash, whose layers are all sparse and opt
        nothing in. A drafter's layers, numbered past the target's
        (`layer_offset`), do not count: the recording runs the target alone."""
        config = self.model_runner.config
        if config.parallel_config.data_parallel_size != 1:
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
            impl.split_prefill_recording and impl.prefill_split_supported()
            for impl in target_mla
        )

    def build_for_token_graph_capture(self, tokens: int):
        """A request-less prefill of ``tokens`` rows for recording that
        token-graph bucket. A dummy step: its regions hand back zeros of their
        output's shape and touch no KV or state -- a replay runs them on the
        live step -- and the segments need only its shape."""
        if not 0 < tokens <= self.model_runner.config.max_num_batched_tokens:
            raise ValueError(
                f"token-graph bucket {tokens} exceeds max_num_batched_tokens"
            )
        positions = self.model_runner.forward_vars["positions"].gpu[:tokens]
        positions.zero_()
        context = Context(
            positions=positions,
            is_prefill=True,
            is_dummy_run=True,
            scheduled_bs=1,
            scheduled_tokens=tokens,
            running_bs=1,
            running_tokens=tokens,
        )
        return AttentionMetaData(max_seqlen_q=tokens, max_seqlen_k=tokens), context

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
        if "draft_ring_slots" in var:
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
    def _supports_dcp_index_staging(self) -> bool:
        return False


class KimiTritonMLAGDNMetadataBuilder(_KimiMLAGDNCommon, TritonMLAMetadataBuilder):
    pass
