# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse mono decode host runtime on ATOM's native ``StepOverrideModel`` contract.

The runtime is bound once by ``StepOverrideModel.bind_runner`` and reached
only through the contract hooks:

* ``startup_capture`` records the unified step graph (target forward, fused
  verify head with host-ring publish and block-metadata tail, draft block
  backbone and the fused draft candidate walk) and its clean-step variant
  (device step advance + the same graph) after the engine's graph capture;
* ``prepare_step`` decides the clean decode step's eligibility and signature
  before returning prepared inputs, so the production staging is skipped and
  only the clean graph replays;
* ``step_override`` replays the armed clean graph, or the base graph, and
  returns the served-step handle whose verify outputs carry the mapped host
  ring mirrors and whose ``draft_ids(bs)`` stages the draft ids the graph's
  fused draft head wrote.
"""

from __future__ import annotations

import gc
import logging

import numpy as np
import torch
from aiter.dist.parallel_state import get_tp_group, graph_capture

import atom.models.muse_spark.draft_topk as muse_draft_topk
from atom.distributed.group_agreement import group_agree
from atom.model_engine.output_transfer import attach_host_mirror
from atom.models.muse_spark.dflash2 import MuseSparkDFlash2
from atom.models.muse_spark.mono._dispatch import MonoDecodeModel
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.models.muse_spark.mono.draft.dispatch import MonoDraftModel
from atom.models.muse_spark.mono.draft.runner import MuseDraftRunner
from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported
from atom.spec_decode.drafter import aux_blocks
from atom.utils.forward_context import (
    Context,
    get_forward_context,
    reset_forward_context,
    set_forward_context,
)
from atom.utils.region_graph import ReqGraph, retain_eager_cache

from . import rings as ring_rt
from .capture import CaptureMixin
from .shadows import (
    CLEAN_GRAPH_KEY,
    STEP_GRAPH_KEY,
    ShadowGuardMixin,
    _same_ptr,
    greedy_flags,
    head_input_ids,
    slot_mapping_swa,
)

logger = logging.getLogger("atom")

WHAT = "Muse mono decode"
_MUSE_ARCH = "MuseSparkForConditionalGeneration"


class _ServedMuseStep:
    """``StepOverrideModel``'s served-step handle for a replayed Muse graph.

    ``verify_outputs(bs)`` returns the target's static verify buffers; on the
    bs=1 mapped-ring path both tensors carry a host mirror
    (``atom.model_engine.output_transfer.attach_host_mirror``) so the native
    D2H queues read the coherent host ring instead of copying D2H.
    ``draft_ids(bs)`` stages the next step's draft ids the replayed graph's
    fused draft head wrote (through ``tokenIDProcessor.prepare_draft_ids``,
    with the mapped host draft ring mirror on the token tensor)."""

    __slots__ = (
        "batch",
        "head",
        "output_stream",
        "rings",
        "runtime",
        "seq",
        "spec_status",
        "token_ids",
    )

    def __init__(self, runtime, verified, output_stream, batch) -> None:
        self.runtime = runtime
        self.batch = batch
        self.token_ids = verified.token_ids
        self.spec_status = verified.spec_status
        self.head = runtime.runner.verify_head
        self.seq = int(self.head.last_pub_seq or 0)
        self.rings = ring_rt.mapped_host_rings(self.head)
        self.output_stream = output_stream

    def verify_outputs(self, bs: int):
        tokens = self.token_ids[:bs]
        spec = self.spec_status[:, :bs]
        rings = self.rings
        if (
            rings is not None
            and self.seq > 0
            and int(bs) == 1
            and tuple(self.token_ids.shape) == (1, ROWS)
            and tuple(self.spec_status.shape) == (3, 1)
        ):
            views = ring_rt.ring_host_views(rings, self.runtime._ring_cache)
            sampled_host, spec_host = ring_rt.ring_verify_slot(views, self.seq)
            wait = ring_rt.VerifyHostWait(rings, self.seq, tokens, spec)
            attach_host_mirror(tokens, sampled_host, wait)
            attach_host_mirror(spec, spec_host, wait)
        return tokens, spec

    def served_draft_ids(self, bs: int):
        return self.runtime.served_draft_ids(self.batch, bs)


class MuseHostRuntime(ShadowGuardMixin, CaptureMixin):
    """Host-side runtime for a Muse mono decode deployment: it owns the unified
    step graphs, the clean-step guard/shadows and the mapped-ring served handle."""

    def __init__(self, runner, target_model):
        self.runner = runner
        self.target_model = target_model
        self.drafter = runner.drafter
        self.builder = runner.attn_metadata_builder
        self.device = runner.device
        self.step_graph = None
        self._step_graph_meta = None
        self.step_graph_clean = None
        self._clean_graph_meta = None
        self._clean_graph_ok = False
        self._clean_step_armed = False
        self._static_ok = False
        self._clean_md = None
        self._clean_spec_md = None
        self._adv_plan = None
        self._adv_runners = {}
        self._adv_warm_refs = None
        self._draft_sig = None
        self._draft_head_fused = False
        self._ring_cache = {}
        self._draft_alloc_pages = None
        self._reset_shadows()
        self.active = self._probe_deployment()

    def _probe_deployment(self):
        hf = self.runner.config.hf_config
        if _MUSE_ARCH not in tuple(hf.architectures or ()):
            return False
        if not isinstance(self.target_model, MonoDecodeModel):
            return False
        lazy = self.target_model._mono
        if lazy is None or not lazy.enabled:
            return False
        dev = torch.device(self.runner.device)
        self._draft_alloc_pages = torch.zeros(1, dtype=torch.int32, device=dev)
        return True

    # ------------------------------------------------------- draft helpers

    def _find_draft_parts(self):
        drafter = self.drafter
        if drafter is None:
            return None
        dmodel = drafter.model
        if not isinstance(dmodel, MonoDraftModel):
            return None
        inner = dmodel.model
        if not isinstance(inner, MuseSparkDFlash2):
            return None
        draft_runner = dmodel.graph_runner()
        if not isinstance(draft_runner, MuseDraftRunner):
            return None
        return dmodel, inner, draft_runner

    def _draft_parts(self):
        parts = self._find_draft_parts()
        if parts is None:
            raise RuntimeError("draft model is not the Muse mono block draft")
        return parts

    @staticmethod
    def _sig_of(t):
        return (
            int(t.data_ptr()),
            tuple(int(x) for x in t.shape),
            tuple(int(x) for x in t.stride()),
            str(t.dtype),
        )

    def _draft_outer_sig(self, verifier, head):
        """The fixed draft-step tensor signature the recorded draft launches
        bake, or None."""
        _dmodel, _inner, _draft_runner = self._draft_parts()
        drafter = self.drafter
        if verifier is None or head is None:
            return None
        pass_ = drafter.block
        if pass_ is None:
            return None
        state = drafter.block_draft_state
        forward_vars = self.runner.forward_vars
        s = self._sig_of
        return (
            pass_.name,
            s(forward_vars["draft_block_tables"][:1]),
            s(pass_.buffer("anchor_positions", 1)),
            s(state.positions[:1]),
            s(state.slots[:ROWS].view(1, ROWS)),
            s(state.context_lens[:1]),
            s(self._draft_alloc_pages[:1]),
            s(head.next_ids_buffer(verifier)[:1]),
            s(forward_vars["positions"].gpu[:ROWS]),
            s(verifier.spec_status[2]),
            s(pass_.buffer("anchor_ids", 1)),
            int(state.entry_tokens),
            int(state.pad_context_len),
        )

    def _draft_outer_ok(self, verifier, head) -> bool:
        sig = self._draft_outer_sig(verifier, head)
        if sig is None or self._draft_sig is None or sig != self._draft_sig:
            return self._reject_clean("drafter:outer_sig")
        return True

    def _draft_direct_ok(self) -> bool:
        """Whether the draft kernel's baked direct tap/position/ring-slot
        pointers still match the live target buffers (the graph reads them)."""
        _dmodel, _inner, draft_runner = self._draft_parts()
        if not draft_runner.fused_embed:
            return self._reject_clean("drafter:fused_embed")
        if not draft_runner.graph_direct_baked:
            return self._reject_clean("drafter:graph_direct")
        tap_src = draft_runner.tap_src_ptrs
        if len(tap_src) != draft_abi.NTAP or not all(tap_src):
            return self._reject_clean("drafter:tap_src")
        taps = aux_blocks(self.drafter)
        if tuple(int(b.data_ptr()) for b in taps) != tap_src:
            return self._reject_clean("drafter:tap_ptr")
        forward_vars = self.runner.forward_vars
        if int(draft_runner.context_pos_ptr) != int(
            forward_vars["positions"].gpu.data_ptr()
        ):
            return self._reject_clean("drafter:ctx_pos_ptr")
        if int(draft_runner.context_slot_ptr) != int(
            forward_vars["draft_ring_slots"].gpu.data_ptr()
        ):
            return self._reject_clean("drafter:ctx_slot_ptr")
        return True

    def _stage_draft_context(self, positions) -> bool:
        """Stage this step's target context rows into the draft kernel's fixed
        buffers through the draft wrapper (direct pointers, no copy)."""
        dmodel, _inner, _draft_runner = self._draft_parts()
        taps = aux_blocks(self.drafter)
        if len(taps) != draft_abi.NTAP:
            return False
        taps_sliced = [b[:ROWS] for b in taps]
        slot_mapping = self.runner.forward_vars["draft_ring_slots"].gpu[:ROWS]
        dmodel.write_context_kv(taps_sliced, positions, slot_mapping)
        return True

    # ------------------------------------------------------- capture glue

    def _mono_runner(self):
        lazy = self.target_model._mono
        return lazy.runner if lazy is not None and lazy.enabled else None

    @staticmethod
    def _set_unified_step_context(context):
        context.is_prefill = False
        context.is_draft = False
        context.is_dummy_run = False
        context.scheduled_bs = 1
        context.running_bs = 1
        context.scheduled_tokens = ROWS
        context.running_tokens = ROWS
        context.running_tokens_are_unified = True

    def _agree_clean_graph_recorded(self) -> bool:
        try:
            tp_group = get_tp_group()
            world = int(tp_group.world_size)
            if world <= 1:
                return self.step_graph_clean is not None
            return bool(
                group_agree(self.step_graph_clean is not None, tp_group.cpu_group)
            )
        except RuntimeError:
            logger.exception(
                "muse_mono: clean graph rank agreement failed; dropping clean graph"
            )
            return False

    def _log_graph_recorded(self, head, label: str) -> None:
        if int(self.runner.rank) == 0:
            logger.info(
                "muse_mono: %s recorded (bs=1, q=%d), SC_PUB_SEQ=%d",
                label,
                ROWS,
                int(head.pub_seq),
            )

    def _record_graph(self, key, capture_body, positions, meta_plan, adv_plan, head):
        head.clear_last_pub_seq()
        graph = ReqGraph()
        gc.collect()
        gc.disable()
        try:
            with graph_capture():
                graph.record(
                    lambda: capture_body(positions, meta_plan, adv_plan), key=key
                )
        finally:
            gc.enable()
            gc.collect()
        head.clear_last_pub_seq()
        return graph

    def _build_clean_spec_metadata(self, drafter, input_ids_ref) -> None:
        runner = self.runner
        lengths = np.array([ROWS], dtype=np.int32)
        cu = np.array([ROWS], dtype=np.int32)
        owner = runner.h2d_owner
        tgroup = runner.h2d_groups["token_inputs"]
        owner.begin()
        try:
            spec_indices = drafter.prepare_spec_decode_indices(lengths, cu, tgroup)
            tgroup.publish()
            self._clean_spec_md = drafter.calc_spec_decode_metadata(
                input_ids_ref[:ROWS], spec_indices
            )
        finally:
            owner.finish()

    # ------------------------------------------------------------ Startup

    def startup_capture(self, mono, input_ids, attn_metadata) -> None:
        if not self.active:
            return
        self._clean_step_armed = False
        self._clean_graph_ok = False
        self._release_graphs()
        self._reset_shadows()
        try:
            head = self.runner.verify_head
            if not self._capture_ready(head, ROWS):
                logger.info("Muse mono unified step graphs not recorded: guard refused")
                self._static_ok = False
                return
            self._static_ok = True
            try:
                with retain_eager_cache(True):
                    self._record_graphs(input_ids, head)
            except (MonoUnsupported, GateRefused):
                logger.info("muse_mono: unified step graph refused", exc_info=True)
                self._release_graphs()
                self._static_ok = False
        finally:
            reset_forward_context()
        self.builder.reset_cache_after_capture()

    def startup(self, mono, input_ids, attn_metadata) -> None:
        self.startup_capture(mono, input_ids, attn_metadata)

    def _release_graphs(self):
        for graph in (self.step_graph, self.step_graph_clean):
            if graph is not None:
                graph.release_graphs()
        self.step_graph = None
        self._step_graph_meta = None
        self.step_graph_clean = None
        self._clean_graph_meta = None
        self._clean_graph_ok = False
        self._clean_md = None
        self._clean_spec_md = None
        self._adv_plan = None
        self._static_ok = False

    # -------------------------------------------------------- live pointers

    def _live_pointers_ok(self, md, verifier, head, clean) -> bool:
        meta = self._step_graph_meta or {}
        cmeta = (self._clean_graph_meta if clean else meta) or {}
        if not meta or not cmeta:
            return self._reject_clean("meta")
        rings_now = ring_rt.mapped_host_rings(head)
        if (
            rings_now is None
            or rings_now.closed
            or int(rings_now.verify_ring) != int(meta.get("verify_ring", -1))
            or int(rings_now.draft_ring) != int(meta.get("draft_ring", -1))
        ):
            return self._reject_clean("rings")
        if not _same_ptr(head_input_ids(head), meta.get("input_ids_ptr", -1)):
            return self._reject_clean("input_ids_ptr")
        forward_vars = self.runner.forward_vars
        if clean:
            positions = forward_vars["positions"].gpu[:ROWS]
        else:
            ctx = get_forward_context().context
            positions = ctx.positions if ctx is not None else None
        next_ids = head.next_ids_buffer(verifier) if verifier is not None else None
        checks = (
            ("out_ptr", verifier.out if verifier is not None else None),
            ("spec_ptr", verifier.spec_status if verifier is not None else None),
            ("next_ptr", next_ids),
            ("launches_ptr", verifier.launches if verifier is not None else None),
            ("row_ids_ptr", head.row_ids),
            ("scratch_ptr", head.scratch),
            ("positions_ptr", positions),
            ("outputs_ptr", forward_vars.get("outputs")),
        )
        for key, tensor in checks:
            if not _same_ptr(tensor, cmeta.get(key, -1)):
                return self._reject_clean(f"ptr:{key}")
        if md is None:
            return self._reject_clean("md")
        for tensor, key in (
            (md.slot_mapping, "slot_mapping_ptr"),
            (md.block_tables, "block_tables_ptr"),
            (md.context_lens, "context_lens_ptr"),
        ):
            if not _same_ptr(tensor, meta.get(key, -1)):
                return self._reject_clean(f"md:{key}")
        swa = slot_mapping_swa(md)
        exp_swa = meta.get("slot_mapping_swa_ptr")
        if exp_swa is None:
            if swa is not None:
                return self._reject_clean("md:slot_mapping_swa")
        elif not _same_ptr(swa, exp_swa):
            return self._reject_clean("md:slot_mapping_swa_ptr")
        if not clean:
            return True
        if not _same_ptr(head.draft_tokens_buffer, cmeta.get("tk_drafts_ptr", -1)):
            return self._reject_clean("tk_drafts_ptr")
        if not _same_ptr(verifier.spec_status, cmeta.get("spec_status_ptr", -1)):
            return self._reject_clean("spec_status_ptr")
        if not _same_ptr(next_ids, cmeta.get("next_ids_ptr", -1)):
            return self._reject_clean("next_ids_ptr")
        for key, name, holder in (
            ("kv_indptr_ptr", "kv_indptr", forward_vars["kv_indptr"]),
            (
                "draft_ring_slots_ptr",
                "draft_ring_slots",
                forward_vars["draft_ring_slots"],
            ),
            (
                "draft_ring_starts_ptr",
                "draft_ring_starts",
                forward_vars["draft_ring_starts"],
            ),
        ):
            if not _same_ptr(holder.gpu, cmeta.get(key, -1)):
                return self._reject_clean(f"ptr:{name}")
        if not _same_ptr(
            self._draft_alloc_pages, cmeta.get("draft_alloc_pages_ptr", -1)
        ):
            return self._reject_clean("ptr:draft_alloc_pages")
        smap = self.builder.hybrid_swa_state.swa_map
        if not _same_ptr(smap, cmeta.get("smap_ptr", -1)):
            return self._reject_clean("ptr:smap")
        return True

    # ------------------------------------------------------------- prepare_step

    def prepare_step(self, batch, forward_mode):
        if not self.active:
            self._disarm_clean()
            return None
        if not self._clean_eligible(batch, forward_mode):
            self._disarm_clean()
            self._invalidate_step_shadow()
            return None
        self._apply_clean_prepare(batch, forward_mode)
        self._clean_step_armed = True
        return self._prepared_tuple(batch)

    def _prepared_tuple(self, batch):
        forward_vars = self.runner.forward_vars
        all_greedy, needs_noise = greedy_flags(batch)
        top_ks = top_ps = None
        if bool((batch.top_ks > 0).any()):
            top_ks = int(batch.top_ks[0])
        if bool((batch.top_ps < 1.0).any()):
            top_ps = float(np.float32(batch.top_ps[0]))
        return (
            forward_vars["input_ids"].gpu[:ROWS],
            forward_vars["temperatures"].gpu[:1],
            top_ks,
            top_ps,
            bool(all_greedy),
            bool(needs_noise),
        )

    def _apply_clean_prepare(self, batch, forward_mode):
        runner = self.runner
        token_processor = runner.tokenID_processor
        forward_vars = runner.forward_vars
        locs = token_processor.get_token_locations(batch, row_offset=0)
        token_processor.apply_carryover_status(batch, locs, defer_spec_status=True)
        runner.spec_status_deferred = True
        ctx = Context(
            positions=forward_vars["positions"].gpu[:ROWS],
            is_prefill=False,
            is_dummy_run=False,
            scheduled_bs=1,
            scheduled_tokens=ROWS,
            running_bs=1,
            running_tokens=ROWS,
            running_tokens_are_unified=True,
            forward_mode=forward_mode,
            scheduled_tokens_gpu=forward_vars["batch_info"].gpu[1:2],
        )
        set_forward_context(
            attn_metadata=self._clean_md,
            atom_config=runner.config,
            context=ctx,
            running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
            spec_decode_metadata=self._clean_spec_md,
            ubatch_slices=forward_mode.ubatch_slices,
            ub_tokens_across_dp=forward_mode.sync.ub_tokens_across_dp,
        )

    # --------------------------------------------------------------- drafts

    def _draft_head_fallback(self, flat, hidden, selector, inner, anchor_ids):
        b, n_pred = 1, ROWS - 1
        top_k = selector.top_k
        if (
            top_k == muse_draft_topk.TOP_K
            and flat.is_cuda
            and muse_draft_topk.plain_tp_head(inner.lm_head)
        ):
            raw_vals, cand_ids = muse_draft_topk.sharded_topk(
                inner.lm_head, flat, top_k
            )
            raw_vals = raw_vals.view(b, n_pred, top_k)
            cand_ids = cand_ids.view(b, n_pred, top_k)
        else:
            raw = inner.lm_head(flat).view(b, n_pred, -1)
            raw_vals, cand_ids = raw.topk(top_k, dim=-1)
        unary_vals = inner._transform_logits(raw_vals)
        return selector.greedy_path_fused(cand_ids, unary_vals, hidden, anchor_ids)

    def _launch_draft_head(self, draft_out, anchor_ids, inner, head, *, capture):
        hidden = draft_out.view(1, ROWS, -1)[:, 1:].contiguous()
        flat = hidden.reshape(-1, hidden.shape[-1])
        selector = inner.candidate_selector
        if self._draft_head_fused:
            drafts = head.run_topk16_walk(
                flat,
                anchor_ids,
                selector,
                inner._output_multiplier,
                inner._logit_softcap,
            )
            if drafts is None:
                if capture:
                    raise RuntimeError("fused draft head unavailable during capture")
                return self._draft_head_fallback(
                    flat, hidden, selector, inner, anchor_ids
                )
            return drafts
        return self._draft_head_fallback(flat, hidden, selector, inner, anchor_ids)

    def _warm_draft_head(self, draft_out, anchor_ids, inner, head):
        hidden = draft_out.view(1, ROWS, -1)[:, 1:].contiguous()
        flat = hidden.reshape(-1, hidden.shape[-1])
        selector = inner.candidate_selector
        drafts = head.run_topk16_walk(
            flat,
            anchor_ids,
            selector,
            inner._output_multiplier,
            inner._logit_softcap,
        )
        if drafts is not None:
            self._draft_head_fused = True
            return drafts
        self._draft_head_fused = False
        return self._draft_head_fallback(flat, hidden, selector, inner, anchor_ids)

    # --------------------------------------------------------------- step_override

    def _prepare_base_step(self, batch) -> bool:
        forward_vars = self.runner.forward_vars
        bts = batch.block_tables
        if not bts or len(bts) != 1:
            return False
        pages = len(bts[0])
        cols = int(forward_vars["block_tables"].gpu.shape[1])
        if pages <= 0 or pages > cols:
            return False
        self._draft_alloc_pages.fill_(pages)
        positions = get_forward_context().context.positions
        if not self._stage_draft_context(positions):
            return False
        return self._draft_parts()[0].take_graph_step()

    def _complete_served(self, batch, output_stream):
        head = self.runner.verify_head
        verifier = (self._step_graph_meta or {})["verifier"]
        verified = head.bookkeeping_verify_pub(verifier)
        served = _ServedMuseStep(self, verified, output_stream, batch)
        req_ids = batch.req_ids
        self._last_served_req_id = req_ids[0] if len(req_ids) == 1 else None
        return served

    def step_override(self, input_ids, running_bs: int, batch):
        clean_armed = self._clean_step_armed
        self._clean_step_armed = False
        if clean_armed:
            self.step_graph_clean.replay(key=CLEAN_GRAPH_KEY)
            output_stream = torch.cuda.current_stream()
            return self._complete_served(batch, output_stream)
        if not self.active or batch is None:
            return None
        if not self._base_eligible(input_ids, running_bs, batch):
            self._last_served_req_id = None
            return None
        if not self._prepare_base_step(batch):
            return None
        self.step_graph.replay(key=STEP_GRAPH_KEY)
        output_stream = torch.cuda.current_stream()
        served = self._complete_served(batch, output_stream)
        self._sync_base_shadows(batch)
        return served

    # --------------------------------------------------------------- drafts

    def draft_token_view(self):
        head = self.runner.verify_head
        tk = head.draft_tokens_buffer
        if tk is None:
            raise RuntimeError("verify head has no static draft-token buffer")
        mtp_k = int(self.drafter.mtp_k)
        view = tk[:1, :mtp_k]
        rings = ring_rt.mapped_host_rings(head)
        if rings is None:
            return view
        seq = head.mapped_draft_seq(view)
        if seq is None or int(seq) <= 0:
            return view
        views = ring_rt.ring_host_views(rings, self._ring_cache)
        draft_host = ring_rt.ring_draft_slot(views, int(seq))
        wait = ring_rt.DraftHostWait(rings, int(seq), view)
        attach_host_mirror(view, draft_host, wait)
        return view

    def served_draft_ids(self, batch, bs: int):
        token_processor = self.runner.tokenID_processor
        return token_processor.prepare_draft_ids(batch, self.draft_token_view())
