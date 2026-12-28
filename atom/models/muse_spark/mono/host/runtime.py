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
  ring mirrors and whose ``served_draft_ids(bs)`` stages the draft ids the
  graph's fused draft head wrote;
* ``settle_outputs`` raises a recorded mapped-ring timeout before any token
  ids are handed out.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from aiter.dist.parallel_state import get_tp_group

from atom.distributed.group_agreement import group_agree
from atom.model_engine.output_transfer import attach_host_mirror
from atom.model_ops.attentions.backends import AttentionMetadataBuilder
from atom.models.muse_spark import draft_topk
from atom.models.muse_spark.dflash2 import MuseSparkDFlash2
from atom.models.muse_spark.mono._dispatch import MonoDecodeModel
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.models.muse_spark.mono.draft.dispatch import MonoDraftModel
from atom.models.muse_spark.mono.draft.runner import MuseDraftRunner
from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead
from atom.models.muse_spark.mono.v2.runner import MuseV2Runner
from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported
from atom.spec_decode.drafter import aux_blocks
from atom.utils.forward_context import (
    Context,
    get_forward_context,
    reset_forward_context,
    set_forward_context,
)
from atom.utils.region_graph import retain_eager_cache

from . import rings as ring_rt
from .capture import ADV_PLAN_VARS, StepGraphRecorder
from .shadows import (
    ShadowGuard,
    greedy_flags,
    head_input_ids,
    reads_dense_decode_metadata,
    rows_step_ok,
    v2_decode_skips_kv_indices,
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
    ``served_draft_ids(bs)`` stages the next step's draft ids the replayed
    graph's fused draft head wrote (through ``tokenIDProcessor.prepare_draft_ids``,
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
            wait = ring_rt.VerifyHostWait(
                rings, self.seq, self.runtime.note_ring_failure
            )
            attach_host_mirror(tokens, sampled_host, wait)
            attach_host_mirror(spec, spec_host, wait)
        return tokens, spec

    def served_draft_ids(self, bs: int):
        return self.runtime.served_draft_ids(self.batch, bs)


class MuseHostRuntime:
    """Host-side runtime for a Muse mono decode deployment: it composes the
    shadow guard (clean-step eligibility and shadows), the step-graph recorder
    (unified base/clean graphs, plans and captured metadata) and the
    mapped-ring served handle."""

    def __init__(self, runner, target_model):
        self.runner = runner
        self.target_model = target_model
        self.drafter = runner.drafter
        self.builder = runner.attn_metadata_builder
        self.device = runner.device
        self._ring_cache = {}
        self._ring_failure = None
        self.draft_head_fused = False
        self.draft_alloc_pages = None
        self.active = self._probe_deployment()
        self.shadows = ShadowGuard(runner, self.builder, self.drafter)
        self.recorder = StepGraphRecorder(self)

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
        self.draft_alloc_pages = torch.zeros(1, dtype=torch.int32, device=dev)
        return True

    # ------------------------------------------------------- draft helpers

    def find_draft_parts(self):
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

    def draft_parts(self):
        parts = self.find_draft_parts()
        if parts is None:
            raise RuntimeError("draft model is not the Muse mono block draft")
        return parts

    def take_draft_handoff(self) -> bool:
        return bool(self.draft_parts()[0].take_graph_step())

    def stage_draft_context(self, positions) -> bool:
        """Stage this step's target context rows into the draft kernel's fixed
        buffers through the draft wrapper (direct pointers, no copy)."""
        dmodel, _inner, _draft_runner = self.draft_parts()
        taps = aux_blocks(self.drafter)
        if len(taps) != draft_abi.NTAP:
            return False
        taps_sliced = [b[:ROWS] for b in taps]
        slot_mapping = self.runner.forward_vars["draft_ring_slots"].gpu[:ROWS]
        dmodel.write_context_kv(taps_sliced, positions, slot_mapping)
        return True

    # ------------------------------------------------------- capture glue

    def mono_runner(self):
        lazy = self.target_model._mono
        return lazy.runner if lazy is not None and lazy.enabled else None

    def agree_clean_graph(self, local_ok: bool) -> bool:
        """Agree one clean-graph verdict across the TP group; ``group_agree``'s
        own ``RuntimeError`` propagates (never a quiet one-rank drop)."""
        tp_group = get_tp_group()
        group = tp_group.cpu_group if int(tp_group.world_size) > 1 else None
        return bool(group_agree(local_ok, group))

    # ------------------------------------------------------------ Startup

    def _capture_ready(self, head, max_q_len: int) -> bool:
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        config = runner.config
        dspark_cfg = config.dspark
        if (
            int(max_q_len) != ROWS
            or runner.enforce_eager
            or runner.graphs_off
            or runner.use_mrope
            or runner.sp_mega_moe is not None
            or 1 not in runner.capture_sizes
            or (
                dspark_cfg is not None
                and (dspark_cfg.confidence_schedule or dspark_cfg.ragged)
            )
        ):
            return False
        v2_runner = self.mono_runner()
        if (
            not isinstance(v2_runner, MuseV2Runner)
            or int(v2_runner.rows) != ROWS
            or not v2_runner.prepare(ROWS)
            or not isinstance(head, MuseV2VerifyHead)
        ):
            return False
        verifier = head.verifiers.of(ROWS) if head.verifiers is not None else None
        input_ids_ref = head_input_ids(head)
        forward_vars = runner.forward_vars
        if (
            not head.ids_agree
            or verifier is None
            or head.kernel_verify_pub is None
            or head.kernel_lm_head_verify_pub is None
            or not head.mapped_rings_enabled
            or ring_rt.mapped_host_rings(head) is None
            or input_ids_ref is None
            or int(input_ids_ref.data_ptr())
            != int(forward_vars["input_ids"].gpu.data_ptr())
            or not head.fused_verify_pub_ready(ROWS, verifier, input_ids_ref)
        ):
            return False
        if (
            drafter is None
            or not drafter.is_block_drafter
            or drafter.lossless is not None
            or drafter.verify_scheduler is not None
            or drafter.context_kv_only
            or int(drafter.mtp_k) != ROWS - 1
            or int(drafter.draft_tokens_per_seq) != ROWS
        ):
            return False
        parts = self.find_draft_parts()
        if parts is None:
            return False
        _dmodel, inner, draft_runner = parts
        tap_src = draft_runner.tap_src_ptrs
        if (
            not draft_runner.fused_embed
            or len(tap_src) != draft_abi.NTAP
            or not all(tap_src)
            or draft_runner.context_pos_ptr == 0
            or draft_runner.context_slot_ptr == 0
            or draft_runner.context_pos_ptr
            != int(forward_vars["positions"].gpu.data_ptr())
            or draft_runner.context_slot_ptr
            != int(forward_vars["draft_ring_slots"].gpu.data_ptr())
        ):
            return False
        taps = aux_blocks(drafter)
        sel = inner.candidate_selector
        if (
            tuple(int(b.data_ptr()) for b in taps) != tap_src
            or sel.hidden_projection.bias is not None
            or sel.predecessor_codebook is None
            or sel.successor_codebook is None
        ):
            return False
        if builder is None:
            return False
        if int(builder.block_size) in (256, 1024) or int(builder.block_ratio) <= 0:
            return False
        owner = builder.state_owner
        window = owner.window if owner is not None else None
        if (
            owner is None
            or window is None
            or not owner.has_pool
            or owner.model_runner is not runner
            or int(window.ring_blocks) <= 0
            or int(window.ring_tokens) <= 0
            or type(builder).commit_speculative_state
            is not AttentionMetadataBuilder.commit_speculative_state
        ):
            return False
        attn_metadata, _ = runner.build_decode_capture_metadata(
            1, None, fallback_q_len=ROWS
        )
        if int(attn_metadata.max_seqlen_q) != ROWS:
            return False
        self.recorder.bind_capture_attn(attn_metadata)
        captured = self.recorder.captured_attn
        if captured is None:
            return False
        if reads_dense_decode_metadata(runner) and not v2_decode_skips_kv_indices(
            builder,
            captured.page_tables,
            1,
            ROWS,
            ROWS,
            last_route_was_mono=bool(self.target_model.last_route_was_mono),
        ):
            return False
        if any(name not in forward_vars for name in ADV_PLAN_VARS) or not isinstance(
            forward_vars.get("draft_block_tables"), torch.Tensor
        ):
            return False
        token_processor = runner.tokenID_processor
        pass_ = drafter.block
        return not (
            not token_processor.is_deferred_out
            or token_processor.is_pipeline_parallel
            or pass_ is None
            or not pass_.capture_epilogue
            or not pass_.is_captured(1)
            or "anchor_ids" not in pass_.inputs
            or "anchor_positions" not in pass_.inputs
        )

    def startup_capture(self, mono, input_ids, attn_metadata) -> None:
        if not self.active:
            return
        self.draft_head_fused = False
        self.shadows.reset()
        self.recorder.reset()
        try:
            head = self.runner.verify_head
            if self._capture_ready(head, ROWS):
                captured = self.recorder.captured_attn
                self.shadows.bind_attn(
                    captured.page_tables,
                    captured.page_tables_swa,
                    captured.slot_mapping_swa,
                )
                try:
                    with retain_eager_cache(True):
                        self.recorder.record_graphs(input_ids, head)
                except (MonoUnsupported, GateRefused):
                    logger.info("muse_mono: unified step graph refused", exc_info=True)
                    self.recorder.release()
            else:
                logger.info("Muse mono unified step graphs not recorded: guard refused")
        finally:
            reset_forward_context()
        if self.builder is not None:
            self.builder.reset_cache_after_capture()

    def startup(self, mono, input_ids, attn_metadata) -> None:
        self.startup_capture(mono, input_ids, attn_metadata)

    # ------------------------------------------------------------- prepare

    def prepare_step(self, batch, forward_mode):
        if not self.active:
            self.recorder.clean_step_armed = False
            return None
        if not self._clean_eligible(batch, forward_mode):
            self.recorder.clean_step_armed = False
            self.shadows.invalidate_step_shadow()
            return None
        self._apply_clean_prepare(batch, forward_mode)
        self.recorder.clean_step_armed = True
        return self._prepared_tuple(batch)

    def _clean_eligible(self, batch, forward_mode) -> bool:
        shadows = self.shadows
        recorder = self.recorder
        runner = self.runner
        if not recorder.clean_ready():
            return shadows.reject_clean("verdict:clean_graph")
        if runner.enforce_eager or runner.graphs_off:
            return shadows.reject_clean("verdict:enforce_eager")
        if forward_mode is None:
            return shadows.reject_clean("verdict:forward_mode")
        if batch is None:
            return shadows.reject_clean("verdict:batch_none")
        if not rows_step_ok(
            forward_mode.running_bs,
            forward_mode.running_tokens,
            forward_mode.max_seqlen_q,
            is_prefill=bool(forward_mode.is_prefill),
            is_dummy=bool(batch.is_dummy_run),
            scheduled_bs=forward_mode.scheduled_bs,
            scheduled_tokens=forward_mode.scheduled_tokens,
        ):
            return shadows.reject_clean("verdict:decode_shape")
        if (
            not forward_mode.use_cudagraph
            or forward_mode.decode_ubatch_slices is not None
            or forward_mode.pcp_groups is not None
        ):
            return shadows.reject_clean("verdict:forward_mode_shape")
        if not shadows.batch_rows_ok(batch):
            return shadows.reject_clean("verdict:batch_rows")
        req_ids = batch.req_ids
        if (
            len(req_ids) != 1
            or shadows.last_served_req_id is None
            or shadows.last_served_req_id != req_ids[0]
        ):
            return shadows.reject_clean("verdict:req_id")
        token_processor = runner.tokenID_processor
        if not token_processor.is_deferred_out:
            return shadows.reject_clean("verdict:is_deferred_out")
        if token_processor.is_pipeline_parallel:
            return shadows.reject_clean("verdict:is_pipeline_parallel")
        prev = token_processor.prev_batch
        if prev is None or len(prev.req_ids) != 1 or prev.req_ids[0] != req_ids[0]:
            return shadows.reject_clean("verdict:prev_batch")
        if not shadows.step_static_ok():
            return shadows.reject_clean("verdict:static")
        if self.builder.step_needs_eager(batch):
            return shadows.reject_clean("verdict:step_needs_eager")
        if (
            int(recorder.clean_md.max_seqlen_q) != ROWS
            or recorder.clean_md.ubatches is not None
            or int(recorder.clean_spec_md.num_spec_steps) != ROWS - 1
        ):
            return shadows.reject_clean("verdict:clean_metadata")
        head = runner.verify_head
        meta = recorder.step_graph_meta or {}
        verifier = meta.get("verifier")
        if (
            head is None
            or not isinstance(head, MuseV2VerifyHead)
            or verifier is None
            or head.verifiers.of(ROWS) is not verifier
        ):
            return shadows.reject_clean("verdict:verify_head")
        if not shadows.live_pointers_ok(
            recorder.clean_md,
            verifier,
            head,
            recorder.step_graph_meta,
            recorder.clean_graph_meta,
            clean=True,
            draft_alloc_pages=self.draft_alloc_pages,
        ):
            return False
        sig = recorder.adv_sig_now(verifier, head)
        if sig is None or sig != recorder.adv_plan.get("sig"):
            return shadows.reject_clean("verdict:adv_plan_sig")
        if not recorder.draft_outer_ok(verifier, head):
            return False
        if not self._draft_direct_ok():
            return False
        if not shadows.tables_clean(batch):
            return False
        if not shadows.swa_assign_clean(batch):
            return False
        return shadows.ring_step_clean(batch)

    def _base_eligible(self, input_ids, running_bs, batch) -> bool:
        if not self.active or not self.recorder.base_ready():
            return False
        meta = self.recorder.step_graph_meta
        runner = self.runner
        if runner.enforce_eager or runner.graphs_off:
            return False
        if int(running_bs) != 1 or input_ids is None or batch is None:
            return False
        fc = get_forward_context()
        context = fc.context
        md = fc.attn_metadata
        spec = fc.spec_decode_metadata
        if context is None or md is None or isinstance(md, dict) or spec is None:
            return False
        if not rows_step_ok(
            context.running_bs,
            context.running_tokens,
            md.max_seqlen_q,
            num_tokens=int(input_ids.numel()),
            is_prefill=bool(context.is_prefill),
            is_dummy=bool(context.is_dummy_run or batch.is_dummy_run),
            scheduled_bs=context.scheduled_bs,
            num_spec_steps=spec.num_spec_steps,
        ):
            return False
        if (
            context.is_draft
            or int(context.scheduled_bs) != 1
            or fc.ubatch_slices is not None
            or md.ubatches is not None
        ):
            return False
        fm = context.forward_mode
        if fm is None or not fm.use_cudagraph or fm.decode_ubatch_slices is not None:
            return False
        if not self.shadows.batch_rows_ok(batch):
            return False
        token_processor = runner.tokenID_processor
        if not token_processor.is_deferred_out:
            return False
        if not self.shadows.step_static_ok():
            return False
        head = runner.verify_head
        verifier = meta.get("verifier")
        if (
            verifier is None
            or head is None
            or not isinstance(head, MuseV2VerifyHead)
            or head.verifiers.of(ROWS) is not verifier
        ):
            return False
        if not self.shadows.live_pointers_ok(
            md,
            verifier,
            head,
            meta,
            meta,
            clean=False,
            draft_alloc_pages=self.draft_alloc_pages,
        ):
            return False
        if not self.recorder.draft_outer_ok(verifier, head):
            return False
        return self._draft_direct_ok()

    def _draft_direct_ok(self) -> bool:
        """Whether the draft kernel's baked direct tap/position/ring-slot
        pointers still match the live target buffers (the graph reads them)."""
        _dmodel, _inner, draft_runner = self.draft_parts()
        if not draft_runner.fused_embed:
            return self.shadows.reject_clean("drafter:fused_embed")
        if not draft_runner.graph_direct_baked:
            return self.shadows.reject_clean("drafter:graph_direct")
        tap_src = draft_runner.tap_src_ptrs
        if len(tap_src) != draft_abi.NTAP or not all(tap_src):
            return self.shadows.reject_clean("drafter:tap_src")
        taps = aux_blocks(self.drafter)
        if tuple(int(b.data_ptr()) for b in taps) != tap_src:
            return self.shadows.reject_clean("drafter:tap_ptr")
        forward_vars = self.runner.forward_vars
        if int(draft_runner.context_pos_ptr) != int(
            forward_vars["positions"].gpu.data_ptr()
        ):
            return self.shadows.reject_clean("drafter:ctx_pos_ptr")
        if int(draft_runner.context_slot_ptr) != int(
            forward_vars["draft_ring_slots"].gpu.data_ptr()
        ):
            return self.shadows.reject_clean("drafter:ctx_slot_ptr")
        return True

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
            attn_metadata=self.recorder.clean_md,
            atom_config=runner.config,
            context=ctx,
            running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
            spec_decode_metadata=self.recorder.clean_spec_md,
            ubatch_slices=forward_mode.ubatch_slices,
            ub_tokens_across_dp=forward_mode.sync.ub_tokens_across_dp,
        )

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

    # --------------------------------------------------------------- drafts

    def _draft_head_fallback(self, flat, hidden, selector, inner, anchor_ids):
        b, n_pred = 1, ROWS - 1
        top_k = selector.top_k
        if (
            top_k == draft_topk.TOP_K
            and flat.is_cuda
            and draft_topk.plain_tp_head(inner.lm_head)
        ):
            raw_vals, cand_ids = draft_topk.sharded_topk(inner.lm_head, flat, top_k)
            raw_vals = raw_vals.view(b, n_pred, top_k)
            cand_ids = cand_ids.view(b, n_pred, top_k)
        else:
            raw = inner.lm_head(flat).view(b, n_pred, -1)
            raw_vals, cand_ids = raw.topk(top_k, dim=-1)
        unary_vals = inner._transform_logits(raw_vals)
        return selector.greedy_path_fused(cand_ids, unary_vals, hidden, anchor_ids)

    def launch_draft_head(self, draft_out, anchor_ids, inner, head, *, capture):
        hidden = draft_out.view(1, ROWS, -1)[:, 1:].contiguous()
        flat = hidden.reshape(-1, hidden.shape[-1])
        selector = inner.candidate_selector
        if self.draft_head_fused:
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

    def warm_draft_head(self, draft_out, anchor_ids, inner, head):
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
            self.draft_head_fused = True
            return drafts
        self.draft_head_fused = False
        return self._draft_head_fallback(flat, hidden, selector, inner, anchor_ids)

    # ------------------------------------------------------- step_override

    def _prepare_base_step(self, batch) -> bool:
        forward_vars = self.runner.forward_vars
        bts = batch.block_tables
        if not bts or len(bts) != 1:
            return False
        pages = len(bts[0])
        cols = int(forward_vars["block_tables"].gpu.shape[1])
        if pages <= 0 or pages > cols:
            return False
        self.draft_alloc_pages.fill_(pages)
        positions = get_forward_context().context.positions
        if not self.stage_draft_context(positions):
            return False
        return self.take_draft_handoff()

    def _complete_served(self, batch, output_stream):
        head = self.runner.verify_head
        verifier = self.recorder.step_graph_meta["verifier"]
        verified = head.bookkeeping_verify_pub(verifier)
        return _ServedMuseStep(self, verified, output_stream, batch)

    def step_override(self, input_ids, running_bs: int, batch):
        if self.recorder.clean_step_armed:
            self.recorder.clean_step_armed = False
            self.recorder.replay_clean()
            output_stream = torch.cuda.current_stream()
            return self._complete_served(batch, output_stream)
        if not self.active or batch is None:
            return None
        if not self._base_eligible(input_ids, running_bs, batch):
            self.shadows.clear_served_req()
            return None
        if not self._prepare_base_step(batch):
            return None
        self.recorder.replay_base()
        output_stream = torch.cuda.current_stream()
        served = self._complete_served(batch, output_stream)
        self.shadows.sync_base_shadows(batch)
        return served

    # ------------------------------------------------------------- outputs

    def note_ring_failure(self, error: BaseException) -> None:
        """Record a mapped-ring wait timeout so ``settle_outputs`` raises it
        before any ids leave."""
        if self._ring_failure is None:
            self._ring_failure = error
            logger.warning("muse_mono: mapped host ring wait failed: %s", error)

    def settle_outputs(self, deferred: bool) -> None:
        """``StepOverrideModel``: ``ModelRunner.postprocess`` is about to hand
        token ids out (the previous forward's when ``deferred``); raise if a
        mapped-ring wait timed out so a timed-out step's ids never leave."""
        error = self._ring_failure
        if error is None:
            return
        self._ring_failure = None
        raise TimeoutError(
            f"{error} (handing out {'the previous' if deferred else 'this'} "
            "step's ids)"
        )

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
        wait = ring_rt.DraftHostWait(rings, int(seq), self.note_ring_failure)
        attach_host_mirror(view, draft_host, wait)
        return view

    def served_draft_ids(self, batch, bs: int):
        token_processor = self.runner.tokenID_processor
        return token_processor.prepare_draft_ids(batch, self.draft_token_view())
