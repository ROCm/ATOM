# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Graph capture plans and graph recording for the Muse mono runtime."""

from __future__ import annotations

import gc
import logging

import numpy as np
import torch
from aiter.dist.parallel_state import graph_capture

from atom.model_ops.attentions.backends import AttentionMetadataBuilder
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead
from atom.models.muse_spark.mono.v2.runner import MuseV2Runner
from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported
from atom.spec_decode.drafter import aux_blocks
from atom.utils.forward_context import set_forward_context
from atom.utils.gc_utils import gc_paused
from atom.utils.region_graph import ReqGraph

from . import rings as ring_rt
from . import triton_ops
from .shadows import (
    CLEAN_GRAPH_KEY,
    STEP_GRAPH_KEY,
    capture_attn,
    contig,
    head_input_ids,
    metadata_ptrs_match,
    ok_1d,
    ok_2d,
    ok_strided,
    v2_decode_skips_kv_indices,
)

logger = logging.getLogger("atom")


def _set_unified_step_context(context):
    context.is_prefill = False
    context.is_draft = False
    context.is_dummy_run = False
    context.scheduled_bs = 1
    context.running_bs = 1
    context.scheduled_tokens = ROWS
    context.running_tokens = ROWS
    context.running_tokens_are_unified = True


class StepGraphRecorder:
    """Unified step-graph capture, launch plans and recorded graphs.

    Owns the base and clean graphs, the draft metadata and step-advance launch
    plans, the persistent capture-metadata tensors (the expanded page tables
    and SWA slot map the clean graph rewrites) and the clean-step arming state.
    Runtime-owned buffers and callbacks are passed explicitly to the methods
    that need them."""

    def __init__(self, runner, target_model, builder, drafter, shadows):
        self.runner = runner
        self.target_model = target_model
        self.builder = builder
        self.drafter = drafter
        self.shadows = shadows
        self.device = runner.device
        self.step_graph = None
        self.step_graph_clean = None
        self.step_graph_meta = None
        self.clean_graph_meta = None
        self.captured_attn = None
        self.clean_md = None
        self.clean_spec_md = None
        self.adv_plan = None
        self.static_ok = False
        self.clean_step_armed = False
        self._clean_graph_ok = False
        self._adv_runners = {}
        self._adv_warm_refs = None
        self._draft_sig = None

    def reset(self) -> None:
        self.release()
        self.captured_attn = None
        self.clean_step_armed = False
        self._draft_sig = None

    def release(self) -> None:
        for graph in (self.step_graph, self.step_graph_clean):
            if graph is not None:
                graph.release_graphs()
        self.step_graph = None
        self.step_graph_clean = None
        self.step_graph_meta = None
        self.clean_graph_meta = None
        self.clean_md = None
        self.clean_spec_md = None
        self.adv_plan = None
        self.static_ok = False
        self._clean_graph_ok = False
        self._adv_runners = {}
        self._adv_warm_refs = None

    def has_step_graph(self) -> bool:
        g = self.step_graph
        ok = g is not None and g.has(STEP_GRAPH_KEY) and bool(self.step_graph_meta)
        return self.static_ok and ok

    def has_clean_graph(self) -> bool:
        g = self.step_graph_clean
        ok = (
            self._clean_graph_ok
            and g is not None
            and g.has(CLEAN_GRAPH_KEY)
            and self.clean_md is not None
            and self.clean_spec_md is not None
            and self.adv_plan is not None
        )
        return ok

    def arm_clean(self) -> None:
        self.clean_step_armed = True

    def disarm_clean(self) -> None:
        self.clean_step_armed = False

    def take_armed_clean(self) -> bool:
        if not self.clean_step_armed:
            return False
        self.clean_step_armed = False
        self.replay_clean()
        return True

    def replay_base(self) -> None:
        self.step_graph.replay(key=STEP_GRAPH_KEY)

    def replay_clean(self) -> None:
        self.step_graph_clean.replay(key=CLEAN_GRAPH_KEY)

    def verifier(self):
        return (self.step_graph_meta or {}).get("verifier")

    def clean_metadata(self):
        return self.clean_md, self.clean_spec_md

    def clean_meta_ok(self) -> bool:
        return (
            self.clean_md is not None
            and self.clean_spec_md is not None
            and int(self.clean_md.max_seqlen_q) == ROWS
            and self.clean_md.ubatches is None
            and int(self.clean_spec_md.num_spec_steps) == ROWS - 1
        )

    def live_pointers_ok(self, md, verifier, head, *, clean, draft_alloc_pages):
        meta = self.step_graph_meta or {}
        cmeta = (self.clean_graph_meta or {}) if clean else meta
        if md is None and clean:
            md = self.clean_md
        return self.shadows.live_pointers_ok(
            md,
            verifier,
            head,
            meta,
            cmeta,
            clean=clean,
            draft_alloc_pages=draft_alloc_pages,
        )

    def capture_ready(self, head, max_q_len: int, *, v2_runner, draft_parts) -> bool:
        """Whether the deployment and this rank's draft/head bindings can
        capture the unified step graphs; binds the capture metadata on success."""
        runner, builder, drafter = self.runner, self.builder, self.drafter
        dspark_cfg = runner.config.dspark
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
        if draft_parts is None:
            return False
        _dmodel, inner, draft_runner = draft_parts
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
        sel = inner.candidate_selector
        if (
            tuple(int(b.data_ptr()) for b in aux_blocks(drafter)) != tap_src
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
        self.captured_attn = capture_attn(attn_metadata)
        captured = self.captured_attn
        if captured is None or not v2_decode_skips_kv_indices(
            builder,
            captured.page_tables,
            1,
            ROWS,
            ROWS,
            last_route_was_mono=bool(self.target_model.last_route_was_mono),
        ):
            return False
        if any(
            name not in forward_vars for name in triton_ops.ADV_PLAN_VARS
        ) or not isinstance(forward_vars.get("draft_block_tables"), torch.Tensor):
            return False
        token_processor = runner.tokenID_processor
        pass_ = drafter.block
        if (
            not token_processor.is_deferred_out
            or pass_ is None
            or not pass_.capture_epilogue
            or not pass_.is_captured(1)
            or "anchor_ids" not in pass_.inputs
            or "anchor_positions" not in pass_.inputs
        ):
            return False
        self.shadows.bind_attn(
            captured.page_tables, captured.page_tables_swa, captured.slot_mapping_swa
        )
        return True

    # ------------------------------------------------------- draft plans

    def draft_plan(self, verifier, head, positions, *, draft_parts, draft_alloc_pages):
        """The draft block's metadata plan over the persistent step buffers, or
        None when the fixed capture layout is off."""
        drafter = self.drafter
        runner = self.runner
        if (
            verifier is None
            or head is None
            or draft_parts is None
            or draft_alloc_pages is None
        ):
            return None
        pass_ = drafter.block
        if pass_ is None or not pass_.capture_epilogue or not pass_.is_captured(1):
            return None
        dmodel, inner, draft_runner = draft_parts
        saved = dmodel.block_meta_buffers
        if saved is None:
            return None
        forward_vars = runner.forward_vars
        next_ids = head.next_ids_buffer(verifier)[:1]
        rows = verifier.spec_status[2]
        block_tables = forward_vars["draft_block_tables"][:1]
        alloc = draft_alloc_pages[:1]
        ctx_n = draft_runner.ctx_n_tensor()
        vocab_max = int(inner.vocab_size) - 1
        spec_status = verifier.spec_status
        rows_offset = 2 * int(spec_status.stride(0)) * int(spec_status.element_size())
        lookup = saved.get
        if not (
            ok_2d(block_tables, torch.int32)
            and ok_1d(next_ids, torch.int32, 1)
            and ok_1d(positions, torch.int64, 1)
            and (ok_1d(rows, torch.int32, 1) or ok_1d(rows, torch.int64, 1))
            and contig(ctx_n, torch.int32, 1)
            and int(ctx_n.numel()) == 1
            and vocab_max >= 0
            and int(next_ids.data_ptr())
            == int(head.next_ids_buffer(verifier).data_ptr())
            and int(rows.data_ptr()) == int(spec_status.data_ptr()) + rows_offset
            and int(positions.data_ptr())
            == int(forward_vars["positions"].gpu.data_ptr())
            and ok_1d(alloc, torch.int32, 1)
            and ok_1d(lookup("anchor_positions"), torch.int64, 1)
            and ok_1d(lookup("ids_out"), torch.int32, 1)
            and ok_strided(lookup("block_positions"), torch.int64, (1, ROWS), (ROWS, 1))
            and ok_strided(lookup("slots"), torch.int64, (1, ROWS), (ROWS, 1))
            and ok_1d(lookup("ctx_lens"), torch.int32, 1)
            and int(lookup("entry_tokens", 0)) > 0
            and int(lookup("pad_ctx_len", -1)) >= 0
        ):
            return None
        return {
            **saved,
            "next_ids": next_ids,
            "positions": positions,
            "rows": rows,
            "block_tables": block_tables,
            "alloc_dev": alloc,
            "ctx_n_tensor": ctx_n,
            "vocab_max": vocab_max,
            "block_tables_stride0": int(block_tables.stride(0)),
            "block_tables_cols": int(block_tables.shape[1]),
        }

    def draft_outer_sig(self, verifier, head, plan, *, draft_parts):
        """The fixed draft-step tensor signature the recorded draft launches
        bake, or None."""
        drafter = self.drafter
        if verifier is None or head is None or plan is None or draft_parts is None:
            return None
        pass_ = drafter.block
        if pass_ is None:
            return None
        forward_vars = self.runner.forward_vars
        s = triton_ops.tensor_sig
        return (
            pass_.name,
            s(plan["block_tables"]),
            s(plan["anchor_positions"]),
            s(plan["block_positions"]),
            s(plan["slots"]),
            s(plan["ctx_lens"]),
            s(plan["alloc_dev"]),
            s(plan["next_ids"]),
            s(forward_vars["positions"].gpu[:ROWS]),
            s(plan["rows"]),
            s(plan["ids_out"]),
            int(plan["entry_tokens"]),
            int(plan["pad_ctx_len"]),
        )

    def draft_outer_ok(self, verifier, head, *, draft_parts, draft_alloc_pages) -> bool:
        positions = self.runner.forward_vars["positions"].gpu[:ROWS]
        plan = self.draft_plan(
            verifier,
            head,
            positions,
            draft_parts=draft_parts,
            draft_alloc_pages=draft_alloc_pages,
        )
        sig = (
            self.draft_outer_sig(verifier, head, plan, draft_parts=draft_parts)
            if plan is not None
            else None
        )
        if sig is None or self._draft_sig is None or sig != self._draft_sig:
            return self.shadows.reject_clean("drafter:outer_sig")
        return True

    # ---------------------------------------------------- step-advance plan

    def make_adv_plan(self, verifier, head, *, draft_alloc_pages):
        return triton_ops.make_step_advance_plan(
            self.runner,
            self.builder,
            self.captured_attn,
            verifier,
            head,
            draft_alloc_pages,
        )

    def adv_sig_now(self, verifier, head, *, draft_alloc_pages):
        return triton_ops.step_advance_sig_now(
            self.runner,
            self.builder,
            self.captured_attn,
            verifier,
            head,
            draft_alloc_pages,
        )

    def adv_plan_ok(self, verifier, head, *, draft_alloc_pages) -> bool:
        sig = self.adv_sig_now(verifier, head, draft_alloc_pages=draft_alloc_pages)
        return (
            self.adv_plan is not None
            and sig is not None
            and sig == self.adv_plan.get("sig")
        )

    def warm_adv_plan(self, plan):
        compiled, refs = triton_ops.warm_step_advance(
            plan, self.device, self._adv_runners
        )
        if refs is not None:
            self._adv_warm_refs = refs
        return compiled

    # ------------------------------------------------------------ recording

    def _record_graph(self, key, capture_body, positions, meta_plan, adv_plan, head):
        head.clear_last_pub_seq()
        graph = ReqGraph()
        gc.collect()
        try:
            with gc_paused(), graph_capture():
                graph.record(
                    lambda: capture_body(positions, meta_plan, adv_plan), key=key
                )
        except BaseException:
            graph.release_graphs()
            raise
        finally:
            gc.collect()
        head.clear_last_pub_seq()
        return graph

    def _log_graph_recorded(self, head, label: str) -> None:
        if int(self.runner.rank) == 0:
            logger.info(
                "muse_mono: %s recorded (bs=1, q=%d), SC_PUB_SEQ=%d",
                label,
                ROWS,
                int(head.pub_seq),
            )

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
            self.clean_spec_md = drafter.calc_spec_decode_metadata(
                input_ids_ref[:ROWS], spec_indices
            )
        finally:
            owner.finish()

    def record_unified_graph(
        self,
        input_ids,
        head,
        *,
        v2_runner,
        draft_parts,
        draft_alloc_pages,
        stage_draft_context,
        launch_draft_head,
        warm_draft_head,
        take_draft_handoff,
        agree_clean_graph,
    ) -> None:
        runner, builder, drafter = self.runner, self.builder, self.drafter
        forward_vars = runner.forward_vars
        if v2_runner is None:
            raise RuntimeError("MuseV2Runner unavailable")
        verifier = head.verifiers.of(ROWS)
        input_ids_ref = head_input_ids(head)
        rings_now = ring_rt.mapped_host_rings(head)
        outputs = forward_vars["outputs"]
        if draft_parts is None:
            raise RuntimeError("draft model is not the Muse mono block draft")
        dmodel, inner, draft_runner = draft_parts
        draft_block_tables = forward_vars["draft_block_tables"][:1]
        draft_alloc_pages.fill_(1)
        runner.running_tokens_per_dp_rank.fill(ROWS)
        runner.prepare_capture_blank_targets()

        def _forward_step(positions, meta_plan, adv_plan, *, stage_context):
            runner.h2d_owner.check_sealed()
            if adv_plan is not None:
                triton_ops.launch_step_advance(adv_plan, self._adv_runners)
            out = v2_runner.forward(input_ids_ref[:ROWS], positions)
            dst = outputs[:ROWS]
            if ring_rt.output_copy_needed(out, dst):
                dst.copy_(out)
            if stage_context and not stage_draft_context(positions):
                raise RuntimeError("unified step graph: draft context staging failed")
            if not head.launch_lm_head_and_verify_pub(
                outputs[:ROWS],
                verifier,
                input_ids_ref,
                draft_arm=True,
                meta_plan=meta_plan,
            ):
                mp = meta_plan
                inner.build_block_metadata(
                    None,
                    mp["block_tables"],
                    mp["anchor_positions"],
                    mp["block_positions"],
                    mp["slots"],
                    mp["ctx_lens"],
                    mp["alloc_dev"],
                    1,
                    mp["entry_tokens"],
                    mp["pad_ctx_len"],
                    stage=(mp["next_ids"], mp["positions"], mp["rows"], mp["ids_out"]),
                    ctx_n_tensor=mp["ctx_n_tensor"],
                )
            return draft_runner.backbone(
                meta_plan["ids_out"],
                meta_plan["block_positions"].view(-1),
                meta_plan["slots"].view(-1),
                meta_plan["ctx_lens"],
                draft_block_tables,
            )

        def _capture_body(positions, meta_plan, adv_plan):
            draft_out = _forward_step(
                positions, meta_plan, adv_plan, stage_context=False
            )
            launch_draft_head(
                draft_out, meta_plan["ids_out"], inner, head, capture=True
            )

        def _build_metadata():
            attn_metadata, context = runner.build_decode_capture_metadata(
                1, None, fallback_q_len=ROWS
            )
            if int(attn_metadata.max_seqlen_q) != ROWS:
                raise RuntimeError("unified step graph: max_seqlen_q != ROWS")
            draft_alloc_pages.fill_(1)
            set_forward_context(
                attn_metadata=attn_metadata,
                atom_config=runner.config,
                context=context,
                running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
                ubatch_slices=None,
                in_hipgraph=True,
            )
            _set_unified_step_context(context)
            return attn_metadata, context

        def _plan_at(positions):
            return self.draft_plan(
                verifier,
                head,
                positions,
                draft_parts=draft_parts,
                draft_alloc_pages=draft_alloc_pages,
            )

        # ---- base graph: eager warmup of one complete step ----
        attn_metadata, context = _build_metadata()
        positions = context.positions
        meta_plan = _plan_at(positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph: block metadata plan unavailable")
        draft_out = _forward_step(positions, meta_plan, None, stage_context=True)
        verified = head.bookkeeping_verify_pub(verifier)
        builder.commit_speculative_state(attn_metadata, verified.spec_status[2])
        fused = warm_draft_head(draft_out, meta_plan["ids_out"], inner, head)
        dmodel.note_step_ran()
        if fused:
            head.packed_proj(inner.candidate_selector.hidden_projection.weight)
        base_md = attn_metadata

        # ---- capture: rebuild target metadata fresh ----
        attn_metadata, context = _build_metadata()
        positions = context.positions
        captured = self.captured_attn
        if captured is None:
            raise RuntimeError(
                "unified step graph capture: capture metadata unavailable"
            )
        capture_meta = {
            "verifier": verifier,
            "verify_ring": int(rings_now.verify_ring),
            "draft_ring": int(rings_now.draft_ring),
        }
        for key, t in (
            ("input_ids_ptr", input_ids_ref),
            ("out_ptr", verifier.out),
            ("spec_ptr", verifier.spec_status),
            ("launches_ptr", verifier.launches),
            ("row_ids_ptr", head.row_ids),
            ("scratch_ptr", head.scratch),
            ("next_ptr", head.next_ids_buffer(verifier)),
            ("positions_ptr", positions),
            ("outputs_ptr", outputs),
            ("slot_mapping_ptr", attn_metadata.slot_mapping),
            ("block_tables_ptr", attn_metadata.block_tables),
            ("context_lens_ptr", attn_metadata.context_lens),
            ("page_tables_ptr", captured.page_tables),
            ("page_tables_swa_ptr", captured.page_tables_swa),
            ("slot_mapping_swa_ptr", captured.slot_mapping_swa),
        ):
            capture_meta[key] = int(t.data_ptr())
        if not metadata_ptrs_match(attn_metadata, positions, capture_meta):
            raise RuntimeError("unified step graph capture: metadata pointers drift")
        meta_plan = _plan_at(positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph capture: meta plan unavailable")
        if not stage_draft_context(positions):
            raise RuntimeError(
                "unified step graph capture: draft context staging failed"
            )
        if not take_draft_handoff():
            raise RuntimeError("unified step graph capture: draft hand-off unavailable")
        self._draft_sig = self.draft_outer_sig(
            verifier, head, meta_plan, draft_parts=draft_parts
        )
        if self._draft_sig is None:
            raise RuntimeError(
                "unified step graph capture: draft signature unavailable"
            )
        self.step_graph = self._record_graph(
            STEP_GRAPH_KEY, _capture_body, positions, meta_plan, None, head
        )
        self.step_graph_meta = capture_meta
        self.static_ok = True
        self._log_graph_recorded(head, "unified step graph")
        if self.record_clean_graph(
            head,
            verifier,
            _capture_body,
            _build_metadata,
            draft_parts=draft_parts,
            draft_alloc_pages=draft_alloc_pages,
            stage_draft_context=stage_draft_context,
            take_draft_handoff=take_draft_handoff,
            agree_clean_graph=agree_clean_graph,
        ):
            self.clean_md = base_md
            self._build_clean_spec_metadata(drafter, input_ids_ref)
            self._clean_graph_ok = True

    def record_clean_graph(
        self,
        head,
        verifier,
        capture_body,
        build_metadata,
        *,
        draft_parts,
        draft_alloc_pages,
        stage_draft_context,
        take_draft_handoff,
        agree_clean_graph,
    ) -> bool:
        """Record the clean-step graph (device step advance + target/draft
        step), then agree the outcome across the TP group.

        ``(MonoUnsupported, GateRefused)`` is an agreed refusal: every rank
        drops the clean graph and keeps the base graph. Any other failure is
        agreed across the TP ranks and re-raised on every rank, so a real bug
        never silently degrades to the base graph."""

        def _capture():
            head.clear_last_pub_seq()
            attn_metadata, context = build_metadata()
            positions = context.positions
            if not metadata_ptrs_match(
                attn_metadata, positions, self.step_graph_meta or {}
            ):
                raise RuntimeError(
                    "clean graph capture: rebuilt metadata pointers drift"
                )
            meta_plan = self.draft_plan(
                verifier,
                head,
                positions,
                draft_parts=draft_parts,
                draft_alloc_pages=draft_alloc_pages,
            )
            if meta_plan is None:
                return None, "muse_mono: clean step graph skipped: meta plan"
            clean_plan = self.make_adv_plan(
                verifier, head, draft_alloc_pages=draft_alloc_pages
            )
            if clean_plan is None:
                return None, "muse_mono: clean step graph skipped: adv plan"
            if self.warm_adv_plan(clean_plan) is None:
                return None, "muse_mono: clean step graph skipped: warm compile"
            clean_sig = self.draft_outer_sig(
                verifier, head, meta_plan, draft_parts=draft_parts
            )
            if clean_sig is None or clean_sig != self._draft_sig:
                raise RuntimeError("clean graph capture: draft signature drift")
            if not stage_draft_context(positions):
                raise RuntimeError("clean graph capture: draft context staging failed")
            if not take_draft_handoff():
                raise RuntimeError("clean graph capture: draft hand-off unavailable")
            cmeta = dict(self.step_graph_meta or {})
            fv = self.runner.forward_vars
            cmeta.update(
                {
                    "tk_drafts_ptr": int(head.draft_tokens_buffer.data_ptr()),
                    "spec_status_ptr": int(verifier.spec_status.data_ptr()),
                    "next_ids_ptr": int(head.next_ids_buffer(verifier).data_ptr()),
                    "kv_indptr_ptr": int(fv["kv_indptr"].gpu.data_ptr()),
                    "draft_ring_slots_ptr": int(fv["draft_ring_slots"].gpu.data_ptr()),
                    "draft_ring_starts_ptr": int(
                        fv["draft_ring_starts"].gpu.data_ptr()
                    ),
                    "draft_alloc_pages_ptr": int(draft_alloc_pages.data_ptr()),
                }
            )
            clean_graph = self._record_graph(
                CLEAN_GRAPH_KEY, capture_body, positions, meta_plan, clean_plan, head
            )
            return (clean_graph, cmeta, clean_plan), ""

        recorded = None
        reason = ""
        try:
            recorded, reason = _capture()
        except (MonoUnsupported, GateRefused) as why:
            reason = f"muse_mono: clean step graph refused: {why}"
        except Exception:
            # A real failure: both collectives agree it across the TP group
            # (the second tells peers this rank failed) before re-raising.
            agree_clean_graph(False)
            agree_clean_graph(False)
            raise
        ok = recorded is not None
        all_ok = agree_clean_graph(ok)
        no_failure = agree_clean_graph(True)
        if not no_failure:
            # A peer rank failed for real and agreed False in its handler.
            if recorded is not None:
                recorded[0].release_graphs()
            raise RuntimeError(
                "muse_mono: clean step graph capture failed on another TP rank"
            )
        if not all_ok or not ok:
            if recorded is not None:
                recorded[0].release_graphs()
            if reason:
                logger.info("%s", reason)
            return False
        clean_graph, cmeta, clean_plan = recorded
        self.step_graph_clean = clean_graph
        self.clean_graph_meta = cmeta
        self.adv_plan = clean_plan
        self._log_graph_recorded(head, "clean step graph")
        return True
