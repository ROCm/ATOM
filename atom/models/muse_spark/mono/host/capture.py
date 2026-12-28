# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Graph capture guard, plans and graph recording for the Muse mono runtime."""

from __future__ import annotations

import logging

import torch
import triton
from triton.errors import TritonError

from atom.distributed.pcp_utils import pcp_is_enabled
from atom.distributed.ulysses_sp import sp_is_enabled
from atom.model_ops.attentions.backends import AttentionMetadataBuilder
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead
from atom.models.muse_spark.mono.v2.runner import MuseV2Runner
from atom.spec_decode.drafter import aux_blocks
from atom.utils.forward_context import set_forward_context

from . import rings as ring_rt
from . import triton_ops
from .shadows import (
    CLEAN_GRAPH_KEY,
    STEP_GRAPH_KEY,
    head_input_ids,
    slot_mapping_swa,
    v2_decode_skips_kv_indices,
)

logger = logging.getLogger("atom")

_ADV_PLAN_VARS = (
    "input_ids",
    "positions",
    "context_lens",
    "slot_mapping",
    "kv_indptr",
    "block_tables",
    "draft_ring_slots",
    "draft_ring_starts",
)


def _contig(t, dtype, min_numel=1):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.is_contiguous()
        and int(t.numel()) >= min_numel
    )


def _ok_1d(t, dtype, min_n):
    return (
        isinstance(t, torch.Tensor)
        and t.dim() == 1
        and t.dtype == dtype
        and int(t.stride(0)) == 1
        and int(t.shape[0]) >= min_n
    )


def _ok_2d(t, dtype, min_rows=1, min_cols=1):
    return (
        isinstance(t, torch.Tensor)
        and t.dim() == 2
        and t.dtype == dtype
        and int(t.stride(1)) == 1
        and int(t.shape[0]) >= min_rows
        and int(t.shape[1]) >= min_cols
    )


def _ok_strided(t, dtype, shape, stride):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and tuple(int(x) for x in t.shape) == shape
        and (int(t.stride(0)), int(t.stride(1))) == stride
    )


def _metadata_ptrs_match(attn_metadata, positions, base_meta):
    swa = slot_mapping_swa(attn_metadata)
    exp_swa = base_meta.get("slot_mapping_swa_ptr")
    return (
        int(attn_metadata.slot_mapping.data_ptr())
        == int(base_meta.get("slot_mapping_ptr", -1))
        and int(attn_metadata.block_tables.data_ptr())
        == int(base_meta.get("block_tables_ptr", -1))
        and int(attn_metadata.context_lens.data_ptr())
        == int(base_meta.get("context_lens_ptr", -1))
        and int(positions.data_ptr()) == int(base_meta.get("positions_ptr", -1))
        and (swa is None) == (exp_swa is None)
        and (swa is None or int(swa.data_ptr()) == int(exp_swa))
    )


class CaptureMixin:
    """Graph capture guard, plan builders/warmers and graph recording."""

    def _capture_ready(self, head, max_q_len: int) -> bool:
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        config = runner.config
        parallel = config.parallel_config
        dspark_cfg = config.dspark
        if (
            int(max_q_len) != ROWS
            or runner.enforce_eager
            or runner.graphs_off
            or runner.use_mrope
            or runner.sp_mega_moe is not None
            or runner.is_tr_hybrid
            or runner.has_pending_pp_output
            or 1 not in runner.capture_sizes
            or int(config.compilation_config.level or 0) == 1
            or int(parallel.data_parallel_size) != 1
            or int(config.pipeline_parallel_size) != 1
            or pcp_is_enabled()
            or sp_is_enabled()
            or config.enable_tbo
            or config.enable_tbo_decode
            or config.kv_transfer_config
            or int(config.decode_context_parallel_size or 1) != 1
            or (
                dspark_cfg is not None
                and (dspark_cfg.confidence_schedule or dspark_cfg.ragged)
            )
        ):
            return False
        v2_runner = self._mono_runner()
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
        state = drafter.block_draft_state
        if (
            not state.has_draft_model
            or state.slots is None
            or state.positions is None
            or state.context_lens is None
            or state.is_dcp_sharded
            or int(state.entry_tokens) != int(runner.block_size)
            or not state.uses_window_state
        ):
            return False
        parts = self._find_draft_parts()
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
        swa = builder.hybrid_swa_state
        if (
            not swa.is_hybrid
            or swa.has_sparse
            or int(builder.block_size or 0) in (256, 1024)
            or int(builder.block_ratio or 0) <= 0
            or swa.page_tables is None
            or swa.page_tables_swa is None
            or swa.swa_map is None
        ):
            return False
        slots = (
            swa.swa_slots if swa.swa_slots is not None else builder.ensure_swa_slots()
        )
        owner = builder.state_owner
        window = owner.window if owner is not None else None
        if (
            slots is None
            or owner is None
            or window is None
            or not owner.has_pool
            or owner.model_runner is not runner
            or int(window.ring_blocks) <= 0
            or int(window.ring_tokens) <= 0
            or type(builder).commit_speculative_state
            is not AttentionMetadataBuilder.commit_speculative_state
            or (
                swa.dense_decode_metadata_read
                and not v2_decode_skips_kv_indices(
                    builder,
                    1,
                    ROWS,
                    ROWS,
                    last_route_was_mono=bool(self.target_model.last_route_was_mono),
                )
            )
        ):
            return False
        if any(name not in forward_vars for name in _ADV_PLAN_VARS) or not isinstance(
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

    def _build_draft_meta_plan(self, verifier, positions):
        """Frozen block-metadata launch plan over the persistent step buffers;
        the fused lm-head verify tail writes it when available."""
        drafter = self.drafter
        head = self.runner.verify_head
        _dmodel, inner, draft_runner = self._draft_parts()
        pass_ = drafter.block
        if pass_ is None or head is None:
            return None
        state = drafter.block_draft_state
        forward_vars = self.runner.forward_vars
        next_ids = head.next_ids_buffer(verifier)[:1]
        rows = verifier.spec_status[2]
        anchor_ids = pass_.buffer("anchor_ids", 1)
        anchor_positions = pass_.buffer("anchor_positions", 1)
        block_tables = forward_vars["draft_block_tables"][:1]
        alloc = self._draft_alloc_pages[:1]
        block_positions = state.positions[:1]
        slots = state.slots[:ROWS].view(1, ROWS)
        ctx_lens = state.context_lens[:1]
        ctx_n = draft_runner.ctx_n_tensor()
        entry_tokens = int(state.entry_tokens)
        pad_ctx_len = int(state.pad_context_len)
        vocab_max = int(inner.vocab_size) - 1
        spec_status = verifier.spec_status
        rows_offset = 2 * int(spec_status.stride(0)) * int(spec_status.element_size())
        if not (
            _ok_2d(block_tables, torch.int32)
            and _ok_strided(block_positions, torch.int64, (1, ROWS), (ROWS, 1))
            and _ok_strided(slots, torch.int64, (1, ROWS), (ROWS, 1))
            and _ok_1d(anchor_ids, torch.int32, 1)
            and _ok_1d(anchor_positions, torch.int64, 1)
            and _ok_1d(ctx_lens, torch.int32, 1)
            and _ok_1d(alloc, torch.int32, 1)
            and _ok_1d(next_ids, torch.int32, 1)
            and _ok_1d(positions, torch.int64, 1)
            and (_ok_1d(rows, torch.int32, 1) or _ok_1d(rows, torch.int64, 1))
            and _contig(ctx_n, torch.int32, 1)
            and int(ctx_n.numel()) == 1
            and entry_tokens > 0
            and vocab_max >= 0
            and int(next_ids.data_ptr())
            == int(head.next_ids_buffer(verifier).data_ptr())
            and int(rows.data_ptr()) == int(spec_status.data_ptr()) + rows_offset
            and int(positions.data_ptr())
            == int(forward_vars["positions"].gpu.data_ptr())
        ):
            return None
        return {
            "running_bs": 1,
            "T": ROWS,
            "anchor_positions": anchor_positions,
            "block_tables": block_tables,
            "block_tables_stride0": int(block_tables.stride(0)),
            "block_tables_cols": int(block_tables.shape[1]),
            "alloc_dev": alloc,
            "next_ids": next_ids,
            "positions": positions,
            "rows": rows,
            "ids_out": anchor_ids,
            "block_positions": block_positions,
            "slots": slots,
            "ctx_lens": ctx_lens,
            "ctx_n_tensor": ctx_n,
            "write_ctx_n": 1,
            "scheduled_bs": 1,
            "entry_tokens": entry_tokens,
            "pad_ctx_len": pad_ctx_len,
            "vocab_max": vocab_max,
        }

    @staticmethod
    def _launch_block_meta(plan) -> bool:
        if plan is None:
            return False
        triton_ops._muse_block_meta_kernel[(plan["running_bs"],)](
            plan["anchor_positions"],
            plan["block_tables"],
            plan["block_tables_stride0"],
            plan["block_tables_cols"],
            plan["alloc_dev"],
            plan["next_ids"],
            plan["positions"],
            plan["rows"],
            plan["ids_out"],
            plan["block_positions"],
            plan["slots"],
            plan["ctx_lens"],
            plan["ctx_n_tensor"],
            plan["write_ctx_n"],
            plan["scheduled_bs"],
            plan["entry_tokens"],
            plan["pad_ctx_len"],
            plan["vocab_max"],
            T=plan["T"],
            TP=triton.next_power_of_2(plan["T"]),
            num_warps=triton_ops.SCALAR_KERNEL_NUM_WARPS,
        )
        return True

    # ---------------------------------------------------- step-advance plan

    def _adv_scalars(self):
        runner = self.runner
        builder = self.builder
        forward_vars = runner.forward_vars
        window = builder.state_owner.window
        blocks = forward_vars["block_tables"].gpu
        ring_starts = forward_vars["draft_ring_starts"].gpu
        return (
            int(blocks.stride(0)),
            int(blocks.shape[1]),
            int(ring_starts.stride(0)),
            int(runner.block_size),
            int(builder.block_size),
            int(runner.block_size),
            int(window.ring_blocks),
            int(window.ring_tokens),
        )

    def _adv_tensors(self, verifier, head):
        state = self.builder.hybrid_swa_state
        forward_vars = self.runner.forward_vars
        return (
            verifier.spec_status,
            head.next_ids_buffer(verifier),
            head.draft_tokens_buffer,
            forward_vars["input_ids"].gpu,
            forward_vars["positions"].gpu,
            forward_vars["context_lens"].gpu,
            forward_vars["slot_mapping"].gpu,
            forward_vars["kv_indptr"].gpu,
            state.swa_slots,
            forward_vars["draft_ring_slots"].gpu,
            forward_vars["block_tables"].gpu,
            state.swa_map,
            self._draft_alloc_pages[:1],
            forward_vars["draft_ring_starts"].gpu,
        )

    def _make_adv_plan(self, verifier, head):
        """Frozen step-advance launch plan, or None when a static
        buffer/layout/scalar is off."""
        if verifier is None or head is None:
            return None
        runner = self.runner
        forward_vars = runner.forward_vars
        owner = self.builder.state_owner
        window = owner.window if owner is not None else None
        state = self.builder.hybrid_swa_state
        if window is None or state.swa_map is None or state.swa_slots is None:
            return None
        if any(name not in forward_vars for name in _ADV_PLAN_VARS):
            return None
        spec = verifier.spec_status
        next_ids = head.next_ids_buffer(verifier)
        tk = head.draft_tokens_buffer
        if not (
            _contig(spec, torch.int32, 3)
            and _contig(next_ids, torch.int32, 1)
            and _contig(tk, torch.int64, ROWS - 1)
            and _ok_1d(forward_vars["input_ids"].gpu, torch.int32, ROWS)
            and _ok_1d(forward_vars["positions"].gpu, torch.int64, ROWS)
            and _ok_1d(forward_vars["context_lens"].gpu, torch.int32, 1)
            and _ok_1d(forward_vars["slot_mapping"].gpu, torch.int64, ROWS)
            and _ok_1d(forward_vars["kv_indptr"].gpu, torch.int32, 2)
            and _ok_1d(state.swa_slots, torch.int64, ROWS)
            and _ok_1d(forward_vars["draft_ring_slots"].gpu, torch.int64, ROWS)
            and _ok_2d(forward_vars["block_tables"].gpu, torch.int32)
            and _ok_1d(state.swa_map, torch.int32, 1)
            and _ok_1d(self._draft_alloc_pages, torch.int32, 1)
            and _ok_2d(forward_vars["draft_ring_starts"].gpu, torch.int32, 1, 2)
        ):
            return None
        scalars = self._adv_scalars()
        if min(scalars) <= 0:
            return None
        args = self._adv_tensors(verifier, head) + scalars
        sig = tuple(self._sig_of(t) for t in args[:14]) + tuple(scalars)
        return {
            "kernel": triton_ops._muse_device_step_advance_kernel,
            "grid": (1, 1, 1),
            "args": args,
            "kwargs": {"T": ROWS, "num_warps": triton_ops.SCALAR_KERNEL_NUM_WARPS},
            "sig": sig,
        }

    def _adv_sig_now(self, verifier, head):
        if verifier is None or head is None:
            return None
        owner = self.builder.state_owner
        if owner is None or owner.window is None:
            return None
        tensors = self._adv_tensors(verifier, head)
        if any(t is None for t in tensors):
            return None
        scalars = self._adv_scalars()
        return tuple(self._sig_of(t) for t in tensors) + tuple(scalars)

    @staticmethod
    def _adv_compile_key(plan):
        kwargs = plan["kwargs"]
        static = (kwargs.get("T"), kwargs.get("num_warps"))
        dtypes = tuple(
            a.dtype if isinstance(a, torch.Tensor) else None for a in plan["args"]
        )
        return (id(plan["kernel"]), (1, 1, 1), static, dtypes)

    def _warm_adv_plan(self, plan):
        """Compile the step-advance kernel on safe scratch buffers before graph
        capture (never a JIT compile inside a capture)."""
        if plan is None:
            return None
        key = self._adv_compile_key(plan)
        runners = self._adv_runners
        if key in runners:
            return runners[key]
        try:
            dev = self.device

            def _z(n, dtype):
                return torch.zeros(n, dtype=dtype, device=dev)

            scalars_list = [int(a) for a in plan["args"][14:]]
            real_bt_cols = scalars_list[1] if len(scalars_list) > 1 else 2
            scratch_bt_cols = max(2, real_bt_cols, 16)
            if scalars_list:
                scalars_list[0] = scratch_bt_cols
            if len(scalars_list) > 1:
                scalars_list[1] = scratch_bt_cols
            scratch_args = (
                _z(3, torch.int32),
                _z(1, torch.int32),
                _z(ROWS - 1, torch.int64),
                _z(ROWS, torch.int32),
                _z(ROWS, torch.int64),
                _z(1, torch.int32),
                _z(ROWS, torch.int64),
                _z(2, torch.int32),
                _z(ROWS, torch.int64),
                _z(ROWS, torch.int64),
                torch.zeros((1, scratch_bt_cols), dtype=torch.int32, device=dev),
                _z(1, torch.int32),
                _z(1, torch.int32),
                torch.zeros((1, 2), dtype=torch.int32, device=dev),
            ) + tuple(scalars_list)
            # Keep scratch alive until the raw-stream warm launch retires.
            self._adv_warm_refs = scratch_args
            grid = tuple(int(x) for x in plan["grid"])
            compiled = plan["kernel"][grid](*scratch_args, **plan["kwargs"])
            if compiled is not None:
                if len(runners) >= 8:
                    runners.clear()
                runners[key] = compiled
                return compiled
        except (RuntimeError, TritonError):
            logger.exception("muse_mono: device_step_advance warm compile failed")
        return None

    def _launch_adv_plan(self, plan) -> bool:
        if plan is None:
            return False
        key = self._adv_compile_key(plan)
        grid = tuple(int(x) for x in plan["grid"])
        compiled = self._adv_runners.get(key)
        if compiled is not None:
            compiled[grid](*plan["args"])
            return True
        compiled = plan["kernel"][grid](*plan["args"], **plan["kwargs"])
        if compiled is not None:
            self._adv_runners[key] = compiled
        return True

    def _record_graphs(self, input_ids, head) -> None:
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        forward_vars = runner.forward_vars
        v2_runner = self._mono_runner()
        if v2_runner is None:
            raise RuntimeError("MuseV2Runner unavailable")
        verifier = head.verifiers.of(ROWS)
        input_ids_ref = head_input_ids(head)
        rings_now = ring_rt.mapped_host_rings(head)
        outputs = forward_vars["outputs"]
        dmodel, inner, draft_runner = self._draft_parts()
        state = drafter.block_draft_state
        pass_ = drafter.block
        anchor_ids = pass_.buffer("anchor_ids", 1)
        block_positions = state.positions[:1]
        slots_flat = state.slots[:ROWS]
        ctx_lens = state.context_lens[:1]
        draft_block_tables = forward_vars["draft_block_tables"][:1]
        self._draft_alloc_pages.fill_(1)
        runner.running_tokens_per_dp_rank.fill(ROWS)
        runner.prepare_capture_blank_targets()

        def _forward_step(positions, meta_plan, adv_plan, *, stage_context):
            runner.h2d_owner.check_sealed()
            if adv_plan is not None and not self._launch_adv_plan(adv_plan):
                raise RuntimeError("step-advance launch failed in capture")
            out = v2_runner.forward(input_ids_ref[:ROWS], positions)
            dst = outputs[:ROWS]
            if ring_rt.output_copy_needed(out, dst):
                dst.copy_(out)
            if stage_context and not self._stage_draft_context(positions):
                raise RuntimeError("unified step graph: draft context staging failed")
            if not head.launch_lm_head_and_verify_pub(
                outputs[:ROWS],
                verifier,
                input_ids_ref,
                draft_arm=True,
                meta_plan=meta_plan,
            ):
                self._launch_block_meta(meta_plan)
            return draft_runner.backbone(
                anchor_ids,
                block_positions.view(-1),
                slots_flat,
                ctx_lens,
                draft_block_tables,
            )

        def _capture_body(positions, meta_plan, adv_plan):
            draft_out = _forward_step(
                positions, meta_plan, adv_plan, stage_context=False
            )
            self._launch_draft_head(draft_out, anchor_ids, inner, head, capture=True)

        def _build_metadata():
            attn_metadata, context = runner.build_decode_capture_metadata(
                1, ROWS, pass_max_q_len=False
            )
            if int(attn_metadata.max_seqlen_q or 0) != ROWS:
                raise RuntimeError("unified step graph: max_seqlen_q != ROWS")
            self._draft_alloc_pages.fill_(1)
            set_forward_context(
                attn_metadata=attn_metadata,
                atom_config=runner.config,
                context=context,
                running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
                ubatch_slices=None,
                in_hipgraph=True,
            )
            self._set_unified_step_context(context)
            return attn_metadata, context

        # ---- base graph: eager warmup of one complete step ----
        attn_metadata, context = _build_metadata()
        positions = context.positions
        meta_plan = self._build_draft_meta_plan(verifier, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph: block metadata plan unavailable")
        draft_out = _forward_step(positions, meta_plan, None, stage_context=True)
        verified = head.bookkeeping_verify_pub(verifier)
        builder.commit_speculative_state(attn_metadata, verified.spec_status[2])
        self._warm_draft_head(draft_out, anchor_ids, inner, head)
        dmodel.note_step_ran()
        if self._draft_head_fused:
            head.packed_proj(inner.candidate_selector.hidden_projection.weight)
        base_md = attn_metadata

        # ---- capture: rebuild target metadata fresh ----
        attn_metadata, context = _build_metadata()
        positions = context.positions
        slot_swa = slot_mapping_swa(attn_metadata)
        capture_meta = {
            "verifier": verifier,
            "input_ids_ptr": int(input_ids_ref.data_ptr()),
            "verify_ring": int(rings_now.verify_ring),
            "draft_ring": int(rings_now.draft_ring),
            "out_ptr": int(verifier.out.data_ptr()),
            "spec_ptr": int(verifier.spec_status.data_ptr()),
            "next_ptr": int(head.next_ids_buffer(verifier).data_ptr()),
            "launches_ptr": int(verifier.launches.data_ptr()),
            "row_ids_ptr": int(head.row_ids.data_ptr()),
            "scratch_ptr": int(head.scratch.data_ptr()),
            "positions_ptr": int(positions.data_ptr()),
            "outputs_ptr": int(outputs.data_ptr()),
            "slot_mapping_ptr": int(attn_metadata.slot_mapping.data_ptr()),
            "block_tables_ptr": int(attn_metadata.block_tables.data_ptr()),
            "context_lens_ptr": int(attn_metadata.context_lens.data_ptr()),
            "slot_mapping_swa_ptr": (
                int(slot_swa.data_ptr()) if slot_swa is not None else None
            ),
        }
        meta_plan = self._build_draft_meta_plan(verifier, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph capture: meta plan unavailable")
        if not self._stage_draft_context(positions):
            raise RuntimeError(
                "unified step graph capture: draft context staging failed"
            )
        if not dmodel.take_graph_step():
            raise RuntimeError("unified step graph capture: draft hand-off unavailable")
        self._draft_sig = self._draft_outer_sig(verifier, head)
        if self._draft_sig is None:
            raise RuntimeError(
                "unified step graph capture: draft signature unavailable"
            )
        self.step_graph = self._record_graph(
            STEP_GRAPH_KEY, _capture_body, positions, meta_plan, None, head
        )
        self._step_graph_meta = capture_meta
        self._log_graph_recorded(head, "unified step graph")
        clean_ok, clean_reason = self._record_clean_graph(
            head, verifier, _capture_body, _build_metadata
        )
        if not clean_ok:
            logger.info("%s", clean_reason)
        if not self._agree_clean_graph_recorded():
            if self.step_graph_clean is not None:
                self.step_graph_clean.release_graphs()
            self.step_graph_clean = None
            self._clean_graph_meta = None
            self._adv_plan = None
        self._clean_graph_ok = False
        if clean_ok and self.step_graph_clean is not None:
            self._clean_md = base_md
            self._build_clean_spec_metadata(drafter, input_ids_ref)
            self._clean_graph_ok = True

    def _record_clean_graph(self, head, verifier, capture_body, build_metadata):
        """Record the clean-step graph (device step advance + target/draft
        step). Returns ``(ok, reason)`` without any collective, so every rank
        reaches the TP agreement afterwards."""
        runner = self.runner
        builder = self.builder
        clean_graph = None
        try:
            head.clear_last_pub_seq()
            attn_metadata, context = build_metadata()
            positions = context.positions
            if not _metadata_ptrs_match(
                attn_metadata, positions, self._step_graph_meta or {}
            ):
                raise RuntimeError(
                    "clean graph capture: rebuilt metadata pointers drift"
                )
            meta_plan = self._build_draft_meta_plan(verifier, positions)
            if meta_plan is None:
                return False, "muse_mono: clean step graph skipped: meta plan"
            clean_plan = self._make_adv_plan(verifier, head)
            if clean_plan is None:
                return False, "muse_mono: clean step graph skipped: adv plan"
            if self._warm_adv_plan(clean_plan) is None:
                return False, "muse_mono: clean step graph skipped: warm compile"
            clean_sig = self._draft_outer_sig(verifier, head)
            if clean_sig is None or clean_sig != self._draft_sig:
                raise RuntimeError("clean graph capture: draft signature drift")
            if not self._stage_draft_context(positions):
                raise RuntimeError("clean graph capture: draft context staging failed")
            if not self._draft_parts()[0].take_graph_step():
                raise RuntimeError("clean graph capture: draft hand-off unavailable")
            clean_graph = self._record_graph(
                CLEAN_GRAPH_KEY, capture_body, positions, meta_plan, clean_plan, head
            )
            self.step_graph_clean = clean_graph
            cmeta = dict(self._step_graph_meta or {})
            forward_vars = runner.forward_vars
            swa = builder.hybrid_swa_state
            cmeta.update(
                {
                    "tk_drafts_ptr": int(head.draft_tokens_buffer.data_ptr()),
                    "spec_status_ptr": int(verifier.spec_status.data_ptr()),
                    "next_ids_ptr": int(head.next_ids_buffer(verifier).data_ptr()),
                    "kv_indptr_ptr": int(forward_vars["kv_indptr"].gpu.data_ptr()),
                    "draft_ring_slots_ptr": int(
                        forward_vars["draft_ring_slots"].gpu.data_ptr()
                    ),
                    "draft_ring_starts_ptr": int(
                        forward_vars["draft_ring_starts"].gpu.data_ptr()
                    ),
                    "draft_alloc_pages_ptr": int(self._draft_alloc_pages.data_ptr()),
                    "smap_ptr": int(swa.swa_map.data_ptr()),
                }
            )
            self._clean_graph_meta = cmeta
            self._adv_plan = clean_plan
            self._log_graph_recorded(head, "clean step graph")
            return True, ""
        except Exception:
            # Collective-safety: every rank must reach the TP agreement below.
            logger.exception(
                "muse_mono: clean step graph capture failed; keeping base graph"
            )
            if clean_graph is not None:
                clean_graph.release_graphs()
            self.step_graph_clean = None
            self._clean_graph_meta = None
            self._adv_plan = None
            return False, "muse_mono: clean step graph failed during capture"
