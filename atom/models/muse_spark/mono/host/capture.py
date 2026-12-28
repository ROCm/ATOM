# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Graph capture plans and graph recording for the Muse mono runtime."""

from __future__ import annotations

import gc
import logging
from typing import NamedTuple

import numpy as np
import torch
from aiter.dist.parallel_state import graph_capture
from triton.errors import TritonError

from atom.models.muse_spark.mono.config import ROWS
from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported
from atom.utils.forward_context import set_forward_context
from atom.utils.gc_utils import gc_paused
from atom.utils.region_graph import ReqGraph

from . import rings as ring_rt
from . import triton_ops
from .shadows import (
    CLEAN_GRAPH_KEY,
    STEP_GRAPH_KEY,
    contig,
    head_input_ids,
    metadata_ptrs_match,
    ok_1d,
    ok_2d,
    ok_strided,
    page_tables,
    page_tables_swa,
    slot_mapping_swa,
)

logger = logging.getLogger("atom")

ADV_PLAN_VARS = (
    "input_ids",
    "positions",
    "context_lens",
    "slot_mapping",
    "kv_indptr",
    "block_tables",
    "draft_ring_slots",
    "draft_ring_starts",
)


class _CapturedAttn(NamedTuple):
    """The persistent attention metadata tensors read off the startup capture
    metadata: the expanded page tables and the SWA slot mapping."""

    page_tables: torch.Tensor
    page_tables_swa: torch.Tensor
    slot_mapping_swa: torch.Tensor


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

    Owns the base and clean graphs, the draft staging and step-advance launch
    plans, the persistent capture-metadata tensors (the expanded page tables
    and SWA slot map the clean graph rewrites) and the clean-step arming state."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.runner = runtime.runner
        self.builder = runtime.builder
        self.drafter = runtime.drafter
        self.device = runtime.device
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

    # -------------------------------------------------------------- state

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

    def base_ready(self) -> bool:
        return (
            self.static_ok
            and self.step_graph is not None
            and self.step_graph.has(STEP_GRAPH_KEY)
            and bool(self.step_graph_meta)
        )

    def clean_ready(self) -> bool:
        return (
            self._clean_graph_ok
            and self.step_graph_clean is not None
            and self.clean_md is not None
            and self.clean_spec_md is not None
            and self.adv_plan is not None
            and self.step_graph_clean.has(CLEAN_GRAPH_KEY)
        )

    def replay_base(self) -> None:
        self.step_graph.replay(key=STEP_GRAPH_KEY)

    def replay_clean(self) -> None:
        self.step_graph_clean.replay(key=CLEAN_GRAPH_KEY)

    def bind_capture_attn(self, attn_metadata) -> None:
        """Read the expanded page tables and SWA slot map off the synthetic
        capture metadata produced by ``build_decode_capture_metadata``."""
        pages = page_tables(attn_metadata)
        pages_swa = page_tables_swa(attn_metadata)
        slots_swa = slot_mapping_swa(attn_metadata)
        if pages is None or pages_swa is None or slots_swa is None:
            self.captured_attn = None
        else:
            self.captured_attn = _CapturedAttn(pages, pages_swa, slots_swa)

    # ------------------------------------------------------- draft plans

    @staticmethod
    def _draft_plan_ok(plan) -> bool:
        if not isinstance(plan, dict):
            return False
        if (
            int(plan.get("running_bs", 0)) != 1
            or int(plan.get("scheduled_bs", 0)) != 1
            or int(plan.get("T", 0)) != ROWS
            or int(plan.get("write_ctx_n", 0)) != 1
            or int(plan.get("entry_tokens", 0)) <= 0
            or int(plan.get("vocab_max", -1)) < 0
        ):
            return False
        anchor_positions = plan.get("anchor_positions")
        block_tables = plan.get("block_tables")
        alloc_dev = plan.get("alloc_dev")
        next_ids = plan.get("next_ids")
        positions = plan.get("positions")
        rows = plan.get("rows")
        ids_out = plan.get("ids_out")
        block_positions = plan.get("block_positions")
        slots = plan.get("slots")
        ctx_lens = plan.get("ctx_lens")
        ctx_n = plan.get("ctx_n_tensor")
        return (
            ok_1d(anchor_positions, torch.int64, 1)
            and ok_2d(block_tables, torch.int32)
            and int(plan.get("block_tables_stride0", -1)) == int(block_tables.stride(0))
            and int(plan.get("block_tables_cols", 0)) == int(block_tables.shape[1])
            and ok_1d(alloc_dev, torch.int32, 1)
            and ok_1d(next_ids, torch.int32, 1)
            and ok_1d(positions, torch.int64, 1)
            and (ok_1d(rows, torch.int32, 1) or ok_1d(rows, torch.int64, 1))
            and ok_1d(ids_out, torch.int32, 1)
            and ok_strided(block_positions, torch.int64, (1, ROWS), (ROWS, 1))
            and ok_strided(slots, torch.int64, (1, ROWS), (ROWS, 1))
            and ok_1d(ctx_lens, torch.int32, 1)
            and contig(ctx_n, torch.int32, 1)
            and int(ctx_n.numel()) == 1
        )

    def draft_plan(self, verifier, head, positions):
        """The drafter's fused block-staging plan over the persistent step
        buffers, or None when the fixed capture layout is off."""
        drafter = self.drafter
        runner = self.runner
        if verifier is None or head is None:
            return None
        parts = self.runtime.find_draft_parts()
        if parts is None:
            return None
        _dmodel, inner, draft_runner = parts
        forward_vars = runner.forward_vars
        next_ids = head.next_ids_buffer(verifier)[:1]
        rows = verifier.spec_status[2]
        block_tables = forward_vars["draft_block_tables"][:1]
        alloc = self.runtime.draft_alloc_pages[:1]
        ctx_n = draft_runner.ctx_n_tensor()
        vocab_max = int(inner.vocab_size) - 1
        spec_status = verifier.spec_status
        rows_offset = 2 * int(spec_status.stride(0)) * int(spec_status.element_size())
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
        ):
            return None
        plan = drafter.fused_block_staging_plan(
            running_bs=1,
            next_ids=next_ids,
            positions=positions,
            rows=rows,
            block_tables=block_tables,
            alloc_pages=alloc,
            ctx_n_tensor=ctx_n,
            vocab_max=vocab_max,
        )
        if plan is None or not self._draft_plan_ok(plan):
            return None
        return plan

    @staticmethod
    def _sig_of(t):
        return (
            int(t.data_ptr()),
            tuple(int(x) for x in t.shape),
            tuple(int(x) for x in t.stride()),
            str(t.dtype),
        )

    def draft_outer_sig(self, verifier, head, plan):
        """The fixed draft-step tensor signature the recorded draft launches
        bake, or None."""
        parts = self.runtime.find_draft_parts()
        drafter = self.drafter
        if verifier is None or head is None or plan is None or parts is None:
            return None
        pass_ = drafter.block
        if pass_ is None:
            return None
        forward_vars = self.runner.forward_vars
        s = self._sig_of
        return (
            pass_.name,
            s(forward_vars["draft_block_tables"][:1]),
            s(pass_.buffer("anchor_positions", 1)),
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

    def draft_outer_ok(self, verifier, head) -> bool:
        positions = self.runner.forward_vars["positions"].gpu[:ROWS]
        plan = self.draft_plan(verifier, head, positions)
        sig = self.draft_outer_sig(verifier, head, plan) if plan is not None else None
        if sig is None or self._draft_sig is None or sig != self._draft_sig:
            return self.runtime.shadows.reject_clean("drafter:outer_sig")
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
        captured = self.captured_attn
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
            captured.slot_mapping_swa,
            forward_vars["draft_ring_slots"].gpu,
            forward_vars["block_tables"].gpu,
            captured.page_tables_swa,
            self.runtime.draft_alloc_pages[:1],
            forward_vars["draft_ring_starts"].gpu,
        )

    def make_adv_plan(self, verifier, head):
        """Frozen step-advance launch plan, or None when a static
        buffer/layout/scalar is off."""
        captured = self.captured_attn
        if verifier is None or head is None or captured is None:
            return None
        runner = self.runner
        forward_vars = runner.forward_vars
        owner = self.builder.state_owner
        window = owner.window if owner is not None else None
        if window is None:
            return None
        if any(name not in forward_vars for name in ADV_PLAN_VARS):
            return None
        spec = verifier.spec_status
        next_ids = head.next_ids_buffer(verifier)
        tk = head.draft_tokens_buffer
        blocks = forward_vars["block_tables"].gpu
        ratio = int(self.builder.block_ratio)
        if not (
            contig(spec, torch.int32, 3)
            and contig(next_ids, torch.int32, 1)
            and contig(tk, torch.int64, ROWS - 1)
            and ok_1d(forward_vars["input_ids"].gpu, torch.int32, ROWS)
            and ok_1d(forward_vars["positions"].gpu, torch.int64, ROWS)
            and ok_1d(forward_vars["context_lens"].gpu, torch.int32, 1)
            and ok_1d(forward_vars["slot_mapping"].gpu, torch.int64, ROWS)
            and ok_1d(forward_vars["kv_indptr"].gpu, torch.int32, 2)
            and ok_1d(captured.slot_mapping_swa, torch.int64, ROWS)
            and ok_1d(forward_vars["draft_ring_slots"].gpu, torch.int64, ROWS)
            and ok_2d(blocks, torch.int32)
            and ok_2d(captured.page_tables_swa, torch.int32)
            and int(captured.page_tables_swa.shape[1]) >= int(blocks.shape[1]) * ratio
            and ok_1d(self.runtime.draft_alloc_pages, torch.int32, 1)
            and ok_2d(forward_vars["draft_ring_starts"].gpu, torch.int32, 1, 2)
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

    def adv_sig_now(self, verifier, head):
        if verifier is None or head is None or self.captured_attn is None:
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

    def warm_adv_plan(self, plan):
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
                _z(16, torch.int32),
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

    def launch_adv_plan(self, plan) -> bool:
        if plan is None:
            return False
        key = self._adv_compile_key(plan)
        grid = tuple(int(x) for x in plan["grid"])
        compiled = self._adv_runners.get(key)
        if compiled is not None:
            compiled[grid](*plan["args"], plan["kwargs"]["T"])
            return True
        compiled = plan["kernel"][grid](*plan["args"], **plan["kwargs"])
        if compiled is not None:
            self._adv_runners[key] = compiled
        return True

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

    def record_graphs(self, input_ids, head) -> None:
        runtime = self.runtime
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        forward_vars = runner.forward_vars
        v2_runner = runtime.mono_runner()
        if v2_runner is None:
            raise RuntimeError("MuseV2Runner unavailable")
        verifier = head.verifiers.of(ROWS)
        input_ids_ref = head_input_ids(head)
        rings_now = ring_rt.mapped_host_rings(head)
        outputs = forward_vars["outputs"]
        dmodel, inner, draft_runner = runtime.draft_parts()
        draft_block_tables = forward_vars["draft_block_tables"][:1]
        runtime.draft_alloc_pages.fill_(1)
        runner.running_tokens_per_dp_rank.fill(ROWS)
        runner.prepare_capture_blank_targets()

        def _forward_step(positions, meta_plan, adv_plan, *, stage_context):
            runner.h2d_owner.check_sealed()
            if adv_plan is not None and not self.launch_adv_plan(adv_plan):
                raise RuntimeError("step-advance launch failed in capture")
            out = v2_runner.forward(input_ids_ref[:ROWS], positions)
            dst = outputs[:ROWS]
            if ring_rt.output_copy_needed(out, dst):
                dst.copy_(out)
            if stage_context and not runtime.stage_draft_context(positions):
                raise RuntimeError("unified step graph: draft context staging failed")
            if not head.launch_lm_head_and_verify_pub(
                outputs[:ROWS],
                verifier,
                input_ids_ref,
                draft_arm=True,
                meta_plan=meta_plan,
            ):
                drafter.stage_block_fused(meta_plan)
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
            runtime.launch_draft_head(
                draft_out, meta_plan["ids_out"], inner, head, capture=True
            )

        def _build_metadata():
            attn_metadata, context = runner.build_decode_capture_metadata(
                1, None, fallback_q_len=ROWS
            )
            if int(attn_metadata.max_seqlen_q) != ROWS:
                raise RuntimeError("unified step graph: max_seqlen_q != ROWS")
            runtime.draft_alloc_pages.fill_(1)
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

        # ---- base graph: eager warmup of one complete step ----
        attn_metadata, context = _build_metadata()
        positions = context.positions
        meta_plan = self.draft_plan(verifier, head, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph: block metadata plan unavailable")
        draft_out = _forward_step(positions, meta_plan, None, stage_context=True)
        verified = head.bookkeeping_verify_pub(verifier)
        builder.commit_speculative_state(attn_metadata, verified.spec_status[2])
        runtime.warm_draft_head(draft_out, meta_plan["ids_out"], inner, head)
        dmodel.note_step_ran()
        if runtime.draft_head_fused:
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
            "page_tables_ptr": int(captured.page_tables.data_ptr()),
            "page_tables_swa_ptr": int(captured.page_tables_swa.data_ptr()),
            "slot_mapping_swa_ptr": int(captured.slot_mapping_swa.data_ptr()),
        }
        if not metadata_ptrs_match(attn_metadata, positions, capture_meta):
            raise RuntimeError("unified step graph capture: metadata pointers drift")
        meta_plan = self.draft_plan(verifier, head, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph capture: meta plan unavailable")
        if not runtime.stage_draft_context(positions):
            raise RuntimeError(
                "unified step graph capture: draft context staging failed"
            )
        if not runtime.take_draft_handoff():
            raise RuntimeError("unified step graph capture: draft hand-off unavailable")
        self._draft_sig = self.draft_outer_sig(verifier, head, meta_plan)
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
        if self.record_clean_graph(head, verifier, _capture_body, _build_metadata):
            self.clean_md = base_md
            self._build_clean_spec_metadata(drafter, input_ids_ref)
            self._clean_graph_ok = True

    def _capture_clean_graph(self, head, verifier, capture_body, build_metadata):
        runner = self.runner
        head.clear_last_pub_seq()
        attn_metadata, context = build_metadata()
        positions = context.positions
        if not metadata_ptrs_match(
            attn_metadata, positions, self.step_graph_meta or {}
        ):
            raise RuntimeError("clean graph capture: rebuilt metadata pointers drift")
        meta_plan = self.draft_plan(verifier, head, positions)
        if meta_plan is None:
            return None, "muse_mono: clean step graph skipped: meta plan"
        clean_plan = self.make_adv_plan(verifier, head)
        if clean_plan is None:
            return None, "muse_mono: clean step graph skipped: adv plan"
        if self.warm_adv_plan(clean_plan) is None:
            return None, "muse_mono: clean step graph skipped: warm compile"
        clean_sig = self.draft_outer_sig(verifier, head, meta_plan)
        if clean_sig is None or clean_sig != self._draft_sig:
            raise RuntimeError("clean graph capture: draft signature drift")
        if not self.runtime.stage_draft_context(positions):
            raise RuntimeError("clean graph capture: draft context staging failed")
        if not self.runtime.take_draft_handoff():
            raise RuntimeError("clean graph capture: draft hand-off unavailable")
        cmeta = dict(self.step_graph_meta or {})
        forward_vars = runner.forward_vars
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
                "draft_alloc_pages_ptr": int(self.runtime.draft_alloc_pages.data_ptr()),
            }
        )
        clean_graph = self._record_graph(
            CLEAN_GRAPH_KEY, capture_body, positions, meta_plan, clean_plan, head
        )
        return (clean_graph, cmeta, clean_plan), ""

    def record_clean_graph(self, head, verifier, capture_body, build_metadata) -> bool:
        """Record the clean-step graph (device step advance + target/draft
        step), then agree the outcome across the TP group.

        ``(MonoUnsupported, GateRefused)`` is an agreed refusal: every rank
        drops the clean graph and keeps the base graph. Any other failure is
        agreed across the TP ranks and re-raised on every rank, so a real bug
        never silently degrades to the base graph."""
        recorded = None
        reason = ""
        try:
            recorded, reason = self._capture_clean_graph(
                head, verifier, capture_body, build_metadata
            )
        except (MonoUnsupported, GateRefused) as why:
            reason = f"muse_mono: clean step graph refused: {why}"
        except Exception:
            # A real failure: both collectives agree it across the TP group
            # (the second tells peers this rank failed) before re-raising.
            self.runtime.agree_clean_graph(False)
            self.runtime.agree_clean_graph(False)
            raise
        ok = recorded is not None
        all_ok = self.runtime.agree_clean_graph(ok)
        no_failure = self.runtime.agree_clean_graph(True)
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
