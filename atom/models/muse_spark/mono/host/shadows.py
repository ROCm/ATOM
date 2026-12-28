# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Shadow tracking and step-eligibility guards for the Muse mono host runtime."""

from __future__ import annotations

import logging

import numpy as np
import torch

from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.attentions.backends import AttentionMetadataBuilder
from atom.models.muse_spark.mono._dispatch import (
    MonoDecodeModel,
    is_supported_decode_step,
)
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead
from atom.models.muse_spark.mono.v2.runner import MuseV2Runner
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

STEP_GRAPH_KEY = f"unified_bs1_q{ROWS}"
CLEAN_GRAPH_KEY = f"unified_bs1_q{ROWS}_clean"


def slot_mapping_swa(attn_metadata):
    """The SWA slot mapping the attention builder hangs beside the metadata
    when the hybrid KV layout is on (``AttentionMetaData`` declares no such
    field)."""
    return getattr(attn_metadata, "slot_mapping_swa", None)


def head_input_ids(head):
    """The verify head's input-id buffer (callable or tensor attribute)."""
    ref = head.input_ids
    return ref() if callable(ref) else ref


def greedy_flags(batch):
    all_greedy = bool((batch.temperatures == 0).all())
    needs_noise = bool(batch.needs_independent_noise.any())
    return all_greedy, needs_noise


def block_state_token(runner):
    """A hashable token for the live ``block_tables`` buffer's published revision."""
    buf = runner.forward_vars.get("block_tables")
    if buf is None:
        return None
    state = block_table_state(buf)
    published = state.published
    if published is None:
        return None
    gpu, key = published
    return (int(state.revision), int(gpu.data_ptr()), tuple(int(x) for x in key))


def meta_fused_ok(blocks, table, smap, pages_table, slot, buf, ratio, block_size):
    """Whether the page-expansion layout matches the persistent buffers."""
    if not isinstance(ratio, (int, np.integer)) or not isinstance(
        block_size, (int, np.integer)
    ):
        return False
    if blocks.ndim != 2 or table.ndim != 2:
        return False
    rows, cols = blocks.shape
    if (
        ratio <= 0
        or block_size <= 0
        or rows < 0
        or cols <= 0
        or not (blocks.is_cuda and table.is_cuda)
        or blocks.dtype != torch.int32
        or table.dtype != torch.int32
        or table.shape[0] < rows
        or table.shape[1] < cols * ratio
        or table.stride(1) != 1
    ):
        return False
    if smap is None or pages_table is None:
        return slot is None
    if (
        not (smap.is_cuda and pages_table.is_cuda)
        or smap.dtype != torch.int32
        or smap.ndim != 1
        or smap.stride(0) != 1
        or smap.numel() <= 0
        or pages_table.dtype != torch.int32
        or pages_table.ndim != 2
        or pages_table.shape[0] < rows
        or pages_table.shape[1] < cols * ratio
        or pages_table.stride(1) != 1
    ):
        return False
    if slot is None:
        return True
    return (
        buf is not None
        and slot.is_cuda
        and buf.is_cuda
        and slot.dtype == torch.int64
        and buf.dtype == torch.int64
        and slot.ndim == 1
        and buf.ndim == 1
        and slot.stride(0) == 1
        and buf.stride(0) == 1
        and 0 < slot.numel() <= buf.numel()
    )


def v2_decode_skips_kv_indices(
    builder, running_bs, running_tokens, max_seqlen_q, *, last_route_was_mono
):
    """Whether this decode step runs on Muse's resident v2 mono runner, which
    reads page tables and forward vars but never ``kv_indices``."""
    model_runner = builder.model_runner
    model = model_runner.model
    lazy = model._mono if isinstance(model, MonoDecodeModel) else None
    runner = lazy.runner if lazy is not None and lazy.enabled else None
    if (
        model_runner.config.pipeline_parallel_size != 1
        or not isinstance(model, MonoDecodeModel)
        or not isinstance(runner, MuseV2Runner)
        or int(runner.rows) != ROWS
        or running_bs != 1
        or max_seqlen_q != ROWS
        or running_tokens != ROWS
        or builder.hybrid_swa_state.page_tables is None
    ):
        return False
    return bool(last_route_was_mono)


def _same_ptr(tensor, expected) -> bool:
    return tensor is not None and int(tensor.data_ptr()) == int(expected)


def _swa_pairs(assign):
    """Non-empty ``swa_assign`` as int32 1-D ``(ids, pages)``; None if empty."""
    ids, pages = assign
    n = len(ids)
    if n == 0:
        return None
    if len(pages) != n:
        return False

    def as_i32(a):
        if isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == np.int32:
            return a
        return np.asarray(a, dtype=np.int32)

    ids_np, pages_np = as_i32(ids), as_i32(pages)
    if (
        ids_np.ndim != 1
        or pages_np.ndim != 1
        or ids_np.shape[0] != n
        or pages_np.shape[0] != n
    ):
        return False
    return ids_np, pages_np


class ShadowGuardMixin:
    """Shadow recording and unified clean/base step-eligibility predicates."""

    # ---------------------------------------------------------- shadow state

    def _reset_shadows(self):
        self._tables_shadow = None
        self._swa_applied = {}
        self._swa_gen = 0
        self._smap_ptr = None
        self._ring_shadow = None
        self._alloc_pages_shadow = None
        self._last_served_req_id = None
        self._reject_seen = set()

    def _reject_clean(self, reason: str) -> bool:
        if int(self.runner.rank) == 0 and reason not in self._reject_seen:
            self._reject_seen.add(reason)
            logger.info("muse_mono: clean graph rejected: %s", reason)
        return False

    def _disarm_clean(self):
        self._clean_step_armed = False

    def _invalidate_step_shadow(self):
        self._tables_shadow = None
        self._ring_shadow = None
        self._alloc_pages_shadow = None
        self._last_served_req_id = None
        # Any non-clean step may change the SWA map / page tables via the stock
        # builder; the next base step re-records the scheduler's full swa_assign.
        self._swa_applied = {}
        self._swa_gen += 1

    # --------------------------------------------------------- shadow checks

    def _ring_key(self):
        owner = self.builder.state_owner
        if owner is None or not owner.has_pool:
            return None
        window = owner.window
        forward_vars = self.runner.forward_vars
        starts = forward_vars.get("draft_ring_starts")
        table = forward_vars.get("draft_block_tables")
        if starts is None or not isinstance(table, torch.Tensor):
            return None
        rows = starts.gpu[:1]
        tab = table[:1]
        if (
            rows.ndim != 2
            or rows.shape[1] != 2
            or tab.ndim != 2
            or rows.shape[0] != tab.shape[0]
            or tab.shape[0] < 1
            or rows.dtype != torch.int32
            or tab.dtype != torch.int32
            or rows.stride(1) != 1
            or tab.stride(1) != 1
        ):
            return None
        return (
            int(rows.data_ptr()),
            int(tab.data_ptr()),
            1,
            int(tab.shape[1]),
            int(window.ring_blocks),
            int(rows.stride(0)),
            int(tab.stride(0)),
        )

    def _tables_clean(self, batch) -> bool:
        shadow = self._tables_shadow
        if not isinstance(shadow, dict):
            return self._reject_clean("contract:shadow")
        builder = self.builder
        runner = self.runner
        forward_vars = runner.forward_vars
        state = builder.hybrid_swa_state
        table = state.page_tables
        pages_table = state.page_tables_swa
        smap = state.swa_map
        buf = state.swa_slots
        if any(x is None for x in (table, pages_table, smap, buf)):
            return self._reject_clean("contract:smap_table")
        blocks_full = forward_vars["block_tables"].gpu
        blocks_view = blocks_full[:1]
        slot = forward_vars["slot_mapping"].gpu[:ROWS]
        ratio = int(builder.block_ratio)
        cols = int(blocks_full.shape[1])
        page_tokens = int(builder.block_size)
        block_size = int(runner.block_size)
        if not meta_fused_ok(
            blocks_view, table, smap, pages_table, slot, buf, ratio, block_size
        ):
            return self._reject_clean("contract:meta_fused")
        layout = {
            "table": int(table.data_ptr()),
            "swap": int(pages_table.data_ptr()),
            "smap": int(smap.data_ptr()),
            "slot_buf": int(buf.data_ptr()),
            "rows": 1,
            "cols": cols,
            "ratio": ratio,
            "table_stride_r": int(table.stride(0)),
            "swap_stride_r": int(pages_table.stride(0)),
            "blocks": int(blocks_full.data_ptr()),
            "blocks_stride_r": int(blocks_full.stride(0)),
            "blocks_stride_c": int(blocks_full.stride(1)),
            "swa_gen": int(self._swa_gen),
        }
        for key, value in layout.items():
            if int(shadow.get(key, -1)) != value:
                return self._reject_clean(f"contract:shadow_{key}")
        bts = batch.block_tables
        if not bts or len(bts) != 1:
            return self._reject_clean("contract:bts")
        pages = len(bts[0])
        if pages <= 0 or pages > cols:
            return self._reject_clean("contract:pages")
        builder.prepare_block_tables(batch, 1)
        token = block_state_token(runner)
        if token is None:
            return self._reject_clean("contract:block_token_none")
        if int(blocks_full.data_ptr()) != int(token[1]):
            return self._reject_clean("contract:blocks_ptr_token")
        if token != shadow.get("block_token"):
            return self._reject_clean("contract:block_token")
        written = int(shadow.get("written_pages", -1))
        if written <= 0:
            return self._reject_clean("contract:written")
        if (
            int(shadow.get("alloc_pages", -1)) != pages
            or self._alloc_pages_shadow != pages
        ):
            return self._reject_clean("contract:alloc_pages")
        if batch.context_lens.size != 1:
            return self._reject_clean("contract:context_lens")
        s_tok = int(batch.context_lens.item())
        full_pages = cols * ratio
        if page_tokens > 0 and full_pages > 0:
            needed_pages = max(
                1, min(full_pages, (s_tok + 2 * ROWS + page_tokens - 1) // page_tokens)
            )
        else:
            needed_pages = max(full_pages, 1)
        if needed_pages > written:
            return self._reject_clean("contract:needed_pages")
        owner = builder.state_owner
        window = owner.window if owner is not None else None
        ring_blocks = int(window.ring_blocks) if window is not None else 0
        ring_tokens = int(window.ring_tokens) if window is not None else 0
        if ring_blocks <= 0 or ring_tokens <= 0:
            return self._reject_clean("contract:ring_geometry")
        lo = s_tok - (2 * ROWS - 1)
        hi = s_tok - 1
        if (
            lo < 0
            or (lo // block_size) < 0
            or (hi // block_size) >= pages
            or (hi // block_size) >= cols
            or (lo // page_tokens) < 0
            or (hi // page_tokens) >= written
            or (hi // page_tokens) >= cols * ratio
            or s_tok > pages * block_size
        ):
            return self._reject_clean("contract:bounds")
        return True

    def _swa_assign_clean(self, batch) -> bool:
        smap = self.builder.hybrid_swa_state.swa_map
        if smap is None:
            return self._reject_clean("contract:smap")
        assign = batch.swa_assign
        if assign is None:
            return True
        pairs = _swa_pairs(assign)
        if pairs is None:
            return True
        if pairs is False:
            return self._reject_clean("contract:swa_shape")
        ids_np, pages_np = pairs
        applied = self._swa_applied
        if not applied:
            return self._reject_clean("contract:swa_shadow")
        for iv, pv in zip(ids_np.tolist(), pages_np.tolist()):
            if applied.get(int(iv)) != int(pv):
                return self._reject_clean("contract:swa_pair")
        return True

    def _ring_step_clean(self, batch) -> bool:
        owner = self.builder.state_owner
        if owner is None or not owner.has_pool:
            return self._reject_clean("contract:owner")
        window = owner.window
        slots = window.request_slots(batch, 1)
        if not isinstance(slots, np.ndarray):
            slots = np.asarray(slots)
        if slots.shape != (1,):
            return self._reject_clean("contract:slots")
        starts0 = np.asarray(window.ring_starts(slots))
        exp_start = starts0[0]
        exp_flag = 1 if int(slots[0]) >= 0 else 0
        shadow = self._ring_shadow
        if not isinstance(shadow, dict):
            return self._reject_clean("contract:ring_shadow")
        key = self._ring_key()
        if key is None or key != shadow.get("key"):
            return self._reject_clean("contract:ring_key")
        saved = shadow.get("starts")
        if (
            not isinstance(saved, np.ndarray)
            or saved.shape != (1, 2)
            or int(saved[0, 0]) != int(exp_start)
            or int(saved[0, 1]) != int(exp_flag)
        ):
            return self._reject_clean("contract:ring_starts")
        forward_vars = self.runner.forward_vars
        if (
            forward_vars.get("draft_block_tables") is None
            or forward_vars.get("draft_ring_starts") is None
        ):
            return self._reject_clean("contract:ring_buffers")
        if int(forward_vars["draft_ring_starts"].gpu.data_ptr()) == 0:
            return self._reject_clean("contract:ring_ptr")
        return True

    # ---------------------------------------------------------- shadow sync

    def _sync_swa_shadow(self, batch) -> None:
        smap = self.builder.hybrid_swa_state.swa_map
        smap_ptr = int(smap.data_ptr()) if smap is not None else -1
        if smap_ptr != self._smap_ptr:
            self._swa_applied = {}
            self._swa_gen += 1
            self._smap_ptr = smap_ptr
        assign = batch.swa_assign
        if smap is None or assign is None:
            return
        pairs = _swa_pairs(assign)
        if not isinstance(pairs, tuple):
            return
        ids_np, pages_np = pairs
        dirty = False
        for iv, pv in zip(ids_np.tolist(), pages_np.tolist()):
            if self._swa_applied.get(int(iv)) != int(pv):
                self._swa_applied[int(iv)] = int(pv)
                dirty = True
        if dirty:
            self._swa_gen += 1

    def _sync_base_shadows(self, batch) -> None:
        self._sync_swa_shadow(batch)
        builder = self.builder
        runner = self.runner
        forward_vars = runner.forward_vars
        req_ids = batch.req_ids
        req_id = req_ids[0] if len(req_ids) == 1 else None
        token = block_state_token(runner)
        blocks_full = forward_vars["block_tables"].gpu
        state = builder.hybrid_swa_state
        table = state.page_tables
        pages_table = state.page_tables_swa
        smap = state.swa_map
        buf = state.swa_slots
        bts = batch.block_tables
        pages = len(bts[0]) if bts and len(bts) == 1 else -1
        if (
            token is None
            or int(blocks_full.data_ptr()) != int(token[1])
            or table is None
            or pages_table is None
            or smap is None
            or buf is None
        ):
            self._tables_shadow = None
        else:
            cols = int(blocks_full.shape[1])
            ratio = int(builder.block_ratio)
            self._tables_shadow = {
                "blocks": int(blocks_full.data_ptr()),
                "blocks_stride_r": int(blocks_full.stride(0)),
                "blocks_stride_c": int(blocks_full.stride(1)),
                "table": int(table.data_ptr()),
                "swap": int(pages_table.data_ptr()),
                "smap": int(smap.data_ptr()),
                "slot_buf": int(buf.data_ptr()),
                "rows": 1,
                "cols": cols,
                "ratio": ratio,
                "table_stride_r": int(table.stride(0)),
                "swap_stride_r": int(pages_table.stride(0)),
                "swa_gen": int(self._swa_gen),
                "block_token": token,
                # stock finish_decode expands every column of the table
                "written_pages": int(cols * ratio),
                "alloc_pages": int(pages),
            }
        owner = builder.state_owner
        if owner is None or not owner.has_pool:
            self._ring_shadow = None
        else:
            window = owner.window
            slots = np.asarray(window.request_slots(batch, 1))
            if slots.shape != (1,):
                self._ring_shadow = None
            else:
                starts = np.asarray(window.ring_starts(slots))
                self._ring_shadow = {
                    "key": self._ring_key(),
                    "starts": np.array(
                        [[int(starts[0]), 1 if int(slots[0]) >= 0 else 0]],
                        dtype=np.int32,
                    ),
                }
        self._alloc_pages_shadow = int(pages)
        self._last_served_req_id = req_id

    # -------------------------------------------------------- eligibility

    def _step_static_ok(self) -> bool:
        if not self._static_ok:
            return False
        builder = self.builder
        drafter = self.drafter
        if (
            builder is not self.runner.attn_metadata_builder
            or drafter is not self.runner.drafter
            or builder.block_size in (256, 1024)
        ):
            return False
        if (
            type(builder).commit_speculative_state
            is not AttentionMetadataBuilder.commit_speculative_state
        ):
            return False
        state = builder.hybrid_swa_state
        if not state.is_hybrid or state.has_sparse:
            return False
        if (
            drafter is None
            or drafter.lossless is not None
            or drafter.verify_scheduler is not None
            or drafter.context_kv_only
        ):
            return False
        return self.runner.verify_head is not None

    def _batch_rows_ok(self, batch) -> bool:
        if batch is None or batch.is_dummy_run or batch.is_mixed:
            return False
        if (
            int(batch.total_seqs_num) != 1
            or int(batch.total_seqs_num_prefill or 0) != 0
            or int(batch.total_seqs_num_decode or 0) != 1
            or int(batch.total_tokens_num) != ROWS
            or int(batch.total_tokens_num_prefill or 0) != 0
            or int(batch.num_spec_step or 0) != ROWS - 1
            or batch.next_token_ids is not None
        ):
            return False
        if (
            batch.any_logprobs
            or batch.structured_requests
            or batch.required_channel is not None
            or has_constraints(batch)
        ):
            return False
        ops = batch.state_maintenance_ops
        if ops is not None and not ops.empty:
            return False
        all_greedy, needs_noise = greedy_flags(batch)
        return all_greedy and not needs_noise

    def _clean_eligible(self, batch, forward_mode) -> bool:
        if (
            not self._clean_graph_ok
            or self.step_graph_clean is None
            or self._clean_md is None
            or self._clean_spec_md is None
            or self._adv_plan is None
            or not self.step_graph_clean.has(CLEAN_GRAPH_KEY)
        ):
            return self._reject_clean("verdict:clean_graph")
        runner = self.runner
        if runner.enforce_eager or runner.graphs_off:
            return self._reject_clean("verdict:enforce_eager")
        if runner.is_tr_hybrid or runner.has_pending_pp_output:
            return self._reject_clean("verdict:tr_hybrid")
        if forward_mode is None:
            return self._reject_clean("verdict:forward_mode")
        if batch is None:
            return self._reject_clean("verdict:batch_none")
        if not is_supported_decode_step(
            int(forward_mode.max_seqlen_q or 0),
            int(forward_mode.running_bs or 0),
            is_prefill=bool(forward_mode.is_prefill),
            is_dummy=bool(batch.is_dummy_run),
        ):
            return self._reject_clean("verdict:supported_decode_step")
        if (
            not forward_mode.use_cudagraph
            or int(forward_mode.running_tokens or 0) != ROWS
            or int(forward_mode.scheduled_bs or 0) != 1
            or int(forward_mode.scheduled_tokens or 0) != ROWS
            or forward_mode.decode_ubatch_slices is not None
            or forward_mode.pcp_groups is not None
        ):
            return self._reject_clean("verdict:forward_mode_shape")
        if not self._batch_rows_ok(batch):
            return self._reject_clean("verdict:batch_rows")
        nst = batch.num_scheduled_tokens
        if len(nst) != 1 or int(nst[0]) != ROWS:
            return self._reject_clean("verdict:nst")
        req_ids = batch.req_ids
        if (
            len(req_ids) != 1
            or self._last_served_req_id is None
            or self._last_served_req_id != req_ids[0]
        ):
            return self._reject_clean("verdict:req_id")
        token_processor = runner.tokenID_processor
        if not token_processor.is_deferred_out:
            return self._reject_clean("verdict:is_deferred_out")
        if token_processor.is_pipeline_parallel:
            return self._reject_clean("verdict:is_pipeline_parallel")
        prev = token_processor.prev_batch
        if prev is None or len(prev.req_ids) != 1 or prev.req_ids[0] != req_ids[0]:
            return self._reject_clean("verdict:prev_batch")
        if not self._step_static_ok():
            return self._reject_clean("verdict:static")
        if self.builder.step_needs_eager(batch):
            return self._reject_clean("verdict:step_needs_eager")
        if (
            int(self._clean_md.max_seqlen_q or 0) != ROWS
            or self._clean_md.ubatches is not None
            or int(self._clean_spec_md.num_spec_steps or 0) != ROWS - 1
        ):
            return self._reject_clean("verdict:clean_metadata")
        head = runner.verify_head
        meta = self._step_graph_meta or {}
        verifier = meta.get("verifier")
        if (
            head is None
            or not isinstance(head, MuseV2VerifyHead)
            or verifier is None
            or head.verifiers.of(ROWS) is not verifier
        ):
            return self._reject_clean("verdict:verify_head")
        if not self._live_pointers_ok(self._clean_md, verifier, head, clean=True):
            return False
        sig = self._adv_sig_now(verifier, head)
        if sig is None or sig != self._adv_plan.get("sig"):
            return self._reject_clean("verdict:adv_plan_sig")
        if not self._draft_outer_ok(verifier, head):
            return False
        if not self._draft_direct_ok():
            return False
        if not self._tables_clean(batch):
            return False
        if not self._swa_assign_clean(batch):
            return False
        return self._ring_step_clean(batch)

    def _base_eligible(self, input_ids, running_bs, batch) -> bool:
        if (
            not self.active
            or self._static_ok is False
            or self.step_graph is None
            or not self.step_graph.has(STEP_GRAPH_KEY)
            or not (self._step_graph_meta or {})
        ):
            return False
        meta = self._step_graph_meta
        runner = self.runner
        if runner.enforce_eager or runner.graphs_off:
            return False
        if runner.is_tr_hybrid or runner.has_pending_pp_output:
            return False
        if int(running_bs) != 1 or input_ids is None or batch is None:
            return False
        fc = get_forward_context()
        context = fc.context
        md = fc.attn_metadata
        spec = fc.spec_decode_metadata
        if context is None or md is None or isinstance(md, dict):
            return False
        if not is_supported_decode_step(
            int(input_ids.numel()),
            int(running_bs),
            is_prefill=bool(context.is_prefill),
            is_dummy=bool(context.is_dummy_run or batch.is_dummy_run),
        ):
            return False
        if (
            context.is_draft
            or int(context.running_bs or 0) != 1
            or int(context.scheduled_bs or 0) != 1
            or int(context.running_tokens or 0) != ROWS
            or int(md.max_seqlen_q or 0) != ROWS
            or fc.ubatch_slices is not None
            or md.ubatches is not None
        ):
            return False
        if spec is None or int(spec.num_spec_steps or 0) != ROWS - 1:
            return False
        fm = context.forward_mode
        if fm is None or not fm.use_cudagraph or fm.decode_ubatch_slices is not None:
            return False
        if not self._batch_rows_ok(batch):
            return False
        token_processor = runner.tokenID_processor
        if not token_processor.is_deferred_out:
            return False
        if not self._step_static_ok():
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
        if not self._live_pointers_ok(md, verifier, head, clean=False):
            return False
        if not self._draft_outer_ok(verifier, head):
            return False
        return self._draft_direct_ok()
