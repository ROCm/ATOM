# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Shadow tracking and step-eligibility guards for the Muse mono host runtime."""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import torch

from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.attentions.backends import AttentionMetadataBuilder
from atom.models.muse_spark.mono._dispatch import (
    MonoDecodeModel,
    is_supported_decode_step,
)
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.v2.runner import MuseV2Runner
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import get_forward_context

from . import rings as ring_rt

logger = logging.getLogger("atom")

STEP_GRAPH_KEY = f"unified_bs1_q{ROWS}"
CLEAN_GRAPH_KEY = f"unified_bs1_q{ROWS}_clean"


def page_tables(attn_metadata):
    """The expanded full-attention kernel page table the attention builder
    hangs beside the metadata (``AttentionMetaData`` declares no such field)."""
    return getattr(attn_metadata, "page_tables", None)


def page_tables_swa(attn_metadata):
    """The expanded SWA kernel page table the attention builder hangs beside
    the metadata."""
    return getattr(attn_metadata, "page_tables_swa", None)


def slot_mapping_swa(attn_metadata):
    """The SWA slot mapping the attention builder hangs beside the metadata
    when the hybrid KV layout is on."""
    return getattr(attn_metadata, "slot_mapping_swa", None)


class CapturedAttn(NamedTuple):
    """The persistent attention metadata tensors read off the startup capture
    metadata: the expanded page tables and the SWA slot mapping."""

    page_tables: torch.Tensor
    page_tables_swa: torch.Tensor
    slot_mapping_swa: torch.Tensor


def capture_attn(attn_metadata):
    """The startup capture metadata's persistent tables, or None."""
    pages = page_tables(attn_metadata)
    pages_swa = page_tables_swa(attn_metadata)
    slots_swa = slot_mapping_swa(attn_metadata)
    if pages is None or pages_swa is None or slots_swa is None:
        return None
    return CapturedAttn(pages, pages_swa, slots_swa)


def head_input_ids(head):
    """The verify head's input-id buffer (the picks' callable)."""
    return head.input_ids()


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


def contig(t, dtype, min_numel=1):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.is_contiguous()
        and int(t.numel()) >= min_numel
    )


def ok_1d(t, dtype, min_n):
    return (
        isinstance(t, torch.Tensor)
        and t.dim() == 1
        and t.dtype == dtype
        and int(t.stride(0)) == 1
        and int(t.shape[0]) >= min_n
    )


def ok_2d(t, dtype, min_rows=1, min_cols=1):
    return (
        isinstance(t, torch.Tensor)
        and t.dim() == 2
        and t.dtype == dtype
        and int(t.stride(1)) == 1
        and int(t.shape[0]) >= min_rows
        and int(t.shape[1]) >= min_cols
    )


def ok_strided(t, dtype, shape, stride):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and tuple(int(x) for x in t.shape) == shape
        and (int(t.stride(0)), int(t.stride(1))) == stride
    )


def metadata_ptrs_match(attn_metadata, positions, base_meta):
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
        and same_ptr(page_tables(attn_metadata), base_meta.get("page_tables_ptr", -1))
        and same_ptr(
            page_tables_swa(attn_metadata), base_meta.get("page_tables_swa_ptr", -1)
        )
        and (swa is None) == (exp_swa is None)
        and (swa is None or int(swa.data_ptr()) == int(exp_swa))
    )


def meta_fused_ok(blocks, table, pages_table, slot_swa, ratio, block_size, page_tokens):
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
        or page_tokens <= 0
        or block_size != ratio * page_tokens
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
    if (
        not pages_table.is_cuda
        or pages_table.dtype != torch.int32
        or pages_table.ndim != 2
        or pages_table.shape[0] < rows
        or pages_table.shape[1] < cols * ratio
        or pages_table.stride(1) != 1
    ):
        return False
    if slot_swa is None:
        return False
    return (
        slot_swa.is_cuda
        and slot_swa.dtype == torch.int64
        and slot_swa.ndim == 1
        and slot_swa.stride(0) == 1
        and int(slot_swa.numel()) >= rows * ROWS
    )


def draft_plan_ok(plan) -> bool:
    """Whether a draft block-metadata plan has the fixed bs=1 layout and the
    metadata tensors the recorded draft launches read."""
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


def rows_step_ok(
    running_bs,
    running_tokens,
    max_seqlen_q,
    *,
    num_tokens=None,
    is_prefill=False,
    is_dummy=False,
    scheduled_bs=None,
    scheduled_tokens=None,
    num_spec_steps=None,
) -> bool:
    """The one predicate for the single-request ``ROWS``-row decode verify: the
    dispatch rule (not prefill/dummy, one request, ``ROWS`` query rows up to the
    step's own input width), every width the step's metadata states, and the
    ``ROWS - 1`` spec steps when given."""
    return (
        is_supported_decode_step(
            max_seqlen_q if num_tokens is None else num_tokens,
            running_bs,
            is_prefill=is_prefill,
            is_dummy=is_dummy,
        )
        and int(running_tokens) == ROWS
        and int(max_seqlen_q) == ROWS
        and (scheduled_bs is None or int(scheduled_bs) == int(running_bs))
        and (scheduled_tokens is None or int(scheduled_tokens) == ROWS)
        and (num_spec_steps is None or int(num_spec_steps) == ROWS - 1)
    )


def v2_decode_skips_kv_indices(
    builder,
    pages_table,
    running_bs,
    running_tokens,
    max_seqlen_q,
    *,
    last_route_was_mono,
):
    """Whether this decode step runs on Muse's resident v2 mono runner, which
    reads page tables and forward vars but never ``kv_indices``."""
    model_runner = builder.model_runner
    model = model_runner.model
    lazy = model._mono if isinstance(model, MonoDecodeModel) else None
    runner = lazy.runner if lazy is not None and lazy.enabled else None
    if (
        not isinstance(model, MonoDecodeModel)
        or not isinstance(runner, MuseV2Runner)
        or int(runner.rows) != ROWS
        or pages_table is None
        or not rows_step_ok(running_bs, running_tokens, max_seqlen_q)
    ):
        return False
    return bool(last_route_was_mono)


def same_ptr(tensor, expected) -> bool:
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


class ShadowGuard:
    """Shadow recording and the clean/base step-eligibility predicates.

    Holds its own shadow state and the persistent page-table / SWA-slot tensors
    read off the startup capture metadata (never the attention builder's private
    state)."""

    def __init__(self, runner, builder, drafter):
        self.runner = runner
        self.builder = builder
        self.drafter = drafter
        self.reset()

    def reset(self):
        self._page_tables = None
        self._page_tables_swa = None
        self._slot_mapping_swa = None
        self._tables_shadow = None
        self._swa_applied = {}
        self._swa_gen = 0
        self._swa_ptr = None
        self._ring_shadow = None
        self._alloc_pages_shadow = None
        self._last_served_req_id = None
        self._reject_seen = set()

    def bind_attn(self, pages, pages_swa, slot_swa):
        """Bind the persistent page tables and SWA slot map read off the
        startup capture metadata."""
        self._page_tables = pages
        self._page_tables_swa = pages_swa
        self._slot_mapping_swa = slot_swa
        self._swa_ptr = None

    def reject_clean(self, reason: str) -> bool:
        if int(self.runner.rank) == 0 and reason not in self._reject_seen:
            self._reject_seen.add(reason)
            logger.info("muse_mono: clean graph rejected: %s", reason)
        return False

    def invalidate_step_shadow(self):
        self._tables_shadow = None
        self._ring_shadow = None
        self._alloc_pages_shadow = None
        self._last_served_req_id = None
        # Any non-clean step may change the SWA map / page tables via the stock
        # builder; the next base step re-records the scheduler's full swa_assign.
        self._swa_applied = {}
        self._swa_gen += 1

    def clear_served_req(self):
        self._last_served_req_id = None

    @property
    def last_served_req_id(self):
        return self._last_served_req_id

    # --------------------------------------------------------- pointer guard

    def live_pointers_ok(
        self,
        md,
        verifier,
        head,
        meta,
        cmeta,
        *,
        clean: bool,
        draft_alloc_pages,
    ) -> bool:
        """Whether the live rings, head, forward vars and attention metadata
        still sit at the addresses the recorded graph baked."""
        meta = meta or {}
        cmeta = cmeta or {}
        if not meta or not cmeta:
            return self.reject_clean("meta")
        rings_now = ring_rt.mapped_host_rings(head)
        if (
            rings_now is None
            or rings_now.closed
            or int(rings_now.verify_ring) != int(meta.get("verify_ring", -1))
            or int(rings_now.draft_ring) != int(meta.get("draft_ring", -1))
        ):
            return self.reject_clean("rings")
        if not same_ptr(head_input_ids(head), meta.get("input_ids_ptr", -1)):
            return self.reject_clean("input_ids_ptr")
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
            if not same_ptr(tensor, cmeta.get(key, -1)):
                return self.reject_clean(f"ptr:{key}")
        if md is None:
            return self.reject_clean("md")
        attn_checks = (
            ("slot_mapping_ptr", md.slot_mapping),
            ("block_tables_ptr", md.block_tables),
            ("context_lens_ptr", md.context_lens),
            ("page_tables_ptr", page_tables(md)),
            ("page_tables_swa_ptr", page_tables_swa(md)),
            ("slot_mapping_swa_ptr", slot_mapping_swa(md)),
        )
        for key, tensor in attn_checks:
            if not same_ptr(tensor, meta.get(key, -1)):
                return self.reject_clean(f"md:{key}")
        if not clean:
            return True
        if not same_ptr(head.draft_tokens_buffer, cmeta.get("tk_drafts_ptr", -1)):
            return self.reject_clean("tk_drafts_ptr")
        if not same_ptr(verifier.spec_status, cmeta.get("spec_status_ptr", -1)):
            return self.reject_clean("spec_status_ptr")
        if not same_ptr(next_ids, cmeta.get("next_ids_ptr", -1)):
            return self.reject_clean("next_ids_ptr")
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
            if not same_ptr(holder.gpu, cmeta.get(key, -1)):
                return self.reject_clean(f"ptr:{name}")
        if not same_ptr(draft_alloc_pages, cmeta.get("draft_alloc_pages_ptr", -1)):
            return self.reject_clean("ptr:draft_alloc_pages")
        return True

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

    def tables_clean(self, batch) -> bool:
        shadow = self._tables_shadow
        if not isinstance(shadow, dict):
            return self.reject_clean("contract:shadow")
        builder = self.builder
        runner = self.runner
        forward_vars = runner.forward_vars
        table = self._page_tables
        pages_table = self._page_tables_swa
        slot_swa = self._slot_mapping_swa
        if any(x is None for x in (table, pages_table, slot_swa)):
            return self.reject_clean("contract:page_tables")
        blocks_full = forward_vars["block_tables"].gpu
        blocks_view = blocks_full[:1]
        ratio = int(builder.block_ratio)
        cols = int(blocks_full.shape[1])
        page_tokens = int(builder.block_size)
        block_size = int(runner.block_size)
        if not meta_fused_ok(
            blocks_view, table, pages_table, slot_swa, ratio, block_size, page_tokens
        ):
            return self.reject_clean("contract:meta_fused")
        layout = {
            "table": int(table.data_ptr()),
            "swap": int(pages_table.data_ptr()),
            "slot_swa": int(slot_swa.data_ptr()),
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
                return self.reject_clean(f"contract:shadow_{key}")
        bts = batch.block_tables
        if not bts or len(bts) != 1:
            return self.reject_clean("contract:bts")
        pages = len(bts[0])
        if pages <= 0 or pages > cols:
            return self.reject_clean("contract:pages")
        builder.prepare_block_tables(batch, 1)
        token = block_state_token(runner)
        if token is None:
            return self.reject_clean("contract:block_token_none")
        if int(blocks_full.data_ptr()) != int(token[1]):
            return self.reject_clean("contract:blocks_ptr_token")
        if token != shadow.get("block_token"):
            return self.reject_clean("contract:block_token")
        written = int(shadow.get("written_pages", -1))
        if written <= 0:
            return self.reject_clean("contract:written")
        if (
            int(shadow.get("alloc_pages", -1)) != pages
            or self._alloc_pages_shadow != pages
        ):
            return self.reject_clean("contract:alloc_pages")
        if batch.context_lens.size != 1:
            return self.reject_clean("contract:context_lens")
        s_tok = int(batch.context_lens.item())
        full_pages = cols * ratio
        if page_tokens > 0 and full_pages > 0:
            needed_pages = max(
                1, min(full_pages, (s_tok + 2 * ROWS + page_tokens - 1) // page_tokens)
            )
        else:
            needed_pages = max(full_pages, 1)
        if needed_pages > written:
            return self.reject_clean("contract:needed_pages")
        owner = builder.state_owner
        window = owner.window if owner is not None else None
        ring_blocks = int(window.ring_blocks) if window is not None else 0
        ring_tokens = int(window.ring_tokens) if window is not None else 0
        if ring_blocks <= 0 or ring_tokens <= 0:
            return self.reject_clean("contract:ring_geometry")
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
            return self.reject_clean("contract:bounds")
        return True

    def swa_assign_clean(self, batch) -> bool:
        if self._page_tables_swa is None:
            return self.reject_clean("contract:swa_table")
        assign = batch.swa_assign
        if assign is None:
            return True
        pairs = _swa_pairs(assign)
        if pairs is None:
            return True
        if pairs is False:
            return self.reject_clean("contract:swa_shape")
        ids_np, pages_np = pairs
        applied = self._swa_applied
        if not applied:
            return self.reject_clean("contract:swa_shadow")
        for iv, pv in zip(ids_np.tolist(), pages_np.tolist()):
            if applied.get(int(iv)) != int(pv):
                return self.reject_clean("contract:swa_pair")
        return True

    def ring_step_clean(self, batch) -> bool:
        owner = self.builder.state_owner
        if owner is None or not owner.has_pool:
            return self.reject_clean("contract:owner")
        window = owner.window
        slots = window.request_slots(batch, 1)
        if not isinstance(slots, np.ndarray):
            slots = np.asarray(slots)
        if slots.shape != (1,):
            return self.reject_clean("contract:slots")
        starts0 = np.asarray(window.ring_starts(slots))
        exp_start = starts0[0]
        exp_flag = 1 if int(slots[0]) >= 0 else 0
        shadow = self._ring_shadow
        if not isinstance(shadow, dict):
            return self.reject_clean("contract:ring_shadow")
        key = self._ring_key()
        if key is None or key != shadow.get("key"):
            return self.reject_clean("contract:ring_key")
        saved = shadow.get("starts")
        if (
            not isinstance(saved, np.ndarray)
            or saved.shape != (1, 2)
            or int(saved[0, 0]) != int(exp_start)
            or int(saved[0, 1]) != int(exp_flag)
        ):
            return self.reject_clean("contract:ring_starts")
        forward_vars = self.runner.forward_vars
        if (
            forward_vars.get("draft_block_tables") is None
            or forward_vars.get("draft_ring_starts") is None
        ):
            return self.reject_clean("contract:ring_buffers")
        if int(forward_vars["draft_ring_starts"].gpu.data_ptr()) == 0:
            return self.reject_clean("contract:ring_ptr")
        return True

    # ---------------------------------------------------------- shadow sync

    def _sync_swa_shadow(self, batch) -> None:
        pages_table = self._page_tables_swa
        ptr = int(pages_table.data_ptr()) if pages_table is not None else -1
        if ptr != self._swa_ptr:
            self._swa_applied = {}
            self._swa_gen += 1
            self._swa_ptr = ptr
        assign = batch.swa_assign
        if pages_table is None or assign is None:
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

    def sync_base_shadows(self, batch) -> None:
        self._sync_swa_shadow(batch)
        builder = self.builder
        runner = self.runner
        forward_vars = runner.forward_vars
        req_ids = batch.req_ids
        req_id = req_ids[0] if len(req_ids) == 1 else None
        token = block_state_token(runner)
        blocks_full = forward_vars["block_tables"].gpu
        table = self._page_tables
        pages_table = self._page_tables_swa
        slot_swa = self._slot_mapping_swa
        bts = batch.block_tables
        pages = len(bts[0]) if bts and len(bts) == 1 else -1
        if (
            token is None
            or int(blocks_full.data_ptr()) != int(token[1])
            or any(x is None for x in (table, pages_table, slot_swa))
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
                "slot_swa": int(slot_swa.data_ptr()),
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

    def step_static_ok(self) -> bool:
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
        if (
            drafter is None
            or drafter.lossless is not None
            or drafter.verify_scheduler is not None
            or drafter.context_kv_only
        ):
            return False
        return self.runner.verify_head is not None

    def batch_rows_ok(self, batch) -> bool:
        if batch is None or batch.is_dummy_run or batch.is_mixed:
            return False
        if (
            int(batch.total_tokens_num_prefill) != 0
            or int(batch.total_seqs_num_prefill) != 0
            or batch.next_token_ids is not None
            or len(batch.num_scheduled_tokens) != 1
            or int(batch.num_scheduled_tokens[0]) != ROWS
            or not rows_step_ok(
                batch.total_seqs_num,
                batch.total_tokens_num,
                batch.num_spec_step + 1,
                scheduled_bs=batch.total_seqs_num_decode,
                num_spec_steps=batch.num_spec_step,
            )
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
