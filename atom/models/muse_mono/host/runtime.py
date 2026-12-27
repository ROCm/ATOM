# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse mono decode host runtime on ATOM's native ``StepOverrideModel`` contract.

The runtime is bound once by ``StepOverrideModel.bind_runner`` and reached
only through the contract hooks:

* ``startup`` records the unified step graph (target forward, fused verify head
  with host-ring publish and block-metadata tail, draft block backbone and the
  fused draft candidate walk) and its clean-step variant (device step advance +
  the same graph) after the engine's graph capture;
* ``prepare_step`` serves the clean decode step of a steady one-request greedy
  step directly: it installs the step's ``ForwardContext`` and returns the
  prepared inputs, so the production staging (H2D uploads, sampling, input ids
  and decode attention metadata) is skipped and only the clean graph replays;
* ``step_override`` replays the clean graph when armed, or the base graph on
  the first step of a request (the engine's stock ``prepare_model`` has just
  staged every target tensor) after syncing the draft-window / allocation
  shadows, and returns the served-step handle whose verify outputs carry the
  mapped host ring mirrors and whose ``draft_ids(bs)`` stages the draft ids the
  graph's fused draft head wrote.

Any condition outside those guards keeps the production path: prefill, mixed,
bs > 1, non-greedy, token constraints, logprobs, structured output, changed
block/SWA/draft-ring state or a graph replay failure recover cleanly to the
stock engine path.
"""

from __future__ import annotations

import gc
import logging

import numpy as np
import torch
import triton
from aiter.dist.parallel_state import get_tp_group, graph_capture
from triton.errors import TritonError

from atom.distributed.group_agreement import group_agree
from atom.distributed.pcp_utils import pcp_is_enabled
from atom.distributed.ulysses_sp import sp_is_enabled
from atom.model_engine.output_transfer import attach_host_mirror
from atom.model_engine.token_constraints import (
    has_constraints,
    prepare_token_constraints,
)
from atom.models import muse_draft_topk
from atom.models.muse_mono.v2.lm_head import _ensure_next_ids
from atom.mono.runtime.consensus import MonoUnsupported
from atom.spec_decode.drafter import aux_blocks
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import (
    Context,
    get_forward_context,
    reset_forward_context,
    set_forward_context,
)
from atom.utils.region_graph import ReqGraph, retain_eager_cache

from . import rings as ring_rt
from . import triton_ops as _triton_ops

logger = logging.getLogger("atom")

WHAT = "Muse mono decode"
_STEP_GRAPH_KEY = "unified_bs1_q8"
_CLEAN_GRAPH_KEY = "unified_bs1_q8_clean"
_MUSE_ARCH = "MuseSparkForConditionalGeneration"


def _triton(name):
    return _triton_ops.get(name)


def _slot_mapping_swa(attn_metadata):
    """The SWA slot mapping the attention builder hangs beside the metadata
    when the hybrid KV layout is on (``AttentionMetaData`` declares no such
    field)."""
    return getattr(attn_metadata, "slot_mapping_swa", None)


def _block_state_token(runner):
    """A hashable token for the live ``block_tables`` buffer's published revision."""
    buf = runner.forward_vars.get("block_tables")
    if buf is None:
        return None
    state = block_table_state(buf)
    published = state.published
    if published is None:
        return None
    gpu, key = published
    return (
        int(state.revision),
        int(gpu.data_ptr()),
        tuple(int(x) for x in key),
    )


def _tensor_sig(t):
    return (
        int(t.data_ptr()),
        t.dtype,
        tuple(int(x) for x in t.shape),
        tuple(int(x) for x in t.stride()),
    )


def _needed_pages_value(max_k, max_q, cols, ratio, page_tokens):
    """Pages this step's attention actually needs (no lookahead margin)."""
    full = int(cols) * int(ratio)
    page_tokens = int(page_tokens or 0)
    if page_tokens <= 0 or full <= 0:
        return max(full, 1)
    if isinstance(max_k, (int, np.integer)) and int(max_k) >= 0:
        q = int(max_q) if isinstance(max_q, (int, np.integer)) and int(max_q) > 0 else 0
        raw = (int(max_k) + q + 8 + page_tokens - 1) // page_tokens
        return max(1, min(full, raw))
    return full


def _meta_fused_ok(blocks, table, smap, pages_table, slot, buf, ratio, block_size):
    """Whether the page-expansion layout matches the persistent buffers."""
    if not isinstance(ratio, (int, np.integer)) or not isinstance(
        block_size, (int, np.integer)
    ):
        return False
    if ratio <= 0 or block_size <= 0:
        return False
    if not (blocks.is_cuda and table.is_cuda):
        return False
    if blocks.ndim != 2 or table.ndim != 2:
        return False
    rows, cols = blocks.shape
    if rows < 0 or cols <= 0:
        return False
    if blocks.dtype != torch.int32 or table.dtype != torch.int32:
        return False
    if table.shape[0] < rows or table.shape[1] < cols * ratio:
        return False
    if table.stride(1) != 1:
        return False
    if smap is not None and pages_table is not None:
        if not (smap.is_cuda and pages_table.is_cuda):
            return False
        if smap.dtype != torch.int32 or smap.ndim != 1 or smap.stride(0) != 1:
            return False
        if smap.numel() <= 0:
            return False
        if (
            pages_table.dtype != torch.int32
            or pages_table.ndim != 2
            or pages_table.shape[0] < rows
            or pages_table.shape[1] < cols * ratio
            or pages_table.stride(1) != 1
        ):
            return False
        if slot is not None:
            if buf is None:
                return False
            if not (
                slot.is_cuda
                and buf.is_cuda
                and slot.dtype == torch.int64
                and buf.dtype == torch.int64
                and slot.ndim == 1
                and slot.stride(0) == 1
                and buf.ndim == 1
                and buf.stride(0) == 1
            ):
                return False
            if buf.numel() <= 0 or buf.numel() < slot.numel():
                return False
    elif slot is not None:
        return False
    return True


def _v2_decode_skips_kv_indices(builder, running_bs, running_tokens, max_seqlen_q):
    """Whether this decode step runs on Muse's resident v2 mono runner, which
    reads page tables and forward vars but never ``kv_indices`` (read-only
    host attributes only)."""
    model_runner = builder.model_runner
    if model_runner.config.pipeline_parallel_size != 1:
        return False
    model = model_runner.model
    if (
        type(model).__name__ != "MonoDecodeModel"
        or type(model).__module__ != "atom.models.muse_mono._dispatch"
    ):
        return False
    mono = model._mono
    if mono is None or not mono.enabled:
        return False
    runner = mono.runner
    if runner is None:
        return False
    if (
        type(runner).__name__ != "MuseV2Runner"
        or type(runner).__module__ != "atom.models.muse_mono.v2.runner"
    ):
        return False
    rows = runner.rows
    if running_bs != 1 or max_seqlen_q != rows or running_tokens != rows:
        return False
    if builder._muse_page_tables is None:
        return False
    line = model.graphs.get((int(running_bs), int(max_seqlen_q)))
    return line is None or "path=mono" in str(line)


def _greedy_flags(batch):
    all_greedy = bool((batch.temperatures == 0).all())
    needs_noise = bool(batch.needs_independent_noise.any())
    return all_greedy, needs_noise


def _batch_context_len(batch):
    ctx_lens = batch.context_lens
    if ctx_lens.size != 1:
        raise ValueError("context_lens size != 1")
    return int(ctx_lens.item())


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
            and tuple(self.token_ids.shape) == (1, 8)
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


class MuseHostRuntime:
    """Host-side runtime for a Muse mono decode deployment: it owns the unified
    step graphs, the clean-step guard/shadows and the mapped-ring served handle."""

    def __init__(self, runner, mono_model):
        self.runner = runner
        self.mono = mono_model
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
        self._disabled = False
        self._recovering = False
        self._clean_md = None
        self._clean_spec_md = None
        self._adv_plan = None
        self._adv_runners = {}
        self._adv_warm_refs = None
        self._meta_plan = None
        self._draft_sig = None
        self._draft_head_fused = False
        self._meta_fused = False
        self._ring_cache = {}
        self._draft_alloc_pages = None
        self._reset_shadows()
        self.active = self._probe_deployment()

    # ------------------------------------------------------------------ setup

    def _probe_deployment(self):
        try:
            hf = self.runner.config.hf_config
            archs = tuple(hf.architectures or ())
            if _MUSE_ARCH not in archs:
                return False
            if self.mono is None:
                return False
            if (
                type(self.mono).__name__ != "MonoDecodeModel"
                or type(self.mono).__module__ != "atom.models.muse_mono._dispatch"
            ):
                return False
            mono = self.mono._mono
            if mono is None or not mono.enabled:
                return False
            dev = torch.device(self.runner.device)
            self._draft_alloc_pages = torch.zeros(1, dtype=torch.int32, device=dev)
            return True
        except (RuntimeError, TypeError, ValueError):
            logger.exception("muse host runtime init failed; production path only")
            return False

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
        # Any non-clean step may change the SWA map / page tables through the stock
        # builder: the next base step records its complete batch.swa_assign as the
        # new applied shadow (the scheduler re-emits the active window each step).
        self._swa_applied = {}
        self._swa_gen += 1

    def _draft_parts(self):
        drafter = self.drafter
        if drafter is None:
            raise RuntimeError("no draft model")
        dmodel = drafter.model
        if (
            type(dmodel).__name__ != "MonoDraftModel"
            or type(dmodel).__module__ != "atom.models.muse_mono.draft.dispatch"
        ):
            raise RuntimeError("draft model is not MonoDraftModel")
        inner = dmodel.model
        if inner is None or type(inner).__name__ != "MuseSparkDFlash2":
            raise RuntimeError("draft inner is not MuseSparkDFlash2")
        draft_runner = dmodel.graph_runner()
        if draft_runner is None:
            raise RuntimeError("draft mono runner unavailable")
        return dmodel, inner, draft_runner

    @staticmethod
    def _sig_of(t):
        return (
            int(t.data_ptr()),
            tuple(int(x) for x in t.shape),
            tuple(int(x) for x in t.stride()),
            str(t.dtype),
        )

    def _draft_outer_sig(self, verifier, head):
        """The fixed draft-step tensor signature the recorded draft launches bake (the DraftGraph pass's staged buffers, the block tables, the allocation pages and the verifier rows), or None."""
        _dmodel, _inner, _draft_runner = self._draft_parts()
        drafter = self.drafter
        if verifier is None or head is None:
            return None
        pass_ = drafter.block
        if pass_ is None:
            return None
        fv = self.runner.forward_vars
        block_tables = fv["draft_block_tables"][:1]
        anchor_positions = pass_.buffer("anchor_positions", 1)
        block_positions = drafter._blk_positions[:1]
        slots = drafter._blk_slots[:8].view(1, 8)
        ctx_lens = drafter._blk_ctx_lens[:1]
        alloc = self._draft_alloc_pages[:1]
        anchor_ids = pass_.buffer("anchor_ids", 1)
        next_ids = verifier.next_ids[:1]
        positions = fv["positions"].gpu[:8]
        anchors = verifier.spec_status[2]
        s = self._sig_of
        return (
            pass_.name,
            s(block_tables),
            s(anchor_positions),
            s(block_positions),
            s(slots),
            s(ctx_lens),
            s(alloc),
            s(next_ids),
            s(positions),
            s(anchors),
            s(anchor_ids),
            int(drafter._draft_entry_tokens),
            int(drafter._paged_pad_ctx_len),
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
        if not (
            draft_runner._graph_direct_taps
            and draft_runner._graph_direct_pos
            and draft_runner._graph_direct_slot
        ):
            return self._reject_clean("drafter:graph_direct")
        tap_src = tuple(int(p) for p in draft_runner._tap_src)
        if len(tap_src) != 5 or not all(tap_src):
            return self._reject_clean("drafter:tap_src")
        taps = aux_blocks(self.drafter)
        if tuple(int(b.data_ptr()) for b in taps) != tap_src:
            return self._reject_clean("drafter:tap_ptr")
        fv = self.runner.forward_vars
        if int(draft_runner._ctx_pos_src) != int(fv["positions"].gpu.data_ptr()):
            return self._reject_clean("drafter:ctx_pos_ptr")
        if int(draft_runner._ctx_slot_src) != int(
            fv["draft_ring_slots"].gpu.data_ptr()
        ):
            return self._reject_clean("drafter:ctx_slot_ptr")
        return True

    def _stage_draft_context(self, positions) -> bool:
        """Stage this step's target context rows into the draft kernel's fixed
        buffers through the draft wrapper (direct pointers, no copy), and arm
        nothing: the step's block-metadata launch writes ``ctx_n = 8``."""
        dmodel, _inner, _draft_runner = self._draft_parts()
        taps = aux_blocks(self.drafter)
        if len(taps) != 5:
            return False
        taps_sliced = [b[:8] for b in taps]
        slot_mapping = self.runner.forward_vars["draft_ring_slots"].gpu[:8]
        dmodel.write_context_kv(taps_sliced, positions, slot_mapping)
        return True

    # ------------------------------------------------------------------ Startup

    def startup(self, mono, input_ids, attn_metadata) -> None:
        if not self.active:
            return
        self._disabled = False
        self._clean_step_armed = False
        self._clean_graph_ok = False
        for graph in (self.step_graph, self.step_graph_clean):
            if graph is not None:
                graph.release_graphs()
        self.step_graph = None
        self._step_graph_meta = None
        self.step_graph_clean = None
        self._clean_graph_meta = None
        self._adv_plan = None
        self._meta_plan = None
        self._reset_shadows()
        try:
            head = self.runner.verify_head
            if not self._capture_ready(head, 8):
                logger.info("Muse mono unified step graphs not recorded: guard refused")
                return
            self._static_ok = True
            try:
                with retain_eager_cache(True):
                    self._record_graphs(input_ids, head)
            except (
                MonoUnsupported,
                RuntimeError,
                TritonError,
                AssertionError,
                ValueError,
                TypeError,
                KeyError,
            ):
                logger.exception(
                    "muse_mono: unified step graph capture failed; keeping production path"
                )
                self._release_graphs()
                self._static_ok = False
        finally:
            reset_forward_context()
        self.builder.reset_cache_after_capture()
        self._freeze_gc()

    @staticmethod
    def _freeze_gc():
        gc.collect()
        gc.freeze()

    def _release_graphs(self):
        for graph in (self.step_graph, self.step_graph_clean):
            if graph is not None:
                graph.release_graphs()
        self.step_graph = None
        self._step_graph_meta = None
        self.step_graph_clean = None
        self._clean_graph_meta = None
        self._clean_graph_ok = False

    def _capture_ready(self, head, max_q_len: int) -> bool:
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        try:
            if int(max_q_len) != 8:
                return False
            if runner.enforce_eager or runner.graphs_off:
                return False
            if runner.use_mrope:
                return False
            if runner.sp_mega_moe is not None:
                return False
            if runner._pp_last_async_out:
                return False
            if runner._tr_hybrid_active():
                return False
            if 1 not in runner.capture_sizes:
                return False
            config = runner.config
            if int(config.compilation_config.level or 0) == 1:
                return False
            parallel = config.parallel_config
            if int(parallel.data_parallel_size) != 1:
                return False
            if int(config.pipeline_parallel_size) != 1:
                return False
            if pcp_is_enabled() or sp_is_enabled():
                return False
            if config.enable_tbo or config.enable_tbo_decode:
                return False
            if config.kv_transfer_config:
                return False
            if int(config.decode_context_parallel_size or 1) != 1:
                return False
            dspark_cfg = config.dspark
            if dspark_cfg is not None and (
                dspark_cfg.confidence_schedule or dspark_cfg.ragged
            ):
                return False
            # mono target runner
            mono = self.mono._mono
            if mono is None or not mono.enabled:
                return False
            v2 = mono.runner
            if (
                v2 is None
                or type(v2).__name__ != "MuseV2Runner"
                or type(v2).__module__ != "atom.models.muse_mono.v2.runner"
                or int(v2.rows) != 8
                or not v2.prepare(8)
            ):
                return False
            # verify head (ours)
            if (
                head is None
                or type(head).__name__ != "MuseV2VerifyHead"
                or type(head).__module__ != "atom.models.muse_mono.v2.lm_head"
            ):
                return False
            if not head.ids_agree:
                return False
            if head.verifiers is None:
                return False
            if head.kernel_verify_pub is None:
                return False
            if not head._zero_sdma_enabled:
                return False
            if ring_rt.mapped_host_rings(head) is None:
                return False
            verifier = head.verifiers.of(8)
            input_ids_ref = (
                head.input_ids() if callable(head.input_ids) else head.input_ids
            )
            if input_ids_ref is None:
                return False
            fv = runner.forward_vars
            if int(input_ids_ref.data_ptr()) != int(fv["input_ids"].gpu.data_ptr()):
                return False
            if not head._fused_verify_pub_ready(8, verifier, input_ids_ref):
                return False
            # drafter + draft model/runner
            if drafter is None or not drafter.is_block_drafter:
                return False
            if drafter.lossless is not None:
                return False
            if drafter.verify_scheduler is not None:
                return False
            if drafter.context_kv_only:
                return False
            if int(drafter.mtp_k) != 7:
                return False
            if int(drafter.draft_tokens_per_seq) != 8:
                return False
            if not drafter._with_draft:
                return False
            if drafter._draft_is_dcp_sharded:
                return False
            if int(drafter._draft_entry_tokens) != int(runner.block_size):
                return False
            if (
                getattr(drafter, "_write_context", None)
                != drafter._write_window_state_context
            ):
                return False
            _dmodel, inner, draft_runner = self._draft_parts()
            if (
                type(draft_runner).__name__ != "MuseDraftRunner"
                or type(draft_runner).__module__ != "atom.models.muse_mono.draft.runner"
            ):
                return False
            if not draft_runner.fused_embed:
                return False
            tap_src = tuple(int(p) for p in draft_runner._tap_src)
            if len(tap_src) != 5 or not all(tap_src):
                return False
            if (
                int(draft_runner._ctx_pos_src) == 0
                or int(draft_runner._ctx_slot_src) == 0
            ):
                return False
            if int(draft_runner._ctx_pos_src) != int(fv["positions"].gpu.data_ptr()):
                return False
            if int(draft_runner._ctx_slot_src) != int(
                fv["draft_ring_slots"].gpu.data_ptr()
            ):
                return False
            taps = aux_blocks(drafter)
            if tuple(int(b.data_ptr()) for b in taps) != tap_src:
                return False
            sel = inner.candidate_selector
            if (
                sel.hidden_projection.bias is not None
                or sel.predecessor_codebook is None
                or sel.successor_codebook is None
            ):
                return False
            # attention metadata builder and persistent SWA/page buffers
            if builder is None:
                return False
            if not builder._swa_hybrid:
                return False
            if builder._has_sparse_attention:
                return False
            if int(builder.block_size or 0) in (256, 1024):
                return False
            if int(builder.block_ratio or 0) <= 0:
                return False
            if (
                builder._muse_page_tables is None
                or builder._muse_page_tables_swa is None
                or builder._swa_map is None
            ):
                return False
            if builder._swa_slots is None:
                builder._swa_slot_buffer(None)
            if builder._swa_slots is None:
                return False
            owner = builder.state_owner
            window = owner.window if owner is not None else None
            if owner is None or window is None or not owner.has_pool:
                return False
            if owner.model_runner is not runner:
                return False
            if int(window.ring_blocks) <= 0 or int(window.ring_tokens) <= 0:
                return False
            if (
                type(builder).commit_speculative_state.__qualname__
                != "AttentionMetadataBuilder.commit_speculative_state"
            ):
                return False
            if builder._dense_decode_metadata_read and not _v2_decode_skips_kv_indices(
                builder, 1, 8, 8
            ):
                return False
            # forward vars needed by the draft metadata and step-advance launches
            need = (
                "input_ids",
                "positions",
                "context_lens",
                "slot_mapping",
                "kv_indptr",
                "block_tables",
                "draft_ring_slots",
                "draft_ring_starts",
            )
            if any(name not in fv for name in need):
                return False
            if not isinstance(fv.get("draft_block_tables"), torch.Tensor):
                return False
            tp = runner.tokenID_processor
            if not tp.is_deferred_out:
                return False
            if tp.is_pipeline_parallel:
                return False
            # the DraftGraph pass storage the block-metadata plan writes anchors into
            pass_ = drafter.block
            if pass_ is None or not pass_.capture_epilogue:
                return False
            if not pass_.is_captured(1):
                return False
            try:
                pass_.buffer("anchor_ids", 1)
                pass_.buffer("anchor_positions", 1)
            except (AssertionError, KeyError, IndexError, RuntimeError):
                return False
            return True
        except (AttributeError, RuntimeError):
            logger.exception("Muse mono step graph guard failed")
            return False

    def _make_build_step(self, builder, runner):
        def build_step(bs=1, max_q_len=None):
            q = (
                int(runner.forward_vars["max_qlen"])
                if max_q_len is None
                else int(max_q_len)
            )
            runner.h2d_owner.begin()
            try:
                builder.publish_query_metadata(
                    np.full(bs, q, dtype=np.int32), bs, bs * q, None
                )
                runner.forward_vars["positions"].np[: bs * q] = (
                    np.arange(bs * q, dtype=np.int64) % q
                )
                built = builder.build_for_cudagraph_capture(
                    bs=bs, decode_ubatch_slices=None
                )
                context = built[1]
                batch_info = runner.forward_vars["batch_info"]
                batch_info.np[:] = (context.scheduled_bs, context.scheduled_tokens, 0)
                batch_info.copy_to_gpu()
                context.scheduled_tokens_gpu = batch_info.gpu[1:2]
                runner.h2d_owner.finish()
            except BaseException:
                try:
                    runner.h2d_owner.finish()
                except RuntimeError:
                    logger.exception(
                        "muse host: failed to seal H2D owner after startup build error"
                    )
                    runner.h2d_owner.fail()
                raise
            return built

        return build_step

    @staticmethod
    def _set_unified_step_context(context):
        context.is_prefill = False
        context.is_draft = False
        context.is_dummy_run = False
        context.scheduled_bs = 1
        context.running_bs = 1
        context.scheduled_tokens = 8
        context.running_tokens = 8
        context.running_tokens_are_unified = True

    def _build_draft_meta_plan(self, verifier, positions):
        """Frozen block-metadata launch plan over the persistent step buffers: the fused lm-head verify tail writes it when available, else a separate ``_muse_block_meta_kernel`` launch uses it."""
        drafter = self.drafter
        _dmodel, inner, draft_runner = self._draft_parts()
        pass_ = drafter.block
        if pass_ is None:
            return None
        fv = self.runner.forward_vars
        next_ids = _ensure_next_ids(verifier)[:1]
        rows = verifier.spec_status[2]
        anchor_ids = pass_.buffer("anchor_ids", 1)
        anchor_positions = pass_.buffer("anchor_positions", 1)
        block_tables = fv["draft_block_tables"][:1]
        alloc = self._draft_alloc_pages[:1]
        block_positions = drafter._blk_positions[:1]
        slots = drafter._blk_slots[:8].view(1, 8)
        ctx_lens = drafter._blk_ctx_lens[:1]
        ctx_n = draft_runner.ctx_n_tensor()
        entry_tokens = int(drafter._draft_entry_tokens)
        pad_ctx_len = int(drafter._paged_pad_ctx_len)
        vocab_max = int(inner.vocab_size) - 1
        # static-buffer contract (same layout the kernel and fused tail read)
        if (
            not isinstance(block_tables, torch.Tensor)
            or block_tables.dim() != 2
            or block_tables.dtype != torch.int32
            or block_tables.stride(1) != 1
            or block_tables.shape[0] < 1
            or block_tables.shape[1] <= 0
        ):
            return None
        if (
            not isinstance(block_positions, torch.Tensor)
            or block_positions.dim() != 2
            or block_positions.dtype != torch.int64
            or tuple(block_positions.shape) != (1, 8)
            or int(block_positions.stride(0)) != 8
            or int(block_positions.stride(1)) != 1
        ):
            return None
        if (
            not isinstance(slots, torch.Tensor)
            or slots.dtype != torch.int64
            or tuple(slots.shape) != (1, 8)
            or int(slots.stride(0)) != 8
            or int(slots.stride(1)) != 1
        ):
            return None
        if (
            not isinstance(anchor_ids, torch.Tensor)
            or anchor_ids.dim() != 1
            or anchor_ids.dtype != torch.int32
            or anchor_ids.stride(0) != 1
            or anchor_ids.shape[0] < 1
        ):
            return None
        if (
            not isinstance(anchor_positions, torch.Tensor)
            or anchor_positions.dim() != 1
            or anchor_positions.dtype != torch.int64
            or anchor_positions.stride(0) != 1
            or anchor_positions.shape[0] < 1
        ):
            return None
        if (
            not isinstance(ctx_lens, torch.Tensor)
            or ctx_lens.dtype != torch.int32
            or ctx_lens.dim() != 1
            or ctx_lens.stride(0) != 1
            or ctx_lens.shape[0] < 1
        ):
            return None
        if (
            not isinstance(alloc, torch.Tensor)
            or alloc.dim() != 1
            or alloc.dtype != torch.int32
            or alloc.stride(0) != 1
            or alloc.shape[0] < 1
        ):
            return None
        if (
            not isinstance(next_ids, torch.Tensor)
            or next_ids.dim() != 1
            or next_ids.dtype != torch.int32
            or next_ids.stride(0) != 1
            or next_ids.shape[0] < 1
        ):
            return None
        if (
            not isinstance(positions, torch.Tensor)
            or positions.dim() != 1
            or positions.dtype != torch.int64
            or positions.stride(0) != 1
            or positions.shape[0] <= 0
        ):
            return None
        if (
            not isinstance(rows, torch.Tensor)
            or rows.dim() != 1
            or rows.dtype not in (torch.int32, torch.int64)
            or rows.stride(0) != 1
            or rows.shape[0] < 1
        ):
            return None
        if (
            not isinstance(ctx_n, torch.Tensor)
            or ctx_n.dtype != torch.int32
            or ctx_n.numel() != 1
        ):
            return None
        if entry_tokens <= 0 or vocab_max < 0:
            return None
        if int(next_ids.data_ptr()) != int(_ensure_next_ids(verifier).data_ptr()):
            return None
        if int(rows.data_ptr()) != int(verifier.spec_status.data_ptr()) + 8:
            return None
        if int(positions.data_ptr()) != int(
            self.runner.forward_vars["positions"].gpu.data_ptr()
        ):
            return None
        return {
            "running_bs": 1,
            "T": 8,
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
        _triton("_muse_block_meta_kernel")[(plan["running_bs"],)](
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
            num_warps=1,
        )
        return True

    def _draft_head_fallback(self, flat, hidden, selector, inner, anchor_ids):
        """The unfused head tail: per-shard top-k, transform and candidate walk."""
        b, n_pred = 1, 7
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
        b, num_draft = 1, 8
        hidden = draft_out.view(b, num_draft, -1)[:, 1:].contiguous()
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
        b, num_draft = 1, 8
        hidden = draft_out.view(b, num_draft, -1)[:, 1:].contiguous()
        flat = hidden.reshape(-1, hidden.shape[-1])
        selector = inner.candidate_selector
        try:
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
        except (RuntimeError, TritonError):
            logger.debug("muse_mono: fused draft head unavailable", exc_info=True)
        self._draft_head_fused = False
        return self._draft_head_fallback(flat, hidden, selector, inner, anchor_ids)

    # ----------------------------------------------------------- step-advance plan

    @staticmethod
    def _adv_tensor_sig(t):
        return (
            int(t.data_ptr()),
            t.dtype,
            tuple(int(x) for x in t.shape),
            tuple(int(x) for x in t.stride()),
        )

    def _adv_scalars(self):
        runner = self.runner
        builder = self.builder
        fv = runner.forward_vars
        window = builder.state_owner.window
        blocks = fv["block_tables"].gpu
        ring_starts = fv["draft_ring_starts"].gpu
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
        builder = self.builder
        fv = self.runner.forward_vars
        return (
            verifier.spec_status,
            verifier.next_ids,
            head._tk_drafts,
            fv["input_ids"].gpu,
            fv["positions"].gpu,
            fv["context_lens"].gpu,
            fv["slot_mapping"].gpu,
            fv["kv_indptr"].gpu,
            builder._swa_slots,
            fv["draft_ring_slots"].gpu,
            fv["block_tables"].gpu,
            builder._swa_map,
            self._draft_alloc_pages[:1],
            fv["draft_ring_starts"].gpu,
        )

    def _make_adv_plan(self, verifier, head):
        """Frozen step-advance ``_muse_device_step_advance_kernel`` launch plan, or None when a static buffer/layout/scalar is off."""
        if verifier is None or head is None:
            return None
        runner = self.runner
        builder = self.builder
        fv = runner.forward_vars
        owner = builder.state_owner
        if owner is None:
            return None
        window = owner.window
        smap = builder._swa_map
        slots = builder._swa_slots
        if any(x is None for x in (window, smap, slots)):
            return None
        need = (
            "input_ids",
            "positions",
            "context_lens",
            "slot_mapping",
            "kv_indptr",
            "block_tables",
            "draft_ring_slots",
            "draft_ring_starts",
        )
        if any(name not in fv for name in need):
            return None
        spec = verifier.spec_status
        nxt = verifier.next_ids
        tk = head._tk_drafts
        if spec is None or nxt is None or tk is None:
            return None
        input_ids = fv["input_ids"].gpu
        positions = fv["positions"].gpu
        context_lens = fv["context_lens"].gpu
        slot_mapping = fv["slot_mapping"].gpu
        kv_indptr = fv["kv_indptr"].gpu
        blocks = fv["block_tables"].gpu
        ring_slots = fv["draft_ring_slots"].gpu
        ring_starts = fv["draft_ring_starts"].gpu
        alloc = self._draft_alloc_pages[:1]
        if (
            not isinstance(spec, torch.Tensor)
            or spec.dtype != torch.int32
            or spec.numel() < 3
            or not spec.is_contiguous()
        ):
            return None
        if (
            not isinstance(nxt, torch.Tensor)
            or nxt.dtype != torch.int32
            or nxt.numel() < 1
            or not nxt.is_contiguous()
        ):
            return None
        if (
            not isinstance(tk, torch.Tensor)
            or tk.dtype != torch.int64
            or tk.numel() < 7
            or not tk.is_contiguous()
        ):
            return None

        def _ok1d(t, dtype, n):
            return (
                isinstance(t, torch.Tensor)
                and t.dtype == dtype
                and t.ndim == 1
                and int(t.stride(0)) == 1
                and int(t.numel()) >= n
            )

        if not _ok1d(input_ids, torch.int32, 8):
            return None
        if not _ok1d(positions, torch.int64, 8):
            return None
        if not _ok1d(context_lens, torch.int32, 1):
            return None
        if not _ok1d(slot_mapping, torch.int64, 8):
            return None
        if not _ok1d(kv_indptr, torch.int32, 2):
            return None
        if not _ok1d(slots, torch.int64, 8):
            return None
        if not _ok1d(ring_slots, torch.int64, 8):
            return None
        if not _ok1d(alloc, torch.int32, 1):
            return None
        if not _ok1d(smap, torch.int32, 1):
            return None
        if (
            not isinstance(blocks, torch.Tensor)
            or blocks.dtype != torch.int32
            or blocks.ndim != 2
            or int(blocks.shape[0]) < 1
            or int(blocks.shape[1]) < 1
            or int(blocks.stride(1)) != 1
        ):
            return None
        if (
            not isinstance(ring_starts, torch.Tensor)
            or ring_starts.dtype != torch.int32
            or ring_starts.ndim != 2
            or int(ring_starts.shape[1]) < 2
            or int(ring_starts.stride(1)) != 1
            or int(ring_starts.shape[0]) < 1
        ):
            return None
        scalars = self._adv_scalars()
        if min(scalars) <= 0:
            return None
        args = (
            spec,
            nxt,
            tk,
            input_ids,
            positions,
            context_lens,
            slot_mapping,
            kv_indptr,
            slots,
            ring_slots,
            blocks,
            smap,
            alloc,
            ring_starts,
            *scalars,
        )
        ts = self._adv_tensor_sig
        tensors = args[:14]
        sig = tuple(ts(t) for t in tensors) + tuple(scalars)
        return {
            "kernel": _triton("_muse_device_step_advance_kernel"),
            "grid": (1, 1, 1),
            "args": args,
            "kwargs": {"T": 8, "num_warps": 1},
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
        return tuple(self._adv_tensor_sig(t) for t in tensors) + tuple(scalars)

    @staticmethod
    def _adv_compile_key(plan):
        kwargs = plan["kwargs"]
        static = (kwargs.get("T"), kwargs.get("num_warps"))
        dtypes = tuple(
            a.dtype if isinstance(a, torch.Tensor) else None for a in plan["args"]
        )
        return (id(plan["kernel"]), (1, 1, 1), static, dtypes)

    def _warm_adv_plan(self, plan):
        """Compile the step-advance kernel on safe scratch buffers before graph capture (never a JIT compile inside a capture). Returns the cached compiled runner, or None on failure."""
        if plan is None:
            return None
        try:
            key = self._adv_compile_key(plan)
            runners = self._adv_runners
            if key in runners:
                return runners[key]
            dev = self.device

            def _z(n, dtype):
                return torch.zeros(n, dtype=dtype, device=dev)

            scalars_list = [int(a) for a in plan["args"][14:]]
            real_bt_cols = int(scalars_list[1]) if len(scalars_list) > 1 else 2
            scratch_bt_cols = max(2, real_bt_cols, 16)
            if len(scalars_list) > 0:
                scalars_list[0] = scratch_bt_cols
            if len(scalars_list) > 1:
                scalars_list[1] = scratch_bt_cols
            scalars = tuple(scalars_list)
            scratch_args = (
                _z(3, torch.int32),
                _z(1, torch.int32),
                _z(7, torch.int64),
                _z(8, torch.int32),
                _z(8, torch.int64),
                _z(1, torch.int32),
                _z(8, torch.int64),
                _z(2, torch.int32),
                _z(8, torch.int64),
                _z(8, torch.int64),
                torch.zeros((1, scratch_bt_cols), dtype=torch.int32, device=dev),
                _z(1, torch.int32),
                _z(1, torch.int32),
                torch.zeros((1, 2), dtype=torch.int32, device=dev),
            ) + scalars
            # Keep the scratch tensors alive until the warm launch retires:
            # Triton launches through the raw current stream, which the torch
            # caching allocator does not see.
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

    # ------------------------------------------------------------ graph records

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

    def _record_graphs(self, input_ids, head) -> None:
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        mono = self.mono
        fv = runner.forward_vars
        v2_runner = mono._mono.runner
        if v2_runner is None:
            raise RuntimeError("MuseV2Runner unavailable")
        verifier = head.verifiers.of(8)
        _ensure_next_ids(verifier)
        input_ids_ref = head.input_ids() if callable(head.input_ids) else head.input_ids
        rings_now = ring_rt.mapped_host_rings(head)
        outputs = fv["outputs"]
        dmodel, inner, draft_runner = self._draft_parts()
        pass_ = drafter.block
        anchor_ids = pass_.buffer("anchor_ids", 1)
        block_positions = drafter._blk_positions[:1]
        slots_flat = drafter._blk_slots[:8]
        ctx_lens = drafter._blk_ctx_lens[:1]
        draft_block_tables = fv["draft_block_tables"][:1]
        build_step = self._make_build_step(builder, runner)
        self._draft_alloc_pages.fill_(1)
        runner.running_tokens_per_dp_rank.fill(8)

        def _capture_body(positions, meta_plan, clean_plan):
            runner.h2d_owner.check_sealed()
            if clean_plan is not None and not self._launch_adv_plan(clean_plan):
                raise RuntimeError("step-advance launch failed in capture")
            out = v2_runner.forward(input_ids_ref[:8], positions)
            dst = outputs[:8]
            if ring_rt.output_copy_needed(out, dst):
                dst.copy_(out)
            meta_fused = head.launch_lm_head_and_verify_pub(
                outputs[:8],
                verifier,
                input_ids_ref,
                draft_arm=True,
                meta_plan=meta_plan,
            )
            if not meta_fused:
                self._launch_block_meta(meta_plan)
            draft_out = draft_runner.backbone(
                anchor_ids,
                block_positions.view(-1),
                slots_flat,
                ctx_lens,
                draft_block_tables,
            )
            self._launch_draft_head(draft_out, anchor_ids, inner, head, capture=True)

        # ---- base graph: eager warmup of one complete step ----
        attn_metadata, context = build_step(bs=1)
        if int(attn_metadata.max_seqlen_q or 0) != 8:
            raise RuntimeError("unified step graph: build_step max_seqlen_q != 8")
        positions = context.positions
        set_forward_context(
            attn_metadata=attn_metadata,
            atom_config=runner.config,
            context=context,
            running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
            ubatch_slices=None,
            in_hipgraph=True,
        )
        self._set_unified_step_context(context)
        meta_plan = self._build_draft_meta_plan(verifier, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph: block metadata plan unavailable")
        self._meta_plan = meta_plan

        # eager warmup
        out = v2_runner.forward(input_ids_ref[:8], positions)
        dst = outputs[:8]
        if ring_rt.output_copy_needed(out, dst):
            dst.copy_(out)
        if not self._stage_draft_context(positions):
            raise RuntimeError("unified step graph: draft context staging failed")
        head.launch_lm_head_and_verify_pub(
            outputs[:8], verifier, input_ids_ref, draft_arm=True
        )
        verified = head.bookkeeping_verify_pub(verifier)
        builder.commit_speculative_state(attn_metadata, verified.spec_status[2])
        self._launch_block_meta(meta_plan)
        draft_out = draft_runner.backbone(
            anchor_ids,
            block_positions.view(-1),
            slots_flat,
            ctx_lens,
            draft_block_tables,
        )
        self._warm_draft_head(draft_out, anchor_ids, inner, head)
        dmodel.note_step_ran()
        probe = head._fused_lm_head_verify_pub_args(
            outputs[:8],
            verifier,
            input_ids_ref,
            draft_arm=True,
            meta_plan=meta_plan,
        )
        self._meta_fused = bool(
            probe is not None
            and int(probe.meta.flags) & 1
            and head.kernel_lm_head_verify_pub is not None
        )
        if self._draft_head_fused:
            head._packed_proj(inner.candidate_selector.hidden_projection.weight)
        base_md = attn_metadata

        # ---- capture: rebuild target metadata fresh ----
        head._last_pub_seq = None
        attn_metadata, context = build_step(bs=1)
        if int(attn_metadata.max_seqlen_q or 0) != 8:
            raise RuntimeError("unified step graph capture: max_seqlen_q != 8")
        positions = context.positions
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
        slot_mapping_swa = _slot_mapping_swa(attn_metadata)
        capture_meta = {
            "verifier": verifier,
            "input_ids_ptr": int(input_ids_ref.data_ptr()),
            "verify_ring": int(rings_now.verify_ring),
            "draft_ring": int(rings_now.draft_ring),
            "out_ptr": int(verifier.out.data_ptr()),
            "spec_ptr": int(verifier.spec_status.data_ptr()),
            "next_ptr": int(verifier.next_ids.data_ptr()),
            "launches_ptr": int(verifier.launches.data_ptr()),
            "row_ids_ptr": int(head.row_ids.data_ptr()),
            "scratch_ptr": int(head.scratch.data_ptr()),
            "positions_ptr": int(positions.data_ptr()),
            "outputs_ptr": int(outputs.data_ptr()),
            "slot_mapping_ptr": int(attn_metadata.slot_mapping.data_ptr()),
            "block_tables_ptr": int(attn_metadata.block_tables.data_ptr()),
            "context_lens_ptr": int(attn_metadata.context_lens.data_ptr()),
            "slot_mapping_swa_ptr": (
                int(slot_mapping_swa.data_ptr())
                if slot_mapping_swa is not None
                else None
            ),
        }
        meta_plan = self._build_draft_meta_plan(verifier, positions)
        if meta_plan is None:
            raise RuntimeError("unified step graph capture: meta plan unavailable")
        self._meta_plan = meta_plan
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

        graph = ReqGraph()
        gc.collect()
        gc.disable()
        try:
            with graph_capture():
                graph.record(
                    lambda: _capture_body(positions, meta_plan, None),
                    key=_STEP_GRAPH_KEY,
                )
        finally:
            gc.enable()
            gc.collect()
        head._last_pub_seq = None
        self.step_graph = graph
        self._step_graph_meta = capture_meta
        if int(runner.rank) == 0:
            logger.info(
                "muse_mono: unified step graph recorded (bs=1, q=8), SC_PUB_SEQ=%d",
                int(head._pub_seq),
            )

        # ---- clean graph: device step advance + target/draft step ----
        clean_ok, clean_reason = self._record_clean_graph(
            head,
            verifier,
            input_ids_ref,
            outputs,
            draft_runner,
            inner,
            dmodel,
            build_step,
            capture_meta,
        )
        if not clean_ok:
            logger.info("%s", clean_reason)
        if not self._agree_clean_graph_recorded():
            if self.step_graph_clean is not None:
                self.step_graph_clean.release_graphs()
            self.step_graph_clean = None
            self._clean_graph_meta = None
            self._adv_plan = None
        self._clean_graph_ok = bool(clean_ok and self.step_graph_clean is not None)
        if self._clean_graph_ok:
            self._clean_md = base_md
            try:
                lengths = np.array([8], dtype=np.int32)
                cu = np.array([8], dtype=np.int32)
                owner = runner.h2d_owner
                tgroup = runner.h2d_groups["token_inputs"]
                owner.begin()
                try:
                    spec_indices = drafter.prepare_spec_decode_indices(
                        lengths, cu, tgroup
                    )
                    tgroup.publish()
                    self._clean_spec_md = drafter.calc_spec_decode_metadata(
                        input_ids_ref[:8], spec_indices
                    )
                finally:
                    owner.finish()
            except (RuntimeError, ValueError, TypeError):
                logger.exception(
                    "muse host: clean spec metadata build failed; clean path disabled"
                )
                self._clean_graph_ok = False

    def _record_clean_graph(
        self,
        head,
        verifier,
        input_ids_ref,
        outputs,
        draft_runner,
        inner,
        dmodel,
        build_step,
        capture_meta,
    ):
        """Record the clean-step graph (device step advance + target/draft step). Returns ``(ok, reason)`` without any collective, so every rank reaches the TP agreement afterwards."""
        runner = self.runner
        builder = self.builder
        drafter = self.drafter
        v2_runner = self.mono._mono.runner
        if v2_runner is None:
            return (
                False,
                "muse_mono: clean step graph skipped: MuseV2Runner unavailable",
            )
        fv = runner.forward_vars
        pass_ = drafter.block
        anchor_ids = pass_.buffer("anchor_ids", 1)
        block_positions = drafter._blk_positions[:1]
        slots_flat = drafter._blk_slots[:8]
        ctx_lens = drafter._blk_ctx_lens[:1]
        draft_block_tables = fv["draft_block_tables"][:1]
        clean_plan = None
        clean_graph = None

        def _capture_body(positions, meta_plan, plan):
            runner.h2d_owner.check_sealed()
            if plan is not None and not self._launch_adv_plan(plan):
                raise RuntimeError("step-advance launch failed in capture")
            out = v2_runner.forward(input_ids_ref[:8], positions)
            dst = outputs[:8]
            if ring_rt.output_copy_needed(out, dst):
                dst.copy_(out)
            meta_fused = head.launch_lm_head_and_verify_pub(
                outputs[:8],
                verifier,
                input_ids_ref,
                draft_arm=True,
                meta_plan=meta_plan,
            )
            if not meta_fused:
                self._launch_block_meta(meta_plan)
            draft_out = draft_runner.backbone(
                anchor_ids,
                block_positions.view(-1),
                slots_flat,
                ctx_lens,
                draft_block_tables,
            )
            self._launch_draft_head(draft_out, anchor_ids, inner, head, capture=True)

        try:
            head._last_pub_seq = None
            attn_metadata, context = build_step(bs=1)
            if int(attn_metadata.max_seqlen_q or 0) != 8:
                raise RuntimeError("clean graph capture: build_step max_seqlen_q != 8")
            positions = context.positions
            self._draft_alloc_pages.fill_(1)
            set_forward_context(
                attn_metadata=attn_metadata,
                atom_config=runner.config,
                context=context,
                running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
                ubatch_slices=None,
                in_hipgraph=True,
            )
            base_meta = self._step_graph_meta or {}
            clean_slot_swa = _slot_mapping_swa(attn_metadata)
            if (
                int(attn_metadata.slot_mapping.data_ptr())
                != int(base_meta.get("slot_mapping_ptr", -1))
                or int(attn_metadata.block_tables.data_ptr())
                != int(base_meta.get("block_tables_ptr", -1))
                or int(attn_metadata.context_lens.data_ptr())
                != int(base_meta.get("context_lens_ptr", -1))
                or int(positions.data_ptr()) != int(base_meta.get("positions_ptr", -1))
                or (clean_slot_swa is None)
                != (base_meta.get("slot_mapping_swa_ptr") is None)
                or (
                    clean_slot_swa is not None
                    and int(clean_slot_swa.data_ptr())
                    != int(base_meta.get("slot_mapping_swa_ptr", -1))
                )
            ):
                raise RuntimeError(
                    "clean graph capture: rebuilt metadata pointers drift"
                )
            self._set_unified_step_context(context)
            meta_plan = self._build_draft_meta_plan(verifier, positions)
            if meta_plan is None:
                return (
                    False,
                    "muse_mono: clean step graph skipped: meta plan unavailable",
                )
            clean_plan = self._make_adv_plan(verifier, head)
            if clean_plan is None:
                return (
                    False,
                    "muse_mono: clean step graph skipped: step-advance plan unavailable",
                )
            if self._warm_adv_plan(clean_plan) is None:
                return (
                    False,
                    "muse_mono: clean step graph skipped: step-advance warm compile failed",
                )
            clean_sig = self._draft_outer_sig(verifier, head)
            if clean_sig is None or clean_sig != self._draft_sig:
                raise RuntimeError("clean graph capture: draft signature drift")
            if not self._stage_draft_context(positions):
                raise RuntimeError("clean graph capture: draft context staging failed")
            if not dmodel.take_graph_step():
                raise RuntimeError("clean graph capture: draft hand-off unavailable")
            clean_graph = ReqGraph()
            gc.collect()
            gc.disable()
            try:
                with graph_capture():
                    clean_graph.record(
                        lambda: _capture_body(positions, meta_plan, clean_plan),
                        key=_CLEAN_GRAPH_KEY,
                    )
            finally:
                gc.enable()
                gc.collect()
            head._last_pub_seq = None
            self.step_graph_clean = clean_graph
            cmeta = dict(capture_meta)
            cmeta.update(
                {
                    "tk_drafts_ptr": int(head._tk_drafts.data_ptr()),
                    "spec_status_ptr": int(verifier.spec_status.data_ptr()),
                    "next_ids_ptr": int(verifier.next_ids.data_ptr()),
                    "kv_indptr_ptr": int(fv["kv_indptr"].gpu.data_ptr()),
                    "draft_ring_slots_ptr": int(fv["draft_ring_slots"].gpu.data_ptr()),
                    "draft_ring_starts_ptr": int(
                        fv["draft_ring_starts"].gpu.data_ptr()
                    ),
                    "draft_alloc_pages_ptr": int(self._draft_alloc_pages.data_ptr()),
                    "smap_ptr": int(builder._swa_map.data_ptr()),
                }
            )
            self._clean_graph_meta = cmeta
            self._adv_plan = clean_plan
            if int(runner.rank) == 0:
                logger.info(
                    "muse_mono: clean step graph recorded (bs=1, q=8), SC_PUB_SEQ=%d",
                    int(head._pub_seq),
                )
            return True, ""
        except Exception:
            # Collective-safety boundary: every TP rank must return here to
            # reach ``_agree_clean_graph_recorded`` together, whatever failed.
            logger.exception(
                "muse_mono: clean step graph capture failed; keeping base graph"
            )
            if clean_graph is not None:
                clean_graph.release_graphs()
            self.step_graph_clean = None
            self._clean_graph_meta = None
            self._adv_plan = None
            return False, "muse_mono: clean step graph failed during capture"

    # ----------------------------------------------------------- shadow helpers

    def _live_pointers_ok(self, md, verifier, head, clean) -> bool:
        meta = self._step_graph_meta or {}
        cmeta = (self._clean_graph_meta if clean else meta) or {}
        if not meta or not cmeta:
            return self._reject_clean("meta")
        rings_now = ring_rt.mapped_host_rings(head)
        if rings_now is None or rings_now.closed:
            return self._reject_clean("rings")
        if int(rings_now.verify_ring) != int(meta.get("verify_ring", -1)) or int(
            rings_now.draft_ring
        ) != int(meta.get("draft_ring", -1)):
            return self._reject_clean("ring_ptr")
        iid = head.input_ids() if callable(head.input_ids) else head.input_ids
        if iid is None or int(iid.data_ptr()) != int(meta.get("input_ids_ptr", -1)):
            return self._reject_clean("input_ids_ptr")
        fv = self.runner.forward_vars
        if clean:
            positions = fv["positions"].gpu[:8]
        else:
            ctx = get_forward_context().context
            positions = ctx.positions if ctx is not None else None
        checks = (
            ("out_ptr", verifier.out if verifier is not None else None),
            ("spec_ptr", verifier.spec_status if verifier is not None else None),
            ("next_ptr", verifier.next_ids if verifier is not None else None),
            ("launches_ptr", verifier.launches if verifier is not None else None),
            ("row_ids_ptr", head.row_ids),
            ("scratch_ptr", head.scratch),
            ("positions_ptr", positions),
            ("outputs_ptr", fv.get("outputs")),
        )
        for key, tensor in checks:
            if tensor is None or int(tensor.data_ptr()) != int(cmeta.get(key, -1)):
                return self._reject_clean(f"ptr:{key}")
        if md is None:
            return self._reject_clean("md")
        for tensor, key in (
            (md.slot_mapping, "slot_mapping_ptr"),
            (md.block_tables, "block_tables_ptr"),
            (md.context_lens, "context_lens_ptr"),
        ):
            if tensor is None or int(tensor.data_ptr()) != int(meta.get(key, -1)):
                return self._reject_clean(f"md:{key}")
        swa = _slot_mapping_swa(md)
        exp_swa = meta.get("slot_mapping_swa_ptr")
        if exp_swa is None:
            if swa is not None:
                return self._reject_clean("md:slot_mapping_swa")
        elif swa is None or int(swa.data_ptr()) != int(exp_swa):
            return self._reject_clean("md:slot_mapping_swa_ptr")
        if clean:
            tk = head._tk_drafts
            if tk is None or int(tk.data_ptr()) != int(cmeta.get("tk_drafts_ptr", -1)):
                return self._reject_clean("tk_drafts_ptr")
            if int(verifier.spec_status.data_ptr()) != int(
                cmeta.get("spec_status_ptr", -1)
            ):
                return self._reject_clean("spec_status_ptr")
            if int(verifier.next_ids.data_ptr()) != int(cmeta.get("next_ids_ptr", -1)):
                return self._reject_clean("next_ids_ptr")
            for key, name, holder in (
                ("kv_indptr_ptr", "kv_indptr", fv["kv_indptr"]),
                ("draft_ring_slots_ptr", "draft_ring_slots", fv["draft_ring_slots"]),
                (
                    "draft_ring_starts_ptr",
                    "draft_ring_starts",
                    fv["draft_ring_starts"],
                ),
            ):
                gpu = holder.gpu
                if int(gpu.data_ptr()) != int(cmeta.get(key, -1)):
                    return self._reject_clean(f"ptr:{name}")
            if int(self._draft_alloc_pages.data_ptr()) != int(
                cmeta.get("draft_alloc_pages_ptr", -1)
            ):
                return self._reject_clean("ptr:draft_alloc_pages")
            if int(self.builder._swa_map.data_ptr()) != int(cmeta.get("smap_ptr", -1)):
                return self._reject_clean("ptr:smap")
        return True

    def _ring_key(self):
        owner = self.builder.state_owner
        if owner is None or not owner.has_pool:
            return None
        window = owner.window
        fv = self.runner.forward_vars
        starts = fv.get("draft_ring_starts")
        table = fv.get("draft_block_tables")
        if starts is None or not isinstance(table, torch.Tensor):
            return None
        rows = starts.gpu[:1]
        tab = table[:1]
        if rows.ndim != 2 or rows.shape[1] != 2 or tab.ndim != 2:
            return None
        if rows.shape[0] != tab.shape[0] or tab.shape[0] < 1:
            return None
        if rows.dtype != torch.int32 or tab.dtype != torch.int32:
            return None
        if rows.stride(1) != 1 or tab.stride(1) != 1:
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
        fv = runner.forward_vars
        table = builder._muse_page_tables
        pages_table = builder._muse_page_tables_swa
        smap = builder._swa_map
        buf = builder._swa_slots
        if any(x is None for x in (table, pages_table, smap, buf)):
            return self._reject_clean("contract:smap_table")
        try:
            blocks_full = fv["block_tables"].gpu
            blocks_view = blocks_full[:1]
            slot = fv["slot_mapping"].gpu[:8]
            ratio = int(builder.block_ratio)
            cols = int(blocks_full.shape[1])
            page_tokens = int(builder.block_size)
            block_size = int(runner.block_size)
            if not _meta_fused_ok(
                blocks_view, table, smap, pages_table, slot, buf, ratio, block_size
            ):
                return self._reject_clean("contract:meta_fused")
            if (
                int(shadow.get("table", -1)) != int(table.data_ptr())
                or int(shadow.get("swap", -1)) != int(pages_table.data_ptr())
                or int(shadow.get("smap", -1)) != int(smap.data_ptr())
                or int(shadow.get("slot_buf", -1)) != int(buf.data_ptr())
                or int(shadow.get("rows", -1)) != 1
                or int(shadow.get("cols", -1)) != cols
                or int(shadow.get("ratio", -1)) != ratio
                or int(shadow.get("table_stride_r", -1)) != int(table.stride(0))
                or int(shadow.get("swap_stride_r", -1)) != int(pages_table.stride(0))
            ):
                return self._reject_clean("contract:shadow_layout")
            if int(shadow.get("swa_gen", -1)) != int(self._swa_gen):
                return self._reject_clean("contract:swa_gen")
            if (
                int(shadow.get("blocks", -1)) != int(blocks_full.data_ptr())
                or int(shadow.get("blocks_stride_r", -1)) != int(blocks_full.stride(0))
                or int(shadow.get("blocks_stride_c", -1)) != int(blocks_full.stride(1))
            ):
                return self._reject_clean("contract:blocks_layout")
            try:
                builder.prepare_block_tables(batch, 1)
            except (RuntimeError, TypeError, ValueError):
                logger.debug("muse_mono: prepare_block_tables failed", exc_info=True)
                return self._reject_clean("contract:prepare_block_tables")
            token = _block_state_token(runner)
            if token is None:
                return self._reject_clean("contract:block_token_none")
            if int(blocks_full.data_ptr()) != int(token[1]):
                return self._reject_clean("contract:blocks_ptr_token")
            if token != shadow.get("block_token"):
                return self._reject_clean("contract:block_token")
            written = int(shadow.get("written_pages", -1))
            if written <= 0:
                return self._reject_clean("contract:written")
            bts = batch.block_tables
            if not bts or len(bts) != 1:
                return self._reject_clean("contract:bts")
            pages = len(bts[0])
            if pages <= 0:
                return self._reject_clean("contract:pages")
            if int(shadow.get("alloc_pages", -1)) != pages:
                return self._reject_clean("contract:alloc_pages")
            if self._alloc_pages_shadow != pages:
                return self._reject_clean("contract:alloc_shadow")
            s_tok = _batch_context_len(batch)
            needed_pages = _needed_pages_value(s_tok, 8, cols, ratio, page_tokens)
            if needed_pages > written:
                return self._reject_clean("contract:needed_pages")
            owner = builder.state_owner
            window = owner.window if owner is not None else None
            ring_blocks = int(window.ring_blocks) if window is not None else 0
            ring_tokens = int(window.ring_tokens) if window is not None else 0
            if ring_blocks <= 0 or ring_tokens <= 0:
                return self._reject_clean("contract:ring_geometry")
            lo = s_tok - 15
            hi = s_tok - 1
            if lo < 0:
                return self._reject_clean("contract:lo")
            if (lo // block_size) < 0 or (hi // block_size) >= pages:
                return self._reject_clean("contract:block_bounds")
            if (hi // block_size) >= cols:
                return self._reject_clean("contract:block_cols")
            if (lo // page_tokens) < 0 or (hi // page_tokens) >= written:
                return self._reject_clean("contract:page_bounds")
            if (hi // page_tokens) >= cols * ratio:
                return self._reject_clean("contract:page_cols")
            if s_tok > pages * block_size:
                return self._reject_clean("contract:s_tok")
            return True
        except (RuntimeError, TypeError, ValueError):
            logger.debug("muse_mono: clean table guard rejected", exc_info=True)
            return self._reject_clean("contract:exception")

    def _swa_assign_clean(self, batch) -> bool:
        smap = self.builder._swa_map
        if smap is None:
            return self._reject_clean("contract:smap")
        assign = batch.swa_assign
        if assign is None:
            return True
        try:
            ids, pages = assign
            n = len(ids)
            if n == 0:
                return True
            if len(pages) != n:
                return self._reject_clean("contract:swa_len")
            if isinstance(ids, np.ndarray) and ids.ndim == 1 and ids.dtype == np.int32:
                ids_np = ids
            else:
                ids_np = np.asarray(ids, dtype=np.int32)
            if (
                isinstance(pages, np.ndarray)
                and pages.ndim == 1
                and pages.dtype == np.int32
            ):
                pages_np = pages
            else:
                pages_np = np.asarray(pages, dtype=np.int32)
            if (
                ids_np.ndim != 1
                or pages_np.ndim != 1
                or ids_np.shape[0] != n
                or pages_np.shape[0] != n
            ):
                return self._reject_clean("contract:swa_shape")
            applied = self._swa_applied
            if not applied:
                return self._reject_clean("contract:swa_shadow")
            for iv, pv in zip(ids_np.tolist(), pages_np.tolist()):
                if applied.get(int(iv)) != int(pv):
                    return self._reject_clean("contract:swa_pair")
            return True
        except (TypeError, ValueError):
            logger.debug("muse_mono: clean swa assign rejected", exc_info=True)
            return self._reject_clean("contract:swa_exception")

    def _ring_step_clean(self, batch) -> bool:
        try:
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
            fv = self.runner.forward_vars
            if (
                fv.get("draft_block_tables") is None
                or fv.get("draft_ring_starts") is None
            ):
                return self._reject_clean("contract:ring_buffers")
            if int(fv["draft_ring_starts"].gpu.data_ptr()) == 0:
                return self._reject_clean("contract:ring_ptr")
            return True
        except (TypeError, ValueError, IndexError):
            logger.debug("muse_mono: clean ring step rejected", exc_info=True)
            return self._reject_clean("contract:ring_exception")

    def _record_base_shadow(self, batch) -> None:
        builder = self.builder
        runner = self.runner
        fv = runner.forward_vars
        req_ids = batch.req_ids
        req_id = req_ids[0] if len(req_ids) == 1 else None
        token = _block_state_token(runner)
        blocks_full = fv["block_tables"].gpu
        table = builder._muse_page_tables
        pages_table = builder._muse_page_tables_swa
        smap = builder._swa_map
        buf = builder._swa_slots
        bts = batch.block_tables
        pages = len(bts[0]) if bts and len(bts) == 1 else -1
        smap_ptr = int(smap.data_ptr()) if smap is not None else -1
        if smap_ptr != self._smap_ptr:
            self._swa_applied = {}
            self._swa_gen += 1
            self._smap_ptr = smap_ptr
        assign = batch.swa_assign
        if smap is not None and assign is not None:
            try:
                ids, pages_np = assign
                n = len(ids)
                if n:
                    ids_np = np.asarray(ids, dtype=np.int32)
                    pages_np = np.asarray(pages_np, dtype=np.int32)
                    if (
                        ids_np.ndim == 1
                        and pages_np.ndim == 1
                        and ids_np.shape[0] == n == pages_np.shape[0]
                    ):
                        dirty = False
                        for iv, pv in zip(ids_np.tolist(), pages_np.tolist()):
                            if self._swa_applied.get(int(iv)) != int(pv):
                                self._swa_applied[int(iv)] = int(pv)
                                dirty = True
                        if dirty:
                            self._swa_gen += 1
            except (TypeError, ValueError):
                logger.debug("muse_mono: base shadow swa assign skipped", exc_info=True)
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
            try:
                slots = np.asarray(window.request_slots(batch, 1))
                if slots.shape == (1,):
                    starts = np.asarray(window.ring_starts(slots))
                    self._ring_shadow = {
                        "key": self._ring_key(),
                        "starts": np.array(
                            [
                                [
                                    int(starts[0]),
                                    1 if int(slots[0]) >= 0 else 0,
                                ]
                            ],
                            dtype=np.int32,
                        ),
                    }
                else:
                    self._ring_shadow = None
            except (TypeError, ValueError, IndexError):
                logger.debug("muse_mono: base ring shadow skipped", exc_info=True)
                self._ring_shadow = None
        self._alloc_pages_shadow = int(pages)
        self._last_served_req_id = req_id

    # ------------------------------------------------------------- prepare_step

    def prepare_step(self, batch, forward_mode):
        if not self.active or self._recovering or self._disabled:
            self._disarm_clean()
            return None
        try:
            if not self._clean_eligible(batch, forward_mode):
                self._disarm_clean()
                self._invalidate_step_shadow()
                return None
            self._apply_clean_prepare(batch, forward_mode)
        except (
            RuntimeError,
            AssertionError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ):
            logger.exception("muse host: clean step preparation failed")
            self._disarm_clean()
            self._invalidate_step_shadow()
            return None
        self._clean_step_armed = True
        return self._prepared_tuple(batch)

    def _prepared_tuple(self, batch):
        fv = self.runner.forward_vars
        bs = 1
        all_greedy, needs_noise = _greedy_flags(batch)
        top_ks = top_ps = None
        if bool((batch.top_ks > 0).any()):
            top_ks = int(batch.top_ks[0])
        if bool((batch.top_ps < 1.0).any()):
            top_ps = float(np.float32(batch.top_ps[0]))
        return (
            fv["input_ids"].gpu[:8],
            fv["temperatures"].gpu[:bs],
            top_ks,
            top_ps,
            bool(all_greedy),
            bool(needs_noise),
        )

    def _clean_eligible(self, batch, forward_mode) -> bool:
        if (
            self._disabled
            or not self._clean_graph_ok
            or self.step_graph_clean is None
            or self._clean_md is None
            or self._clean_spec_md is None
            or self._adv_plan is None
        ):
            return self._reject_clean("verdict:clean_graph")
        if not self.step_graph_clean.has(_CLEAN_GRAPH_KEY):
            return self._reject_clean("verdict:clean_graph_has")
        runner = self.runner
        if runner.enforce_eager or runner.graphs_off:
            return self._reject_clean("verdict:enforce_eager")
        if forward_mode is None:
            return self._reject_clean("verdict:forward_mode")
        if forward_mode.is_prefill:
            return self._reject_clean("verdict:is_prefill")
        if not forward_mode.use_cudagraph:
            return self._reject_clean("verdict:use_cudagraph")
        if int(forward_mode.running_bs or 0) != 1:
            return self._reject_clean("verdict:running_bs")
        if int(forward_mode.max_seqlen_q or 0) != 8:
            return self._reject_clean("verdict:max_seqlen_q")
        if int(forward_mode.running_tokens or 0) != 8:
            return self._reject_clean("verdict:running_tokens")
        if int(forward_mode.scheduled_bs or 0) != 1:
            return self._reject_clean("verdict:scheduled_bs")
        if int(forward_mode.scheduled_tokens or 0) != 8:
            return self._reject_clean("verdict:scheduled_tokens")
        if forward_mode.decode_ubatch_slices is not None:
            return self._reject_clean("verdict:decode_ubatch_slices")
        if forward_mode.pcp_groups is not None:
            return self._reject_clean("verdict:pcp_groups")
        if batch is None:
            return self._reject_clean("verdict:batch_none")
        if batch.is_dummy_run:
            return self._reject_clean("verdict:is_dummy_run")
        if batch.is_mixed:
            return self._reject_clean("verdict:is_mixed")
        if int(batch.total_seqs_num) != 1:
            return self._reject_clean("verdict:total_seqs_num")
        if int(batch.total_seqs_num_prefill or 0) != 0:
            return self._reject_clean("verdict:total_seqs_num_prefill")
        if int(batch.total_seqs_num_decode or 0) != 1:
            return self._reject_clean("verdict:total_seqs_num_decode")
        if int(batch.total_tokens_num) != 8:
            return self._reject_clean("verdict:total_tokens_num")
        if int(batch.total_tokens_num_prefill or 0) != 0:
            return self._reject_clean("verdict:total_tokens_num_prefill")
        if int(batch.num_spec_step or 0) != 7:
            return self._reject_clean("verdict:num_spec_step")
        nst = batch.num_scheduled_tokens
        if len(nst) != 1 or int(nst[0]) != 8:
            return self._reject_clean("verdict:nst")
        if batch.next_token_ids is not None:
            return self._reject_clean("verdict:next_token_ids")
        if (
            batch.any_logprobs
            or batch.structured_requests
            or batch.required_channel is not None
            or has_constraints(batch)
        ):
            return self._reject_clean("verdict:constraints")
        ops = batch.state_maintenance_ops
        if ops is not None and not ops.empty:
            return self._reject_clean("verdict:state_maintenance")
        all_greedy, needs_noise = _greedy_flags(batch)
        if not all_greedy:
            return self._reject_clean("verdict:all_greedy")
        if needs_noise:
            return self._reject_clean("verdict:needs_noise")
        req_ids = batch.req_ids
        if (
            len(req_ids) != 1
            or self._last_served_req_id is None
            or self._last_served_req_id != req_ids[0]
        ):
            return self._reject_clean("verdict:req_id")
        tp = runner.tokenID_processor
        if not tp.is_deferred_out:
            return self._reject_clean("verdict:is_deferred_out")
        if tp.is_pipeline_parallel:
            return self._reject_clean("verdict:is_pipeline_parallel")
        prev = tp.prev_batch
        if prev is None or len(prev.req_ids) != 1 or prev.req_ids[0] != req_ids[0]:
            return self._reject_clean("verdict:prev_batch")
        if not self._step_static_ok():
            return self._reject_clean("verdict:static")
        if self.builder.step_needs_eager(batch):
            return self._reject_clean("verdict:step_needs_eager")
        head = runner.verify_head
        meta = self._step_graph_meta or {}
        verifier = meta.get("verifier")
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

    def _step_static_ok(self) -> bool:
        if not self._static_ok:
            return False
        builder = self.builder
        drafter = self.drafter
        if (
            builder is not self.runner.attn_metadata_builder
            or drafter is not self.runner.drafter
        ):
            return False
        if (
            type(builder).commit_speculative_state.__qualname__
            != "AttentionMetadataBuilder.commit_speculative_state"
        ):
            return False
        if (
            drafter is None
            or drafter.lossless is not None
            or drafter.verify_scheduler is not None
            or drafter.context_kv_only
        ):
            return False
        if self.runner.verify_head is None:
            return False
        if not builder._swa_hybrid:
            return False
        if builder._has_sparse_attention:
            return False
        return int(builder.block_size or 0) not in (256, 1024)

    def _apply_clean_prepare(self, batch, forward_mode):
        runner = self.runner
        tp = runner.tokenID_processor
        fv = runner.forward_vars
        locs = tp.get_token_locations(batch, row_offset=0)
        tp.carries_over = locs is not None
        prev = tp.prev_batch
        zeros = np.zeros(0 if prev is None else prev.total_seqs_num, np.int32)
        tp.prev_rejected_num, tp.prev_bonus_num = zeros, zeros.copy()
        tp.spec_status_owed = True
        tp._status_locs = locs
        if locs is not None:
            tp.num_rejected = batch.num_rejected
            tp.num_bonus = batch.num_bonus
            tp._map_spec_status()
        runner.spec_status_deferred = True
        positions = fv["positions"].gpu[:8]
        ctx = Context(
            positions=positions,
            is_prefill=False,
            is_dummy_run=False,
            scheduled_bs=1,
            scheduled_tokens=8,
            running_bs=1,
            running_tokens=8,
            running_tokens_are_unified=True,
            forward_mode=forward_mode,
            scheduled_tokens_gpu=fv["batch_info"].gpu[1:2],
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

    # --------------------------------------------------------------- step_override

    def _base_eligible(self, input_ids, running_bs, batch) -> bool:
        if not self.active or self._static_ok is False or self._disabled:
            return False
        try:
            if self.step_graph is None or not self.step_graph.has(_STEP_GRAPH_KEY):
                return False
            meta = self._step_graph_meta or {}
            if not meta:
                return False
            runner = self.runner
            if runner.enforce_eager or runner.graphs_off:
                return False
            if runner._tr_hybrid_active():
                return False
            if runner._pp_last_async_out:
                return False
            if int(running_bs) != 1:
                return False
            if input_ids is None or int(input_ids.numel()) != 8:
                return False
            if batch is None:
                return False
            if (
                batch.is_dummy_run
                or batch.is_mixed
                or int(batch.total_seqs_num) != 1
                or int(batch.total_seqs_num_prefill or 0) != 0
                or int(batch.total_seqs_num_decode or 0) != 1
                or int(batch.total_tokens_num) != 8
                or int(batch.total_tokens_num_prefill or 0) != 0
                or int(batch.num_spec_step or 0) != 7
            ):
                return False
            if batch.next_token_ids is not None:
                return False
            if (
                batch.any_logprobs
                or batch.structured_requests
                or batch.required_channel is not None
                or has_constraints(batch)
            ):
                return False
            all_greedy, needs_noise = _greedy_flags(batch)
            if not all_greedy or needs_noise:
                return False
            fc = get_forward_context()
            context = fc.context
            md = fc.attn_metadata
            spec = fc.spec_decode_metadata
            if context is None or md is None or isinstance(md, dict):
                return False
            if (
                context.is_prefill
                or context.is_draft
                or context.is_dummy_run
                or int(context.running_bs or 0) != 1
                or int(context.scheduled_bs or 0) != 1
                or int(context.running_tokens or 0) != 8
            ):
                return False
            if int(md.max_seqlen_q or 0) != 8:
                return False
            if fc.ubatch_slices is not None or md.ubatches is not None:
                return False
            if spec is None or int(spec.num_spec_steps or 0) != 7:
                return False
            fm = context.forward_mode
            if (
                fm is None
                or not fm.use_cudagraph
                or fm.decode_ubatch_slices is not None
            ):
                return False
            tp = runner.tokenID_processor
            if not tp.is_deferred_out:
                return False
            if not self._step_static_ok():
                return False
            head = runner.verify_head
            verifier = meta.get("verifier")
            if verifier is None or head is None:
                return False
            if head.verifiers.of(8) is not verifier:
                return False
            if not self._live_pointers_ok(md, verifier, head, clean=False):
                return False
            if not self._draft_outer_ok(verifier, head):
                return False
            return self._draft_direct_ok()
        except (RuntimeError, AssertionError, KeyError):
            logger.exception("muse host: unified step guard failed")
            return False

    def _prepare_base_step(self, batch) -> bool:
        try:
            fv = self.runner.forward_vars
            bts = batch.block_tables
            if not bts or len(bts) != 1:
                return False
            pages = len(bts[0])
            cols = int(fv["block_tables"].gpu.shape[1])
            if pages <= 0 or pages > cols:
                return False
            self._draft_alloc_pages.fill_(pages)
            dmodel, _inner, _draft_runner = self._draft_parts()
            fc = get_forward_context()
            positions = fc.context.positions
            if not self._stage_draft_context(positions):
                return False
            return dmodel.take_graph_step()
        except (RuntimeError, AssertionError, ValueError, TypeError, KeyError):
            logger.exception("muse host: base step preparation failed")
            try:
                self._draft_parts()[0].abort_graph_step()
            except (RuntimeError, AssertionError):
                logger.debug(
                    "muse_mono: abort_graph_step after base preparation failed",
                    exc_info=True,
                )
            return False

    def _clean_replay_ok(self, batch) -> bool:
        try:
            if (
                not self._clean_graph_ok
                or self.step_graph_clean is None
                or self._adv_plan is None
            ):
                return self._reject_clean("ready:clean_graph")
            if not self.step_graph_clean.has(_CLEAN_GRAPH_KEY):
                return self._reject_clean("ready:clean_graph_has")
            meta = self._step_graph_meta or {}
            verifier = meta.get("verifier")
            head = self.runner.verify_head
            if verifier is None or head is None:
                return self._reject_clean("ready:meta")
            req_ids = batch.req_ids
            if (
                len(req_ids) != 1
                or self._last_served_req_id is None
                or self._last_served_req_id != req_ids[0]
            ):
                return self._reject_clean("ready:req_id")
            all_greedy, needs_noise = _greedy_flags(batch)
            if not all_greedy or needs_noise:
                return self._reject_clean("ready:flags")
            if not self._live_pointers_ok(self._clean_md, verifier, head, clean=True):
                return False
            sig = self._adv_sig_now(verifier, head)
            if sig is None or sig != self._adv_plan.get("sig"):
                return self._reject_clean("ready:adv_sig")
            if not self._draft_outer_ok(verifier, head):
                return False
            if not self._draft_direct_ok():
                return False
            if not self._tables_clean(batch):
                return False
            if not self._swa_assign_clean(batch):
                return False
            return self._ring_step_clean(batch)
        except (RuntimeError, AssertionError, KeyError):
            logger.debug("muse_mono: clean replay guard rejected", exc_info=True)
            return self._reject_clean("ready:exception")

    def _disable_graphs(self, *, disable_rings: bool = False) -> None:
        self._disabled = True
        self._release_graphs()
        self._adv_plan = None
        self._disarm_clean()
        head = self.runner.verify_head
        if head is not None:
            head._last_pub_seq = None
            if disable_rings:
                head._zero_sdma_enabled = False

    def _abort_clean_and_recover(self, batch) -> None:
        self._disable_graphs(disable_rings=True)
        try:
            dmodel, _inner, _runner = self._draft_parts()
            dmodel.abort_graph_step()
        except (RuntimeError, AssertionError):
            logger.debug(
                "muse_mono: abort_graph_step failed in clean recovery", exc_info=True
            )
        self._last_served_req_id = None
        self._recover_prepare(batch)

    def _abort_base_step(self, batch) -> None:
        self._disable_graphs(disable_rings=True)
        try:
            dmodel, _inner, _runner = self._draft_parts()
            dmodel.abort_graph_step()
        except (RuntimeError, AssertionError):
            logger.debug(
                "muse_mono: abort_graph_step failed in base recovery", exc_info=True
            )
        self._last_served_req_id = None

    def _recover_prepare(self, batch) -> None:
        """Redo this step's production preparation after a clean-arm mismatch
        or failed replay: reopen the publication epoch and run the stock
        preparation (the ``prepare_step`` hook is bypassed while recovering)."""
        runner = self.runner
        self._recovering = True
        try:
            try:
                runner.h2d_owner.resume()
            except RuntimeError:
                logger.exception("muse_mono: clean recovery: publication resume failed")
            runner.prepare_model(batch)
            runner._mark_staging_h2d_enqueued()
            if not runner.spec_status_deferred:
                runner.tokenID_processor.spec_status_owed = False
            try:
                prepare_token_constraints(
                    runner, batch, get_forward_context().spec_decode_metadata
                )
            except (RuntimeError, ValueError, TypeError):
                logger.debug(
                    "muse_mono: clean recovery: token constraints failed",
                    exc_info=True,
                )
        except (RuntimeError, AssertionError, ValueError, TypeError):
            logger.exception("muse_mono: clean recovery failed")
        finally:
            self._recovering = False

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
        if not self.active or self._disabled or batch is None:
            return None
        if clean_armed:
            if not self._base_eligible(input_ids, running_bs, batch):
                logger.warning(
                    "muse host: clean step guard mismatch; aborting clean graph"
                )
                self._abort_clean_and_recover(batch)
                return None
            if not self._clean_replay_ok(batch):
                logger.warning(
                    "muse host: clean step guard mismatch; aborting clean graph"
                )
                self._abort_clean_and_recover(batch)
                return None
            try:
                self.step_graph_clean.replay(key=_CLEAN_GRAPH_KEY)
            except RuntimeError:
                logger.exception(
                    "muse host: clean step graph replay failed; falling back"
                )
                self._abort_clean_and_recover(batch)
                return None
            try:
                output_stream = torch.cuda.current_stream()
                return self._complete_served(batch, output_stream)
            except RuntimeError:
                logger.exception("muse host: clean served step completion failed")
                self._abort_clean_and_recover(batch)
                return None

        if not self._base_eligible(input_ids, running_bs, batch):
            self._last_served_req_id = None
            return None
        if not self._prepare_base_step(batch):
            self._abort_base_step(batch)
            return None
        try:
            self.step_graph.replay(key=_STEP_GRAPH_KEY)
        except RuntimeError:
            logger.exception(
                "muse host: unified step graph replay failed; falling back"
            )
            self._abort_base_step(batch)
            return None
        try:
            output_stream = torch.cuda.current_stream()
            served = self._complete_served(batch, output_stream)
        except RuntimeError:
            logger.exception("muse host: served step completion failed")
            self._abort_base_step(batch)
            return None
        self._record_base_shadow(batch)
        return served

    # ------------------------------------------------------------------ drafts

    def draft_token_view(self):
        head = self.runner.verify_head
        tk = head._tk_drafts
        if tk is None:
            raise RuntimeError("verify head has no static _tk_drafts buffer")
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
        """Stage the served step's draft ids the way postprocess's
        ``prepare_draft_ids`` does: the replayed graph's fused draft head wrote
        ``head._tk_drafts`` and published them to the mapped host draft ring,
        so the token processor queues a host-mirror slot (no D2H copy) and
        returns the previous step's draft rows."""
        runner = self.runner
        tp = runner.tokenID_processor
        draft = self.draft_token_view()
        old = tp._draft_ids_copied
        if old is not None and not isinstance(old, torch.cuda.Event):
            # a mapped host mirror's wait object is not a CUDA event; the ring
            # slot parity is the overwrite fence, so nothing to wait on.
            tp._draft_ids_copied = None
        ret = tp.prepare_draft_ids(batch, draft)
        copied = tp._draft_ids_copied
        if copied is not None and not isinstance(copied, torch.cuda.Event):
            tp._draft_ids_copied = None
        return ret
