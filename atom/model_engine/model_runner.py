# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import ctypes
import dataclasses
import gc
import hashlib
import inspect
import logging
import math
import os
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial, wraps
from typing import Any, ClassVar, NamedTuple

import numpy as np
import torch
import torch.profiler as torch_profiler
import tqdm
from aiter import destroy_dist_env
from aiter.dist.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tp_group,
    graph_capture,
)
from torch.profiler import record_function

from atom import extensions, structured_output
from atom.config import Config, set_current_atom_config
from atom.distributed.group_agreement import agree_kv_budget, group_agree, group_min
from atom.distributed.pcp_utils import (
    PcpBalGroup,
    cut_pcp_prefill_ubatches,
    get_pcp_group,
    get_pcp_world_size,
    pcp_allgather_rerange,
    pcp_is_enabled,
    pcp_round_robin_split,
)
from atom.distributed.pp_comm import (
    PP_AUX_KEY,
    async_send_intermediate_tensors,
    commit_pp_send_work,
    recv_intermediate_tensors,
)
from atom.distributed.pp_ipc import pp_ipc_enabled
from atom.distributed.ulysses_sp import (
    get_sp_world_size,
    local_num_kv_heads,
    sp_is_enabled,
    sp_local_len,
)
from atom.kv_transfer.disaggregation import (
    KVConnectorFactory,
    KVConnectorOutput,
    kv_config_has_producer,
)
from atom.kv_transfer.disaggregation.base import connector_runs_after_forward
from atom.kv_transfer.disaggregation.factory import warn_unsized_state_transfer_slots
from atom.metrics.gpu import GPUForwardMetrics, record_gpu_forward
from atom.metrics.pp_stage import PPStageMetrics, worker_engine_role
from atom.model_engine.dynamic_chunking_worker import DynamicChunkingWorker
from atom.model_engine.first_tokens import TOKEN_LATER
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.kv_cache_binding import kv_cache_bindings
from atom.model_engine.mixed_budget import max_schedulable_decode_bs
from atom.model_engine.mixed_profile import profile_mixed_memory
from atom.model_engine.model_setup import (
    build_model,
    construct_drafter,
    get_model,
    init_model_env,
    load_weights,
)
from atom.model_engine.output_transfer import D2HQueue
from atom.model_engine.page_unit_checkpoint import (
    STORES_BEHIND_DESCRIPTORS,
    PagedStateCheckpointSpec,
    published_page_unit_bytes,
)
from atom.model_engine.run_labels import build_run_label
from atom.model_engine.scheduler import (
    ScheduledBatch,
    ScheduledBatchOutput,
    defers_output,
)
from atom.model_engine.sequence import (
    Sequence,
    SequenceType,
)
from atom.model_engine.state_offload import state_tier_capability
from atom.model_engine.state_runtime import StateRuntime
from atom.model_engine.token_constraints import (
    TokenConstraints,
    apply_required_channel,
    constraint_errors,
    needs_constraint_snapshot,
    prepare_token_constraints,
    release_token_constraints,
)
from atom.model_engine.token_logprobs import (
    LogprobRows,
    TokenLogprob,
    capture_token_logits,
    gather_token_logprobs,
    host_logprob_rows,
    pack_token_logprobs,
    unpack_token_logprobs,
)
from atom.model_loader.weight_cache.client import (
    daemon_load_extra,
    load_drafter_from_cache,
    load_from_cache,
)
from atom.model_loader.weight_cache.export import has_post_load, run_post_load_hooks
from atom.model_loader.weight_utils import params_on_meta
from atom.model_ops import ext_kernels
from atom.model_ops.attentions.pool_layout.entry_arena import plan_regions
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    InsufficientPoolBudget,
    Pool,
    PoolPlan,
    SubPoolSpec,
    page_entry_bytes,
    plan_pools,
    state_pool_seqs,
)
from atom.model_ops.decode_input_ids import (
    NEW_SEQUENCE,
    fill_deferred_decode_ids,
)
from atom.model_ops.eplb import (
    initialize_eplb_runtime,
    reset_eplb_placement,
    restore_eplb_placement,
    with_eplb_forward_monitor,
)
from atom.model_ops.indexer.schedule import skips_index_topk
from atom.model_ops.last_ar import forward_into
from atom.model_ops.minimax_m3.decode_score_policy import (
    INDEX_LOCAL_PHASE,
    index_local_capture_sizes,
    index_local_step,
)
from atom.model_ops.rejection_sampler import RejectionSampler
from atom.model_ops.required_channel import DeviceChannel
from atom.model_ops.sampler import SAMPLER_EPS, sampler_from_config
from atom.model_ops.verify_head import (
    ArgmaxVerifyHead,
    LmHeadOutput,
    VerifyHead,
    argmax_lm_head,
    dp_greedy_verify,
    dp_greedy_vote,
    dp_sharded_lm_head,
    greedy_row_ids,
)
from atom.model_ops.verify_ids import IdVerifiers
from atom.models.registry import mono_decode_installers
from atom.mono.lm_head.serves import deployment_refusal as mono_head_refusal
from atom.mono.runtime.step_override import StepOverrideModel
from atom.sampling_params import RequiredChannel
from atom.spec_decode.drafter import Drafter
from atom.spec_decode.pp_aux_relay import PPAuxRelay
from atom.spec_decode.status import SpecStatusQueue
from atom.utils import (
    CpuGpuBuffer,
    envs,
    get_hf_text_config,
    hip_copy,
    init_exit_handler,
    resolve_obj_by_qualname,
    worker_process_name,
)
from atom.utils.distributed.utils import kv_blocks_differ_across_ranks
from atom.utils.forward_context import (
    Context,
    ForwardMode,
    get_forward_context,
    get_kvconnector,
    request_bucket,
    reset_forward_context,
    set_forward_context,
    set_kv_cache_data,
)
from atom.utils.gc_utils import freeze_gc_heap
from atom.utils.h2d import PublicationOwner, PublicationRegistry, h2d_producer
from atom.utils.host_wait import wait_event
from atom.utils.region_graph import ReqGraph, TokenGraph
from atom.utils.residual_taps import keep_taps
from atom.utils.selector import attn_family, get_attn_backend, has_mla_indexer
from atom.utils.sp_wrapper import SPModelWrapper
from atom.utils.tbo import (
    cut_decode_ubatches,
    cut_prefill_ubatches,
    decode_bucket_splits,
    prefill_tbo_vote,
)
from atom.utils.tbo.ubatch_wrapper import UBatchWrapper
from atom.utils.tbo.ubatching import (
    DPSyncResult,
    mark_dp_sync_point,
    take_last_dp_vote,
)

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(), "dist.parallel_state", "get_tp_group", "graph_capture"
)

logger = logging.getLogger("atom")


class GreedyIdsOrSample:
    """The sampler under `ATOM_DP_LM_HEAD_MODE=argmax`: a decode head output
    is fp32 greedy ids, cast to int32; logits (a prefill, or a step the head
    does not shard) go to the sampler. Bound once at startup, so other
    modes call the sampler directly."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __call__(self, logits: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if logits.dim() == 1:
            return logits.to(torch.int32)
        return self.sampler(logits, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.sampler, name)


# a drafted model's head picks by the shared mono LM head launch, in front of
# ATOM's Triton picks (`_bind_verify_head`)
MONO_VERIFY_HEAD = "atom.mono.lm_head.head.bind_verify_head"

# The last PP stage's forward() result while its sampled ids are still being
# copied to the host (`_defer_pp_last_output`).
PP_OUTPUT_PENDING = "PP_OUTPUT_PENDING"

# Decode steps between two `device verdict:` coverage lines
# (`ModelRunner._note_device_verdict`): ~90 s at a 9 ms step.
_DV_REPORT_STEPS = 10000


def split_rows_graph_ladder(sizes, step: int, max_bs: int) -> list[int]:
    """Capture ladder for SP, which splits a batch's rows over ranks: one batch
    size per local bucket.

    Each rung is rounded up to a multiple of `step` batch sizes, chosen so its
    rows split evenly: no layer pads them, and an SP token graph's bucket (its
    local rows) keeps the largest batch it serves. Rounding past `max_bs` would
    overrun the per-request buffers, so the top rung is clamped to it instead
    of dropped.
    """
    return sorted({min(-(-bs // step) * step, max_bs) for bs in sizes}, reverse=True)


# Re-exported under the old private name: this module is where the predicate
# used to live and where callers (and tests) still import it from.
_kv_config_has_producer = kv_config_has_producer


def _draft_lossless(runner):
    """The runner's drafter's armed lossless sampling state, or None."""
    drafter = getattr(runner, "drafter", None)
    return None if drafter is None else drafter.lossless


def _defers_pp_last_output(
    runner, need_logprobs, constraints, spec_decode_metadata, drafter
) -> bool:
    """Does a deferring last PP stage's step (`ModelRunner._pp_last_async_out`)
    return before its sampled ids reach the host (`_defer_pp_last_output`)?

    Only where the output `pp_collect_output` builds is the synchronous one
    field for field: one id a request and zero counts (no drafts verified,
    nothing deferred a step), no logprobs, no constraint state, nothing the
    model settles before its ids leave (`_settle_outputs`), no drafts and no
    `dspark_ell`. A drafter qualifies only where it writes context K/V alone
    (`Drafter.context_kv_only`, a P/D producer's DSpark): after sampling it
    commits the target step, which reads no sampled id, and proposes nothing.
    One that proposes keeps the synchronous path: `prepare_draft_ids` reads
    its drafts on the host.
    """
    return bool(
        not need_logprobs
        and constraints is None
        and spec_decode_metadata is None
        and not runner.tokenID_processor.is_deferred_out
        and getattr(runner, "_settle_outputs", None) is None
        and (
            drafter is None
            or (
                drafter.context_kv_only
                and getattr(drafter, "verify_scheduler", None) is None
            )
        )
    )


def _needs_id_sync(
    is_deferred_out: bool, has_drafter: bool, ids_agree: bool = False
) -> bool:
    """Whether sampled ids feed the next forward on device (deferred-out or a
    drafter), so they must agree across a group, and do not already
    (``ids_agree``: every rank of the group holds the same ids). Shared by the
    PCP and TP broadcasts so the two conditions cannot drift."""
    return not ids_agree and (is_deferred_out or has_drafter)


class TokenLocations(NamedTuple):
    """How each request in this decode batch gets its anchor token.

    `deferred_curr[k]` is a position in the CURRENT batch and
    `deferred_prev[k]` the row that request occupied in the previous forward,
    so its sampled id can be read from `prev_token_ids` without a D2H sync.
    `new_curr` holds the positions whose id the scheduler already put on the
    host. Together they cover the batch exactly once.

    A tuple of three same-typed arrays is easy to unpack in the wrong order;
    naming them makes that a typo the reader can see.
    """

    deferred_curr: np.ndarray
    deferred_prev: np.ndarray
    new_curr: np.ndarray


class tokenIDProcessor:
    # `_ids_pinned_view`'s ring, set by `__init__` (None: a processor built
    # without it copies with `Tensor.to`).
    _ids_pinned_ring = None

    # Early output / device verdict (see `clean`); class defaults too, for
    # processors built without `__init__`.
    _early_taken: tuple | None = None
    prev_spec_counts_gpu: torch.Tensor | None = None

    def __init__(
        self,
        runner: "ModelRunner",
        max_num_batched_tokens: int,
        use_spec: bool = False,
        num_spec_tokens: int = 0,
    ):
        """Asynchronously copy the sampled_token_ids tensor to the host."""
        kv_cfg = getattr(runner.config, "kv_transfer_config", {}) or {}
        self.is_pipeline_parallel = (
            getattr(runner.config, "pipeline_parallel_size", 1) > 1
        )
        # The scheduler never speculates for a P/D producer, though the runner
        # keeps its drafter loaded: every decode it runs is q=1.
        self.is_pd_producer = _kv_config_has_producer(kv_cfg)
        self.is_deferred_out = defers_output(runner.config, runner.attn_family)

        self.runner = runner
        device = runner.device
        self.input_ids = CpuGpuBuffer(
            max_num_batched_tokens + 1,
            dtype=torch.int32,
            device=device,
            publication_group="input_ids",
        )
        # One per request, not per token: where each request's anchor comes
        # from. Sized by tokens -- a batch can never hold more requests. The
        # matching prefix sum is `forward_vars["cu_seqlens_q"]`.
        self.decode_src = CpuGpuBuffer(
            max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
            publication_group="input_ids",
        )
        # [scheduled requests, scheduled tokens, scheduled draft tokens]: each
        # pass's real row count (its `Context.scheduled_tokens_gpu` is the
        # entry). Not `cu_seqlens_q[-1]`: a token-graph bucket was recorded at
        # its own request count.
        self.batch_info = CpuGpuBuffer(
            3, dtype=torch.int32, device=device, publication_group="input_ids"
        )
        # On every PP stage: each runs the verify windows (draft-id staging,
        # state rollback), though only the last one owns the drafter.
        self.use_spec = use_spec
        self.num_spec_tokens = num_spec_tokens
        # The drafter's `draft_tokens_per_seq`, set once it is loaded.
        self.draft_tokens_per_seq = 0
        # Block-drafter warmup fabricates at least two requests, even when
        # the service admits only one. Real batches/graphs obey max_num_seqs.
        self._output_request_capacity = max(runner.config.max_num_seqs, 2)

        # Every D2H queued on this stream must keep its GPU source referenced
        # until the copy is known to have completed (its event waited on). The
        # sources are fresh default-stream tensors and the caching allocator
        # does not see the side-stream read: a dropped source goes to the next
        # allocation, and a late copy then reads the next step's data. A source
        # at a fixed address (a drafter's own buffer) its next writer waits on
        # the copy's own event instead (`await_draft_ids_copy`).
        self.async_copy_stream = torch.cuda.Stream(runner.device)
        # `send_to_cpu_async`'s pinned destinations (`_ids_pinned_view`).
        self._ids_pinned_ring: list[torch.Tensor | None] = [None] * 8
        self._ids_pinned_next = 0
        self.zero_spec_counts = torch.zeros(
            2 * self._output_request_capacity, dtype=torch.int32, device=device
        )
        self.clean()

    def send_to_cpu_async(
        self,
        gpu_tensor: torch.Tensor,
        cpu_tensor_handle,
        data_ready: torch.cuda.Event,
        copy_done: torch.cuda.Event | None = None,
        gpu_logprobs: torch.Tensor | None = None,
    ):
        copy_done = copy_done or torch.cuda.Event()
        with torch.cuda.stream(self.async_copy_stream):
            data_ready.wait(stream=self.async_copy_stream)
            cpu_tensor = self._ids_pinned_view(gpu_tensor, len(cpu_tensor_handle))
            if cpu_tensor is not None:
                hip_copy.copy_async(
                    cpu_tensor, gpu_tensor, hip_copy.D2H, self.async_copy_stream
                )
            else:
                cpu_tensor = gpu_tensor.to("cpu", non_blocking=True)
            cpu_logprobs = (
                gpu_logprobs.to("cpu", non_blocking=True)
                if gpu_logprobs is not None
                else None
            )
            copy_done.record(self.async_copy_stream)
        # The sampled ids and logprobs are fresh every step; the entry holds
        # them until recv_async_output has waited on copy_done.
        cpu_tensor_handle.append((cpu_tensor, copy_done, (gpu_tensor, gpu_logprobs)))
        self.logprobs_cpu.append(cpu_logprobs)

    def _ids_pinned_view(self, gpu_tensor: torch.Tensor, pending: int):
        """A pinned destination for ``gpu_tensor`` from a ring of persistent
        slots, for one plain memcpy (`hip_copy`), or None (the caller copies
        with `Tensor.to`). An entry is received, its copy waited on and its ids
        read out one step later (deferred output), so ``pending`` stays far
        inside the ring; a slot is rewritten only ``len(ring)`` sends later."""
        ring = self._ids_pinned_ring
        if (
            ring is None
            or pending >= len(ring) - 1
            or not gpu_tensor.is_cuda
            or not gpu_tensor.is_contiguous()
        ):
            return None
        i = self._ids_pinned_next
        self._ids_pinned_next = (i + 1) % len(ring)
        n = gpu_tensor.numel()
        buf = ring[i]
        if buf is None or buf.numel() < n or buf.dtype != gpu_tensor.dtype:
            buf = ring[i] = torch.empty(
                max(n, 1024), dtype=gpu_tensor.dtype, device="cpu", pin_memory=True
            )
        return buf[:n].view(gpu_tensor.shape)

    def recv_async_output(self, cpu_tensor_handle) -> torch.Tensor:
        if not cpu_tensor_handle:
            return torch.empty(0, dtype=torch.int32, device="cpu")
        cpu_tensor, copy_done, _ = cpu_tensor_handle[0]
        copy_done.synchronize()
        # Pop only after the wait: the pop drops the GPU sources, and the
        # allocator may reuse them once the copy has completed.
        cpu_tensor_handle.pop(0)
        return cpu_tensor

    def recv_logprobs(self) -> torch.Tensor | None:
        """Pop and return the earliest logprobs from the async copy queue.
        Must be called after recv_async_output, which waits for the copy that
        fills this tensor (the same copy_done covers both).
        """
        if not self.logprobs_cpu:
            return None
        return self.logprobs_cpu.pop(0)

    def await_draft_ids_copy(self, stream: torch.cuda.Stream) -> None:
        """``stream``'s next work after the last draft ids' D2H, on the GPU
        (no host wait): their next pass may rewrite them in place -- a
        buffer the drafter owns (a mono head's), which no hold keeps."""
        if self._draft_ids_copied is not None:
            stream.wait_event(self._draft_ids_copied)
            self._draft_ids_copied = None

    def send_draft_token_ids_to_cpu(self, gpu_tensor: torch.Tensor):
        # the copy's own event, as send_to_cpu_async's: the next pass waits
        # on it (`await_draft_ids_copy`, before `propose`)
        self._draft_ids_copied = self._draft_token_ids_queue.send(gpu_tensor)

    def recv_draft_token_ids(self) -> np.ndarray:
        output = self._draft_token_ids_queue.receive()
        return np.array([], dtype=np.int32) if output is None else output

    def recv_spec_status(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.spec_status_queue.receive() or (None, None)

    def _map_spec_status(self) -> None:
        """The previous step's rejected / bonus counts, onto this batch's
        carried-over requests (prev_idx -> curr_idx)."""
        locs = self._status_locs
        if (
            locs is None
            or not len(locs.deferred_curr)
            or self.prev_rejected_num is None
        ):
            return
        self.num_rejected[locs.deferred_curr] = self.prev_rejected_num[
            locs.deferred_prev
        ]
        self.num_bonus[locs.deferred_curr] = self.prev_bonus_num[locs.deferred_prev]

    def take_deferred_spec_status(self) -> None:
        """The status `prepare_input_ids` deferred (`defer_spec_status`), mapped
        onto this batch: what `postprocess` reports and `verify_ctx_lens`
        reads. Taken after the target's launch, or by a builder before it
        publishes (`AttentionMetadataBuilder.settles_spec_status`); a no-op
        once taken."""
        if self.spec_status_owed:
            self.spec_status_owed = False
            self.prev_rejected_num, self.prev_bonus_num = self.recv_spec_status()
            self._map_spec_status()

    def _wait_for_pending_copies(self) -> None:
        """Wait for every queued D2H before its entry (and source) is dropped."""
        for _, copy_done, _ in getattr(self, "token_ids_cpu", ()):
            copy_done.synchronize()
        for name in ("_draft_token_ids_queue", "spec_status_queue"):
            queue = getattr(self, name, None)
            if queue is not None:
                queue.drain()

    def clean(self):
        self._wait_for_pending_copies()
        self.token_ids_cpu: list[tuple] = []
        self.logprobs_cpu: list[torch.Tensor | None] = []

        self.prev_batch: ScheduledBatch | None = None
        self.prev_token_ids: torch.Tensor | None = None
        # `prev_batch`'s required-channel states after its output, beside its
        # ids and for the same reason: the host has not seen that output yet.
        # None when `prev_batch` had no channel.
        self.prev_channel_states: torch.Tensor | None = None
        # Whether this step carries requests over from `prev_batch` on the
        # GPU, so that its `decode_src` holds the row each one held there.
        self.carries_over = False

        self.pre_num_decode_token_per_seq = 1
        self.draft_token_ids: torch.Tensor | None = None
        self._draft_token_ids_queue = D2HQueue(
            self._output_request_capacity * max(self.num_spec_tokens, 1),
            self.async_copy_stream,
        )
        # the last draft ids' copy_done, until their next pass waited on it
        self._draft_ids_copied: torch.cuda.Event | None = None
        self.spec_status_queue = SpecStatusQueue(
            self._output_request_capacity, self.async_copy_stream
        )
        self.num_rejected: np.ndarray | None = None
        self.num_bonus: np.ndarray | None = None
        # where this batch's carried-over requests stood in the previous one
        self._status_locs = None
        # The previous verify's status this step deferred
        # (`prepare_input_ids`' `defer_spec_status`), owed until
        # `take_deferred_spec_status`.
        self.spec_status_owed = False
        # Early output: the previous step's (ids, logprobs, drafts), received
        # by `take_deferred_output` and consumed by this step's
        # `prepare_sampled_ids` / `prepare_draft_ids`.
        self._early_taken = None
        # The previous producing step's verdict counts on the device ([bonus,
        # rejected] x its requests), which a builder that consumes the device
        # verdict shifts the next step's metadata by.
        self.prev_spec_counts_gpu = None

    def verify_ctx_lens(
        self, context_lens: np.ndarray, num_rejected: np.ndarray | None = None
    ) -> np.ndarray:
        """`batch.context_lens` moved back to the start of this verify window.

        Deferred output: the last step's `num_rejected` slots are still in
        `context_lens`. Undeferred (PP): postprocess already left one run of
        `mtp_k + 1` placeholders, so the shift is 1. Before any sampler output
        there is nothing to shift. Mixed verification supplies decode-local
        counts, including when DSpark shrinks its query width to one.
        """
        if num_rejected is None:
            num_rejected = self.num_rejected
        if num_rejected is None:
            return context_lens
        shift = num_rejected if self.is_deferred_out else 1
        return context_lens - np.asarray(shift, dtype=context_lens.dtype)

    @staticmethod
    def _batch_process_token_ids(token_ids: list) -> list[tuple[int, ...]]:
        """Batch process token_ids: vectorized -1 truncation using numpy."""
        arr = np.array(token_ids, dtype=np.int64)
        mask = arr == -1
        if not mask.any():
            # No -1 sentinel in any row, convert each row to tuple directly
            return [tuple(row) for row in arr.tolist()]
        # Per-row: find first -1, truncate
        # Use argmax on mask; rows without -1 get 0, disambiguate with ~mask.any(axis=1)
        has_sentinel = mask.any(axis=1)
        first_neg = mask.argmax(axis=1)
        result = []
        rows = arr.tolist()
        for i, row in enumerate(rows):
            if has_sentinel[i]:
                result.append(tuple(row[: first_neg[i]]))
            else:
                result.append(tuple(row))
        return result

    def prepare_sampled_ids(
        self,
        batch: ScheduledBatch,
        sampled_token_ids: torch.Tensor,
        sync_event: torch.cuda.Event,
        sampled_logprobs: torch.Tensor | None = None,
        channel_states: torch.Tensor | None = None,
    ) -> tuple[dict[int, tuple[int, ...]], dict[int, list[TokenLogprob]] | None]:
        if not self.is_deferred_out:
            token_ids = sampled_token_ids.tolist()
            req_ids = batch.req_ids
            if token_ids and isinstance(token_ids[0], list):
                processed = self._batch_process_token_ids(token_ids)
            else:
                processed = [(tid,) for tid in token_ids]
            ret = dict(zip(req_ids, processed))
            payload = (
                sampled_logprobs.to("cpu") if sampled_logprobs is not None else None
            )
            logprobs_map = unpack_token_logprobs(
                payload, req_ids, ret, batch.return_logprobs
            )
            return ret, logprobs_map

        early = self._early_taken
        if early is None:
            token_ids = self.recv_async_output(self.token_ids_cpu)
            logprobs = self.recv_logprobs()
        self.send_to_cpu_async(
            sampled_token_ids,
            self.token_ids_cpu,
            sync_event,
            gpu_logprobs=sampled_logprobs,
        )
        if early is not None:
            # Early output: `take_deferred_output` already received the
            # previous step's ids (and set `prev_req_ids`); only this step's
            # copy above is left. Its drafts are still held for
            # `prepare_draft_ids`.
            token_id_dict, logprobs_map = early[0], early[1]
        else:
            token_id_dict, logprobs_map = self._unpack_prev_outputs(token_ids, logprobs)

        self.prev_batch = batch
        self.prev_token_ids = sampled_token_ids
        self.prev_channel_states = channel_states
        return token_id_dict, logprobs_map

    def _unpack_prev_outputs(self, token_ids, logprobs):
        """`prev_batch`'s received ids (and logprobs) keyed by its request ids;
        sets `prev_req_ids`. Empty before the first sampled forward."""
        token_id_dict = {}
        logprobs_map = None
        self.prev_req_ids = None
        if self.prev_batch is not None:
            self.prev_req_ids = self.prev_batch.req_ids
            token_ids_list = (
                token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
            )
            if token_ids_list and isinstance(token_ids_list[0], list):
                processed = self._batch_process_token_ids(token_ids_list)
            else:
                processed = [(tid,) for tid in token_ids_list]
            token_id_dict = dict(zip(self.prev_req_ids, processed))
            if logprobs is not None:
                logprobs_map = unpack_token_logprobs(
                    logprobs,
                    self.prev_req_ids,
                    token_id_dict,
                    self.prev_batch.return_logprobs,
                )
        return token_id_dict, logprobs_map

    def take_deferred_output(
        self,
    ) -> tuple[dict[int, tuple[int, ...]], dict | None, np.ndarray]:
        """Early output: the receive halves of `prepare_sampled_ids` and
        `prepare_draft_ids`, run as soon as this step's target graph is
        launched rather than after its sampling and drafting.

        Everything a deferred step reports belongs to the PREVIOUS step: its
        ids and logprobs (one D2H, waited on before the entry is popped, as
        `recv_async_output` always does), its drafts (the draft D2H queue's
        oldest entry) and its verify counts (already taken). The same FIFO
        entries are taken, in the same order, as the late path takes them;
        only the moment moves. This step's own copies are still enqueued by
        `prepare_sampled_ids` / `prepare_draft_ids`, unchanged.
        """
        assert self.is_deferred_out and self._early_taken is None
        token_ids = self.recv_async_output(self.token_ids_cpu)
        logprobs = self.recv_logprobs()
        token_id_dict, logprobs_map = self._unpack_prev_outputs(token_ids, logprobs)
        drafts = self.recv_draft_token_ids()
        if self.prev_req_ids is None:
            drafts = np.array([], dtype=np.int32)
        self._early_taken = (token_id_dict, logprobs_map, drafts)
        return self._early_taken

    def get_token_locations(
        self, batch: ScheduledBatch, row_offset: int = 0
    ) -> TokenLocations:
        """Map decode-local rows to the previous output-producing batch."""
        prev_req_ids = self.prev_batch.req_ids
        cur_req_ids = batch.req_ids[row_offset:] if row_offset else batch.req_ids
        num_prev = len(prev_req_ids)
        num_cur = len(cur_req_ids)

        prev_id_to_idx = dict(zip(prev_req_ids, range(num_prev)))

        deferred_curr = np.empty(num_cur, dtype=np.intp)
        deferred_prev = np.empty(num_cur, dtype=np.intp)
        new_curr = np.empty(num_cur, dtype=np.intp)
        n_deferred = 0
        n_new = 0

        for cur_idx in range(num_cur):
            prev_idx = prev_id_to_idx.get(cur_req_ids[cur_idx])
            if prev_idx is not None:
                deferred_curr[n_deferred] = cur_idx
                deferred_prev[n_deferred] = prev_idx
                n_deferred += 1
            else:
                new_curr[n_new] = cur_idx
                n_new += 1

        deferred_curr = deferred_curr[:n_deferred]
        deferred_prev = deferred_prev[:n_deferred]
        new_curr = new_curr[:n_new]

        # Every request must be classified exactly once: `deferred_curr` and
        # `new_curr` are what the caller addresses the batch through, so a gap
        # or an overlap would leave a request reading whatever was staged for
        # it -- silently, and only in whatever batch shape produced the gap.
        assert (
            n_deferred + n_new == num_cur
        ), f"{n_deferred} deferred + {n_new} new != {num_cur} requests"
        return TokenLocations(deferred_curr, deferred_prev, new_curr)

    def _publish_input_ids(self, count, group):
        group.set_counts({"input_ids": count, "batch_info": 3})
        group.publish()
        return self.input_ids.gpu[:count]

    @h2d_producer("input_ids", runner="runner")
    def prepare_input_ids(
        self,
        batch: ScheduledBatch,
        max_seqlen_q: int,
        publication_group,
        defer_spec_status: bool = False,
    ) -> torch.Tensor:
        """Prepare the input IDs for the current batch, then take the previous
        step's speculative status.

        ``publication_group`` is the runner's `token_inputs`: the ids go up in
        it with whatever the step's other producers staged.

        Taking that status waits for the previous forward on the GPU, the one
        wait a decode step makes before its own. Staging, publishing and
        filling the ids need none of it, so they go first and run while the
        GPU still works; only what follows (the attention metadata, through
        `num_rejected`) reads the status.

        ``defer_spec_status``: the attention builder advances this step from
        the previous verdict on the device
        (`AttentionMetadataBuilder.consumes_device_verdict`), or the step is a
        prefill, which carries no request over and so reads no status before
        `postprocess`. The step is built as if no draft had been rejected
        (zero counts) and the wait is owed until after the target's launch
        (`take_deferred_spec_status`).
        """
        bs = batch.total_seqs_num
        self.batch_info.np[:] = (
            bs,
            batch.total_tokens_num,
            bs * self.draft_tokens_per_seq,
        )
        input_ids, locs = self._stage_input_ids(batch, max_seqlen_q, publication_group)
        self.carries_over = locs is not None
        # The speculative status queue is filled in postprocess but drained here, so a
        # step whose postprocess is skipped must not drain it: `forward()` bails
        # before postprocess when the batch produces no output (every prefill in
        # it is a middle chunk), and the status it popped belongs to the batch
        # whose deferred tokens the NEXT output-producing step will surface.
        # Draining it here would hand that step `num_rejected=None`.
        if batch.produces_output():
            if defer_spec_status:
                # A count a request of the forward the status is for.
                prev = self.prev_batch
                zeros = np.zeros(0 if prev is None else prev.total_seqs_num, np.int32)
                self.prev_rejected_num, self.prev_bonus_num = zeros, zeros.copy()
                self.spec_status_owed = True
            else:
                self.prev_rejected_num, self.prev_bonus_num = self.recv_spec_status()
        self._status_locs = locs
        if locs is not None:
            self.num_rejected = batch.num_rejected
            self.num_bonus = batch.num_bonus
            self._map_spec_status()
        return input_ids

    def _stage_input_ids(
        self, batch: ScheduledBatch, max_seqlen_q: int, publication_group
    ) -> tuple[torch.Tensor, TokenLocations | None]:
        """`input_ids`, staged and published, with the token locations of a
        decode that carries sequences over (None otherwise).

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens on the
        GPU need to be copied into the corresponding slots into input_ids.
        """
        scheduled_tokens = batch.scheduled_tokens  # tokens per req
        total_tokens_prefill = batch.total_tokens_num_prefill
        total_tokens_decode = batch.total_tokens_num_decode
        total_reqs_prefill = batch.total_seqs_num_prefill
        is_mixed = batch.is_mixed

        # Both paths stage the whole batch once. Only decode rows may gather
        # last step's GPU outputs; prefill tokens always keep the scheduler's
        # exact ids, including a partial prompt also present in prev_batch.
        total_tokens = batch.total_tokens_num
        self.input_ids.np[:total_tokens] = scheduled_tokens[:total_tokens]
        if is_mixed and self.use_spec:
            self.num_rejected = batch.num_rejected
            self.num_bonus = batch.num_bonus
            self.num_rejected[:total_reqs_prefill] = 0
            self.num_bonus[:total_reqs_prefill] = 0
        if total_reqs_prefill and not total_tokens_decode:
            return self._publish_input_ids(total_tokens, publication_group), None

        if not self.is_deferred_out:
            # A P/D producer never speculates (its DP dummy included), so no
            # row here carries drafts. One that did would need the deferred
            # branch's per-request staging: under DP a block drafter's
            # `max_seqlen_q` is the group's maximum, not this batch's row
            # width. Under PP only a producer is held to it; a PP consumer
            # verifies its own drafts below.
            if (
                not self.is_pipeline_parallel or self.is_pd_producer
            ) and batch.num_spec_step:
                raise NotImplementedError(
                    "non-deferred decode got a speculative batch "
                    f"(num_spec_step={batch.num_spec_step})"
                )
            if not self.is_pipeline_parallel:
                return (
                    self._publish_input_ids(total_tokens, publication_group),
                    None,
                )
            if self.use_spec and batch.num_spec_step > 0:
                # PP: the host already holds each row's anchor, so fill only
                # the draft columns.
                bs, lens, cu_np = self.runner.attn_metadata_builder.decode_spans(batch)
                spec = batch.scheduled_spec_decode_tokens[:bs]
                cols = np.arange(spec.shape[1])
                # Row i's drafts land right after its anchor at cu_np[i].
                drafted = cols < (lens[:, None] - 1)
                self.input_ids.np[(cu_np[:bs, None] + 1 + cols)[drafted]] = spec[
                    drafted
                ]
            # Previous step's acceptance counts, read off the batch so every
            # stage (not just the sampling one) rolls its linear-attention
            # state back correctly; unset, GDN assumes 1 accepted token.
            if self.use_spec:
                self.num_rejected = batch.num_rejected
                self.num_bonus = batch.num_bonus
            return (
                self._publish_input_ids(total_tokens, publication_group),
                None,
            )

        # PD consumer first decode: no prior prefill step initialized
        # prev_batch, so use scheduled_tokens directly for this step.
        if self.prev_batch is None:
            return self._publish_input_ids(total_tokens, publication_group), None

        locs = self.get_token_locations(batch, row_offset=total_reqs_prefill)
        deferred_curr_indices = locs.deferred_curr
        deferred_prev_indices = locs.deferred_prev
        new_curr_indices = locs.new_curr
        num_new_seqs = len(new_curr_indices)

        # The GRAPH's row stride, for sizing the padded tail only. NOT a
        # per-request length: dp>1 raises it to the DP-wide maximum.
        tokens_per_seq = max_seqlen_q if self.use_spec else 1

        # ---- One path for every decode step -------------------------------
        # `num_scheduled_tokens` is the one statement of the per-request
        # lengths -- the ragged shrink rewrites it in place, so ragged and
        # rectangular are the same array. Its prefix sum is `cu_seqlens_q`,
        # already published; a second copy is what let the two disagree under DP.
        bs, lens, cu_np = self.runner.attn_metadata_builder.decode_spans(batch)

        # A newly admitted request has no row in `prev_token_ids`, so
        # `fill_deferred_decode_ids` skips it (`src < 0`) and its draft columns
        # must be staged here -- `scheduled_tokens` gave it committed history,
        # correct only at column 0. A batch without drafts (`num_spec_step ==
        # 0`: a P/D producer's decodes and DP dummies) has no draft table.
        #
        # Looped, not scattered: measured, the loop wins below ~24 admissions
        # per step (1.2us at 2) and a ragged scatter is a flat ~8us; above it
        # the scatter wins (12us vs 88us at bs=256). Swap if admissions stop
        # being few.
        if self.use_spec and batch.num_spec_step > 0 and num_new_seqs > 0:
            spec = batch.scheduled_spec_decode_tokens
            for i in new_curr_indices.tolist():
                n_draft = int(lens[i]) - 1
                if n_draft > 0:
                    s = total_tokens_prefill + int(cu_np[i]) + 1
                    row = total_reqs_prefill + i
                    self.input_ids.np[s : s + n_draft] = spec[row, :n_draft]
        src_np = self.decode_src.np[:bs]
        src_np.fill(NEW_SEQUENCE)
        src_np[deferred_curr_indices] = deferred_prev_indices
        group = publication_group
        group.set_counts({"input_ids": total_tokens, "decode_src": bs, "batch_info": 3})
        group.publish()
        # How wide the forward reads: a replayed decode graph takes a fixed
        # `running_bs * tokens_per_seq` whatever the batch scheduled, and `bs`
        # sits between two captured buckets on most steps -- a 65-request batch
        # replays the 128 graph. The kernel zeroes the difference.
        fill_to = total_tokens_decode
        if not is_mixed and not self.runner.enforce_eager:
            gbs = next(
                (g for g in reversed(self.runner.capture_sizes) if g >= bs), None
            )
            if gbs is not None:
                fill_to = max(fill_to, int(gbs) * tokens_per_seq)
        fill = dict(
            out=(
                self.input_ids.gpu[total_tokens_prefill:]
                if total_tokens_prefill
                else self.input_ids.gpu
            ),
            cu=self.runner.forward_vars["cu_seqlens_q"].gpu[: bs + 1],
            src=self.decode_src.gpu[:bs],
            prev_token_ids=self.prev_token_ids,
            draft_token_ids=(
                self.draft_token_ids if self.pre_num_decode_token_per_seq > 1 else None
            ),
            max_tokens_per_seq=int(lens.max()) if bs else 1,
            width=fill_to,
        )
        if (
            envs.ATOM_M3_STEP_PROLOGUE
            and bs == 1
            and not total_tokens_prefill
            and fill_to <= 64
            and fill["draft_token_ids"] is not None
        ):
            # ATOM_M3_STEP_PROLOGUE: the metadata's device shift takes the fill into its launch
            # (`_shift_to_device_verdict`); `flush_fill` runs it alone where no shift does.
            self.pending_fill = fill
        else:
            fill_deferred_decode_ids(**fill)

        # Status remapping addresses the whole batch, while the shared gather
        # above addresses only its decode region.
        if total_reqs_prefill:
            locs = TokenLocations(
                locs.deferred_curr + total_reqs_prefill,
                locs.deferred_prev,
                locs.new_curr + total_reqs_prefill,
            )
        return self.input_ids.gpu[:total_tokens], locs

    # ATOM_M3_STEP_PROLOGUE: this step's deferred fill, until a launch takes it
    pending_fill: dict | None = None

    def flush_fill(self) -> None:
        fill, self.pending_fill = self.pending_fill, None
        if fill is not None:
            fill_deferred_decode_ids(**fill)

    def prepare_draft_ids(
        self, batch: ScheduledBatch, draft_token_ids: torch.Tensor
    ) -> np.ndarray:
        if not self.is_deferred_out:
            # propose() builds this on the drafter's device; the scheduler wants
            # host rows.
            ret = draft_token_ids.cpu().numpy()
        else:
            self.draft_token_ids = draft_token_ids
            self.pre_num_decode_token_per_seq = self.num_spec_tokens + 1
            early = self._early_taken
            if early is not None:
                # Received by `take_deferred_output`; this step's drafts still
                # go down below, behind the previous step's.
                self._early_taken = None
                self.send_draft_token_ids_to_cpu(draft_token_ids)
                return early[2]
            token_ids = self.recv_draft_token_ids()
            self.send_draft_token_ids_to_cpu(draft_token_ids)
            ret = (
                token_ids
                if self.prev_req_ids is not None
                else np.array([], dtype=np.int32)
            )
        return ret


def _profile_runner_stage(method):
    """Annotate runner stages only while its torch profiler is active."""
    name = method.__name__
    label = f"ATOM::{name}"

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "profiler", None) is None:
            return method(self, *args, **kwargs)
        stage_label = label
        if name == "forward":
            batch = args[0] if args else kwargs["batch"]
            stage_label += (
                f" tokens={batch.total_tokens_num}"
                f" prefill={batch.total_seqs_num_prefill}"
                f" decode={batch.total_seqs_num_decode}"
            )
        with record_function(stage_label):
            return method(self, *args, **kwargs)

    return wrapped


def _hands_back_dp_vote(method):
    """ATOM_DP_STATE_VOTE_PIGGYBACK: the group's state vote from the step's DP
    metadata gather rides back on the forward's output
    (`ScheduledBatchOutput.dp_vote`), for the engine core's next round. One
    left over from an earlier forward is dropped first, so an output never
    carries a vote its own step did not gather."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        take_last_dp_vote()
        out = method(self, *args, **kwargs)
        vote = take_last_dp_vote()
        if vote is not None and out is not None:
            out.dp_vote = vote
        return out

    return wrapped


def _pp_stage_step(method):
    """Bracket a forward for `pp_stage_metrics` (a PP stage's TP rank 0)."""

    @wraps(method)
    def wrapped(self, batch, *args, **kwargs):
        metrics = getattr(self, "pp_stage_metrics", None)
        if metrics is None:
            return method(self, batch, *args, **kwargs)
        metrics.step_begin(batch)
        output = method(self, batch, *args, **kwargs)
        metrics.step_end()
        return output

    return wrapped


def _pp_stage_part(part):
    """Charge a runner method's wall time to `part` of `pp_stage_metrics`."""

    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            metrics = getattr(self, "pp_stage_metrics", None)
            if metrics is None:
                return method(self, *args, **kwargs)
            with metrics.timed(part):
                return method(self, *args, **kwargs)

        return wrapped

    return decorate


def _forward_cpu_groups():
    """The CPU groups of the ranks that run one request's forward together:
    its TP group, then its PCP group, each when it has more than one rank."""
    if not torch.distributed.is_initialized():
        return ()
    return tuple(
        group.cpu_group
        for group in (get_tp_group(), get_pcp_group())
        if group.world_size > 1
    )


def _stage_gate_poll_us(config) -> int:
    """How often a PP stage's forward_vars slot gate polls its event, in us
    (ATOM_GATE_WAIT_POLL_US); 0, `synchronize()`, without PP, whose single
    slot gates only the previous forward's uploads."""
    if config.pipeline_parallel_size <= 1:
        return 0
    return envs.ATOM_GATE_WAIT_POLL_US


def _any_greedy(batch: ScheduledBatch, all_greedy: bool) -> bool:
    """Whether any scheduled request samples greedily, read on the CPU.

    The sampler's greedy-row correction (an argmax over the vocabulary and a
    select) only changes greedy rows; with none in the batch it is skipped.
    Read off the batch's requested temperatures (``prepare_sample`` clamps a
    copy of them) with the sampler's own threshold, so a request the sampler
    treats as greedy always counts.
    """
    if all_greedy:
        return True
    temperatures = batch.temperatures[: batch.total_seqs_num]
    return bool((temperatures <= SAMPLER_EPS).any())


class ModelRunner:
    # The verify head (`_bind_verify_head`), None where the logits are the
    # head output; whether this step deferred the previous verify's status
    # past the target's launch (`prepare_model`).
    verify_head: VerifyHead | None = None
    spec_status_deferred = False
    # Last PP stage whose loop collects its outputs late (the IPC boundary, or
    # ATOM_PP_LAST_ASYNC_OUT over NCCL): return before the sampled ids reach
    # the host, once the stage loop asks (`set_pp_async_out`).
    _pp_last_async_out = False
    # A PP stage's forward_vars slot gate polls its event this often (us)
    # instead of synchronizing (ATOM_GATE_WAIT_POLL_US, read once at start;
    # `_gate_staging_reuse`); 0 without PP.
    _gate_wait_poll_us: int = 0

    # Bytes of the paged KV pool a connector allocated outside the torch
    # allocator (`KVConnectorFactory.allocate_kv_pool`), which the allocation
    # cross-check in `allocate_kv_cache` cannot see.
    _kv_pool_outside_torch_bytes: int = 0
    # The state owner's region at the end of the paged pool's allocation, from
    # `_carve_paged_pool` until `_allocate_per_req_state` hands it over; None
    # where its per-request state is allocated apart.
    _per_req_backing: torch.Tensor | None = None
    # Whether this step may take the previous verify's verdict on the device
    # (`_device_verdict_eligible`); the builder decides
    # (`AttentionMetadataBuilder.consumes_device_verdict`).
    device_verdict_eligible = False
    # Rank 0's channel to send a decode step's output before the step returns
    # (`_early_output_step`); set by the worker process.
    early_output_sink = None
    # Rank 0's `first_tokens.FirstTokenSender` (ATOM_DSPARK_PD_REPLY_AT_LAUNCH),
    # set by the worker process: a pass that finishes prompts may reply when it
    # is launched (`_first_tokens_follow`).
    first_token_sink = None
    # `ATOM_M3_DEVICE_VERDICT` / `ATOM_DSPARK_EARLY_OUTPUT`, read at `__init__`:
    # the device verdict off, on one engine only, or on a DP group too.
    _device_verdict_on = False
    _device_verdict_dp = False
    _early_output_on = False
    # Decode steps since the last device-verdict report, and how many of them
    # took the verdict on the device (`_note_device_verdict`).
    _dv_decode_steps = 0
    _dv_device_steps = 0
    _dv_reported = False
    # The MiniMax-M3 indexer-CP gate (`_gate_index_local`): (min context, most
    # requests, ATOM_M3_INDEXER_CP_AGREE_CHECK), set by `capture_cudagraph`
    # once it recorded the local decode graphs; None keeps CP on every step.
    _index_local_gate: tuple[int, int, bool] | None = None
    # Whether a decode graph's hidden states and the drafter's taps are read
    # where its forward wrote them (ATOM_DSPARK_TAPS_BY_REF), set by
    # `capture_cudagraph` for the graphs it records.
    _graphs_hold_outputs = False

    def __init__(self, rank: int, config: Config):
        # This process was spawned: it loads the extensions (ATOM_EXTENSIONS) itself.
        extensions.load_extensions()
        self.config = config
        self.structured_output = None
        self.structured_compile_executor = None
        self.structured_compilations = OrderedDict()
        from atom.model_engine.multimodal_runtime import VisionEmbeddingCache

        self.vision_embeddings = VisionEmbeddingCache()
        # Readers of an encoder server's image embeddings, one per transport,
        # built on first use; None where the transport cannot start here.
        self.ec_readers = {}
        self.mark_trace = getattr(config, "mark_trace", False)
        from atom.utils.graph_marker import set_graph_marker_enabled

        set_graph_marker_enabled(self.mark_trace)
        set_current_atom_config(config)
        hf_config = config.hf_config
        self.block_size = config.kv_cache_block_size
        self.kv_cache_dtype = config.kv_cache_dtype
        self.enforce_eager = config.enforce_eager
        # world_size: the logical TP width, i.e. how many shards each weight is
        # cut into -- what the KV-head math below divides by.
        # tp_world_size: how many of those shards have a process.
        # They differ only under simulated TP.
        self.world_size = config.tensor_parallel_size
        self.tp_world_size = config.tp_world_size
        self.rank = rank
        self.label = f"Model Runner{rank}/{self.tp_world_size}"
        # Rank 0's channel to send a decode step's output before the step
        # returns (`_early_output_step`); set by the worker process, None on
        # the other ranks.
        self.early_output_sink = None
        # Read once, alike on every rank (one environment): whether a deferred
        # DSpark decode may take the previous verdict on the device
        # (`_device_verdict_eligible`) and send its output early
        # (`_early_output_step`). The device verdict by default on one engine
        # only, the C4 decode it was measured on; a DP group asks for it.
        device_verdict = envs.ATOM_M3_DEVICE_VERDICT
        self._device_verdict_on = device_verdict is not False
        self._device_verdict_dp = device_verdict is True
        self._early_output_on = envs.ATOM_DSPARK_EARLY_OUTPUT
        # Where the paged pool's bytes come from, resolved on first use
        # (`_kv_pool_memory`).
        self._kv_pool_memory_provider = None
        self._dynamic_chunking = DynamicChunkingWorker(self)
        self.hf_text_config = get_hf_text_config(hf_config)
        # Which attention this model's config asks for. The runner holds the
        # answer, not the question: what makes a model MLA or a hybrid is the
        # selector's to know, and it is asked the same way of a draft.
        self.attn_family = attn_family(self.hf_text_config)

        rope_parameters = getattr(self.hf_text_config, "rope_parameters", None) or {}
        self.use_mrope = "mrope_section" in rope_parameters
        self.has_mla_indexer = has_mla_indexer(self.hf_text_config)
        # Initialize profiler for this rank (before _setup_device_and_distributed
        # so that dp config fields are still at their original values)
        self.profiler = None
        self.profiler_dir = None
        dp_rank_local = config.parallel_config.data_parallel_rank_local or 0
        if dp_rank_local > 0 or config.parallel_config.data_parallel_size > 1:
            self.rank_name = f"dp{dp_rank_local}_tp{rank}"
        else:
            self.rank_name = f"rank_{rank}"
        if config.torch_profiler_dir is not None:
            rank_name = self.rank_name
            if config.pipeline_parallel_size > 1:
                rank_name = (
                    f"pp{config.parallel_config.pipeline_parallel_rank}_{rank_name}"
                )
            self.profiler_dir = os.path.join(config.torch_profiler_dir, rank_name)
            os.makedirs(self.profiler_dir, exist_ok=True)

        self.attn_backend = get_attn_backend(self.attn_family)
        self._setup_device_and_distributed(rank, config)

        self.capture_sizes = [0]  # for eager fallback
        # The same ladder as an ASCENDING int32 array, which is what
        # `ForwardMode.decide` searches. Separate from the list because the list
        # is re-sorted in both directions during capture; rebound (never
        # mutated) once capture narrows it, so a search cannot read a transient
        # order.
        self.capture_sizes_np = np.asarray(self.capture_sizes, dtype=np.int32)
        # Every DP rank's running tokens, settled in place each step
        # (`ForwardMode.decide`).
        self.running_tokens_per_dp_rank = np.zeros(
            self.config.parallel_config.data_parallel_size, dtype=np.int32
        )
        # Decode request buckets `capture_cudagraph` records; None until it
        # has (and whenever it never does).
        self.req_graph: ReqGraph | None = None
        # Whether it recorded every bucket that splits (`decode_bucket_splits`)
        # as a TBO graph, so a decode the DP group splits replays
        # (`ForwardMode.decide`).
        self.tbo_decode_graphs = False
        # The last step's DP sync (`prepare_model`); None before the first.
        self.step_dp_sync: DPSyncResult | None = None

        init_exit_handler(self)
        default_dtype = self.config.torch_dtype
        torch.set_default_dtype(default_dtype)
        torch.set_default_device(self.device)
        # Every PP stage runs the verify window, drafter or not: its width
        # sizes the KDA conv state and MLA work metadata.
        use_spec = bool(self.config.speculative_config)
        self.num_spec_tokens = (
            self.config.speculative_config.num_speculative_tokens if use_spec else 0
        )

        self._pp_pending_send: list = []
        # PP boundary over HIP IPC (`pp_ipc`), its ends built on first use.
        self._pp_ipc = pp_ipc_enabled(config)
        self._pp_ipc_rx = None
        self._pp_ipc_tx = None
        self._pp_pending_out: list = []
        self.tokenID_processor = tokenIDProcessor(
            self,
            self.config.max_num_batched_tokens,
            use_spec,
            self.num_spec_tokens,
        )
        self.sampler = sampler_from_config(config)
        # Each `RequiredChannel` a batch has carried, as the kernels read it.
        self._device_channels: dict[RequiredChannel, DeviceChannel] = {}
        self.arange_np = np.arange(
            max(
                self.config.max_num_seqs + 1,
                self.config.max_model_len,
                self.config.max_num_batched_tokens,
            ),
            dtype=np.int64,
        )

        self.model = get_model(config, self.device, self._build_and_load_model)
        # After weight processing, before warmup and capture. Here rather than in
        # the loader so a runner that builds its model differently still sets it.
        from atom.model_ops.fused_moe.sp_mega_moe import initialize_sp_mega_moe

        self.sp_mega_moe = initialize_sp_mega_moe(self.model, config)

        # Optional debug instrumentation; no-op when env vars unset.
        # See atom/utils/debug_helper/.
        from atom.utils.debug_helper import (
            install_block_forward_hooks,
            maybe_dump_weights_and_exit,
        )

        _n_fwd_hooks = install_block_forward_hooks(self.model)
        if _n_fwd_hooks > 0:
            logger.info(f"[ATOM_FWD_DUMP] {_n_fwd_hooks} Block forward hooks installed")
        maybe_dump_weights_and_exit(self.model)

        if self.config.speculative_config and get_pp_group().is_last_rank:
            self.drafter = self._build_and_load_drafter()
            self.rejection_sampler = RejectionSampler(
                synthetic_acceptance_rates=(
                    self.config.speculative_config.synthetic_acceptance_rates
                )
            )
            # A block drafter's width reads the loaded draft model's window.
            self.tokenID_processor.draft_tokens_per_seq = (
                self.drafter.draft_tokens_per_seq
            )
            # NOTE: aux-hidden-state capture is armed AFTER the optional TBO wrap
            # below, so the drafter's capture hook lands on the object whose
            # forward returns the final (concatenated) output. See arm_aux_capture.

        torch.set_default_device(self.device)
        self.async_execute_stream = torch.cuda.Stream(self.device)
        self.allocate_forward_vars()
        self._arm_lossless(config)
        self.attn_metadata_builder = self.attn_backend.get_builder_cls()(
            model_runner=self
        )
        # Sub-pool sizing needs a memory profile, so it cannot run until after
        # warmup. Install the empty plan now: `warmup_model` below drives the
        # builder through paths that ask for their entry counts, and those must
        # read 0 ("no pool yet") rather than trip over a missing attribute.
        self.pool_plan = PoolPlan.empty()
        self.state_runtime = StateRuntime()
        # Sanity-check: a builder declaring a per-request state pool needs a
        # config `holds_per_request_state` answers yes for; otherwise sequences
        # get no slot and the builder silently reads tensor[-1] on first decode.
        if self._state_pool_names():
            from atom.model_engine.per_request_state import holds_per_request_state

            mt = self.config.hf_config.model_type
            assert holds_per_request_state(self.config), (
                f"Attention builder {type(self.attn_metadata_builder).__name__} "
                f"declares a per-request state pool but model_type={mt!r} holds "
                "no per-request state (`per_request_state.STATE_MODEL_TYPES` or a "
                "registered provider); sequences would get no slot "
                "(silent corruption)."
            )
        if config.enable_tbo:
            dp_gather_scatter = (
                config.enable_dp_attention and not config.enable_expert_parallel
            )
            self.model = UBatchWrapper(
                self.model,
                attn_metadata_builder=self.attn_metadata_builder,
                dp_gather_scatter=dp_gather_scatter,
            )
            logger.info("TBO enabled: model wrapped with UBatchWrapper")
        if sp_is_enabled():
            self.model = SPModelWrapper(self.model)
        drafter = getattr(self, "drafter", None)
        if drafter is not None:
            drafter.arm_aux_capture(self.model)
        self.pp_aux_relay = PPAuxRelay.build(self.config, self.model, self.device)
        self._refuse_unrelayed_pp_taps(drafter)
        installer = mono_decode_installers.get(hf_config.architectures[0])
        if installer is not None:
            self.model = resolve_obj_by_qualname(installer)(
                self.model,
                config,
                drafter,
                metadata_builder=self.attn_metadata_builder,
            )
        self._bind_verify_head()
        self._init_dp_argmax_head()
        # A model that can run a whole decode step itself (sampling and
        # verification included); see run_model.
        self._step_override = (
            self.model.step_override
            if isinstance(self.model, StepOverrideModel)
            else None
        )
        self._served = None
        self._bind_draft_state()
        # what it checks just before ids are handed out (``postprocess``): a step it served that went wrong raises
        self._settle_outputs = (
            self.model.settle_outputs
            if isinstance(self.model, StepOverrideModel)
            else None
        )
        # Read once here, so the gate costs no env read per forward and a
        # malformed value fails the start.
        self._gate_wait_poll_us = _stage_gate_poll_us(config)
        self._init_forward_vars_ring()
        self._init_h2d_publication()
        if config.enable_mixed_prefill_decode:
            # Before warmup's memory profile, so the KV budget counts them.
            self.attn_metadata_builder.build_mixed_prefill_banks()
        self.forward_done_event = torch.cuda.Event()
        initialize_eplb_runtime(self)
        self._maybe_warmup()

        # Restore the implicit CPU default. An explicit "cpu" leaves a
        # DeviceContext intercepting every torch call during serving, including
        # tensor views and Triton's pointer/stride specialization queries.
        torch.set_default_device(None)
        torch.set_default_dtype(default_dtype)

        if self.config.compilation_config.level == 1:
            self.model = torch.compile(self.model, fullgraph=True, backend="eager")
            if hasattr(self, "drafter"):
                self.drafter.model = torch.compile(
                    self.drafter.model, fullgraph=True, backend="eager"
                )

        # Install after initialization warmup, which is not request traffic.
        # Graph capture runs later via RPC and bypasses run_model, so its
        # timing decorator does not run during capture.
        engine_role = worker_engine_role(config)
        timing_event = (
            (lambda: torch.cuda.Event(enable_timing=True))
            if envs.ATOM_ENABLE_METRICS_DEVICE_TIMER
            else None
        )
        self.gpu_forward_metrics = None
        if timing_event is not None:
            self.gpu_forward_metrics = GPUForwardMetrics(
                timing_event,
                dp_rank=config.parallel_config.data_parallel_rank,
                pp_rank=config.parallel_config.pipeline_parallel_rank,
                tp_rank=self.rank,
                engine_role=engine_role,
            )
        # A PP stage's step time by part, on its TP rank 0; device parts need
        # the timer. PP runs eager, so no mark lands in a captured graph.
        self.pp_stage_metrics = None
        if config.pipeline_parallel_size > 1 and self.rank == 0:
            self.pp_stage_metrics = PPStageMetrics(
                config.parallel_config.pipeline_parallel_rank,
                timing_event,
                dp_rank=config.parallel_config.data_parallel_rank,
                engine_role=engine_role,
            )

    def _init_dp_argmax_head(self):
        """Under `ATOM_DP_LM_HEAD_MODE=argmax`, check for the model's one
        DP-sharded `ParallelLMHead`, its logits the head output and no draft
        verified (startup fails otherwise), and bind the sampler that passes
        its greedy ids through."""
        if envs.ATOM_DP_LM_HEAD_MODE != "argmax":
            return
        from atom.model_ops.embed_head import ParallelLMHead

        heads = [m for m in self.model.modules() if isinstance(m, ParallelLMHead)]
        if (
            self.verify_head is not None
            or self.config.speculative_config
            or len(heads) != 1
            or not heads[0].dp_shards_vocab
        ):
            raise ValueError(
                "ATOM_DP_LM_HEAD_MODE=argmax needs pure DP (TP 1, DP > 1, the "
                "vocab divisible by DP), one ParallelLMHead whose logits are the "
                "model's head output, and no speculative decoding"
            )
        self.sampler = GreedyIdsOrSample(self.sampler)

    def poll_forward_metrics(self):
        if self.gpu_forward_metrics is not None:
            self.gpu_forward_metrics.poll()
        if self.pp_stage_metrics is not None:
            self.pp_stage_metrics.poll()

    def _build_and_load_model(
        self, config: Config, model_class: type, device: torch.device
    ) -> torch.nn.Module:
        """Construct the model and load its weights (from disk, or a weight
        cache daemon's under ATOM_PRELOAD): the loader ``get_model`` calls.

        Override point: subclasses (e.g. the rapidserve decode process) may
        construct on the meta device and import weights via IPC instead.
        """
        # A weight cache daemon's weights, if it can give them.
        model = load_from_cache(config, model_class, device, rank=self.rank)
        if model is not None:
            return model
        model = build_model(config, model_class, device)
        load_start = time.perf_counter()
        loaded = load_weights(model, config)
        # Here, not in load_weights: the weight-cache daemon loads through that
        # too, and what a hook does there (GPU state, module globals) would be
        # exported to clients, which run the hooks themselves on a cache hit.
        run_post_load_hooks(model)
        # The parameters the checkpoint wrote, by name; None if none was read.
        self._checkpoint_param_names = None if config.load_dummy else frozenset(loaded)
        load_elapsed = time.perf_counter() - load_start
        logger.info(
            f"[{self.rank_name}] Model load done: {config.model} "
            f"(weights loaded in {load_elapsed:.2f}s)"
        )
        return model

    def _build_and_load_drafter(self) -> Drafter:
        """Construct the drafter and load its weights, sharing with the loaded
        model what the draft does not hold itself."""
        drafter = load_drafter_from_cache(
            self.config, self.device, self, self.model, rank=self.rank
        )
        if drafter is not None:
            return drafter
        drafter = construct_drafter(self.config, self.device, self)
        logger.info("Loading drafter model...")
        load_start = time.perf_counter()
        drafter.load_model(self.model)
        run_post_load_hooks(drafter.model)
        load_elapsed = time.perf_counter() - load_start
        logger.info(
            f"[{self.rank_name}] Drafter load done: "
            f"{self.config.speculative_config.method} "
            f"(weights loaded in {load_elapsed:.2f}s)"
        )
        return drafter

    def _maybe_warmup(self):
        """Run model warmup. Override point: the rapidserve decode process
        skips warmup since it imports weights/kvcache from prefill later."""
        self.warmup_model()
        logger.info(f"Model warmup done: {self.config.model}")

    def _kv_budget_extra_reserve(self, total_bytes: int) -> int:
        """Extra GPU bytes to hold back from the KV cache budget beyond the
        base overhead. Base runner reserves nothing; override point for
        setups that share the GPU with another process."""
        return 0

    def _setup_device_and_distributed(self, rank: int, config: Config):
        self.device = init_model_env(config, rank)

        from atom.utils.tbo.ubatching import initialize_dp_metadata_sync

        initialize_dp_metadata_sync(get_dp_group())

    def _get_cumsum_and_arange(
        self,
        num_tokens: np.ndarray,
        cumsum_dtype: np.dtype | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get the cumulative sum and batched arange of the given array.
        # E.g., [2, 5, 3] -> ([2, 7, 10], [0, 1, 0, 1, 2, 3, 4, 0, 1, 2])
        # Equivalent to but faster than:
        # np.concatenate([np.arange(n) for n in num_tokens])
        """
        # Step 1. [2, 5, 3] -> [2, 7, 10]
        cu_num_tokens = np.cumsum(num_tokens, dtype=cumsum_dtype)
        total_num_tokens = cu_num_tokens[-1]
        # Step 2. [2, 7, 10] -> [0, 0, 2, 2, 2, 2, 2, 7, 7, 7]
        cumsums_offsets = np.repeat(cu_num_tokens - num_tokens, num_tokens)
        # Step 3. [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        arange = self.arange_np[:total_num_tokens] - cumsums_offsets

        return cu_num_tokens, arange

    def _ec_reader(self, handle, dtype):
        """This rank's reader for ``handle``'s transport, built on first use,
        or None where it cannot start: this rank then encodes the images."""
        transport = handle.get("transport") if isinstance(handle, dict) else None
        if not isinstance(transport, str):
            return None
        if transport not in self.ec_readers:
            from atom.ec_transfer import create_reader

            # Sized for the first request's rows and grown on demand: a
            # buffer for the longest prompt is 12 GiB at MiniMax-M3's 1M
            # context, allocated outside the KV cache's share of the GPU. A
            # request's image rows never outnumber its prompt's tokens.
            row_bytes = self.config.hf_config.hidden_size * dtype.itemsize
            max_bytes = self.config.max_model_len * row_bytes
            rows = handle.get("rows")
            first = rows * row_bytes if type(rows) is int and rows > 0 else row_bytes
            try:
                self.ec_readers[transport] = create_reader(
                    transport,
                    min(first, max_bytes),
                    self.device,
                    max_bytes=max_bytes,
                    kv_transfer_config=getattr(self.config, "kv_transfer_config", None),
                )
            # Unknown transport (ValueError), missing library (RuntimeError,
            # ImportError), or no memory or HCA for the engine (RuntimeError).
            except (ImportError, OSError, RuntimeError, ValueError) as e:
                logger.warning(
                    "Cannot read image embeddings over %r here (%s); "
                    "this server runs the vision tower for them",
                    transport,
                    e,
                )
                self.ec_readers[transport] = None
        return self.ec_readers[transport]

    def read_image_embeddings(self, handle, cache_seed, dtype):
        """The rows an encoder server stored for ``cache_seed``, or None when
        this rank must run its own vision tower."""
        reader = self._ec_reader(handle, dtype)
        rows = None if reader is None else reader.get(handle, cache_seed, dtype)
        # Every rank of the forward takes E's rows, or none does: E's rows and
        # a rank's own tower's need not be bit-identical, and mixing them
        # would split the ranks' activations. Each rank reaches this call for
        # the same request at the same point of the step.
        agreed = rows is not None
        for group in _forward_cpu_groups():
            agreed = group_agree(agreed, group)
        if not agreed:
            logger.warning(
                "Image embeddings over %r are unavailable%s; running the vision tower",
                handle.get("transport") if isinstance(handle, dict) else None,
                "" if rows is None else " on another rank",
            )
            return None
        return rows

    def release_multimodal_requests(self, request_ids):
        self.vision_embeddings.release(request_ids)

    def release_requests(self, constraint_ids, multimodal_ids, attention_ids):
        """Free what finished requests held on this worker, in the one call of
        `EngineCore._release_request_resources`: their token constraints,
        their vision embeddings, and the attention builder's per-request
        state."""
        if constraint_ids:
            self.release_constraints(constraint_ids)
        if multimodal_ids:
            self.release_multimodal_requests(multimodal_ids)
        if attention_ids:
            self.attn_metadata_builder.release_requests(attention_ids)

    def exit(self):
        if not self.still_running:
            return
        self.still_running = False
        self.vision_embeddings.clear()
        if self.structured_compile_executor is not None:
            self.structured_compile_executor.shutdown(wait=True, cancel_futures=True)
        # 0. Join any offload connector's copy threads. Its ThreadPoolExecutors
        #    are non-daemon, so leaving them running wedges interpreter shutdown
        #    or races an in-flight copy against atexit. Must run BEFORE the KV
        #    pool it copies out of is dropped and before the dist env goes away.
        #    Guarded: only offload workers define close() (moriio etc. do not).
        connector = get_kvconnector()
        close = getattr(connector, "close", None) if connector is not None else None
        if callable(close):
            close()
        builder = getattr(self, "attn_metadata_builder", None)
        if builder is not None:
            builder.close()
        for end in (
            getattr(self, "_pp_ipc_rx", None),
            getattr(self, "_pp_ipc_tx", None),
        ):
            if end is not None:
                end.close()
        # MegaMoE's arenas live on the EP all2all manager's cco communicator,
        # and SP MegaMoE's runtime on the SP group; destroy_dist_env() destroys
        # both. A close error propagates once the rest of the teardown has run.
        try:
            sp_mega_moe = getattr(self, "sp_mega_moe", None)
            if sp_mega_moe is not None:
                sp_mega_moe.close()
            if envs.ATOM_MORI_V2:
                from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
                    close_mega_transports,
                )

                close_mega_transports()
        finally:
            # 1. Destroy distributed env (NCCL + CustomAllreduce + process groups)
            #    Must happen while ops module is still alive for CustomAllreduce
            #    cleanup.
            destroy_dist_env()
            # 2. Release CUDA graphs
            self.req_graph = None
            # 3. Release GPU tensors. `kv_cache` is the whole paged pool -- the
            # scales and any indexer cache are regions of it, not attributes.
            for attr in (
                "kv_cache",
                "mamba_k_cache",
                "mamba_v_cache",
                "kpool_tail_cache",
            ):
                if hasattr(self, attr):
                    delattr(self, attr)
            if hasattr(self, "model"):
                del self.model
            if hasattr(self, "drafter"):
                del self.drafter
            torch.cuda.empty_cache()
        return True

    def start_profiler(self, trace_name: str | None = None):
        """
        Start profiling for this rank.

        Set ATOM_PROFILER_RECORD_SHAPES, ATOM_PROFILER_WITH_STACK, or
        ATOM_PROFILER_PROFILE_MEMORY to "1"/"0" to enable/disable the matching
        profiler option. Any left unset falls back to ATOM_PROFILER_MORE, which
        enables all three when "1" (default: all disabled).
        """
        if self.profiler_dir is not None and self.profiler is None:
            record_shapes = envs.ATOM_PROFILER_RECORD_SHAPES
            with_stack = envs.ATOM_PROFILER_WITH_STACK
            profile_memory = envs.ATOM_PROFILER_PROFILE_MEMORY
            model_name = os.path.basename(self.config.model.rstrip("/"))
            safe_model_name = "".join(
                c if c.isalnum() or c in ("_", "-", ".") else "_" for c in model_name
            )
            worker_name = safe_model_name or "trace"
            if isinstance(trace_name, str) and trace_name:
                worker_name = "".join(
                    c if c.isalnum() or c in ("_", "-", ".") else "_"
                    for c in trace_name
                )
            if worker_name == "capture_graph" and safe_model_name:
                worker_name = f"{worker_name}_{safe_model_name}"
            output_prefix = os.path.join(self.profiler_dir, worker_name)

            def _on_trace_ready(prof):
                import gzip as _gzip

                # Use a short human-readable timestamp in file name.
                ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                ms = int((time.time() % 1) * 1000)
                output_path = f"{output_prefix}_ts_{ts}_{ms:03d}.pt.trace.json.gz"
                tmp_json_path = output_path[:-3]
                try:
                    t0 = time.monotonic()
                    prof.export_chrome_trace(tmp_json_path)
                    # Chunked gzip: read 64 MB at a time to avoid loading
                    # the entire JSON (~30 GB) into memory at once. Level 3,
                    # not the default 9, since stop_profile waits for it: on
                    # a PP8 stage trace it is ~6x faster, for a file ~25% larger.
                    with (
                        open(tmp_json_path, "rb") as src,
                        _gzip.open(output_path, "wb", compresslevel=3) as dst,
                    ):
                        while chunk := src.read(64 * 1024 * 1024):
                            dst.write(chunk)
                    os.remove(tmp_json_path)
                    sz = os.path.getsize(output_path)
                    logger.info(
                        "Rank %d: trace exported to %s (%.1f MB, %.1fs)",
                        self.rank,
                        output_path,
                        sz / 1e6,
                        time.monotonic() - t0,
                    )
                except Exception:
                    logger.exception(
                        "Rank %d: failed to export trace to %s",
                        self.rank,
                        output_path,
                    )
                    for p in (tmp_json_path, output_path):
                        if os.path.exists(p):
                            os.remove(p)

            self.profiler = torch_profiler.profile(
                activities=[
                    torch_profiler.ProfilerActivity.CPU,
                    torch_profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=record_shapes,
                with_stack=with_stack,
                profile_memory=profile_memory,
                on_trace_ready=_on_trace_ready,
            )
            self.profiler.__enter__()
            logger.info(
                "Rank %d: profiler started "
                "(record_shapes=%s, with_stack=%s, profile_memory=%s, dir=%s)",
                self.rank,
                record_shapes,
                with_stack,
                profile_memory,
                self.profiler_dir,
            )
        return True

    def stop_profiler(self):
        """Stop profiling for this rank.

        Returns a dict with ``trace_dir`` and ``elapsed`` so the caller
        can report where the trace was written.
        """
        if self.profiler is None:
            return {"trace_dir": self.profiler_dir, "elapsed": 0.0}
        t0 = time.monotonic()
        logger.info("Rank %d: stopping profiler...", self.rank)
        try:
            self.profiler.__exit__(None, None, None)
        except Exception:
            logger.exception("Rank %d: profiler stop failed", self.rank)
        finally:
            self.profiler = None
        elapsed = round(time.monotonic() - t0, 1)
        logger.info(
            "Rank %d: profiler stop completed in %.1fs",
            self.rank,
            elapsed,
        )
        return {"trace_dir": self.profiler_dir, "elapsed": elapsed}

    def debug(self, *args: Any):
        if self.rank == 0:
            logger.info(*args)

    def dummy_execution(self, dp_vote: tuple[int, ...] | None = None):
        """A step that keeps an idle rank in its DP group's collectives. It
        schedules nothing: `ForwardMode.decide` gives it the group's phase and
        width, and every row it runs is padding. ``dp_vote``: the engine's
        state-vote flags for the step (ATOM_DP_STATE_VOTE_PIGGYBACK).
        """
        # The scheduler's spec width, not the drafter's. On a P/D producer the
        # real decodes are q=1, and under DP an idle rank's dummy is unified
        # with them: a q=mtp_k+1 dummy would hand the uniform decode
        # collectives a different `running_tokens` than its peers'.
        mtp_k = (
            self.drafter.mtp_k
            if hasattr(self, "drafter") and not self.tokenID_processor.is_pd_producer
            else 0
        )
        batch = ScheduledBatch(
            seqs={},
            num_scheduled_tokens=[],
            total_tokens_num=0,
            num_spec_step=mtp_k,
        )
        batch.dp_vote = dp_vote
        return self.forward(batch)

    def prefill_token_graphs(self) -> bool:
        """Whether a prefill step replays token graphs -- a bucket some prefill
        record pass captured -- which is what makes a DP rank with no prefill of
        its own give its decode up for an idle step in its peers' prefill
        (`Scheduler.prefill_token_graphs`)."""
        return bool(TokenGraph.captured_sizes("prefill"))

    def warmup_max_tokens(self) -> int:
        """Tokens one warmup forward carries: the activation peak KV sizing allows."""
        max_tokens = self.config.max_num_batched_tokens
        if not self.config.enable_dp_attention:
            max_tokens //= get_dp_group().world_size
        pcp_size = self.config.prefill_context_parallel_size
        if pcp_size > 1:
            max_tokens = max(1, max_tokens // pcp_size)
        return max_tokens

    def warmup_model(self):
        start_time = time.time()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_model_len = self.config.max_model_len
        dp_size = get_dp_group().world_size
        warmup_max_tokens = self.warmup_max_tokens()

        num_seqs = min(warmup_max_tokens // max_model_len, self.config.max_num_seqs)

        # torch.compile's mark_dynamic can't make a size-1 batch dim dynamic, so
        # a DSpark block drafter (rows == num_seqs) must first-compile at B >= 2
        # (EAGLE gets that free -- its first draft step is a many-row prefill).
        # Other cases only need the usual >= 1 floor. From the config: under PP
        # only the last stage has a drafter, and every stage runs the same rows.
        # Never past max_num_seqs: the step buffers hold that many, and a
        # deployment that never batches two requests never needs the batch
        # dim dynamic.
        spec_config = self.config.speculative_config
        min_seqs = 2 if spec_config and spec_config.use_dspark() else 1
        num_seqs = max(num_seqs, min(min_seqs, self.config.max_num_seqs))

        # Split the token budget across the seqs so >1 sequences never exceed it
        # (peak memory unchanged); a lone seq keeps up to max_model_len.
        seq_len = max(1, min(max_model_len, warmup_max_tokens // num_seqs))

        if warmup_max_tokens < max_model_len:
            logger.warning(
                f"{self.label}: dp_size={dp_size}, dp_attn={self.config.enable_dp_attention}, "
                f"warmup_max_tokens={warmup_max_tokens} < max_model_len={max_model_len}. "
                f"Using {num_seqs} seq(s) with length {seq_len} for warmup."
            )

        # Peak-prefill warmup does not cover every Triton specialization,
        # such as Qwen GDN short tails with T < 64. The first request using an
        # unseen key may still compile/autotune; repeated keys reuse the cache.
        # Dedicated scratch warmup is tracked in ROCm/ATOM issue #4077.
        def dummy_batch():
            seqs = [
                Sequence(
                    [0] * seq_len,
                    block_size=self.block_size,
                )
                for _ in range(num_seqs)
            ]
            for seq in seqs:
                seq.type = SequenceType.PREFILL
            seqs = {seq.id: seq for seq in seqs}

            num_scheduled_tokens = np.array([seq_len] * num_seqs, dtype=np.int32)
            total_tokens_num = int(num_scheduled_tokens.sum())
            return ScheduledBatch(
                seqs=seqs,
                num_scheduled_tokens=num_scheduled_tokens,
                total_tokens_num=total_tokens_num,
                total_tokens_num_prefill=total_tokens_num,
                total_seqs_num=num_seqs,
                total_seqs_num_prefill=num_seqs,
                is_dummy_run=True,
            )

        # Under PP a stage's send of step N (the hidden states, residual and
        # relayed aux it hands the next stage) stays in flight through step
        # N+1's forward: it is committed only when N+1 sends. One warmup
        # forward never has an earlier send pending, so the peak that sizes
        # the KV cache missed that payload (1.5 GB on M3.1 PP4's stage 2).
        # A second forward runs with the first one's send in flight. Every
        # stage runs both, so the sends and receives still pair up.
        for _ in range(2 if self.config.pipeline_parallel_size > 1 else 1):
            self.forward(dummy_batch())
        sp_mega_moe = getattr(self, "sp_mega_moe", None)
        if sp_mega_moe is not None:
            # Collective: agree on and reset a timeout of this first forward.
            sp_mega_moe.after_warmup()
        self.tokenID_processor.clean()
        if dp_size > 1:
            # A DP-unified decode can use a different LM-head collective from
            # prefill, with ordinary DP as well as DP attention. Profile it
            # before KV sizing, including when mixed is off.
            # Dummy attention needs no KV pool; the head and sampler still run.
            width = 1 + (
                spec_config.num_speculative_tokens
                if spec_config and not self.tokenID_processor.is_pd_producer
                else 0
            )
            decode_bs = max_schedulable_decode_bs(
                self.config.max_num_seqs, self.config.max_num_batched_tokens, width
            )
            if decode_bs:
                decode_seqs = {}
                for _ in range(decode_bs):
                    seq = Sequence([0] * (width + 1), block_size=self.block_size)
                    seq.type = SequenceType.DECODE
                    seq.num_cached_tokens = 1
                    decode_seqs[seq.id] = seq
                decode_batch = ScheduledBatch(
                    seqs=decode_seqs,
                    num_scheduled_tokens=[width] * decode_bs,
                    total_tokens_num=decode_bs * width,
                    total_tokens_num_decode=decode_bs * width,
                    total_seqs_num=decode_bs,
                    total_seqs_num_decode=decode_bs,
                    num_spec_step=width - 1,
                    scheduled_spec_decode_tokens={
                        rid: np.zeros(width - 1, dtype=np.int32) for rid in decode_seqs
                    },
                    is_dummy_run=True,
                )
                try:
                    self.forward(decode_batch)
                finally:
                    self.tokenID_processor.clean()
                logger.info(
                    "%s: DP decode warmup %d reqs x %d tokens before KV sizing",
                    self.label,
                    decode_bs,
                    width,
                )
        torch.cuda.empty_cache()
        logger.info(
            f"{self.label}: warmup_model {time.time() - start_time:.2f} seconds with {num_seqs} reqs {num_seqs * seq_len} tokens"
        )

    def profile_dynamic_chunking(self):
        """Fit chunk overhead from startup dummy forwards (engine RPC)."""
        return self._dynamic_chunking.profile()

    def take_dynamic_chunking_fit(self):
        """Return newly calibrated chunk latency coefficients (engine RPC)."""
        return self._dynamic_chunking.take_fit()

    def allocate_forward_vars(self):
        config = self.config
        hidden_size = config.hf_config.hidden_size
        hidden_type = config.torch_dtype
        self.max_bs = self.config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        i64_kwargs = {"dtype": torch.int64, "device": self.device}
        i32_kwargs = {"dtype": torch.int32, "device": self.device}
        f32_kwargs = {"dtype": torch.float, "device": self.device}

        logprob_width = getattr(getattr(self, "drafter", None), "mtp_k", 0) + 1
        # TODO: remove it in forward_context
        self.forward_vars = {
            "input_ids": self.tokenID_processor.input_ids,
            "decode_src": self.tokenID_processor.decode_src,
            "batch_info": self.tokenID_processor.batch_info,
            "positions": CpuGpuBuffer(
                self.max_num_batched_tokens, publication_group="positions", **i64_kwargs
            ),
            "temperatures": CpuGpuBuffer(
                self.max_bs, publication_group="sampling", **f32_kwargs
            ),
            "top_ks": CpuGpuBuffer(
                self.max_bs, publication_group="sampling", **i32_kwargs
            ),
            "top_ps": CpuGpuBuffer(
                self.max_bs, publication_group="sampling", **f32_kwargs
            ),
            # One staged buffer: requesting rows + model rows + sample rows.
            "logprob_request_indices": CpuGpuBuffer(
                self.max_bs * (1 + 2 * logprob_width),
                publication_group="sampling",
                **i64_kwargs,
            ),
            "required_channel_states": CpuGpuBuffer(
                self.max_bs, publication_group="sampling", **i32_kwargs
            ),
            # Keep enough space for MTP decode (max_q_len > 1).
            # `extra_output_dims` lets a model insert dims between N and dim
            # (e.g. DeepSeek-V4 returns the un-reduced mHC residual
            # [N, hc_mult, dim] from forward, with hc_head + LM head deferred
            # to compute_logits). Default `()` keeps the standard 2D layout.
            "outputs": torch.empty(
                self.max_num_batched_tokens,
                *getattr(self.model, "extra_output_dims", ()),
                hidden_size,
                dtype=hidden_type,
            ),
        }
        if self.use_mrope:
            self.forward_vars["mrope_positions"] = CpuGpuBuffer(
                3,
                self.max_num_batched_tokens,
                publication_group="mrope",
                publication_unit="elements",
                **i64_kwargs,
            )
        if hasattr(self, "drafter"):
            self.forward_vars["mtp_k"] = self.drafter.mtp_k
            self.forward_vars.update(self.drafter.metadata_buffers)
            self.forward_vars["num_accepted_tokens"] = CpuGpuBuffer(
                self.max_bs, **i32_kwargs
            )
            # Per in-flight slot via forward_vars; PP ring clones it.
            self.forward_vars["draft_next_tokens"] = CpuGpuBuffer(
                self.max_bs, publication_group="draft_anchors", **i32_kwargs
            )

    def _init_forward_vars_ring(self):
        """Build a ring of ``pp_size`` independent ``forward_vars`` copies.

        The head launches up to ``pp_max_inflight`` forwards back-to-back
        without a GPU sync (``pp_size`` unless ATOM_PP_MAX_INFLIGHT says
        otherwise), so a single reused ``forward_vars`` set would let
        microbatch N+1's ``prepare_inputs`` overwrite staging buffers
        microbatch N's kernels are still reading. Each slot gets its own buffer
        set; reuse of a slot is gated by a per-slot CUDA event (see
        ``_advance_forward_vars`` / ``_record_forward_vars_event``), bounding
        the CPU's GPU lead to the ring size even when more forwards are in
        flight, or the head runs middle-chunk or DP-sync dummy batches without
        a GPU sync.

        When ``pp_size == 1`` the ring is the single original dict and advance is
        a no-op, so behavior is unchanged.
        """
        pp_size = self.config.pipeline_parallel_size
        self._fv_idx = 0
        self._stage_h2d_done = None
        if pp_size <= 1:
            self._fv_ring = [self.forward_vars]
            self._fv_slot_events = None
            # Nothing to rotate to, so bound the lead in time instead. See
            # `_gate_staging_reuse`.
            self._stage_h2d_done = torch.cuda.Event()
            logger.info("forward_vars ring: 1 slot (staging reuse gated on its H2D)")
            return

        assert self.enforce_eager or envs.ATOM_PP_CUDAGRAPH, (
            "pipeline_parallel_size > 1 requires eager execution "
            "(--enforce-eager): the forward_vars ring swaps metadata "
            "buffers per microbatch, so a graph recorded on one slot reads "
            "the wrong one on replay. ATOM_PP_CUDAGRAPH=1 records one set "
            "of prefill token graphs per slot instead."
        )

        def _clone_slot(src: dict) -> dict:
            # CpuGpuBuffers are the per-forward staging buffers, and only their
            # host half can be rewritten while an earlier microbatch's kernels
            # are still reading. Everything else is immutable, unused on the
            # eager PP path, or device-only, where the stream orders the writing
            # kernel after those readers.
            return {
                k: (v.clone() if isinstance(v, CpuGpuBuffer) else v)
                for k, v in src.items()
            }

        self._fv_ring = [self.forward_vars] + [
            _clone_slot(self.forward_vars) for _ in range(pp_size - 1)
        ]
        # One event per slot, marking completion of the last forward that used
        # it. Fresh (never-recorded) events synchronize immediately, so the
        # first pass over the ring is unthrottled.
        self._fv_slot_events = [torch.cuda.Event() for _ in range(pp_size)]
        logger.info(f"forward_vars ring: {pp_size} slots (pipeline parallel)")

    def _init_h2d_publication(self):
        self.publication_registry = PublicationRegistry()
        self._h2d_owners = []
        self._h2d_groups = []
        for index, variables in enumerate(self._fv_ring):
            event = (
                self._stage_h2d_done
                if self._fv_slot_events is None
                else self._fv_slot_events[index]
            )
            owner, groups = self.build_h2d_slot(variables, event)
            self._h2d_owners.append(owner)
            self._h2d_groups.append(groups)
        self.h2d_owner = self._h2d_owners[self._fv_idx]
        self.h2d_groups = self._h2d_groups[self._fv_idx]

    def _arm_lossless(self, config) -> None:
        """Wire an armed lossless DSpark draft to this runner, before any warmup
        or capture: the draft reads the target's own temperatures and filters
        (`DSparkLossless.bind_target`), the bonus draws keep top-k ties as the
        verify's p_f does, and the ratio verify is armed (scratch and compile).
        Its logits are the LM head's, which keeps the hidden states' dtype; the
        verify refuses logits of any other dtype rather than JIT mid-serving."""
        lossless = _draft_lossless(self)
        if lossless is not None:
            lossless.bind_target(self.forward_vars, self.drafter.model)
            self.sampler.keep_ties(self.forward_vars["top_ks"].gpu)
            self.rejection_sampler.arm_ratio(
                config.max_num_seqs,
                self.drafter.mtp_k,
                int(self.drafter.model.vocab_size),
                config.torch_dtype,
                self.device,
                block=lossless.block_verify,
            )
        elif envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            # Without a drafter there is no draft to sample, and a DSpark
            # drafter says why it did not arm (`DSparkLossless.arm`).
            drafter = getattr(self, "drafter", None)
            if drafter is not None and not getattr(drafter, "is_block_drafter", False):
                logger.warning(
                    "ATOM_SPEC_LOSSLESS_SAMPLING is set but only a DSpark drafter "
                    "arms it; this engine (%s) samples and verifies as without it.",
                    type(drafter).__name__,
                )

    def build_h2d_slot(self, variables, event, *, partial=False):
        owner = PublicationOwner(self.device, event, registry=self.publication_registry)
        members = {}
        for name, buffer in variables.items():
            if isinstance(buffer, CpuGpuBuffer) and buffer.publication_group:
                binding = owner.bind(buffer, name, unit=buffer.publication_unit)
                members.setdefault(buffer.publication_group, []).append(binding)
        groups = {name: owner.group(name, items) for name, items in members.items()}
        # One upload immediately before token assembly's first GPU
        # consumer. Sampling has no earlier device consumer.
        if all(name in groups for name in ("sampling", "early", "input_ids")):
            token_members = ("sampling", "early", "input_ids")
            if "spec_decode" in groups:
                token_members += ("spec_decode",)
            groups["token_inputs"] = owner.group(
                "token_inputs",
                [b for name in token_members for b in groups[name].members],
            )
        # One upload per phase: `prefill_metadata` / `decode_metadata`, and
        # `ub{i}_` of each for a TBO micro-batch. A builder's declared
        # members join the group of that name, sharing destinations other
        # groups also publish (e.g. MHA decode's block tables).
        composed = {}
        if "seq_metadata" in groups and "positions" in groups:
            composed["prefill_metadata"] = [
                *groups["seq_metadata"].members,
                *groups["positions"].members,
            ]
        builder = getattr(self, "attn_metadata_builder", None)
        builder_members = {} if builder is None else builder.h2d_group_members()
        for name, names in builder_members.items():
            if partial and any(item not in variables for item in names):
                continue
            members = composed.setdefault(name, [])
            for item in names:
                binding = variables[item]._publication
                if binding not in members:
                    members.append(binding)
        # The MRoPE planes go up with either phase's metadata.
        if "mrope" in groups:
            for name in ("prefill_metadata", "decode_metadata"):
                composed.setdefault(name, []).extend(groups["mrope"].members)
        for name, members in composed.items():
            groups[name] = owner.group(name, members)
        for group in owner.use_packed_transport({"token_inputs", *composed}):
            logger.info(
                "H2D group %s: %s%s",
                group.name,
                group.transport,
                f" ({group.fallback_reason})" if group.fallback_reason else "",
            )
        # Cover constructor uploads, ring clones and transport pointer
        # tables before the first preparation, even on another stream.
        event.record()
        return owner, groups

    def _advance_forward_vars(self):
        """Rotate to the next in-flight slot before any buffer is written.

        Dummy forwards use the same staging buffers as real forwards, so they
        participate in the ring too. No-op when the ring has a single slot.
        """
        if len(self._fv_ring) == 1:
            return
        self._select_forward_vars((self._fv_idx + 1) % len(self._fv_ring))

    def _select_forward_vars(self, index: int) -> None:
        """Make ring slot ``index`` the one the next forward stages into and
        reads (and the token graphs it records or replays,
        `ForwardContext.token_graph_variant`)."""
        self._fv_idx = index
        # Select the slot now; _gate_staging_reuse waits on its existing event
        # before any producer writes. Avoid waiting twice on the same event.
        self.forward_vars = self._fv_ring[self._fv_idx]
        self.h2d_owner = self._h2d_owners[self._fv_idx]
        self.h2d_groups = self._h2d_groups[self._fv_idx]
        # Token assembly holds aliases outside forward_vars; select both
        # payload and source-index mirrors from this slot before writing.
        self.tokenID_processor.input_ids = self.forward_vars["input_ids"]
        self.tokenID_processor.decode_src = self.forward_vars["decode_src"]
        self.tokenID_processor.batch_info = self.forward_vars["batch_info"]

    @_profile_runner_stage
    def _gate_staging_reuse(self):
        """Block until the previous forward's staging H2Ds have executed.

        `_stage` / `CpuGpuBuffer.copy_to_gpu` copy `non_blocking=True` out of
        ONE pinned buffer per name, so the next forward's `buf.np[:n] = arr`
        races the previous forward's DMA. Sampling forwards close that window
        by accident, since `postprocess` synchronizes to read the sampled ids,
        but a chunked prefill's middle chunk returns before `postprocess` and
        closes nothing. Measured: the host reached 4042 packets ahead and the
        GPU read a `batch_id_per_q_token` from a later batch (id 3 in a `bs=2`
        batch), tripping the bounds assert in
        `cu_committed_gpu[batch_id_per_q_token]` -- which wedges the queue with
        no fault line and no traceback.

        One buffer admits one forward of lead, so the gate is depth-1. Decode
        already syncs every step, so it never blocks in steady state; it
        throttles only runs of middle chunks, where the unbounded lead was
        buying nothing. A never-recorded event passes, so the first forward is
        not held.

        DP-sync dummy forwards use these same buffers and can also return while
        their copies are in flight. They must therefore enter this gate and
        record the event just like real forwards.

        The publication owner uses the existing single-slot or PP slot event,
        then opens one ledger epoch before any producer writes host metadata.

        Under PP the wait polls the slot's event every
        ``_gate_wait_poll_us`` (ATOM_GATE_WAIT_POLL_US) instead of spinning in
        ``synchronize()``: the stage's host then prepares the next forward up
        to one interval after the slot's previous forward finished, while the
        GPU still runs the forwards queued since.
        """
        self.h2d_owner.begin(poll_us=self._gate_wait_poll_us)

    @_profile_runner_stage
    def _mark_staging_h2d_enqueued(self):
        """Close the window the gate above waits on.

        Covers this preparation phase's source reads, including registered
        direct copies and grouped publishers. Late V4 TBO preparation resumes
        this epoch and records the completion again after its uploads.
        Independent subsystem uploads retain their own completion protocols.
        """
        self.h2d_owner.finish()

    def _record_forward_vars_event(self):
        """Mark the current slot's forward as done on the GPU stream. Paired
        with the owner wait in ``_gate_staging_reuse``. Called at the end of
        every forward, including DP-sync dummies. No-op when the ring has a
        single slot."""
        if len(self._fv_ring) == 1:
            return
        try:
            self._fv_slot_events[self._fv_idx].record()
        except BaseException:
            self.h2d_owner.fail()
            raise

    def _get_num_kv_heads(self):
        """Return the per-rank number of KV heads."""
        return local_num_kv_heads(self.config.hf_config.num_key_value_heads)

    def _mrope_positions_view(self, running_tokens: int) -> torch.Tensor:
        return self.forward_vars["mrope_positions"].gpu.as_strided(
            (3, running_tokens), (running_tokens, 1)
        )

    def draft_shares_kv_pool(self) -> bool:
        """Whether a draft's attention layers land in the target's pools.

        A draft whose flavor asked for a pool of its own has a
        `draft_kv_builder` and is priced and bound through that instead. One
        spelling, because the layer count and the walk that fills those layers
        have to answer this the same way.
        """
        return bool(
            self.config.speculative_config
            and hasattr(self, "drafter")
            and not hasattr(self, "draft_kv_builder")
        )

    def _sub_pool_specs(self) -> list[SubPoolSpec]:
        """Cache-class declarations from every builder attached to this runner.

        The target builder always, plus an optional `draft_kv_builder` when a
        spec-decode draft owns its own KV. Each builder knows its own tensor
        layout (MLA 576-dim packed, GDN-hybrid full-attn-only, MiMo-V2
        per-layer-type, standard MHA split-K/V); the runner only sums bytes.
        Specs sharing a name merge in `plan_pools`, which is how the draft KV
        joins the target's block ids instead of forming a second pool.
        """
        specs = list(self.attn_metadata_builder.sub_pool_specs())
        if hasattr(self, "draft_kv_builder"):
            specs += self.draft_kv_builder.sub_pool_specs()
        return specs

    def _bind_draft_state(self) -> None:
        """Settle which builder holds the per-request state (`state_builder`):
        every builder exists by now. A draft's state builder declares its step
        buffers first, before the forward variables are cloned."""
        from atom.spec_decode.draft_kv import stage_draft_state_builder

        builder = stage_draft_state_builder(self)
        if builder is not None:
            builder.declare_step_buffers(self.forward_vars)
        self.attn_metadata_builder.state_owner = self._draft_state_owner()

    def _draft_state_owner(self):
        """The draft's builder when it keeps its KV as per-request state of its
        own (a STATE class), else None. Both declaring one is refused."""
        draft = getattr(self, "draft_kv_builder", None)
        if draft is None or not any(
            spec.pool is Pool.STATE for spec in draft.sub_pool_specs()
        ):
            return None
        if any(
            spec.pool is Pool.STATE
            for spec in self.attn_metadata_builder.sub_pool_specs()
        ):
            raise RuntimeError(
                "the target and its draft both declare per-request state; one "
                "state slot per request cannot hold both"
            )
        return draft

    @property
    def state_builder(self):
        """The builder that holds the per-request state: the target's, or its
        draft's (`AttentionMetadataBuilder.state_owner`)."""
        return self.attn_metadata_builder.state_owner or self.attn_metadata_builder

    def _state_pool_names(self) -> list[str]:
        """The per-request STATE classes the attached builders declare.

        Named rather than counted because both callers want to say which: one
        refuses a model whose `model_type` is missing from the per-req-cache
        set, the other refuses P/D for it.
        """
        return [s.name for s in self._sub_pool_specs() if s.pool is Pool.STATE]

    def _estimate_cudagraph_overhead(self):
        """Estimate GPU memory consumed by CUDA graph capture.

        CUDA graphs allocate a shared memory pool for intermediate activations.
        The pool size is roughly the peak activation memory during a single
        forward pass. We estimate this from the gap between warmup peak and
        current (steady-state) allocation.

        Returns 0 when enforce_eager is set (no CUDA graphs).
        """
        if self.config.enforce_eager:
            return 0
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        activation_bytes = max(peak - current, 0)

        # TR_HYBRID pool ~ per_token * Σ(captured running_tokens). per_token from model
        # geometry (hidden*dtype*layers*k), not a magic constant. Under-reserve is
        # safe: capture re-checks live free mem per bucket and skips oversized.
        if self._tr_hybrid_active():
            cap_sizes = self.config.compilation_config.cudagraph_capture_sizes or [
                self.config.max_num_seqs
            ]
            # Captured running_tokens shapes are bs * q. The capture loop uses
            # full_q_len = mtp_k+1 for ANY spec-decode drafter (plain MTP or
            # DSpark), and q=1 for non-spec. Mirror that here or the estimate
            # under-counts Σtok by a factor of q (plain MTP q=4 -> 4x under ->
            # pool est 8.5GB vs actual 33GB -> OOM). DSpark additionally captures
            # multiple q-buckets, so fold its whole bucket set in.
            if hasattr(self, "drafter"):
                full_q = self.drafter.mtp_k + 1
                q_buckets = self._dspark_capture_q_buckets(full_q)
            else:
                q_buckets = [1]
            per_token_bytes = self._token_graph_bytes_per_token()
            dp_size = self.config.parallel_config.data_parallel_size
            # Cap the reserved buckets at a fraction of the KV budget so a huge
            # capture list can't starve KV. Use the utilization budget (not raw
            # total) as the reference — it tracks the configured memory envelope.
            budget = self.config.gpu_memory_utilization * torch.cuda.mem_get_info()[1]
            target_reserve = 0.15 * budget
            all_shapes = sorted({bs * q for bs in cap_sizes for q in q_buckets})
            # Mirror the capture-loop token-budget skip: a bucket over
            # `max_num_batched_tokens` is not schedulable and is not captured,
            # so reserving for it would only shrink KV.
            all_shapes = [
                s for s in all_shapes if s <= self.config.max_num_batched_tokens
            ]
            # Mirror the capture-loop DP+spec running_tokens cap (see capture_cudagraph)
            # so the reservation only counts buckets we actually capture.
            if dp_size > 1 and hasattr(self, "drafter"):
                _dp_cap = envs.ATOM_TOKEN_GRAPH_DP_MAX_TOKENS
                all_shapes = [s for s in all_shapes if s <= _dp_cap]
            captured = []
            acc = 0
            for running_tokens in all_shapes:
                if (
                    captured
                    and per_token_bytes * (acc + running_tokens) > target_reserve
                ):
                    break
                captured.append(running_tokens)
                acc += running_tokens
            overhead = int(per_token_bytes * acc)
            logger.info(
                "TR_HYBRID cudagraph mem estimate: n_shapes=%d/%d Σtok=%d "
                "per_token=%.3fMB -> overhead=%.2fGB",
                len(captured),
                len(all_shapes),
                acc,
                per_token_bytes / (1 << 20),
                overhead / (1 << 30),
            )
            return overhead
        overhead = activation_bytes * 0.2
        # DSpark RAGGED captures one graph set PER q-bucket, so scale by the
        # number of captured buckets (the pool grows ~linearly with bucket
        # count, each bucket ~one graph set). This stays a safe upper bound:
        # measured per-bucket pool (~1.4GB) << 0.2*act.
        if hasattr(self, "drafter") and self.drafter.uses_confidence_schedule:
            # Match the capture loop's bucket source so we count the graphs
            # actually captured; the pool grows ~linearly with bucket count.
            buckets = self._dspark_capture_q_buckets(self.drafter.mtp_k + 1)
            n_buckets = len(buckets)
            overhead = activation_bytes * 0.2 * n_buckets
            logger.info(
                "DSpark cudagraph mem estimate: buckets=%s n=%d act=%.2fGB "
                "-> overhead=%.2fGB",
                buckets,
                n_buckets,
                activation_bytes / (1 << 30),
                overhead / (1 << 30),
            )
        return int(overhead)

    def freeze_gc_heap(self) -> int:
        """RPC target: freeze this worker's startup heap. Pauses here reached
        979 ms, the largest of any process.

        The count is returned because `busy_loop` replies only `if out is not
        None` -- an RPC target returning None hangs its `wait_out=True` caller.
        """
        return freeze_gc_heap(worker_process_name(self.config, self.rank))

    def _local_checkpoint_spec(
        self, transfer, slot_bytes: int
    ) -> PagedStateCheckpointSpec:
        """This worker's own checkpoint geometry, before any PP agreement."""
        # None means the backend has not narrowed its image: carry it all.
        narrowed = self.state_builder.checkpoint_image_bytes()
        return PagedStateCheckpointSpec(
            page_unit_bytes=published_page_unit_bytes(self.attn_metadata_builder),
            slot_bytes=slot_bytes,
            image_bytes=slot_bytes if narrowed is None else int(narrowed),
            layout_id=transfer.paged_layout_id,
        )

    def _agree_pipeline_checkpoint_spec(
        self, spec: PagedStateCheckpointSpec | None
    ) -> PagedStateCheckpointSpec:
        """Put every PP stage's checkpoint images on one set of unit ids.

        Only the head schedules, so a store or restore op it builds names the
        same unit ids on every stage. Each stage holds its own layers' state in
        its own unit size, so the stages need different counts; all take the
        largest, and a stage needing fewer leaves its tail units unwritten. An
        op is checked against the joint layout id and the summed image bytes,
        which change whenever any stage's geometry does. Collective over the
        PP group, which holds one rank per stage in stage order.

        A stage that holds none of the state passes None and takes the joint
        units with a 0-byte image. An offload state tier other than the
        Mooncake Store's keeps no 0-byte image, so with one on, such a stage is
        refused; so is a run where no stage holds any. Every stage refuses with the same error, since one raising
        alone would leave the others waiting here for its geometry.
        """
        pp = get_pp_group()
        stages: list = [None] * pp.world_size
        torch.distributed.all_gather_object(
            stages,
            (
                None
                if spec is None
                else (
                    spec.layout_id,
                    spec.image_bytes,
                    spec.page_unit_bytes,
                    spec.units_per_checkpoint,
                )
            ),
            group=pp.cpu_group,
        )
        stateful = [entry for entry in stages if entry is not None]
        if not stateful:
            raise RuntimeError(
                f"none of the {len(stages)} PP stages holds per-request state, "
                "so there is nothing for PAGE-backed state checkpoints to keep"
            )
        stateless = [i for i, entry in enumerate(stages) if entry is None]
        tier = state_tier_capability(self.config)
        if stateless and tier.hosts_state_tier and not tier.keeps_empty_images:
            raise RuntimeError(
                f"PP stages {stateless} hold no per-request state, and the "
                "offload state tier keeps no 0-byte image; turn the offload "
                "connector off or split the layers so every stage holds state"
            )
        units = max(entry[3] for entry in stateful)
        op_bytes = sum(entry[1] for entry in stateful)
        digest = hashlib.sha256(repr(stages).encode()).hexdigest()[:16]
        layout_id = f"pp{len(stages)}-joint:{digest}"
        logger.info(
            "PAGE-backed state checkpoints span %d PP stages: units=%d "
            "(per stage %s), op_bytes=%d, layout=%s",
            len(stages),
            units,
            [0 if entry is None else entry[3] for entry in stages],
            op_bytes,
            layout_id,
        )
        # Named only when a stage holds none: an image is all the others' parts.
        holders = tuple(i for i, entry in enumerate(stages) if entry is not None)
        if len(holders) == len(stages):
            holders = ()
        if spec is None:
            return PagedStateCheckpointSpec(
                page_unit_bytes=published_page_unit_bytes(self.attn_metadata_builder),
                slot_bytes=0,
                image_bytes=0,
                layout_id=layout_id,
                pipeline_units=units,
                pipeline_op_bytes=op_bytes,
                pipeline_holders=holders,
            )
        return spec.for_pipeline(layout_id, units, op_bytes, holders)

    def _agree_pipeline_transfer(self, transfer) -> None:
        """Every PP stage declares the same kind of state transfer, checked
        before any stage branches on it: a stage that skipped the checkpoint
        agreement would leave the others waiting in it."""
        pp = get_pp_group()
        kinds: list = [None] * pp.world_size
        torch.distributed.all_gather_object(kinds, transfer.kind, group=pp.cpu_group)
        if len(set(kinds)) != 1:
            raise RuntimeError(
                f"PP stages declare different per-request state transfers "
                f"{kinds}; every stage must declare the model's"
            )

    def _state_runtime_for_plan(self, plan: PoolPlan) -> StateRuntime:
        config = self.config
        # Keep runtime state metadata out of Config.
        transfer = self.state_builder.state_transfer()
        if config.pipeline_parallel_size > 1:
            self._agree_pipeline_transfer(transfer)
        uses_paged_state = transfer.copies
        if (
            uses_paged_state
            and config.pipeline_parallel_size > 1
            and not getattr(
                self.state_builder, "paged_checkpoints_span_pipeline", False
            )
        ):
            raise RuntimeError(
                "PAGE-backed state checkpoints do not yet support pipeline "
                "parallelism: every stage must first agree on one atomic "
                "checkpoint/unit ownership transaction"
            )
        if uses_paged_state and config.enable_rapidserve:
            raise RuntimeError(
                "PAGE-backed state checkpoints do not yet support RapidServe "
                "prefill/decode disaggregation"
            )
        checkpoint_spec = None
        if uses_paged_state:
            if plan.paged_class is None:
                raise RuntimeError(
                    "PAGE-backed state checkpoints require a PAGE sub-pool"
                )
            is_pp = config.pipeline_parallel_size > 1
            if is_pp and not torch.distributed.is_initialized():
                raise RuntimeError(
                    "PAGE-backed state checkpoints under PP need the "
                    "distributed groups initialized first"
                )
            slot_bytes = int(plan.entry_bytes[STATE_SLOT_CLASS])
            # A PP stage holding none of the state has no image.
            local_spec = (
                self._local_checkpoint_spec(transfer, slot_bytes)
                if slot_bytes
                else None
            )
            if is_pp:
                # Every stage joins, a stateless one with None: raising before
                # the collective would leave its peers waiting in it.
                checkpoint_spec = self._agree_pipeline_checkpoint_spec(local_spec)
                transfer = dataclasses.replace(
                    transfer, paged_layout_id=checkpoint_spec.layout_id
                )
            elif local_spec is None:
                raise RuntimeError(
                    "PAGE-backed state checkpoints need recurrent state, but "
                    "this model holds none"
                )
            else:
                checkpoint_spec = local_spec
        return StateRuntime(transfer=transfer, checkpoint_spec=checkpoint_spec)

    def get_num_blocks(self) -> dict[str, object]:
        torch.set_default_device(self.device)
        config = self.config
        hf_config = config.hf_config
        if not hasattr(hf_config, "head_dim") or hf_config.head_dim is None:
            hf_config.head_dim = hf_config.hidden_size // hf_config.num_attention_heads

        free, total = torch.cuda.mem_get_info()
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # weights + peak activation tensors (PyTorch allocator high-water).
        peak_torch = max(peak, current)
        # RCCL/NCCL buffers etc. held outside the allocator: device-used minus
        # torch-reserved. Ignoring it over-allocates KV and OOMs at runtime.
        non_torch = max((total - free) - torch.cuda.memory_reserved(), 0)
        # Preserve the ordinary warmup estimate before the eager mixed sweep
        # resets allocator peaks. Mixed workspace does not belong to graph pools.
        cudagraph_overhead = self._estimate_cudagraph_overhead()
        specs = self._sub_pool_specs()
        if config.enable_mixed_prefill_decode:
            torch.set_default_device(None)
            old_plan = self.pool_plan
            old_state = self.state_runtime
            try:
                # Geometry only; the profiler backs a bounded scratch pool.
                self.pool_plan = plan_pools(specs, total, state_pool_seqs(config))
                self.state_runtime = self._state_runtime_for_plan(self.pool_plan)
                mixed_peak, mixed_non_torch = profile_mixed_memory(self)
            finally:
                self.pool_plan = old_plan
                self.state_runtime = old_state
            peak_torch = max(peak_torch, mixed_peak)
            free, total = torch.cuda.mem_get_info()
            non_torch = max(
                non_torch,
                mixed_non_torch,
                (total - free) - torch.cuda.memory_reserved(),
            )
        # A weight cache daemon's weights count here, as a disk load's would;
        # what it holds beside them is left out (the headroom holds it).
        non_torch = max(non_torch - daemon_load_extra(), 0)
        safety_margin = int(total * 0.02)

        budget = int(total * config.gpu_memory_utilization)
        non_kv_overhead = peak_torch + non_torch + cudagraph_overhead + safety_margin
        available_for_kv_budget = budget - non_kv_overhead

        # Physical clamp: never exceed what's actually free on the GPU.
        # Subclasses may reserve extra headroom (override point).
        extra_reserve = self._kv_budget_extra_reserve(total)
        available_for_kv_budget -= extra_reserve
        # GPU buffers the KV connector allocates after the KV cache is sized.
        connector_bytes = KVConnectorFactory.kv_budget_reserve_bytes(config)
        if connector_bytes:
            logger.info(
                "Reserving %.2fGB for KV connector buffers", connector_bytes / (1 << 30)
            )
            available_for_kv_budget -= connector_bytes
        # Every worker builds its pool at rank 0's count, so take the group
        # minimum before any rank raises alone and leaves the others waiting.
        groups = (
            (get_tp_group(), get_pcp_group())
            if torch.distributed.is_initialized()
            else ()
        )
        free, available_for_kv_budget, free_for_kv, available_for_kv = agree_kv_budget(
            free, available_for_kv_budget, connector_bytes, groups
        )

        torch.set_default_device(None)

        # Sub-pool sizing is pure arithmetic over the byte budget — see
        # atom/model_ops/attentions/pool_layout/sub_pool_spec.py. STATE classes (GDN
        # recurrent state, the V4 compressor ring, the V4 sliding window) take
        # their floor first because a request cannot run without them; the
        # PAGE class absorbs the rest. Which classes exist, and what they are
        # called, is the backend's business — the runner sizes them and
        # publishes the counts, then every consumer looks up the class it
        # declared itself.
        try:
            plan = plan_pools(specs, available_for_kv, state_pool_seqs(config))
        except InsufficientPoolBudget as exc:
            # Minimum gpu_memory_utilization that makes the budget just cover the
            # per-request pools. Rounded UP to the next 0.01 so the printed value
            # is actually sufficient, not the exact threshold.
            min_util = (
                non_kv_overhead + extra_reserve + connector_bytes + exc.reserved_bytes
            ) / total
            min_util_hint = math.ceil(min_util * 100) / 100
            base_msg = (
                f"Per-request cache tensor "
                f"({exc.reserved_bytes / (1 << 30):.2f}GB for "
                f"{exc.entries} slots) exceeds available KV budget "
                f"({available_for_kv / (1 << 30):.2f}GB) at "
                f"--gpu-memory-utilization {config.gpu_memory_utilization:.2f}."
            )
            if (
                available_for_kv_budget > free_for_kv
                or free_for_kv <= exc.reserved_bytes
            ):
                # The physical free-memory clamp is the binding limit, now or
                # once the budget grows — raising --gpu-memory-utilization won't help.
                connector_note = (
                    f"{connector_bytes / (1 << 30):.2f}GB of it reserved for KV "
                    f"connector buffers; "
                    if connector_bytes
                    else ""
                )
                fix_msg = (
                    f" Only {free / (1 << 30):.2f}GB is physically free on the GPU "
                    f"({connector_note}other processes may be holding memory); "
                    f"raising --gpu-memory-utilization will NOT help. Free GPU memory "
                    f"or reduce --max-num-seqs (currently {config.max_num_seqs})."
                )
            elif min_util_hint <= 1.0:
                fix_msg = (
                    f" Set --gpu-memory-utilization >= {min_util_hint:.2f} "
                    f"(this only zeroes out the deficit; use a higher value for "
                    f"actual KV capacity) or reduce --max-num-seqs "
                    f"(currently {config.max_num_seqs})."
                )
            else:
                fix_msg = (
                    f" Even --gpu-memory-utilization 1.0 is insufficient "
                    f"(would need {min_util:.2f}); reduce --max-num-seqs "
                    f"(currently {config.max_num_seqs}) or free GPU memory."
                )
            raise RuntimeError(base_msg + fix_msg) from exc

        # PP stages, and TP ranks on another node, compute different block
        # counts; block ids must be valid on every rank's KV tensor, so reduce
        # to the global minimum (kv_blocks_differ_across_ranks). Fold the
        # result back into the plan before publishing anything: the plan is the
        # single source for every entry count, so it must never disagree with
        # the number the pool is actually built at.
        num_kvcache_blocks = plan.paged_entries
        if kv_blocks_differ_across_ranks(config) and torch.distributed.is_initialized():
            t = torch.tensor(
                [num_kvcache_blocks], dtype=torch.int64, device=self.device
            )
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            num_kvcache_blocks = int(t.item())
            plan = plan.with_paged_entries(num_kvcache_blocks)

        block_bytes = plan.entry_bytes[plan.paged_class]
        # The whole plan travels to the engine process; BlockManager, the
        # sliding-window pool and the attention builder each index it by the
        # class name they declared. Nothing here needs to know those names.
        self.pool_plan = plan
        config.pool_entries = dict(plan.entries)
        config.pool_entries_per_req = dict(plan.entries_per_req)
        # Read by BlockManager (shipped below) and by a producer's connector.
        config.state_transfer_slots = self.state_builder.state_transfer_slots()
        warn_unsized_state_transfer_slots(
            config.kv_transfer_config, config.state_transfer_slots
        )
        if config.state_transfer_slots:
            # Main's dispatch otherwise; the RPC resolves the method by name.
            self.process_kvconnector_output = (
                self._process_kvconnector_output_relocating
            )
        state_runtime = self._state_runtime_for_plan(plan)
        self.state_runtime = state_runtime
        checkpoint_spec = state_runtime.checkpoint_spec
        if checkpoint_spec is not None:
            logger.info(
                "PAGE-backed state checkpoints enabled: unit_bytes=%d, "
                "slot_bytes=%d, image_bytes=%d (%.1f%% of a slot), "
                "units_per_checkpoint=%d, layout=%s",
                checkpoint_spec.page_unit_bytes,
                checkpoint_spec.slot_bytes,
                checkpoint_spec.image_bytes,
                # A PP stage holding none of a joint image has no slot.
                100.0 * checkpoint_spec.image_bytes / (checkpoint_spec.slot_bytes or 1),
                checkpoint_spec.units_per_checkpoint,
                checkpoint_spec.layout_id,
            )
        for name in sorted(plan.entries):
            logger.info(
                f"sub-pool {name}: entries={plan.entries[name]}, "
                f"entry_bytes={plan.entry_bytes[name]}, "
                f"reserved={plan.reserved_bytes[name] / (1 << 30):.2f}GB"
            )

        logger.info(
            f"Memory budget: total_gpu={total / (1 << 30):.2f}GB, "
            f"free={free / (1 << 30):.2f}GB, "
            f"utilization={config.gpu_memory_utilization}, "
            f"budget={budget / (1 << 30):.2f}GB, "
            f"peak_torch={peak_torch / (1 << 30):.2f}GB, "
            f"non_torch={non_torch / (1 << 30):.2f}GB, "
            f"cudagraph_est={cudagraph_overhead / (1 << 30):.2f}GB, "
            f"safety={safety_margin / (1 << 30):.2f}GB, "
            f"extra_reserve={extra_reserve / (1 << 30):.2f}GB, "
            f"available_for_kv={available_for_kv / (1 << 30):.2f}GB, "
            f"block_bytes={block_bytes}, "
            f"num_kvcache_blocks={num_kvcache_blocks}"
        )
        # Concurrent-capacity table: at each context-length percentage of
        # max_model_len, how many requests can simultaneously hold their
        # KV in the pool. Per-req block usage = ceil(ctx_len/block_size).
        # Active Slots are reserved; PAGE checkpoints borrow from the paged pool.
        max_model_len = config.max_model_len
        cap = config.max_num_seqs
        dcp_w = max(1, getattr(config, "decode_context_parallel_size", 1) or 1)
        pct_lines = []
        for pct in (10, 30, 50, 70, 90, 100):
            ctx = max(1, max_model_len * pct // 100)
            local_ctx = math.ceil(ctx / dcp_w)
            blocks_per_req = math.ceil(local_ctx / self.block_size)
            block_bound = (
                num_kvcache_blocks // blocks_per_req if blocks_per_req > 0 else 0
            )
            max_conc = min(cap, block_bound) if cap > 0 else block_bound
            bound_label = (
                "slots" if cap > 0 and max_conc == cap < block_bound else "blocks"
            )
            local_note = f" (local {local_ctx:>7})" if dcp_w > 1 else ""
            pct_lines.append(
                f"  {pct:>3}% ({ctx:>7} tok){local_note}: {blocks_per_req:>6} blk/req "
                f"→ max_concurrent={max_conc:<5} (bound by {bound_label})"
            )
        logger.info(
            f"Concurrent capacity vs context length "
            f"(max_model_len={max_model_len}, block_size={self.block_size}, "
            f"max_slots={cap}, pool_blocks={num_kvcache_blocks}"
            + (f", dcp={dcp_w} (blk/req is per-rank)" if dcp_w > 1 else "")
            + "):\n"
            + "\n".join(pct_lines)
        )

        assert num_kvcache_blocks > 0, (
            f"Not enough memory for KV cache with block size({self.block_size}). "
            f"At least 1 block ({block_bytes / (1 << 20):.2f}MB) is required, "
            f"but available_for_kv={available_for_kv / (1 << 20):.2f}MB "
            f"(budget={budget / (1 << 30):.2f}GB, "
            f"peak_torch={peak_torch / (1 << 30):.2f}GB, "
            f"non_torch={non_torch / (1 << 30):.2f}GB, "
            f"cudagraph_est={cudagraph_overhead / (1 << 30):.2f}GB, "
            f"safety={safety_margin / (1 << 30):.2f}GB, "
            f"free={free / (1 << 30):.2f}GB)"
        )
        # get_num_blocks runs in the RUNNER subprocess, so nothing it writes
        # to `config` is visible to the engine process that builds
        # BlockManager. Ship the whole per-class entry table across instead of
        # a hand-picked field per architecture; consumers over there look up
        # the class they declared.
        return {
            "num_kvcache_blocks": num_kvcache_blocks,
            "pool_entries": dict(plan.entries),
            "pool_entry_bytes": dict(plan.entry_bytes),
            "pool_entries_per_req": dict(plan.entries_per_req),
            "state_transfer_slots": config.state_transfer_slots,
            "state_runtime": state_runtime.to_wire(),
            "keeps_request_state": self.attn_metadata_builder.keeps_request_state(),
        }

    def _carve_paged_pool(self, blocks: int, buf=None):
        """One allocation for every paged pool, and each builder's region of it.

        The target's KV, its scales, whatever indexer cache rides along and a
        draft's sibling pool were up to five allocations under five names. One
        buffer here, for the reason the declarations were collapsed: a block's
        bytes are one fact, and every name it is stored under is a place the
        next reader can disagree with it. `kv_cache` is what is left, which is
        what the IPC export ships and the sleep path frees.

        Returns `(buffer, regions, builders)`, positionally aligned. `buf` is
        the imported pool on the P/D decode side; that side carves with the
        same walk rather than being told the offsets, so the two cannot drift.
        A builder that allocates its own answers zero and gets an empty region.

        The state owner's per-request state (`per_req_pool_bytes`) takes the
        end of the allocation when it is one a transport registers whole: the
        pool a connector allocates for its peer to map, or a provider's that
        has to be one allocation (`KVPoolMemory.single_allocation`). MoRI-IO's
        FABRIC moves a DSpark draft's window ring as a slot and reaches nothing
        outside the allocation it registered. Every PAGE region stays where it
        was, so the tables built over them do too; `_allocate_per_req_state`
        hands the region over.
        """
        builders = [self.attn_metadata_builder]
        if hasattr(self, "draft_kv_builder"):
            builders.append(self.draft_kv_builder)
        # Before pricing, not between pricing and filling: the price below
        # comes from the walk.
        for builder in builders:
            builder.invalidate_pool_rows()
        sizes = [b.paged_pool_bytes(blocks) for b in builders]
        # A builder either allocates its own pool or takes exactly what its own
        # PAGE spec was charged -- nothing between. It catches the two hooks
        # disagreeing (separate overrides; a field added to one), not a stale
        # walk, which both readings share. A startup check and not a unit test
        # because what it catches surfaces while serving, never as a bad number
        # here.
        for builder, size in zip(builders, sizes):
            if not size:
                continue
            charged = blocks * page_entry_bytes(builder.sub_pool_specs())
            if size != charged:
                raise ValueError(
                    f"{type(builder).__name__} wants {size} B of the paged pool "
                    f"at {blocks} blocks but was charged {charged} B"
                )
        offsets, total = plan_regions(sizes)
        self._per_req_backing = None
        if buf is None:
            # The state owner's per-request state, asked for now as the one
            # allocation is made once, and only behind a PAGE region: it goes
            # past every one, and `plan_regions` lays a list's prefix out as it
            # lays the prefix out alone, so no PAGE offset moves.
            state = self._per_req_pool_bytes() if total else 0
            placed, arena = plan_regions([*sizes, state])
            # A connector whose peer maps this rank's KV pool allocates it in
            # exportable memory, outside the torch allocator.
            shared = (
                KVConnectorFactory.allocate_kv_pool(self.config, arena, self.device)
                if self.config.kv_transfer_config and total
                else None
            )
            self._kv_pool_outside_torch_bytes = 0 if shared is None else arena
            # Nothing to carve when every builder allocates its own (V4.1):
            # its arena comes from the same provider later, and asking for
            # zero bytes here would claim the provider's one pool for nothing.
            if shared is not None:
                buf = shared
            elif total:
                memory = self._kv_pool_memory()
                # Memory this process owns keeps the state apart, as it always
                # has: nothing registers the allocation whole.
                if not memory.single_allocation:
                    state, arena = 0, total
                buf = memory.allocate(arena, self.device)
            else:
                buf = torch.zeros(0, dtype=torch.uint8, device=self.device)
            if state:
                # Zero-filled, as every provider hands an allocation out.
                self._per_req_backing = buf[placed[-1] : placed[-1] + state]
        elif buf.numel() < total:
            raise ValueError(
                f"the imported paged pool holds {buf.numel()} B but this side's "
                f"declarations want {total} B at {blocks} blocks"
            )
        regions = [buf[o : o + n] for o, n in zip(offsets, sizes)]
        return buf, regions, builders

    def _kv_pool_memory(self):
        """Where the paged pool's bytes come from: the KV connector's provider
        if it takes the pool over (`KVConnectorBase.kv_pool_memory`), else this
        process's own allocation."""
        memory = self._kv_pool_memory_provider
        if memory is None:
            from atom.model_engine.kv_block_pool import make_pool_memory

            memory = make_pool_memory(
                self.config,
                self.rank,
                kv_connector=get_kvconnector("worker", self.config),
            )
            self._kv_pool_memory_provider = memory
        return memory

    def _back_paged_pools(self, blocks: int, buf=None):
        """Back every builder's paged pool and publish what comes back.

        The one place, because there are two callers: this side allocates the
        buffer and the decode side of a P/D pair imports it. What the hook
        returns -- the aligned indexer dimension, the compact layer maps,
        GLM-5.3's k-pool tail -- has to reach its readers as a runner attribute
        on both, and a path that only backed the pool leaves the other half
        dereferencing attributes nobody set.
        """
        pool, regions, builders = self._carve_paged_pool(blocks, buf=buf)
        for builder, region in zip(builders, regions):
            for name, value in builder.allocate_kv_cache_tensors(
                blocks=blocks, buf=region
            ).items():
                setattr(self, name, value)
            logger.info(
                "%s caches %s",
                type(builder).__name__,
                ", ".join(
                    f"{n} {kind} rows" for kind, n in builder.row_counts().items()
                )
                or "nothing",
            )
        return pool

    def _per_req_pool_bytes(self) -> int:
        """What the state owner's per-request state takes of the paged pool's
        allocation when it is put there (`per_req_pool_bytes`); 0 for a model
        keeping none."""
        if not any(spec.pool is Pool.STATE for spec in self._sub_pool_specs()):
            return 0
        return self.state_builder.per_req_pool_bytes(self.pool_plan.entries)

    def _allocate_per_req_state(self) -> None:
        """Per-request cache allocation (model-agnostic, delegated to the
        builders). For GDN this returns `{"mamba_k_cache": ..., "mamba_v_cache":
        ...}`; for stateless attentions an empty dict (no-op). Values are
        setattr'd on `self` so model layers can access them as
        `model_runner.<name>`. The state owner allocates it; the target always
        gets the call, as a stateless one answers with nothing. The owner's
        goes in the region `_carve_paged_pool` set aside for it at the end of
        the paged pool's allocation, when it set one aside."""
        builders = [self.attn_metadata_builder]
        if self.state_builder is not self.attn_metadata_builder:
            builders.append(self.state_builder)
        # Taken, not kept: a view held here would keep a released pool alive
        # through a rollout sleep.
        backing, self._per_req_backing = self._per_req_backing, None
        for builder in builders:
            if backing is not None and builder is self.state_builder:
                per_req_state = builder.allocate_per_req_cache(
                    self.pool_plan.entries, buf=backing
                )
            else:
                per_req_state = builder.allocate_per_req_cache(self.pool_plan.entries)
            for name, value in per_req_state.items():
                setattr(self, name, value)
        # The pools are reachable through `self` only now, which is the
        # earliest the builder can touch its own addresses — and the last
        # moment before a request could. Only the owner warms its state copies.
        self.state_builder.warmup_per_req_cache()

    def allocate_kv_cache(self, num_kvcache_blocks):
        pre_alloc = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        config = self.config
        config.num_kvcache_blocks = num_kvcache_blocks
        # Promote to self so attention builders' build_kv_cache_tensor()
        # hooks can access it without re-deriving from hf_config.
        self.num_kv_heads = self._get_num_kv_heads()
        self.aligned_index_dim = None  # set below for DeepSeek-V3.2

        # Primary KV cache allocation: one buffer, one region per builder, each
        # owning the layout inside its own. A draft that cannot share the
        # target's pool is simply the next region -- no second allocation, and
        # nothing that asks whether its attention matches the target's.
        #
        # What comes back is only what a region cannot carry: scalars like
        # `aligned_index_dim` and the compact layer maps, setattr'd here so
        # their readers find them where they always have.
        pool = self._back_paged_pools(num_kvcache_blocks)
        if pool.numel():
            self.kv_cache = pool

        self._allocate_per_req_state()

        # Build KVCacheConfig
        # lirong TODO: This is a simple solution to build KVCacheConfig,
        # models with only one type of attention, but not support multi-type of attention models.
        # We need to support it by kv_cache_group in the future.

        # Use each module's global layer number, including on PP stages.
        kv_cache_data = {
            f"layer_{module.layer_num}": tensor
            for module, tensor in kv_cache_bindings(self)
            if tensor is not None
        }

        transfer_tensors = self.attn_metadata_builder.get_kv_transfer_tensors()
        if transfer_tensors is not None:
            # The tier is built inside `register_kv_caches` and needs
            # `state_entry_views` to name the bytes it packs. This is the only
            # place the builder and the connector are both in scope.
            transfer_tensors.state_backend = self.state_builder
        if hasattr(self, "draft_kv_builder") and transfer_tensors is not None:
            transfer_tensors.merge_pages_and_slot_regions(
                self.draft_kv_builder.get_kv_transfer_tensors()
            )
        if transfer_tensors is not None:
            # After the draft's regions are in, and here because this is the
            # only place holding both the complete region list and the
            # scheduler's block count. The builders cannot answer this: each
            # counts in its own page, and the transfer protocol addresses
            # ``req.block_ids``, which are the scheduler's.
            transfer_tensors.set_block_count(num_kvcache_blocks)
        from atom.model_engine.kv_block_pool import shared_pool_state_refusal

        # Another rank's block carries PAGE only: a state that is neither
        # nothing to hand over (MiniMax-M3's paged KV and index cache), nor
        # replayed, nor a draft window whose every hit is gated on an image
        # this rank holds would resume over a block without its state.
        refusal = shared_pool_state_refusal(
            self._kv_pool_memory(),
            self.state_builder.state_transfer(),
            self.state_builder,
        )
        if refusal is not None:
            raise NotImplementedError(refusal)
        if pool.numel():
            # A backend that moves blocks itself has to know where a block's
            # bytes are; the PAGE regions are that, in the scheduler's ids.
            self._kv_pool_memory().bind_transfer_layout(
                pool,
                transfer_tensors,
                num_kvcache_blocks,
            )
        else:
            # A builder that allocates its own arena (DeepSeek-V4.1) took it
            # from the same provider in `allocate_per_req_cache` and names
            # its PAGE regions itself: its transfer tensors exist only under a
            # kv_transfer_config.
            layout = self.attn_metadata_builder.owned_pool_layout()
            if layout is not None:
                self._kv_pool_memory().bind_layout(*layout, num_kvcache_blocks)
        # The same count reaches the codecs, which likewise index by scheduler
        # block: MLA's cache is allocated in page-size-1 rows, so its own count
        # is block_ratio times larger and would make a codec treat one token as
        # a complete scheduler block.
        set_kv_cache_data(
            kv_cache_data,
            config,
            transfer_tensors,
            num_blocks=num_kvcache_blocks,
        )

        # Cross-validate: compare estimated vs actual KV cache allocation.
        # `actual_kv_bytes` includes BOTH the unified pool tensors (counted by
        # `block_bytes × num_blocks`) AND the per-request cache tensors (state
        # buffers + SWA window prefix embedded in unified_kv). The budget
        # math in `get_num_blocks()` reserves both separately, so the cross-
        # check must mirror that — otherwise it spuriously fires for any
        # backend that declares a per-request state pool (V4, GDN).
        post_alloc = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        actual_kv_bytes = post_alloc - pre_alloc + self._kv_pool_outside_torch_bytes
        # Each sub-pool contributes `entry_bytes × entries`. The counts come
        # straight from the sizing plan — which already absorbed the pipeline-
        # parallel reconciliation — so this mirrors the budget by construction
        # rather than re-deriving it.
        expected_kv_bytes = self.pool_plan.total_reserved_bytes
        # A pool another process allocated is not in this allocator's numbers.
        if expected_kv_bytes > 0 and self._kv_pool_memory().counted_by_torch:
            diff_pct = abs(actual_kv_bytes - expected_kv_bytes) / expected_kv_bytes
            # 3% threshold: budget formula matches allocation exactly, but the
            # measured `post_alloc - pre_alloc` includes allocator alignment
            # (round to 256 B / 16 MiB segments) and whatever transient the
            # builders touch while initializing their pools, accounting for
            # ~2% noise on multi-GiB pools. Lower thresholds spuriously fire.
            if diff_pct > 0.03:
                logger.warning(
                    f"KV cache allocation mismatch: "
                    f"expected={expected_kv_bytes / (1 << 30):.3f}GB, "
                    f"actual={actual_kv_bytes / (1 << 30):.3f}GB, "
                    f"diff={diff_pct:.1%}"
                )

        # Skip on single-rank: a world_size==1 barrier is a no-op but still
        # forces lazy NCCL communicator creation (CUDA-allocs its buffers),
        # which can OOM/fail on single-card runs. The process group stays
        # initialized so get_tp_group() and friends keep working.
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            torch.distributed.barrier()
        return True

    def _local_tbo_eligibility(
        self, batch: ScheduledBatch
    ) -> tuple[bool, bool, int, int]:
        """This rank's TBO answer.

        `(meets_min_tokens, can_split, ub0_tokens, ub1_tokens)`. The first two
        are reduced across DP inside the step's one packed all_gather -- OR and
        AND respectively -- so this is the local half of that question, not a
        decision.
        """
        # A decode does not vote: whether the group splits is
        # `ForwardMode.decide`'s, from the group's `running_bs`.
        if not (self.config.enable_tbo and batch.has_prefill):
            return (False, False, 0, 0)
        # PCP+TBO prefill: split requests into two GROUPS at a request boundary
        # (never split a sequence's tokens), so each ubatch = "non-TBO PCP on a
        # request subset" (`cut_pcp_prefill_ubatches`). Requires num_reqs >= 2
        # (request-boundary split needs two non-empty groups); bs=1 falls back
        # to non-TBO. PCP is always dp=1, so the single-rank path returns this
        # verbatim as `tbo_collective_active`, and each micro-batch's token
        # count is its own slice's (`UBatchWrapper._ub_tokens_across_dp`).
        pcp_size = self.config.prefill_context_parallel_size
        if pcp_size > 1 and not batch.is_dummy_run:
            eligible = (
                batch.total_seqs_num_prefill >= 2
                and batch.total_tokens_num_prefill // pcp_size >= 2
            )
            return (eligible, eligible, 0, 0)
        return prefill_tbo_vote(batch.total_tokens_num_prefill)

    def _cut_ubatches(
        self, forward_mode: ForwardMode, batch: ScheduledBatch
    ) -> ForwardMode:
        """``forward_mode`` with the step's TBO micro-batches, cut once on the
        shape it settled: a decode by request, as its graphs are recorded; a
        PCP prefill at a request boundary; any other prefill by token."""
        if not forward_mode.tbo_collective_active:
            return forward_mode
        pcp_groups = None
        if not forward_mode.is_prefill:
            scheduled_bs = forward_mode.scheduled_bs
            ubatch_slices = cut_decode_ubatches(
                forward_mode.running_bs,
                forward_mode.running_tokens,
                np.asarray(batch.num_scheduled_tokens[:scheduled_bs]),
            )
        elif self.config.prefill_context_parallel_size > 1 and not batch.is_dummy_run:
            ubatch_slices, pcp_groups = cut_pcp_prefill_ubatches(
                batch.num_scheduled_tokens,
                batch.total_seqs_num_prefill,
                self.config.prefill_context_parallel_size,
            )
        else:
            ubatch_slices = cut_prefill_ubatches(
                batch.total_seqs_num_prefill,
                batch.num_scheduled_tokens,
                forward_mode.running_tokens,
            )
        return replace(forward_mode, ubatch_slices=ubatch_slices, pcp_groups=pcp_groups)

    def _gate_index_local(
        self, forward_mode: ForwardMode, batch: ScheduledBatch
    ) -> ForwardMode:
        """``forward_mode`` with the step's MiniMax-M3 indexer mode
        (`index_local_step`), handed to the builder for the step's decode
        metadata; unchanged, the builder untouched, while the gate is off.

        Every TP rank must take the same mode (a CP rank beside a local peer
        spins in the candidate mailbox), so it reads only the broadcast batch,
        the settled shape and the graphs every rank recorded alike."""
        if self._index_local_gate is None:
            return forward_mode
        min_ctx, local_max_bs, agree_check = self._index_local_gate
        local = index_local_step(
            min_ctx=min_ctx,
            local_max_bs=local_max_bs,
            is_prefill=forward_mode.is_prefill,
            num_prefill=batch.total_seqs_num_prefill,
            use_cudagraph=forward_mode.use_cudagraph,
            running_bs=forward_mode.running_bs,
            context_lens=batch.context_lens,
            has_local_graph=lambda: self.req_graph.has(
                request_bucket(forward_mode.running_bs, forward_mode.max_seqlen_q),
                phase=INDEX_LOCAL_PHASE,
            ),
        )
        if agree_check:
            from atom.distributed.indexer_cp import check_index_local_agrees

            check_index_local_agrees(local)
        self.attn_metadata_builder.index_local = local
        return replace(forward_mode, index_local=True) if local else forward_mode

    def _dspark_apply_q_bucket(self, batch: ScheduledBatch) -> int | None:
        """Shrink this decode step's verify length to one CUDA-graph bucket q,
        and return it -- or None when nothing shrank and the step keeps the
        configured `num_spec_step + 1`.

        q = quantize_up(max ell_i + 1) over the batch (ell_i = last step's
        per-req schedule). All seqs then forward q tokens (anchor + q-1 drafts)
        instead of mtp_k+1, and replay picks the (bs, q) graph; the dropped
        draft suffix is re-drafted next step -> lossless.

        Mutates only the worker's batch copy (counts + scheduled_spec_decode_
        tokens truncated to q-1); KV stays reserved at mtp_k+1. No-op unless
        DSpark confidence scheduling is on and the batch has decode rows.
        The bucket math lives in `apply_q_bucket` so CPU CI can run it without
        importing this module (which loads AITER).
        """
        from atom.spec_decode.dspark_scheduler import apply_q_bucket

        drafter = getattr(self, "drafter", None)
        dspark = getattr(getattr(self, "config", None), "dspark", None)
        return apply_q_bucket(
            batch,
            drafter,
            dspark,
            apply_ragged=lambda scheduled_bs, full_q, by_req: self._dspark_apply_ragged(
                batch, scheduled_bs, full_q, by_req
            ),
        )

    def _dspark_apply_ragged(self, batch, scheduled_bs, full_q, by_req):
        """DSpark per-request RAGGED verify (paper §5.2 avoid-padding).

        Sets num_scheduled_tokens[i] = max(ell_i, num_bonus_i) + 1, clamped to
        [1, full_q] -- both terms request i's own, so two requests that accepted
        2 and 5 forward 3 and 6 tokens, not 6 and 6. Downstream V4 attn is
        marker-driven (cu_seqlens etc.), so ragged lengths flow through
        unchanged; the dropped draft suffix is re-drafted next step (lossless).
        KV stays reserved at mtp_k+1.
        """
        old_nst = batch.num_scheduled_tokens

        tp = getattr(self, "tokenID_processor", None)
        prev_b = getattr(tp, "prev_batch", None) if tp is not None else None
        row0 = batch.total_seqs_num_prefill
        cur_req = batch.req_ids[row0:] if row0 else batch.req_ids
        prev_req = (
            (
                prev_b.req_ids[prev_b.total_seqs_num_prefill :]
                if self.config.enable_mixed_prefill_decode
                and prev_b.total_seqs_num_prefill
                else prev_b.req_ids
            )
            if prev_b is not None
            else None
        )
        # Keep the decode set and order stable across steps. Prefill rows may
        # change independently; their bonus counts never bound decode spans.
        # With mixed enabled, previous prefill rows are excluded from this
        # comparison. Flag-off retains the ordinary request-order criterion.
        # Any change to that order is a boundary step.
        if prev_req is None or prev_req != cur_req:
            return  # boundary / reorder step: skip ragged, stay rectangular

        # Positional, which is what the `prev_req == cur_req` guard buys: entry
        # i is request i's own count from the step that produced it, before
        # `prepare_input_ids` remaps the deferred rows.
        nb = batch.num_bonus[row0:] if row0 else batch.num_bonus
        decode_nst = old_nst[row0:] if row0 else old_nst

        from atom.spec_decode.dspark_scheduler import (
            quantize_to_bucket,
            ragged_verify_lens,
            resize_decode_tokens,
            resolve_q_buckets,
        )

        # Bounded per request by nb[i]+1 (its anchor must stay inside its OWN
        # segment) and old_nst[i] (a stale ell must not grow a seq past what the
        # scheduler scheduled). None -> some request's bounds cross.
        new_len = ragged_verify_lens(
            (by_req.get(rid) for rid in cur_req),
            full_q,
            nb,
            decode_nst,
        )
        if new_len is None:
            return  # stay rectangular

        if not (new_len < decode_nst).any():
            return  # nothing to shrink this step -> Phase-1 layout

        # q_eff, and the replay-shape feasibility check, BEFORE anything on the
        # batch is rewritten. Shrinking the flat token layout is only safe if the
        # replay can follow it down; when it cannot, the rebuild is what makes
        # the step unsafe, so the decision has to come first.
        #   * max_seqlen_q (scalar) q_eff : the PER-SEQ length bound
        #     (>= max(new_len), quantized up to a captured bucket). Per-seq
        #     structures (compressor grid, rectangular indexer) size by it, so no
        #     seq can overflow them. It is NOT the total compute size -- that is
        #     running_tokens, bucketed from the scheduled tokens' real sum, so a
        #     long-tail seq no longer inflates the batch row count.
        buckets = resolve_q_buckets(self.config.dspark.ragged_graph_sizes, full_q)
        if self.enforce_eager or batch.is_mixed:
            # Eager: no graph → capacity == exact Σ (no bucket). Scalar = batch max
            # real len (positions/attn bound); layout is pure flat Σ.
            q_eff = int(new_len.max()) if scheduled_bs > 0 else full_q
        else:
            # Graph: q_eff = smallest bucket >= the real MAX per-seq len, so no
            # seq ever exceeds q_eff. Per-seq structures (compressor grid,
            # rectangular indexer) size by q_eff and can't overflow -- no separate
            # full_q cap needed. The TOTAL compute size is `running_tokens`,
            # settled apart from this by `ForwardMode`, so q_eff no longer needs
            # to track the sum/avg.
            q_eff = (
                quantize_to_bucket(int(new_len.max()), buckets)
                if scheduled_bs > 0
                else full_q
            )
            # Under FULL cudagraphs nothing flat is recorded, so a packed run has
            # no width to land on and shrinking buys nothing -- the replay is
            # rectangular either way. WHICH width it lands on is not asked here:
            # `ForwardMode.decide` settles that on the DP-agreed total, and a
            # second search on this rank's own count is how the two came to
            # disagree. A miss there forwards the run eagerly, which is what the
            # branch above already does under `enforce_eager`.
            if not self._tr_hybrid_active():
                return  # stay rectangular

        resize_decode_tokens(batch, new_len)
        # No marker is published for "this step shrank": a shrunk step is
        # `num_scheduled_tokens` with smaller entries, and every reader reads
        # those. `scheduled_spec_decode_tokens` keeps its full width --
        # `prepare_input_ids` slices it per request (`spec[i, :len_i - 1]`).
        return int(q_eff)

    def _verifies_drafts(self, batch: ScheduledBatch, is_prefill: bool) -> bool:
        """Whether this forward scores drafts with the rejection sampler.

        A P/D producer keeps the drafter only to write its context KV; the
        scheduler never pads drafts for it, so its decodes (the step that
        surfaces a deferred T0) are q=1 and have nothing to verify. Nor has a
        step with no request (an idle DP rank's).
        """
        return (
            not is_prefill
            and hasattr(self, "drafter")
            and not self.tokenID_processor.is_pd_producer
            and batch.total_seqs_num_decode > 0
        )

    def _verify_spans(
        self, batch: ScheduledBatch
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample counts and cumulative ends in logit-row space."""
        n_p = batch.total_seqs_num_prefill
        # A mixed step verifies its decode rows as a pure decode would, so it
        # asks `_verifies_drafts` the decode question; pure prefill samples
        # without verification.
        if not self._verifies_drafts(batch, is_prefill=n_p > 0 and not batch.is_mixed):
            return None
        if n_p == 0:
            _, lens, cu = self.attn_metadata_builder.decode_spans(batch)
            return lens, cu[1:]
        lens = np.concatenate(
            [
                np.ones(n_p, dtype=np.int32),
                np.asarray(batch.num_scheduled_tokens[n_p:], dtype=np.int32),
            ]
        )
        return lens, np.cumsum(lens, dtype=np.int32)

    def prepare_inputs(
        self,
        batch: ScheduledBatch,
        input_ids: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        spec_decode_indices: tuple[np.ndarray, int] | None,
    ):
        # Always supplied, settled in `prepare_model` (which is where the reason
        # lives). The q-bucket shrink ran there too, so `batch` is already
        # reduced here.
        is_prefill = forward_mode.is_prefill
        is_mixed = batch.is_mixed
        scheduled_tokens = batch.total_tokens_num
        sync = forward_mode.sync
        running_tokens_are_unified = forward_mode.running_tokens_are_unified

        # The step's two units, read from where they were settled: `running_bs`
        # sizes everything per-sequence, `running_tokens` everything per-row.
        running_bs = forward_mode.running_bs
        running_tokens = forward_mode.running_tokens
        spec_decode_metadata = None
        attn_metadata, positions = self.attn_metadata_builder.build(
            batch=batch,
            running_bs=running_bs,
            running_tokens=running_tokens,
            max_seqlen_q=forward_mode.max_seqlen_q,
            is_prefill=is_prefill,
            ubatch_slices=forward_mode.ubatch_slices,
            pcp_groups=forward_mode.pcp_groups,
        )
        if spec_decode_indices is not None:
            sampled_ids = (
                input_ids[attn_metadata.sampled_token_indices]
                if is_mixed
                else input_ids
            )
            spec_decode_metadata = self.drafter.calc_spec_decode_metadata(
                sampled_ids, spec_decode_indices
            )
        self.attn_metadata_builder.prepare_model_inputs(input_ids, attn_metadata)
        context = Context(
            positions=positions,
            is_prefill=is_prefill,
            is_dummy_run=batch.is_dummy_run,
            scheduled_bs=forward_mode.scheduled_bs,
            scheduled_tokens=scheduled_tokens,
            running_bs=running_bs,
            running_tokens=running_tokens,
            running_tokens_are_unified=running_tokens_are_unified,
            forward_mode=forward_mode,
            scheduled_tokens_gpu=self.forward_vars["batch_info"].gpu[1:2],
        )

        set_forward_context(
            attn_metadata=attn_metadata,
            atom_config=self.config,
            context=context,
            running_tokens_per_dp_rank=self.running_tokens_per_dp_rank,
            spec_decode_metadata=spec_decode_metadata,
            ubatch_slices=forward_mode.ubatch_slices,
            ub_tokens_across_dp=sync.ub_tokens_across_dp,
            token_graph_variant=self._fv_idx,
        )

    @h2d_producer("sampling")
    def prepare_sample(
        self, batch: ScheduledBatch, publication_group
    ) -> tuple[
        torch.Tensor, int | torch.Tensor | None, float | torch.Tensor | None, bool, bool
    ]:
        bs = batch.total_seqs_num

        # Check on CPU whether all requests are greedy (temperature=0)
        all_greedy = (batch.temperatures == 0).all()

        # Check on CPU whether any fan-out sibling needs per-row random noise.
        # Missing attribute (e.g. dummy runs, older callers) -> False.
        noise = getattr(batch, "needs_independent_noise", None)
        needs_independent_noise = noise is not None and bool(noise.any())

        temp_buffer = self.forward_vars["temperatures"]
        # Clamp temperatures on CPU to avoid division by zero in sampler
        np.maximum(batch.temperatures, SAMPLER_EPS, out=temp_buffer.np[:bs])

        # Check on CPU whether filtering is needed to avoid GPU sync in sampler.
        # If no filtering needed, return None to skip GPU copy entirely.
        needs_topk = (batch.top_ks != -1).any()
        needs_topp = (batch.top_ps < 1.0).any()

        # Uniform filters are already known on the CPU. Keep them as scalars
        # for AITER's fast dispatch instead of uploading and reading them back.
        top_ks = top_ps = None
        top_k_count = top_p_count = None
        if needs_topk:
            if bs == 1 or (batch.top_ks == batch.top_ks[0]).all():
                top_ks = int(batch.top_ks[0])
            else:
                top_k_buffer = self.forward_vars["top_ks"]
                top_k_buffer.np[:bs] = batch.top_ks
                top_ks = top_k_buffer.gpu[:bs]
                top_k_count = bs

        if needs_topp:
            if bs == 1 or (batch.top_ps == batch.top_ps[0]).all():
                top_ps = float(np.float32(batch.top_ps[0]))
            else:
                top_p_buffer = self.forward_vars["top_ps"]
                top_p_buffer.np[:bs] = batch.top_ps
                top_ps = top_p_buffer.gpu[:bs]
                top_p_count = bs

        lossless = _draft_lossless(self)
        # The lossless draft samples within every row's own filters, and a
        # verify head draws within every row's top-p (`HeadDraw.top_ps`): each
        # row's, off (-1 / 1.0) and uniform ones included.
        if lossless is not None and top_k_count is None:
            self.forward_vars["top_ks"].np[:bs] = batch.top_ks
            top_k_count = bs
        if top_p_count is None and (
            lossless is not None or self.verify_head is not None
        ):
            self.forward_vars["top_ps"].np[:bs] = batch.top_ps
            top_p_count = bs

        logprob_count = None
        batch.logprob_request_indices = None
        batch.logprob_rows = None
        if getattr(batch, "any_logprobs", False):
            lengths, width = None, 1
            spans = self._verify_spans(batch)
            if spans is not None:
                lengths, _ = spans
                width = self.drafter.mtp_k + 1
            requested, model_rows, sample_rows = host_logprob_rows(
                batch.logprob_requested, lengths, width
            )
            buffer = self.forward_vars["logprob_request_indices"]
            n, m = len(requested), len(model_rows)
            logprob_count = n + m + sample_rows.size
            buffer.np[:n] = requested
            buffer.np[n : n + m] = model_rows
            buffer.np[n + m : logprob_count] = sample_rows.ravel()
            batch.logprob_request_indices = buffer.gpu[:n]
            batch.logprob_rows = LogprobRows(
                batch.logprob_request_indices,
                buffer.gpu[n : n + m],
                buffer.gpu[n + m : logprob_count].view(n, width),
            )

        # Read back by `postprocess` through the token-constraint boundary.
        channel_count = None
        if batch.required_channel is not None:
            self.forward_vars["required_channel_states"].np[
                :bs
            ] = batch.required_channel_states
            channel_count = bs

        # Published with the token inputs (`prepare_input_ids`).
        publication_group.set_counts(
            {
                "temperatures": bs,
                "top_ks": top_k_count,
                "top_ps": top_p_count,
                "required_channel_states": channel_count,
                "logprob_request_indices": logprob_count,
            }
        )
        if hasattr(self, "drafter"):
            self.drafter.stage_sampling(batch, bs, publication_group)
        # The draft's own inputs (its Philox key and where its q goes), staged into
        # the same publication so the upload stays a single batched H2D and is
        # covered by this forward's staging window.
        if lossless is not None:
            lossless.stage(
                batch,
                bs,
                publication_group,
                # A dummy forward's and an align-only propose's drafts are
                # dropped, so they must not claim q slots or write q.
                drafts_verifiable=not batch.is_dummy_run
                and not self._is_pure_middle_chunk(batch),
                # Only a forward whose verify reads q looks it up: the gate
                # `postprocess` asks `verify_inputs` under.
                verifies=not all_greedy
                and self._verifies_drafts(batch, batch.total_tokens_num_prefill > 0),
            )
        temperatures = temp_buffer.gpu[:bs]

        return temperatures, top_ks, top_ps, all_greedy, needs_independent_noise

    @_profile_runner_stage
    def prepare_model(self, batch: ScheduledBatch):
        shrunk_q = self._dspark_apply_q_bucket(batch)
        # The step's shape, settled once. Here rather than in prepare_inputs
        # because DSpark under DP needs the reduced query length BEFORE
        # prepare_input_ids sizes the buffer, and because one call site is the
        # only way the step is guaranteed a single cross-DP collective.
        dp_size = self.config.parallel_config.data_parallel_size
        forward_mode = ForwardMode.decide(
            batch=batch,
            dp_size=dp_size,
            dp_group=get_dp_group().cpu_group if dp_size > 1 else None,
            enforce_eager=self.enforce_eager,
            step_needs_eager=self.attn_metadata_builder.step_needs_eager(batch),
            capture_sizes=self.capture_sizes_np,
            is_block_drafter=(
                hasattr(self, "drafter") and self.drafter.is_block_drafter
            ),
            tbo_on=self.config.enable_tbo,
            local_tbo=self._local_tbo_eligibility(batch),
            max_seqlen_q=(batch.num_spec_step + 1 if shrunk_q is None else shrunk_q),
            running_tokens_per_dp_rank=self.running_tokens_per_dp_rank,
            graph_shapes=self._producer_graph_shapes(),
            tbo_decode=self.config.enable_tbo_decode,
            tbo_decode_graphs=self.tbo_decode_graphs,
            greedy_verify=self._dp_picks_vote(batch),
        )
        forward_mode = self._cut_ubatches(forward_mode, batch)
        forward_mode = self._gate_index_local(forward_mode, batch)
        # The step's DP sync, identical on every rank, for readers after the
        # forward (the EPLB forward monitor: its prefill OR and token row; the
        # LM head: whether every rank takes the picks exchange).
        self.step_dp_sync = forward_mode.sync
        token_group = self.h2d_groups["token_inputs"]
        spec_decode_indices = None
        temperatures, top_ks, top_ps, all_greedy, needs_independent_noise = (
            self.prepare_sample(batch, token_group)
        )
        builder = self.attn_metadata_builder
        if batch.is_mixed:
            # Token assembly consumes decode-local spans. Prefill publishes
            # its independent query layout in the private metadata bank.
            lengths = batch.num_scheduled_tokens[batch.total_seqs_num_prefill :]
            query_bs, query_tokens = (
                batch.total_seqs_num_decode,
                batch.total_tokens_num_decode,
            )
        else:
            lengths = builder.query_lengths(
                batch, forward_mode.is_prefill, forward_mode.running_tokens
            )
            query_bs, query_tokens = (
                forward_mode.running_bs,
                forward_mode.running_tokens,
            )
        token_group.set_counts(
            builder.prepare_query_metadata(
                lengths,
                query_bs,
                query_tokens,
                forward_mode.decode_ubatch_slices,
            )
        )
        spec_group = self.h2d_groups.get("spec_decode")
        spans = self._verify_spans(batch) if spec_group is not None else None
        if spans is not None:
            lens, cu_end = spans
            spec_decode_indices = self.drafter.prepare_spec_decode_indices(
                lens, cu_end, token_group
            )
        # `ATOM_M3_DEVICE_VERDICT` (getattr: a runner built without `__init__`
        # may lack it; off, nothing below changes).
        device_verdict_on = getattr(self, "_device_verdict_on", False)
        self.device_verdict_eligible = (
            device_verdict_on and self._device_verdict_eligible(batch, forward_mode)
        )
        # A step built without the previous verify's host-side status takes it
        # after the target's launch (`forward`): a pure prefill, or a decode
        # whose builder advances from the previous verdict on the device.
        # Mixed decode rows need the host counts before attention stages their
        # rolled-back context lengths, even though the mode is prefill. The
        # builder is asked every step, a prefill's included: its answer also
        # records the step, so a later decode knows what forward ran before it
        # (`DeviceRound.consumes`).
        consumes_verdict = self.attn_metadata_builder.consumes_device_verdict(
            batch, forward_mode.max_seqlen_q
        )
        if device_verdict_on:
            self._note_device_verdict(
                batch, consumes_verdict, forward_mode.max_seqlen_q
            )
        self.spec_status_deferred = (
            forward_mode.is_prefill and not batch.is_mixed
        ) or consumes_verdict
        # No GPU consumer runs between these host producers and this
        # upload. Token assembly publishes before launching its kernel.
        input_ids = self.tokenID_processor.prepare_input_ids(
            batch,
            forward_mode.max_seqlen_q,
            token_group,
            defer_spec_status=self.spec_status_deferred
            or self.attn_metadata_builder.settles_spec_status(
                batch, forward_mode.max_seqlen_q
            ),
        )
        self.prepare_inputs(
            batch,
            input_ids,
            forward_mode=forward_mode,
            spec_decode_indices=spec_decode_indices,
        )
        self.tokenID_processor.flush_fill()
        if not self.spec_status_deferred:
            # Whatever the builder left owed is taken before the launch, last:
            # the preparation above overlaps the wait.
            self.attn_metadata_builder.take_spec_status(self.tokenID_processor)

        # Stage scheduler anchor overrides while this forward's staging window
        # is still open. This pinned mirror is reused, so copying it later from
        # postprocess would fall outside the preparation completion event.
        if hasattr(self, "drafter"):
            forward_context = get_forward_context()
            if batch.next_token_ids is not None:
                forward_context.context.draft_anchor_overrides = (
                    self.drafter.anchors_to_gpu(batch.next_token_ids)
                )
        return (
            input_ids,
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            needs_independent_noise,
        )

    @staticmethod
    def _detailed_label_suffix(batch: ScheduledBatch | None) -> str:
        """Detailed attention aggregates for the trace label, or ``""``.

        These fields are only populated by
        `Scheduler.compute_detailed_aggregates` when profiling is active
        and ``ATOM_ENABLE_DETAILED_ANNOTATION`` is set, so on the normal
        (unprofiled) path this returns an empty string without any extra work.
        Appending here keeps the annotation on the ``prefill[]``/``decode[]``
        ``record_function`` (a GPU-recognized layer) instead of nesting an
        extra span above ``run_model``.
        """
        if batch is None or batch.detailed_sqsq is None:
            return ""
        return (
            f" sqsq={batch.detailed_sqsq}"
            f" sqsk={batch.detailed_sqsk}"
            f" sk={batch.detailed_sk}"
        )

    def _apply_pcp_balanced_stripe(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        groups: "list[PcpBalGroup]",
        pcp_size: int,
        forward_context,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """PCP+TBO prefill per-group round-robin stripe, before UBatchWrapper.

        Each request group is padded to a pcp multiple and round-robin striped
        as a WHOLE (so sequences stay intact per group), then the two groups'
        1/pcp shards are concatenated into [g0_local | g1_local]. token_slice
        (built in prepare_inputs) indexes into this concat. Returns the striped
        (input_ids, positions).
        """
        g_ids, g_pos = [], []
        for grp in groups:
            seg_ids = input_ids[grp.tok_start : grp.tok_end]
            seg_pos = positions[grp.tok_start : grp.tok_end]
            pad = grp.pad_total - (grp.tok_end - grp.tok_start)
            if pad > 0:
                seg_ids = torch.cat([seg_ids, seg_ids.new_zeros(pad)])
                seg_pos = torch.cat([seg_pos, seg_pos.new_zeros(pad)])
            g_ids.append(pcp_round_robin_split(seg_ids, pcp_size))
            g_pos.append(pcp_round_robin_split(seg_pos, pcp_size))
        input_ids = torch.cat(g_ids)
        positions = torch.cat(g_pos)
        # context.positions = local per-group concat so _make_ubatch_context
        # slices each ubatch's forward positions correctly.
        forward_context.context.positions = positions
        return input_ids, positions

    def _restore_pcp_balanced_output(
        self,
        mo: torch.Tensor,
        groups: "list[PcpBalGroup]",
        pcp_size: int,
    ) -> torch.Tensor:
        """Restore PCP+TBO request-boundary-split output.

        UBatchWrapper concatenated the two groups' 1/pcp output shards
        [g0_local | g1_local]. Each group was striped independently, so restore
        per group: pcp_allgather_rerange its shard back to the group's global
        order, crop the per-group pad, then concat to the full global sequence.
        """
        outs = []
        off = 0
        for grp in groups:
            local_len = grp.pad_total // pcp_size  # group's 1/pcp token count
            seg = pcp_allgather_rerange(mo[off : off + local_len], pcp_size)
            outs.append(seg[: grp.tok_end - grp.tok_start])  # crop per-group pad
            off += local_len
        return torch.cat(outs)

    def _setup_pp_shared_indexer(self):
        """Cache per-rank predicates for GLM-5.2 DSA IndexShare PP-boundary
        top-k transfer. Computed once.

        A "shared" attention layer reuses the prior "full" layer's sparse top-k
        via the per-rank scratch buffer ``_sparse_kv_indices_gpu``. When a PP
        boundary splits a shared group, the receiving rank's leading shared
        layers need the sending rank's top-k, so it is carried across the
        boundary. No-op for dense models, sparse models with no shared layers,
        pp=1, or when every rank starts on a "full" layer.
        """
        if getattr(self, "_pp_share_indexer_ready", False):
            return
        self._pp_share_indexer_ready = True
        self._pp_send_needs_sparse = False
        self._pp_recv_needs_sparse = False
        self._pp_index_topk = 0
        if not self.has_mla_indexer:
            return
        pp = get_pp_group()
        if pp.world_size <= 1:
            return
        # Unwrap to the module exposing the PP layer range (make_layers sets
        # start_layer/end_layer on the inner model; UBatchWrapper/CausalLM wrap it).
        inner = self.model
        while not hasattr(inner, "start_layer") and hasattr(inner, "model"):
            inner = inner.model
        if not hasattr(inner, "start_layer"):
            return

        hf = self.config.hf_config
        # This rank consumes the prior rank's top-k iff its first layer is shared.
        self._pp_recv_needs_sparse = (not pp.is_first_rank) and skips_index_topk(
            hf, inner.start_layer
        )
        # The next rank consumes this rank's top-k iff ITS first layer
        # (== this rank's end_layer) is shared.
        self._pp_send_needs_sparse = (not pp.is_last_rank) and skips_index_topk(
            hf, inner.end_layer
        )
        # Transfer the physical producer row width, not the logical top-k.
        # GLM-5.3 appends up to index_kpool-1 tail tokens and rounds each row
        # to 128 columns; slicing at index_topk would start every later row at
        # the wrong offset.
        self._pp_index_topk = int(
            getattr(
                self.attn_metadata_builder,
                "index_topk_out",
                self.config.hf_config.index_topk,
            )
        )
        if self._pp_recv_needs_sparse or self._pp_send_needs_sparse:
            logger.info(
                "[%s] PP shared-indexer transfer: recv=%s send=%s "
                "(layers [%d,%d), index_topk=%d)",
                self.rank_name,
                self._pp_recv_needs_sparse,
                self._pp_send_needs_sparse,
                inner.start_layer,
                inner.end_layer,
                self._pp_index_topk,
            )

    def _padded_inputs(self, forward_mode: ForwardMode):
        """The step's ids and positions at the height it runs, whatever its
        phase: metadata and collectives already use `running_tokens`, so the
        model's activations take that height too, with legal ids/positions
        (zeros) in the rows past the scheduled ones."""
        scheduled = forward_mode.scheduled_tokens
        running = forward_mode.running_tokens
        ids = self.forward_vars["input_ids"].gpu[:running]
        positions = (
            self._mrope_positions_view(running)
            if self.use_mrope
            else self.forward_vars["positions"].gpu[:running]
        )
        assert ids.shape[0] == running and positions.shape[-1] == running
        if running > scheduled:
            # The builders publish `positions` (and the MRoPE plane) out to
            # `running_tokens` themselves.
            ids[scheduled:].zero_()
        return ids, positions

    @_profile_runner_stage
    @record_gpu_forward
    def run_model(
        self,
        input_ids: torch.Tensor,
        batch: ScheduledBatch | None = None,
    ) -> torch.Tensor | None:
        """The forward of the step: its hidden states on the running rows
        (a decode graph records the forward alone; the head runs after it,
        `run_lm_head`); None on a PP stage that sends them on, or a step the
        model ran whole (`_served`)."""
        self._served = None  # set below when the model serves the whole step
        if self._graphs_hold_outputs:
            # the last step's graph's; this step's come with its replay
            self.drafter.take_step_taps(None)
        forward_context = get_forward_context()
        context = forward_context.context
        bs = context.scheduled_bs
        is_prefill = context.is_prefill
        positions = context.positions

        # Dispatch is owned by ForwardMode.decide() (called in prepare_model).
        # Every run_model caller MUST go through prepare_inputs first, so
        # forward_mode is always set here.
        forward_mode = context.forward_mode
        assert forward_mode is not None, (
            "context.forward_mode is None; run_model invoked without going "
            "through prepare_model. Add ForwardMode.decide() at the new "
            "entry point instead of re-deriving the 4-OR dispatch here."
        )
        # Single canonical shape check; contract owned by ForwardMode, which
        # short-circuits only on prefill. The padded step is the one it is for.
        forward_mode.assert_shape_contract(input_ids, forward_context.attn_metadata)

        # Profiler label. Kind (prefix) distinguishes real/dummy and
        # eager/cudagraph; `tbo=1` marks a step that ran TBO ubatches; `tok`
        # shows the rows padded past the scheduled ones and `dp` what every DP
        # rank scheduled. See `build_run_label`.
        sync = forward_mode.sync
        # The sync's rows are the DP group, a group of one's its own row.
        dp, dp_rank = None, 0
        if len(sync.prefill_across_dp) > 1:
            dp = tuple(
                zip(
                    sync.scheduled_tokens_per_dp_rank.tolist(),
                    sync.prefill_across_dp,
                )
            )
            dp_rank = self.config.parallel_config.data_parallel_rank
        label = build_run_label(
            is_prefill=is_prefill,
            use_cudagraph=forward_mode.use_cudagraph,
            # A DP-sync step: one with no request.
            is_dummy=bs == 0,
            tbo_on=forward_context.ubatch_slices is not None,
            scheduled_bs=bs,
            running_bs=context.running_bs,
            batch=batch,
            detailed_suffix=self._detailed_label_suffix(batch),
            running_tokens=forward_mode.running_tokens,
            dp=dp,
            dp_rank=dp_rank,
        )

        # PCP+TBO prefill: per-group round-robin stripe before UBatchWrapper (see
        # _apply_pcp_balanced_stripe). _pcp_tbo_balanced also gates the per-group
        # output restore further below.
        _pcp_size = self.config.prefill_context_parallel_size
        _pcp_bal_groups = forward_mode.pcp_groups
        _pcp_tbo_balanced = _pcp_bal_groups is not None
        if _pcp_tbo_balanced:
            input_ids, positions = self._apply_pcp_balanced_stripe(
                input_ids, positions, _pcp_bal_groups, _pcp_size, forward_context
            )

        if self.sp_mega_moe is not None:
            self.sp_mega_moe.before_step(sp_local_len(forward_mode.running_tokens))

        if not forward_mode.use_cudagraph:
            # prefill, or a decode no request graph serves (enforce_eager / DP
            # peer prefill / bs above the largest captured graph). Either may
            # still replay a token graph (`ForwardMode.token_graph`).
            with record_function(label):
                if forward_mode.running_tokens > forward_mode.scheduled_tokens:
                    input_ids, positions = self._padded_inputs(forward_mode)
                # The multimodal runtime owns request leases and span scatter.
                # Only the first PP stage embeds tokens; later stages receive
                # hidden states.
                inputs_embeds = None
                if (
                    is_prefill
                    and hasattr(self.model, "get_vision_embeddings")
                    and get_pp_group().is_first_rank
                    and batch is not None
                    and hasattr(batch, "multimodal_data")
                    and batch.multimodal_data
                ):
                    if all(
                        "embedding_spans" in data
                        for data in batch.multimodal_data.values()
                    ):
                        from atom.model_engine.multimodal_runtime import (
                            embed_multimodal_batch,
                        )

                        inputs_embeds = embed_multimodal_batch(
                            self.model,
                            self.vision_embeddings,
                            input_ids,
                            batch,
                            self.device,
                            self.config.torch_dtype,
                            self.read_image_embeddings,
                        )
                    else:
                        mm_data_values = list(batch.multimodal_data.values())
                        pixel_values = torch.cat(
                            [mm_data["pixel_values"] for mm_data in mm_data_values],
                            dim=0,
                        ).to(device=self.device, dtype=self.config.torch_dtype)
                        grid_thw = torch.cat(
                            [mm_data["image_grid_thw"] for mm_data in mm_data_values],
                            dim=0,
                        ).to(device=self.device)
                        vision_embeds = self.model.get_vision_embeddings(
                            pixel_values, grid_thw
                        )
                        text_embeds = self.model.embed_input_ids(input_ids)
                        inputs_embeds = self.model.merge_multimodal_embeddings(
                            input_ids, text_embeds, vision_embeds
                        )

                pp_group = get_pp_group()
                pp_enabled = pp_group.world_size > 1
                pp_metrics = None
                if pp_enabled:
                    self._setup_pp_shared_indexer()
                    pp_metrics = getattr(self, "pp_stage_metrics", None)

                intermediate_tensors = recv_aux = None
                if pp_enabled and not pp_group.is_first_rank:
                    if pp_metrics is not None:
                        pp_metrics.recv_begin()
                    if self._pp_ipc:
                        # Its aux block (if any) is filled by `_finish_pp_aux`.
                        intermediate_tensors, recv_aux = self._pp_ipc_receiver().recv()
                    else:
                        # The last stage's drafter keeps the relayed aux block
                        # (`take_relayed_aux`), so it gets a tensor of its own.
                        intermediate_tensors = recv_intermediate_tensors(
                            fresh=(PP_AUX_KEY,) if pp_group.is_last_rank else ()
                        )
                        # GLM-5.2 IndexShare: load prior rank's top-k for leading
                        # shared layers. Pop so compiled model sees only hidden_states.
                        recv_sparse = intermediate_tensors.tensors.pop(
                            "sparse_kv_indices", None
                        )
                        if recv_sparse is not None and self._pp_recv_needs_sparse:
                            tgt = self.attn_metadata_builder._sparse_kv_indices_gpu
                            tgt[: recv_sparse.numel()].copy_(recv_sparse)
                        # DSpark aux hidden states from target layers on earlier
                        # stages. Popped for the same reason as the top-k above.
                        recv_aux = intermediate_tensors.tensors.pop(PP_AUX_KEY, None)
                    if self.pp_aux_relay is not None and pp_group.is_last_rank:
                        self.pp_aux_relay.absorb(recv_aux, self.drafter)

                # Time only the chunk computation between PP receive and send.
                if pp_metrics is not None:
                    pp_metrics.forward_begin()
                chunk_sample = self._dynamic_chunking.start_sample(batch)
                if pp_enabled:
                    model_output = self.model(
                        input_ids,
                        positions,
                        intermediate_tensors=intermediate_tensors,
                        inputs_embeds=inputs_embeds,
                    )
                elif inputs_embeds is None:
                    model_output = self.model(input_ids, positions)
                else:
                    model_output = self.model(
                        input_ids, positions, inputs_embeds=inputs_embeds
                    )
                self._dynamic_chunking.finish_sample(chunk_sample)
                if pp_metrics is not None:
                    pp_metrics.forward_end()
                if envs.ATOM_STEP_MEM_LOG:
                    free, _ = torch.cuda.mem_get_info()
                    stats = torch.cuda.memory_stats()
                    logger.info(
                        "step mem: stage %d rows %d free %.2fGiB reserved %.2fGiB "
                        "allocated %.2fGiB peak %.2fGiB inactive_split %.2fGiB "
                        "segments %d device_allocs %d device_frees %d "
                        "alloc_retries %d",
                        pp_group.rank_in_group,
                        input_ids.shape[0],
                        free / (1 << 30),
                        torch.cuda.memory_reserved() / (1 << 30),
                        torch.cuda.memory_allocated() / (1 << 30),
                        torch.cuda.max_memory_allocated() / (1 << 30),
                        stats.get("inactive_split_bytes.all.current", 0) / (1 << 30),
                        stats.get("segment.all.current", 0),
                        stats.get("num_device_alloc", 0),
                        stats.get("num_device_free", 0),
                        stats.get("num_alloc_retries", 0),
                    )
                if pp_enabled and not pp_group.is_last_rank and self._pp_ipc:
                    aux = None
                    if self.pp_aux_relay is not None:
                        self._finish_pp_aux()
                        aux = self.pp_aux_relay.pack(
                            recv_aux,
                            model_output.tensors["hidden_states"].shape[0],
                        )
                    # The forward's own outputs go straight into the next
                    # stage's ring: nothing is cloned.
                    self._pp_ipc_sender().send(model_output, aux)
                    if pp_metrics is not None:
                        pp_metrics.send_end()
                    hidden_states = None
                elif pp_enabled and not pp_group.is_last_rank:
                    # GLM-5.2 IndexShare: carry top-k for next rank's shared layers.
                    if self._pp_send_needs_sparse:
                        # Use hidden_states rows (correct under PCP shard).
                        running_tokens = model_output.tensors["hidden_states"].shape[0]
                        n = running_tokens * self._pp_index_topk
                        model_output.tensors["sparse_kv_indices"] = (
                            self.attn_metadata_builder._sparse_kv_indices_gpu[:n]
                        )
                    if self.pp_aux_relay is not None:
                        aux = self.pp_aux_relay.pack(
                            recv_aux,
                            model_output.tensors["hidden_states"].shape[0],
                        )
                        if aux is not None:
                            model_output.tensors[PP_AUX_KEY] = aux
                    if self._pp_pending_send:
                        commit_pp_send_work(self._pp_pending_send)
                    # The relay's payload is copied like the rest: on a stage
                    # with no tap of its own it is a view of the resident
                    # receive buffer, which the next step's receive
                    # overwrites while this send may still be in flight.
                    self._pp_pending_send = async_send_intermediate_tensors(
                        model_output
                    )
                    if pp_metrics is not None:
                        pp_metrics.send_end()
                    hidden_states = None
                elif self._is_pure_middle_chunk(batch):
                    if _pcp_tbo_balanced:
                        model_output = self._restore_pcp_balanced_output(
                            model_output, _pcp_bal_groups, _pcp_size
                        )
                    # Middle chunk: no head, but the drafter needs the states.
                    hidden_states = model_output
                else:
                    if _pcp_tbo_balanced:
                        model_output = self._restore_pcp_balanced_output(
                            model_output, _pcp_bal_groups, _pcp_size
                        )
                    # The head and a drafter run the running tokens;
                    # `postprocess` cuts to the scheduled ones.
                    hidden_states = model_output[: forward_mode.running_tokens]
        else:
            # decode[bs=128 tok=128 d=128] / decode[... p=2 d=126 spec=3] /
            # dummy_decode[...] — see build_run_label.
            with record_function(label):
                running_bs = context.running_bs
                running_tokens = forward_mode.running_tokens

                if self._tr_hybrid_active():
                    # Replays its token graph when the step settled on one
                    # (`ForwardContext.tr_graph`).
                    _ids, _pos = self._padded_inputs(forward_mode)
                    model_output = self.model(_ids, _pos)
                    # model_output is always a plain Tensor; drafter aux capture
                    # (if any) already wrote its own buffers inside the forward.
                    return model_output[:running_tokens]

                if self._step_override is not None:
                    # The model ran the whole step (target, sampling, verify,
                    # drafts): no hidden states; postprocess reads its outputs.
                    self._served = self._step_override(input_ids, running_bs, batch)
                    if self._served is not None:
                        return None

                key = request_bucket(
                    running_bs, forward_context.attn_metadata.max_seqlen_q
                )
                # the indexer-CP gate's local recording (`_gate_index_local`)
                phase = INDEX_LOCAL_PHASE if forward_mode.index_local else None
                self.req_graph.replay(key=key, phase=phase)
                hidden_states = self._graph_outputs(key, phase, running_tokens)

        return hidden_states

    def _record_decode_graph(self, forward, key, phase, rows: int) -> None:
        """Record a decode bucket's ``forward`` of ``rows`` rows. It writes its
        hidden states into ``forward_vars["outputs"]`` (`forward_into`), or
        (`_graphs_hold_outputs`) returns them, and the graph holds them and the
        drafter's taps where the forward writes them; a tap no all-reduce of its
        writes is copied into the drafter's capture buffer as ever."""
        if not self._graphs_hold_outputs:
            self.req_graph.record(forward, key=key, phase=phase)
            return
        with keep_taps(rows) as kept:
            hidden_states = self.req_graph.record(forward, key=key, phase=phase)
        taps = self.drafter.kept_taps(kept)
        self.req_graph.hold(key, (hidden_states, taps), phase)
        self._taps_held.append((len(kept), len(taps)))

    def _graph_outputs(self, key, phase, rows: int) -> torch.Tensor:
        """The first ``rows`` hidden states of the decode graph just replayed.
        The drafter's taps come with them: its capture buffers refresh on the
        replay (their in-place copies are in the graph), or it takes those the
        graph holds (`_record_decode_graph`)."""
        if not self._graphs_hold_outputs:
            return self.forward_vars["outputs"][:rows]
        hidden_states, taps = self.req_graph.held(key, phase)
        self.drafter.take_step_taps(taps)
        return hidden_states[:rows]

    def _bind_verify_head(self) -> None:
        """The verify head (`VerifyHead`): the installed model's own
        (`verify_head`) where it has one, else, for a drafted model whose
        logits are its LM head of the final rows, the picks on that head: the
        mono launch where every TP rank serves it (`atom.mono.lm_head`), ATOM's
        Triton picks (`ArgmaxVerifyHead`) on the steps it does not.

        Also the all2all DP-sharded head whose every row's greedy pick an
        all-greedy verify takes instead of its logits (`_dp_picks_head`,
        ``ATOM_DP_LM_HEAD_PICKS``)."""
        self._dp_picks_head = (
            dp_sharded_lm_head(self.model)
            if envs.ATOM_DP_LM_HEAD_PICKS
            and getattr(self, "rejection_sampler", None) is not None
            else None
        )
        # The picks exchange on steps every DP rank verifies all greedy
        # (`_dp_picks_vote`): config only, so every rank sends the vote or none.
        self._dp_picks_exchange = bool(
            self._dp_picks_head is not None
            and envs.ATOM_DP_LM_HEAD_PICKS_EXCHANGE
            and envs.ATOM_DP_LM_HEAD_MODE == "all2all"
            and self.config.parallel_config.data_parallel_size > 1
        )
        if self._dp_picks_exchange:
            logger.info(
                "DP LM head: picks exchange on steps every DP rank verifies all "
                "greedy (ATOM_DP_LM_HEAD_PICKS_EXCHANGE)"
            )
        self.verify_head = getattr(self.model, "verify_head", None)
        if self.verify_head is not None:
            return
        lm_head = argmax_lm_head(self.model)
        if lm_head is None or getattr(self, "rejection_sampler", None) is None:
            return
        verifiers = IdVerifiers.from_spec(
            self.config.speculative_config,
            self.device,
            lambda: self.forward_vars["temperatures"].gpu,
            lambda: self.forward_vars["top_ps"].gpu,
        )
        # a decode step's rows at most: its widest batch's verify rows
        max_rows = verifiers.rq * max_schedulable_decode_bs(
            self.config.max_num_seqs, self.config.max_num_batched_tokens, verifiers.rq
        )
        picks = ArgmaxVerifyHead(
            lm_head,
            verifiers,
            lambda: self.forward_vars["input_ids"].gpu,
            max_rows,
        )
        if envs.ATOM_M3_LM_HEAD_PICK:
            tp = get_tp_group()
            bound = picks.bind_pick(tp.cpu_group, tp.rank_in_group)
            logger.info("LM head pick (ATOM_M3_LM_HEAD_PICK): bound %s", bound)
        # the launch's kernels (FlyDSL) loaded only where the deployment takes
        # it: the same answer on every rank, so none enters the bind's
        # collective alone
        if mono_head_refusal(get_tp_group().world_size) is not None:
            self.verify_head = picks
            return
        self.verify_head = resolve_obj_by_qualname(MONO_VERIFY_HEAD)(picks, max_rows)

    def flush_pp_send(self) -> bool:
        """Flush pending PP isend. Returns True for call_func wait_out."""
        if self._pp_pending_send:
            commit_pp_send_work(self._pp_pending_send)
        return True

    def _pp_ipc_receiver(self):
        if self._pp_ipc_rx is None:
            from atom.distributed.pp_ipc import PPIpcReceiver

            relay = self.pp_aux_relay
            aux_cols = 0
            if relay is not None and relay.incoming_ids:
                aux_cols = len(relay.incoming_ids) * relay.spec.hidden_size
            self._pp_ipc_rx = PPIpcReceiver(
                self.config.max_num_batched_tokens,
                self.hf_text_config.hidden_size,
                self.config.torch_dtype,
                aux_cols,
            )
        return self._pp_ipc_rx

    def _pp_ipc_sender(self):
        if self._pp_ipc_tx is None:
            from atom.distributed.pp_ipc import PPIpcSender

            # The sender copies the forward's outputs without a clone, safe
            # only while no graph owns them (the NCCL path clones for that).
            assert self.enforce_eager, "PP IPC sends uncloned outputs: eager only"
            self._pp_ipc_tx = PPIpcSender()
        return self._pp_ipc_tx

    def _finish_pp_aux(self) -> None:
        """Fill this step's relayed aux block from the IPC ring (a stream wait:
        its copy ran under the forward); call before the aux is first read."""
        if self._pp_ipc_rx is not None:
            self._pp_ipc_rx.finish_aux()

    def release_constraints(self, request_ids):
        release_token_constraints(self, request_ids)

    def await_forwards(self) -> None:
        """Return once everything this rank sent to its device has run: a
        weight cache daemon's `stop` waits for it."""
        torch.cuda.synchronize(self.device)

    def other_weights_refusal(self) -> str | None:
        """Why this rank could not go on once the weights it maps hold other
        values (None: it could), the same on every rank of the launch: a
        write in place leaves what is kept of the checkpoint or made of the
        weights elsewhere (mono kernels' copies, an attention backend's own
        tables, what a post-load hook made). Not asked of a drafter: the
        daemon writes no other values for a launch that has one."""
        if envs.ATOM_MONO_ENABLE:
            return (
                "mono kernels may serve, and keep copies of the weights "
                "(ATOM_MONO_ENABLE=0 serves without them)"
            )
        if self.attn_metadata_builder.keeps_checkpoint_state:
            return (
                "its attention backend keeps tables it read from the "
                "checkpoint: a load leaves them"
            )
        if any(has_post_load(mod) for mod in self.model.modules()):
            return (
                "a module keeps what its post_load hook made of the weights: "
                "a load leaves it"
            )
        return None

    def weights_changed(self) -> None:
        """A weight cache daemon wrote other values into the weights, the
        experts where a load leaves them: EPLB, if on, starts again from that
        placement (collective on the EP group)."""
        reset_eplb_placement()

    def undo_weight_changes(self) -> list[str]:
        """A weight cache daemon's `restore`: undo what this rank's components
        did to the weights since their load (collective on the EP group).
        Returns what was undone."""
        return restore_eplb_placement()

    def prepare_structured_output(
        self,
        schema,
        tool_format,
        reasoning_end,
        fingerprint,
        vocab_size,
        request_ids=(),
    ):
        return structured_output.prepare_worker_grammar(
            self,
            schema,
            tool_format,
            reasoning_end,
            fingerprint,
            vocab_size,
            request_ids,
        )

    def _settle_mixed_verdict(
        self,
        batch: ScheduledBatch,
        num_reject_tokens: torch.Tensor,
        anchors: torch.Tensor,
    ) -> None:
        """Re-express a mixed step's verdict in the batch's TOKEN rows, in place.

        The rejection verdict is computed over LOGIT rows: `anchors` is each
        request's bonus logit row minus its drafts plus its accepts, and
        `num_reject` is `mtp_k - accepted`. On a pure-decode step logit rows are
        token rows. On a mixed step the LM head keeps one row per prefill seq
        (its last token) and then every decode token, so:

        * a prefill row (they lead the batch) verified a 0-draft span. It
          rejects nothing, as a pure-prefill step reports it -- left at
          `mtp_k`, the next step rolls that request's ctx back K positions the
          moment it decodes, shifting its positions and KV slots, and the
          acceptance stats count K rejected drafts it never had. Its anchor is
          its chunk's last TOKEN row, not its logit row.
        * a decode row's logit row `n_p + j` is token row `n_p_tokens + j`.
        """
        n_p = batch.total_seqs_num_prefill
        num_reject_tokens[:n_p] = 0
        rows = get_forward_context().attn_metadata.sampled_token_indices
        anchors.copy_(rows[anchors.long()])

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The model's logits of ``hidden_states``: every sampling path's; or fp32
        greedy ids [rows] on a decode the DP-sharded head serves under
        ``ATOM_DP_LM_HEAD_MODE=argmax``."""
        return self.model.compute_logits(hidden_states)

    def run_lm_head(
        self, batch: ScheduledBatch, hidden_states: torch.Tensor, all_greedy: bool
    ) -> LmHeadOutput:
        """The step's LM head, after the forward and outside its graph, on the
        forward's stream: the verify head's verify where its ids stand for
        the step, else the logits (or fp32 greedy ids on a decode the DP-sharded
        head serves under `ATOM_DP_LM_HEAD_MODE=argmax`; neither on a step the
        model ran whole, `_served`). A lossless drafter's sampled step verifies by the
        probability ratio, which reads the logits."""
        if self._served is not None:
            return LmHeadOutput(None, None)
        head = self.verify_head
        ratio_verify = not all_greedy and _draft_lossless(self) is not None
        if (
            head is not None
            and not ratio_verify
            and head.samples_step(
                batch,
                get_forward_context().spec_decode_metadata,
                hidden_states.shape[0],
            )
        ):
            verified = head.sample_token_ids(hidden_states)
            if verified is not None:
                return LmHeadOutput(verified, None)
        picks = getattr(self, "_dp_picks_head", None)
        if picks is not None:
            greedy = dp_greedy_verify(
                batch, get_forward_context().spec_decode_metadata, all_greedy
            )
            # Every rank voted for the picks exchange (`_dp_picks_vote`): each
            # is here, with the same predicate's answer.
            agreed = getattr(self.step_dp_sync, "greedy_verify_across_dp", None)
            if agreed or greedy:
                row_ids = picks.dp_greedy_row_ids(hidden_states, exchange=bool(agreed))
                if agreed and not greedy:
                    # after the collective, so the peers are not left in it
                    raise RuntimeError(
                        "DP LM head picks exchange: this rank voted for it but "
                        "its verify reads the logits (dp_greedy_vote and "
                        "dp_greedy_verify disagree)"
                    )
                if row_ids is not None:
                    return LmHeadOutput(None, None, row_ids)
        logits = self.compute_logits(hidden_states)
        if (
            envs.ATOM_GREEDY_VERIFY_ROW_IDS
            and logits is not None
            and logits.dim() == 2  # not argmax mode's fp32 ids
            and dp_greedy_verify(
                batch, get_forward_context().spec_decode_metadata, all_greedy
            )
        ):
            # Every row's greedy id in one launch pair, verified on through the
            # target / bonus indices: the ids the rejection sampler and the
            # greedy bonus sampler take off the gathered rows, no gathers.
            return LmHeadOutput(None, None, greedy_row_ids(logits))
        return LmHeadOutput(None, logits)

    def _dp_picks_vote(self, batch: ScheduledBatch) -> bool | None:
        """This rank's vote in the step's DP sync for the DP-sharded LM head's
        picks exchange (`ATOM_DP_LM_HEAD_PICKS_EXCHANGE`): `dp_greedy_verify`
        on what `prepare_model` decides after the sync (whether the step scores
        drafts, as `_verify_spans` answers it, and whether every request is
        greedy, as `prepare_sample` reads it). None where the exchange is off,
        the same on every rank: then no rank sends the field.

        A rank with any prefill votes no: the DP-sharded head serves no such
        step (`running_tokens_are_unified` is False on every rank once one
        prefills), so the AND is False on exactly the steps no rank could take
        the exchange on, and a mixed step never reaches it on any rank."""
        if not getattr(self, "_dp_picks_exchange", False):
            return None
        if batch.has_prefill:
            return False
        verifies = self.h2d_groups.get(
            "spec_decode"
        ) is not None and self._verifies_drafts(
            batch,
            is_prefill=batch.total_seqs_num_prefill > 0 and not batch.is_mixed,
        )
        return dp_greedy_vote(batch, verifies, bool((batch.temperatures == 0).all()))

    @_profile_runner_stage
    def postprocess(
        self,
        batch: ScheduledBatch,
        temperatures: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        all_greedy: bool,
        lm_head_output: LmHeadOutput,
        # the forward's (`run_model`): the drafter's input
        hidden_states: torch.Tensor | None,
        needs_independent_noise: bool = False,
    ) -> ScheduledBatchOutput:
        spec_decode_metadata = get_forward_context().spec_decode_metadata
        bs = batch.total_seqs_num
        verified, logits, row_ids = lm_head_output
        any_greedy = _any_greedy(batch, all_greedy)
        # Keep probability payloads available on every participating rank.
        need_logprobs = batch.any_logprobs
        logprob_snapshot = None
        logprob_rows = None
        if need_logprobs:
            logprob_rows = batch.logprob_rows
        if need_logprobs and needs_constraint_snapshot(batch, spec_decode_metadata):
            logprob_snapshot = capture_token_logits(
                logits, batch, spec_decode_metadata, rows=logprob_rows
            )
        constraints = TokenConstraints.apply(self, batch, logits, spec_decode_metadata)
        if spec_decode_metadata is None:
            # The LM head emitted one row per row the step FORWARDED, which a
            # decode keeps at `running_bs` for the draft pass that follows it
            # (a prefill emits the scheduled requests' last tokens, or one
            # padding row for a rank with none). Cut to the scheduled batch
            # here and nowhere else:
            # this is the boundary where a padded forward becomes a
            # per-request result, and everything below counts requests -- the
            # sampler's per-row parameters and the logprob gather both. Cut
            # after either and the pad rows divide `[running_bs, V]` by
            # `[scheduled_bs, 1]`.
            logits = logits[:bs]
            sampled_tokens = self.sampler(
                logits,
                temperatures,
                top_ks,
                top_ps,
                all_greedy,
                needs_independent_noise=needs_independent_noise,
                any_greedy=any_greedy,
            )
            # Prefill has zero bonus/rejection counts, in the same contiguous
            # layout as verification. Slice before reshaping to avoid row gaps.
            spec_counts = self.tokenID_processor.zero_spec_counts[: 2 * bs].view(2, bs)
            num_reject_tokens = spec_counts[1]
            next_token_locs = num_reject_tokens
            # No drafts scored -> no spec status; the drafter anchors on each
            # segment's last row.
            anchors = None
        elif verified is not None:
            # The verify head picked every row and verified the drafts on them
            # (`sample_token_ids`: greedy, or draws seeded alike on every
            # rank), as the rejection sampler would. The next ids are gathered
            # below from the broadcast ids, as on the logits path.
            sampled_tokens = verified.token_ids[:bs]
            spec_status = verified.spec_status[:, :bs]
            num_bonus_tokens, num_reject_tokens, anchors = spec_status
            next_token_locs = num_bonus_tokens
            spec_counts = spec_status[:2]
        elif self._served is not None:
            # The step override verified on the GPU: the rejection sampler's
            # (output_token_ids [bs, k + 1], spec status [3, bs]).
            sampled_tokens, spec_status = self._served.verify_outputs(bs)
            num_bonus_tokens, num_reject_tokens, anchors = spec_status
            next_token_locs = num_bonus_tokens
            spec_counts = spec_status[:2]
        elif row_ids is not None:
            # An all-greedy verify off every row's greedy pick (`run_lm_head`,
            # `dp_greedy_verify`): the rejection sampler's verify of the branch
            # below on the ids it would take off the gathered rows.
            sampled_tokens, spec_status = self.rejection_sampler.forward_row_ids(
                spec_decode_metadata, row_ids
            )
            num_bonus_tokens, num_reject_tokens, anchors = spec_status
            if batch.is_mixed:
                self._settle_mixed_verdict(batch, num_reject_tokens, anchors)
            next_token_locs = num_bonus_tokens
            spec_counts = spec_status[:2]
        else:
            assert logits is not None
            bonus_logits_indices = spec_decode_metadata.bonus_logits_indices
            target_logits_indices = spec_decode_metadata.target_logits_indices

            bonus_logits = None
            if constraints is None:
                target_logits = torch.index_select(logits, 0, target_logits_indices)
            else:
                bonus_logits, target_logits = constraints.logits, constraints.target
            # Lossless inputs determine whether verification samples are needed.
            ratio = None
            lossless = _draft_lossless(self)
            if lossless is not None and not all_greedy:
                ratio = lossless.verify_inputs(bs, temperatures, top_ks, top_ps)
            target_token_ids = bonus_token_ids = None
            # Only exact match on a sampled batch reads the target's own draw.
            if not all_greedy and ratio is None:
                if (
                    constraints is None
                    and target_logits_indices.numel()
                    and self.sampler.fuses_verify_picks(top_ks, top_ps)
                ):
                    # Both picks in one aiter call, on the two calls' own draws.
                    target_token_ids, bonus_token_ids = self.sampler.verify_picks(
                        logits,
                        target_logits_indices,
                        bonus_logits_indices,
                        spec_decode_metadata.cu_num_draft_tokens,
                        temperatures,
                    )
                else:
                    target_token_ids = self.sampler.sample_verification_tokens(
                        target_logits,
                        spec_decode_metadata.cu_num_draft_tokens,
                        temperatures,
                        top_ks,
                        top_ps,
                        any_greedy=any_greedy,
                    )
                if target_token_ids.numel() and get_tp_group().world_size > 1:
                    target_token_ids = get_tp_group().broadcast(target_token_ids, src=0)
            if bonus_token_ids is None:
                if bonus_logits is None:
                    bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
                bonus_token_ids = self.sampler(
                    logits=bonus_logits,
                    temperatures=temperatures,
                    top_ks=top_ks,
                    top_ps=top_ps,
                    all_greedy=all_greedy,
                    needs_independent_noise=needs_independent_noise or not all_greedy,
                    any_greedy=any_greedy,
                )
            sampled_tokens, spec_status = self.rejection_sampler.forward(
                spec_decode_metadata,
                target_logits,
                bonus_token_ids,
                target_token_ids=target_token_ids,
                ratio=ratio,
            )
            # PCP ranks decode redundantly but not bit-identically, so their
            # accept counts can differ: take rank 0's spec status. Ids are
            # synced below, outside this branch.
            if get_pcp_world_size() > 1 and hasattr(self, "drafter"):
                spec_status = get_pcp_group().broadcast(spec_status, src=0)
            num_bonus_tokens, num_reject_tokens, anchors = spec_status
            # Only a mixed step's verdict needs re-expressing in token rows; a
            # pure step keeps postprocess free of the mixed path entirely.
            if batch.is_mixed:
                self._settle_mixed_verdict(batch, num_reject_tokens, anchors)
            next_token_locs = num_bonus_tokens
            spec_counts = spec_status[:2]

        # The ids feed the next forward: PCP near-tie argmaxes differ (~1 bf16
        # ULP), and each SP rank samples with its own RNG.
        if (pcp_is_enabled() or sp_is_enabled()) and _needs_id_sync(
            self.tokenID_processor.is_deferred_out, hasattr(self, "drafter")
        ):
            sampled_tokens = get_pcp_group().broadcast(
                sampled_tokens.contiguous(), src=0
            )

        # Drafter input must agree across TP ranks. Ids only: the spec status
        # is deterministic on TP ranks' bit-identical inputs. An overridden
        # step's ids are identical on every TP rank (and the broadcast would
        # wait for the work it queued after them), and so are a verify head's
        # that says so (``VerifyHead.ids_agree``: picked over every rank's
        # vocab shard alike).
        tp_ids_agree = self._served is not None or (
            verified is not None and self.verify_head.ids_agree
        )
        if get_tp_group().world_size > 1 and _needs_id_sync(
            self.tokenID_processor.is_deferred_out,
            hasattr(self, "drafter"),
            tp_ids_agree,
        ):
            sampled_tokens = get_tp_group().broadcast(sampled_tokens, src=0)

        # From the ids every rank now agrees on. Only a deferred step needs
        # it: otherwise the host has these ids before the next forward.
        channel_states = (
            constraints.commit(
                sampled_tokens, batch, self.tokenID_processor.is_deferred_out
            )
            if constraints is not None
            else None
        )

        sampled_logprobs = None
        if need_logprobs:
            sampled_logprobs = gather_token_logprobs(
                logits,
                sampled_tokens,
                batch,
                spec_decode_metadata,
                snapshot=logprob_snapshot,
                rows=logprob_rows,
            )
            sampled_logprobs = pack_token_logprobs(*sampled_logprobs)
            if get_tp_group().world_size > 1 and self.tokenID_processor.is_deferred_out:
                # One bit-preserving broadcast for scores, candidate IDs and ranks.
                sampled_logprobs = get_tp_group().broadcast(sampled_logprobs, src=0)

        # An overridden step's outputs are ready on its output stream, before
        # the work it queued after them on this one.
        self.forward_done_event.record(
            None if self._served is None else self._served.output_stream
        )
        drafter = getattr(self, "drafter", None)
        if self._pp_last_async_out and _defers_pp_last_output(
            self, need_logprobs, constraints, spec_decode_metadata, drafter
        ):
            pending = self._defer_pp_last_output(batch, sampled_tokens)
            if drafter is not None:
                # What `_draft_or_commit` runs for a context-only drafter: the
                # target step's commit, which reads no sampled id; no drafts.
                self._commit_target_step(batch, anchors)
            return pending
        if (
            getattr(self, "first_token_sink", None) is not None
            and constraints is None
            and self._first_tokens_follow(batch, spec_decode_metadata)
        ):
            return self._reply_ahead_of_first_tokens(
                batch, sampled_tokens, hidden_states, num_reject_tokens, anchors
            )
        # The ids about to leave must belong to a step the model still stands behind (a step that timed out raises here).
        if self._settle_outputs is not None:
            self._settle_outputs(self.tokenID_processor.is_deferred_out)
        # Capture before prepare_sampled_ids(), which advances self.prev_batch to current batch.
        prev_batch = self.tokenID_processor.prev_batch
        token_id_dict, logprobs_map = self.tokenID_processor.prepare_sampled_ids(
            batch,
            sampled_tokens,
            self.forward_done_event,
            sampled_logprobs,
            channel_states=channel_states,
        )
        req_ids_out = list(token_id_dict)
        token_ids_out = list(token_id_dict.values())

        draft_token_ids: np.ndarray | None = None
        next_token_ids = None
        if hasattr(self, "drafter"):
            next_token_ids = torch.gather(
                sampled_tokens.view(bs, batch.num_spec_step + 1),
                1,
                next_token_locs.view(-1, 1),
            ).view(bs)
        if self.tokenID_processor.is_deferred_out:
            if hasattr(self, "drafter"):
                prev_rejected_num = self.tokenID_processor.prev_rejected_num
                prev_bonus_num = self.tokenID_processor.prev_bonus_num
                self.tokenID_processor.spec_status_queue.send(
                    spec_counts, ready=self.forward_done_event
                )
                # A builder that consumes the device verdict shifts the next
                # step by these: the same tensor the queue above copies (and
                # holds until the next step receives it), held here too so the
                # allocator keeps it until that step's shift has read it.
                self.tokenID_processor.prev_spec_counts_gpu = spec_counts
                self.tokenID_processor.prev_token_ids = next_token_ids
                # A producer that skips propose keeps the bookkeeping above:
                # its next step reads `prev_token_ids` like any other's.
                draft_token_ids = self._draft_or_commit(
                    batch, hidden_states, next_token_ids, num_reject_tokens, anchors
                )

            elif prev_batch is not None:
                prev_rejected_num = np.zeros(prev_batch.total_seqs_num, dtype=np.int32)
                prev_bonus_num = np.zeros(prev_batch.total_seqs_num, dtype=np.int32)
            else:
                # First forward pass: no deferred output yet, req_ids_out is empty
                prev_rejected_num = np.zeros(0, dtype=np.int32)
                prev_bonus_num = np.zeros(0, dtype=np.int32)
        else:
            # Undeferred: report THIS step's counts; the next batch carries them
            # back for linear-attention state rollback. Zeros if no drafts scored.
            if spec_decode_metadata is not None:
                # From the host ids, no D2H: accepted drafts + 1, then -1s.
                emitted = np.fromiter(map(len, token_ids_out), np.int32)
                prev_bonus_num = emitted - 1
                prev_rejected_num = sampled_tokens.shape[-1] - emitted
            else:
                prev_rejected_num = np.zeros(batch.total_seqs_num, dtype=np.int32)
                prev_bonus_num = np.zeros(batch.total_seqs_num, dtype=np.int32)
            if hasattr(self, "drafter"):
                draft_token_ids = self._draft_or_commit(
                    batch, hidden_states, next_token_ids, num_reject_tokens, anchors
                )

        # DSpark Phase 2: carry this step's per-request ell back to the scheduler
        # as a {req_id: ell} dict (req_id-keyed avoids any output/draft batch
        # ordering ambiguity). The worker already fired this map in propose() via
        # verify_scheduler.record_ell(batch.req_ids).
        dspark_ell = None
        verify_scheduler = getattr(drafter, "verify_scheduler", None)
        if verify_scheduler is not None:
            dspark_ell = verify_scheduler.ell_nonblocking()

        return ScheduledBatchOutput(
            req_ids=req_ids_out,
            token_ids=token_ids_out,
            draft_token_ids=draft_token_ids,
            is_deferred_out=self.tokenID_processor.is_deferred_out,
            num_rejected=prev_rejected_num,
            num_bonus=prev_bonus_num,
            logprobs=logprobs_map,
            dspark_ell=dspark_ell,
            constraint_errors=constraint_errors(self),
        )

    def _defer_pp_last_output(self, batch: ScheduledBatch, sampled_tokens):
        """Last PP stage: queue the sampled ids' D2H copy and return at once;
        `pp_collect_output` takes them after the next forward is launched."""
        # A non_blocking device-to-host copy lands in pinned memory
        # (`_to_copy`), so this returns before the copy finishes.
        cpu = sampled_tokens.to("cpu", non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        errors = constraint_errors(self)
        self._pp_pending_out.append((list(batch.req_ids), cpu, done, errors))
        return PP_OUTPUT_PENDING

    def _first_tokens_follow(self, batch: ScheduledBatch, spec_decode_metadata) -> bool:
        """Whether this step replies now and its sampled ids follow
        (ATOM_DSPARK_PD_REPLY_AT_LAUNCH): the engine tagged the batch
        (`HeldFirstTokens.offer`), and this runner reads the ids on the host for
        the reply alone -- a producer that neither defers them nor drafts."""
        return bool(
            batch.first_tokens_tag is not None
            and spec_decode_metadata is None
            and not batch.any_logprobs
            and not self.tokenID_processor.is_deferred_out
            and self._served is None
            and self._settle_outputs is None
            and getattr(getattr(self, "drafter", None), "context_kv_only", False)
            and get_tp_group().world_size == 1
            and get_pcp_world_size() == 1
            and not sp_is_enabled()
        )

    def _reply_ahead_of_first_tokens(
        self, batch, sampled_tokens, hidden_states, num_reject_tokens, anchors
    ) -> ScheduledBatchOutput:
        """The reply of a step whose ids are still on the device. Their copy to
        the host is queued here, on the forward's stream: nothing the next
        forward writes, a replayed graph's own buffers included, comes before
        it. `forward` ends the step as after any other reply."""
        self._defer_pp_last_output(batch, sampled_tokens)
        landed = self._pp_pending_out[-1][2]
        self._draft_or_commit(batch, hidden_states, None, num_reject_tokens, anchors)
        bs = batch.total_seqs_num
        out = ScheduledBatchOutput(
            req_ids=list(batch.req_ids),
            token_ids=[(TOKEN_LATER,)] * bs,
            draft_token_ids=None,
            num_rejected=np.zeros(bs, dtype=np.int32),
            num_bonus=np.zeros(bs, dtype=np.int32),
        )
        out.first_tokens_tag = batch.first_tokens_tag
        sync = self.step_dp_sync
        out.first_tokens_rows = int(
            batch.total_tokens_num
            if sync is None
            else max(sync.scheduled_tokens_per_dp_rank)
        )
        self.first_token_sink.put(
            batch.first_tokens_tag, landed, self.pp_collect_output
        )
        return out

    def set_pp_async_out(self) -> bool:
        """The last stage's engine loop runs: defer sampled ids from now on."""
        self._pp_last_async_out = True
        return True

    def pp_collect_output(self) -> ScheduledBatchOutput:
        """The oldest deferred last-stage output, once its copy has landed.

        On the last stage's forward thread, by RPC from its loop: usually
        after the next forward is launched, but on an idle or held loop with
        nothing launched behind it, its wait is the batch's report time. A
        sleeping poll under ATOM_HOST_WAIT_POLL_US (`wait_event`)."""
        req_ids, cpu, done, errors = self._pp_pending_out.pop(0)
        metrics = getattr(self, "pp_stage_metrics", None)
        with metrics.timed("out_wait") if metrics is not None else nullcontext():
            wait_event(done)
        bs = len(req_ids)
        return ScheduledBatchOutput(
            req_ids=req_ids,
            token_ids=[(tid,) for tid in cpu.tolist()],
            draft_token_ids=None,
            num_rejected=np.zeros(bs, dtype=np.int32),
            num_bonus=np.zeros(bs, dtype=np.int32),
            constraint_errors=errors,
        )

    def _kv_after_forward(self) -> None:
        """Let the KV connector act behind this step's enqueued KV writes.

        lmcache_mp submits same-step saves here, fenced after the forward.
        """
        connector = get_kvconnector()
        callback = getattr(connector, "after_forward", None)
        if callable(callback):
            callback()

    def record_kv_pool_progress(self, applied_stamp: int) -> int:
        """Fence scheduler metadata on the owner stream without a forward."""
        memory = self._kv_pool_memory_provider
        if memory is None or not memory.shares_blocks:
            raise RuntimeError("no resident shared KV pool to report progress for")
        with torch.cuda.device(self.device):
            # A part capping its reports at the head's stamps (pipeline
            # progress fenced) reports this one: every batch before it has
            # been issued here, the metadata channel being in order.
            if getattr(memory, "caps_progress", False):
                stamp = memory.writes_issued(cap=applied_stamp)
            else:
                stamp = memory.writes_issued()
        if stamp is None or stamp < applied_stamp:
            raise RuntimeError("KV pool event did not cover the applied metadata")
        # The event is queued; the reporter still waits for it before Commit.
        return stamp

    def _record_kv_cache_ready(self, batch: ScheduledBatch) -> None:
        """Publish completed chunk snapshots and the legacy final-ready event."""
        # Before the early return: decodes write the pool too. Capped at the
        # head's stamp where the scheduler fences pipeline progress.
        cap = getattr(batch, "pool_progress_stamp", None)
        if cap is None:
            self._kv_pool_memory().writes_issued()
        else:
            self._kv_pool_memory().writes_issued(cap=cap)
        if batch.total_seqs_num_prefill <= 0:
            return
        connector = get_kvconnector()
        publish = getattr(connector, "publish_prefill_chunks", None)
        if callable(publish):
            publish(batch)
        if batch.is_final_chunk is None:
            req_ids = batch.req_ids
        else:
            req_ids = [
                req_id
                for req_id, is_final in zip(
                    batch.req_ids, batch.is_final_chunk, strict=True
                )
                if is_final
            ]
        if not req_ids:
            return
        callback = getattr(connector, "record_kv_cache_ready", None)
        if callable(callback):
            callback(req_ids)

    def _settle_target_pcp_split(self) -> None:
        """Snapshot the target forward's `pcp_split` before drafting clears it.
        Call right after `run_model`."""
        if getattr(self, "drafter", None) is not None:
            ctx = get_forward_context().context
            ctx.target_pcp_split = bool(ctx.pcp_split) and pcp_is_enabled()

    def _draft_kv_overlap_stream(self, drafter) -> torch.cuda.Stream | None:
        """The stream this step's draft context K/V write runs on beside the
        LM head, verify and sampling (ATOM_DSPARK_CTX_KV_OVERLAP), else None:
        on the forward's stream, in order, as it always ran.

        The write (`compute_draft_kv`: the DSpark FC over the taps, its norm,
        the context K/V GEMM, the K norm / RoPE / cache write) depends on the
        target forward alone, and nothing reads its output before the draft
        pass (`_join_draft_kv`). The head's work is mostly waiting -- the
        DP-sharded head's all-gather and all_to_all, the verify's small
        launches -- so the write's bandwidth-bound GEMMs fit under it.

        Not where the drafter cannot vouch the write issues no collective
        (`context_kv_overlappable`): a collective on a second stream could meet
        the head's DP collectives in a different order on another rank (the
        12-09 DEP4 deadlock). Not where a KV connector fences the forward's KV
        writes on the forward's stream (`after_forward` that does work, e.g. an
        LMCache save; `connector_runs_after_forward`): that fence must cover
        the draft's pool too. A composite whose sub-connectors have no such hook
        (the P/D consumer with a UMBP pool: moriio + umbp_pool) fences nothing
        there; its later fences (`_record_kv_cache_ready`: the pool's
        `writes_issued`, the ready events) come after the join. Not under a
        stream capture.
        """
        if not envs.ATOM_DSPARK_CTX_KV_OVERLAP:
            return None
        overlappable = getattr(drafter, "context_kv_overlappable", None)
        if overlappable is None or not overlappable():
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        if connector_runs_after_forward(get_kvconnector()):
            if not getattr(self, "_draft_kv_fence_logged", False):
                self._draft_kv_fence_logged = True
                logger.info(
                    "ATOM_DSPARK_CTX_KV_OVERLAP: the draft context K/V write "
                    "stays on the forward's stream: the KV connector runs "
                    "after_forward behind the forward's KV writes"
                )
            return None
        stream = getattr(self, "_draft_kv_stream", None)
        if stream is None:
            stream = self._draft_kv_stream = torch.cuda.Stream(device=self.device)
            logger.info(
                "ATOM_DSPARK_CTX_KV_OVERLAP: the draft context K/V write runs on "
                "a side stream beside the LM head"
            )
        return stream

    def _compute_draft_kv(self, drafter, hidden_states, batch) -> None:
        """`drafter.compute_draft_kv` after the target forward: on the forward's
        stream, or forked onto `_draft_kv_overlap_stream`'s behind the forward
        and left pending for `_join_draft_kv`; where the draft pass waits for the
        write itself (`DSparkProposer.late_context_gate`), posted to its gate and
        left for `_settle_late_draft_kv`. The same calls either way, so the same
        kernels on the same inputs: the same bytes."""
        positions = get_forward_context().context.positions
        side = self._draft_kv_overlap_stream(drafter)
        if side is None:
            drafter.compute_draft_kv(positions, hidden_states, batch.next_token_ids)
            return
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        # The inputs are the forward's (graph outputs, the drafter's capture
        # buffers, the staged positions and slots): keep their blocks from
        # going back to the forward stream's pool while the side stream reads.
        for t in (positions, hidden_states):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                t.record_stream(side)
        if envs.ATOM_DSPARK_CTX_FC_FIRST:
            drafter.model.ctx_fc_stream = main
        late_gate = getattr(drafter, "late_context_gate", None)
        gate = late_gate() if late_gate is not None else None
        with torch.cuda.stream(side):
            drafter.compute_draft_kv(positions, hidden_states, batch.next_token_ids)
            if gate is not None:
                gate.post()
        if envs.ATOM_DSPARK_CTX_FC_FIRST:
            drafter.model.ctx_fc_stream = None
        done = torch.cuda.Event()
        done.record(side)
        if gate is None:
            self._draft_kv_pending = (main, done)
        else:
            self._draft_kv_late = (main, done, gate)

    def _join_draft_kv(self) -> None:
        """The forward's stream waits for a forked draft context K/V write
        (`_compute_draft_kv`); nothing when none is pending. Before the draft
        reads its K/V (`propose_draft_token_ids`, `_commit_target_step`) and
        before the step's staging slot is marked done
        (`_record_forward_vars_event`: the write read its positions / slots)."""
        pending = getattr(self, "_draft_kv_pending", None)
        if pending is None:
            return
        self._draft_kv_pending = None
        main, done = pending
        main.wait_event(done)

    def _settle_late_draft_kv(self) -> None:
        """A forked draft context K/V write that `_compute_draft_kv` left to the
        draft pass: before the step's staging slot is marked done, the forward's
        stream is behind it -- through that pass, or, where no pass waited for
        it, by `_join_draft_kv`'s event."""
        late = getattr(self, "_draft_kv_late", None)
        if late is None:
            return
        self._draft_kv_late = None
        main, done, gate = late
        if gate.awaited != gate.issued:
            main.wait_event(done)

    @_hands_back_dp_vote
    @_profile_runner_stage
    @torch.inference_mode()
    @with_eplb_forward_monitor
    @_pp_stage_step
    def forward(self, batch: ScheduledBatch) -> ScheduledBatchOutput:
        # Make this forward's staging buffers safe to overwrite before
        # prepare_inputs writes them: rotate to a free slot if there is a ring,
        # otherwise wait out the previous forward's copies.
        # Dummy forwards use and asynchronously upload the same staging
        # buffers. Excluding them here leaves no event between a dummy and the
        # following real forward, allowing that real forward's CPU writes to
        # race the dummy's still-pending H2D copies.
        self._advance_forward_vars()
        self._gate_staging_reuse()
        (
            input_ids,
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            needs_independent_noise,
        ) = self.prepare_model(batch)
        self._mark_staging_h2d_enqueued()
        prepare_token_constraints(
            self, batch, get_forward_context().spec_decode_metadata
        )
        # `ATOM_DSPARK_PD_REPLY_AT_LAUNCH` (getattr as below).
        first_token_sink = getattr(self, "first_token_sink", None)
        if first_token_sink is not None:
            # The last pass's ids, unless they have left: every rank is past
            # it (the DP metadata gather above), so they are here or about to be.
            first_token_sink.deliver()
        hidden_states = self.run_model(input_ids, batch)
        # rccl DP sync: the next step's metadata gather waits on the GPU for the
        # last point a stage with cross-rank work records (`mark_dp_sync_point`):
        # the forward's MoE dispatch / combine and replayed collectives here,
        # the DP-sharded LM head's collectives right after the last of them
        # (`ParallelLMHead._dp_sharded_logits`).
        mark_dp_sync_point()
        # The status this step deferred (`prepare_model`), after the launch.
        if self.spec_status_deferred:
            self.tokenID_processor.take_deferred_spec_status()
        early_taken = early_published = False
        # `ATOM_DSPARK_EARLY_OUTPUT` (getattr: a runner built without
        # `__init__` may lack it).
        if getattr(self, "_early_output_on", False) and self._early_output_step(batch):
            # Early output: what this step reports is the previous step's, and
            # it is all in now. Rank 0 sends it while the GPU runs the target,
            # so the engine core schedules the next step while this one
            # samples and drafts. Every rank takes the same queue entries, so
            # their D2H FIFOs stay in step.
            early_output = self._deferred_output()
            early_taken = True
            if self.early_output_sink is not None:
                self.early_output_sink(early_output)
                early_published = True
        self._settle_target_pcp_split()
        # The drafter reads the relayed aux from here on (draft K/V, propose).
        self._finish_pp_aux()
        drafter = getattr(self, "drafter", None)

        pp_group = get_pp_group()
        pp_non_last = pp_group.world_size > 1 and not pp_group.is_last_rank

        # An output-less batch still runs propose() for its DP collectives.
        will_align_draft = (
            self._dp_draft_lockstep_active()
            and self._is_pure_middle_chunk(batch)
            and not batch.is_dummy_run
        )
        # Runs after EVERY target forward -- `postprocess` (hence propose) is
        # skipped for a middle chunk. Not on the aligning step: that pass is one
        # the peers never mirror.
        run_compute_draft_kv = (
            drafter is not None
            and not pp_non_last
            and not batch.is_dummy_run
            and not (will_align_draft and drafter.draft_kv_duplicates_propose)
        )
        if run_compute_draft_kv:
            self._compute_draft_kv(drafter, hidden_states, batch)
        # getattr: a batch double may lack it, as `pool_progress_stamp` below.
        stores = getattr(batch, "stores_behind_forward", ())
        if stores:
            # Right behind the state's last write: before a draft pass or the
            # next batch writes it again, and before the fences below.
            if not run_compute_draft_kv:
                raise RuntimeError("a checkpoint behind a forward that wrote no state")
            self._join_draft_kv()
            self.state_builder.execute_paged_state_copies(
                stores, (), descriptor_slot=STORES_BEHIND_DESCRIPTORS
            )
        # Every KV write of this forward is enqueued; sampling is not needed.
        self._kv_after_forward()
        if pp_non_last or self._is_pure_middle_chunk(batch):
            # This return skips `postprocess`, hence propose() and the DP
            # collectives it carries. Run it for those and drop the ids.
            if will_align_draft:
                self.propose_draft_token_ids(
                    batch,
                    self._draft_input_ids(batch, hidden_states),
                    hidden_states,
                    torch.zeros(
                        batch.total_seqs_num, dtype=torch.int32, device=self.device
                    ),
                    torch.zeros(
                        batch.total_seqs_num, dtype=torch.int32, device=self.device
                    ),
                    None,  # nothing verified -> segment's last row
                    align_only=True,
                )
            reset_forward_context()
            # The draft K/V write read this slot's positions and slots too.
            self._join_draft_kv()
            self._settle_late_draft_kv()
            # Mark this slot's GPU work (attention consumed its metadata) done.
            self._record_forward_vars_event()
            self._record_kv_cache_ready(batch)
            return ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            )

        # Under a DP-sharded head this holds the step's DP collectives (the
        # hidden all-gather, the all_to_all), which record the DP sync point
        # right after the last of them: the next step's metadata gather runs on
        # a communicator of its own, so only that event orders it behind them
        # (12-09: left at the forward's, the head's ALLTOALL_BASE and the next
        # step's _ALLGATHER_BASE were in flight on every DEP4 rank at once, each
        # waiting on the other). The head's copies and picks past its last
        # collective do not hold the gather back, nor does a head with none.
        lm_head_output = self.run_lm_head(batch, hidden_states, all_greedy)
        if drafter is not None and drafter.draft_kv_duplicates_propose:
            # The context K/V write is a draft forward (EAGLE's), which may
            # carry cross-rank kernels of its own: the point after the head
            # covers it.
            mark_dp_sync_point()
        fwd_output = self.postprocess(
            batch,
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            lm_head_output,
            hidden_states,
            needs_independent_noise=needs_independent_noise,
        )

        if early_taken:
            # Consumed by `prepare_draft_ids`; never carried into a next step.
            self.tokenID_processor._early_taken = None
        reset_forward_context()
        self._join_draft_kv()
        self._settle_late_draft_kv()
        self._record_forward_vars_event()
        self._record_kv_cache_ready(batch)
        if early_published:
            # The engine already has this step's output; a second one would be
            # read as the answer to its next call.
            return None
        return fwd_output

    def _single_group(self) -> bool:
        """One engine, one stage, no PCP / SP: the deployment the early output
        is written for. A DP group mirrors dummy forwards, PP moves the drafter
        to the last stage, and PCP / SP redo the draft inputs across ranks --
        each keeps the original step. (The device verdict also runs under DP:
        `_verdict_group`.)"""
        pc = self.config.parallel_config
        return pc.data_parallel_size == 1 and self._verdict_group()

    def _verdict_group(self) -> bool:
        """The deployments the device verdict is written for: one engine, or a
        DP-attention group. Under DP each rank verifies and shifts its own
        requests; the group agrees only on widths (`ForwardMode.decide`), and
        the shift reads the per-request spans, so a rank padded to the group's
        bucket shifts its own rows and leaves the pad. A rank with nothing
        scheduled runs a dummy step, which takes the verdict on time; the step
        after it carries no request over the dummy, so it shifts nothing. Not
        PP, which does not defer output, nor PCP / SP, whose ranks redo the
        draft inputs across ranks."""
        return (
            self.config.pipeline_parallel_size == 1
            and get_pcp_world_size() == 1
            and not sp_is_enabled()
        )

    def _device_verdict_eligible(self, batch: ScheduledBatch, forward_mode) -> bool:
        """The engine's side of taking the previous verdict on the device
        (`ATOM_M3_DEVICE_VERDICT`): a pure decode that carries requests over
        from a previous sampled step of this deferred block drafter's runner
        (DSpark: its proposer reads the step's positions on the device only),
        replayed from a whole-forward decode graph (whose grids do not read the
        host's lengths), no micro-batches, one engine (`_single_group`), or a
        DP-attention group where ``ATOM_M3_DEVICE_VERDICT=1`` asks for it
        (`_verdict_group`). The device holds the counts of the one status the
        host would receive (`spec_status_queue.pending` is that one), so both
        shift a request by the same verdict. The builder adds what its
        metadata needs (`consumes_device_verdict`)."""
        if not self._device_verdict_on:
            return False
        if not (self._device_verdict_dp or self._single_group()):
            return False
        tp = self.tokenID_processor
        return bool(
            tp.is_deferred_out
            and getattr(getattr(self, "drafter", None), "is_block_drafter", False)
            and not batch.is_dummy_run
            and batch.total_seqs_num_prefill == 0
            and batch.total_seqs_num_decode > 0
            and not getattr(batch, "structured_requests", None)
            and forward_mode.use_cudagraph
            and forward_mode.ubatch_slices is None
            and not self._tr_hybrid_active()
            and tp.prev_batch is not None
            and tp.prev_spec_counts_gpu is not None
            and tp.spec_status_queue.pending == 1
            and self._verdict_group()
        )

    def _note_device_verdict(
        self, batch: ScheduledBatch, consumed: bool, max_seqlen_q: int
    ) -> None:
        """Log, under `ATOM_M3_DEVICE_VERDICT`, the first decode step that took
        the previous verdict on the device, then every `_DV_REPORT_STEPS`
        decode steps how many of them did: the line a validation greps for
        (`device verdict:`), tagged with the DP rank: under DP attention every
        rank's runner is `Model Runner0/1`."""
        if batch.is_dummy_run or batch.total_seqs_num_decode == 0:
            return
        self._dv_decode_steps += 1
        self._dv_device_steps += int(consumed)
        dp_rank = getattr(self.config.parallel_config, "data_parallel_rank", 0)
        if consumed and not self._dv_reported:
            self._dv_reported = True
            logger.info(
                "%s dp%d: device verdict: on -- the first decode step laid out at "
                "the reservation and shifted on the device (%d requests, q=%d)",
                self.label,
                dp_rank,
                batch.total_seqs_num_decode,
                max_seqlen_q,
            )
        if self._dv_decode_steps >= _DV_REPORT_STEPS:
            logger.info(
                "%s dp%d: device verdict: %d of the last %d decode steps",
                self.label,
                dp_rank,
                self._dv_device_steps,
                self._dv_decode_steps,
            )
            self._dv_decode_steps = self._dv_device_steps = 0

    def _early_output_step(self, batch: ScheduledBatch) -> bool:
        """This step sends its output early (`ATOM_DSPARK_EARLY_OUTPUT`): a
        pure decode of a deferred-output block drafter's runner (DSpark),
        nothing in it whose output this step itself decides (token
        constraints' errors), no KV connector (it may act on a finished
        request as soon as the engine sees it), no step override (whose ids
        are settled just before they leave, `postprocess`), one engine /
        stage / PCP group."""
        if not self._early_output_on:
            return False
        tp = self.tokenID_processor
        return bool(
            tp.is_deferred_out
            and getattr(getattr(self, "drafter", None), "is_block_drafter", False)
            and not batch.is_dummy_run
            and batch.total_seqs_num_prefill == 0
            and batch.total_seqs_num_decode > 0
            and not getattr(batch, "structured_requests", None)
            and getattr(self, "_settle_outputs", None) is None
            and get_kvconnector() is None
            and self._single_group()
        )

    def _deferred_output(self) -> ScheduledBatchOutput:
        """This decode step's `ScheduledBatchOutput`, built before its
        sampling: exactly the fields `postprocess` reports on the deferred
        drafter path, every one of them the previous step's."""
        tp = self.tokenID_processor
        token_id_dict, logprobs_map, draft_token_ids = tp.take_deferred_output()
        verify_scheduler = getattr(self.drafter, "verify_scheduler", None)
        return ScheduledBatchOutput(
            req_ids=list(token_id_dict),
            token_ids=list(token_id_dict.values()),
            draft_token_ids=draft_token_ids,
            is_deferred_out=True,
            num_rejected=tp.prev_rejected_num,
            num_bonus=tp.prev_bonus_num,
            logprobs=logprobs_map,
            dspark_ell=(
                verify_scheduler.ell_nonblocking()
                if verify_scheduler is not None
                else None
            ),
            constraint_errors=constraint_errors(self),
        )

    @staticmethod
    def _is_pure_middle_chunk(batch) -> bool:
        return batch is not None and not batch.produces_output()

    def _dp_draft_lockstep_active(self) -> bool:
        """Are this rank's draft passes bound to what the DP peers run?

        Only under DP attention -- `_publish_draft_shape` returns early at
        `data_parallel_size <= 1`, where an output-less batch legitimately
        drafts nothing. PP is excluded, and asked about directly. A producer
        that keeps propose (EAGLE) still owes its peers its collectives; one
        that skips it skips it on every rank.
        """
        return (
            hasattr(self, "drafter")
            and self.config.parallel_config.data_parallel_size > 1
            and not self.tokenID_processor.is_pipeline_parallel
            and not self.drafter.context_kv_only
        )

    def _producer_graph_shapes(self):
        """The recorded `(bs, q)` keys, for the one runner allowed to miss them.

        A P/D producer keeps its drafter, so capture records q=mtp_k+1, but
        every decode it runs is q=1 -- on every rank, its DP dummy included --
        so the lookup comes out the same on each and the group goes eager
        together. Anywhere else a missing key is a capture gap, and it stays a
        `KeyError` at replay.
        """
        if (
            not self.tokenID_processor.is_pd_producer
            or not hasattr(self, "drafter")
            or self._tr_hybrid_active()
        ):
            return None
        # None under enforce_eager: nothing was recorded.
        return self.req_graph

    @_pp_stage_part("connector")
    @torch.inference_mode()
    def process_kvconnector_output(self, connector_meta_output):
        """Dispatch KV connector metadata to initiate async KV loading. A P/D
        producer with state transfer slots runs the relocating variant below."""
        if connector_meta_output is not None:
            connector = get_kvconnector()
            if connector is not None:
                connector.start_load_kv(connector_meta_output)

    @_pp_stage_part("connector")
    @torch.inference_mode()
    def _process_kvconnector_output_relocating(self, connector_meta_output):
        """`process_kvconnector_output` for a producer with state transfer slots
        (bound at sizing): copy the step's staged state, then dispatch."""
        if connector_meta_output is not None:
            connector = get_kvconnector()
            stages = connector_meta_output.state_stages
            if stages:
                # Ahead of the next forward on this stream, which may reuse
                # the live slots these copies read.
                self.state_builder.relocate_state_slots(list(stages.values()))
                connector.note_state_stages(stages)
            connector.start_load_kv(connector_meta_output)

    @torch.inference_mode()
    def async_proc_aggregation(self) -> KVConnectorOutput:
        """Collect finished send/recv status from the KV connector."""
        connector = get_kvconnector()
        if connector is None:
            return KVConnectorOutput()

        finished = connector.get_finished()
        # New connectors may return the full KVConnectorOutput so they can
        # report richer states. LMCache offload uses failed_recving to wake a
        # request for local recompute, and finished_saving to release blocks
        # whose free was deferred while a background save read their KV.
        if isinstance(finished, KVConnectorOutput):
            return finished

        # Legacy P/D connectors still return the old
        # (done_sending, done_recving) tuple. Normalize it so EngineCore and
        # Scheduler only need to consume KVConnectorOutput.
        done_sending, done_recving = finished

        return KVConnectorOutput(
            finished_sending=done_sending, finished_recving=done_recving
        )

    def _draft_input_ids(self, batch: ScheduledBatch, hidden_states) -> torch.Tensor:
        """The target ids the drafter reads, one per row the forward ran: its
        `hidden_states`' rows (a PCP rank's own shard on a pure middle chunk),
        else the step's `running_tokens` -- a step the model served whole
        (`step_override`) returns no hidden states and drafts by itself."""
        if hidden_states is None:
            rows = get_forward_context().context.forward_mode.running_tokens
        else:
            rows = hidden_states.shape[0]
        return self.tokenID_processor.input_ids.gpu[1 : rows + 1]

    def _refuse_unrelayed_pp_taps(self, drafter) -> None:
        """Under PP, refuse a drafter whose taps no config spec declares: taps on
        earlier stages never fire, so a producer would write wrong context K/V."""
        if (
            get_pp_group().world_size > 1
            and drafter is not None
            and drafter.captures_aux
            and drafter.aux_capture_spec(self.config) is None
        ):
            raise NotImplementedError(
                "pipeline parallel + a drafter tapping target layers without a "
                "config-only aux_capture_spec (EAGLE3): PPAuxRelay cannot relay it"
            )

    def _draft_or_commit(
        self, batch, hidden_states, next_token_ids, num_reject_tokens, anchors
    ):
        """This step's drafts; a context-only producer only commits the target
        step and returns None."""
        if self.drafter.context_kv_only:
            self._commit_target_step(batch, anchors)
            return None
        # Mid-prompt sequences get their anchor corrected inside
        # propose_draft_token_ids, from `batch.next_token_ids`.
        return self.propose_draft_token_ids(
            batch,
            self._draft_input_ids(batch, hidden_states),
            hidden_states,
            next_token_ids,
            num_reject_tokens,
            anchors,
        )

    def _commit_target_step(self, batch: ScheduledBatch, anchors, join: bool = True):
        """Commit the target's tentative step at each request's anchor row and
        return those rows; a producer that skips propose still owes this."""
        # Its context K/V is the draft's state the commit stands behind.
        if join:
            self._join_draft_kv()
        last_token_indices = (
            self.drafter.prepare_inputs(batch.total_seqs_num)
            if anchors is None
            else anchors
        )
        self.attn_metadata_builder.commit_speculative_state(
            get_forward_context().attn_metadata, last_token_indices
        )
        return last_token_indices

    def propose_draft_token_ids(
        self,
        batch: ScheduledBatch,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        # num_reject_tokens: KV rows to release, against the `mtp_k` RESERVATION.
        # anchors: each request's flat row of its last emitted token, from the
        # rejection verdict; None when nothing was verified.
        num_reject_tokens: torch.Tensor,
        anchors: torch.Tensor | None,
        align_only: bool = False,
    ):
        """`align_only` runs the draft purely for its DP collectives.

        Its caller is the all-middle-chunk batch, where every seq is mid-prompt:
        the `batch.next_token_ids` override below replaces `next_token_ids`
        wholesale, so the zeros it passes are never read. The ids are dropped --
        the scheduler is not expecting a draft for a seq that produced no token.
        """
        forward_context = get_forward_context()
        late = getattr(self.drafter, "late_join", None)
        late = late is not None and late(forward_context.context.running_bs)
        if late:
            # ATOM_DSPARK_LATE_JOIN: the drafter joins, right before its pass
            self.drafter.join_context = self._join_draft_kv
        else:
            # The draft pass reads the context K/V `_compute_draft_kv` wrote.
            self._join_draft_kv()

        # A sequence still mid-prompt samples nothing usable, so its anchor is
        # the scheduler's successor token instead. Per SEQUENCE, not per batch:
        # a middle chunk can sit beside one on its final chunk.
        nxt = batch.next_token_ids
        if nxt is not None:
            assert len(nxt) == next_token_ids.shape[0], (
                f"{len(nxt)} scheduler anchors != {next_token_ids.shape[0]} "
                "sampled -- they are matched positionally"
            )
            # -1 marks "sampling supplies it", so keep the sampled value there.
            override = forward_context.context.draft_anchor_overrides
            assert override is not None
            next_token_ids = torch.where(
                override >= 0, override.to(next_token_ids.dtype), next_token_ids
            )

        positions = forward_context.context.positions

        assert isinstance(self.drafter, Drafter)

        last_token_indices = self._commit_target_step(batch, anchors, join=not late)
        if batch.is_mixed:
            self.attn_metadata_builder.publish_draft_state(
                forward_context.attn_metadata
            )

        # the pass rewrites the buffers the previous step's draft ids may
        # still be read from; a forward later, that copy is long done
        self.tokenID_processor.await_draft_ids_copy(torch.cuda.current_stream())
        draft_token = self.drafter.propose(
            target_token_ids=input_ids,
            target_positions=positions,
            target_hidden_states=hidden_states,
            num_reject_tokens=num_reject_tokens,
            next_token_ids=next_token_ids,
            last_token_indices=last_token_indices,
        )
        # PCP runs the drafter on every rank and the ids come out different.
        # Align them before verification consumes them, so all ranks accept the
        # same count.
        if draft_token is not None and get_pcp_world_size() > 1:
            draft_token = get_pcp_group().broadcast(draft_token.contiguous(), src=0)
        if align_only:
            return None
        # DSpark Phase 2: stash this step's scheduler-chosen ell keyed by req_id,
        # so next step's calc_spec_decode_metadata can re-map it onto the (possibly
        # reordered) batch. Keying by req_id (not batch position) is required:
        # continuous batching reorders requests between steps.
        verify_scheduler = getattr(self.drafter, "verify_scheduler", None)
        if verify_scheduler is not None:
            # Matches the confidence rows admitted by DSparkProposer. Prefill
            # rows get full-width drafts until their first decode proposal.
            first = batch.total_seqs_num_prefill if batch.is_mixed else 0
            verify_scheduler.record_ell(batch.req_ids[first : batch.total_seqs_num])
        return self.tokenID_processor.prepare_draft_ids(batch, draft_token)

    def start_capture_profiler(self):
        """Set up the per-bs CUDA graph capture profiler (profiles in place).

        Profiles the capture phase as graphs are captured and writes one trace
        per (batch size, q-bucket), per rank
        (``bs_<bs>_q_<max_q_len>_rank<rank>.json.gz``). Enabled on every rank
        when a torch profiler dir is set and mark-trace is on.
        """
        self._capture_profile_enabled = (
            self.profiler_dir is not None and self.mark_trace
        )
        if self._capture_profile_enabled:
            record_shapes = envs.ATOM_PROFILER_RECORD_SHAPES
            with_stack = envs.ATOM_PROFILER_WITH_STACK
            profile_memory = envs.ATOM_PROFILER_PROFILE_MEMORY
            self._capture_trace_tag = None
            self.capture_traces_dir = os.path.join(self.profiler_dir, "capture_traces")
            os.makedirs(self.capture_traces_dir, exist_ok=True)
            logger.info(
                "%s: Starting CUDA graph capture profiler "
                "(record_shapes=%s, with_stack=%s, profile_memory=%s)...",
                self.label,
                record_shapes,
                with_stack,
                profile_memory,
            )

            def on_trace_ready(prof):
                # The window is named from the tag the capture loop stashes
                # before each prof.step(), not from a step counter: batch sizes
                # are skipped (_skip_token_bucket) and repeated (once per
                # q-bucket), so any index into self.capture_sizes drifts out of sync
                # with what was actually captured.
                #
                # A cleared tag means this is the trailing window that opens
                # after the last step() and closes at __exit__ — it holds only
                # post-loop bookkeeping, so there is nothing worth writing.
                tag = self._capture_trace_tag
                if tag is None:
                    return
                trace_file = os.path.join(
                    self.capture_traces_dir, f"{tag}_rank{self.rank}.json.gz"
                )
                prof.export_chrome_trace(trace_file)
                logger.info(f"Saved capture trace for {tag} to {trace_file}")

            self.capture_profiler = torch_profiler.profile(
                activities=[
                    torch_profiler.ProfilerActivity.CUDA,
                    torch_profiler.ProfilerActivity.CPU,
                ],
                # wait=0: recording from __enter__, and every step() closes one
                # window and immediately opens the next, so each iteration of the
                # capture loop lands in its own file with nothing dropped between
                # them (wait>0 would silently skip alternate batch sizes).
                schedule=torch_profiler.schedule(wait=0, warmup=0, active=1, repeat=0),
                record_shapes=record_shapes,
                with_stack=with_stack,
                profile_memory=profile_memory,
                on_trace_ready=on_trace_ready,
            )
        else:
            self.capture_profiler = nullcontext()

    @torch.inference_mode()
    def _tr_hybrid_active(self) -> bool:
        """True when a decode replays the model's token graph (`TokenGraph`,
        its eager regions running between segments) rather than a manual FULL
        whole-forward graph, which the runner then does not build."""
        if self.enforce_eager:
            return False
        # Driven by --cudagraph-mode (default FULL -> manual capture, unchanged).
        # TR_HYBRID / FULL_AND_TR_HYBRID -> token graphs.
        mode = getattr(self.config.compilation_config, "cudagraph_mode", None)
        return mode is not None and mode.uses_tr_hybrid()

    def _draft_kv_warm_supported(self, tr_hybrid: bool) -> bool:
        """Whether a decode step runs the drafter's target-context KV write
        (`compute_draft_kv`) after its replay -- the runner's own condition in
        `forward`, at whole-forward decode graphs -- so the capture warms it.
        Out of the graph its first call at a row count costs ~0.1-0.3 s (served
        D: every first-seen batch size stalled every DP rank). Not for a drafter
        whose write needs per-step state the capture does not stage
        (`draft_kv_warmable`: the K3.1 window ring's write plan)."""
        drafter = getattr(self, "drafter", None)
        pp_group = get_pp_group()
        return (
            drafter is not None
            and not tr_hybrid
            and getattr(drafter, "_captures_aux", False)
            and not drafter.draft_kv_duplicates_propose
            and getattr(drafter, "draft_kv_warmable", True)
            and not self.tokenID_processor.is_pd_producer
            and not (pp_group.world_size > 1 and not pp_group.is_last_rank)
        )

    def _dspark_capture_q_buckets(self, full_q: int) -> list[int]:
        """DSpark query-length buckets to capture graphs for (paper Phase 2).

        Confidence scheduling replays a SMALLER max_q_len than full_q, so we
        capture one rectangular graph set per bucket. RAGGED and the older
        q-bucket path use independent size sets. Defaults to ``[full_q]`` (the
        Phase-1 single-graph behavior) when confidence scheduling is off.
        """
        if not (hasattr(self, "drafter") and self.drafter.uses_confidence_schedule):
            return [full_q]
        from atom.spec_decode.dspark_scheduler import resolve_q_buckets

        dspark = self.config.dspark
        sizes = dspark.ragged_graph_sizes if dspark.ragged else dspark.q_buckets
        return resolve_q_buckets(sizes, full_q)

    def _token_graph_bytes_per_token(self) -> float:
        """Estimated GPU bytes a recorded token graph retains per token.

        Derived from model geometry (hidden * dtype * layers * live-tensors/layer)
        so it holds for ANY model, not a magic per-token constant. Under DP the
        MoE all_gathers hidden to ~dp_size x local tokens, so each piece retains
        far more per local token than TP (measured DSV4: TP 2.32MB/tok vs DP
        7.7MB/tok, ~3.3x at dp=8). Attention doesn't amplify, so scale by a
        sub-linear dp**0.6 (8**0.6=3.48, just above the measured 3.3).
        """
        hf = self.config.hf_config
        dtype_bytes = torch.finfo(self.config.torch_dtype).bits // 8
        _LIVE_TENSORS_PER_LAYER = 2.8
        per_token = (
            int(hf.hidden_size)
            * dtype_bytes
            * int(hf.num_hidden_layers)
            * _LIVE_TENSORS_PER_LAYER
        )
        dp_size = self.config.parallel_config.data_parallel_size
        if dp_size > 1:
            per_token *= float(dp_size) ** 0.6
        return per_token

    def _skip_token_bucket(self, running_tokens: int) -> bool:
        """Whether to skip recording a token bucket of ``running_tokens`` rows.

        Two guards, both DP-safe (the decision must be identical on every rank,
        else the ranks' capture loops record different buckets and a recorded
        collective couples mismatched running_tokens -> "batch_id_per_q_token
        len < T"):

        1. DP+spec hard cap: big bs*q buckets never run under DP but bloat the
           pool and don't overlap comm, so cap at ATOM_TOKEN_GRAPH_DP_MAX_TOKENS.
        2. Memory guard: skip a bucket whose estimated capture footprint won't
           fit in free GPU memory (adapts to GPU size / config, no hardcoded
           cap). DP amplifies the retained per-token footprint (MoE all_gather
           ~dp_size x tokens); scale the slope by dp**0.6 to match
           _estimate_cudagraph_overhead. Free is min-reduced across the DP and
           PCP groups so all ranks skip the same set.
        """
        dp_size = self.config.parallel_config.data_parallel_size
        if dp_size > 1 and hasattr(self, "drafter"):
            dp_cap = envs.ATOM_TOKEN_GRAPH_DP_MAX_TOKENS
            if running_tokens > dp_cap:
                if self.rank == 0:
                    logger.info(
                        "TR_HYBRID DP-cap skip running_tokens=%d "
                        "(> %d = ATOM_TOKEN_GRAPH_DP_MAX_TOKENS)",
                        running_tokens,
                        dp_cap,
                    )
                return True

        # Memory guard slope: capture footprint grows ~linearly with hidden size.
        # Empirically ~600 bytes/token per hidden-dim (0.004GB/token measured at
        # hidden=7168 -> 0.004*2**30/7168 = 599B, rounded).
        _GUARD_BYTES_PER_TOKEN_PER_DIM = 600
        slope = _GUARD_BYTES_PER_TOKEN_PER_DIM * self.config.hf_config.hidden_size
        if dp_size > 1:
            slope *= float(dp_size) ** 0.6
        free = torch.cuda.mem_get_info()[0]
        for group in (get_dp_group(), get_pcp_group()):
            if group.world_size > 1:
                free = group_min(free, group.cpu_group)
        need = slope * running_tokens * 1.25 + (4 << 30)
        if (free >> 30) < (int(need) >> 30):
            if self.rank == 0:
                logger.info(
                    "TR_HYBRID skip running_tokens=%d: free=%.1fGB < need=%.1fGB",
                    running_tokens,
                    free / 1e9,
                    need / 1e9,
                )
            return True
        return False

    @torch.inference_mode()
    def capture_cudagraph(self):
        # M3 indexer-only CP puts an all-to-all in the captured decode path, and
        # NCCL sets up peer connections on a group's FIRST collective -- doing
        # that inside a capture hangs. warmup_model() does not cover it: its
        # dummy batch is prefill-only, and prefill stays on the TP path with no
        # all-to-all. No-op unless the flag is on.
        from atom.distributed.indexer_cp import warmup_exchange

        full_q_len = self.drafter.mtp_k + 1 if hasattr(self, "drafter") else 1
        warmup_exchange(self.device, self.config.max_num_seqs * full_q_len)
        sp_mega_moe = getattr(self, "sp_mega_moe", None)
        if sp_mega_moe is not None:
            # SP-prefill warmups below run before_step; their timeouts wait
            # for the agreement at the end instead of raising mid-capture.
            sp_mega_moe.begin_warmup()

        tr_hybrid = self._tr_hybrid_active()
        if tr_hybrid:
            logger.info(
                "TR_HYBRID cudagraph: recording a token graph per token bucket; "
                "manual FULL whole-forward capture disabled."
            )
        start_time = time.time()
        # Config owns the declared ladder; the runner only narrows it to what
        # this deployment can actually schedule (see the bound below).
        self.capture_sizes = self.config.capture_sizes
        self.capture_sizes.sort(reverse=True)
        pp_graphs = len(self._fv_ring) > 1
        if pp_graphs:
            # ATOM_PP_CUDAGRAPH: only prefill token graphs, one set per ring
            # slot (`_record_tr_graphs`). A decode request graph would need the
            # same per-slot recording and a static receive buffer; an empty
            # ladder leaves every decode on the eager path (`ForwardMode`).
            logger.info(
                "PP CUDA graphs: recording prefill token graphs for %d "
                "forward_vars slots; decode runs eagerly.",
                len(self._fv_ring),
            )
            self.capture_sizes = []

        # Drop any capture size the scheduler could never produce. `schedule_decode`
        # bounds a decode batch two ways: at most `max_num_seqs` sequences, and at
        # most `max_num_batched_tokens` tokens, charging `mtp_k + 1` tokens per
        # sequence whatever query length the step ends up replaying. So the
        # reachable batch size is the min of the two, and under speculation the
        # token budget is what binds first — mtp_k=3 turns 256 sequences into 1024
        # tokens.
        #
        # Filtering on the token budget is not just about avoiding a graph that is
        # never replayed. The per-token forward buffers (`positions`, `input_ids`,
        # `outputs`) are sized `max_num_batched_tokens`, so capture at a bs past
        # this bound writes out of bounds — it used to surface as a bare
        # `could not broadcast input array from shape (1024,) into shape (512,)`
        # out of `capture_cudagraph`, which reads like a shape bug rather than a
        # config one. Charging `mtp_k + 1` (never a smaller q bucket) also keeps
        # every (bs, max_q_len) pair the loop below visits within the bound, so
        # the runtime lookup of its request bucket cannot miss.
        #
        # Warn rather than raise so a misconfig (default cuda_graph_sizes=[512]
        # vs e.g. max_num_seqs=16) stays recoverable.
        max_seq_bs = self.config.max_num_seqs
        max_tok_bs = self.config.max_num_batched_tokens // full_q_len
        max_bs = max_schedulable_decode_bs(
            max_seq_bs, self.config.max_num_batched_tokens, full_q_len
        )
        if tr_hybrid and sp_is_enabled():
            self.capture_sizes = split_rows_graph_ladder(
                self.capture_sizes, get_sp_world_size(), max_bs
            )
        oversized = [s for s in self.capture_sizes if s > max_bs]
        if oversized:
            self.capture_sizes = [s for s in self.capture_sizes if s <= max_bs]
            logger.warning(
                "cudagraph capture sizes %s exceed the schedulable batch size "
                "min(max_num_seqs=%d, max_num_batched_tokens=%d // (mtp_k+1)=%d "
                "= %d) = %d; dropping. Remaining: %s",
                oversized,
                max_seq_bs,
                self.config.max_num_batched_tokens,
                full_q_len,
                max_tok_bs,
                max_bs,
                self.capture_sizes,
            )
        assert self.capture_sizes or pp_graphs, (
            f"no cudagraph capture sizes left: the scheduler can only reach "
            f"bs <= min(max_num_seqs={max_seq_bs}, "
            f"max_num_batched_tokens={self.config.max_num_batched_tokens} // "
            f"(mtp_k+1)={full_q_len} = {max_tok_bs}) = {max_bs}. Pass "
            f"--cudagraph-capture-sizes, raise --max-num-seqs, or raise "
            f"--max-num-batched-tokens."
        )

        if "kv_indptr" in self.forward_vars:
            self.forward_vars["kv_indptr"].gpu.zero_()
        # Present exactly when the model has an indexer -- the builder makes it
        # under the same answer -- so the buffer's own existence is the test.
        if "sparse_kv_indptr" in self.forward_vars:
            self.forward_vars["sparse_kv_indptr"].gpu.zero_()

        # A decode step's whole forward per request bucket (`ReqGraph`), the
        # forward alone (its head runs after it, `run_lm_head`). Under TBO decode a
        # bucket that splits (`decode_bucket_splits`) is recorded split, its
        # micro-batches cut at the bucket, so a decode the group splits
        # replays it (`ForwardMode.decide`). Token graphs have no such
        # recording: under TR_HYBRID a split decode runs eagerly.
        self.req_graph = ReqGraph()
        self.tbo_decode_graphs = self.config.enable_tbo_decode and not tr_hybrid
        if self.config.enable_tbo_decode and tr_hybrid and self.rank == 0:
            logger.warning(
                "TBO decode has no token graph: under TR_HYBRID a decode step "
                "split into microbatches runs eagerly."
            )
        # start capture profiler
        self.start_capture_profiler()

        @contextmanager
        def pause_gc():
            # No GC during capture: a finalizer's hipModuleUnload aborts it (HIP 900).
            gc.collect()
            gc.disable()
            try:
                yield
            finally:
                gc.enable()
                gc.collect()

        _rsv_before_capture = torch.cuda.memory_reserved()
        _alloc_before_capture = torch.cuda.memory_allocated()

        # Decode steps write the drafter's context KV after the replay: each
        # captured size warms it.
        draft_kv_warm = self._draft_kv_warm_supported(tr_hybrid)

        input_ids = self.forward_vars["input_ids"].gpu
        positions = self.forward_vars["positions"].gpu
        outputs = self.forward_vars["outputs"]

        # Capture one graph per (bs, query-length bucket). Buckets default to
        # [full_q_len] (single-graph, classic per-bs capture); DSpark confidence
        # scheduling expands to the smaller q-buckets a decode step may replay.
        q_buckets = self._dspark_capture_q_buckets(full_q_len)
        if q_buckets != [full_q_len]:
            logger.info("DSpark CUDA-graph query buckets: %s", q_buckets)
        elif hasattr(self, "drafter") and self.drafter.uses_confidence_schedule:
            # resolve_q_buckets always folds full_q in, so a spec naming only
            # full_q (or nothing, or nothing valid) collapses to [full_q] and
            # every step replays at full length. The step still pays the
            # confidence schedule + ragged rebuild, so say so rather than look
            # like it is shrinking anything.
            dspark = self.config.dspark
            spec = dspark.ragged_graph_sizes if dspark.ragged else dspark.q_buckets
            logger.warning(
                "DSpark %s=%r resolves to [%d] (== full verify length), so no "
                "query-length shrink is possible and every decode step replays "
                "at full length. Pass sizes BELOW %d to get any benefit.",
                "ragged_graph_sizes" if dspark.ragged else "q_buckets",
                spec,
                full_q_len,
                full_q_len,
            )

        # The MiniMax-M3 indexer-CP gate: the ladder's sizes of at most
        # `indexer_cp_local_max_bs` requests are recorded again, after the CP
        # set, under the "index_local" phase with the TP-local indexer
        # (`_gate_index_local`). No local pass while the gate is off (min
        # context 0): the passes are today's.
        dcp = self.config.dcp_config
        self._index_local_gate = None
        index_local_sizes = index_local_capture_sizes(
            [] if tr_hybrid else self.capture_sizes,
            dcp.indexer_cp_local_min_ctx,
            dcp.indexer_cp_local_max_bs,
        )
        capture_passes = [(False, q, self.capture_sizes) for q in q_buckets]
        if index_local_sizes:
            capture_passes += [(True, q, index_local_sizes) for q in q_buckets]
        index_local_start = None
        self._graphs_hold_outputs = self._holds_graph_outputs(tr_hybrid)
        if self._graphs_hold_outputs:
            # the last step's may be a graph's that a sleep has released
            self.drafter.take_step_taps(None)
        # a decode graph's taps: held in place, and all (`_record_decode_graph`)
        self._taps_held: list[tuple[int, int]] = []

        self.h2d_owner.begin()
        self.attn_metadata_builder.blank_cache_write_targets()
        self.h2d_owner.finish()

        # Whether this backend's capture builder supports a dynamic (per-bucket)
        build_capture = self.attn_metadata_builder.build_for_cudagraph_capture
        _build_params = inspect.signature(build_capture).parameters
        supports_dynamic_q_len = "max_q_len" in _build_params

        raw_build_capture = build_capture

        def stage_and_build(*args, **kwargs):
            bs = kwargs.get("bs", args[0] if args else None)
            q_len = kwargs.get("max_q_len", full_q_len)
            tokens = bs * q_len
            self.attn_metadata_builder.publish_query_metadata(
                np.full(bs, q_len, dtype=np.int32),
                bs,
                tokens,
                kwargs.get("decode_ubatch_slices"),
            )
            self.forward_vars["positions"].np[:tokens] = (
                np.arange(tokens, dtype=np.int64) % q_len
            )
            return raw_build_capture(*args, **kwargs)

        @wraps(raw_build_capture)
        def build_capture(*args, **kwargs):
            # Preparation is outside actual graph capture, including calls
            # made by the drafter and ragged bucket builder.
            return self._build_capture(stage_and_build, *args, **kwargs)

        with pause_gc(), graph_capture(), self.capture_profiler as prof:
            for index_local, max_q_len, sizes in capture_passes:
                if index_local and index_local_start is None:
                    index_local_start = time.time()
                    # the local passes' metadata (`finish_decode`'s too)
                    self.attn_metadata_builder.index_local = True
                capture_range = tqdm.tqdm(sizes) if self.rank == 0 else sizes
                for bs in capture_range:
                    if self.rank == 0:
                        capture_range.set_description(
                            f"Capturing {bs=}, {max_q_len=}"
                            + (" index_local" if index_local else "")
                        )

                    # The bucket's rows, which every DP rank records alike.
                    running_tokens = bs * max_q_len
                    if tr_hybrid and (
                        running_tokens in TokenGraph.captured_sizes("decode")
                        or self._skip_token_bucket(sp_local_len(running_tokens))
                    ):
                        continue
                    # Names the capture trace this iteration will export. Set
                    # after the skip above so a skipped bs never claims a file;
                    # its handful of Python statements just fold into the next
                    # iteration's window.
                    self._capture_trace_tag = f"bs_{bs}_q_{max_q_len}" + (
                        "_index_local" if index_local else ""
                    )
                    # A bucket that splits is recorded split at the bucket
                    # (`ForwardMode.decode_ubatch_slices`).
                    ubatch_slices = self._bucket_ubatches(bs, max_q_len)
                    capture_kwargs = {
                        "bs": bs,
                        "decode_ubatch_slices": ubatch_slices,
                    }
                    if supports_dynamic_q_len:
                        capture_kwargs["max_q_len"] = max_q_len
                    attn_metadata, context = build_capture(**capture_kwargs)
                    if self.use_mrope:
                        mrope_positions = self._mrope_positions_view(running_tokens)
                        mrope_positions.copy_(
                            positions[:running_tokens].unsqueeze(0).expand(3, -1)
                        )
                        context.positions = mrope_positions
                    self.running_tokens_per_dp_rank.fill(running_tokens)
                    set_forward_context(
                        attn_metadata=attn_metadata,
                        atom_config=self.config,
                        context=context,
                        running_tokens_per_dp_rank=self.running_tokens_per_dp_rank,
                        ubatch_slices=ubatch_slices,
                        in_hipgraph=True,
                    )

                    # Warmup
                    model_positions = (
                        self._mrope_positions_view(running_tokens)
                        if self.use_mrope
                        else positions[:running_tokens]
                    )
                    if self._graphs_hold_outputs:
                        # the forward the recording runs: with the taps kept
                        # (`_record_decode_graph`) not the compiled one
                        with keep_taps(running_tokens):
                            outputs[:running_tokens] = self.model(
                                input_ids[:running_tokens], model_positions
                            )
                    else:
                        forward_into(
                            self.model,
                            outputs[:running_tokens],
                            input_ids[:running_tokens],
                            model_positions,
                        )
                    if self.verify_head is not None:
                        # the head a step runs after this forward, warmed
                        # with it: its kernels compile here, not mid-serving
                        self.verify_head.sample_token_ids(outputs[:running_tokens])
                    if draft_kv_warm:
                        # Outside the recording: the draft KV write's first
                        # use at this row count is paid here, not by the first
                        # served step of this size. The capture's slots are
                        # blank (`blank_cache_write_targets`), so no pass stores
                        # a row.
                        self.drafter.compute_draft_kv(
                            model_positions, outputs[:running_tokens], None
                        )

                    if tr_hybrid:
                        # TR_HYBRID: no manual whole-forward graph. The model's
                        # token graph records this bucket, which any step of
                        # its rows replays, whatever its requests.
                        fc = get_forward_context()
                        fc.tr_graph = "record"
                        self.model(input_ids[:running_tokens], model_positions)
                        fc.tr_graph = None
                        if prof is not None:
                            # Drain before closing the window so this bs's
                            # kernels land in this bs's file. Profiling-only —
                            # the unprofiled TR_HYBRID path stays sync-free.
                            torch.cuda.synchronize()
                            prof.step()
                            self._capture_trace_tag = None
                        continue

                    # Capture
                    with (
                        record_function(f"capture_graph_bs_{bs}")
                        if self.mark_trace
                        else nullcontext()
                    ):
                        # The drafter's aux capture hook runs inside the
                        # forward and writes its own buffers (in-graph).
                        def full_forward(n=running_tokens, pos=model_positions):
                            forward_into(self.model, outputs[:n], input_ids[:n], pos)

                        def held_forward(n=running_tokens, pos=model_positions):
                            return self.model(input_ids[:n], pos)

                        self.h2d_owner.check_sealed()
                        self._record_decode_graph(
                            held_forward if self._graphs_hold_outputs else full_forward,
                            request_bucket(bs, max_q_len),
                            INDEX_LOCAL_PHASE if index_local else None,
                            running_tokens,
                        )
                    torch.cuda.synchronize()
                    # After the sync: the warmup forward's kernels must have
                    # completed before the window closes, or they spill into the
                    # next bs's file.
                    if prof is not None:
                        prof.step()
                        self._capture_trace_tag = None
            if index_local_start is not None:
                self.attn_metadata_builder.index_local = False
                self._index_local_gate = (
                    dcp.indexer_cp_local_min_ctx,
                    dcp.indexer_cp_local_max_bs,
                    envs.ATOM_M3_INDEXER_CP_AGREE_CHECK,
                )
                if self.rank == 0:
                    logger.info(
                        "indexer CP gate: %d index_local decode graphs (bs %s, q "
                        "buckets %s) recorded in %.2f seconds; a decode step of at "
                        "most %d requests whose longest context is below %d tokens "
                        "replays them%s",
                        len(index_local_sizes) * len(q_buckets),
                        index_local_sizes,
                        q_buckets,
                        time.time() - index_local_start,
                        dcp.indexer_cp_local_max_bs,
                        dcp.indexer_cp_local_min_ctx,
                        (
                            " (ATOM_M3_INDEXER_CP_AGREE_CHECK: the TP ranks agree "
                            "on every gated step)"
                            if envs.ATOM_M3_INDEXER_CP_AGREE_CHECK
                            else ""
                        ),
                    )
            # Inside the `with`: graph_capture() arms the custom all-reduce for
            # capture and pause_gc() keeps the collector from aborting one. The
            # drafter gets the capture builder already bound to this backend's
            # signature -- which of them takes a `max_q_len` is the runner's to
            # know, and it is the same probe the loop above ran.
            if hasattr(self, "drafter") and not self.drafter.context_kv_only:

                def end_draft_trace(tag):
                    torch.cuda.synchronize()
                    self._capture_trace_tag = tag
                    prof.step()
                    self._capture_trace_tag = None

                self.drafter.warmup_draft_graphs(
                    (
                        partial(build_capture, max_q_len=full_q_len)
                        if supports_dynamic_q_len
                        else build_capture
                    ),
                    end_draft_trace if prof is not None else None,
                )
            self._record_prefill_graphs()
        self.capture_sizes.sort()
        self.capture_sizes_np = np.asarray(self.capture_sizes, dtype=np.int32)
        if self._taps_held:
            held, taps = map(sum, zip(*self._taps_held))
            logger.info(
                "ATOM_DSPARK_TAPS_BY_REF armed: %d decode graphs keep their hidden "
                "states and %s where the forward writes them",
                len(self._taps_held),
                "every tap" if held == taps else f"{held} of {taps} taps",
            )

        if tr_hybrid and self.rank == 0:
            logger.info(
                "TR_HYBRID recorded token graphs for %d buckets: %s",
                len(TokenGraph.captured_sizes()),
                TokenGraph.captured_sizes(),
            )

        # DSpark Phase 2: calibrate the SPS(B) throughput profile from the just-
        # captured target graphs (each is a B = bs*max_q_len token forward, i.e.
        # exactly one verification step at batch B). Cheap, GPU-only, one-shot.
        self._maybe_calibrate_dspark_sps(
            full_q_len,
            (
                partial(build_capture, max_q_len=full_q_len)
                if supports_dynamic_q_len
                else build_capture
            ),
        )

        # The captures and the calibration ran the model for real; take back
        # what they wrote into the cache before the first request is admitted.
        self.attn_metadata_builder.reset_cache_after_capture()

        if self.config.dcp_config.comm_backend == "mailbox":
            from atom.model_ops.dcp_ops import check_dcp_mailbox_launches

            check_dcp_mailbox_launches()

        # How much GPU memory the CUDA graph capture consumed (pool = reserved
        # delta; the allocated delta is what the graphs pin live).
        _pool_bytes = max(torch.cuda.memory_reserved() - _rsv_before_capture, 0)
        _alloc_bytes = max(torch.cuda.memory_allocated() - _alloc_before_capture, 0)
        if self.rank == 0:
            logger.info(
                "CUDA graph capture memory: %d graphs | pool(reserved)=%.2fGB "
                "allocated=%.2fGB",
                len(self.req_graph.keys()) + len(TokenGraph.captured_sizes()),
                _pool_bytes / (1 << 30),
                _alloc_bytes / (1 << 30),
            )

        sp_mega_moe = getattr(self, "sp_mega_moe", None)
        if sp_mega_moe is not None:
            # Collective, as after warmup_model: capture runs skip before_step.
            sp_mega_moe.after_warmup("CUDA-graph capture warmups")

        # Post-init memory validation
        free_after, total_after = torch.cuda.mem_get_info()
        actual_usage = total_after - free_after
        target_usage = int(total_after * self.config.gpu_memory_utilization)
        usage_ratio = actual_usage / total_after
        logger.info(
            f"Post-init memory: "
            f"actual={actual_usage / (1 << 30):.2f}GB ({usage_ratio:.1%}), "
            f"target={target_usage / (1 << 30):.2f}GB "
            f"({self.config.gpu_memory_utilization:.0%}), "
            f"reserved={torch.cuda.memory_reserved() / (1 << 30):.2f}GB, "
            f"allocated={torch.cuda.memory_allocated() / (1 << 30):.2f}GB"
        )
        if usage_ratio > self.config.gpu_memory_utilization + 0.02:
            logger.warning(
                f"Actual GPU memory usage ({usage_ratio:.1%}) exceeds target "
                f"({self.config.gpu_memory_utilization:.0%}) by "
                f"{(usage_ratio - self.config.gpu_memory_utilization):.1%}. "
                f"Consider reducing gpu_memory_utilization."
            )

        return time.time() - start_time, self.capture_sizes, _pool_bytes

    def _holds_graph_outputs(self, tr_hybrid: bool) -> bool:
        """Whether the decode graphs about to be recorded keep their hidden
        states and the drafter's taps where the forward writes them
        (`_record_decode_graph`): ATOM_DSPARK_TAPS_BY_REF, for a drafter whose
        taps the target's all-reduces write (`Drafter.target_writes_taps`), on
        one PP stage, with request graphs (a token graph's recording is not one
        step's)."""
        if not envs.ATOM_DSPARK_TAPS_BY_REF:
            return False
        if tr_hybrid:
            why = "token graphs record the decode steps"
        elif not getattr(getattr(self, "drafter", None), "target_writes_taps", False):
            why = "no drafter's taps are an all-reduce's output of the target"
        elif get_pp_group().world_size > 1:
            why = "a PP stage's drafter takes taps of other stages"
        elif envs.ATOM_M3_LAST_AR:
            why = "ATOM_M3_LAST_AR has the last all-reduce write the output buffer"
        else:
            return True
        logger.info("ATOM_DSPARK_TAPS_BY_REF declined: %s", why)
        return False

    def _record_prefill_graphs(self) -> None:
        """Record what a prefill replays: the model's token graphs, then the
        layers it runs per request bucket. A disaggregated decode instance
        receives its prompts' KV, never prefills them."""
        if self.config.disagg_is_decode:
            return
        if self.attn_metadata_builder.supports_token_graph:
            self._record_tr_graphs()
        if len(self._fv_ring) > 1:
            # A request graph is one whole recording of slot 0's buffers.
            if self.attn_metadata_builder.prefill_req_graph_sizes:
                logger.warning(
                    "PP CUDA graphs: prefill request graphs are not recorded "
                    "per forward_vars slot; those prefills run eagerly."
                )
        else:
            self._record_prefill_req_graphs()
        # The recording forwards skip the attention, whose kernels compile at their
        # first launch.
        self.attn_metadata_builder.warm_up_prefill_attention()
        reset_forward_context()
        # The recording forwards' eager halves cached activations outside the
        # graphs' pool; nothing holds them now.
        torch.cuda.empty_cache()

    def _record_tr_graphs(self) -> None:
        """Record the model's token graphs (`atom/utils/region_graph.py`) at
        each prefill bucket of `ATOM_TOKEN_GRAPH_SIZES`, on the builder's
        synthetic prompt: one warmup forward, then one recording forward."""
        builder = self.attn_metadata_builder
        limit = self.warmup_max_tokens()
        # Largest first: each module's buckets share one pool and one input
        # buffer, which the first recording sizes (`TokenGraph`).
        sizes = sorted(
            {n for n in envs.ATOM_TOKEN_GRAPH_SIZES if 0 < n <= limit}, reverse=True
        )
        current = self._fv_idx
        for running_tokens in sizes:
            # Every rank records this bucket at once and replays it only
            # together, a decoding rank included (`ForwardMode.
            # _pad_to_token_graph`), so the recording's collectives -- the
            # MoE's DP exchange among them -- are sized for every rank at it.
            self.running_tokens_per_dp_rank.fill(running_tokens)
            # One recording per forward_vars slot: a segment reads the staging
            # buffers of the slot it was recorded on (the step's
            # `scheduled_tokens_gpu` among them), and a PP step replays its
            # own slot's (`ForwardContext.token_graph_variant`). One slot
            # without PP.
            for slot in range(len(self._fv_ring)):
                self._select_forward_vars(slot)
                if slot != current:
                    self.h2d_owner.begin()
                    builder.blank_cache_write_targets()
                    self.h2d_owner.finish()
                # A fresh step for each pass: a replaying forward spends its
                # step's indptrs on the tail (`rows_of`).
                for mode in (None, "record"):
                    self._run_capture_prefill(
                        *self._build_capture(
                            builder.build_for_token_graph_capture, running_tokens
                        ),
                        mode,
                    )
            torch.cuda.synchronize()
        self._select_forward_vars(current)
        if sizes and self.rank == 0:
            logger.info(
                "Token graphs recorded for prefill buckets %s",
                TokenGraph.captured_sizes("prefill"),
            )

    def _record_prefill_req_graphs(self) -> None:
        """Record the layers a prefill's model runs per request bucket
        (`prefill_req_graph_sizes`), on the builder's synthetic prompt of that
        many requests: finishing their prompts, and under DP also finishing
        none -- a rank joining its peers' work. One warmup forward, then one
        recording forward ("record_req"), every rank at once."""
        builder = self.attn_metadata_builder
        sizes = sorted(builder.prefill_req_graph_sizes, reverse=True)
        dp = self.config.parallel_config.data_parallel_size
        variants = (True, False) if dp > 1 else (True,)
        for running_bs in sizes:
            for finishing in variants:
                for mode in (None, "record_req"):
                    attn_metadata, context = self._build_capture(
                        builder.build_for_req_graph_capture, running_bs, finishing
                    )
                    # Every rank records the same synthetic step.
                    self.running_tokens_per_dp_rank.fill(context.scheduled_tokens)
                    self._run_capture_prefill(attn_metadata, context, mode)
            torch.cuda.synchronize()
        if sizes and self.rank == 0:
            logger.info("Prefill request graphs recorded for running_bs %s", sizes)

    def _bucket_ubatches(self, bs: int, max_q_len: int):
        """The decode ubatches a recorded bucket of ``bs`` requests of
        ``max_q_len`` rows is split at (``ForwardMode.decode_ubatch_slices``),
        None where it is not: what its capture recorded, and so what anything
        replaying it stages."""
        if self.tbo_decode_graphs and decode_bucket_splits(bs):
            return cut_decode_ubatches(bs, bs * max_q_len, np.full(bs, max_q_len))
        return None

    def _build_capture(self, build, *args, **kwargs):
        """The synthetic step ``build`` makes for a capture, staged in a
        window of its own; normal forwards never use one."""
        self.h2d_owner.begin()
        try:
            built = build(*args, **kwargs)
            context = built[1]
            # The synthetic step's own counts, not the last real step's: a
            # stale count past these rows would send the MoE sort out of
            # bounds. The draft slot stays 0, as the capture never looks up
            # the drafter.
            batch_info = self.forward_vars["batch_info"]
            batch_info.np[:] = (context.scheduled_bs, context.scheduled_tokens, 0)
            batch_info.copy_to_gpu()
            context.scheduled_tokens_gpu = batch_info.gpu[1:2]
            self.h2d_owner.finish()
        except BaseException:
            self.h2d_owner.fail()
            raise
        return built

    def _run_capture_prefill(self, attn_metadata, context, mode) -> None:
        """One forward over a built capture step, under TR-graph ``mode``. A
        recorded prefill runs exactly the rows it scheduled."""
        set_forward_context(
            attn_metadata=attn_metadata,
            atom_config=self.config,
            context=context,
            running_tokens_per_dp_rank=self.running_tokens_per_dp_rank,
            in_hipgraph=True,
            token_graph_variant=self._fv_idx,
        )
        get_forward_context().tr_graph = mode
        if mode is not None:
            self.h2d_owner.check_sealed()
        kwargs = {}
        pp_group = get_pp_group()
        if pp_group.world_size > 1 and not pp_group.is_first_rank:
            # What the previous stage hands over; the recording reads its own
            # copy (`TokenGraph._input`), which a replay copies the received
            # tensors into.
            kwargs["intermediate_tensors"] = self.model.make_empty_intermediate_tensors(
                context.scheduled_tokens, self.config.torch_dtype, self.device
            )
        self.model(
            self.forward_vars["input_ids"].gpu[: context.scheduled_tokens],
            context.positions,
            **kwargs,
        )

    def _verify_step_lm_head(self, hidden_states: torch.Tensor) -> None:
        """A verification step's head on ``hidden_states``, without a batch
        to judge it by (`run_lm_head`): the verify head's ids where it gives
        them, else the logits."""
        head = self.verify_head
        if head is None or head.sample_token_ids(hidden_states) is None:
            self.compute_logits(hidden_states)

    @torch.inference_mode()
    def _maybe_calibrate_dspark_sps(
        self, max_q_len: int, build_step, n_iters: int = 20
    ) -> None:
        """Profile SPS(B) by timing the captured target graphs, then hand a dense
        cost table to the DSpark drafter (paper §3.2.2, scheduler input).

        Each recorded request bucket ``request_bucket(bs, max_q_len)`` is a forward over
        ``B = bs * max_q_len`` tokens — exactly one verification step at batch B.
        We replay each a few times, take the median step time, and densify the
        (B, steps/sec) samples into ``sps_table[B]``. No-op unless a DSpark
        drafter with confidence scheduling enabled is present.

        ``build_step(bs=)``: the capture's builder of a bucket's synthetic
        step, whose metadata and context each timed step runs under -- the
        graph's as recorded, and the decode context its head reads.
        """
        drafter = getattr(self, "drafter", None)
        if drafter is None or not drafter.is_block_drafter:
            return
        verify_scheduler = getattr(drafter, "verify_scheduler", None)
        if verify_scheduler is None:
            return
        if verify_scheduler.calibration_profile is not None:
            return  # Explicit offline measurements must not be overwritten.
        if self.req_graph is None or not self.req_graph.keys():
            return
        if self.config.dspark.disable_sps_calib:
            logger.info("DSpark SPS calibration disabled; using synthetic stub.")
            return

        from atom.spec_decode.dspark_scheduler import build_sps_table

        # DSpark RAGGED graph: replay-based SPS calibration is UNSAFE here. Each
        # `graph.replay()` runs the FULL decode graph (incl. SWA/KV writes) with
        # synthetic data at real cache slots [0:bs], polluting the KV cache real
        # requests then read. The scheduler only needs a monotone SPS(B) shape,
        # so use a synthetic table instead (matches the proven DISABLE_SPS_CALIB
        # path). Timed ragged calibration is a follow-up (needs a scratch KV pool
        # + buffer save/restore around the replays).
        if self.config.dspark.ragged:
            logger.info(
                "DSpark SPS calibration skipped under RAGGED graph "
                "(replay would pollute KV cache); using synthetic stub."
            )
            return

        token_points: list[int] = []
        sps_points: list[float] = []
        for bs in self.capture_sizes:
            key = request_bucket(bs, max_q_len)
            if not self.req_graph.has(key):
                continue
            replay = partial(self.req_graph.replay, key=key)
            B = bs * max_q_len
            # the rows the recorded forward writes (`capture_cudagraph`)
            hidden = self._graph_outputs(key, None, B)
            # Every row of the recording is real here: time the whole of it,
            # staged as the capture staged it (`batch_info` the real token
            # count routing reads), under the decode context the head reads.
            ubatch_slices = self._bucket_ubatches(bs, max_q_len)
            attn_metadata, context = build_step(
                bs=bs, decode_ubatch_slices=ubatch_slices
            )
            self.running_tokens_per_dp_rank.fill(B)
            set_forward_context(
                attn_metadata=attn_metadata,
                atom_config=self.config,
                context=context,
                running_tokens_per_dp_rank=self.running_tokens_per_dp_rank,
                ubatch_slices=ubatch_slices,
            )
            # A verification step is the forward then its head (`run_lm_head`,
            # outside the graph). Warm step, then timed steps (median for
            # robustness to jitter).
            replay()
            self._verify_step_lm_head(hidden)
            torch.cuda.synchronize()
            times_ms: list[float] = []
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(n_iters):
                start.record()
                replay()
                self._verify_step_lm_head(hidden)
                end.record()
                end.synchronize()
                times_ms.append(start.elapsed_time(end))
            times_ms.sort()
            median_ms = times_ms[len(times_ms) // 2]
            if median_ms <= 0:
                continue
            token_points.append(B)
            sps_points.append(1000.0 / median_ms)  # steps per second
        reset_forward_context()

        if not token_points:
            logger.warning("DSpark SPS calibration found no timeable graphs.")
            return

        max_b = self.config.max_num_seqs * max_q_len
        sps_table = build_sps_table(token_points, sps_points, max_b).to(self.device)
        verify_scheduler.sps_table = sps_table
        logger.info(
            "DSpark SPS calibrated over %d points (B=%d..%d), table size %d.",
            len(token_points),
            token_points[0],
            token_points[-1],
            sps_table.numel(),
        )


class RapidServeModelRunner(ModelRunner):
    """ModelRunner for intra-GPU prefill/decode disaggregation.

    The same class runs in both the prefill and decode processes; behavior that
    differs between them keys off config.disagg_is_decode.
    """

    def __init__(self, rank, config):
        if not config.disagg_is_decode:
            self.forward = self.prefill_forward
        super().__init__(rank, config)
        import hashlib

        # Session ID derived from the disagg IPC address so IPC handoff temp
        # files from different engine runs never collide.
        self._disagg_session_id = hashlib.md5(
            config.disagg_kvcache_ipc_addr.encode()
        ).hexdigest()[:12]

    # ------------------------------------------------------------------
    # Base ModelRunner override points
    # ------------------------------------------------------------------

    def _build_and_load_model(self, config, model_class, device):
        if not config.disagg_is_decode:
            return super()._build_and_load_model(config, model_class, device)
        # Decode imports prefill's weights via CUDA IPC and owns no weight
        # memory. Build on the meta device so construction allocates zero GPU
        # bytes (avoids the transient 2x-weights peak that OOMs at TP=4);
        # import_model_weight_ipc_handles() materializes params from prefill,
        # and RoPE caches are recomputed locally.
        with params_on_meta():
            return build_model(config, model_class, device)

    def _maybe_warmup(self):
        # Decode owns no GPU memory yet (weights/kvcache imported from prefill
        # later), so warmup would run against meta-device tensors — skip it.
        if self.config.disagg_is_decode:
            return
        super()._maybe_warmup()

    def _kv_budget_extra_reserve(self, total_bytes: int) -> int:
        # Two processes share the GPU in disagg mode; reserve extra headroom so
        # NCCL/system allocs (e.g. the 512MB NCCL barrier buffer) don't OOM.
        safety_margin = int(total_bytes * 0.02)
        return 4 * safety_margin

    def get_num_blocks(self) -> dict[str, object]:
        # Decode in disagg mode owns no GPU memory — kvcache is imported from
        # prefill.
        if self.config.disagg_is_decode:
            transfer = self.state_builder.state_transfer()
            if transfer.copies:
                raise RuntimeError(
                    "PAGE-backed state checkpoints do not yet support RapidServe "
                    "prefill/decode disaggregation"
                )
            return {
                "num_kvcache_blocks": 0,
                "state_runtime": StateRuntime(transfer=transfer).to_wire(),
            }
        return super().get_num_blocks()

    def allocate_kv_cache(self, num_kvcache_blocks):
        # Decode in disagg mode: kvcache is imported from prefill, not allocated.
        if self.config.disagg_is_decode:
            logger.info("decode skipping kv cache allocation")
            return True
        return super().allocate_kv_cache(num_kvcache_blocks)

    @_hands_back_dp_vote
    @_profile_runner_stage
    @torch.inference_mode()
    def forward(self, batch: ScheduledBatch) -> ScheduledBatchOutput:
        # Decode runs the model forward and its head on a dynamically selected
        # (optionally CU-masked) stream so they don't contend with prefill on
        # the shared GPU; postprocess (sampling + async CPU copy) stays on the
        # default stream. The stream pool is created by DecodeEngineCore via
        # create_decode_stream_pool().
        stream = self._decode_streams[batch.cu_stream_fraction]
        self._done_event.record()
        stream.wait_event(self._done_event)
        with torch.cuda.stream(stream):
            self._advance_forward_vars()
            self._gate_staging_reuse()
            (
                input_ids,
                temperatures,
                top_ks,
                top_ps,
                all_greedy,
                needs_independent_noise,
            ) = self.prepare_model(batch)
            self._mark_staging_h2d_enqueued()
            hidden_states = self.run_model(input_ids, batch)
            if self.spec_status_deferred:
                self.tokenID_processor.take_deferred_spec_status()
            self._settle_target_pcp_split()
            lm_head_output = self.run_lm_head(batch, hidden_states, all_greedy)
        self._model_fwd_event.record(stream)
        torch.cuda.current_stream().wait_event(self._model_fwd_event)

        # postprocess (sampling + async CPU copy) always runs on default stream.
        fwd_output = self.postprocess(
            batch,
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            lm_head_output,
            hidden_states,
            needs_independent_noise=needs_independent_noise,
        )

        self._record_forward_vars_event()
        reset_forward_context()
        return fwd_output

    # ------------------------------------------------------------------
    # Disagg IPC helpers (TP-aware)
    #
    # With TP>1, AsyncIOProcManager broadcasts each RPC to all ranks but only
    # rank 0's return value reaches the engine (the other ranks' output sockets
    # are wired to None).  For IPC handle exchange we therefore use a per-rank
    # temp-file rendezvous: every rank pickles its local handles to
    #   /tmp/atom_disagg_<tag>_rank<N>.pkl
    # Rank 0 waits until all N files exist, then returns the list of paths to
    # the engine.  On the import side every rank reads its own file (index=self.rank).
    # ------------------------------------------------------------------

    def _disagg_rank_file_path(self, tag: str, rank: int) -> str:
        import tempfile

        return os.path.join(
            tempfile.gettempdir(),
            f"atom_disagg_{self._disagg_session_id}_{tag}_rank{rank}.pkl",
        )

    def _disagg_write_rank_file(self, tag: str, payload) -> str:
        """Pickle *payload* to a session-unique per-rank temp file.

        Uses a session ID derived from the disagg IPC address so that files
        from different engine runs never collide.  No deletion: all ranks
        write concurrently when they receive the broadcast RPC, so rank 0
        must never delete sibling files.
        """
        import pickle

        path = self._disagg_rank_file_path(tag, self.rank)
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        return path

    def _disagg_collect_rank_files(self, tag: str) -> list[str] | None:
        """Rank 0: poll until all world_size rank files exist, return paths.
        Other ranks: return None immediately (rank 0 is the sole publisher).
        """
        import time

        if self.rank != 0:
            return None
        paths = [self._disagg_rank_file_path(tag, r) for r in range(self.tp_world_size)]
        deadline = time.monotonic() + 120  # 2 min timeout
        while time.monotonic() < deadline:
            if all(os.path.exists(p) for p in paths):
                return paths
            time.sleep(0.05)
        raise TimeoutError(
            f"Timed out waiting for disagg rank files for tag={tag!r}: "
            + str([p for p in paths if not os.path.exists(p)])
        )

    def export_model_weight_ipc_handles(self) -> list[str] | None:
        """Export all model parameters as CUDA IPC handles (prefill process only).

        TP-aware: each rank writes its own handles to a temp file.  Rank 0 waits
        for all ranks' files and returns the list of paths; other ranks return None.
        Decode calls import_model_weight_ipc_handles(paths) to replace its own
        weight tensors with zero-copy views into prefill's allocation.
        """
        from atom.model_engine.ipc_utils import export_model_weight_handles

        logger.info(f"ModelRunner rank {self.rank}: export_model_weight_ipc_handles")
        handles = export_model_weight_handles(self.model)
        self._disagg_write_rank_file("weights", handles)
        paths = self._disagg_collect_rank_files("weights")
        if paths is not None:
            logger.info(
                f"ModelRunner rank 0: all {self.tp_world_size} weight files ready"
            )
        return paths  # non-None only for rank 0

    def import_model_weight_ipc_handles(self, paths: list[str]) -> bool:
        """Replace model parameters with views into prefill's GPU allocation.

        TP-aware: each rank reads its own handles file (index=self.rank) and
        deletes it after import.  Returns True as sentinel for wait_out=True.
        """
        import gc
        import pickle

        from atom.model_engine.ipc_utils import import_model_weights

        path = paths[self.rank]
        logger.info(f"ModelRunner rank {self.rank}: reading weight handles from {path}")
        with open(path, "rb") as f:
            handles = pickle.load(f)
        os.remove(path)
        import_model_weights(self.model, handles)
        gc.collect()
        torch.cuda.empty_cache()
        # Surface any tensor prefill didn't export (would crash later in forward).
        leftover = [n for n, p in self.model.named_parameters() if p.is_meta] + [
            n
            for n, b in self.model.named_buffers()
            if isinstance(b, torch.Tensor) and b.is_meta
        ]
        if leftover:
            logger.warning(
                f"ModelRunner rank {self.rank}: {len(leftover)} tensors still on "
                f"meta after IPC import (not materialized): {leftover[:10]}"
            )
        logger.info(
            f"ModelRunner rank {self.rank}: weight IPC import complete — own weights freed"
        )
        return True

    def export_kv_cache_ipc_handle(self) -> list[str] | None:
        """Export self.kv_cache — the whole paged pool — as a CUDA IPC handle.

        TP-aware: each rank writes its handles to a temp file.  Rank 0 waits for
        all ranks and returns the list of paths; other ranks return None.
        """
        from atom.model_engine.ipc_utils import export_kv_cache_handle

        logger.info(f"ModelRunner rank {self.rank}: export_kv_cache_ipc_handle")
        handles = export_kv_cache_handle(self.kv_cache)
        self._disagg_write_rank_file("kvcache", handles)
        paths = self._disagg_collect_rank_files("kvcache")
        if paths is not None:
            logger.info(
                f"ModelRunner rank 0: all {self.tp_world_size} kvcache files ready"
            )
        return paths  # non-None only for rank 0

    def import_kv_cache_ipc_handle(
        self, paths: list[str], num_kvcache_blocks: int
    ) -> bool:
        """Import kvcache from prefill's GPU allocation into this (decode) process.

        TP-aware: each rank reads its own handles file (index=self.rank) and
        deletes it after import.  Also imports kv_scale when present (fp8).
        Returns True as sentinel for wait_out=True.
        """
        import pickle

        from atom.model_engine.ipc_utils import import_kv_cache

        # The count travels with the handle and reaches the builder through
        # `_bind_kv_cache_to_modules` -> `allocate_kv_cache_tensors` below; this
        # side never ran sizing, so there is nothing else it could come from.
        path = paths[self.rank]
        logger.info(
            f"ModelRunner rank {self.rank}: reading kvcache handles from {path}"
        )
        with open(path, "rb") as f:
            meta = pickle.load(f)
        os.remove(path)
        logger.info(f"ModelRunner rank {self.rank}: hipIpcOpenMemHandle for kvcache...")
        self.kv_cache = import_kv_cache(meta)
        logger.info(
            f"ModelRunner rank {self.rank}: kvcache IPC import done, binding..."
        )
        self._bind_kv_cache_to_modules(num_kvcache_blocks)
        logger.info(f"ModelRunner rank {self.rank}: import_kv_cache_ipc_handle done")
        return True

    def _bind_kv_cache_to_modules(self, num_kvcache_blocks: int):
        """Bind an IPC-imported KV pool to every attention module.

        The decode side of a P/D pair gets the pool as a handle, so it never
        reaches `allocate_kv_cache`'s bind loop. What it must not do is bind it
        a *second way*: this used to spell the views out again, with a 4-D V
        where every builder declared 5-D. Nothing could catch that — the two
        agree on every byte and differ only in what a reader branches on. So it
        runs the same loop over the same hook, down to backing the pools.

        The paged pool only. A per-request STATE class is sized by `pool_plan`,
        which is empty here -- the block count arrives with the handle and
        nothing else does -- so `allocate_per_req_cache` cannot run and the
        attributes it publishes do not exist. Refused up front rather than met
        as an `AttributeError` on whichever layer binds first.
        """
        stateful = self._state_pool_names()
        if stateful:
            raise NotImplementedError(
                f"per-request state {stateful} has no entry count on the decode "
                "side of a P/D pair: only the paged pool arrives with the "
                "handle, and this side never ran sizing. Run this model "
                "without disaggregation."
            )
        self._back_paged_pools(num_kvcache_blocks, buf=self.kv_cache)

        kv_cache_data = {
            f"layer_{module.layer_num}": tensor
            for module, tensor in kv_cache_bindings(self)
            if tensor is not None
        }

        from atom.utils.forward_context import set_kv_cache_data

        set_kv_cache_data(kv_cache_data)

    # ------------------------------------------------------------------
    # CU-masked stream pools + prefill forward
    # ------------------------------------------------------------------

    @staticmethod
    def _stream_with_cu_mask(mask_bits: list[int]) -> torch.cuda.ExternalStream:
        """Create a HIP stream restricted to the CUs described by mask_bits.

        mask_bits is a list of uint32 words; bit i of word w represents
        CU (w*32 + i).  Uses hipExtStreamCreateWithCUMask (ROCm only).
        """
        hip = ctypes.CDLL("libamdhip64.so")
        hip.hipExtStreamCreateWithCUMask.restype = ctypes.c_int
        hip.hipExtStreamCreateWithCUMask.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint),
        ]
        raw_stream = ctypes.c_void_p()
        mask_arr = (ctypes.c_uint * len(mask_bits))(*mask_bits)
        ret = hip.hipExtStreamCreateWithCUMask(
            ctypes.byref(raw_stream), len(mask_bits), mask_arr
        )
        assert ret == 0, f"HIP err {ret} creating masked stream"
        return torch.cuda.ExternalStream(raw_stream.value)

    @staticmethod
    def _cu_mask_for_fraction(fraction: float, upper: bool) -> list[int]:
        """Return CU mask bits for the given fraction.

        For upper=False (prefill): CUs [0, split).
        For upper=True  (decode):  CUs [split, total).
        split = round(total * fraction).
        """
        total = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        split = max(1, min(total - 1, round(total * fraction)))
        start = split if upper else 0
        end = total if upper else split
        num_words = (total + 31) // 32
        words = [0] * num_words
        for cu in range(start, end):
            words[cu // 32] |= 1 << (cu % 32)
        side = "decode" if upper else "prefill"
        logger.info(
            f"CU mask ({side}): CUs [{start},{end}) "
            f"(fraction={fraction}, total={total})"
        )
        return words

    # CU fractions for which we pre-create masked streams.
    _CU_POOL_FRACTIONS: ClassVar[list[float]] = [0.5]

    def create_prefill_stream_pool(self) -> bool:
        """Create a pool of CUDA streams for disaggregated prefill.

        Called once by PrefillEngineCore._init_disagg() after IPC import.
        In constrained mode, pre-creates one CU-masked stream per fraction
        in _CU_POOL_FRACTIONS plus a full-CU fallback (None key);
        prefill_forward() selects the stream dynamically each iteration via
        _optimal_cu_fraction().  In unconstrained mode, only the plain
        full-CU stream (None key) is created.
        """
        self._prefill_streams = {}
        if getattr(self.config, "disagg_constrained", False):
            for f in self._CU_POOL_FRACTIONS:
                mask = self._cu_mask_for_fraction(f, upper=False)
                self._prefill_streams[f] = self._stream_with_cu_mask(mask)
        # Full-CU fallback (no mask) — always present, sole entry in unconstrained mode
        self._prefill_streams[None] = torch.cuda.Stream()
        logger.info(
            f"Prefill stream pool created: fractions={list(self._prefill_streams.keys())}"
        )
        return True

    def create_decode_stream_pool(self) -> bool:
        """Create a pool of CUDA streams for disaggregated decode.

        Called once by DecodeEngineCore._init_disagg().  In constrained mode,
        complementary to the prefill pool: for fraction F, decode gets CUs
        [F*total, total).  forward() selects the stream dynamically each
        iteration.  In unconstrained mode, only the plain full-CU stream
        (None key) is created.
        """
        self._decode_streams = {}
        if getattr(self.config, "disagg_constrained", False):
            for f in self._CU_POOL_FRACTIONS:
                mask = self._cu_mask_for_fraction(f, upper=True)
                self._decode_streams[f] = self._stream_with_cu_mask(mask)
        # Full-CU fallback (no mask) — always present, sole entry in unconstrained mode
        self._decode_streams[None] = torch.cuda.Stream()
        self._model_fwd_event = torch.cuda.Event()
        self._done_event = torch.cuda.Event()
        logger.info(
            f"Decode stream pool created: fractions={list(self._decode_streams.keys())}"
        )
        return True

    @torch.inference_mode()
    def prefill_forward(self, batch: ScheduledBatch) -> list[int]:
        """Run a prefill forward pass on a dynamically selected CU-masked stream.

        Writes KV for all prompt tokens, samples the first generated token for
        each sequence, then synchronizes before returning so decode's default
        stream sees all KV writes.  Returns a list of sampled token IDs (one
        per sequence, in batch order) — these are included in PrefillDone so
        the decode process can append them before the first decode step,
        matching the num_tokens state that non-disagg postprocess would produce.
        """
        prefill_streams = getattr(self, "_prefill_streams", None)
        if prefill_streams is not None:
            stream = self._prefill_streams[batch.cu_stream_fraction]
        else:
            stream = torch.cuda.current_stream()
        # A connector that stages on the forward's stream follows it.
        connector = get_kvconnector()
        if connector is not None:
            connector.set_forward_stream(stream)
        with torch.cuda.stream(stream):
            self._advance_forward_vars()
            self._gate_staging_reuse()
            (
                input_ids,
                temperatures,
                top_ks,
                top_ps,
                all_greedy,
                _needs_independent_noise,
            ) = self.prepare_model(batch)
            self._mark_staging_h2d_enqueued()
            logits = self.compute_logits(self.run_model(input_ids, batch))
            # Sample the first generated token from each sequence's last logit.
            # Masked in place with no pre-mask copy, unlike `postprocess`: this
            # path returns token ids only and computes no logprobs, so nothing
            # reads the unmasked row.
            apply_required_channel(self, batch, logits)
            sampled = self.sampler(
                logits,
                temperatures,
                top_ks,
                top_ps,
                all_greedy,
                any_greedy=_any_greedy(batch, all_greedy),
            )
            sampled_cpu = sampled.view(-1).tolist()
            self._record_forward_vars_event()
        # Synchronize so decode's default stream sees all KV writes.
        stream.synchronize()
        self._record_kv_cache_ready(batch)
        reset_forward_context()
        return sampled_cpu
