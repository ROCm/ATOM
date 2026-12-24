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
from typing import Any, NamedTuple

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
from atom.kv_transfer.disaggregation.factory import warn_unsized_state_transfer_slots
from atom.metrics.gpu import GPUForwardMetrics, record_gpu_forward
from atom.model_engine.dynamic_chunking_worker import DynamicChunkingWorker
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.kv_cache_binding import kv_cache_bindings
from atom.model_engine.mixed_budget import max_schedulable_decode_bs
from atom.model_engine.mixed_profile import (
    profile_mixed_memory,
    warmup_mixed_cache,
)
from atom.model_engine.model_setup import (
    build_model,
    construct_drafter,
    get_model,
    init_model_env,
    load_weights,
)
from atom.model_engine.output_transfer import D2HQueue
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    published_page_unit_bytes,
)
from atom.model_engine.run_labels import build_run_label
from atom.model_engine.scheduler import (
    ScheduledBatch,
    ScheduledBatchOutput,
    defers_output,
    is_deferred_pd_producer,
)
from atom.model_engine.sequence import (
    Sequence,
    SequenceStatus,
    SequenceType,
    new_block_table,
)
from atom.model_engine.state_offload import state_tier_capability
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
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
from atom.model_ops.attentions.pool_layout.entry_arena import plan_regions
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    InsufficientPoolBudget,
    Pool,
    PoolPlan,
    SubPoolSpec,
    page_entry_bytes,
    plan_pools,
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
from atom.model_ops.rejection_sampler import RejectionSampler
from atom.model_ops.required_channel import DeviceChannel
from atom.model_ops.sampler import SAMPLER_EPS, sampler_from_config
from atom.model_ops.verify_head import (
    ArgmaxVerifyHead,
    LmHeadOutput,
    VerifyHead,
    argmax_lm_head,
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
from atom.utils.region_graph import (
    ReqGraph,
    TokenGraph,
    release_eager_cache,
    retain_eager_cache,
)
from atom.utils.selector import attn_family, get_attn_backend, has_mla_indexer
from atom.utils.sp_wrapper import SPModelWrapper
from atom.utils.tbo import (
    cut_decode_ubatches,
    cut_prefill_ubatches,
    decode_bucket_splits,
    prefill_tbo_vote,
)
from atom.utils.tbo.ubatch_wrapper import UBatchWrapper
from atom.utils.tbo.ubatching import DPSyncResult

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


def _state_floor_num_seqs(config) -> int:
    """Concurrency one STATE entry class has to be reserved for.

    `plan_pools` multiplies this by `entries_per_req` to get the floor it
    reserves before the PAGE class takes the remainder — it is the STATE
    multiplier and nothing else, since PAGE is sized from what is left.

    Normally that is this process's `max_num_seqs`. It is not under rapidserve:
    prefill sizes the pools for the whole pair (decode owns no KV memory and
    skips sizing), and a state slot is held for a request's whole life — decode
    assigns it, prefill writes it, decode reads it — so one request never needs
    two. The floor therefore has to cover the requests *decode* admits, while
    `--disagg-prefill-max-num-seqs` deliberately makes prefill's own bound
    smaller. Sizing from prefill's would build a pool decode then cannot admit
    into, and the shortfall surfaces across an IPC boundary from the number
    that caused it.
    """
    return config.disagg_decode_max_num_seqs or config.max_num_seqs


# Re-exported under the old private name: this module is where the predicate
# used to live and where callers (and tests) still import it from.
_kv_config_has_producer = kv_config_has_producer


def _draft_lossless(runner):
    """The runner's drafter's armed lossless sampling state, or None."""
    drafter = getattr(runner, "drafter", None)
    return None if drafter is None else drafter.lossless


def _needs_id_sync(
    is_deferred_out: bool, has_drafter: bool, ids_agree: bool = False
) -> bool:
    """Whether sampled ids feed the next forward on device (deferred-out or a
    drafter), so they must agree across a group, and do not already
    (``ids_agree``: every rank of the group holds the same ids). Shared by the
    PCP and TP broadcasts so the two conditions cannot drift."""
    return not ids_agree and (is_deferred_out or has_drafter)


def _greedy_ids_agree(all_greedy: bool, spec_decode_metadata) -> bool:
    """Whether an all-greedy step that sampled its logits already has the same
    ids on every TP rank: each rank holds the logits bit for bit (the head
    all-gathers its vocab shards) and the sampler takes their argmax with a
    fixed tie rule. Not under PCP / SP, whose ranks' logits can differ by a
    near-tie ULP."""
    return (
        bool(all_greedy)
        and spec_decode_metadata is None
        and not (pcp_is_enabled() or sp_is_enabled())
    )


def _tp_ids_need_broadcast(
    *,
    world_size: int,
    is_deferred_out: bool,
    has_drafter: bool,
    served: bool,
    verify_ids_agree: bool,
    all_greedy: bool,
    spec_decode_metadata,
) -> bool:
    """Whether postprocess broadcasts rank 0's sampled ids over the TP group:
    the ids feed the next forward (`_needs_id_sync`) and the ranks do not
    already hold the same ids. They do on an overridden step (``served``: its
    broadcast would also wait for the work it queued after them), on a verify
    head's step that says so (``VerifyHead.ids_agree``: picked over every
    rank's vocab shard alike) and on an all-greedy step (`_greedy_ids_agree`)."""
    ids_agree = (
        served
        or verify_ids_agree
        or _greedy_ids_agree(all_greedy, spec_decode_metadata)
    )
    return world_size > 1 and _needs_id_sync(is_deferred_out, has_drafter, ids_agree)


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

        token_ids = self.recv_async_output(self.token_ids_cpu)
        logprobs = self.recv_logprobs()
        self.send_to_cpu_async(
            sampled_token_ids,
            self.token_ids_cpu,
            sync_event,
            gpu_logprobs=sampled_logprobs,
        )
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
        else:
            # first time, no previous tokens
            token_ids = {}
            logprobs_map = None

        self.prev_batch = batch
        self.prev_token_ids = sampled_token_ids
        self.prev_channel_states = channel_states
        return token_id_dict, logprobs_map

    def owes_prev_output(self) -> bool:
        """Whether `prev_batch`'s deferred ids are still owed to the host."""
        return (
            self.is_deferred_out
            and self.prev_batch is not None
            and bool(self.token_ids_cpu)
        )

    def take_prev_output(self):
        """`prev_batch`'s deferred output, taken now by a step that samples
        nothing of its own (a pure middle chunk, an idle flush): what
        `prepare_sampled_ids` would have returned for it, plus its speculative
        status. None when nothing is owed.

        Waits only for `prev_batch`'s forward. Only the host's copy is taken:
        `prev_batch`, its ids and its drafts stay on the device, so a request
        of it that goes on decoding is carried over by the next decode
        (`get_token_locations`, drafts staged from the GPU) exactly as without
        the take. That step's `prepare_sampled_ids` finds nothing queued for
        `prev_batch` and hands back nothing for it twice. The speculative
        status is only read, not taken: that step still maps it onto the rows
        it carries over (`_map_spec_status`), as it would have.
        """
        if not self.owes_prev_output():
            return None
        prev = self.prev_batch
        token_ids = self.recv_async_output(self.token_ids_cpu).tolist()
        logprobs = self.recv_logprobs()
        if token_ids and isinstance(token_ids[0], list):
            processed = self._batch_process_token_ids(token_ids)
        else:
            processed = [(tid,) for tid in token_ids]
        req_ids = list(prev.req_ids)
        token_id_dict = dict(zip(req_ids, processed))
        logprobs_map = None
        if logprobs is not None:
            logprobs_map = unpack_token_logprobs(
                logprobs, req_ids, token_id_dict, prev.return_logprobs
            )
        # Each output step queued one status / one draft set (with a drafter).
        # The drafts go with the ids; the status stays queued for the next
        # output step, which reads it for the rows it carries over.
        rejected, bonus = self.spec_status_queue.peek() or (None, None)
        draft_token_ids = None
        if self.pre_num_decode_token_per_seq > 1:
            draft_token_ids = self.recv_draft_token_ids()
        n = prev.total_seqs_num
        if rejected is None:
            rejected = np.zeros(n, dtype=np.int32)
            bonus = np.zeros(n, dtype=np.int32)
        self.prev_req_ids = None
        return token_id_dict, logprobs_map, rejected, bonus, draft_token_ids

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
        fill_deferred_decode_ids(
            (
                self.input_ids.gpu[total_tokens_prefill:]
                if total_tokens_prefill
                else self.input_ids.gpu
            ),
            self.runner.forward_vars["cu_seqlens_q"].gpu[: bs + 1],
            self.decode_src.gpu[:bs],
            self.prev_token_ids,
            self.draft_token_ids if self.pre_num_decode_token_per_seq > 1 else None,
            max_tokens_per_seq=int(lens.max()) if bs else 1,
            width=fill_to,
        )

        # Status remapping addresses the whole batch, while the shared gather
        # above addresses only its decode region.
        if total_reqs_prefill:
            locs = TokenLocations(
                locs.deferred_curr + total_reqs_prefill,
                locs.deferred_prev,
                locs.new_curr + total_reqs_prefill,
            )
        return self.input_ids.gpu[:total_tokens], locs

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
    # Last PP stage under the IPC boundary: return before the sampled ids
    # reach the host, once the stage loop asks (`set_pp_async_out`).
    _pp_last_async_out = False
    # A deferred P/D producer with state transfer slots: each final chunk's
    # forward by request (None otherwise), and the side stream its state copy
    # runs on (`_relocate_behind_final_chunks`). Finished requests' entries
    # are dropped one forward after `release_requests` names them
    # (`_final_chunk_released`): a handed-off request's copy is relocated
    # just before that forward, and must still find its event.
    _final_chunk_ready: "dict[int, torch.cuda.Event] | None" = None
    _final_chunk_released: "list[int] | tuple[()]" = ()
    _relocate_stream: "torch.cuda.Stream | None" = None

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
        self.pp_aux_relay = PPAuxRelay.build(self.config, self.model)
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
        self._init_forward_vars_ring()
        self._init_h2d_publication()
        if config.enable_mixed_prefill_decode:
            # Before warmup's memory profile, so the KV budget counts them.
            self.attn_metadata_builder.build_mixed_prefill_banks()
        self.forward_done_event = torch.cuda.Event()
        initialize_eplb_runtime(self)
        # The producer's side of the same dump. Harmless to call on a consumer
        # too: its target is still on meta here, so every parameter falls out
        # at the `is_meta` gate and the post-import call is what speaks.
        self._report_imported_target_weights()
        # Weights as loaded and processed, before warmup or cudagraph capture
        # run any kernel: the reference every later point is compared with.
        # Written by every rank itself, so pipeline stages are covered too.
        self._diag_point("post_load")
        self._maybe_warmup()
        self._diag_point("post_warmup")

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
        self.gpu_forward_metrics = None
        if envs.ATOM_ENABLE_METRICS_DEVICE_TIMER:
            self.gpu_forward_metrics = GPUForwardMetrics(
                lambda: torch.cuda.Event(enable_timing=True),
                dp_rank=config.parallel_config.data_parallel_rank,
                pp_rank=config.parallel_config.pipeline_parallel_rank,
                tp_rank=self.rank,
                engine_role=(
                    ("decode" if config.disagg_is_decode else "prefill")
                    if config.enable_rapidserve
                    else "default"
                ),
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
        """Extra GPU bytes to hold back from the KV cache budget, beyond the
        base overhead. Nothing reserves any today; this is where a reserve
        goes back if one is ever needed again.

        Sharing the GPU with a peer process is NOT a reason to. Rapidserve
        used to hold back 8% of total HBM here -- 23GB on a 288GB card, for a
        stated concern of a 512MB NCCL barrier buffer -- and it was double
        counting: `non_torch` above already measures the peer, because it is
        derived from the device's own free/total. Measured across a baseline
        and a rapidserve run on the same 8xMI355X box, the two terms move
        together and account for each other exactly:

            free       134.61 -> 118.39 GB   (-16.22, decode's footprint)
            non_torch   17.72 ->  33.94 GB   (+16.22, the same bytes)

        The reserve on top of that cost 23GB of KV, nearly half the pool.
        """
        return 0

    def _setup_device_and_distributed(self, rank: int, config: Config):
        self.device = init_model_env(config, rank)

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

    def state_checksum(self, tag: str, write: bool = True) -> dict:
        """Checksum this rank's model and drafter state into ATOM_DIAG_DIR
        (POST /debug/state_checksum, and the startup points); runs between
        steps, reads only. The first call is the reference later ones are
        compared with (`StateWatch`)."""
        from atom.utils.debug_helper.state_checksum import StateWatch

        if not envs.ATOM_DIAG_DIR:
            raise RuntimeError("ATOM_DIAG_DIR is not set")
        watch = getattr(self, "_state_watch", None)
        if watch is None:
            # Pipeline stages repeat the same TP ranks: name the stage too, as
            # the profiler dir does, or stage 1 overwrites stage 0's file.
            name = self.rank_name
            if self.config.pipeline_parallel_size > 1:
                pp_rank = self.config.parallel_config.pipeline_parallel_rank
                name = f"pp{pp_rank}_{name}"
            watch = self._state_watch = StateWatch(
                getattr(self, "model", None),
                getattr(self, "drafter", None),
                name,
                envs.ATOM_DIAG_DIR,
            )
        summary = watch.snapshot(tag, write)
        if write or summary["changed"]:
            log = logger.warning if summary["changed"] else logger.info
            log(f"[{watch.rank_name}] state checksum: {summary}")
        return summary

    def _diag_point(self, tag: str, write: bool = True) -> None:
        """A startup checkpoint of `state_checksum`, when ATOM_DIAG_DIR is
        set; never blocks startup."""
        if not envs.ATOM_DIAG_DIR:
            return
        try:
            self.state_checksum(tag, write)
        except (OSError, RuntimeError) as e:
            logger.warning(f"[{self.rank_name}] {tag} checksum failed: {e}")
        # Before priming, return diagnostic temporaries to the allocator.
        # After priming, flushing would also discard the serving eager cache
        # and subtract it from the measured graph-pool growth.
        release_eager_cache()

    def release_requests(self, constraint_ids, multimodal_ids, attention_ids):
        """Free what finished requests held on this worker, in the one call of
        `EngineCore._release_request_resources`: their token constraints,
        their vision embeddings, the attention builder's per-request state and
        their final-chunk events (`_final_chunk_ready`). The events are
        dropped at the next forward with requests, not here: a handed-off
        request's state copy is relocated just before it
        (`_relocate_behind_final_chunks`). Only requests with an event are
        queued (not, e.g., one rejected at admission)."""
        if constraint_ids:
            self.release_constraints(constraint_ids)
        if multimodal_ids:
            self.release_multimodal_requests(multimodal_ids)
        if attention_ids:
            self.attn_metadata_builder.release_requests(attention_ids)
            ready = self._final_chunk_ready
            if ready:
                self._final_chunk_released.extend(
                    req_id for req_id in attention_ids if req_id in ready
                )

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

    def dummy_execution(self, cu_stream_fraction: float | None = None):
        """A step that keeps an idle rank in its DP group's collectives. It
        schedules nothing: `ForwardMode.decide` gives it the group's phase and
        width, and every row it runs is padding.

        The EMPTY batch is load-bearing, and pairs with a rule main introduced
        alongside it (`forward_context.decide`):

            # A rank with no request has no phase of its own: it runs the group's.
            if not scheduled_bs:
                is_prefill = sync.any_rank_has_prefill

        `scheduled_bs` is `total_seqs_num`, so ONLY a batch with no sequences
        adopts the group's phase. That is what makes an idle rank's dummy run
        PREFILL-shaped beside a peer's real prefill -- which is the whole case
        rapidserve creates, since its busy peer's real work is
        `prefill_forward`. A fabricated one-sequence decode batch (what this
        carried before that rule existed) keeps its own decode phase, so the
        group runs two phases at once and the prefilling rank spins alone in a
        collective its peers left with a different shape.

        `cu_stream_fraction` must be whatever the ranks running REAL work this
        step are using. The dummy exists to match their collective, and a
        CU-masked stream and an unmasked one are not the same place to meet:
        eight prefill ranks entering one MoE all-to-all with five on CUs
        [0,128) and three on [0,256) hung for six minutes.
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
        return self.forward(
            ScheduledBatch(
                seqs={},
                num_scheduled_tokens=[],
                total_tokens_num=0,
                num_spec_step=mtp_k,
                cu_stream_fraction=cu_stream_fraction,
            )
        )

    def _ragged_decode_allowed(self) -> bool:
        """Whether a decode step may size each rank on its OWN batch rather
        than the group's maximum (`ForwardMode.decide`'s ``ragged_decode``).

        Never, on this runner. The saving only exists where decode is reliably
        DP-unified, and here it is not: `unified` is False the moment any peer
        prefills, which under chunked prefill is most steps, and such a step
        already runs each rank's own count through the variable-length gather.
        RapidServe's decode half is the case that pays the padding, and it
        overrides this.
        """
        return False

    def prefill_token_graphs(self) -> bool:
        """Whether the runner recorded any prefill token buckets.

        With separate prefill/decode scheduling, the group prefill delayer
        can make a decode-only rank yield to a peer using one of these buckets.
        """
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

        dummy_batch = ScheduledBatch(
            seqs=seqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_tokens_num=total_tokens_num,
            total_tokens_num_prefill=total_tokens_num,
            total_seqs_num=num_seqs,
            total_seqs_num_prefill=num_seqs,
            is_dummy_run=True,
        )
        self.forward(dummy_batch)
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
            f"{self.label}: warmup_model {time.time() - start_time:.2f} seconds with {num_seqs} reqs {total_tokens_num} tokens"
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

        assert self.enforce_eager, (
            "pipeline_parallel_size > 1 requires eager execution "
            "(--enforce-eager): the forward_vars ring swaps metadata "
            "buffers per microbatch, which is incompatible with CUDAGraph replay."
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
        self._fv_idx = (self._fv_idx + 1) % len(self._fv_ring)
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
        """
        self.h2d_owner.begin()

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
        if (
            uses_paged_state
            and config.enable_rapidserve
            and not self.state_builder.shares_per_req_cache()
        ):
            # Narrowed from "rapidserve at all". A COPY checkpoint's units come
            # out of the paged pool, which the pair already shares, and its
            # source and destination are Active Slots — so what the pair needs
            # is for the slots to be shared too. A backend that says
            # `shares_per_req_cache` has made that true: prefill exports the
            # per-request pool and decode carves the same views over it, so one
            # slot index names one set of bytes on both sides and the
            # coordinator in decode can address a slot prefill filled.
            #
            # What remains unsupported is a COPY backend that does NOT share,
            # where a store would read a slot in the wrong process's memory.
            raise RuntimeError(
                "PAGE-backed state checkpoints do not yet support RapidServe "
                "prefill/decode disaggregation for "
                f"{type(self.state_builder).__name__}, which does not "
                "share its per-request pool (shares_per_req_cache() is False). "
                "A checkpoint is copied out of an Active Slot, so the pair has "
                "to be addressing one."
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
        #
        # Do NOT try to net out memory a peer has IPC-mapped from us. That was
        # tried: under rapidserve the decode process maps ~100GB of prefill's
        # weights while its own allocator holds ~5GB, which looks like double
        # counting. It is not — measured on 8xMI355X, the device reports those
        # pages as used and refuses to allocate past them, so subtracting them
        # hands out a KV budget that does not exist and converts a clean startup
        # error into an OOM inside allocate_kv_cache.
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
                self.pool_plan = plan_pools(specs, total, config.max_num_seqs)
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
        # Bound once and reused by the hints below: they tell the reader which
        # number to reduce, and under rapidserve prefill that is not
        # `config.max_num_seqs` — the floor that overran the budget was built
        # for decode's concurrency, so quoting this process's own bound would
        # send them to a number that is already smaller than the problem.
        state_num_seqs = _state_floor_num_seqs(config)
        try:
            plan = plan_pools(specs, available_for_kv, state_num_seqs)
        except InsufficientPoolBudget as exc:
            # Minimum gpu_memory_utilization that makes the budget just cover the
            # per-request pools. Rounded UP to the next 0.01 so the printed value
            # is actually sufficient, not the exact threshold.
            min_util = (
                non_kv_overhead + extra_reserve + connector_bytes + exc.reserved_bytes
            ) / total
            min_util_hint = math.ceil(min_util * 100) / 100
            gb = 1 << 30
            # The same breakdown the success path logs below. Without it here,
            # the failure path reports only the deficit, and every diagnosis of
            # "why is memory gone" becomes guesswork about which term is large.
            base_msg = (
                f"Per-request cache tensor "
                f"({exc.reserved_bytes / gb:.2f}GB for "
                f"{exc.entries} slots) exceeds available KV budget "
                f"({available_for_kv / gb:.2f}GB) at "
                f"--gpu-memory-utilization {config.gpu_memory_utilization:.2f}."
                f" Budget breakdown: total={total / gb:.2f}GB "
                f"free={free / gb:.2f}GB budget={budget / gb:.2f}GB | "
                f"peak_torch={peak_torch / gb:.2f}GB "
                f"non_torch={non_torch / gb:.2f}GB "
                f"cudagraph={cudagraph_overhead / gb:.2f}GB "
                f"safety={safety_margin / gb:.2f}GB "
                f"extra_reserve={self._kv_budget_extra_reserve(total) / gb:.2f}GB "
                f"=> non_kv_overhead={non_kv_overhead / gb:.2f}GB."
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
                    f"or reduce --max-num-seqs (currently {state_num_seqs})."
                )
            elif min_util_hint <= 1.0:
                fix_msg = (
                    f" Set --gpu-memory-utilization >= {min_util_hint:.2f} "
                    f"(this only zeroes out the deficit; use a higher value for "
                    f"actual KV capacity) or reduce --max-num-seqs "
                    f"(currently {state_num_seqs})."
                )
            else:
                fix_msg = (
                    f" Even --gpu-memory-utilization 1.0 is insufficient "
                    f"(would need {min_util:.2f}); reduce --max-num-seqs "
                    f"(currently {state_num_seqs}) or free GPU memory."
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
        self._bind_state_transfer_slots(config)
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
            # The plan itself, not just the dicts carved off it. Backends
            # read their counts off `model_runner.pool_plan` rather than off
            # whatever `allocate_per_req_cache` was handed -- V4's
            # `num_state_slots` is `pool_plan.entries[STATE_SLOT_CLASS]` -- so a
            # process given only the dicts sizes every class at zero and builds
            # views over nothing.
            "pool_plan": plan,
            "state_transfer_slots": config.state_transfer_slots,
            "state_runtime": state_runtime.to_wire(),
            "keeps_request_state": self._keeps_request_state(),
        }

    def _bind_state_transfer_slots(self, config) -> None:
        """With state transfer slots, each step's staged state copies run
        before its KV dispatch (`_process_kvconnector_output_relocating`). A
        deferred producer also records each final chunk's forward, by request,
        so the copy waits for only that (`_relocate_behind_final_chunks`)."""
        if not config.state_transfer_slots:
            return
        # Main's dispatch otherwise; the RPC resolves the method by name.
        self.process_kvconnector_output = self._process_kvconnector_output_relocating
        if is_deferred_pd_producer(config, getattr(self, "attn_family", None)):
            self._final_chunk_ready = {}
            self._final_chunk_released = []

    def _keeps_request_state(self) -> bool:
        """Whether the engine must name finished requests to this runner
        (`release_requests`): its builder keeps per-request state, or a
        deferred producer keeps their final-chunk events (`_final_chunk_ready`,
        which would otherwise grow for the life of the server)."""
        return (
            self.attn_metadata_builder.keeps_request_state()
            or self._final_chunk_ready is not None
        )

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
        if buf is None:
            # Nothing to carve when every builder allocates its own (V4.1):
            # its arena comes from the same provider later, and asking for
            # zero bytes here would claim the provider's one pool for nothing.
            buf = (
                self._kv_pool_memory().allocate(total, self.device)
                if total
                else torch.zeros(0, dtype=torch.uint8, device=self.device)
            )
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

    def _allocate_per_req_state(self) -> None:
        """Per-request cache allocation (model-agnostic, delegated to the
        builders). For GDN this returns `{"mamba_k_cache": ..., "mamba_v_cache":
        ...}`; for stateless attentions an empty dict (no-op). Values are
        setattr'd on `self` so model layers can access them as
        `model_runner.<name>`. The state owner allocates it; the target always
        gets the call, as a stateless one answers with nothing."""
        builders = [self.attn_metadata_builder]
        if self.state_builder is not self.attn_metadata_builder:
            builders.append(self.state_builder)
        for builder in builders:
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
        if (
            self._kv_pool_memory().shares_blocks
            and not self.state_builder.state_transfer().replays
        ):
            # Another rank's block carries PAGE only; without bounded replay a
            # hit would need a STATE checkpoint it lacks.
            raise NotImplementedError(
                "a pool shared across ranks needs encoder SWA bounded "
                "replay (--enable-encoder-swa-bounded-replay)"
            )
        if pool.numel():
            # A backend that moves blocks itself has to know where a block's
            # bytes are; the PAGE regions are that, in the scheduler's ids.
            self._kv_pool_memory().bind_layout(
                pool,
                transfer_tensors.block_regions if transfer_tensors is not None else (),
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
        actual_kv_bytes = post_alloc - pre_alloc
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
            ragged_decode=self._ragged_decode_allowed(),
        )
        forward_mode = self._cut_ubatches(forward_mode, batch)
        self._count_ragged_step(forward_mode)
        # The step's DP sync, identical on every rank, for readers after the
        # forward (the EPLB forward monitor: its prefill OR and token row).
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
        # rank scheduled; `ov=` marks a rapidserve decode step that overlapped
        # a prefill. See `build_run_label`.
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
            # getattr, not an attribute read: `batch` is None on the dummy
            # paths that pass none, and None is exactly the "nobody stamped
            # this" the label wants there.
            prefill_overlap=getattr(batch, "prefill_overlap", None),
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
                if pp_enabled:
                    self._setup_pp_shared_indexer()

                intermediate_tensors = recv_aux = None
                if pp_enabled and not pp_group.is_first_rank:
                    if self._pp_ipc:
                        # Its aux block (if any) is filled by `_finish_pp_aux`.
                        intermediate_tensors, recv_aux = self._pp_ipc_receiver().recv()
                    else:
                        intermediate_tensors = recv_intermediate_tensors()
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
                    # The relay hands its payload over: no clone needed.
                    self._pp_pending_send = async_send_intermediate_tensors(
                        model_output, owned=(PP_AUX_KEY,)
                    )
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

                self.req_graph.replay(
                    key=request_bucket(
                        running_bs, forward_context.attn_metadata.max_seqlen_q
                    )
                )
                # Drafter aux buffers (if any) refresh on replay: their in-place
                # copy ops were captured into the graph.
                hidden_states = self.forward_vars["outputs"][:running_tokens]

        return hidden_states

    def _bind_verify_head(self) -> None:
        """The verify head (`VerifyHead`): the installed model's own
        (`verify_head`) where it has one, else, for a drafted model whose
        logits are its LM head of the final rows, the picks on that head: the
        mono launch where every TP rank serves it (`atom.mono.lm_head`), ATOM's
        Triton picks (`ArgmaxVerifyHead`) on the steps it does not."""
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
        return LmHeadOutput(None, self.compute_logits(hidden_states))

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
        verified, logits = lm_head_output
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
        # is deterministic on TP ranks' bit-identical inputs.
        if _tp_ids_need_broadcast(
            world_size=get_tp_group().world_size,
            is_deferred_out=self.tokenID_processor.is_deferred_out,
            has_drafter=hasattr(self, "drafter"),
            served=self._served is not None,
            verify_ids_agree=verified is not None and self.verify_head.ids_agree,
            all_greedy=all_greedy,
            spec_decode_metadata=spec_decode_metadata,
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
        if (
            self._pp_last_async_out
            and not need_logprobs
            and constraints is None
            and not hasattr(self, "drafter")
        ):
            return self._defer_pp_last_output(batch, sampled_tokens)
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

        if envs.ATOM_LOG_EMITTED_TOKENS:
            # What this step actually PRODUCED, before anything drafter-shaped.
            # Deliberately above the `hasattr(self, "drafter")` gate below:
            # `[draft]` and `[draft-pass]` both live inside `run_draft_pass`,
            # which only runs when a drafter exists, so a speculation-off run
            # leaves no per-step token trail -- and that run is the baseline a
            # speculative one is compared against.
            #
            # No device sync: `token_id_dict` is what `prepare_sampled_ids`
            # already brought to the host.
            self._emit_log_step = getattr(self, "_emit_log_step", 0) + 1
            for _rid in req_ids_out:
                _t = token_id_dict[_rid]
                logger.info(
                    "[emit] step=%d dp=%s role=%s seq=%s n=%s tokens=%s",
                    self._emit_log_step,
                    self.config.parallel_config.data_parallel_rank,
                    self._draft_role(),
                    _rid,
                    len(_t) if isinstance(_t, list | tuple) else 1,
                    _t,
                )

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
        drafter = getattr(self, "drafter", None)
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

    def set_pp_async_out(self) -> bool:
        """The last stage's engine loop runs: defer sampled ids from now on."""
        self._pp_last_async_out = True
        return True

    def pp_collect_output(self) -> ScheduledBatchOutput:
        """The oldest deferred last-stage output, once its copy has landed."""
        req_ids, cpu, done, errors = self._pp_pending_out.pop(0)
        done.synchronize()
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

    def _record_kv_cache_ready(self, batch: ScheduledBatch) -> None:
        """Publish completed chunk snapshots and the legacy final-ready event."""
        # Before the early return: decodes write the pool too.
        self._kv_pool_memory().writes_issued()
        if self._final_chunk_released and batch.total_seqs_num > 0:
            # Released before this forward, so any copy they staged was
            # relocated ahead of it (`process_kvconnector_output`). Not on a
            # DP dummy (no requests): it can run between the idle flush that
            # finished a request and the step that relocates its copy.
            ready = self._final_chunk_ready
            for req_id in self._final_chunk_released:
                ready.pop(req_id, None)
            self._final_chunk_released.clear()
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
        ready = self._final_chunk_ready
        if ready is not None:
            event = torch.cuda.Event()
            event.record()
            for req_id in req_ids:
                ready[req_id] = event
        callback = getattr(connector, "record_kv_cache_ready", None)
        if callable(callback):
            callback(req_ids)

    def _settle_target_pcp_split(self) -> None:
        """Snapshot the target forward's `pcp_split` before drafting clears it.
        Call right after `run_model`."""
        if getattr(self, "drafter", None) is not None:
            ctx = get_forward_context().context
            ctx.target_pcp_split = bool(ctx.pcp_split) and pcp_is_enabled()

    @_profile_runner_stage
    @torch.inference_mode()
    @with_eplb_forward_monitor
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
        hidden_states = self.run_model(input_ids, batch)
        # The status this step deferred (`prepare_model`), after the launch.
        if self.spec_status_deferred:
            self.tokenID_processor.take_deferred_spec_status()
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
            drafter.compute_draft_kv(
                get_forward_context().context.positions,
                hidden_states,
                batch.next_token_ids,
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
            # Mark this slot's GPU work (attention consumed its metadata) done.
            self._record_forward_vars_event()
            self._record_kv_cache_ready(batch)
            if not pp_non_last and batch.flush_prev:
                # This step samples nothing and a held request's output is
                # owed (`ScheduledBatch.flush_prev`): hand back the previous
                # step's ids now (its forward only), so the hold is not kept
                # waiting behind a run of middle chunks. Without a hold the
                # ids stay on device, as before.
                flushed = self._take_prev_output()
                if flushed is not None:
                    return flushed
            return ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            )

        fwd_output = self.postprocess(
            batch,
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            self.run_lm_head(batch, hidden_states, all_greedy),
            hidden_states,
            needs_independent_noise=needs_independent_noise,
        )

        reset_forward_context()
        self._record_forward_vars_event()
        self._record_kv_cache_ready(batch)
        return fwd_output

    def _take_prev_output(self) -> ScheduledBatchOutput | None:
        """The previous step's deferred output as a step result, or None when
        nothing is owed (`tokenIDProcessor.take_prev_output`)."""
        processor = self.tokenID_processor
        if self._settle_outputs is not None and processor.owes_prev_output():
            # A hand-out like `postprocess`'s: the ids must belong to a step
            # the model still stands behind (a step that timed out raises).
            self._settle_outputs(processor.is_deferred_out)
        taken = processor.take_prev_output()
        if taken is None:
            return None
        token_id_dict, logprobs_map, rejected, bonus, draft_token_ids = taken
        return ScheduledBatchOutput(
            req_ids=list(token_id_dict),
            token_ids=list(token_id_dict.values()),
            draft_token_ids=draft_token_ids,
            is_deferred_out=True,
            num_rejected=rejected,
            num_bonus=bonus,
            logprobs=logprobs_map,
        )

    @torch.inference_mode()
    def flush_deferred_output(self) -> ScheduledBatchOutput:
        """A step that forwards nothing: the previous step's deferred output,
        while a request is held for it (`Scheduler.owes_output`). Local, no
        collective; an empty result when nothing is owed."""
        flushed = self._take_prev_output()
        if flushed is not None:
            return flushed
        return ScheduledBatchOutput(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            is_deferred_out=self.tokenID_processor.is_deferred_out,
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

    @torch.inference_mode()
    def process_kvconnector_output(self, connector_meta_output):
        """Dispatch KV connector metadata to initiate async KV loading. A P/D
        producer with state transfer slots runs the relocating variant below."""
        if connector_meta_output is not None:
            connector = get_kvconnector()
            if connector is not None:
                connector.start_load_kv(connector_meta_output)

    @torch.inference_mode()
    def _process_kvconnector_output_relocating(self, connector_meta_output):
        """`process_kvconnector_output` for a producer with state transfer slots
        (bound at sizing): copy the step's staged state, then dispatch."""
        if connector_meta_output is not None:
            connector = get_kvconnector()
            stages = connector_meta_output.state_stages
            if stages and self._final_chunk_ready is not None:
                self._relocate_behind_final_chunks(connector, stages)
            elif stages:
                # Ahead of the next forward on this stream, which may reuse
                # the live slots these copies read.
                self.state_builder.relocate_state_slots(list(stages.values()))
                connector.note_state_stages(stages)
            connector.start_load_kv(connector_meta_output)

    def _relocate_behind_final_chunks(self, connector, stages) -> None:
        """A deferred producer: the staged requests' state copies on a side
        stream, behind only their final chunk's forward (`_final_chunk_ready`),
        not behind the step already queued on this stream -- in-flight prefill
        would otherwise put one whole step on every handoff. This stream still
        waits for the copies before its next forward, which may reuse the live
        slots read."""
        main = torch.cuda.current_stream()
        side = self._relocate_stream
        if side is None:
            side = self._relocate_stream = torch.cuda.Stream(self.device)
        ready = self._final_chunk_ready
        with torch.cuda.stream(side):
            # Both keyed by seq.id: `stages` by `stage_state_for_send`,
            # `ready` by the final chunk's `batch.req_ids`.
            for seq_id in stages:
                event = ready.pop(seq_id, None)
                if event is None:
                    # No final-chunk record: as before, behind this stream.
                    side.wait_stream(main)
                else:
                    side.wait_event(event)
            self.state_builder.relocate_state_slots(list(stages.values()))
            # Records the copies' landing on the side stream.
            connector.note_state_stages(stages)
        main.wait_stream(side)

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

    def _report_imported_target_weights(self) -> None:
        """Dump the TARGET's weights, so decode's copy can be diffed against
        prefill's.

        The drafter got this check and the target never did -- `[drafter-w]`
        walks `self.drafter.model`, which is loaded from the checkpoint on both
        sides. The target is the one that arrives by IPC: built on meta here
        and filled from the producer's pages. Nothing downstream verifies those
        VALUES. The import warns about tensors left on meta and counts the MoE
        layers it rebuilt, and both of those pass while a materialized-but-wrong
        tensor sails through.

        That matters because a target whose forward differs from the producer's
        rejects drafts that are correct -- the drafts match what the model
        should emit, and this process's logits disagree. It also shows up in
        the aux hidden states the drafter reads, which is a second symptom of
        one cause rather than two faults.

        Same host-side reduction as `Drafter._report_loaded_weights`, for the
        same reason: packed sub-byte MoE weights are reported by dtype and
        shape alone (their upcast is what faulted a GPU once), everything small
        and floating gets a norm, and the copy to CPU keeps any compute kernel
        off a possibly-malformed layout. Diff two ranks with:
            grep '\\[target-w\\]' log | sort -u
        and any line that differs names the tensor.
        """
        from atom.utils import envs as _envs

        if not getattr(_envs, "ATOM_DRAFTER_WEIGHT_CHECK", False):
            return
        safe = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        MAX_ELEMS = 1 << 24
        total = reduced = 0
        try:
            for name, p in self.model.named_parameters():
                if p is None or p.is_meta or p.numel() == 0:
                    continue
                total += 1
                dt = str(p.dtype).replace("torch.", "")
                if p.dtype not in safe or p.numel() > MAX_ELEMS:
                    logger.info(
                        "[target-w] %s dtype=%s shape=%s norm=SKIPPED",
                        name,
                        dt,
                        tuple(p.shape),
                    )
                    continue
                n = p.detach().to("cpu", copy=True).float().norm()
                reduced += 1
                logger.info(
                    "[target-w] %s dtype=%s shape=%s norm=%.6e",
                    name,
                    dt,
                    tuple(p.shape),
                    float(n),
                )
            logger.info(
                "[target-w] rank %s: %d parameters (%d reduced, %d packed/large)",
                self.rank,
                total,
                reduced,
                total - reduced,
            )
        except Exception:
            logger.warning("target weight check failed; skipping", exc_info=True)

    def _draft_role(self) -> str:
        """Which half of a run this process is, for the draft logs.

        Three answers, not two: `single` is a non-disagg engine that both
        drafts and verifies, and it is the BASELINE every rapidserve
        measurement is compared against. Collapsing it into `decode` -- which
        the `[draft-pass]` probe did -- labels a baseline run as a decode rank,
        so a filter on `role=decode` silently mixes the two populations.

        One definition for both log sites: they were written separately and
        disagreed, which is exactly the drift this prevents.
        """
        if getattr(self.config, "disagg_is_decode", False):
            return "decode"
        if getattr(self.config, "enable_rapidserve", False):
            return "prefill"
        return "single"

    def _log_draft_tokens(
        self, batch, next_token_ids, draft_token, num_reject_tokens
    ) -> None:
        """Log one line per request per step: anchor, drafts, previous verdict.

        Each line pairs THIS step's drafts with the verdict on LAST step's --
        `num_reject_tokens` is how many of the previous drafts the target threw
        away, so a row reads as "I proposed these, and of the ones I proposed
        before, this many were wrong". That is the per-position acceptance
        picture, per request, rather than the aggregate.

        Off by default: every field here lives on the device, so printing one
        costs a D2H sync on the step's critical path. `ATOM_LOG_DRAFT_TOKENS_N`
        caps how many requests are printed, because at `max_num_seqs=128` a
        line each is unreadable and slow; the first N are stable across steps
        (batch order follows the scheduler) so the same requests are followed.
        """
        try:
            # 0 (the default) means EVERY request in the batch. Capping was
            # costing exactly the sequences worth following: a request only
            # appears while it sits in the first N rows, so a sequence's log
            # starts mid-stream and its first `rejected_prev` refers to a step
            # that was never printed.
            cap = int(envs.ATOM_LOG_DRAFT_TOKENS_N)
            total = int(batch.total_seqs_num)
            n = total if cap <= 0 else min(cap, total)
            if n <= 0 or draft_token is None:
                return
            # One sync each, not one per row.
            drafts = draft_token[:n].tolist()
            anchors = (
                next_token_ids[:n].tolist()
                if hasattr(next_token_ids, "tolist")
                else list(next_token_ids[:n])
            )
            rejected = (
                num_reject_tokens[:n].tolist()
                if hasattr(num_reject_tokens, "tolist")
                else [None] * n
            )
            req_ids = list(batch.req_ids)[:n]
            self._draft_log_step = getattr(self, "_draft_log_step", 0) + 1
            for i in range(n):
                row = drafts[i] if isinstance(drafts[i], list) else [drafts[i]]
                logger.info(
                    "[draft] step=%d %s dp=%s role=%s seq=%s anchor=%s "
                    "rejected_prev=%s drafts=%s",
                    self._draft_log_step,
                    self.label,
                    # `self.label` is "Model Runner{tp_rank}/{tp_world}", which
                    # under rapidserve is "Model Runner0/1" on EVERY worker:
                    # eight decode processes interleave into one log with
                    # nothing to tell them apart. DP rank is what separates
                    # them, and role separates the prefill half from the decode
                    # half -- without both, two sequences cannot be known to
                    # share a pool, and cross-request reasoning is unfounded.
                    self.config.parallel_config.data_parallel_rank,
                    self._draft_role(),
                    req_ids[i] if i < len(req_ids) else "?",
                    anchors[i] if i < len(anchors) else "?",
                    rejected[i] if i < len(rejected) else "?",
                    row,
                )
        except Exception:
            logger.warning("draft-token logging failed; disabling", exc_info=True)
            envs.ATOM_LOG_DRAFT_TOKENS = False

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

    def _commit_target_step(self, batch: ScheduledBatch, anchors):
        """Commit the target's tentative step at each request's anchor row and
        return those rows; a producer that skips propose still owes this."""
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
        draft_token = self.run_draft_pass(
            batch,
            input_ids,
            hidden_states,
            next_token_ids,
            num_reject_tokens,
            anchors,
            align_only=align_only,
        )
        if align_only:
            return None
        return self.tokenID_processor.prepare_draft_ids(batch, draft_token)

    def run_draft_pass(
        self,
        batch: ScheduledBatch,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        num_reject_tokens: torch.Tensor,
        anchors: torch.Tensor | None,
        align_only: bool = False,
    ) -> torch.Tensor | None:
        """Everything `propose_draft_token_ids` does EXCEPT its return path.

        Split out for the rapidserve prefill process, which needs this batch's
        drafts synchronously to put on the wire and so cannot use
        `prepare_draft_ids`: on a V4 producer `is_deferred_out` is True (V4 is
        `Family.MLA`, so `has_recurrent_state` is False and
        `hands_off_recurrent_state` never fires), which makes that call return
        the PREVIOUS step's ids -- and since `prev_req_ids` is only ever set by
        `prepare_sampled_ids` inside `postprocess`, which prefill never runs, it
        returns an empty array every time.

        That one line is the whole incompatibility. Everything above it is what
        prefill needs, and hand-copying it is what produced a GPU memory fault
        per missing piece: the anchor override (mid-prompt sequences anchoring
        on a sampler output that means nothing), `commit_speculative_state`, the
        `align_only` treatment of a batch with no real anchors. Sharing the body
        is what stops the two drifting again.
        """
        forward_context = get_forward_context()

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

        last_token_indices = self._commit_target_step(batch, anchors)
        if batch.is_mixed:
            self.attn_metadata_builder.publish_draft_state(
                forward_context.attn_metadata
            )

        if envs.ATOM_LOG_DRAFT_TOKENS:
            # Emitted BEFORE the block runs, deliberately: a GPU memory fault
            # inside it kills the process with no Python frame, so a line
            # written after the call would never reach the log. This one names
            # every shape the block is about to index by, which is what tells a
            # fault in it apart from a fault anywhere else.
            _ctx = forward_context.context
            _slot = getattr(forward_context.attn_metadata, "state_slot_out", None)
            # The aux hidden states are the drafter's real input -- DSpark
            # drafts from them, not from `target_hidden_states`.
            #
            # Reported PER QUERY POSITION within one sequence, not as a single
            # norm over the batch, because that is the question the aggregate
            # cannot answer. A spec decode step forwards `mtp_k + 1` positions
            # per sequence: position 0 is the anchor, whose logits produce the
            # token actually emitted, and positions 1..mtp_k are the draft
            # slots, whose logits decide whether each draft is accepted. A
            # fault confined to the draft slots keeps the OUTPUT correct --
            # q=1 decoding and accuracy both stay fine -- while rejecting
            # drafts that are right.
            #
            # Comparing rows inside a single forward is what makes this
            # conclusive: a batch-wide norm differing between prefill and
            # decode can always be waved off as "different content", but
            # row 0 vs rows 1..6 of the SAME forward cannot.
            try:
                _aux = self.drafter.aux_for(hidden_states)
                if _aux is None:
                    _auxn = "none"
                else:
                    _bs = max(1, int(batch.total_seqs_num))
                    _q = max(1, int(batch.total_tokens_num // _bs))
                    _parts = []
                    for _a in _aux:
                        _rows = _a[: min(_q, _a.shape[0])].float()
                        _p0 = float(_rows[0].norm()) if _rows.shape[0] else 0.0
                        _pd = (
                            float(_rows[1:].norm()) / math.sqrt(_rows.shape[0] - 1)
                            if _rows.shape[0] > 1
                            else 0.0
                        )
                        _parts.append(f"{_p0:.3e}/{_pd:.3e}")
                    _auxn = f"q{_q}:" + ",".join(_parts)
            except Exception as _e:  # noqa: BLE001 - a probe must not kill a step
                _auxn = f"err:{type(_e).__name__}"
            # The rolling target-KV window, the drafter's other per-step input
            # and the last one never measured. `compute_draft_kv` writes it
            # after every target forward; the draft block reads it addressed by
            # `state_slot_out`. Reported per stage as (slot rows this batch
            # owns), so an all-zero window on one side shows up directly rather
            # than being inferred. Whole-plane norms are useless here -- the
            # plane is shared by every request -- so this gathers only the rows
            # this batch's slots address.
            try:
                _wn = []
                _slots = None if _slot is None else _slot[: batch.total_seqs_num]
                for _st in self.drafter.model.context_layers:
                    _plane = getattr(getattr(_st, "attn", None), "swa_plane", None)
                    if _plane is None or _slots is None or _slots.numel() == 0:
                        _wn.append("n/a")
                        continue
                    _rows = _plane.index_select(
                        0, _slots.to(torch.long).clamp_(0, _plane.shape[0] - 1)
                    )
                    _wn.append(f"{float(_rows.float().norm()):.3e}")
                _winn = ",".join(_wn)
            except Exception as _e:  # noqa: BLE001
                _winn = f"err:{type(_e).__name__}"
            # What position 0 of this step actually attends over. The
            # emitted token comes from that row, so when it is wrong while
            # q=1 decoding is right, the question is whether the step was
            # handed a context that matches the KV on disk. All of this is
            # read at a CALL SITE, outside the traced region -- the same
            # information gathered from inside a forward hook is what broke
            # Dynamo.
            try:
                _md = forward_context.attn_metadata
                _cl = getattr(_md, "context_lens", None)
                _cq = getattr(_md, "cu_seqlens_q", None)
                _fd = getattr(batch, "is_first_decode_without_local_prefill", None)
                _ids = list(batch.req_ids)[: batch.total_seqs_num]
                _cls = _cl.tolist() if hasattr(_cl, "tolist") else list(_cl or [])
                _fds = list(_fd or [])
                # PAIRED with the request id, not three leading values. A bare
                # `ctx=[1088, 1109, 1148]` cannot be tied to a prompt, so the
                # only test available was "does ctx minus some offset appear
                # anywhere in the set of prompt lengths" -- and with ~170
                # prompts packed into a ~490-wide range that test says almost
                # nothing. With the id attached, ctx is checkable against THAT
                # request's prompt.
                _rows = ";".join(
                    f"{_ids[i] if i < len(_ids) else '?'}"
                    f":ctx{_cls[i] if i < len(_cls) else '?'}"
                    f":f{1 if i < len(_fds) and _fds[i] else 0}"
                    for i in range(min(4, len(_ids)))
                )
                _cuq = (
                    "n/a"
                    if _cq is None
                    else str(
                        _cq[:4].tolist() if hasattr(_cq, "tolist") else list(_cq)[:4]
                    )
                )
                _dp = self.config.parallel_config.data_parallel_rank
            except Exception as _e:  # noqa: BLE001
                _rows = _cuq = f"err:{type(_e).__name__}"
                _dp = -1
            logger.info(
                "[draft-pass] role=%s dummy=%s produces_output=%s align_only=%s "
                "bs=%d running_bs=%s tokens=%d anchors=%d last_idx_max=%s "
                "slot_out=%s aux_norms=%s win_norms=%s dp=%s seqs=%s cuq=%s",
                self._draft_role(),
                batch.is_dummy_run,
                batch.produces_output(),
                align_only,
                batch.total_seqs_num,
                getattr(_ctx, "running_bs", "?"),
                batch.total_tokens_num,
                int(next_token_ids.shape[0]),
                int(last_token_indices.max()) if last_token_indices.numel() else -1,
                tuple(_slot.shape) if _slot is not None else None,
                _auxn,
                _winn,
                _dp,
                _rows,
                _cuq,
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
        if envs.ATOM_LOG_DRAFT_TOKENS:
            self._log_draft_tokens(
                batch, next_token_ids, draft_token, num_reject_tokens
            )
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
        # The RAW drafts, deliberately. `prepare_draft_ids` belongs to the
        # `propose_draft_token_ids` wrapper above, and this function exists so
        # rapidserve's prefill half can run the pass WITHOUT it: on a V4
        # producer that call takes its deferred-output branch and returns the
        # previous step's ids off `prev_req_ids`, which only `prepare_sampled_ids`
        # (inside `postprocess`) ever sets -- and the prefill process never runs
        # postprocess. See `RapidServeModelRunner._prefill_propose_drafts`.
        return draft_token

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
        assert self.capture_sizes, (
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
        # Sleep/wake can leave the previous ladder behind. This empty store
        # cannot replay it; publish the new ladder only after recording.
        self.capture_sizes_np = np.asarray([0], dtype=np.int32)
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

        # Serving KV is already allocated. Prime before capture so request
        # graphs can retain the eager cache without a second warmup afterward.
        # Measure graph growth from this baseline, excluding the primed cache.
        cache_primed = self.warmup_kv_cache()
        _rsv_before_capture = torch.cuda.memory_reserved()
        _alloc_before_capture = torch.cuda.memory_allocated()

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

        with retain_eager_cache(cache_primed):
            with (
                pause_gc(),
                graph_capture(),
                self.capture_profiler as prof,
            ):
                for max_q_len in q_buckets:
                    capture_range = (
                        tqdm.tqdm(self.capture_sizes)
                        if self.rank == 0
                        else self.capture_sizes
                    )
                    for bs in capture_range:
                        if self.rank == 0:
                            capture_range.set_description(
                                f"Capturing {bs=}, {max_q_len=}"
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
                        self._capture_trace_tag = f"bs_{bs}_q_{max_q_len}"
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
                        # The PEERS' entries are the worst case a replay of
                        # this recording can meet, not this bucket's own rows
                        # (`_capture_dp_height`); ours is this bucket either
                        # way, since a rank replays the bucket it recorded.
                        self.running_tokens_per_dp_rank.fill(
                            self._capture_dp_height(running_tokens)
                        )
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
                        model_output = self.model(
                            input_ids[:running_tokens], model_positions
                        )
                        outputs[:running_tokens] = model_output
                        if self.verify_head is not None:
                            # the head a step runs after this forward, warmed
                            # with it: its kernels compile here, not mid-serving
                            self.verify_head.sample_token_ids(outputs[:running_tokens])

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
                                outputs[:n] = self.model(input_ids[:n], pos)

                            self.h2d_owner.check_sealed()
                            self.req_graph.record(
                                full_forward, key=request_bucket(bs, max_q_len)
                            )
                        torch.cuda.synchronize()
                        # After the sync: the warmup forward's kernels must have
                        # completed before the window closes, or they spill into the
                        # next bs's file.
                        if prof is not None:
                            prof.step()
                            self._capture_trace_tag = None
                        # Which capture wrote into the weights, if one did.
                        self._diag_point(
                            f"capture_bs{bs}_q{max_q_len}",
                            write=False,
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
                    self._diag_point("capture_draft", write=False)
                self._record_prefill_graphs()
                self._diag_point("capture_prefill", write=False)
            self.capture_sizes.sort()
            self.capture_sizes_np = np.asarray(self.capture_sizes, dtype=np.int32)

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
            self._diag_point("post_capture")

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

    def warmup_kv_cache(self) -> bool:
        """Prime allocator cache after KV binding; False is a completed no-op.

        Rollout recapture repeats this pass: sleep may release both serving KV
        and its free allocator cache, so the earlier priming cannot be reused.
        """
        return warmup_mixed_cache(self)

    def _record_prefill_graphs(self) -> None:
        """Record what a prefill replays: the model's token graphs, then the
        layers it runs per request bucket. A disaggregated decode instance
        receives its prompts' KV, never prefills them."""
        if self.config.disagg_is_decode:
            return
        if self.attn_metadata_builder.supports_token_graph:
            self._record_tr_graphs()
        self._record_prefill_req_graphs()
        reset_forward_context()
        # The recording forwards' eager halves cached activations outside the
        # graphs' pool; nothing holds them now.
        release_eager_cache()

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
        for running_tokens in sizes:
            # Every rank records this bucket at once and replays it only
            # together, a decoding rank included (`ForwardMode.
            # _pad_to_token_graph`), so the recording's collectives -- the
            # MoE's DP exchange among them -- are sized for every rank at it.
            self.running_tokens_per_dp_rank.fill(running_tokens)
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

    # How many steps actually took the ragged path, against the ones that
    # could have. Reported every this many steps (rank 0 only).
    _RAGGED_REPORT_EVERY = 2000

    def _count_ragged_step(self, forward_mode) -> None:
        """Count what `decide` DID, not what the flag allows.

        The two are not the same and nothing else in the log distinguishes
        them. `[sched]` prints each rank's SCHEDULED count, which is ragged on
        any skewed step whether or not the feature engaged; what ragged decode
        changes is the RUNNING batch, which is never logged. So a run can show
        per-rank decode batches of 4..9 and still have every one of those steps
        padded to the group maximum.

        `ragged_bs` is refused whenever a DP peer prefills, and under
        rapidserve the decode half is NOT pure decode -- measured on this
        deployment, 4251 of its steps are `role=decode kind=prefill`. One
        prefilling rank takes the whole group off the ragged path for that
        step, so the share lost is not that 4.3% but the share of steps where
        ANY of the eight ranks prefills.
        """
        if not self._ragged_decode_allowed() or forward_mode.is_prefill:
            return
        state = getattr(self, "_ragged_counts", None)
        if state is None:
            state = self._ragged_counts = {"ragged": 0, "padded": 0}
        key = "ragged" if forward_mode.running_bs_per_dp_rank is not None else "padded"
        state[key] += 1
        total = state["ragged"] + state["padded"]
        if self.rank == 0 and total % self._RAGGED_REPORT_EVERY == 0:
            logger.info(
                "ragged decode: %d/%d decode steps took the per-rank path "
                "(%.1f%%); %d fell back to the group maximum because a DP "
                "peer was prefilling",
                state["ragged"],
                total,
                100.0 * state["ragged"] / total,
                state["padded"],
            )

    def _capture_dp_height(self, height: int, width: int | None = None) -> int:
        """The per-rank height a CAPTURE should publish.

        Normally the capture's own: every rank records the same bucket, so the
        table it publishes is what a replay of that bucket will meet.

        ``width`` is the pass's rows per request, defaulting to the target's
        `q`. The block draft runs `T` rows a request instead and records its
        own graphs (`Drafter._warmup_draft_graphs`), so it needs the ceiling
        computed in ITS rows -- the ladder is shared, the width is not.

        Under ATOM_DP_RAGGED_DECODE it must be the WORST case instead. The
        buffers a recording allocates -- moe_sorting's sorted ids above all --
        are sized from `sum(running_tokens_across_dp)` at CAPTURE, and capture
        runs at warmup where every rank is uniform. Replay a bucket recorded
        that way on a step where this rank holds bs=2 while peers hold bs=4..9
        and the dispatch delivers far more rows than the recording reserved:
        `expert_num_tokens` then drives the sort past buffers baked at capture
        (MEMORY_VIOLATION in `aiter::opus_moe_sorting_entry`, measured at
        ~260-330 steps). Publishing the widest rung here makes every recording
        reserve for any peer configuration a replay can present.

        Off `capture_sizes_np`, which is the point: `capture_cudagraph` parks
        that at `[0]` for the whole recording pass, so a ladder read from it
        here is empty exactly while the recordings that need the ceiling are
        being made, and the method quietly returns the bucket's own height.
        `self.capture_sizes` is the live ladder throughout -- sorted
        descending during the pass and ascending after it, hence `max()`
        rather than an end.
        """
        if not self._ragged_decode_allowed():
            return height
        sizes = getattr(self, "capture_sizes", None)
        if not sizes:
            return height
        if width is None:
            width = (
                int(getattr(self.config.speculative_config, "num_spec_tokens", 0)) + 1
            )
        return max(int(height), int(max(sizes)) * max(1, int(width)))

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
        )
        get_forward_context().tr_graph = mode
        if mode is not None:
            self.h2d_owner.check_sealed()
        self.model(
            self.forward_vars["input_ids"].gpu[: context.scheduled_tokens],
            context.positions,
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
            hidden = self.forward_vars["outputs"][:B]
            # Every row of the recording is real here: time the whole of it,
            # staged as the capture staged it (`batch_info` the real token
            # count routing reads), under the decode context the head reads.
            ubatch_slices = self._bucket_ubatches(bs, max_q_len)
            attn_metadata, context = build_step(
                bs=bs, decode_ubatch_slices=ubatch_slices
            )
            self.running_tokens_per_dp_rank.fill(self._capture_dp_height(B))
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


# NOT WIRED UP -- kept as the specification for a port, not as live code.
#
# These are the plain-int dimensions KV binding depends on that the decode
# process cannot derive for itself, because it skips get_num_blocks() (it owns
# no KV memory). The branch shipped them alongside the tensors through a
# name-keyed IPC payload; #1771 replaced that with a single contiguous paged
# pool, and `num_swa_blocks` / `max_per_req_cache_slots` no longer exist as
# runner attributes at all -- their successor is `pool_plan.entries`, which the
# decode side of a P/D pair is not sent. `_bind_kv_cache_to_modules` refuses
# stateful models outright rather than binding against dims it does not have.
#
# Whatever re-enables per-request state under rapidserve has to ship the
# equivalent of this list, so the reasoning below is worth keeping:
#
# num_kv_heads is here because _prepare_kv_dims computes it as
# `num_key_value_heads // self.world_size` (model_runner.py:1889-1894). The two
# processes run the same shape today, but if their world sizes ever diverge the
# consumer would bind views of the wrong size over the producer's allocation.
# MLA/V4 never reads it (the KV latent is head-independent, so its shapes carry
# no head term), but the MHA backends size their KV with it
# (aiter_attention.py:676,685 / triton_mha.py:125,132) — the producer's value is
# the only correct one for any backend that does.
_KV_DIM_ATTRS = ("num_swa_blocks", "max_per_req_cache_slots", "num_kv_heads")


class RapidServeModelRunner(ModelRunner):
    """ModelRunner for intra-GPU prefill/decode disaggregation.

    The same class runs in both the prefill and decode processes; behavior that
    differs between them keys off config.disagg_is_decode.
    """

    def __init__(self, rank, config):
        # Two MoRI EP groups share each GPU here -- the pair's prefill rank and
        # its decode rank -- so each may size its all-to-all grid for only half
        # the device. MoRI's IntraNode dispatch/combine spin on a grid-wide
        # barrier that completes only once every block is co-resident, and two
        # grids each sized for the whole GPU cannot both be resident: they
        # deadlock in EpDispatchIntraNodeKernel / EpCombineIntraNodeKernel the
        # moment both halves are in MoRI at once. See ATOM_MORI_DEVICE_GROUPS
        # and MoriPrepareAndFinalize._get_dispatch_config.
        #
        # Set HERE, in the worker, rather than on Config: a spawned process
        # inherits the environment it was exec'd with, so a parent that sets
        # this after the engine cores are spawned never reaches them. It must
        # also precede super().__init__, which loads the model and builds the
        # MoRI handles. setdefault, so an explicit value still wins for A/B.
        os.environ.setdefault("ATOM_MORI_DEVICE_GROUPS", "2")
        # Logged, not just set: it is applied by putenv inside this worker, so
        # /proc/<pid>/environ (an exec-time snapshot) never shows it and the
        # log is the only way to confirm the split is in force.
        logger.info(
            "RapidServe: ATOM_MORI_DEVICE_GROUPS=%s (MoRI all-to-all grid "
            "shares each GPU with the pair's other EP group)",
            os.environ["ATOM_MORI_DEVICE_GROUPS"],
        )
        if not config.disagg_is_decode:
            self.forward = self.prefill_forward
        super().__init__(rank, config)
        import hashlib

        # Session ID derived from the disagg IPC address so IPC handoff temp
        # files from different engine runs never collide. Must use the ONE
        # address every process shares — the per-decode-rank channels differ by
        # rank, and prefill and decode have to derive the same session id or
        # they name different files.
        self._disagg_session_id = hashlib.md5(
            "|".join(config.disagg_d2p_addrs).encode()
        ).hexdigest()[:12]

    @property
    def _disagg_gpu_index(self) -> int:
        """Which physical GPU this worker is on — the IPC pairing key.

        A CUDA IPC handle is only openable on the device that produced it, so
        prefill and decode must agree on this exactly. Both sides derive it the
        same way `_setup_device_and_distributed` derives the device itself
        (`model_runner.py:970-983`), via the shared pure helper in disagg_types:

          - symmetric rapidserve: one process at TP=N, `data_parallel_rank_local`
            is 0 and `rank` (0..N-1) is the GPU;
          - paired rapidserve: N processes at TP=1, `rank` is always 0 and
            `data_parallel_rank_local` is the GPU.

        Deriving it from the config rather than reading `self.device.index`
        keeps `_assert_disagg_pairing` an independent cross-check.
        """
        from atom.model_engine.disagg_types import disagg_pair_rank

        pc = self.config.parallel_config
        return disagg_pair_rank(
            getattr(pc, "data_parallel_rank_local", 0) or 0,
            self.rank,
            self.config.tensor_parallel_size
            * self.config.prefill_context_parallel_size,
        )

    @property
    def _disagg_paths_index(self) -> int:
        """Index into the handle-file list published by the PAIRED prefill.

        NOT the GPU index. The list has one entry per worker of the prefill
        process this one is paired with, so the right index is this worker's
        position within that process:

          - symmetric: prefill has N workers, decode worker r pairs with prefill
            worker r -> r;
          - paired: prefill has ONE worker, so -> 0, which `self.rank` already is.

        The two coincide whenever prefill is a single process, which is why they
        were one property until prefill itself became data-parallel.
        """
        return self.rank

    def _assert_disagg_pairing(self) -> None:
        """The producer and consumer of an IPC handle must be on the SAME GPU.

        CUDA IPC handles are per-device, so the pairing invariant is
        `device.index == _disagg_gpu_index` on both sides. It is easy to break
        from far away — a decode process gets its GPU from
        `data_parallel_rank_local` (model_runner.py:985-1003), so forgetting to
        set that silently lands every rank on cuda:0 and the failure surfaces
        much later as "storage on different device". Check it where the meaning
        is local instead.

        Checked in BOTH topologies. It was once gated to one of them, which is
        how a decode worker indexing the handle files wrongly got past this
        point and died deep inside the import instead.

        Assumes prefill TP rank p sits on cuda:p, i.e. rapidserve owns GPUs
        starting at 0. DisaggCoreManager builds both configs that way (it
        overwrites decode's data_parallel_rank_local outright), so an engine
        pinned to a non-zero GPU base via ATOM_DP_RANK_LOCAL is out of scope
        for rapidserve rather than a false positive here.
        """
        want = self._disagg_gpu_index
        got = self.device.index
        if got != want:
            role = "decode" if self.config.disagg_is_decode else "prefill"
            raise RuntimeError(
                f"rapidserve {role} pairing broken: this worker is on "
                f"cuda:{got} but its config puts it on cuda:{want}, which is "
                f"the GPU it must share with its paired process. CUDA IPC "
                f"handles are per-device, so the import would fail or alias "
                f"the wrong GPU's memory. Check "
                f"parallel_config.data_parallel_rank_local for this process."
            )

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

    def dummy_execution(self, cu_stream_fraction: float | None = None):
        """The DP-sync dummy, which is NOT the same batch on the two halves.

        Decode keeps the base empty batch: its group is unified (every rank
        decoding), `ForwardMode.decide` hands the dummy the group's phase and
        width, and that is the form graph capture is built around.

        Prefill needs rows. Its busy peer is running a real prefill, so the
        step is RAGGED (`unified` is False once any rank prefills), and on a
        ragged step `ForwardMode._running_tokens` gives a rank its OWN count:

            return scheduled_tokens or int(running_tokens_per_dp_rank.min())

        An empty batch has `scheduled_tokens == 0` and every idle peer reports
        0, so the table's minimum is 0 too: the dummy would run ZERO rows,
        never enter the MoE collective, and leave the prefilling rank spinning
        in it alone (measured: GPU 100% on the forwarding rank, 0% on every
        peer, its worker parked in `_prefill_propose_drafts`). A fabricated
        `mtp_k + 1` row batch reports a real count and meets it.

        Safe to fabricate here precisely because `PrefillEngineCore.__init__`
        forces `enforce_eager = True`: the prefill half never replays a
        captured graph, which is the one thing this batch shape is not
        compatible with.

        `cu_stream_fraction` must be whatever the ranks running REAL work this
        step are using -- a CU-masked stream and an unmasked one are not the
        same place to meet.
        """
        if self.config.disagg_is_decode:
            return super().dummy_execution(cu_stream_fraction)

        mtp_k = (
            self.drafter.mtp_k
            if hasattr(self, "drafter") and not self.tokenID_processor.is_pd_producer
            else 0
        )
        # PREFILL-shaped, which is the half's whole point: this rank's peers in
        # the EP group are running real prefill chunks, so the dummy that
        # stands in for one should be the same phase as the step it joins.
        #
        # `has_prefill` (hence `ForwardMode.is_prefill`) keys off
        # `seq.type == SequenceType.PREFILL`, so the type below is what carries
        # the phase; the rows keep `_running_tokens` off its
        # `running_tokens_per_dp_rank.min()` fallback, per the docstring.
        #
        # It also keeps this rank's MoRI launch geometry equal to its peers':
        # `_get_dispatch_config` reads the phase, and a decode-shaped dummy of
        # `mtp_k + 1` rows would take the <=_DECODE_SMALL_TOKENS branch and
        # launch at warp_per_block=8 against their 16. That agreement is worth
        # having on its own, but note what it is NOT: it was first written to
        # explain the rapidserve+MoRI watchdog hang, and it does not. That hang
        # was two EP groups per GPU each sizing their all-to-all grid for the
        # whole device, so the grid-wide barrier could never get every block
        # co-resident; it is fixed by ATOM_MORI_DEVICE_GROUPS. Making this
        # dummy prefill-shaped moved the freeze but never cured it.
        num_tokens = mtp_k + 1
        seq = Sequence([0] * num_tokens, block_size=self.block_size, id=-1)
        seq.status = SequenceStatus.RUNNING
        seq.type = SequenceType.PREFILL
        seq.block_table = new_block_table([0])
        return self.forward(
            ScheduledBatch(
                seqs={seq.id: seq},
                num_scheduled_tokens=np.array([num_tokens], dtype=np.int32),
                total_tokens_num=num_tokens,
                total_tokens_num_prefill=num_tokens,
                total_seqs_num=1,
                total_seqs_num_prefill=1,
                is_dummy_run=True,
                num_spec_step=mtp_k,
                cu_stream_fraction=cu_stream_fraction,
            )
        )

    def _maybe_warmup(self):
        # Decode owns no GPU memory yet (weights/kvcache imported from prefill
        # later), so warmup would run against meta-device tensors — skip it.
        if self.config.disagg_is_decode:
            return
        super()._maybe_warmup()

    def get_num_blocks(self) -> dict[str, object]:
        # Decode in disagg mode owns no GPU memory — kvcache is imported from
        # prefill.
        if self.config.disagg_is_decode:
            transfer = self.state_builder.state_transfer()
            builder = self.state_builder
            if transfer.copies and not builder.shares_per_req_cache():
                raise RuntimeError(
                    "PAGE-backed state checkpoints do not yet support RapidServe "
                    "prefill/decode disaggregation for "
                    f"{type(self.attn_metadata_builder).__name__}, which does "
                    "not share its per-request pool. See the matching check in "
                    "ModelRunner.get_num_blocks."
                )
            # `state_runtime` here carries the transfer kind and nothing else:
            # this side never sized a pool, so it cannot build the checkpoint
            # spec that a COPY transfer requires. Prefill's complete one arrives
            # with the kvcache bundle and replaces this
            # (DecodeEngineCore.__init__), which is why a bare `StateTransfer`
            # is enough to return.
            return {
                "num_kvcache_blocks": 0,
                "state_runtime": StateRuntime(
                    transfer=StateTransfer.none() if transfer.copies else transfer
                ).to_wire(),
            }
        return super().get_num_blocks()

    def allocate_kv_cache(self, num_kvcache_blocks):
        # Decode in disagg mode: kvcache is imported from prefill, not allocated.
        if self.config.disagg_is_decode:
            logger.info("decode skipping kv cache allocation")
            return True
        return super().allocate_kv_cache(num_kvcache_blocks)

    @_profile_runner_stage
    @torch.inference_mode()
    def forward(self, batch: ScheduledBatch) -> ScheduledBatchOutput:
        # Decode runs the model forward and its head on a dynamically selected
        # (optionally CU-masked) stream so they don't contend with prefill on
        # the shared GPU; postprocess (sampling + async CPU copy) stays on the
        # default stream. The stream pool is created by DecodeEngineCore via
        # create_decode_stream_pool().
        stream = self._cu_stream(
            self._decode_streams, batch.cu_stream_fraction, "decode"
        )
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
            # Absorb THIS step's tokens into the drafter's rolling window.
            #
            # `ModelRunner.forward` does this after every target forward and
            # this override did not, so under rapidserve the window was written
            # only by prefill, for the prompt -- nothing decode generated ever
            # reached it. The drafter kept drafting from a context frozen at the
            # handoff while generation moved away from it, which is the decay
            # the acceptance curve shows: 3.53 rejected at the first decode
            # step, then 5.07, 5.47, 5.63, 5.8.
            #
            # It is also why probing the window found it healthy: the prompt
            # rows ARE there, and `compute_draft_kv`'s own contract covers the
            # rest -- "the read side gathers by absolute position without
            # checking what was written, so anything left unwritten shows the
            # slot's previous occupant".
            #
            # Inside the stream block on purpose: it reads `hidden_states` and
            # writes KV, so it belongs with the forward that produced them
            # rather than after the event handshake below.
            #
            # Guards are narrower than the base path's, for the reasons
            # `_prefill_compute_draft_kv` already gives: no PP stage split
            # reaches here, and there is no DP draft-ALIGNMENT pass, since a
            # decode batch always produces output. A dummy run stays excluded --
            # it carries no real request and its rows would overwrite the window
            # of whatever live sequence occupies those slots.
            _drafter = getattr(self, "drafter", None)
            if _drafter is not None and not batch.is_dummy_run:
                _drafter.compute_draft_kv(
                    get_forward_context().context.positions,
                    hidden_states,
                    batch.next_token_ids,
                )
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
    # the engine.  On the import side every worker reads the file written by the
    # prefill rank on ITS GPU (index=_disagg_paths_index).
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

        path = self._disagg_rank_file_path(tag, self._disagg_gpu_index)
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        return path

    def _disagg_collect_rank_files(self, tag: str) -> list[str] | None:
        """Rank 0: poll until this process's worker files exist, return paths.
        Other ranks: return None immediately (rank 0 is the sole publisher).

        The files are keyed by GPU, not by worker rank, so that N data-parallel
        prefill processes — every one of them rank 0 — cannot collide on a
        single name. This process's workers occupy a contiguous GPU run starting
        at its own base, and the returned list is ordered by worker rank so the
        paired consumer can index it with `_disagg_paths_index`.
        """
        import time

        if self.rank != 0:
            return None
        # Keyed by GPU index, matching what `_disagg_write_rank_file` wrote.
        # `paths[r]` is therefore the file from the worker on GPU base + r, not
        # from TP rank r -- the two coincide only in the symmetric case.
        base = self._disagg_gpu_index - self.rank
        paths = [
            self._disagg_rank_file_path(tag, base + r) for r in range(self.world_size)
        ]
        deadline = time.monotonic() + 120  # 2 min timeout
        while time.monotonic() < deadline:
            if all(os.path.exists(p) for p in paths):
                return paths
            time.sleep(0.05)
        raise TimeoutError(
            f"Timed out waiting for disagg rank files for tag={tag!r}: "
            + str([p for p in paths if not os.path.exists(p)])
        )

    @staticmethod
    def _ipc_weight_root(module):
        """The module whose `named_parameters()` keys both halves agree on.

        `torch.compile` wraps a model in an `OptimizedModule` that prefixes
        every parameter name with `_orig_mod.`, and the two halves do not
        necessarily wrap alike: prefill forces `enforce_eager`, so a
        compilation level that wraps on one side can leave the other bare.
        Keys that disagree match NOTHING, and the import is silent about it --
        it walks the handles and looks each name up, so an empty intersection
        aliases no tensor and raises nothing. Export and import both come
        through here, so the key space is the uncompiled module either way.
        """
        return getattr(module, "_orig_mod", module)

    def _ipc_drafter_root(self):
        """The drafter module to share, or None if this engine has no drafter.

        One accessor for both halves, so the export and the import cannot
        disagree about what "the drafter" is -- `self.drafter.model` is
        reassigned by `torch.compile` at level 1, and `_ipc_weight_root`
        unwraps that.
        """
        drafter = getattr(self, "drafter", None)
        model = getattr(drafter, "model", None)
        return None if model is None else self._ipc_weight_root(model)

    def export_model_weight_ipc_handles(self) -> list[str] | None:
        """Export all model parameters as CUDA IPC handles (prefill process only).

        TP-aware: each rank writes its own handles to a temp file.  Rank 0 waits
        for all ranks' files and returns the list of paths; other ranks return None.
        Decode calls import_model_weight_ipc_handles(paths) to replace its own
        weight tensors with zero-copy views into prefill's allocation.
        """
        from atom.model_engine.ipc_utils import export_model_weight_handles

        logger.info(f"ModelRunner rank {self.rank}: export_model_weight_ipc_handles")
        # Held for the life of the process: decode's parameters are IPC views
        # into these allocations, so anything the export materialised (a
        # `.contiguous()` copy of a non-contiguous tensor) must not be collected
        # here or the consumer reads freed memory.
        self._disagg_export_retain = []
        payload = {
            "target": export_model_weight_handles(
                self._ipc_weight_root(self.model), retain=self._disagg_export_retain
            )
        }
        # The drafter travels too, under its own key. Two modules cannot share
        # one dict: both name their tensors `model.layers.N...`, so merging
        # them would have the target's handles silently overwrite the draft's.
        #
        # PARAMETERS ONLY. A drafter owns mutable scratch as well as weights --
        # some DSpark flavours register a private rolling target-KV window per
        # layer -- and aliasing that would have both processes writing one
        # buffer. Decode keeps its own buffers; only the weights are shared.
        draft = self._ipc_drafter_root()
        if draft is not None:
            payload["drafter"] = export_model_weight_handles(
                draft, retain=self._disagg_export_retain, include_buffers=False
            )
            logger.info(
                f"[WT-EXPORT] rank {self.rank}: exported "
                f"{len(payload['drafter'])} drafter tensor(s)"
            )
        if self._disagg_export_retain:
            logger.info(
                f"[WT-EXPORT] rank {self.rank}: retaining "
                f"{len(self._disagg_export_retain)} materialised tensor(s) that "
                f"decode aliases"
            )
        self._disagg_write_rank_file("weights", payload)
        paths = self._disagg_collect_rank_files("weights")
        if paths is not None:
            logger.info(
                f"ModelRunner rank 0: all {self.tp_world_size} weight files ready"
            )
        return paths  # non-None only for rank 0

    def import_model_weight_ipc_handles(self, paths: list[str]) -> bool:
        """Replace model parameters with views into prefill's GPU allocation.

        Each worker reads the handles file written by the prefill rank on its own
        GPU (index=_disagg_paths_index) and deletes it after import — producer and
        consumer being co-located is what makes the IPC handle valid.

        Aliases EVERY parameter: prefill and decode run the same parallel
        shape, so every tensor matches and decode loads nothing itself.

        The payload carries two sections. "target" is this process's model,
        built on meta and filled entirely from here. "drafter" is the
        speculative draft, which decode DOES load from the checkpoint -- so
        those parameters are replaced rather than materialized, and the copies
        they displace are freed by the collect below. See
        `_import_drafter_weights`.

        Returns True as sentinel for wait_out=True.
        """
        import gc
        import pickle

        from atom.model_engine.ipc_utils import import_model_weights

        self._assert_disagg_pairing()
        path = paths[self._disagg_paths_index]
        logger.info(f"ModelRunner rank {self.rank}: reading weight handles from {path}")
        with open(path, "rb") as f:
            payload = pickle.load(f)
        os.remove(path)
        gb = 1 << 30
        free_start, dev_total = torch.cuda.mem_get_info()
        import_model_weights(self._ipc_weight_root(self.model), payload["target"])
        # Before the collect below, so the drafter weights this replaces are
        # reclaimed in the same pass as the target's.
        #
        # Before `_rebind_drafter_shared_weights_after_import` too, and that
        # order matters: the drafter's embed/head are bound to the TARGET's
        # module objects, so the rebind must have the last word on them. Both
        # end up pointing at the same prefill pages -- prefill shared them the
        # same way -- but only the rebind checks that it landed.
        self._import_drafter_weights(payload.get("drafter"))
        # Three samples, not two. Folding the mapping and the cleanup into one
        # delta made `map_cost` read -2.22GB, which looks like mapping returning
        # memory and is really the reclaim below swamping a ~0 mapping cost.
        # Measure the mapping on its own.
        free_mapped, _ = torch.cuda.mem_get_info()
        gc.collect()
        torch.cuda.empty_cache()
        # Sampled AFTER the collect so this reports memory actually retained,
        # not a transient high-water.
        free_end, _ = torch.cuda.mem_get_info()
        logger.info(
            f"[WT-IMPORT] rank {self.rank}: device accounting — "
            f"map_cost={(free_start - free_mapped) / gb:.2f}GB "
            f"(expected ~0: the import maps prefill's pages, it does not copy) | "
            f"reclaimed={(free_end - free_mapped) / gb:.2f}GB "
            f"(consumer tensors the import replaced, plus allocator cache) | "
            f"allocator allocated={torch.cuda.memory_allocated() / gb:.2f}GB "
            f"reserved={torch.cuda.memory_reserved() / gb:.2f}GB | "
            f"device free={free_end / gb:.2f}/{dev_total / gb:.2f}GB"
        )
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
        self._init_moe_all2all_after_import()
        self._rebind_drafter_shared_weights_after_import()
        self._report_imported_target_weights()
        logger.info(
            f"ModelRunner rank {self.rank}: weight IPC import complete — own weights freed"
        )
        return True

    def _import_drafter_weights(self, handles: dict | None) -> None:
        """Alias the drafter's weights onto prefill's, and say whether it took.

        Decode loads the drafter from the checkpoint like any other engine --
        unlike the target, which is built on meta and filled purely by this
        import -- so these parameters are real tensors being REPLACED, and the
        memory they held is reclaimed by the collect that follows. That is the
        whole saving: a second copy of the draft weights on a GPU that is
        already sharing everything else.

        Checked by data pointer rather than trusted, because the way this fails
        is silent. `import_model_weights` walks the handles and looks each name
        up in the consumer's module; a key space that does not line up -- one
        side `torch.compile`-wrapped and the other not, say -- intersects with
        nothing, replaces nothing, and raises nothing. Decode would then keep
        its own checkpoint-loaded weights, which is not WRONG (they are the
        same values) but silently gives back the memory this exists to save.
        A count of what actually moved is the only way to tell those apart.
        """
        draft = self._ipc_drafter_root()
        if not handles or draft is None:
            if handles and draft is None:
                logger.warning(
                    "ModelRunner rank %s: prefill exported drafter weights but "
                    "this process has no drafter to import them into",
                    self.rank,
                )
            return
        from atom.model_engine.ipc_utils import import_model_weights

        def _ptrs():
            return {
                n: p.data_ptr()
                for n, p in draft.named_parameters(remove_duplicate=False)
                if p is not None and not p.is_meta and p.numel() > 0
            }

        before = _ptrs()
        import_model_weights(draft, handles)
        after = _ptrs()
        moved = sum(1 for n, ptr in before.items() if after.get(n) != ptr)
        materialized = len(after) - len(before)
        if moved or materialized:
            logger.info(
                "[WT-IMPORT] rank %s: drafter aliased %d/%d parameter(s) from "
                "prefill (+%d materialized from meta)",
                self.rank,
                moved,
                len(before),
                materialized,
            )
        else:
            logger.warning(
                "[WT-IMPORT] rank %s: drafter import replaced NOTHING (%d "
                "handles, %d local parameters). The two sides' parameter names "
                "do not line up, so this process keeps its own copy of the "
                "draft weights and the GPU holds two.",
                self.rank,
                len(handles),
                len(before),
            )

    def _rebind_drafter_shared_weights_after_import(self) -> None:
        """Re-point the drafter at the target tensors the import just installed.

        A drafter that shares embed/head does so by BINDING the target's module
        objects (`DeepseekV4DSpark.share_with_target`: `self.model.embed =
        target_base.model.embed`), and its docstring's precondition -- "the
        already-loaded target instances" -- does not hold on this side. Decode's
        ordering is: build the target on meta, construct the drafter and bind,
        and only then import. The import REPLACES parameters rather than filling
        them (`mod._parameters[attr] = nn.Parameter(view)`), so a reference
        captured before it keeps the superseded tensor. Prefill never sees this:
        its target is genuinely loaded before the drafter binds.

        The symptom is not a crash. The draft still runs, and its first token
        survives on the anchor's own hidden state, so acceptance at position 0
        stays high while every position that depends on the Markov chain over
        previously drafted tokens collapses to near-chance.

        Same reason `_init_moe_all2all_after_import` exists above: work
        `load_model` does for prefill, redone here against materialized weights.
        `loaded` is empty because nothing was loaded from a checkpoint on this
        path -- the hook only uses it to decide what NOT to rebind.
        """
        drafter = getattr(self, "drafter", None)
        model = getattr(drafter, "model", None)
        if model is None or not hasattr(model, "share_with_target"):
            return
        target_base = getattr(self.model, "language_model", self.model)
        model.share_with_target(target_base, set())
        self._assert_drafter_shares_target_storage(model, target_base)

    @staticmethod
    def _assert_drafter_shares_target_storage(draft_model, target_base) -> None:
        """Check the rebind actually landed on the imported storage.

        Comparing `data_ptr()`, not identity: the point is that the drafter
        reads the same bytes decode imported, and a tensor that merely looks
        equal is what the stale binding produced in the first place. Logged
        rather than raised -- a model whose hook shares something else entirely
        is not broken, it just has nothing for this to verify.
        """
        for attr in ("embed", "head"):
            d = getattr(getattr(draft_model, "model", None), attr, None)
            t = getattr(getattr(target_base, "model", None), attr, None)
            dw = getattr(d, "weight", None)
            tw = getattr(t, "weight", None)
            if dw is None or tw is None:
                continue
            if dw.is_meta or tw.is_meta:
                logger.error(
                    "drafter %s is still on meta after the IPC import: the "
                    "draft would read unmaterialized weights",
                    attr,
                )
            elif dw.data_ptr() != tw.data_ptr():
                logger.error(
                    "drafter %s does not alias the imported target weight "
                    "(draft=0x%x target=0x%x): the draft is reading a "
                    "superseded tensor",
                    attr,
                    dw.data_ptr(),
                    tw.data_ptr(),
                )
            else:
                logger.info(
                    "drafter %s aliases the imported target weight (0x%x)",
                    attr,
                    dw.data_ptr(),
                )

    def _init_moe_all2all_after_import(self) -> None:
        """Build decode's MoE all-to-all path, which load_model would have built.

        `init_prepare_finalize` constructs the modular kernel that performs
        expert-parallel dispatch/combine, and it is reachable from exactly one
        place: load_model's post-processing loop (model_loader/loader.py). Decode
        never calls load_model — it builds on meta and imports prefill's weights —
        so without this its `fused_experts` stays None and moe.py:1490 falls back
        to a purely local fused_moe with no all-to-all and no DP gather (that
        gather needs `not use_all2all_kernels`, so enabling MoRI removes it too).
        Under expert parallelism each rank owns only a slice of the experts, so
        every token routed to another rank's experts silently contributes nothing:
        prefill's first token is correct and every decode token is wrong.

        Runs after the IPC import because get_fused_moe_quant_config() reads the
        materialized weights. Deliberately does NOT re-run
        process_weights_after_loading(): prefill exports weights already
        post-processed, and shuffling/swizzling them a second time corrupts them.

        A no-op when the MoE needs no all-to-all — maybe_make_prepare_finalize()
        returns None unless `use_all2all_kernels`, so TP-sharded MoE and the
        ATOM_DISABLE_MORI_ALL2ALL bypass are unaffected.
        """
        from atom.model_ops.moe import FusedMoEMethodBase

        # The DRAFTER's MoE too, not just the target's. DSpark's backbone
        # carries its own expert-parallel FFN -- `model.mtp.*.ffn`, 384 experts
        # in V4 -- and it reaches decode by the same route the target does:
        # built on meta, never through `load_model`'s post-processing loop. The
        # paragraph above applies verbatim, and the failure is quieter, because
        # a draft that silently drops 7/8 of its experts does not corrupt
        # output. It only drafts badly, and rejection sampling converts that
        # into throughput loss that no accuracy test can see. Measured before
        # this covered the drafter: GSM8K accuracy matching baseline while
        # `toks/fwd` fell 4.49 -> 1.14, with 88.79% of steps accepting zero
        # drafts, flat across every batch size, DP rank and point in the run.
        targets = [("target", self.model)]
        drafter = getattr(self, "drafter", None)
        draft_model = getattr(drafter, "model", None)
        if draft_model is not None:
            targets.append(("drafter", draft_model))

        for label, root in targets:
            built = 0
            seen = 0
            for module in root.modules():
                quant_method = getattr(module, "quant_method", None)
                if not isinstance(quant_method, FusedMoEMethodBase):
                    continue
                seen += 1
                if quant_method.using_modular_kernel:
                    continue  # init_prepare_finalize asserts it runs once
                quant_method.init_prepare_finalize(module)
                if quant_method.using_modular_kernel:
                    built += 1
            if seen:
                logger.info(
                    f"[MOE-COMM] rank {self.rank}: built all-to-all for "
                    f"{built}/{seen} {label} MoE layers after IPC import"
                )

    def _ragged_decode_allowed(self) -> bool:
        """Whether a decode step may size each rank on its OWN batch
        (ATOM_DP_RAGGED_DECODE), cached after the first answer.

        The DECODE half only. It is the one place decode is reliably
        DP-unified -- its group holds no prefill at all, since prefill runs in
        the sibling process -- so it is the one place every rank pays the
        `max_bs_across_dp` pad on every step. The prefill half's steps are
        prefills, which are ragged already.

        MoRI ONLY. Its all-to-all is count-driven -- `dispatch` hands back
        `dispatch_recv_token_num` as a device tensor and the buffers are
        pre-sized at `max_tokens_per_rank` -- so per-rank heights are data to
        it and survive a replay. The DP all_gather fallback cannot: its
        variable-length arm takes `ctx.dp_metadata.get_sizes_across_dp()`, a
        host-side list a graph would bake (`moe.dp_gather_routed_rows`), which
        is why that arm is eager-only today.

        Read off the BOUND layers rather than rederived from config: the
        backend choice already lives in `FusedMoEParallelConfig`
        (`selected_all2all_backend`, which weighs ATOM_DISABLE_MORI_EP,
        ATOM_DISABLE_MORI_ALL2ALL, --moe-all2all-backend and whether mori
        imports at all), and a second copy of that reasoning here is a second
        place for it to drift.
        """
        cached = getattr(self, "_ragged_decode_ok", None)
        if cached is not None:
            return cached
        ok = False
        if envs.ATOM_DP_RAGGED_DECODE and self.config.disagg_is_decode:
            from atom.model_ops.moe import FusedMoEMethodBase

            # The DRAFTER's MoE as well as the target's. A block drafter runs
            # its own expert-parallel FFN (DSpark's `model.mtp.*.ffn`), it
            # reaches decode by a different route than the target, and it is
            # routinely NOT on the all-to-all when the target is -- measured
            # on V4-Pro: "built all-to-all for 61/61 target MoE layers" beside
            # "0/3 drafter MoE layers". Scanning only `self.model` passed that
            # deployment as MoRI-everywhere and let the draft's MoE take the
            # DP all_gather fallback, whose variable-length arm needs
            # HOST-side per-rank sizes (`moe.dp_gather_routed_rows`) that a
            # replayed graph cannot carry -- the mis-sized buffer is what
            # moe_sorting then walks off (MEMORY_VIOLATION in
            # `aiter::opus_moe_sorting_entry`).
            roots = [self.model]
            draft_model = getattr(getattr(self, "drafter", None), "model", None)
            if draft_model is not None:
                roots.append(draft_model)
            layers = [
                m
                for root in roots
                for m in root.modules()
                if isinstance(getattr(m, "quant_method", None), FusedMoEMethodBase)
                and getattr(m, "moe_parallel_config", None) is not None
            ]
            # Every layer, not any: a model whose layers disagree would run
            # some of the step on a transport that cannot take per-rank
            # heights. No MoE layers at all is not a MoRI deployment either.
            off_mori = [
                layer
                for layer in layers
                if not layer.moe_parallel_config.use_mori_kernels
            ]
            ok = bool(layers) and not off_mori
            if not ok:
                logger.warning(
                    "ATOM_DP_RAGGED_DECODE is set but %d of %d MoE layers "
                    "(target + drafter) are not on MoRI's all-to-all; decode "
                    "stays DP-unified. Only MoRI's count-driven dispatch "
                    "tolerates per-rank heights inside a captured graph -- the "
                    "DP all_gather fallback needs host-side per-rank sizes, "
                    "which a replayed graph bakes.",
                    len(off_mori),
                    len(layers),
                )
            elif self.rank == 0:
                # Stated positively, once. A refusal warns, but a run where
                # the flag was set and silently did nothing looks exactly like
                # a run where it worked -- and a clean benchmark then proves
                # nothing about the feature. This line is the proof.
                logger.info(
                    "ATOM_DP_RAGGED_DECODE active: each decode rank sizes on "
                    "its OWN batch (%d MoE layers, target + drafter, all on "
                    "MoRI). Graph replay on such a step: %s.",
                    len(layers),
                    "on" if envs.ATOM_DP_RAGGED_DECODE_GRAPHS else "off (eager)",
                )
        self._ragged_decode_ok = ok
        return ok

    def _shared_pool_names(self) -> tuple[str, ...]:
        """Runner attributes this pair shares, `kv_cache` first.

        `kv_cache` is always named even when this process has none: the
        consumer has to be able to tell "the producer had no paged pool" (V4,
        whose bytes are elsewhere) from "the producer never heard of the name".
        Only the backend's own allocations are conditional, and only on the
        capability -- a backend that will not share them names none and the
        pair refuses the model at bind.
        """
        if not self.attn_metadata_builder.shares_per_req_cache():
            return ("kv_cache",)
        return ("kv_cache", *self.attn_metadata_builder.shared_runner_attrs())

    def export_kv_cache_ipc_handle(self) -> list[str] | None:
        """Export this process's shared allocations as CUDA IPC handles.

        The paged pool when there is one, plus whatever the backend declared in
        `shared_runner_attrs` -- for V4 the indexer cache and the plane+arena
        pool, which is what lets decode continue from the compressor state
        prefill wrote rather than needing it copied per request.

        `getattr(..., None)` rather than a bare attribute read: `kv_cache` is
        assigned only when the carved pool is non-empty, and for a backend that
        prices `paged_pool_bytes` at zero it never is.

        TP-aware: each rank writes its handles to a temp file.  Rank 0 waits for
        all ranks and returns the list of paths; other ranks return None.
        """
        from atom.model_engine.ipc_utils import export_kv_cache_handle

        named = {n: getattr(self, n, None) for n in self._shared_pool_names()}
        logger.info(
            "ModelRunner rank %d: export_kv_cache_ipc_handle (%s)",
            self.rank,
            ", ".join(
                f"{n}={'none' if t is None else str(t.numel()) + 'B'}"
                for n, t in named.items()
            ),
        )
        handles = export_kv_cache_handle(named)
        self._disagg_write_rank_file("kvcache", handles)
        paths = self._disagg_collect_rank_files("kvcache")
        if paths is not None:
            logger.info(
                f"ModelRunner rank 0: all {self.tp_world_size} kvcache files ready"
            )
        return paths  # non-None only for rank 0

    def import_kv_cache_ipc_handle(
        self,
        paths: list[str],
        num_kvcache_blocks: int,
        pool_plan=None,
        state_runtime: dict | None = None,
    ) -> bool:
        """Import kvcache from prefill's GPU allocation into this (decode) process.

        Takes prefill's paged pool and, when the backend shares one, its
        per-request pool, then binds through the SAME builder protocol
        allocate_kv_cache uses (`_back_paged_pools` + `allocate_per_req_cache` +
        `build_kv_cache_tensor`, via `_bind_kv_cache_to_modules`). Decode does
        not reimplement binding, so any backend the builder supports works here
        -- except one declaring a per-request STATE class it will not share,
        which `_bind_kv_cache_to_modules` refuses; see its docstring.

        `pool_plan` and `state_runtime` are prefill's sizing, arriving as
        ARGUMENTS rather than on `self.config`: the runner is a separate
        process, so what the engine wrote to its own copy of the config after
        reading the bootstrap bundle is not visible here. They are what this
        side has instead of ever running `get_num_blocks` — the entry counts
        the per-request views are carved at, and the checkpoint geometry V4
        cross-checks its own against.

        The whole plan, not the entry dict alone, because a backend reads its
        counts off `model_runner.pool_plan` and not off whatever
        `allocate_per_req_cache` was handed: V4's `num_state_slots` is
        `pool_plan.entries[STATE_SLOT_CLASS]`, so a runner left holding
        `PoolPlan.empty()` builds an arena with zero slot views and fails in
        warmup describing a copy with no source rows.

        TP-aware: each worker reads the handles file written by the prefill rank
        on its own GPU (index=_disagg_paths_index) and deletes it after import.
        Returns True as sentinel for wait_out=True.
        """
        import pickle

        from atom.model_engine.ipc_utils import import_kv_cache, import_shared_pools

        if state_runtime is not None:
            # Replaces the bare default installed at construction. Must land
            # before `_bind_kv_cache_to_modules`: V4's `allocate_per_req_cache`
            # reads `model_runner.state_runtime.checkpoint_spec` to check the
            # geometry it just derived, and refuses outright when it is missing.
            self.state_runtime = StateRuntime.from_wire(state_runtime)
        if pool_plan is not None:
            # Replaces `PoolPlan.empty()`. Mirrored onto the config as well, so
            # anything on this side that reads the counts the allocating path's
            # way finds them where it expects.
            self.pool_plan = pool_plan
            self.config.pool_entries = dict(pool_plan.entries)
            self.config.pool_entries_per_req = dict(pool_plan.entries_per_req)

        # The block count travels with the handle and reaches the builder
        # through `_bind_kv_cache_to_modules` -> `allocate_kv_cache_tensors`
        # below; this side never ran sizing, so there is nothing else it could
        # come from.
        self._assert_disagg_pairing()
        path = paths[self._disagg_paths_index]
        logger.info(
            f"ModelRunner rank {self.rank}: reading kvcache handles from {path}"
        )
        with open(path, "rb") as f:
            meta = pickle.load(f)
        os.remove(path)
        logger.info(f"ModelRunner rank {self.rank}: hipIpcOpenMemHandle for kvcache...")
        paged = import_kv_cache(meta)
        if paged is not None:
            self.kv_cache = paged
        # Names declared by THIS side's backend, so a producer that shared
        # fewer is caught rather than silently leaving a tensor unshared.
        shared = import_shared_pools(
            meta, [n for n in self._shared_pool_names() if n != "kv_cache"]
        )
        logger.info(
            "[KV-IMPORT] rank %d: imported %s — binding via builder protocol",
            self.rank,
            ", ".join(
                [f"kv_cache={'none' if paged is None else str(paged.numel()) + 'B'}"]
                + [f"{n}={t.numel()}B" for n, t in shared.items()]
            ),
        )
        self._bind_kv_cache_to_modules(num_kvcache_blocks, shared)
        return True

    def flush_state_maintenance(self, ops) -> bool:
        """Execute queued state moves and block until the GPU has done them.

        The decode engine calls this before it tells prefill a request is ready.
        Both halves matter: the copies run against the per-request pool the two
        processes share, and the synchronize is what orders them against a
        forward on the *other* process's stream — a ZMQ message carries no
        stream dependency, so issuing the copy is not enough.

        Same hooks `build()` uses on the batch path, so a backend implements
        one relocation and one copy routine, not two.
        """
        if ops.relocations:
            self.attn_metadata_builder.relocate_state_slots(ops.relocations)
        if ops.checkpoint_stores or ops.checkpoint_restores:
            self.attn_metadata_builder.execute_paged_state_copies(
                ops.checkpoint_stores, ops.checkpoint_restores
            )
        # What makes this span two processes is the HOST, not the device: this
        # call returns only once the copies have run, the engine sends the
        # prefill batch only after it returns, and prefill launches only after
        # it receives. CUDA IPC shares memory, not stream order, so without a
        # wait somewhere in that chain prefill's forward and this gather are two
        # unordered queues and prefill can read the slot before it is filled --
        # silently, since every layout check still passes and only the bytes are
        # stale.
        #
        # So the wait only has to cover the copies, and covering more is pure
        # cost: `torch.cuda.synchronize()` would also wait on
        # `self._decode_streams`, where this process's in-flight decode batch
        # runs, and that is precisely the work rapidserve exists to overlap with
        # prefill. An event recorded here waits for what was enqueued on this
        # stream up to this point and nothing else.
        done = torch.cuda.Event()
        done.record()
        done.synchronize()
        return True

    def _bind_kv_cache_to_modules(self, num_kvcache_blocks: int, shared=None):
        """Bind IPC-imported pools to every attention module.

        The decode side of a P/D pair gets the pools as handles, so it never
        reaches `allocate_kv_cache`'s bind loop. What it must not do is bind
        them a *second way*: this used to spell the views out again, with a 4-D
        V where every builder declared 5-D. Nothing could catch that — the two
        agree on every byte and differ only in what a reader branches on. So it
        runs the same loop over the same hooks, down to backing the pools.

        Per-request state is bound here too, from `shared`, and that is the only
        way it can be: the compressor state prefill leaves in a slot is what
        decode continues from, so the two processes have to be addressing one
        allocation. A backend that will not share it (`shares_per_req_cache`
        False, so prefill sent nothing) is refused up front rather than met as
        an `AttributeError` on whichever layer binds first.

        The entry counts come from `config.pool_entries`, which rode the
        bootstrap bundle: this side never ran sizing, so `self.pool_plan` is
        still `PoolPlan.empty()` and would size every class at zero.
        """
        from atom.model_ops.attentions.backends import PER_REQ_POOL_ATTR

        shared = dict(shared or {})
        per_req_buf = shared.pop(PER_REQ_POOL_ATTR, None)
        stateful = self._state_pool_names()
        if stateful and per_req_buf is None:
            raise NotImplementedError(
                f"per-request state {stateful} is not shared across this P/D "
                "pair: the prefill peer exported no per-request pool, because "
                f"{type(self.attn_metadata_builder).__name__}."
                "shares_per_req_cache() is False. Run this model without "
                "disaggregation."
            )
        # `getattr(self, 'kv_cache', None)`: a backend pricing
        # `paged_pool_bytes` at zero never had one, and `_carve_paged_pool`
        # takes None to mean "allocate what the declarations ask for", which is
        # nothing. Still called, because this is also what hands each builder
        # its block count.
        self._back_paged_pools(num_kvcache_blocks, buf=getattr(self, "kv_cache", None))

        # AFTER the line above, which is what allocated the tensors these
        # replace. A backend holding paged bytes outside `kv_cache` -- V4's
        # standalone indexer cache -- just allocated a private copy that prefill
        # will never write; overwriting it here drops that copy and points the
        # attribute at the producer's. Binding reads these attributes further
        # down, so the substitution has to land before the loop, not after.
        for name, tensor in shared.items():
            setattr(self, name, tensor)

        if stateful:
            # `self.pool_plan.entries`, the same expression the allocating path
            # uses — installed from the bundle by the caller. Read through the
            # plan rather than through a dict passed alongside it, because the
            # backends read it that way too and two spellings of one count is
            # how this failed the first time.
            if not self.pool_plan.entries:
                raise RuntimeError(
                    f"per-request state {stateful} has no entry count on this "
                    "side of the P/D pair: `pool_plan` is still empty, so the "
                    "bootstrap bundle did not carry sizing. See "
                    "_SCHED_DIM_KEYS in engine_core.py."
                )
            for name, value in self.attn_metadata_builder.allocate_per_req_cache(
                self.pool_plan.entries, buf=per_req_buf
            ).items():
                setattr(self, name, value)
            # Same ordering as the allocating path: the pools are reachable
            # through `self` only now, and this is the last moment before a
            # request could reach them.
            self.attn_metadata_builder.warmup_per_req_cache()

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

    @property
    def _cu_pool_fractions(self) -> list[float]:
        """CU splits to pre-create masked stream pairs for.

        Read from the environment rather than hardcoded, because the two halves
        take COMPLEMENTARY masks off one fraction and tuning the split is the
        whole point of turning masking on. The scheduler must only ever choose
        a value in here -- `_cu_stream` is what catches it when that slips.
        """
        return list(envs.ATOM_CU_POOL_FRACTIONS)

    @staticmethod
    def _cu_stream(pool: dict, fraction, side: str):
        """The stream for `fraction`, or the full-CU one if it is not pooled.

        A bare `pool[fraction]` here is a KeyError on the first forward, after
        model load and graph capture -- an expensive way to find out that a
        fraction reached the batch that no stream was built for. The decision
        path should make that impossible; this is what turns "should" into a
        log line instead of a dead engine.
        """
        stream = pool.get(fraction)
        if stream is not None:
            return stream
        if fraction is not None:
            logger.error(
                "%s stream pool has no entry for cu_stream_fraction=%s "
                "(pooled: %s); falling back to full CUs, so this forward is "
                "NOT masked and overlaps the other half",
                side,
                fraction,
                sorted(f for f in pool if f is not None),
            )
        return pool[None]

    def create_prefill_stream_pool(self) -> bool:
        """Create a pool of CUDA streams for disaggregated prefill.

        Called once by PrefillEngineCore._init_disagg() after IPC import.
        In constrained mode, pre-creates one CU-masked stream per fraction
        in ATOM_CU_POOL_FRACTIONS plus a full-CU fallback (None key);
        prefill_forward() selects the stream dynamically each iteration via
        _optimal_cu_fraction().  In unconstrained mode, only the plain
        full-CU stream (None key) is created.
        """
        self._prefill_streams = {}
        if getattr(self.config, "disagg_constrained", False):
            for f in self._cu_pool_fractions:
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
            for f in self._cu_pool_fractions:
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
        per sequence, in batch order) — these ride back in the batch result so
        the decode process can append them before the first decode step,
        matching the num_tokens state that non-disagg postprocess would produce.

        With spec decode on, also runs the drafter here and returns its drafts,
        so decode's first step can speculate instead of burning a step on
        placeholder drafts. Returns ``(sampled_token_ids, draft_token_ids)``
        where draft_token_ids is one list per sequence (empty when no drafter
        ran).
        """
        prefill_streams = getattr(self, "_prefill_streams", None)
        if prefill_streams is not None:
            stream = self._cu_stream(
                self._prefill_streams, batch.cu_stream_fraction, "prefill"
            )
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
            # hidden_states is kept (not discarded as before): the drafter needs
            # it as target_hidden_states. The head runs after the forward
            # now, so the logits are computed here rather than returned.
            hidden_states = self.run_model(input_ids, batch)
            # Decode samples T0 for itself (ATOM_RS_DECODE_SAMPLES_T0), so this
            # half owes no token and computes no head: its whole job is the KV
            # the shared pool now holds, plus the drafter's prompt context
            # below. The sampling tail is skipped WITH the head -- there is
            # nothing to sample from -- which is what takes the step's only
            # host block (`.tolist()`) off the critical path.
            decode_samples_t0 = envs.ATOM_RS_DECODE_SAMPLES_T0
            logits = None if decode_samples_t0 else self.compute_logits(hidden_states)
            # The prompt's share of the draft's context, written HERE because
            # this is the only place the prompt is ever forwarded.
            #
            # `ModelRunner.forward` calls this after every target forward so the
            # drafter's own KV covers what the target just ran. Under rapidserve
            # the prompt never reaches that path -- prefill runs it here, decode
            # only ever runs decode steps -- so without this the window holds no
            # prompt at all and the drafter blocks off an empty context. Every
            # draft then mismatches the target, rejection sampling drops all of
            # them, and acceptance pins at exactly 1.
            #
            # Writing it from this process is what makes it reach decode: the
            # window is a view of the per-request pool (`_window_field_plane` ->
            # `_kv_planes`), which `shared_runner_attrs` publishes as
            # `PER_REQ_POOL_ATTR` and decode imports by IPC. Both sides carve
            # one allocation from the same geometry, so the rows prefill writes
            # are the rows decode's drafter gathers. The `stream.synchronize()`
            # below already covers them -- the comment there says "all KV
            # writes", and this is one of them.
            self._prefill_compute_draft_kv(batch, hidden_states)
            # Sample the first generated token from each sequence's last logit
            # Cut the LM head's output to the SCHEDULED batch before sampling,
            # which is what `_sample_and_postprocess` does on the non-disagg
            # path ("the LM head emitted one row per sequence the step
            # FORWARDED, which prefill pads to `running_bs` for the draft pass
            # that follows it. Cut to the scheduled batch here and nowhere
            # else"). This path never did, and the pad rows did not stay
            # harmless: DSpark sizes its block off the ANCHOR COUNT
            # (`scheduled_bs = next_token_ids.shape[0]`), so a batch of 14
            # sequences padded to 16 drafted 16 rows and called
            # `prepare_block(..., scheduled_bs=16, running_bs=16)` -- where
            # `mask_pad_tail` sentinels nothing, because `real_batch == batch`.
            # The two pad rows then scattered draft KV at whatever slot they
            # addressed. Measured directly: "role=prefill bs=14 ... anchors=16".
            # A PURE MIDDLE CHUNK has no output rows, so `run_model` hands back
            # `logits=None` -- "elif self._is_pure_middle_chunk(batch): ...
            # logits = None". `ModelRunner.forward` never meets that here
            # because it returns BEFORE `postprocess` for such a batch; this
            # path has no early return, so it has to answer for it.
            #
            # Previously unreachable, which is why it was never handled: this
            # scheduler did not report `is_final_chunk`, so `produces_output()`
            # answered True unconditionally and logits were always computed.
            # Making that field truthful is what exposed the branch.
            if logits is None:
                sampled = None
                # One entry per scheduled seq, NOT an empty list. The engine
                # builds its batch result by zipping the batch's chunks with
                # these, so a short list leaves a chunk reporting a sampled
                # token of -1. A middle chunk still owes decode that entry: it
                # carries real KV and the hashes to publish. The VALUE is
                # ignored, since a non-final chunk never reads
                # `sampled_token_id`.
                # EMPTY under ATOM_RS_DECODE_SAMPLES_T0, not zero-filled: the
                # engine maps a missing entry to `sampled_token_id=-1`
                # (`engine_core.py`), which is the sentinel decode keys its
                # "promote without T0" branch off. The zero-fill below is for
                # a MIDDLE chunk, where the value is genuinely ignored because
                # a non-final chunk never reads it -- report 0 there and -1
                # here, or a final chunk hands decode token id 0 as T0.
                sampled_cpu = (
                    [] if decode_samples_t0 else [0] * int(batch.total_seqs_num)
                )
            else:
                logits = logits[: batch.total_seqs_num]
                # Masked in place with no pre-mask copy, unlike `postprocess`:
                # this path returns token ids only and computes no logprobs,
                # so nothing reads the unmasked row.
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
            if envs.ATOM_LOG_EMITTED_TOKENS:
                # Prefill's own copy of the `[emit]` line. It needs one because
                # this path never reaches `postprocess` -- it samples here and
                # returns -- so the log that covers baseline and decode would
                # leave the rapidserve PREFILL half silent. Its only other
                # token log is `[draft-prefill]`, which exists only when a
                # drafter does, so with speculation off T0 would go unrecorded
                # on the one side that produces it.
                self._emit_log_step = getattr(self, "_emit_log_step", 0) + 1
                for _i, _rid in enumerate(list(batch.req_ids)[: len(sampled_cpu)]):
                    logger.info(
                        "[emit] step=%d dp=%s role=%s seq=%s n=1 tokens=%s",
                        self._emit_log_step,
                        self.config.parallel_config.data_parallel_rank,
                        self._draft_role(),
                        _rid,
                        sampled_cpu[_i],
                    )
            # Decode's drafter proposes for itself from its first decode step
            # on, exactly as the P/D consumer does ("the consumer proposes for
            # itself"). Promotion fills the verify window with placeholders,
            # so that first step is unspeculated and the second has real
            # drafts.
            drafts_cpu = (
                []
                if decode_samples_t0
                else self._prefill_propose_drafts(batch, sampled, hidden_states)
            )
            if envs.ATOM_LOG_DRAFT_TOKENS:
                # The PRODUCING end of the handoff. Decode's first verification
                # for every request judges these, and that verdict is invisible
                # to `_log_draft_tokens` -- the drafts reaching decode's first
                # decode step were made here, not by `propose_draft_token_ids`.
                # Logged next to the sampled token so the pair can be matched
                # against what decode reports receiving.
                for _i, _sid in enumerate(list(batch.req_ids)[: len(sampled_cpu)]):
                    logger.info(
                        "[draft-prefill] seq=%s sampled=%s drafts=%s",
                        _sid,
                        sampled_cpu[_i] if _i < len(sampled_cpu) else "?",
                        drafts_cpu[_i] if _i < len(drafts_cpu) else "(none)",
                    )
            self._record_forward_vars_event()
        # Synchronize so decode's default stream sees all KV writes.
        stream.synchronize()
        self._record_kv_cache_ready(batch)
        reset_forward_context()
        return sampled_cpu, drafts_cpu

    def _prefill_compute_draft_kv(self, batch, hidden_states) -> None:
        """Absorb this prefill chunk into the drafter's context.

        The rapidserve counterpart of the `compute_draft_kv` call in
        `ModelRunner.forward`, and deliberately narrower than it. The two cases
        that guard it there cannot arise on this path: there is no PP stage
        split (`pp_non_last`), and no DP draft-ALIGNMENT pass -- the output-less
        pass `will_align_draft` describes, which prefill has no equivalent of.
        `draft_kv_duplicates_propose` is only consulted together with that flag,
        so it has nothing to suppress here even though `_prefill_propose_drafts`
        runs `propose` right after this.

        Running both, in this order, is what the non-disagg path does too: the
        window write lands first and `propose` reads it, which is how a prompt's
        context reaches the drafts prefill puts on the wire.

        A dummy run is still excluded: it carries no real request, and its rows
        would overwrite window slots that hold a live prompt's context.

        Chunked prefill needs every chunk, not just the last: the window holds
        a row per position it spans, and a chunk this skipped would leave a hole
        the draft later gathers as zeros.
        """
        drafter = getattr(self, "drafter", None)
        if drafter is None or batch.is_dummy_run:
            return
        drafter.compute_draft_kv(
            get_forward_context().context.positions,
            hidden_states,
            batch.next_token_ids,
        )

    def _prefill_propose_drafts(self, batch, sampled, hidden_states) -> list:
        """Run the drafter on the prefill forward's output.

        Returns one draft list per sequence, or [] when nothing usable was
        drafted — decode then falls back to placeholder drafts.

        The pass itself is `run_draft_pass`, shared verbatim with the
        non-disagg path. Only the RETURN differs, and that is the whole reason
        this function exists: `propose_draft_token_ids` ends in
        `prepare_draft_ids`, which on a V4 producer takes its deferred-output
        branch (`is_deferred_out` is True — V4 is `Family.MLA`, so
        `has_recurrent_state` is False and `hands_off_recurrent_state` never
        fires) and returns the PREVIOUS step's ids. `prev_req_ids` is set only
        by `prepare_sampled_ids` inside `postprocess`, which this process never
        runs, so it would hand back an empty array every time. Prefill needs
        THIS batch's drafts, synchronously, to put on the wire.

        Everything else — the mid-prompt anchor override, the speculative-state
        commit, the PCP broadcast, the draft log, `record_ell` — is the shared
        body's, not re-implemented here. Each one that was previously
        hand-copied and dropped cost a GPU memory fault.
        """
        drafter = getattr(self, "drafter", None)
        if drafter is None:
            return []
        bs = batch.total_seqs_num
        if bs == 0:
            return []
        # A batch with no real anchors drafts for the DP collectives alone, and
        # its ids are discarded — exactly `align_only`. Two kinds reach here:
        #
        #   * a PURE MIDDLE CHUNK, where every seq is mid-prompt. Under
        #     rapidserve this is routine whenever a prompt outruns the token
        #     budget, so it is the common path, not the exotic one.
        #   * a DP-SYNC DUMMY, which `produces_output()` answers True for on
        #     purpose ("the dummy is what flushes the last real one"). It
        #     carries no request and is decode-shaped (`q = mtp_k + 1`), while
        #     `prefill_forward` samples raw head output with no `logits[:bs]`
        #     cut — so its `sampled` holds `mtp_k + 1` rows for ONE sequence.
        #     DSpark sizes the block off the anchor count
        #     (`scheduled_bs = next_token_ids.shape[0]`), so passing those
        #     through ran 7 rows against a 1-entry slot table.
        no_real_anchors = batch.is_dummy_run or not batch.produces_output()
        if no_real_anchors:
            next_token_ids = torch.zeros(bs, dtype=torch.int32, device=self.device)
        else:
            # A MIXED batch (some seqs final, some mid-prompt) is fine here:
            # `produces_output` is `any(is_final_chunk)`, so it takes this
            # branch, and the shared body's `draft_anchor_overrides` fixes up
            # the mid-prompt rows one at a time — that is what it is for.
            next_token_ids = sampled.view(-1)
        # Nothing was verified this step, so nothing is rejected. DSpark ignores
        # this argument entirely (it seeds from the anchor, not the reject
        # verdict); it is passed because `propose` is a shared signature.
        #
        # Row 1 of the shared zero counts, the same slice-then-reshape the
        # non-disagg prefill path takes ("Prefill has zero bonus/rejection
        # counts, in the same contiguous layout as verification"): row 0 is
        # bonus, row 1 rejected. Slicing before the view is what keeps the two
        # rows gap-free.
        num_reject = self.tokenID_processor.zero_spec_counts[: 2 * bs].view(2, bs)[1]
        drafts = self.run_draft_pass(
            batch,
            self.tokenID_processor.input_ids.gpu[1 : batch.total_tokens_num + 1],
            hidden_states,
            next_token_ids,
            num_reject,
            None,  # nothing verified -> the body anchors on each segment's last row
            align_only=no_real_anchors,
        )
        if drafts is None:
            return []
        # `reshape`, not `view`: DSpark returns `draft_token_ids[:bs, :T]`, a
        # row-and-column slice of a wider buffer, so it is not contiguous and
        # `view` raises on it. `reshape` is a no-op on the contiguous case the
        # serial drafters return.
        return drafts.reshape(bs, -1).tolist()
