# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's four V4.1 classes, as this frontend needs them.

The metadata builder, the CSA2 cache, attention and the Engram staging each
need one thing here that ATOM's own engine does not, and each gets it the same
way: an override on a subclass, or an attribute set on the class before any
model is built. Nothing in this file changes what native computes -- core
allocates its own pool, frees its own scratch and forks its own stream. Native
unfused attention returns BF16 rows; fused attention writes caller-owned MXFP8
data/scale planes and returns None. This frontend keeps those arithmetic paths.

They are collected here because they are the same kind of thing and have the
same reason to exist, which in every case is a property of vLLM rather than of
V4.1: that vLLM owns the KV allocation, that its capture can break a forward
into segments, that it captures synthetic batches, and that a broken-out
region must write through a caller-owned buffer because a fresh tensor changes
address on every replay.
"""

import logging
import sys
from contextlib import contextmanager, nullcontext
from functools import wraps

import numpy as np
import torch

from atom.model_ops.attentions.deepseek_v41.backend import (
    DeepseekV41MetadataBuilder,
)
from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache, cut_slab
from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
    fused_sparse_attn_v41_paged_2src,
    sparse_attn_v41_paged_2src,
    sparse_attn_v41_paged_2src_bf16,
)
from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan
from atom.model_ops.attentions.deepseek_v41.packed_attention import (
    packed_decode,
    packed_prefill,
)
from atom.model_ops.engram.device.staging import EngramStaging
from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src
from atom.utils.region_graph import join_stream

logger = logging.getLogger("atom")


def _v41_publication_owner(variables, device):
    from atom.utils import CpuGpuBuffer
    from atom.utils.h2d import PublicationOwner

    event = torch.cuda.Event() if torch.device(device).type == "cuda" else None
    owner = PublicationOwner(device, event)
    members = {}
    for name, buffer in variables.items():
        if isinstance(buffer, CpuGpuBuffer):
            binding = owner.bind(buffer, name, unit=buffer.publication_unit)
            if buffer.publication_group:
                members.setdefault(buffer.publication_group, []).append(binding)
    groups = {name: owner.group(name, bindings) for name, bindings in members.items()}
    # Constructor uploads precede the first source reuse, too.
    if event is not None:
        event.record()
    return owner, groups


@contextmanager
def _v41_publication_epoch(owner, *, resume=False):
    if resume:
        owner.resume()
    else:
        owner.begin()
    try:
        yield
    except BaseException:
        owner.fail()
        raise
    else:
        owner.finish()


@contextmanager
def _unverified_steps(cache):
    """Begin `cache`'s steps as non-verifying while inside.

    Native `_prepare_step` verifies every tentative step with requests (#3136
    dropped its `not batch.is_dummy_run`: native capture batches are not
    dummies). A plugin dummy batch is fabricated on private scratch with no
    prefix (`_v41_dummy_batch`: its context is its scheduled tokens), so its
    requests stand at position 0, which `begin_step` refuses to verify. It keeps the
    verify write grid `tentative` selects; only its step is not a
    verification, as before #3136.

    A non-verifying step of multi-token requests is a prefill step
    (`BatchStep.decode`), so such a dummy runs the prefill FFN, not
    `decode_ffn` -- also as before #3136, and intended: dummy batches only
    feed eager forwards whose output is discarded (vLLM's warmup before each
    capture size, dummy runs before the serving pool is bound).
    `v41_stage_step` refuses to stage inside a stream capture, and the batches
    captures do record (`_v41_capture_batch`, `_v41_profile_capture_batch`)
    are not dummies: they start a full window in and stay verifying, so the
    graphs record `decode_ffn`.
    """
    begin_step = cache.begin_step

    def begin_unverified(*args, **kwargs):
        kwargs["tentative"] = False
        return begin_step(*args, **kwargs)

    cache.begin_step = begin_unverified
    try:
        yield
    finally:
        del cache.begin_step


def _publish_v41_metadata(prepare):
    @wraps(prepare)
    def publish(self, *args, **kwargs):
        runner = self.model_runner
        if not hasattr(runner, "h2d_owner"):
            owner, groups = _v41_publication_owner(runner.forward_vars, self.device)
            for name, names in self.h2d_group_members().items():
                groups[name] = owner.group(
                    name, [runner.forward_vars[item]._publication for item in names]
                )
            runner.h2d_owner, runner.h2d_groups = owner, groups
        with _v41_publication_epoch(runner.h2d_owner):
            return prepare(self, *args, **kwargs)

    return publish


# ---------------------------------------------------------------------------
# Metadata publication and scratch storage retained only for enabled graphs
# ---------------------------------------------------------------------------


class VllmDeepseekV41MetadataBuilder(DeepseekV41MetadataBuilder):
    """V2's publication boundary and capture-owned scratch cache."""

    def prepare_model_inputs(self, input_ids, metadata):
        cache = metadata.cache
        if not hasattr(cache, "_vllm_h2d_owner"):
            variables = {
                name: getattr(cache, name)
                for name in (
                    "_cursor_staging",
                    "tentative_staging",
                    "_reset_slots",
                    "_reset_histories",
                )
            }
            cache._vllm_h2d_owner, _ = _v41_publication_owner(variables, self.device)
        with _v41_publication_epoch(cache._vllm_h2d_owner):
            super().prepare_model_inputs(input_ids, metadata)

    def commit_speculative_state(self, metadata, last_token_indices):
        if metadata.cache.pending is not None:
            # Host tentative prefixes are written during preparation, but read
            # by H2D only after sampling. Keep the same epoch through that read.
            with _v41_publication_epoch(metadata.cache._vllm_h2d_owner, resume=True):
                super().commit_speculative_state(metadata, last_token_indices)

    def _capture_dummy_cache(self, pages, slots, running_tokens):
        """Keep captured addresses alive; eager profiling uses only its own shape.

        ROCm can enable breakable capture in the environment even for an eager
        model. The effective model configuration, not that environment flag,
        determines whether scratch must survive the forward.
        """
        if not self.model_runner.v41_graphs_enabled:
            return PagedAttentionCache(
                self.geometry,
                pages,
                slots,
                self.device,
                max_tokens=running_tokens,
                workspace=self.score_workspace,
                prefill_window_staging=self._prefill_window_staging,
            )
        cached = getattr(self, "_capture_dummy", None)
        if cached is None:
            ceiling_tokens = max(running_tokens, self.max_num_batched_tokens)
            ceiling_slots = max(slots, self.max_bs)
            # Dummy requests own distinct PAGEs, including each request's tail.
            ceiling_pages = max(
                pages, ceiling_tokens // self.block_size + ceiling_slots
            )
            cached = PagedAttentionCache(
                self.geometry,
                ceiling_pages,
                ceiling_slots,
                self.device,
                max_tokens=ceiling_tokens,
                workspace=self.score_workspace,
                prefill_window_staging=self._prefill_window_staging,
            )
            self._capture_dummy = cached
        elif (
            pages > cached.num_pages
            or slots > cached.num_slots
            or running_tokens > cached.max_tokens
        ):
            # Being outside capture does not release an older graph's pointers.
            raise RuntimeError(
                "V4.1 capture scratch capacity exceeded: "
                f"requested pages={pages}, slots={slots}, tokens={running_tokens}; "
                f"allocated pages={cached.num_pages}, slots={cached.num_slots}, "
                f"tokens={cached.max_tokens}"
            )
        return cached

    @_publish_v41_metadata
    def _prepare(
        self,
        batch,
        running_bs,
        running_tokens,
        *,
        max_q_len=None,
        tentative=False,
        is_prefill=False,
        start_positions=None,
        engram_live=True,
        cache_override=None,
        final_heads=None,
    ):
        """``engram_live`` False: Engram's forward kernels run on no token.

        ``cache_override`` selects private profiling capture storage without
        changing the serving binding or forcing a verify batch into prefill.
        ``final_heads``: returns the requests' heads once they are known; the
        step is staged at ``start_positions`` until then (`_settle_heads`).
        """
        spans, rows, offset, next_page = [], [], 0, 0
        slots = batch.state_slots_committed
        if not batch.is_dummy_run and len(slots) != batch.total_seqs_num:
            raise ValueError("CSA2 requires a STATE slot for every scheduled request")
        for i, (request_id, length, end) in enumerate(
            zip(batch.req_ids, batch.num_scheduled_tokens, batch.context_lens)
        ):
            length, end = int(length), int(end)
            # A fabricated request stands where its batch puts it: it has no
            # previous verdict to shift its start (`start_positions`).
            position = (
                end - length
                if start_positions is None or batch.is_dummy_run
                else int(start_positions[i])
            )
            if batch.is_dummy_run:
                # Only its storage differs: private scratch, since a dummy
                # rank may never mutate a live slot or PAGE, even when its
                # fabricated block ID is 0.
                count = -(-(position + length) // self.block_size)
                blocks = np.arange(next_page, next_page + count, dtype=np.int32)
                next_page += count
                slot = len(spans)
            else:
                blocks = batch.block_tables[i]
                slot = slots[i]
            spans.append(RequestSpan(request_id, position, offset, length, slot))
            rows.append(blocks)
            offset += length
        if offset != batch.total_tokens_num or running_tokens < offset:
            raise ValueError("CSA2 batch token spans disagree with the runner")
        resumes, floors, cached_until, histories = (
            (None,) * 4
            if batch.is_dummy_run or not batch.replaying
            else self._replay_layout(batch.replaying, spans)
        )
        cache = cache_override
        if cache is None:
            # Fabricated requests get private scratch.
            cache = (
                self._capture_dummy_cache(
                    max(next_page, 1), max(len(spans), 1), running_tokens
                )
                if batch.is_dummy_run
                else self.cache
            )
        if cache is None:
            raise RuntimeError("CSA2 cache must be allocated before serving")
        # No runner token inputs carry the query metadata here.
        self.publish_query_metadata(
            np.asarray(batch.num_scheduled_tokens, np.int32), running_bs, running_tokens
        )
        with (
            _unverified_steps(cache)
            if tentative and batch.is_dummy_run
            else nullcontext()
        ):
            return self._prepare_step(
                batch,
                spans,
                rows,
                cache,
                running_bs,
                running_tokens,
                max_q_len=max_q_len,
                tentative=tentative,
                is_prefill=is_prefill,
                engram_live=engram_live,
                replay_layout=(resumes, floors, cached_until, histories),
                final_heads=final_heads,
            )


# ---------------------------------------------------------------------------
# The cache: pages out of vLLM's own KV allocation
# ---------------------------------------------------------------------------
# ATOM's `PagedAttentionCache` allocates its pool itself. On this path the
# bytes already exist: vLLM's `KVCacheManager` allocated a slab for ATOM's
# proxy attention layer, and allocating a second pool beside it would
# double-count the memory vLLM has already budgeted. So the cache is handed
# that slab instead, through the one seam core leaves for it.
#
# Why the whole slab and not the paged part: V4.1 buys its pool in two
# currencies, and `V41PoolGeometry.window` states a slot's STATE ring as an
# offset past the *absolute* end of the paged region, which the `_indices`
# kernels dereference against a single base. PAGE and STATE therefore live in
# one address space, and vLLM -- which only knows how to buy the first
# currency -- has to be made to buy a slab wide enough for the second behind
# it. `deepseek_v41_state_reserve_patch` is what does that: it withholds the
# tail's worth of block ids from the scheduler while leaving the tensor's size
# alone.


def _is_vllm_warmup_request(req_id) -> bool:
    """vLLM's synthetic warmup request, by vLLM's own naming."""
    text = str(req_id)
    return text.startswith("_warmup_") and text.endswith("_")


class VllmBackedPagedAttentionCache(PagedAttentionCache):
    """`PagedAttentionCache` over a slab somebody else owns."""

    #: Set by the state-checkpoint runtime when checkpoints are on. Called with
    #: `[(slot, wanted_position, request_id)]` for exactly the rows whose cursor
    #: is not where the scheduler wants it; returns how many it restored.
    checkpoint_restore = None
    #: The requests the previous `prepare_state` saw; see `_may_restore`.
    _last_step_ids: frozenset = frozenset()

    def __init__(self, *args, backing: torch.Tensor, **kwargs):
        # Set before `super().__init__`, which calls `_allocate_backing` while
        # it runs. An attribute assigned after that call would not exist yet
        # when the override reads it.
        self._external_backing = backing
        super().__init__(*args, **kwargs)

    def prepare_state(self, step, *, histories=True):
        """Defer the cursor read as native ATOM does, where that is measured.

        The caller's deferred read (`histories=False`) is kept only while
        `serving_synchronously`: the host there waits for each step's sampled
        tokens before it builds the next, so the rows a step shipped have
        landed by the next call. Under async scheduling, which is where this
        frontend's deferred read reported state that was not stale, and
        during vLLM's warmup, the read blocks. A step that may restore a state
        checkpoint (`_may_restore`) restores first and then blocks too, so the
        contract judges what the restore produced before the reset and the
        Engram staging.
        """
        from atom.plugin.vllm.req_id_passthrough_patch import serving_synchronously

        blocking = not serving_synchronously()
        # Tracked every step, so the previous step's rows are known when a
        # step goes without the read.
        if self.checkpoint_restore is not None and self._may_restore(step):
            self._restore_stale_rows(step)
            blocking = True
        histories = histories or blocking
        pending = self._probe_claim is not None and self._probe_done is not None
        if not histories and pending:
            # The judge skips rows that have not landed, and the deferred read
            # then ships over them: that step's verdict would be dropped
            # unread. Waiting keeps every deferred read judged.
            self._probe_done.synchronize()
        return super().prepare_state(step, histories=histories)

    def _may_restore(self, step) -> bool:
        """Whether a row of this step could need a checkpoint restore.

        Only a row that starts above its floor (what `prepare_state` calls not
        fresh) and did not run in the previous step: an admission at a prefix
        hit, or a preempted request coming back. A row that ran last step on
        its own slot left its state there, which is what `_restore_stale_rows`
        must not overwrite anyway.
        """
        count = step.scheduled_bs
        ids = [span.request_id for span in step.requests[:count]]
        seen, self._last_step_ids = self._last_step_ids, frozenset(ids)
        above_floor = (
            step.request_positions[:count] != step.request_floors[:count]
        ) | (step.request_cached_until[:count] > 0)
        return any(
            bool(above) and rid not in seen for rid, above in zip(ids, above_floor)
        )

    def _restore_stale_rows(self, step) -> None:
        """Restore checkpoints into the rows the contract is about to reject.

        Only those rows: restoring every row every step overwrites live state
        with a checkpoint nothing has written, measured as a prefill chunk
        arriving at `computed=4096` with `cursor=0`. Fresh rows and where each
        state has to be are worked out as `prepare_state` does, so the two
        cannot drift apart; core then reads the cursors again and judges what
        the restore produced, so a row-order mistake hands over somebody
        else's state and dies loudly there rather than answering from it.
        """
        count = step.scheduled_bs
        starts = step.request_positions[:count]
        resumes = step.request_cached_until[:count]
        fresh = (starts == step.request_floors[:count]) & (resumes == 0)
        wanted = np.where(resumes > 0, resumes, starts)
        cursors = torch.index_select(self.cursor, 0, step.slots[:count]).cpu().numpy()
        wrong = np.flatnonzero(~fresh & (cursors[:, 0] != wanted))
        if not wrong.size:
            return
        # The third element is the request id, not the row index: the checkpoint
        # block table is addressed in the batch's own row space, which is not
        # this step's. Handing over the step row read another request's block
        # ids (measured: a store wrote units 14..21 and the restore read
        # 192..185 for what should have been the same checkpoint).
        rows = [
            (
                int(step.requests[int(i)].slot),
                int(wanted[int(i)]),
                step.requests[int(i)].request_id,
            )
            for i in wrong
        ]
        try:
            self.checkpoint_restore(rows)
        except Exception:
            logger.warning("DeepSeek-V4.1 checkpoint restore failed", exc_info=True)

    def _report_stale_state(self, cursors, starts, requests, fresh):
        """The contract, with vLLM's synthetic warmup rows left out.

        Registering the checkpoint layers makes the model hybrid, and vLLM
        warms its SSM groups with `_warmup_N_` requests at position 2, through
        slots nothing wrote, discarding the output; without this the engine
        dies before serving its first request. Keyed on vLLM's own naming, so
        a rename brings the contract back rather than silencing it.
        """
        warmup = np.fromiter(
            (_is_vllm_warmup_request(r) for r in requests[: len(fresh)]),
            dtype=bool,
            count=len(fresh),
        )
        super()._report_stale_state(cursors, starts, requests, fresh | warmup)

    def _allocate_buffers(self, sizes, device):
        # vLLM owns the allocation. Consume its budgeted slab once, then expose
        # one tensor per source with the same layout as native allocations.
        _, views = cut_slab(lambda n: self._allocate_backing(n, device), sizes)
        return views

    def _allocate_backing(self, size, device):
        """The slab, trimmed and zeroed to core's contract.

        The arena has to behave exactly like the `torch.zeros` it replaces:
        flat uint8, contiguous, on this cache's device, zeroed, and exactly
        `size` elements. The trim is not an optimization -- every region is a
        `view` with its own strides, and a longer tail does not divide. What
        it drops is the rounding slack of a STATE tail bought in whole pages,
        under one page of a pool that holds tens of thousands.
        """
        backing = self._external_backing
        if not isinstance(backing, torch.Tensor):
            raise TypeError("An external CSA2 backing must be a tensor")
        if backing.dtype != torch.uint8 or backing.dim() != 1:
            raise ValueError("An external CSA2 backing must be flat uint8")
        if not backing.is_contiguous():
            raise ValueError("An external CSA2 backing must be contiguous")
        # Where `torch.zeros(device=device)` would have put it -- an index-less
        # `cuda` means the current device, which is what vLLM hands down in
        # `device_config.device`, and comparing that to a tensor's
        # always-indexed `.device` would never match.
        resolved = torch.empty(0, device=device).device
        if backing.device != resolved:
            raise ValueError(
                f"An external CSA2 backing on {backing.device} cannot back a "
                f"cache on {resolved}"
            )
        if backing.numel() < size:
            raise ValueError(
                f"An external CSA2 backing of {backing.numel()} bytes is short "
                f"of the {size} this geometry needs"
            )
        arena = backing[:size]
        # Core's own allocation is zeroed; the cursor reset and every cold read
        # assume it, and a reused slab is not.
        arena.zero_()
        return arena


# ---------------------------------------------------------------------------
# Attention: a capture break over a copy of the forward
# ---------------------------------------------------------------------------
# `eager_break_during_capture` ends a capture segment at the decorated call
# and resumes a new one after it. V4.1 needs that around attention because
# its kernels are launched with per-step host values -- the batch's longest
# KV extent among them -- which a capture freezes at whatever length it
# recorded while every later decode step grows past it.
#
# The decorator also requires the broken-out region to write through a
# caller-owned buffer: a fresh tensor hands back a different address on every
# replay while the captured segments after it still point at the first.
#
# Both of those are facts about this frontend, so the region lives here as a
# copy of `Attention.forward` rather than as a split in the shared model.
# What that copy must track is `atom/models/deepseek_v41/attention.py` --
# `tests/test_vllm_deepseek_v41_attention_copy.py` fails when core's
# version moves, which is the only warning available for a copy whose drift
# is arithmetic rather than a crash.
#
# The region is wide on purpose. Upstream keeps a narrow one for model runner
# V2 and a wide one for V1, because V1's piecewise capture produces garbage
# with the narrow region (vllm #51430): the attention input preparation stays
# inside the graph and the replay reuses it. Wide is correct under both.

_EAGER_BREAK_MARKER = "_atom_v41_eager_break_applied"


def _attn_out_buffer(self, hidden):
    """The buffer the broken-out region writes its rows into.

    Every leading dimension of `hidden`, not just the first: ATOM hands this
    layer `[batch, tokens, dim]` where upstream's native V4.1 gets
    `[tokens, dim]`, so `hidden.shape[0]` is the batch and sizing from it
    yields one row per sequence instead of one per token.
    """
    return torch.empty(
        (*hidden.shape[:-1], self.heads, self.head_dim),
        dtype=hidden.dtype,
        device=hidden.device,
    )


def _attend_block(
    self,
    attn_out,
    hidden,
    hidden_scale,
    cache,
    _step,
    rope,
    queries,
    hidden_fp8=None,
    hidden_scale_dtype=None,
    attn_out_scale=None,
    *,
    fused=False,
):
    """Everything from the compressor fork to the attention rows, in place.

    Reads the step from the cache, not from its argument: the decorator binds
    this call's arguments when the graph is recorded and reruns no host code
    to rebind them, so an argument would hold the capture's step on every
    replay. The cache outlives every step and `begin_step` leaves the current
    one on it. `_step` is the fallback for the window before a pool is bound.

    `hidden_scale_dtype` is set when `_forward` passed the scale as a uint8
    view; the scale is viewed back to it here. `fused` explicitly selects
    MXFP8 output and requires both `attn_out` and `attn_out_scale`; the latter
    crosses the capture break as uint8. A fused step with no requests zeros
    the data, writes unit scales and returns before launching attention.
    """
    if hidden_scale_dtype is not None:
        hidden_scale = hidden_scale.view(hidden_scale_dtype)
    step = getattr(cache, "current_step", None) or _step
    if fused:
        assert attn_out is not None and attn_out_scale is not None
    else:
        assert attn_out_scale is None
    if fused and not step.requests:
        self._zero_mxfp8(attn_out, attn_out_scale)
        return
    compressed = self._fork_compress(hidden, cache, step, rope)
    # Auxiliary readers keep BF16; QKV can reuse the preceding MHC quantization.
    q_lora, kv_pre = self.project_qkv(
        hidden if hidden_fp8 is None else hidden_fp8, hidden_scale
    )
    if fused:
        # The norm/window write precedes the scorer's fork; it writes the ring,
        # while the compressor and scorer use their arena and index planes.
        qr, qr_scale, kv, window_kv = cache.norm_rope_quant_window(
            self.spec.layer_id, self.qk_norm, q_lora, kv_pre, rope, step
        )
    else:
        qr, qr_scale, kv_normed = self.qk_norm(q_lora, kv_pre)
    self._fork_select(hidden, qr, qr_scale, cache, step, rope, compressed=compressed)
    if queries is not None:
        qr, qr_scale = queries.take(qr, qr_scale)
    query = self.wq_b(qr, x_scale=qr_scale).unflatten(-1, (self.heads, self.head_dim))
    # On the unfused path, one launch for both rotations, KV FP8 bytes and, where a
    # decode allows it, the window write. `window_kv` is what is left for
    # `write_window` below, which is nothing when that fold happened. The
    # unfused FP8 attention reads MXFP8 Q (`query_fp8`); fused attention takes BF16 Q.
    a8w4, query_fp8 = False, None
    if not fused:
        a8w4 = self._use_a8w4_attention(query, cache)
        query_fp8 = cache.query_fp8(query, a8w4=a8w4)
        if queries is None:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, query, kv_normed, rope, step, query_fp8, a8w4=a8w4
            )
        else:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, None, kv_normed, rope, step, a8w4=a8w4
            )
            cache.rotate_query(query, rope, queries.positions, query_fp8)
    # A forked compressor was already waited at the scorer, on whichever
    # stream that ran; joining it again costs one wait and keeps one rule.
    join_stream(self.index_stream, self.compress_stream)
    prefix, prefix_indptr, second, second_indptr = (
        cache.attention_indices(self.spec, step, a8w4=a8w4)
        if queries is None
        else queries.indices(cache, self.spec, a8w4=a8w4)
    )
    flat_query = query.flatten(0, 1)
    pool = cache.main_view(self.spec.kv_owner)
    if cache.packed and not a8w4:
        pool = (pool, cache.ring_view(self.spec.layer_id))
    kwargs = {"out": flat_query}
    if fused:
        attend = fused_sparse_attn_v41_paged_2src
        attending = flat_query
        kwargs = {
            "rope": rope,
            "positions": (
                cache.rope_positions(step) if queries is None else queries.positions
            ),
            "out": attn_out,
            "out_scale": attn_out_scale.view(torch.float8_e8m0fnu),
        }
    elif query_fp8 is not None:
        attend = sparse_attn_v41_paged_2src
        attending = tuple(part.flatten(0, 1) for part in query_fp8)
        if a8w4:
            kwargs["pool_scale_dtype"] = torch.float8_e4m3fn
    elif cache.kv_fp8:
        attend = sparse_attn_v41_paged_2src_bf16
        attending = flat_query
    else:
        attend = packed_prefill if cache.packed else sparse_attn_v4_paged_2src
        attending = flat_query
    if step.decode:
        cache.write_window(self.spec.layer_id, window_kv, step)
        if cache.packed and not a8w4:
            output = packed_decode(
                flat_query,
                pool,
                prefix,
                prefix_indptr,
                self.attn_sink,
                self.softmax_scale,
            )
        else:
            # The window, this step's rows included, is read through the
            # ring: the second source, beside the selection in the pool.
            output = attend(
                attending,
                pool,
                prefix,
                prefix_indptr,
                cache.ring_view(self.spec.layer_id),
                second,
                second_indptr,
                self.attn_sink,
                self.softmax_scale,
                **kwargs,
            )
    else:
        output = attend(
            attending,
            pool,
            prefix,
            prefix_indptr,
            kv if cache.kv_fp8 or a8w4 else kv.flatten(0, -2),
            second,
            second_indptr,
            self.attn_sink,
            self.softmax_scale,
            **kwargs,
        )
        # Preserve the prior ring until every query has consumed its prefix.
        cache.write_window(self.spec.layer_id, window_kv, step)
    if fused:
        # AITER wrote both caller-owned planes; neither may be rebound on replay.
        return
    flat_out = attn_out.flatten(0, 1)
    # `out=` is a request, not a guarantee: these kernels are shared with
    # V4 and may answer in a buffer of their own, and the decode pair is
    # not offered one at all. A broken-out region has to write through the
    # caller's buffer to be one, so an answer that landed elsewhere is
    # copied in rather than ignored.
    rows = output.view_as(query).flatten(0, 1)
    if rows.data_ptr() != flat_out.data_ptr():
        flat_out.copy_(rows)


def _forward(
    self, hidden, hidden_scale, cache, step, rope, queries=None, *, hidden_fp8=None
):
    """`Attention.forward` with its attention half inside a capture break."""
    fused = hasattr(self, "_use_fused_attention") and self._use_fused_attention(
        hidden, cache, rope
    )
    scale_view_kwargs = {}
    if fused:
        leading_shape = (
            hidden.shape[:-1]
            if queries is None
            else torch.Size((*hidden.shape[:-2], queries.rows.numel()))
        )
        attn_out, attn_out_scale = self._fused_output_buffers(
            leading_shape.numel(), hidden.device
        )
        # E8M0 output scales obey the same weak-ref restriction as input scales.
        scale_view_kwargs["attn_out_scale"] = attn_out_scale.view(torch.uint8)
    else:
        attn_out = _attn_out_buffer(self, hidden)
    # The break weak-refs every argument through a stable-ABI op that refuses
    # float8_e8m0fnu ("Not yet supported ScalarType 44"), the MX scale the
    # fused MHC quant hands QKV. The scale crosses as a uint8 view of the same
    # bytes, so the weak ref still points at the caller's buffer on replay.
    if hidden_scale is not None and hidden_scale.dtype == torch.float8_e8m0fnu:
        scale_view_kwargs["hidden_scale_dtype"] = hidden_scale.dtype
        hidden_scale = hidden_scale.view(torch.uint8)
    type(self)._atom_v41_attend_block(
        self,
        attn_out,
        hidden,
        hidden_scale,
        cache,
        step,
        rope,
        queries,
        hidden_fp8,
        fused=fused,
        **scale_view_kwargs,
    )
    if fused:
        return self._project_quantized_out(
            attn_out, attn_out_scale, leading_shape, hidden.dtype
        )
    return self._project_out(
        attn_out,
        rope,
        cache.rope_positions(step) if queries is None else queries.positions,
    )


def apply_v41_eager_break(
    graphs_enabled: bool, attention_cls: type | None = None
) -> bool:
    """Install the broken-out forward on `Attention` (or an extension-swapped
    `attention_cls`). Idempotent.

    `graphs_enabled` is the deployment's effective setting, not the breakable
    flag: vLLM turns that flag on for V4.1 on ROCm by itself, so keying on it
    installed this forward -- and the extra attention-output buffer it writes
    through -- on eager runs too, where there is no capture to work around and
    the copy is pure cost an eager baseline then measures.
    """
    if not graphs_enabled:
        return False
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    except ImportError:
        return False

    if attention_cls is None:
        from atom.models.deepseek_v41.attention import Attention as _NativeAttn

        attention_cls = _NativeAttn
    else:
        _native_mod = sys.modules.get("atom.models.deepseek_v41.attention")
        _NativeAttn = getattr(_native_mod, "Attention", None)

    if (
        _EAGER_BREAK_MARKER in attention_cls.__dict__
        or attention_cls.forward is _forward
        or attention_cls.forward
        is getattr(attention_cls, "_atom_v41_eager_break_fn", None)
    ):
        return False

    is_native_forward = (
        _NativeAttn is not None
        and attention_cls is _NativeAttn
        and attention_cls.forward.__module__ == _NativeAttn.__module__
        and attention_cls.forward.__qualname__ == f"{_NativeAttn.__qualname__}.forward"
    )
    if is_native_forward:
        wrapped = eager_break_during_capture(_attend_block)
        if wrapped is _attend_block:
            # The decorator reads `VLLM_USE_BREAKABLE_CUDAGRAPH` when it is
            # applied and hands the function straight back when breaks are off.
            # Core's own forward stays installed, which is right: with no break
            # there is no frozen argument to work around and no buffer to fill.
            return False
        attention_cls._atom_v41_attend_block = wrapped
        attention_cls.forward = _forward
    else:
        orig_forward = attention_cls.forward

        def _run_custom_forward(
            self,
            out,
            hidden,
            hidden_scale,
            cache,
            _step,
            rope,
            queries,
            hidden_fp8,
            *,
            hidden_scale_dtype=None,
        ):
            if hidden_scale_dtype is not None:
                hidden_scale = hidden_scale.view(hidden_scale_dtype)
            step = getattr(cache, "current_step", None) or _step
            res = orig_forward(
                self,
                hidden,
                hidden_scale,
                cache,
                step,
                rope,
                queries,
                hidden_fp8=hidden_fp8,
            )
            out.copy_(res)

        wrapped = eager_break_during_capture(_run_custom_forward)
        if wrapped is _run_custom_forward:
            return False

        def _custom_forward(
            self,
            hidden,
            hidden_scale,
            cache,
            step,
            rope,
            queries=None,
            *,
            hidden_fp8=None,
        ):
            out_shape = (
                hidden.shape
                if queries is None
                else (*hidden.shape[:-2], queries.rows.numel(), hidden.shape[-1])
            )
            out = torch.empty(out_shape, dtype=hidden.dtype, device=hidden.device)
            scale_view_kwargs = {}
            if hidden_scale is not None and hidden_scale.dtype == torch.float8_e8m0fnu:
                scale_view_kwargs["hidden_scale_dtype"] = hidden_scale.dtype
                hidden_scale = hidden_scale.view(torch.uint8)
            wrapped(
                self,
                out,
                hidden,
                hidden_scale,
                cache,
                step,
                rope,
                queries,
                hidden_fp8,
                **scale_view_kwargs,
            )
            return out

        attention_cls._atom_v41_custom_forward = wrapped
        attention_cls._atom_v41_eager_break_fn = _custom_forward
        attention_cls.forward = _custom_forward

    setattr(attention_cls, _EAGER_BREAK_MARKER, True)
    logger.info(
        "ATOM plugin: DeepSeek-V4.1 attention (%s) runs in an eager break, so a "
        "capture does not freeze its per-step launch bounds.",
        attention_cls.__qualname__,
    )
    return True


# ---------------------------------------------------------------------------
# Engram staging: keep the prefetch overlapped across capture segments
# ---------------------------------------------------------------------------
# Core forks a side stream for the Engram gather and joins it per layer,
# lazily -- `consume` waits on that layer's event where the layer needs its
# rows. The fork therefore spans the forward, which collides with vLLM's
# breakable CUDA graph twice:
#
#     hipErrorStreamCaptureUnjoined    a segment ended with work still on the
#                                      forked stream
#     hipErrorStreamCaptureIsolation   a captured stream waited on an event
#                                      recorded off-capture
#
# The answer is not to stop forking. vLLM's own DeepSeek-V4.1 keeps its side
# stream and puts the orderings in eager breaks instead -- `_start_prefetch`
# and `_finish_prefetch` in `vllm/models/deepseek_v41/nvidia/engram.py` are
# both decorated, under the comment "Eager boundaries let the lookup span
# piecewise graph segments." A break ends the current segment, runs the call
# eagerly on the capture stream and starts a fresh one, so the wait is issued
# where no segment owns it and the lookup keeps running across the ones that
# follow.
#
# An earlier version stood the fork down instead, issuing the gather on the
# compute stream. That was correct and cost the overlap between a largely-UVA
# gather and the layers consuming it -- a cost upstream does not pay, and one
# this had no measurement for.


def _eager_break(fn):
    """vLLM's capture break, or `fn` unchanged where there is none."""
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    except ImportError:
        return fn
    return eager_break_during_capture(fn)


class VllmEngramStaging(EngramStaging):
    """`EngramStaging` with its stream orderings inside eager breaks.

    The three methods below are copies of core's, split at the points a
    capture break has to sit. Copies rather than seams in core, because every
    one of these boundaries is a fact about vLLM's breakable capture and about
    nothing else -- the flow they reproduce is the same flow, and a core that
    carried hooks for it would carry them for one caller.

    What a capture break buys here: a segment that ends with work still on a
    forked stream is refused (`hipErrorStreamCaptureUnjoined`), and a captured
    stream waiting on an event recorded off-capture is refused too
    (`hipErrorStreamCaptureIsolation`). Issuing the fork and the two waits
    inside breaks puts each where no segment owns it.

    The fork is kept, not stood down. The overlap between a largely-UVA gather
    and the layers consuming it is the whole point of the side stream, and
    upstream's own V4.1 keeps it for the same reason; standing it down also
    works and costs exactly that.
    """

    # `_prefetch` is broken out as well as the waits. An earlier version broke
    # only the waits, on the reasoning that this path always forks outside the
    # forward -- the metadata builder stages the step before the model is
    # called. It does not always: when the proxy pool is not bound yet, which
    # is the case for the dummy batches a capture runs, `v41_stage_step`
    # stages from inside the forward, so the fork opens inside a segment and
    # the segment ends with it open. Measured, that reasoning cost a boot:
    # 8 x hipErrorStreamCaptureUnjoined. Upstream decorates its own
    # `_start_prefetch` for the same reason.
    def start(self, width):
        self._vllm_prefetch_joined = False
        self._snapshot(width)
        # Past the fork on purpose: the side stream reads the snapshot, not
        # the cursor, so the cursor may be advanced before the gather runs.
        self._advance_cursor(width)
        self._prefetch(width)

    def consume(self, layer, width):
        host = self.host
        # FULL preparation already joined outside the graph. Repeating even
        # that satisfied external-event wait inside ordinary capture is invalid.
        if not getattr(self, "_vllm_prefetch_joined", False):
            self._await_layer(self.done[layer])
        if host._tp_group is not None and self.collective is None:
            out = self._rows(width)[host.layer_ids.index(layer)]
            out = host._tp_group.all_gather(out, use_custom=True, dim=1)
            out = out[:, : host.embed_width]
            host.buffers[layer].gpu[:width].copy_(out)

    def join(self):
        # Close the fork even if a partial forward did not consume every layer.
        if not getattr(self, "_vllm_prefetch_joined", False):
            self._await_fork()
            self._vllm_prefetch_joined = True


def _prefetch(self, width):
    """Fork, and issue every layer's lookup on the stream that results.

    The fork and the lookups belong to one segment, and `_snapshot` /
    `_advance_cursor` must stay outside it -- they write state a break would
    otherwise re-run on every replay, which would advance the cursor twice.
    """
    host = self.host
    compute = torch.cuda.current_stream(host.device)
    # Get the parent BEFORE entering the guard: waiting on ourselves would
    # neither order the inputs nor join the graph capture.
    self.stream.wait_stream(compute)
    with torch.cuda.stream(self.stream):
        # Uncapped grid (no `side_programs`): this path forks on every step,
        # decode included, and the cap is measured only for core's prefill fork.
        self._lookup(width)


def _await_layer(self, event) -> None:
    """Order the compute stream behind one layer's prefetch."""
    torch.cuda.current_stream(self.host.device).wait_event(event)


def _await_fork(self) -> None:
    """Order the compute stream behind every outstanding lookup."""
    torch.cuda.current_stream(self.host.device).wait_stream(self.stream)


VllmEngramStaging._prefetch = _eager_break(_prefetch)
VllmEngramStaging._await_layer = _eager_break(_await_layer)
VllmEngramStaging._await_fork = _eager_break(_await_fork)


_STAGING_MARKER = "_atom_v41_vllm_staging"


def install_vllm_engram_staging() -> None:
    """Put this path's staging on `EngramStaging` itself. Idempotent.

    Installed on the class rather than chosen through a registry, so core
    keeps no hook for picking one: the Engram runtime builds `EngramStaging`
    the way it always did, and this process has replaced the three methods
    whose boundaries vLLM's capture cares about.
    """
    if getattr(EngramStaging, _STAGING_MARKER, False):
        return
    for name in (
        "start",
        "consume",
        "join",
        "_prefetch",
        "_await_layer",
        "_await_fork",
    ):
        setattr(EngramStaging, name, getattr(VllmEngramStaging, name))
    setattr(EngramStaging, _STAGING_MARKER, True)
