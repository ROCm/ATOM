# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Startup profiling of real V4 attention with a small, temporary KV pool."""

import logging
import math
from array import array

import numpy as np
import torch

from atom.model_engine.block_manager import draft_kv_lookahead
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.mixed_budget import (
    decode_seats,
    max_schedulable_decode,
    prefill_floor,
)
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import Sequence, SequenceType

logger = logging.getLogger("atom")


class _ProfileTokens:
    """Read-only zero history; materialize only the scheduled token window."""

    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return array("i", [0]) * len(range(*index.indices(self.length)))
        if not -self.length <= index < self.length:
            raise IndexError(index)
        return 0


def mixed_profile_shapes(
    token_budget: int, max_seqs: int, width: int, max_model_len: int
):
    """Cover prefill-heavy, balanced and decode-heavy token layouts."""
    if max_seqs < 2 or token_budget <= width:
        return []
    floor = prefill_floor(token_budget)
    decodes = {
        1,
        min(max_seqs - 1, max(1, token_budget // (2 * width))),
        decode_seats(token_budget, max_seqs, width, prefill=floor),
        # A short prefill leaves its unused token budget to more decode rows.
        decode_seats(token_budget, max_seqs, width),
    }
    return [
        (min(token_budget - n * width, (max_seqs - n) * max_model_len), n, width)
        for n in sorted(decodes)
        if n > 0
    ]


def dp_decode_profile_shapes(
    decode_bs: int, width: int, head_max_tokens: int, tbo_decode: bool = False
):
    """DP-unified pure-decode probes: the maximum schedulable decode and, when
    the DP-sharded head's token bound sends that one to the replicated head,
    also the largest decode the sharded head still runs (its exchange buffers
    grow with the tokens, so that is the sharded head's peak).

    ``head_max_tokens`` is the bounded head's `ParallelLMHead.dp_head_max_tokens`
    (0: no bounded sharded head, or one that never shards). ``tbo_decode``:
    decode TBO pads an odd request count off the graph ladder up by one
    (`ForwardMode.decide`), and these probes run before graph capture, so an
    odd count would be padded past the bound; the probe is rounded down to an
    even count instead."""
    if not decode_bs:
        return []
    shapes = [(0, decode_bs, width)]
    at_bound = head_max_tokens // width
    if tbo_decode:
        at_bound -= at_bound % 2
    if 0 < at_bound < decode_bs:
        shapes.append((0, at_bound, width))
    return shapes


def dp_head_max_tokens(model) -> int:
    """The largest DP-sharded head token bound of ``model``'s `ParallelLMHead`s
    (0: none). An unbounded head (None) needs no at-bound probe: the maximum
    decode already takes it. The warmup calibration has set the bound by now
    (`ModelRunner._maybe_warmup` runs it before `warmup_model` and the memory
    profile)."""
    from atom.model_ops.embed_head import ParallelLMHead

    bounds = (
        m.dp_head_max_tokens for m in model.modules() if isinstance(m, ParallelLMHead)
    )
    return max((b for b in bounds if b is not None), default=0)


def _pp_group():
    from aiter.dist.parallel_state import get_pp_group

    return get_pp_group()


def dp_head_probe_bound(runner) -> int:
    """`dp_head_max_tokens` agreed over the PP stages, for the DP decode
    probes of the warmup and the mixed profile. Only the last stage holds the
    head, but every stage runs the same forwards (they pass activations on),
    so a stage without it takes the last stage's bound (a MAX all-reduce over
    the PP group; collective: every stage calls it at the same point)."""
    bound = dp_head_max_tokens(runner.model)
    if runner.config.pipeline_parallel_size <= 1:
        return bound
    t = torch.tensor([bound], dtype=torch.int64, device=runner.device)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MAX, group=_pp_group().device_group
    )
    return int(t.item())


def dp_decode_probe_shapes(runner):
    """The DP-unified pure-decode probes run before KV sizing ->
    ``[(0, requests, width), ...]``; [] without DP.

    The one owner for both KV-sizing paths, `ModelRunner.warmup_model` and
    the mixed memory profile (`_profile_shapes`), so they cannot disagree:
    the largest schedulable decode (`max_schedulable_decode`) and the
    sharded head's at-bound probe (`dp_decode_profile_shapes`), at the
    PP-agreed bound (`dp_head_probe_bound`, a collective over the PP group:
    every stage calls this at the same point), rounded for decode TBO."""
    if runner.config.parallel_config.data_parallel_size <= 1:
        return []
    decode_bs, width = max_schedulable_decode(runner)
    return dp_decode_profile_shapes(
        decode_bs,
        width,
        dp_head_probe_bound(runner),
        tbo_decode=runner.config.enable_tbo_decode,
    )


def _profile_spec_tokens(runner):
    drafter = getattr(runner, "drafter", None)
    return 0 if drafter is None else drafter.mtp_k


def mixed_profile_intermediate_shapes(token_budget, max_seqs, width, max_model_len):
    """Bounded intermediate splits near the token limit."""
    if max_seqs < 2 or token_budget <= width or max_model_len < 1:
        return []
    # Sample at most sixteen decode token counts between the extrema. Segment
    # workspaces can peak here; charge each request its full scheduled width.
    stride = max(1, 16 // width)
    max_decode = min(max_seqs - 1, (token_budget - 1) // width, 16 * stride)
    prefill = min(
        token_budget - max_decode * width,
        (max_seqs - max_decode) * max_model_len,
    )
    counts = sorted({*range(stride, max_decode + 1, stride), max_decode})
    return [(prefill, 0, width)] + [(prefill, n, width) for n in counts]


def _profile_lookahead(runner):
    spec = runner.config.speculative_config
    return draft_kv_lookahead(
        _profile_spec_tokens(runner),
        block_drafter=spec is not None and spec.use_dspark(),
    )


def _batch(runner, prefill_tokens, decode_seqs, width, *, long_context):
    """Valid addresses, with shared read-only zero pages for old KV history.

    Current writes receive private pages and state slots. History values do
    not affect allocation sizes, so they need no model-length KV allocation.
    """
    config = runner.config
    block = runner.block_size
    full_q = _profile_spec_tokens(runner) + 1
    lookahead = _profile_lookahead(runner)
    max_len = config.max_model_len - lookahead
    prefill_lens = []
    while prefill_tokens:
        n = min(prefill_tokens, max_len)
        prefill_lens.append(n)
        prefill_tokens -= n
    lengths = prefill_lens + [width] * decode_seqs
    if len(lengths) > config.max_num_seqs:
        raise ValueError("mixed profile exceeds max_num_seqs")
    seqs = {}
    next_page = 1
    slots_per_req = runner.pool_plan.entries_per_req[STATE_SLOT_CLASS]
    for row, n in enumerate(lengths):
        prefill = row < len(prefill_lens)
        # One row in each segment reaches the context limit. Keep the other
        # histories short: replaying max_seqs * max_model_len keys is needless
        # work for a profile. Query/sequence counts stay at their full shapes;
        # the decode logits plane is already persistent and in the baseline.
        long_row = long_context and row in (0, len(prefill_lens))
        context = max_len if long_row else min(max_len, max(n, 8192))
        seq = Sequence([0], block_size=block, has_per_req_cache=True)
        seq.token_ids = _ProfileTokens(context)
        seq.num_tokens = seq.num_prompt_tokens = seq.num_finalized_tokens = context
        seq.type = SequenceType.PREFILL if prefill else SequenceType.DECODE
        seq.num_cached_tokens = context - n if prefill else context - full_q
        seq.state_slots = list(range(row * slots_per_req, (row + 1) * slots_per_req))
        n_pages = math.ceil((context + lookahead) / block)
        # At most n + width tokens can write, including a partial first page.
        write_tokens = n if prefill else full_q
        write_pages = min(n_pages, math.ceil((write_tokens + lookahead) / block) + 1)
        seq.block_table = [0] * (n_pages - write_pages) + list(
            range(next_page, next_page + write_pages)
        )
        next_page += write_pages
        seqs[seq.id] = seq
    batch = ScheduledBatch(
        seqs,
        lengths,
        sum(lengths),
        total_tokens_num_prefill=sum(prefill_lens),
        total_tokens_num_decode=decode_seqs * width,
        total_seqs_num=len(lengths),
        total_seqs_num_prefill=len(prefill_lens),
        total_seqs_num_decode=decode_seqs,
        num_spec_step=full_q - 1 if decode_seqs else 0,
        scheduled_spec_decode_tokens={
            s.id: np.zeros(full_q - 1, dtype=np.int32)
            for s in seqs.values()
            if s.type is SequenceType.DECODE
        },
        is_final_chunk=[True] * len(prefill_lens) + [False] * decode_seqs,
    )
    return batch, next_page


def _prime_shapes(runner):
    """The mixed layouts and DP-unified decode used by profiling and priming."""
    width = _profile_spec_tokens(runner) + 1
    # q=1 can fit more requests than full-width verification. DSpark still
    # proposes K drafts per request, so that is a different workspace maximum.
    shapes = [
        shape
        for q in sorted({1, width}, reverse=True)
        for shape in mixed_profile_shapes(
            runner.warmup_max_tokens(),
            runner.config.max_num_seqs,
            q,
            runner.config.max_model_len - _profile_lookahead(runner),
        )
    ]
    if runner.config.parallel_config.data_parallel_size > 1:
        # Cover DP-unified pure decode at its maximum schedulable row count,
        # charging each request its complete scheduled draft span. This also
        # profiles the DP-sharded head when its own eligibility checks pass.
        decode_bs, decode_width = max_schedulable_decode(runner)
        if decode_bs:
            shapes.append((0, decode_bs, decode_width))
    return shapes


def _profile_shapes(runner):
    """Unique workspace probes, including intermediate splits without DPA."""
    width = _profile_spec_tokens(runner) + 1
    intermediate = mixed_profile_intermediate_shapes(
        runner.warmup_max_tokens(),
        runner.config.max_num_seqs,
        width,
        runner.config.max_model_len - _profile_lookahead(runner),
    )
    # Each shape runs once. Repeating mixed shapes between decode steps only
    # measures discarded allocation history; it adds no new workspace probe.
    decode = [(0, n, q) for _, n, q in intermediate if n]
    # The DP decode probes, the sharded head's at-bound one included, are
    # memory profiling only: serving-cache priming does not replay them.
    return list(
        dict.fromkeys(
            [
                *_prime_shapes(runner),
                *intermediate,
                *decode,
                *dp_decode_probe_shapes(runner),
            ]
        )
    )


def _can_prime_mixed_cache(runner):
    return runner.config.enable_mixed_prefill_decode and runner.config.max_num_seqs >= 2


def _run_synthetic_sequence(runner, shapes, on_step, *, long_context, pages):
    """Execute the same allocation history for budgeting and serving priming."""
    config = runner.config
    original = (config.enable_tbo, config.enable_tbo_decode)
    # A decode-only DP peer can veto splitting at the same token budget.
    # Retain both modes' cache in one history, for profiling and serving alike.
    modes = (original, (False, False)) if any(original) else (original,)
    try:
        for flags in modes:
            config.enable_tbo, config.enable_tbo_decode = flags
            logger.info(
                "mixed allocation sequence: tbo=%s steps=%d", flags, len(shapes)
            )
            for i, shape in enumerate(shapes):
                batch, needed = _batch(runner, *shape, long_context=long_context)
                if needed > pages:
                    raise RuntimeError(
                        f"mixed profile needs {needed} pages, allocated {pages}"
                    )
                runner.tokenID_processor.clean()
                torch.cuda.reset_peak_memory_stats()
                runner.forward(batch)
                torch.cuda.synchronize()
                on_step(i, shape, batch)
                del batch
    finally:
        config.enable_tbo, config.enable_tbo_decode = original


def _clear_synthetic_state(runner):
    # Drain copies before dropping the generations the first real decode reads.
    torch.cuda.synchronize()
    runner.tokenID_processor.clean()
    drafter = getattr(runner, "drafter", None)
    if drafter is not None and drafter.verify_scheduler is not None:
        drafter.verify_scheduler.ell_by_req = {}


@torch.inference_mode()
def profile_mixed_memory(runner) -> tuple[int, int]:
    """Return (torch budget excluding scratch KV, non-torch peak) in bytes.

    This runs before graph capture or request admission, on every TP/DP rank.
    Unlike dummy warmup it executes attention, compressors, MoE and the draft.
    """
    width = _profile_spec_tokens(runner) + 1
    shapes = _profile_shapes(runner)
    if not shapes:
        return torch.cuda.max_memory_allocated(), 0
    # A single DP request still needs its long-context decode workspace probed,
    # even though no mixed batch can run and no serving cache will be primed.
    long_phase = "priming_cache" if _can_prime_mixed_cache(runner) else "context_probes"
    prime_shapes = _prime_shapes(runner)
    # Prefill paged-index metadata grows with context and remains live during
    # the decode segment. Probe that combination at intermediate splits too.
    long_probes = [shape for shape in shapes if shape[0] and shape not in prime_shapes]
    sequences = [
        ("workspace_probes", False, shapes),
        ("workspace_probes", True, long_probes),
        (long_phase, True, prime_shapes),
    ]
    # The pure-decode bound can exceed the DP-divided prefill warmup budget.
    # Size private writes from the actual probes, including full-width drafts.
    write_tokens = max(prefill + n_decode * width for prefill, n_decode, _ in shapes)
    pages = (
        math.ceil(
            (write_tokens + runner.max_bs * _profile_lookahead(runner))
            / runner.block_size
        )
        + 2 * runner.max_bs
        + 1
    )
    baseline_peak = torch.cuda.max_memory_allocated()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    max_workspace = 0
    retained_workspace = 0
    max_reserved_workspace = 0
    max_non_torch = 0
    with runner.attn_metadata_builder.temporary_profile_cache(pages):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        fixed = torch.cuda.memory_allocated()
        metrics = runner.gpu_forward_metrics
        runner.gpu_forward_metrics = None
        dispatch = getattr(runner, "dispatch_metrics", None)
        runner.dispatch_metrics = None
        try:
            for phase, long_context, sequence in sequences:
                if phase == "priming_cache":
                    # Start each allocation history from an empty free cache,
                    # then retain cached blocks throughout that sequence.
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                logger.info(
                    "mixed allocation profile: phase=%s steps=%d", phase, len(sequence)
                )

                def measure_step(i, shape, batch, *, long_context=long_context):
                    nonlocal max_workspace, max_reserved_workspace, max_non_torch
                    prefill, n_decode, q = shape
                    allocated = torch.cuda.max_memory_allocated()
                    reserved = torch.cuda.max_memory_reserved()
                    free, total = torch.cuda.mem_get_info()
                    max_non_torch = max(
                        max_non_torch,
                        total - free - torch.cuda.memory_reserved(),
                    )
                    # Budget live allocations, excluding the synthetic KV pool.
                    # Track historical reservations separately; only the cache
                    # left by the priming sequence is charged below.
                    max_workspace = max(max_workspace, allocated - fixed)
                    max_reserved_workspace = max(
                        max_reserved_workspace, reserved - fixed
                    )
                    logger.info(
                        "mixed memory profile: prefill=%d decode=%dx%d "
                        "long_context=%s max_context=%d "
                        "total_context=%d "
                        "workspace_peak=%.2f GiB reserved_workspace=%.2f GiB",
                        prefill,
                        n_decode,
                        q,
                        long_context,
                        max(batch.context_lens),
                        sum(batch.context_lens),
                        (allocated - fixed) / (1 << 30),
                        (reserved - fixed) / (1 << 30),
                    )

                _run_synthetic_sequence(
                    runner,
                    sequence,
                    measure_step,
                    long_context=long_context,
                    pages=pages,
                )
                if phase == "priming_cache":
                    # This is the same ordered pass that primes serving KV.
                    # Its retained cache consumes physical memory too. Charge
                    # it, but not the discarded workspace-probe history.
                    retained_workspace = max(0, torch.cuda.memory_reserved() - fixed)
        finally:
            runner.gpu_forward_metrics = metrics
            runner.dispatch_metrics = dispatch
            _clear_synthetic_state(runner)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    logger.info(
        "mixed memory profile complete: temporary KV released; "
        "resident_delta=%.2f GiB workspace_budget=%.2f GiB non_torch_peak=%.2f GiB "
        "live_workspace_peak=%.2f GiB retained_workspace=%.2f GiB "
        "reserved_workspace_peak=%.2f GiB (diagnostic only)",
        (torch.cuda.memory_allocated() - baseline) / (1 << 30),
        max(max_workspace, retained_workspace) / (1 << 30),
        max_non_torch / (1 << 30),
        max_workspace / (1 << 30),
        retained_workspace / (1 << 30),
        max_reserved_workspace / (1 << 30),
    )
    return (
        max(baseline_peak, baseline + max(max_workspace, retained_workspace)),
        max_non_torch,
    )


@torch.inference_mode()
def warmup_mixed_cache(runner) -> bool:
    """Prime maximum eager shapes on serving KV, before graph capture.

    Allocating KV first keeps long-lived KV tensors from splitting the large
    blocks primed here. Capture retains these blocks for subsequent requests.
    Synthetic writes are cleared in place; no temporary KV pool is allocated.
    Return whether cache priming completed, so skipped runs use normal capture.
    `runner.primed_cache_bytes`: what priming left cached, free (0 when skipped).
    """
    runner.primed_cache_bytes = 0
    if not _can_prime_mixed_cache(runner):
        return False
    pages = runner.pool_plan.paged_entries
    shapes = _prime_shapes(runner)
    if not shapes:
        return False
    # All ranks either prime or skip: a rank-local pool limit must not leave
    # its peers entering a forward collective alone. Check every layout:
    # request counts as well as token counts determine private write pages.
    needed = max(_batch(runner, *shape, long_context=True)[1] for shape in shapes)
    available = pages
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        capacity = torch.tensor([pages], dtype=torch.int64, device=runner.device)
        torch.distributed.all_reduce(capacity, op=torch.distributed.ReduceOp.MIN)
        available = int(capacity.item())
    if needed > available:
        logger.warning(
            "Skipping mixed cache warmup: maximum-token shape needs %d KV "
            "pages, but the smallest serving pool has %d",
            needed,
            available,
        )
        return False
    metrics = runner.gpu_forward_metrics
    runner.gpu_forward_metrics = None
    dispatch = getattr(runner, "dispatch_metrics", None)
    runner.dispatch_metrics = None
    cuda = torch.cuda
    cuda.synchronize()
    # Match the cold-cache priming pass used for KV budgeting. KV initialization
    # can leave unrelated free segments; do not retain those through capture.
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    before = cuda.memory_stats()
    # Holes in segments that hold weights or KV, which empty_cache keeps.
    free_before = cuda.memory_reserved() - cuda.memory_allocated()
    logger.info(
        "Post-KV cache warmup start: blocks=%d allocated=%.4f GiB "
        "reserved=%.4f GiB free=%.4f GiB retries=%d",
        pages,
        cuda.memory_allocated() / (1 << 30),
        cuda.memory_reserved() / (1 << 30),
        cuda.mem_get_info()[0] / (1 << 30),
        before["num_alloc_retries"],
    )
    # Synthetic prefills must not consume serving-time calibration samples.
    with runner._dynamic_chunking.pause_calibration():
        try:
            # Cover the largest mixed segments and the distinct pure-decode head.
            # Priming these extrema avoids a startup sweep of growing allocations.
            def log_step(i, shape, batch):
                prefill, n_decode, q = shape
                stats = cuda.memory_stats()
                logger.info(
                    "Post-KV cache warmup step: step=%d prefill=%d "
                    "decode=%dx%d allocated=%.4f GiB reserved=%.4f GiB "
                    "free=%.4f GiB retries=%d ooms=%d",
                    i,
                    prefill,
                    n_decode,
                    q,
                    cuda.memory_allocated() / (1 << 30),
                    cuda.memory_reserved() / (1 << 30),
                    cuda.mem_get_info()[0] / (1 << 30),
                    stats["num_alloc_retries"],
                    stats["num_ooms"],
                )

            _run_synthetic_sequence(
                runner, shapes, log_step, long_context=True, pages=available
            )
        finally:
            _clear_synthetic_state(runner)
            runner.attn_metadata_builder.reset_cache_after_capture()
            cuda.synchronize()
            runner.gpu_forward_metrics = metrics
            runner.dispatch_metrics = dispatch
    after = cuda.memory_stats()
    # The torch cap (ATOM_TORCH_CAP_HEADROOM_GIB) counts this toward the peak.
    runner.primed_cache_bytes = max(
        cuda.memory_reserved() - cuda.memory_allocated() - free_before, 0
    )
    logger.info(
        "Post-KV cache warmup complete: blocks=%d allocated=%.4f GiB "
        "reserved=%.4f GiB free=%.4f GiB retries_delta=%d ooms_delta=%d; "
        "allocator cache retained",
        runner.pool_plan.paged_entries,
        cuda.memory_allocated() / (1 << 30),
        cuda.memory_reserved() / (1 << 30),
        cuda.mem_get_info()[0] / (1 << 30),
        after["num_alloc_retries"] - before["num_alloc_retries"],
        after["num_ooms"] - before["num_ooms"],
    )
    return True
