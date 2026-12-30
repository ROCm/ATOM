# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""SGLang-style packed compression plan for V4 batched compressor kernels.

Each plan slot is a 16-byte struct of 4 int32 fields:
    [ragged_id, batch_id, position, window_len]

  - ragged_id:  token's row index in the ragged input stream (kv_in / score_in)
  - batch_id:   sequence index (→ state_slot_mapping[batch_id], block_table[batch_id])
  - position:   absolute token position (→ RoPE)
  - window_len: number of leading K-loop iterations that read from state cache
                instead of the ragged input. K = K_pool = (1+overlap)*ratio
                (pool window size — the algorithm constant; distinct from
                STATE_SIZE = K_pool + max_spec_steps which is just the ring
                modulus widened by spec slack).

Two plan tensors are produced per `compress_ratio`:
  - compress_plan: rows for tokens whose `(position+1) % ratio == 0`
                   (= compression boundaries). One row per fused-compress kernel
                   program.
  - write_plan:    rows for tokens whose `position` falls in the per-seq
                   "last K_pool positions" window (the only entries the
                   downstream compressor forward will actually read). One row
                   per `update_compressor_states` kernel program.

A caller that declares a `key_rope` buffer also gets `[N] int64` beside that
ratio's compress plan: `(position // ratio) * ratio`, the group's first token
and so where its index key is rotated. Declaring none costs nothing.

Each plan is sliced to a kernel-grid length that depends on the mode: tight
`num_compress` / `num_write` for eager, or a fixed `running_bs * per_seq_bound`
for the decode CUDAGraph path (padding rows sentinel-filled). See
`make_compress_plans` for the exact per-mode capacities.
"""

import functools
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass
class CompressPlan:
    """Packed metadata for one (compress_ratio, overlap) variant of one fwd.

    `compress_plan_gpu` and `write_plan_gpu` may be either tightly-sized
    `[num_compress, 4]` / `[num_write, 4]` tensors (eager path, fresh
    `from_numpy`) or fixed-capacity buffers from a CpuGpuBuffer pool with
    sentinel-filled tail rows (CUDAGraph path). The kernels skip rows whose
    `position` field (col 2) is negative, so both layouts are correct.
    """

    compress_plan_gpu: torch.Tensor  # [≥num_compress, 4] int32
    write_plan_gpu: torch.Tensor  # [≥num_write, 4]    int32
    num_compress: int  # CPU scalar — actual count for downstream slicing
    num_write: int  # CPU scalar — actual count for downstream slicing
    # Where `fused_compress` rotated each group's main latent, so where that
    # group's index key has to be rotated too -- anywhere else selects other
    # rows. int64 because the RoPE ABI casts to it regardless.
    key_rope_positions_gpu: torch.Tensor | None = None  # [≥num_compress] int64 or None


def _stage_key_rope_positions(plan_buffers, ratio, compress_buffer, count):
    """Where RoPE rotates each boundary's key, the first `count` compress rows',
    into the ratio's `key_rope` buffer: that buffer, or None if nobody asked.

    Read back from the compress buffer AFTER its sentinel tail is filled, so
    sentinel rows get the same arithmetic the live ones do rather than a
    constant that would have to be kept in agreement with it.
    """
    if ratio <= 0:
        raise ValueError(f"compression ratio must be positive, got {ratio}")
    buffer = plan_buffers[ratio].get("key_rope")
    if buffer is not None and count:
        dst = buffer.np[:count]
        pos = compress_buffer.np[:count, 2]
        if ratio == 1:
            dst[:] = pos
        elif (ratio & (ratio - 1)) == 0:
            dst[:] = pos
            dst &= ~(ratio - 1)
        else:
            dst[:] = (pos // ratio) * ratio
    return buffer


def _prepare_key_rope_positions(plan_buffers, ratio, compress_buffer, count, publish):
    """`_stage_key_rope_positions`'s buffer published, or None if nobody asked."""
    buffer = _stage_key_rope_positions(plan_buffers, ratio, compress_buffer, count)
    return None if buffer is None else publish(buffer, count)


@functools.lru_cache(maxsize=256)
def _token_layout(extend_key: bytes) -> tuple:
    """A forward's per-token columns that depend on its extend lengths alone
    (``extend_key``: their int32 bytes), so a decode's steps reuse them:
    (batch ids, each token's index in its sequence, the plan rows' template
    with ragged and batch ids filled). Read-only."""
    extend = np.frombuffer(extend_key, dtype=np.int32)
    total = int(extend.sum())
    batch_ids = np.repeat(np.arange(len(extend), dtype=np.int32), extend)
    ragged_ids = np.arange(total, dtype=np.int32)
    cu_extend = np.zeros(len(extend) + 1, dtype=np.int32)
    np.cumsum(extend, out=cu_extend[1:])
    j_in_seq = ragged_ids - cu_extend[batch_ids]
    template = np.empty((total, 4), dtype=np.int32)
    template[:, 0] = ragged_ids
    template[:, 1] = batch_ids
    for array in (batch_ids, j_in_seq, template):
        array.flags.writeable = False
    return batch_ids, j_in_seq, template


@functools.lru_cache(maxsize=256)
def _window_lens(extend_key: bytes, K: int) -> np.ndarray:
    """Each token's leading K-loop iterations read from the state cache,
    ``max(K - 1 - j_in_seq, 0)`` (``_token_layout``'s tokens). Read-only."""
    window = np.maximum(K - 1 - _token_layout(extend_key)[1], 0).astype(np.int32)
    window.flags.writeable = False
    return window


def plan_context_lens(
    positions: np.ndarray, cu_seqlens_q: np.ndarray, extend_lens: np.ndarray
) -> np.ndarray:
    """`context_lens_cpu` for `make_compress_plans`, read off this step's positions.

    The plan re-derives each token's position as `(ctx - extend) + j`, so `ctx`
    must be the seq length THROUGH the last token this forward writes. Taking
    the seq's first position from `positions` rather than recomputing an anchor
    is what stops the plan from placing a token somewhere attention does not:
    the two anchors differ by `full_q - len_i` on a DSpark ragged step, and by
    nothing anywhere else.
    """
    bs = len(extend_lens)
    return (positions[cu_seqlens_q[:bs]] + extend_lens).astype(np.int32)


def _boundary_rows(rows, positions, ratio, write_from=None, batch_ids=None):
    """Completed groups in token order, excluding any already in the cache."""
    if ratio <= 0:
        raise ValueError(f"compression ratio must be positive, got {ratio}")
    if ratio == 1:
        if write_from is None:
            return rows
        return rows[positions >= write_from[batch_ids]]
    if (ratio & (ratio - 1)) == 0:
        mask_bits = ratio - 1
        mask = (positions & mask_bits) == mask_bits
    else:
        mask = (positions + 1) % ratio == 0
    if write_from is not None:
        mask &= positions >= write_from[batch_ids]
    return rows[mask]


def move_compress_plans(plans, plan_buffers, positions, write_from=None):
    """A verify step's `plans`, staged and not yet published, with their
    sequences moved to `positions` (every token's, in token order): what
    `make_compress_plans` stages at those positions.

    A verify's plans move in place, its tokens keeping their rows: its write
    plan holds every token (`K_pool + extra_write` covers its query width),
    and its compress slice, `running_bs` / `max_q_len`'s, every boundary of
    spans no longer than `max_q_len` wherever they start. What a position
    does decide is restaged in them: each write row's position, which rows
    close a group (the compress plan, sentinel past them) and where their
    keys rotate. A plan that cannot move in place is refused: a write plan
    without a row a token, or more boundaries than its compress slice holds.
    """
    moved = {}
    for ratio, plan in plans.items():
        if plan.num_write != len(positions):
            raise ValueError(
                f"ratio {ratio}: a {plan.num_write}-row write plan cannot move "
                f"{len(positions)} tokens in place"
            )
        buffers = plan_buffers[ratio]
        rows = buffers["write"].np[: len(positions)]
        rows[:, 2] = positions
        boundaries = _boundary_rows(rows, positions, ratio, write_from, rows[:, 1])
        count, capacity = len(boundaries), plan.compress_plan_gpu.shape[0]
        if count > capacity:
            raise ValueError(
                f"ratio {ratio}: {count} boundaries past a {capacity}-row "
                "compress slice"
            )
        compress = buffers["compress"]
        compress.np[:count] = boundaries
        compress.np[count:capacity].fill(-1)
        _stage_key_rope_positions(plan_buffers, ratio, compress, capacity)
        moved[ratio] = replace(plan, num_compress=count)
    return moved


def make_compress_plans(
    extend_lens_cpu: np.ndarray,
    context_lens_cpu: np.ndarray,
    unique_ratios_overlap: Iterable[tuple[int, bool]],
    *,
    plan_buffers: dict,
    group=None,
    running_bs: int | None = None,
    max_q_len: int | None = None,
    decode_capacity_per_ratio: dict[int, int] | None = None,
    decode_write_capacity: int | None = None,
    extra_write: int,
    write_from: np.ndarray | None = None,
) -> dict[int, CompressPlan]:
    """Build a CompressPlan per (ratio, overlap) variant.

    Args:
      extend_lens_cpu:    np[bs] int — number of tokens this fwd processes per seq.
      context_lens_cpu:   np[bs] int — absolute seq_len per seq AFTER the new
                          extend tokens (= prefix + extend). Internally
                          reconstructs prefix via `context_lens - extend_lens`.
      unique_ratios_overlap: iterable of (ratio, is_overlap) pairs. Typically
                             {(4, True), (128, False)} for V4-Pro; a subset for
                             models with only CSA or only HCA layers.
      plan_buffers: required dict[ratio] -> {"compress": CpuGpuBuffer,
                    "write": CpuGpuBuffer} of pre-allocated fixed-capacity
                    plan buffers. Function writes into the existing buffers
                    and sentinel-fills (-1) trailing rows beyond the actual
                    count, so the returned `compress_plan_gpu` /
                    `write_plan_gpu` views have stable data pointers across
                    calls (CUDAGraph requirement). Fresh per-call alloc is
                    not supported — that pattern caused allocator-churn
                    races (see `write_v4_paged_decode_indices` docstring).
      group: the phase group the plan buffers are counted into; the caller
                    publishes it before any GPU plan consumer. Independent
                    callers without one keep direct uploads.
      running_bs: optional int — the CUDAGraph-padded batch size (>= bs). When
                    PROVIDED this selects the DECODE CUDAGraph path: both
                    `compress_plan_gpu` and `write_plan_gpu` are sliced to a
                    FIXED, content-independent capacity `running_bs *
                    per_seq_bound` (compress bound = `ceil(max_q_len / ratio)`;
                    write bound = `min(max_q_len, K_pool)`), and rows
                    `[n_actual, cap)` are sentinel-filled. The cap depends only
                    on `running_bs` and `max_q_len` (both fixed at capture), so
                    capture and replay dispatch identically-shaped kernels; the
                    `[bs, running_bs)` padding seqs land in the sentinel region.
                    `max_q_len` is required when `running_bs` is set. Because the
                    decode write count is EXACTLY `bs * min(qlen, K_pool)`
                    (content-independent), no separate write-capacity dict is
                    needed — the write cap is derived from `running_bs`/`max_q_len`
                    identically to compress.
      max_q_len: optional int — uniform per-seq query length of the padded
                    decode batch (`1 + max_spec_steps`). Required iff `running_bs`
                    is set; used to compute the per-seq compress/write bounds.
      decode_capacity_per_ratio: optional dict[ratio] -> int — explicit FIXED
                    COMPRESS slice length, for CUDAGraph paths whose per-fwd
                    token count is not the uniform `running_bs * max_q_len` shape
                    (the extend-shaped target-verify graph, whose buffers are
                    sized to a dynamic token count). Mutually exclusive with
                    `running_bs`. The write plan then keeps the full-buffer legacy
                    slice (fixed = buffer capacity, sentinel-filled) since that
                    path's write grid is bounded by its buffer sizing -- unless
                    `decode_write_capacity` names a narrower one.
      decode_write_capacity: optional int — the FIXED WRITE slice length that
                    goes with `decode_capacity_per_ratio`, for a path that
                    bounds its write grid tighter than the buffer (a token
                    graph: a plan row is a token, so the forward's token count).
                    When BOTH this and `running_bs` are None (eager prefill /
                    eager plugin bridges): compress slice = `n_compress` (tight)
                    and write slice = full buffer (legacy). Slices are
                    contiguous-from-base so data pointers stay stable; only
                    `shape[0]` shrinks. Buffers are always sized to the prefill
                    worst case.
      extra_write: REQUIRED int — positions per seq the write plan keeps BEYOND
                    `K_pool`, i.e. it retains `K_pool + extra_write`.
                    `max_spec_steps` on a fwd that can be rolled back (decode /
                    verify / its CG capture); `0` on prefill, which nothing
                    rejects. Bounded above by the ring's own slack
                    (`deepseek_v4_attn.ring_extra`), since the write kernel
                    stores at `position % STATE_SIZE` unmasked and two positions
                    a ring apart would race for one row.
                    Required rather than defaulted, because `K_pool` is the READ
                    width: a fwd wider than `K_pool` that keeps only its last
                    `K_pool` positions silently drops its own tokens, and a
                    rejection then reads back into positions nobody kept. That
                    is invisible wherever `K_pool >= 1 + max_spec_steps` (V4: 8
                    and 128), which is exactly why nobody should get it by
                    default.
      write_from: optional np[bs] int — per seq, the position below which the
                    cache already holds its compressed rows: a group ending
                    there is dropped from the compress plan, so a forward that
                    recomputes rows to rebuild its state (V4.1 encoder bounded
                    replay) writes none of them. 0 drops nothing.

    Returns:
      dict[ratio] -> CompressPlan. On empty fwd (`extend_lens_cpu.sum() == 0`)
      still returns CompressPlans pointing at the pre-allocated buffers
      (fully sentinel-filled), so capture-time addresses match replay-time
      addresses even on a zero-token fwd.
    """
    # Check every source acquired by the owner before touching a pinned plan. A
    # repeated call in the same forward must fail before overwriting an
    # earlier publication.
    if group is not None:
        for buffers in plan_buffers.values():
            for buffer in buffers.values():
                buffer.acquire_write()

    def publish(buffer, count):
        if group is None:
            return buffer.copy_to_gpu(count)
        group.set_count(buffer, count)
        return buffer.gpu[:count]

    bs = len(extend_lens_cpu)
    extend_lens_cpu = np.ascontiguousarray(extend_lens_cpu, dtype=np.int32)
    context_lens_cpu = np.ascontiguousarray(context_lens_cpu, dtype=np.int32)
    total = int(extend_lens_cpu.sum())
    out: dict[int, CompressPlan] = {}
    if running_bs is not None:
        assert max_q_len is not None, "max_q_len is required when running_bs is set"
        assert (
            decode_capacity_per_ratio is None
        ), "running_bs and decode_capacity_per_ratio are mutually exclusive"

    def _slices(
        ratio: int,
        K_pool_size: int,
        n_compress: int,
        full_wcap: int,
    ) -> tuple[int, int]:
        """(compress_slice, write_slice) — the fixed-or-tight kernel-grid lengths
        for this ratio. Three modes:
          * running_bs set (uniform decode CG): both = `running_bs * per_seq_bound`
            (compress ceil(qlen/ratio); write qlen, since a bounded fwd keeps
            every token it computed) — content-independent, so capture/replay
            dispatch identical shapes and the `[n_actual, cap)` region is
            exactly the `[bs, running_bs)` padding.
          * decode_capacity_per_ratio set (extend-shaped verify CG, token
            graph): compress = explicit cap; write = `decode_write_capacity`,
            else the full buffer (fixed by buffer sizing).
          * neither (eager): compress = n_compress (tight); write = full buffer.
        """
        if running_bs is not None:
            return (
                running_bs * ((max_q_len + ratio - 1) // ratio),  # ceil(qlen/ratio)
                running_bs * min(max_q_len, K_pool_size),
            )
        if decode_capacity_per_ratio is not None:
            return decode_capacity_per_ratio[ratio], (
                full_wcap if decode_write_capacity is None else decode_write_capacity
            )
        return n_compress, full_wcap

    if total == 0 or bs == 0:
        # Empty fwd: produce CompressPlans pointing at the pre-allocated
        # buffers so capture-time addresses match replay-time addresses
        # even on a zero-token fwd. Skipped via num_*=0.
        for ratio, is_overlap in unique_ratios_overlap:
            cbuf = plan_buffers[ratio]["compress"]
            wbuf = plan_buffers[ratio]["write"]
            K = ratio * (2 if is_overlap else 1)
            ccap, wcap = _slices(ratio, K + extra_write, 0, wbuf.np.shape[0])
            assert ccap <= cbuf.np.shape[0] and wcap <= wbuf.np.shape[0], (
                f"ratio={ratio} empty-fwd caps (compress={ccap}, write={wcap}) "
                f"exceed buffers ({cbuf.np.shape[0]}, {wbuf.np.shape[0]}); "
                f"bump plan-buffer sizing in the builder __init__."
            )
            if ccap > 0:
                cbuf.np[:ccap].fill(-1)
            if wcap > 0:
                wbuf.np[:wcap].fill(-1)
            out[ratio] = CompressPlan(
                compress_plan_gpu=publish(cbuf, ccap),
                write_plan_gpu=publish(wbuf, wcap),
                num_compress=0,
                num_write=0,
                key_rope_positions_gpu=_prepare_key_rope_positions(
                    plan_buffers, ratio, cbuf, ccap, publish
                ),
            )
        return out

    # Per-token columns shared across ratios; what the extend lengths alone
    # decide is cached (a decode's steps share them).
    extend_key = extend_lens_cpu.tobytes()
    batch_ids, j_in_seq, template = _token_layout(extend_key)
    positions = (context_lens_cpu - extend_lens_cpu)[batch_ids] + j_in_seq

    # Only `window_len` depends on the ratio, so the row block is built once and
    # the loop rewrites that one column, after this ratio's rows are copied
    # into its buffers.
    plan_rows = template.copy()
    plan_rows[:, 2] = positions

    token_ends = None
    for ratio, is_overlap in unique_ratios_overlap:
        K = ratio * (2 if is_overlap else 1)
        # What the write plan retains. `K_pool` alone is the READ width: a fwd
        # wider than it would drop its own tokens, and a rejection would then
        # read back into positions nobody kept.
        K_pool_size = K + extra_write
        # window_len = K - min(j_in_seq + 1, K) = max(K - 1 - j_in_seq, 0)
        # Number of leading K-loop iterations that go to state cache.
        plan_rows[:, 3] = _window_lens(extend_key, K)

        compress_plan = _boundary_rows(
            plan_rows, positions, ratio, write_from, batch_ids
        )

        # write: tokens whose absolute position falls in the per-seq
        # "last STATE_SIZE positions" window (see `_ring_slots`).
        # write_start[i] = max(0, context_lens[i] - STATE_SIZE) — uniform across
        # overlap/non-overlap;
        # the SGLang formula `(seq_len // ratio) * ratio - (ratio if overlap else 0)`
        # is a stricter bound that includes only ratio-aligned writes; the looser
        # `context_len - STATE_SIZE` is what ATOM's update_compressor_states already
        # uses (state_writes.py:152-154 docstring) and what the fused kernel's
        # state-cache reader expects. Positions are >= 0, so the window is
        # `positions + K_pool >= context_len`: every row of a decode whose
        # query fits the window (a token at most `max_q_len - 1` before its
        # sequence's last).
        if running_bs is not None and max_q_len <= K_pool_size:
            write_plan = plan_rows
        else:
            if token_ends is None:
                token_ends = context_lens_cpu[batch_ids]
            write_plan = plan_rows[positions + K_pool_size >= token_ends]

        n_compress = int(compress_plan.shape[0])
        n_write = int(write_plan.shape[0])

        cbuf = plan_buffers[ratio]["compress"]
        wbuf = plan_buffers[ratio]["write"]
        full_ccap = cbuf.np.shape[0]
        full_wcap = wbuf.np.shape[0]
        compress_slice, write_slice = _slices(ratio, K_pool_size, n_compress, full_wcap)
        assert n_compress <= compress_slice <= full_ccap, (
            f"ratio={ratio} num_compress={n_compress}, slice={compress_slice}, "
            f"buffer={full_ccap}: invariant violated. CG path requires "
            f"n_compress ≤ running_bs·ceil(qlen/ratio) / decode_cap; eager uses "
            f"n_compress."
        )
        assert n_write <= write_slice <= full_wcap, (
            f"ratio={ratio} num_write={n_write}, slice={write_slice}, "
            f"buffer={full_wcap}: invariant violated. CG path requires "
            f"n_write ≤ running_bs·min(qlen,K_pool); else uses full buffer."
        )
        if n_compress > 0:
            cbuf.np[:n_compress] = compress_plan
        # Sentinel only within the slice we hand to the kernel; rows beyond
        # the slice are unreachable from this launch. For the CG path the
        # `[n_*, cap)` region is exactly the `[bs, running_bs)` padding seqs.
        if compress_slice > n_compress:
            cbuf.np[n_compress:compress_slice].fill(-1)
        if n_write > 0:
            wbuf.np[:n_write] = write_plan
        if write_slice > n_write:
            wbuf.np[n_write:write_slice].fill(-1)  # sentinel
        compress_plan_gpu = publish(cbuf, compress_slice)
        write_plan_gpu = publish(wbuf, write_slice)

        out[ratio] = CompressPlan(
            compress_plan_gpu=compress_plan_gpu,
            write_plan_gpu=write_plan_gpu,
            num_compress=n_compress,
            num_write=n_write,
            key_rope_positions_gpu=_prepare_key_rope_positions(
                plan_buffers, ratio, cbuf, compress_slice, publish
            ),
        )
    return out
