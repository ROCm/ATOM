# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""ReplaySSM for gated-delta-rule / KDA linear attention.

Instead of materialising one recurrent state per speculative token, cache the
*inputs* that produced them and rebuild the state on demand.  The recurrence

    S_t = diag(a_t) S_{t-1} + k_t u_t^T ,   u_t = beta_t (v_t - (diag(a_t)S_{t-1})^T k_t)

is linear in the state, so

    S_h = diag(e^{G_h}) S_0 + sum_j diag(e^{G_h - G_j}) k_j u_j^T

with G_j the running sum of log-decays.  Keeping a checkpoint ``S_0`` plus the
last few ``(k, u, g)`` records is therefore equivalent to keeping the state,
at ~1/40 of the bytes for K = V = 128.

Two consequences:

* **Speculative rollback becomes a cursor move.**  A rejected draft is undone
  by not advancing the cursor past its record; no per-draft state snapshot is
  needed, so the state pool stops scaling with ``num_speculative_tokens``.
* **The full-state write moves off the per-step path.**  The checkpoint is only
  rewritten when the record buffer fills (every ``cache_len`` committed
  tokens), so most steps read the state and never write it.

Divergence from upstream ReplaySSM: the checkpoint absorbs the committed
records at the *start* of a step rather than the end.  Upstream folds at the
end, which strands the current step's speculative records at a non-zero offset
and forces a true ring with modular indexing; folding at the start means the
buffer always refills from offset 0, so it is a plain linear buffer with reset.
Same state traffic, same flush cadence, no wrap-around arithmetic.

Reference: https://tridao.me/blog/2026/replayssm/
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx_runtime

from .op import exp, zero_pad_output

__all__ = [
    "PAD_SLOT_ID",
    "flush_threshold_ok",
    "replayssm_buffer_shapes",
    "replayssm_commit",
    "replayssm_flush_wait",
    "replayssm_gated_delta_rule",
    "replayssm_kda_fused_update",
    "replayssm_materialize",
    "replayssm_sigmoid_gating_delta_rule",
    "resolve_replayssm_route",
]

PAD_SLOT_ID = -1

#: Verify kernels are selected once per record pool by `resolve_replayssm_route`.
REPLAYSSM_ROUTES = ("auto", "serial", "ut", "mm", "factorized")

#: `route="auto"` switches to the UT-transform kernel at or above this verify
#: window.  See the measurement table in `replayssm_gated_delta_rule`.
UT_MIN_QUERY_LEN = 12

#: Replay-GEMM arithmetic, keyed by the record buffer's dtype.  See
#: `_replay_dot` for what the modes do and why the split is only one-sided.
_DOT_MODE_BY_RECORD_DTYPE = {
    torch.bfloat16: 2,
    torch.float16: 3,
}


def _replay_dot_mode(record_dtype: torch.dtype) -> int:
    """How to contract the records against the checkpoint on a flush.

    A 16-bit record buffer replays on the bf16 matrix cores: fp32 MFMA runs at
    an eighth of the bf16 rate on CDNA, and upcasting a bf16 record to fp32
    cannot add information it never had.  An fp32 buffer is the other way
    round -- a bf16 hi/lo pair tops out near 16 mantissa bits and would lose
    real precision -- so those callers keep the fp32 contraction.
    """
    return _DOT_MODE_BY_RECORD_DTYPE.get(record_dtype, 0)


# --------------------------------------------------------------------------- #
# Flush policy                                                                 #
# --------------------------------------------------------------------------- #
#
# The predicate below is evaluated in two places -- the layer kernel (to decide
# whether *this* step folds) and the commit kernel (to re-derive what the
# *previous* step decided, since the forward does not touch the cursor).  They
# must agree exactly, so both call the same expression; do not inline a variant.
#
# Firing at `h + 2T > L` rather than `h + T > L` keeps at least one full window
# free: a step that lands at h = L-T followed by a full accept would otherwise
# leave a single free slot and truncate the next window to one draft.  It also
# guarantees h + T <= L, i.e. appends never run off the end of the buffer.


def flush_threshold_ok(cache_len: int, max_query_len: int) -> bool:
    """`cache_len` must hold two full windows or the invariant above breaks."""
    return cache_len >= 2 * max_query_len


def replayssm_buffer_shapes(
    cache_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    is_kda: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Per-slot record buffer shapes: (k, u, g)."""
    return (
        (num_v_heads, cache_len, head_k_dim),
        (num_v_heads, cache_len, head_v_dim),
        (num_v_heads, cache_len, head_k_dim) if is_kda else (num_v_heads, cache_len),
    )


# --------------------------------------------------------------------------- #
# Record replay                                                                #
# --------------------------------------------------------------------------- #
#
# Unrolling the recurrence over the h committed records,
#
#     S_{j+1} = diag(exp(g_j)) S_j + u_j (x) k_j
#
# leaves a form with no sequential dependency in it at all:
#
#     S_h = exp(C) * S_0 + sum_j exp(C - C_j) * u_j (x) k_j,   C_j = sum_{i<=j} g_i
#
# so the replay is ONE diagonal scale plus ONE GEMM rather than h dependent
# rank-1 updates.  What makes this legal is that the buffer stores `u` (already
# delta-corrected) and not raw `v`: with `v`, each `u_j = beta_j (v_j - S_{j-1}^T
# k_j)` would depend on the previous state and the chain could not be cut.
#
# This is not a micro-optimisation.  The serial form measured 4.95 us per record
# at K = V = 128 -- not bandwidth, but h dependent full-tile multiplies with no
# instruction-level parallelism to hide the latency.  Against a 23 us baseline
# step at T=1 (mean h ~7.5) that made plain decoding 8% SLOWER than the kernel
# ReplaySSM is supposed to beat, which is the opposite of the whole point:
# skipping the state write-back on 14 of every 15 steps is only a win if
# rebuilding is cheap.


@triton.jit
def _replay_tiles(
    buf_k,
    buf_u,
    buf_g,
    slot,
    h,
    stride_bufk_slot,
    stride_bufk_pos,
    stride_bufk_hv,
    stride_bufu_slot,
    stride_bufu_pos,
    stride_bufu_hv,
    stride_bufg_slot,
    stride_bufg_pos,
    stride_bufg_hv,
    i_hv,
    o_k,
    o_v,
    mask_k,
    mask_v,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    """The h committed records as dense `[BH, *]` tiles, ready for one GEMM.

    Returns ``(b_kw, b_u, b_decay)`` with ``b_kw[j] = exp(C - C_j) * k_j``,
    ``b_u[j] = u_j`` and ``b_decay = exp(C)``, the factor the incoming
    checkpoint is scaled by.

    Rows ``j >= h`` are zeroed rather than skipped, so they contribute nothing
    to the GEMM and no caller has to branch on how many records were live.
    Their gate loads default to 0, which leaves both the running sum and the
    total untouched -- `b_ctot` is the sum over the whole tile precisely
    because the padding is additively neutral.
    """
    o_h = tl.arange(0, BH)
    m_h = o_h < h

    if IS_KDA:
        b_g = tl.load(
            buf_g
            + slot * stride_bufg_slot
            + o_h[:, None] * stride_bufg_pos
            + i_hv * stride_bufg_hv
            + o_k[None, :],
            mask=m_h[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
    else:
        # Scalar gate: broadcast the per-record value across K so the cumsum
        # and the weighting below stay one code path.  Only the fused-gating
        # KDA kernel reaches this helper, and it always has a per-channel gate,
        # so in practice this branch is not instantiated -- the scalar-gate
        # callers go through `_replay_tiles_kmajor`, which keeps the gate a
        # [BH] vector instead of paying the broadcast.
        b_g1 = tl.load(
            buf_g
            + slot * stride_bufg_slot
            + o_h * stride_bufg_pos
            + i_hv * stride_bufg_hv,
            mask=m_h,
            other=0.0,
        ).to(tl.float32)
        b_g = b_g1[:, None] + tl.zeros([BH, BK], dtype=tl.float32)

    # Gates are log-decays (<= 0), so C - C_j <= 0 and every weight is in (0, 1]
    # -- the exponentials cannot overflow however long the buffer gets.
    b_c = tl.cumsum(b_g, axis=0)
    b_ctot = tl.sum(b_g, axis=0)
    b_w = exp(b_ctot[None, :] - b_c)

    b_k = tl.load(
        buf_k
        + slot * stride_bufk_slot
        + o_h[:, None] * stride_bufk_pos
        + i_hv * stride_bufk_hv
        + o_k[None, :],
        mask=m_h[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)
    b_u = tl.load(
        buf_u
        + slot * stride_bufu_slot
        + o_h[:, None] * stride_bufu_pos
        + i_hv * stride_bufu_hv
        + o_v[None, :],
        mask=m_h[:, None] & mask_v[None, :],
        other=0.0,
    ).to(tl.float32)
    return b_k * b_w, b_u, exp(b_ctot)


@triton.jit
def _replay_tiles_kmajor(
    buf_k,
    buf_u,
    buf_g,
    slot,
    h,
    stride_bufk_slot,
    stride_bufk_pos,
    stride_bufk_hv,
    stride_bufu_slot,
    stride_bufu_pos,
    stride_bufu_hv,
    stride_bufg_slot,
    stride_bufg_pos,
    stride_bufg_hv,
    i_hv,
    o_k,
    o_v,
    mask_k,
    mask_v,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    """`_replay_tiles` with the k side already transposed, for a [BK, BV] state.

    Returns ``(b_kw [BK, BH], b_u [BH, BV], b_decay [BK])`` so the caller can
    contract with a bare ``tl.dot(b_kw, b_u)``.

    k-major is here for the T == 1 path's reductions, not for the GEMM.  It
    was originally tried as a way to drop the ``tl.trans`` ahead of `tl.dot`,
    on the theory that the LDS staging Triton emits for it (`shared=8192`,
    ~40 `ds_write` on the fp32 tile) was what made the replay GEMM cost 92 us
    of a 173 us kernel.  That theory was wrong, or at least incomplete: with
    an fp32 dot, k-major measured 171 us against 173 us -- nothing.  The
    record axis is the strided one in the buffer whichever orientation the
    tile is read in, so the layout conversion happens either way.

    What it does buy is the orientation of `S_h^T x` on the T == 1 path, where
    the contraction is a reduction rather than a dot: reducing a [BK, BH] tile
    along BK measured 111.5 us against 118.1 us for the [BH, BK] tile reduced
    along its last axis, despite k-major's loads being the less coalesced of
    the two (consecutive lanes walk `stride_bufk_pos`, 4 KiB apart).

    The scalar-gate branch also keeps the gate as a [BH] vector rather than
    broadcasting it to [BH, BK] first: the weights are per-record, so the wide
    tile made the cumsum and BK-1 of every BK exponentials redundant.
    """
    o_h = tl.arange(0, BH)
    m_h = o_h < h

    b_kt = tl.load(
        buf_k
        + slot * stride_bufk_slot
        + o_h[None, :] * stride_bufk_pos
        + i_hv * stride_bufk_hv
        + o_k[:, None],
        mask=m_h[None, :] & mask_k[:, None],
        other=0.0,
    ).to(tl.float32)
    b_u = tl.load(
        buf_u
        + slot * stride_bufu_slot
        + o_h[:, None] * stride_bufu_pos
        + i_hv * stride_bufu_hv
        + o_v[None, :],
        mask=m_h[:, None] & mask_v[None, :],
        other=0.0,
    ).to(tl.float32)

    # Gates are log-decays (<= 0), so C - C_j <= 0 and every weight is in (0, 1]
    # -- the exponentials cannot overflow however long the buffer gets.
    if IS_KDA:
        b_g = tl.load(
            buf_g
            + slot * stride_bufg_slot
            + o_h[None, :] * stride_bufg_pos
            + i_hv * stride_bufg_hv
            + o_k[:, None],
            mask=m_h[None, :] & mask_k[:, None],
            other=0.0,
        ).to(tl.float32)
        b_c = tl.cumsum(b_g, axis=1)
        b_ctot = tl.sum(b_g, axis=1)
        b_kw = b_kt * exp(b_ctot[:, None] - b_c)
        b_decay = exp(b_ctot)
    else:
        b_g1 = tl.load(
            buf_g
            + slot * stride_bufg_slot
            + o_h * stride_bufg_pos
            + i_hv * stride_bufg_hv,
            mask=m_h,
            other=0.0,
        ).to(tl.float32)
        b_w, b_ctot1 = _replay_gate_weights(b_g1)
        b_kw = b_kt * b_w[None, :]
        b_decay = exp(b_ctot1) + tl.zeros([BK], dtype=tl.float32)
    return b_kw, b_u, b_decay


@triton.jit
def _replay_gate_weights(b_g1):
    """Scalar-gate replay weights of the record gates ``b_g1`` ([BH] fp32, zero
    past the committed records).

    Returns ``(w [BH], C)`` with exclusive suffix weights. A shifted reverse
    scan, rather than total-minus-prefix subtraction, preserves small gate
    intervals after a large negative reset. The caller masks unused rows.
    """
    i = tl.arange(0, b_g1.shape[0])
    following = tl.gather(b_g1, tl.minimum(i + 1, b_g1.shape[0] - 1), 0)
    following = tl.where(i + 1 < b_g1.shape[0], following, 0.0)
    return exp(tl.cumsum(following, axis=0, reverse=True)), tl.sum(b_g1, axis=0)


@triton.jit
def _replay_cursor(write_pos, slot, T_MAX, CAP):
    """``(h, do_flush, base)`` for a verify step of a live slot.

    ``h`` clamps the prefill sentinel.  In the normal order the commit kernel
    has already turned -1 into 0, but graph capture wires the buffers up and
    replays dummy batches without committing; folding nothing and writing from
    0 is both the right answer and what keeps ``base`` off -1, which would index
    a record row outside this slot.  ``base`` is where this step's records go.
    """
    h = tl.maximum(tl.load(write_pos + slot).to(tl.int32), 0)
    do_flush = h + 2 * T_MAX > CAP
    base = tl.where(do_flush, 0, h).to(tl.int64)
    return h, do_flush, base


@triton.jit
def _replay_store_rows(
    buf, slot, i_hv, pos, cols, val, mask, stride_slot, stride_pos, stride_hv
):
    """Store ``val`` as record rows ``pos`` ([R]) x ``cols`` ([C]) of one (slot, v-head)."""
    p = buf + slot * stride_slot + pos[:, None] * stride_pos + i_hv * stride_hv
    p = p + cols[None, :]
    tl.store(p, val.to(p.dtype.element_ty), mask=mask)


@triton.jit
def _replay_store_gates(
    buf_g, slot, i_hv, pos, val, mask, stride_slot, stride_pos, stride_hv
):
    """Store the scalar gates ``val`` as records ``pos`` ([R]) of one (slot, v-head)."""
    p = buf_g + slot * stride_slot + pos * stride_pos + i_hv * stride_hv
    tl.store(p, val.to(p.dtype.element_ty), mask=mask)


@triton.jit
def _replay_store_token(
    buf_k,
    buf_u,
    buf_g,
    slot,
    i_hv,
    pos,
    cols,
    key,
    update,
    gate,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
):
    rows = pos + tl.arange(0, 1)
    _replay_store_rows(
        buf_k,
        slot,
        i_hv,
        rows,
        cols,
        key[None, :],
        True,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
    )
    _replay_store_rows(
        buf_u,
        slot,
        i_hv,
        rows,
        cols,
        update[None, :],
        True,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
    )
    _replay_store_gates(
        buf_g,
        slot,
        i_hv,
        rows,
        gate + tl.zeros((1,), tl.float32),
        True,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
    )


@triton.jit
def _replay_dot(
    lhs,
    rhs,
    SPLIT_LHS: tl.constexpr,
    DOT_MODE: tl.constexpr,
):
    """``tl.dot(lhs, rhs)`` for the replay contraction.

    Operands arrive dot-ready: callers in the ``[BK, BV]`` state layout get a
    k-major tile out of `_replay_tiles_kmajor`, KDA's ``[BV, BK]`` layout
    transposes at the call site.

    Reached on a flush, or on a multi-token (speculative) step.  At T == 1 the
    caller takes the state-free path and never gets here, which is the point:
    this contraction is expensive on CDNA for reasons that survive every fix
    tried at it -- fp32 dot 92 us of a 173 us kernel, bf16 operands (an eighth
    the MFMA cost) still 63 us, k-major to skip the ``tl.trans`` ~0.  Only one
    step in ``cap - 1`` needs it now.

    ``SPLIT_LHS`` says which side is ``b_kw``, the only operand genuinely wider
    than the record buffer: ``b_u`` is a raw record load, so narrowing it back
    to the buffer's own dtype is exact, while ``b_kw = k * w`` is a product and
    is not.

    ``DOT_MODE`` picks the arithmetic:
      0 -- one fp32 dot.  What an fp32 record buffer needs: bf16 hi/lo tops out
           near 16 mantissa bits and cannot carry fp32 records faithfully.
      1 -- one bf16 dot.  ~8 mantissa bits; too lossy, attribution only.
      2 -- bf16 hi/lo on the ``b_kw`` side only, 2 dots.  For a bf16 record
           buffer the other side's lo term is identically zero, so this is the
           whole split; measured 3.6e-06 relative against an fp64 reference,
           553x tighter than mode 1, for 2.9 us over it.
      3 -- also splits the record side, 3 dots (lo*lo is negligible).  Needed
           when the buffer is 16-bit but not bf16, i.e. fp16.
    """
    if DOT_MODE == 0:
        acc = tl.dot(lhs, rhs)
    elif SPLIT_LHS:
        b_hi = lhs.to(tl.bfloat16)
        b_other = rhs.to(tl.bfloat16)
        acc = tl.dot(b_hi, b_other)
        if DOT_MODE >= 2:
            b_lo = (lhs - b_hi.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(b_lo, b_other)
        if DOT_MODE == 3:
            b_other_lo = (rhs - b_other.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(b_hi, b_other_lo)
    else:
        b_hi = rhs.to(tl.bfloat16)
        b_other = lhs.to(tl.bfloat16)
        acc = tl.dot(b_other, b_hi)
        if DOT_MODE >= 2:
            b_lo = (rhs - b_hi.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(b_other, b_lo)
        if DOT_MODE == 3:
            b_other_lo = (lhs - b_other.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(b_other_lo, b_hi)
    return acc


@triton.jit
def _owns_kg_records(
    flush_arrivals, slot, i_hv, HV: tl.constexpr, do_flush, WAIT: tl.constexpr
):
    """Whether this slice may overwrite the head's k/g records.

    Append-only steps use the first slice; flushes use the last arrival.
    Wait for all warp loads before the barrier and count. The record
    stores depend on the count; release atomics would add L2 writeback.
    """
    owns = tl.program_id(0) == 0
    if do_flush:
        tl.inline_asm_elementwise(
            WAIT, "=v,v", [i_hv], dtype=tl.int32, is_pure=False, pack=1
        )
        tl.debug_barrier()
        p_count = flush_arrivals + slot * HV + i_hv
        owns = tl.atomic_add(p_count, 1, sem="relaxed") == tl.num_programs(0) - 1
        if owns:
            tl.store(p_count, 0)
    return owns


def replayssm_flush_wait() -> str:
    """Resolve the target's load-wait instruction when its record pool is built."""
    return (
        "s_wait_loadcnt 0"
        if get_gfx_runtime().startswith("gfx12")
        else "s_waitcnt vmcnt(0)"
    )


# --------------------------------------------------------------------------- #
# Commit kernel -- runs once per forward, shared by every linear-attn layer    #
# --------------------------------------------------------------------------- #


@triton.jit(do_not_specialize=["N", "T_MAX", "CAP"])
def _replayssm_commit_kernel(
    write_pos,
    slot_idx,
    num_accepted,
    N,
    T_MAX,
    CAP,
):
    i_n = tl.program_id(0)
    if i_n >= N:
        return
    slot = tl.load(slot_idx + i_n).to(tl.int64)
    if slot < 0:
        return
    h = tl.load(write_pos + slot)
    # -1 is the prefill sentinel: that forward rebuilt the checkpoint wholesale
    # and wrote no records, so there is nothing to commit and the first decode
    # has to start from an empty prefix.  Advancing by the 1 that `num_bonus ==
    # 0` yields would fold record 0, which on a reused slot is still the
    # previous tenant's last record.
    if h < 0:
        tl.store(write_pos + slot, 0)
        return
    # Re-derive the previous forward's flush decision.  The forward never
    # mutates write_pos, so `h` here is exactly what that forward branched on.
    prev_flushed = h + 2 * T_MAX > CAP
    base = tl.where(prev_flushed, 0, h)
    tl.store(write_pos + slot, base + tl.load(num_accepted + i_n))


def seed_forked_slots(ckpt: torch.Tensor, fork_slots: torch.Tensor | None) -> None:
    """Copy a state fork's source checkpoint onto its write slot.

    The kernels read and write `slot_idx` only, and a fork's write slot must
    hold the base its records fold onto. The builder parks that slot's cursor
    at -1, so nothing is folded over it. `fork_slots` is the builder's int64
    `[2, F]` (write, source) pairs, so this indexes without a host sync.
    """
    if fork_slots is not None:
        ckpt[fork_slots[0]] = ckpt[fork_slots[1]]


def replayssm_commit(
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    num_accepted: torch.Tensor,
    max_query_len: int,
    cache_len: int,
) -> None:
    """Advance each sequence's record cursor by the previous step's accepts.

    Call exactly once per forward, before any linear-attention layer runs.
    Device-side so the accepted counts never round-trip to the host.
    """
    n = slot_idx.numel()
    if n == 0:
        return
    _replayssm_commit_kernel[(n,)](
        write_pos,
        slot_idx,
        num_accepted,
        n,
        max_query_len,
        cache_len,
        num_warps=1,
    )


# --------------------------------------------------------------------------- #
# Track-slot materialisation -- the radix cache's snapshot of a verify step    #
# --------------------------------------------------------------------------- #
#
# A prefix cache that snapshots the recurrent state needs it as a value: the
# tree stores a full state and a later hit copies it into a fresh slot.  Under
# ReplaySSM a live slot holds a checkpoint plus uncommitted records instead, so
# the snapshot is rebuilt from both.  Verify step `s` of a sequence leaves
#
#     S = replay(checkpoint, records[0 : base + s + 1])
#
# where `base` is the offset the forward appended this step's records at --
# `h`, or 0 when that forward flushed (and the checkpoint already absorbed the
# first `h`).  That is the same rebuild the forward runs, stopped at step `s`
# and written to another slot, so the snapshot and the live state can never
# disagree about what a record means.


@triton.jit(do_not_specialize=["N", "T_MAX", "CAP"])
def _replayssm_materialize_kernel(
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    dst_idx,
    step_idx,
    N,
    T_MAX,
    CAP,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    DOT_MODE: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    # Rows on axis 0: layers x sequences x heads outgrows axis 1's limit.
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    if i_n >= N:
        return
    step = tl.load(step_idx + i_n).to(tl.int32)
    if step < 0:  # no tracking boundary inside this sequence's accepted window
        return
    dst = tl.load(dst_idx + i_n).to(tl.int64)
    src = tl.load(slot_idx + i_n).to(tl.int64)
    if dst < 0:
        return
    if src < 0:
        return

    # Same cursor and flush decision the forward branched on: it runs before
    # `replayssm_commit` moves the cursor, so `h` is still that forward's.
    h = tl.maximum(tl.load(write_pos + src).to(tl.int32), 0)
    base = tl.where(h + 2 * T_MAX > CAP, 0, h)
    n = base + step + 1

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V

    mask_h = mask_k[:, None] & mask_v[None, :]
    # A [K, V] tile either way; KDA keeps the state transposed as [V, K].
    if IS_KDA:
        off = i_hv * K * V + o_k[:, None] + o_v[None, :] * K
    else:
        off = i_hv * K * V + o_k[:, None] * V + o_v[None, :]
    b_s0 = tl.load(ckpt + src * stride_ckpt_slot + off, mask=mask_h, other=0.0).to(
        tl.float32
    )
    b_kw, b_ru, b_decay = _replay_tiles_kmajor(
        buf_k,
        buf_u,
        buf_g,
        src,
        n,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
        i_hv,
        o_k,
        o_v,
        mask_k,
        mask_v,
        K,
        V,
        BK,
        BH,
        IS_KDA,
    )
    b_h = b_s0 * b_decay[:, None] + _replay_dot(b_kw, b_ru, True, DOT_MODE)
    p_dst = ckpt + dst * stride_ckpt_slot + off
    tl.store(p_dst, b_h.to(p_dst.dtype.element_ty), mask=mask_h)


def replayssm_materialize(
    ckpt: torch.Tensor,
    buf_k: torch.Tensor,
    buf_u: torch.Tensor,
    buf_g: torch.Tensor,
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    step_idx: torch.Tensor,
    max_query_len: int,
) -> None:
    """Write the state after verify step ``step_idx[i]`` of ``slot_idx[i]``
    into checkpoint slot ``dst_idx[i]``. GDN (scalar gate, ``[HV, K, V]``) or
    KDA (per-channel gate, a 4-D ``buf_g``, transposed ``[HV, V, K]``).

    Call after the verify forward and before :func:`replayssm_commit` for that
    step: the rebuild re-derives the forward's append offset from the cursor
    the commit is about to move.  Rows with a negative step or slot are
    skipped on the device, so callers pass the whole batch without a host
    round-trip.  The source slot's checkpoint and records are only read.

    Args:
        ckpt: ``[num_slots, HV, K, V]`` (KDA ``[num_slots, HV, V, K]``)
            contiguous checkpoint pool
        buf_k / buf_u / buf_g: this layer's record buffers
        write_pos: ``[num_slots]`` int32 cursor, not yet advanced for this step
        slot_idx: ``[N]`` live slot of each sequence
        dst_idx: ``[>= N]`` destination slot per sequence
        step_idx: ``[>= N]`` verify step to snapshot, ``-1`` for none
        max_query_len: the verify window, as passed to the forward
    """
    n = slot_idx.numel()
    if n == 0:
        return
    if not ckpt.is_contiguous():
        raise ValueError("replayssm_materialize requires a contiguous checkpoint")
    is_kda = buf_g.ndim == 4
    # The records name the head dims; the checkpoint's axis order is layout.
    HV, K, V = ckpt.shape[1], buf_k.shape[-1], buf_u.shape[-1]
    assert ckpt[0, 0].numel() == K * V, "checkpoint and records disagree on K, V"
    cap = buf_k.shape[2]
    assert flush_threshold_ok(cap, max_query_len)
    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1, "K must fit one block"
    BV = min(triton.next_power_of_2(V), 64)
    NV = triton.cdiv(V, BV)
    # The forward's replay tile: `base + step + 1` never exceeds
    # `cap - max_query_len` (see the flush policy above).
    BH = max(16, triton.next_power_of_2(cap - max_query_len))
    _replayssm_materialize_kernel[(n * HV, NV)](
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        write_pos=write_pos,
        slot_idx=slot_idx,
        dst_idx=dst_idx,
        step_idx=step_idx,
        N=n,
        T_MAX=max_query_len,
        CAP=cap,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BH=BH,
        stride_ckpt_slot=ckpt.stride(0),
        stride_bufk_slot=buf_k.stride(0),
        stride_bufk_pos=buf_k.stride(2),
        stride_bufk_hv=buf_k.stride(1),
        stride_bufu_slot=buf_u.stride(0),
        stride_bufu_pos=buf_u.stride(2),
        stride_bufu_hv=buf_u.stride(1),
        stride_bufg_slot=buf_g.stride(0),
        stride_bufg_pos=buf_g.stride(2),
        stride_bufg_hv=buf_g.stride(1),
        DOT_MODE=_replay_dot_mode(buf_u.dtype),
        IS_KDA=is_kda,
        num_warps=1,
        num_stages=3,
    )


# --------------------------------------------------------------------------- #
# Fused rebuild + decode/verify kernel                                         #
# --------------------------------------------------------------------------- #


@triton.jit(do_not_specialize=["N", "T_TOT", "T_MAX", "CAP"])
def _replayssm_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    flush_arrivals,
    WAIT: tl.constexpr,
    write_pos,
    slot_idx,
    cu_seqlens,
    scale,
    N,
    T_TOT,
    T_MAX,
    CAP,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    stride_beta_tok: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_KDA: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    DOT_MODE: tl.constexpr,
    T1_FAST: tl.constexpr,
    T1_TILED: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return

    slot = tl.load(slot_idx + i_n).to(tl.int64)
    if slot < 0:  # padded / idle batch entry
        o_v = i_v * BV + tl.arange(0, BV)
        p_o = o + (bos * HV + i_hv) * V + o_v
        zero_pad_output(p_o, T, o_v < V, HV * V)
        return

    h = tl.load(write_pos + slot).to(tl.int32)
    # Clamp the prefill sentinel.  In the normal order the commit kernel has
    # already turned -1 into 0, but graph capture wires the buffers up and
    # replays dummy batches without committing; folding nothing and writing
    # from 0 is both the right answer and what keeps `base` off -1, which would
    # index a record row outside this slot.
    h = tl.maximum(h, 0)
    do_flush = h + 2 * T_MAX > CAP
    base = tl.where(do_flush, 0, h).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    if T1_TILED:
        # Scalar-gate T == 1.  Same algebra as the T1_FAST block below, but
        # specialised: the gate is per record, so it stays a [BH] vector and
        # the checkpoint's decay stays a scalar, rather than going through
        # `_replay_tiles_kmajor`'s [BK]-shaped form.  Worth 111.5 -> 104 us.
        #
        # This was written to be dstate-tiled -- walking the checkpoint in
        # [BKT, BV] slices -- on the theory that holding the 8 KiB tile whole
        # (128 VGPRs a lane at BK=128/BV=64) was capping occupancy, which is
        # also the fix upstream names for exactly this regime: their fp32-state
        # results do not transfer to a 16-bit state ("FP16/BF16 state is
        # currently ~parity with baseline latency (high register pressure ->
        # low bandwidth utilization); the planned fix is dstate-tiling"), and
        # ATOM's GDN state is bf16.  Measured here it does not hold: BKT of
        # 16/32/64/128 gave 116.6/107.2/136.2/104.0 us, so the untiled form
        # wins and the loop was collapsed.  Re-tuning BV and num_warps for the
        # new shape likewise landed back on the existing BV=64/num_warps=1
        # (against 110.2 at BV=128, 111.8 at BV=32, 116.2 at num_warps=2).
        o_h = tl.arange(0, BH)
        m_h = o_h < h

        # Replay weights: per record, so a [BH] vector, computed once.
        b_g1 = tl.load(
            buf_g
            + slot * stride_bufg_slot
            + o_h * stride_bufg_pos
            + i_hv * stride_bufg_hv,
            mask=m_h,
            other=0.0,
        ).to(tl.float32)
        b_w, b_ctot1 = _replay_gate_weights(b_g1)
        b_decay = exp(b_ctot1)

        b_ru = tl.load(
            buf_u
            + slot * stride_bufu_slot
            + o_h[:, None] * stride_bufu_pos
            + i_hv * stride_bufu_hv
            + o_v[None, :],
            mask=m_h[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)

        b_gt = tl.load(g + bos * HV + i_hv).to(tl.float32)
        b_eg = exp(b_gt)

        # The l2 norms need the whole vector, so take them before tiling; the
        # per-tile reloads below are [BKT] slices of the same two vectors.
        if USE_QK_L2NORM_IN_KERNEL:
            b_qf = tl.load(q + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_kf = tl.load(k + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            q_rn = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf) + 1e-6)
            k_rn = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf) + 1e-6)
        else:
            q_rn = 1.0
            k_rn = 1.0

        b_sk = tl.zeros([BV], dtype=tl.float32)
        b_sq = tl.zeros([BV], dtype=tl.float32)
        b_ck = tl.zeros([BH], dtype=tl.float32)
        b_cq = tl.zeros([BH], dtype=tl.float32)
        b_kq = 0.0
        p_ckpt = ckpt + slot * stride_ckpt_slot + i_hv * K * V
        b_qt = (
            tl.load(q + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            * q_rn
            * scale
        )
        b_kt = (
            tl.load(k + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            * k_rn
        )
        b_kq += tl.sum(b_kt * b_qt)
        b_xk = b_eg * b_kt
        b_xq = b_eg * b_qt

        p_s = p_ckpt + o_k[:, None] * V + o_v[None, :]
        b_s = tl.load(p_s, mask=mask_k[:, None] & mask_v[None, :], other=0.0).to(
            tl.float32
        )
        b_sk += tl.sum(b_s * (b_decay * b_xk)[:, None], 0)
        b_sq += tl.sum(b_s * (b_decay * b_xq)[:, None], 0)

        b_kwt = (
            tl.load(
                buf_k
                + slot * stride_bufk_slot
                + o_h[None, :] * stride_bufk_pos
                + i_hv * stride_bufk_hv
                + o_k[:, None],
                mask=m_h[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.float32)
            * b_w[None, :]
        )
        b_ck += tl.sum(b_kwt * b_xk[:, None], 0)
        b_cq += tl.sum(b_kwt * b_xq[:, None], 0)
        owns_kg = _owns_kg_records(flush_arrivals, slot, i_hv, HV, do_flush, WAIT)

        if do_flush:
            tl.store(
                p_s,
                (b_s * b_decay + _replay_dot(b_kwt, b_ru, True, DOT_MODE)).to(
                    p_s.dtype.element_ty
                ),
                mask=mask_k[:, None] & mask_v[None, :],
            )
        if owns_kg:
            p_bkt = (
                buf_k
                + slot * stride_bufk_slot
                + base * stride_bufk_pos
                + i_hv * stride_bufk_hv
                + o_k
            )
            tl.store(p_bkt, b_kt.to(p_bkt.dtype.element_ty), mask=mask_k)

        # record half, once the per-record weights are complete
        b_sk += tl.sum(b_ck[:, None] * b_ru, 0)
        b_sq += tl.sum(b_cq[:, None] * b_ru, 0)

        b_v = tl.load(v + (bos * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        if IS_BETA_HEADWISE:
            b_beta = tl.load(
                beta + (bos * HV + i_hv) * V + o_v, mask=mask_v, other=0.0
            ).to(tl.float32)
        else:
            b_beta = tl.load(beta + bos * HV + i_hv).to(tl.float32)
        b_u = b_beta * (b_v - b_sk)

        p_o = o + (bos * HV + i_hv) * V + o_v
        tl.store(p_o, (b_sq + b_u * b_kq).to(p_o.dtype.element_ty), mask=mask_v)

        p_bu = (
            buf_u
            + slot * stride_bufu_slot
            + base * stride_bufu_pos
            + i_hv * stride_bufu_hv
            + o_v
        )
        tl.store(p_bu, b_u.to(p_bu.dtype.element_ty), mask=mask_v)
        if owns_kg:
            p_bg2 = buf_g + slot * stride_bufg_slot + base * stride_bufg_pos
            tl.store(p_bg2 + i_hv * stride_bufg_hv, b_gt.to(p_bg2.dtype.element_ty))
        return

    # ---- 1. the checkpoint and the committed records -----------------------
    p_ckpt = ckpt + slot * stride_ckpt_slot + i_hv * K * V
    p_ckpt_hv = p_ckpt + o_k[:, None] * V + o_v[None, :]
    b_s0 = tl.load(p_ckpt_hv, mask=mask_h, other=0.0).to(tl.float32)

    b_kw, b_ru, b_decay = _replay_tiles_kmajor(
        buf_k,
        buf_u,
        buf_g,
        slot,
        h,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
        i_hv,
        o_k,
        o_v,
        mask_k,
        mask_v,
        K,
        V,
        BK,
        BH,
        IS_KDA,
    )
    if T1_FAST:
        owns_kg = _owns_kg_records(flush_arrivals, slot, i_hv, HV, do_flush, WAIT)
        # T == 1: nothing chains from token to token, so S_h is never needed as
        # a value -- only its two contractions, S_h^T k and S_h^T q, and both
        # distribute over the record sum because (k_j (x) u_j)^T x = (k_j.x)u_j:
        #
        #   S_h^T x = e^C (S_0^T x) + sum_j (k~_j . x) u_j
        #
        # so two [BH]-long matvecs replace the [BK,BH]x[BH,BV] rebuild.  That
        # GEMM measured 66-92 us of a 173 us kernel and would not come down:
        # casting the operands to bf16 (an eighth the MFMA cost) only moved it
        # 92 -> 63 us, and loading the k tile k-major to drop the `tl.trans`
        # bought ~0, because Triton stages the layout conversion through LDS
        # either way -- the record axis is the strided one in the buffer, whichever
        # orientation it is read in.  Not doing the GEMM is the way past it.
        # A flush is the one step that still needs S_h as a value, and it is
        # one step in `cap - 1`.
        p_o = o + (bos * HV + i_hv) * V + o_v
        b_q = tl.load(q + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        b_k = tl.load(k + (bos * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        b_v = tl.load(v + (bos * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        if IS_KDA:
            b_g = tl.load(g + (bos * HV + i_hv) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
        else:
            b_g = tl.load(g + bos * HV + i_hv).to(tl.float32)
        # (diag(e^g) S_h)^T x == S_h^T (e^g . x), so this step's gate rides on
        # the contraction vector instead of scaling a whole [BK, BV] tile.
        b_eg = exp(b_g)
        b_xk = b_eg * b_k
        b_xq = b_eg * b_q

        # checkpoint half; e^C likewise rides on the vector, not the tile
        b_sk = tl.sum(b_s0 * (b_decay * b_xk)[:, None], 0)
        b_sq = tl.sum(b_s0 * (b_decay * b_xq)[:, None], 0)
        # record half: one weight per record, then scattered onto u
        b_sk += tl.sum(tl.sum(b_kw * b_xk[:, None], 0)[:, None] * b_ru, 0)
        b_sq += tl.sum(tl.sum(b_kw * b_xq[:, None], 0)[:, None] * b_ru, 0)

        if IS_BETA_HEADWISE:
            b_beta = tl.load(
                beta + (bos * HV + i_hv) * V + o_v, mask=mask_v, other=0.0
            ).to(tl.float32)
        else:
            b_beta = tl.load(beta + bos * HV + i_hv).to(tl.float32)
        b_u = b_beta * (b_v - b_sk)
        # o = (diag(e^g) S_h + k (x) u)^T q
        b_o = b_sq + b_u * tl.sum(b_k * b_q)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_bu = (
            buf_u
            + slot * stride_bufu_slot
            + base * stride_bufu_pos
            + i_hv * stride_bufu_hv
            + o_v
        )
        tl.store(p_bu, b_u.to(p_bu.dtype.element_ty), mask=mask_v)
        if owns_kg:
            p_bk = (
                buf_k
                + slot * stride_bufk_slot
                + base * stride_bufk_pos
                + i_hv * stride_bufk_hv
                + o_k
            )
            tl.store(p_bk, b_k.to(p_bk.dtype.element_ty), mask=mask_k)
            p_bg2 = buf_g + slot * stride_bufg_slot + base * stride_bufg_pos
            if IS_KDA:
                tl.store(
                    p_bg2 + i_hv * stride_bufg_hv + o_k,
                    b_g.to(p_bg2.dtype.element_ty),
                    mask=mask_k,
                )
            else:
                tl.store(p_bg2 + i_hv * stride_bufg_hv, b_g.to(p_bg2.dtype.element_ty))

        if do_flush:
            b_h = b_s0 * b_decay[:, None] + _replay_dot(b_kw, b_ru, True, DOT_MODE)
            tl.store(p_ckpt_hv, b_h.to(p_ckpt_hv.dtype.element_ty), mask=mask_h)
        return

    # State is [BK, BV] here and the k tile arrives k-major, so the contraction
    # is a bare k~ @ u with no transpose to stage through LDS.
    b_h = b_s0 * b_decay[:, None]
    b_h += _replay_dot(b_kw, b_ru, True, DOT_MODE)
    owns_kg = _owns_kg_records(flush_arrivals, slot, i_hv, HV, do_flush, WAIT)

    # ---- 2. flush: the checkpoint absorbs the committed prefix --------------
    if do_flush:
        tl.store(p_ckpt_hv, b_h.to(p_ckpt_hv.dtype.element_ty), mask=mask_h)

    # ---- 3. this step's tokens ---------------------------------------------
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_o = o + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv
    if IS_KDA:
        p_g = g + (bos * HV + i_hv) * K + o_k
    else:
        p_g = g + bos * HV + i_hv

    for i_t in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        if IS_KDA:
            b_g = tl.load(p_g, mask=mask_k, other=0.0).to(tl.float32)
            b_h *= exp(b_g)[:, None]
        else:
            b_g = tl.load(p_g).to(tl.float32)
            b_h *= exp(b_g)

        b_v -= tl.sum(b_h * b_k[:, None], 0)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0.0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        tl.store(
            p_o, tl.sum(b_h * b_q[:, None], 0).to(p_o.dtype.element_ty), mask=mask_v
        )

        # ---- append the record ---------------------------------------------
        pos = base + i_t
        p_bu = (
            buf_u
            + slot * stride_bufu_slot
            + pos * stride_bufu_pos
            + i_hv * stride_bufu_hv
            + o_v
        )
        tl.store(p_bu, b_v.to(p_bu.dtype.element_ty), mask=mask_v)
        if owns_kg:
            p_bk = (
                buf_k
                + slot * stride_bufk_slot
                + pos * stride_bufk_pos
                + i_hv * stride_bufk_hv
                + o_k
            )
            tl.store(p_bk, b_k.to(p_bk.dtype.element_ty), mask=mask_k)
            p_bg2 = buf_g + slot * stride_bufg_slot + pos * stride_bufg_pos
            if IS_KDA:
                tl.store(
                    p_bg2 + i_hv * stride_bufg_hv + o_k,
                    b_g.to(p_bg2.dtype.element_ty),
                    mask=mask_k,
                )
            else:
                tl.store(p_bg2 + i_hv * stride_bufg_hv, b_g.to(p_bg2.dtype.element_ty))

        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_o += HV * V
        p_beta += stride_beta_tok
        p_g += HV * K if IS_KDA else HV


# --------------------------------------------------------------------------- #
# UT-transform verify route (chunked delta rule)                               #
# --------------------------------------------------------------------------- #
#
# The serial kernel above walks the T verify tokens one at a time because
# u_s depends on the state after token s-1.  Expanding every token from the
# same rebuilt S_h instead decouples them:
#
#   R_s     = beta_s (v_s - S_h^T (e^{G_s} . k_s))            <- all s in parallel
#   A_{s,s'}= beta_s <e^{G_s-G_{s'}} . k_{s'}, k_s>,  s' < s  <- strictly lower
#   U       = (I + A)^{-1} R                                  <- T x T solve
#   o_s     = S_h^T (e^{G_s} . q_s) + sum_{s'<=s} <e^{G_s-G_{s'}} . k_{s'}, q_s> U_{s'}
#
# with G_s the running sum of log-decays.  The only serial part left is the
# T x T triangular solve, which is O(T^2 V) instead of O(T K V).
#
# Scope: scalar-gate GDN only.  With KDA's per-channel gate, e^{G_s - G_{s'}}
# sits inside the contraction over K, so the pairwise weight cannot be folded
# into a single GEMM without splitting it into e^{G_s} * e^{-G_{s'}} -- and
# e^{-G_{s'}} grows without bound over the window.  KDA therefore stays on the
# serial route, which costs nothing in memory (the whole point of ReplaySSM)
# and only forgoes this throughput optimisation.  Upstream vLLM/SGLang draw
# the same line.


@triton.jit(do_not_specialize=["N", "T_TOT", "T_MAX", "CAP"])
def _replayssm_ut_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    cu_seqlens,
    scale,
    N,
    T_TOT,
    T_MAX,
    CAP,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    BT: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    DOT_MODE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    slot = tl.load(slot_idx + i_n).to(tl.int64)
    if slot < 0:
        o_v = i_v * BV + tl.arange(0, BV)
        p_o = o + (bos * HV + i_hv) * V + o_v
        zero_pad_output(p_o, T, o_v < V, HV * V)
        return

    h, do_flush, base = _replay_cursor(write_pos, slot, T_MAX, CAP)

    o_t = tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_k = o_k < K
    m_v = o_v < V
    m_tk = m_t[:, None] & m_k[None, :]
    m_tv = m_t[:, None] & m_v[None, :]

    # ---- token tiles --------------------------------------------------------
    p_qk = (bos + o_t)[:, None] * (H * K) + i_h * K + o_k[None, :]
    b_k = tl.load(k + p_qk, mask=m_tk, other=0.0).to(tl.float32)
    b_q = tl.load(q + p_qk, mask=m_tk, other=0.0).to(tl.float32)
    if USE_QK_L2NORM_IN_KERNEL:
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 1) + 1e-6)[:, None]
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q, 1) + 1e-6)[:, None]
    b_q = b_q * scale
    b_v = tl.load(
        v + (bos + o_t)[:, None] * (HV * V) + i_hv * V + o_v[None, :],
        mask=m_tv,
        other=0.0,
    ).to(tl.float32)
    b_gt = tl.load(g + (bos + o_t) * HV + i_hv, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + (bos + o_t) * HV + i_hv, mask=m_t, other=0.0).to(tl.float32)

    # running log-decay; padded rows contribute 0 so they never disturb the sum
    b_G = tl.cumsum(b_gt, axis=0)

    # ---- rebuild S_h --------------------------------------------------------
    p_ckpt_hv = (
        ckpt + slot * stride_ckpt_slot + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
    )
    m_h = m_k[:, None] & m_v[None, :]
    b_h = tl.load(p_ckpt_hv, mask=m_h, other=0.0).to(tl.float32)
    b_kw, b_ru, b_decay = _replay_tiles_kmajor(
        buf_k,
        buf_u,
        buf_g,
        slot,
        h,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
        i_hv,
        o_k,
        o_v,
        m_k,
        m_v,
        K,
        V,
        BK,
        BH,
        False,
    )
    b_h = b_h * b_decay[:, None]
    b_h += _replay_dot(b_kw, b_ru, True, DOT_MODE)

    if do_flush:
        tl.store(p_ckpt_hv, b_h.to(p_ckpt_hv.dtype.element_ty), mask=m_h)

    # ---- project the rebuilt state onto every token at once -----------------
    b_eG = exp(b_G)  # <= 1, decays are non-positive
    b_hk = tl.dot((b_k * b_eG[:, None]).to(b_h.dtype), b_h)
    b_hq = tl.dot((b_q * b_eG[:, None]).to(b_h.dtype), b_h)
    b_R = b_beta[:, None] * (b_v - b_hk)

    # ---- pairwise decay weights --------------------------------------------
    # dG = G_s - G_s' is <= 0 for s > s' (log-decays are negative); clamping at
    # 0 is exact there and keeps the masked upper triangle from overflowing.
    b_dG = exp(tl.minimum(b_G[:, None] - b_G[None, :], 0.0))
    m_lo = (o_t[:, None] > o_t[None, :]) & m_t[:, None] & m_t[None, :]
    m_le = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_kk = tl.dot(b_k.to(b_h.dtype), tl.trans(b_k).to(b_h.dtype))
    b_qk = tl.dot(b_q.to(b_h.dtype), tl.trans(b_k).to(b_h.dtype))
    b_A = tl.where(m_lo, b_beta[:, None] * b_dG * b_kk, 0.0)

    # ---- (I + A)^-1, built row by row (same recurrence as solve_tril) -------
    b_Ai = -b_A
    for i in range(1, BT):
        b_row = -tl.sum(tl.where((o_t == i)[:, None], b_A, 0.0), 0)
        b_row = b_row + tl.sum(b_row[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_t == i)[:, None], b_row, b_Ai)
    b_Ai += (o_t[:, None] == o_t[None, :]).to(tl.float32)

    b_U = tl.dot(b_Ai.to(b_h.dtype), b_R.to(b_h.dtype))
    b_o = b_hq + tl.dot(
        tl.where(m_le, b_dG * b_qk, 0.0).to(b_h.dtype), b_U.to(b_h.dtype)
    )

    # ---- write output and records ------------------------------------------
    p_o = o + (bos + o_t)[:, None] * (HV * V) + i_hv * V + o_v[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

    _replay_store_rows(
        buf_u,
        slot,
        i_hv,
        base + o_t,
        o_v,
        b_U,
        m_tv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
    )
    if i_v == 0:
        _replay_store_rows(
            buf_k,
            slot,
            i_hv,
            base + o_t,
            o_k,
            b_k,
            m_tk,
            stride_bufk_slot,
            stride_bufk_pos,
            stride_bufk_hv,
        )
        _replay_store_gates(
            buf_g,
            slot,
            i_hv,
            base + o_t,
            b_gt,
            m_t,
            stride_bufg_slot,
            stride_bufg_pos,
            stride_bufg_hv,
        )


# --------------------------------------------------------------------------- #
# Multi-token verify as matrix products (gfx950)                               #
# --------------------------------------------------------------------------- #
#
# The serial kernel rebuilds S_h over a [K, BV] tile and walks the T verify
# tokens through it, a chain of cross-lane reductions per token.  Here nothing
# is rebuilt: the 2T vectors the window needs (e^{G_t} k_t, e^{G_t} q_t) are
# rows of one [16, K] tile X, so
#
#   X S_h = e^C (X S_0) + ((X K_rec^T) * w) U_rec
#
# and the window's own coupling is a 16x16 problem,
#
#   (I + A) U = B,  A[t,s] = beta_t e^{G_t-G_s} (k_s.k_t)  (s < t),  B_t = beta_t (v_t - (X S_h)_k[t])
#   O = (X S_h)_q + M U,  M[t,s] = e^{G_t-G_s} (k_s.q_t)  (s <= t),
#
# with (I + A)^-1 = (I - A)(I + A^2) exactly (A strictly lower, T <= 4); U and
# O - P come out of one [16, 16] x [16, V] product (k rows: (I + A)^-1, q rows:
# M (I + A)^-1).  The record products are `_replay_dot` mode 2 (bf16 hi/lo on
# the fp32 side; k_j and u_j are bf16 and exact); an fp32 checkpoint and the
# 16x16 products run as fp32 dots, a BF16 checkpoint as mode 2 too.  The small loads are issued before the
# [K, V] checkpoint tile (vector-memory counters retire in order) and the window
# algebra runs while that tile is in flight.  One program owns a whole
# (sequence, v-head) state, so no cross-program record ownership is needed.
#
# Route "mm", which `resolve_replayssm_route` picks for "auto" on the measured
# shape only (`_mm_verify_fits`): gfx950, GDN H=16 HV=48 per rank K=V=128, T=4,
# fp32 or BF16 checkpoint, BF16 records, 16-record ring; native ATOM serving (the
# SGLang plugin takes it only when asked for).  Deployments with that shape, MTP 3
# TP1: Qwen3.8-Flash-Next (fp32 state, or BF16 by --hf-overrides) and the
# Qwen3.5-architecture 27B models (Qwen3.5 / 3.6 / 3.8-27B: BF16 state, the model
# dtype of the base GDN builder).  Timed on Qwen3.8: MI355X, 36 layers of distinct
# cold state, a third of the slots flushing, CUDA graph, us per call, serial route
# (`_serial_launch_config`) -> this: N=3 14.1 -> 12.9, N=4 17.9 -> 14.1, N=8
# 22.4 -> 19.7, N=16 35.5 -> 30.0, N=34 75.0 -> 49.4, N=48 91.5 -> 62.5, N=80
# 134.3 -> 99.3; a BF16 checkpoint (36 layers in one CUDA graph): N=4 16.4 ->
# 10.3, N=16 33.5 -> 21.2, N=34 57.6 -> 35.1, N=80 105.0 -> 70.9.  N=2 is 12.0 ->
# 12.4 and N=1 even, so fewer than 3 sequences run the serial kernel
# (`MM_MIN_SEQS`).

#: Fewest sequences the "mm" route runs `_replayssm_mm3_fwd_kernel` for.
MM_MIN_SEQS = 3


@triton.jit(do_not_specialize=["N", "T_TOT", "T_MAX", "CAP"])
def _replayssm_mm3_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    cu_seqlens,
    scale,
    N,
    T_TOT,
    T_MAX,
    CAP,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BH: tl.constexpr,
    NT: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    stride_beta_tok: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
):
    i_nh = tl.program_id(0)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    slot = tl.load(slot_idx + i_n).to(tl.int64)
    o_v = tl.arange(0, V)
    if slot < 0:  # padded / idle batch entry: zero its rows, as the serial kernel does
        zero_pad_output(o + (bos * HV + i_hv) * V + o_v, T, o_v < V, HV * V)
        return
    o_k = tl.arange(0, K)

    h, do_flush, base = _replay_cursor(write_pos, slot, T_MAX, CAP)

    o_h = tl.arange(0, BH)
    m_h = o_h < h
    b_g1 = tl.load(
        buf_g + slot * stride_bufg_slot + o_h * stride_bufg_pos + i_hv * stride_bufg_hv,
        mask=m_h,
        other=0.0,
    ).to(tl.float32)
    b_rk = tl.load(
        buf_k
        + slot * stride_bufk_slot
        + o_h[:, None] * stride_bufk_pos
        + i_hv * stride_bufk_hv
        + o_k[None, :],
        mask=m_h[:, None],
        other=0.0,
    )
    b_ru = tl.load(
        buf_u
        + slot * stride_bufu_slot
        + o_h[:, None] * stride_bufu_pos
        + i_hv * stride_bufu_hv
        + o_v[None, :],
        mask=m_h[:, None],
        other=0.0,
    )

    # ---- the window's tokens as 16 rows: [k_0..k_{NT-1} | q_0..q_{NT-1} | 0]
    rows = tl.arange(0, 16)
    tok = rows % NT
    is_q = (rows // NT) == 1
    live = (rows < 2 * NT) & (tok < T)
    is_k = (~is_q) & live
    off = ((bos + tok) * H + i_h) * K
    xk = tl.load(k + off[:, None] + o_k[None, :], mask=is_k[:, None], other=0.0).to(
        tl.float32
    )
    xq = tl.load(
        q + off[:, None] + o_k[None, :], mask=(is_q & live)[:, None], other=0.0
    ).to(tl.float32)
    o_t = tl.arange(0, NT)
    g_t = tl.load(g + (bos + o_t) * HV + i_hv, mask=o_t < T, other=0.0).to(tl.float32)
    b_beta = tl.load(
        beta + (bos + tok) * stride_beta_tok + i_hv, mask=is_k, other=0.0
    ).to(tl.float32)
    b_vt = tl.load(
        v + ((bos + tok) * HV + i_hv)[:, None] * V + o_v[None, :],
        mask=is_k[:, None],
        other=0.0,
    ).to(tl.float32)
    # ---- the big load goes out last (vmcnt retires in order: the small loads above must not wait on it)
    p_ckpt = (
        ckpt + slot * stride_ckpt_slot + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
    )
    b_s0 = tl.load(p_ckpt)

    xn = xk + xq
    if USE_QK_L2NORM_IN_KERNEL:
        xn = xn / tl.sqrt(tl.sum(xn * xn, axis=1) + 1e-6)[:, None]
    xn = tl.where(is_q[:, None], xn * scale, xn)
    G_row = tl.sum(tl.where(o_t[None, :] <= tok[:, None], g_t[None, :], 0.0), axis=1)
    x = xn * exp(G_row)[:, None]

    # rows at or past h: zero gate (weight 1) times a zero record row
    b_w, c_tot = _replay_gate_weights(b_g1)
    e_c = exp(c_tot)

    # ---- window-only matrices (independent of the checkpoint)
    #   (I + A) U = B,  A[t,s] = beta_t e^{G_t-G_s} (k_s.k_t)  (s < t),  B_t = beta_t (v_t - P_k[t])
    #   O = P_q + M U,  M[t,s] = e^{G_t-G_s} (k_s.q_t)  (s <= t);  A strictly lower, NT <= 4.
    gram = tl.dot(xn, tl.trans(xn), input_precision="ieee")
    cols = tl.arange(0, 16)
    tok_c = cols % NT
    k_c = cols < NT
    dec = exp(G_row[:, None] - G_row[None, :])
    gd = gram * dec
    a_m = tl.where(
        is_k[:, None] & k_c[None, :] & (cols[None, :] < rows[:, None]),
        gd * b_beta[:, None],
        0.0,
    )
    eye = tl.where(rows[:, None] == cols[None, :], 1.0, 0.0)
    a2 = tl.dot(a_m, a_m, input_precision="ieee")
    inv = tl.dot(eye - a_m, eye + a2, input_precision="ieee")
    m_q = tl.where(
        (is_q & live)[:, None] & k_c[None, :] & (tok_c[None, :] <= tok[:, None]),
        gd,
        0.0,
    )
    c_m = tl.where(is_q[:, None], tl.dot(m_q, inv, input_precision="ieee"), inv)
    xr = _replay_dot(x, tl.trans(b_rk), True, 2) * b_w[None, :]
    p_r = _replay_dot(xr, b_ru, True, 2)

    # ---- P = X S_h = e^C X S_0 + ((X K^T) * w) U
    if b_s0.dtype == tl.bfloat16:
        # A BF16 checkpoint (mamba_ssm_dtype=bfloat16) is exact in BF16: split
        # only the fp32 side, two BF16 MFMAs, instead of an fp32 product.
        p = _replay_dot(x, b_s0, True, 2) * e_c + p_r
    else:
        p = tl.dot(x, b_s0, input_precision="ieee") * e_c + p_r
    if do_flush:
        kw = b_rk.to(tl.float32) * b_w[:, None]
        b_h = b_s0.to(tl.float32) * e_c + _replay_dot(tl.trans(kw), b_ru, True, 2)
        tl.store(p_ckpt, b_h.to(p_ckpt.dtype.element_ty))

    b_b = tl.where(is_k[:, None], b_beta[:, None] * (b_vt - p), 0.0)
    r_m = tl.dot(c_m, b_b, input_precision="ieee")
    tl.store(
        o + ((bos + tok) * HV + i_hv)[:, None] * V + o_v[None, :],
        (p + r_m).to(o.dtype.element_ty),
        mask=(is_q & live)[:, None],
    )
    # k rows: U is r_m, the record key the normalized k
    _replay_store_rows(
        buf_u,
        slot,
        i_hv,
        base + tok,
        o_v,
        r_m,
        is_k[:, None],
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
    )
    _replay_store_rows(
        buf_k,
        slot,
        i_hv,
        base + tok,
        o_k,
        xn,
        is_k[:, None],
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
    )
    _replay_store_gates(
        buf_g,
        slot,
        i_hv,
        base + o_t,
        g_t,
        o_t < T,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
    )


def _mm_verify_fits(
    max_query_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    ckpt_dtype: torch.dtype,
    record_dtype: torch.dtype,
    cache_len: int,
    is_kda: bool,
) -> bool:
    """Whether the "mm" verify (`_replayssm_mm3_fwd_kernel`) takes this layer.

    Only the shape it was measured on: gfx950, a scalar gate (GDN) with
    per-head beta, a 4-token window (MTP 3), 48 v-heads per rank (TP1 of
    Qwen3.8-Flash-Next and of the Qwen3.5 / 3.6 / 3.8-27B models), K = V =
    128, an fp32 or BF16 checkpoint, BF16 k / u records (the
    record products split only the fp32 side) and the default 16-record ring (the
    kernel's record tile is sized from it).  (I + A)^-1 = (I - A)(I + A^2) is
    exact only up to 4 tokens.

    Precondition, not checked here: ``beta`` is one scalar per head, shape
    ``[T, HV]`` (``beta.ndim != v.ndim``); the kernel has no per-channel
    (``IS_BETA_HEADWISE``) path.  Every ATOM GDN layer passes that form, from
    `fused_gdn_gating` or, on a fused-gate verify step (ATOM_GDN_FUSED_GATE),
    from the conv launch (`causal_conv1d_update(gating=...)`), which yields
    the same ``[T, HV]`` beta; the route is fixed before any beta is seen.
    """
    return (
        not is_kda
        and max_query_len == 4
        and num_v_heads == 48
        and head_k_dim == 128
        and head_v_dim == 128
        and cache_len == 16
        and ckpt_dtype in (torch.float32, torch.bfloat16)
        and record_dtype == torch.bfloat16
        and get_gfx_runtime() == "gfx950"
    )


def resolve_replayssm_route(
    route: str,
    *,
    max_query_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    ckpt_dtype: torch.dtype,
    record_dtype: torch.dtype,
    cache_len: int,
    is_kda: bool = False,
    auto_mm: bool = True,
    auto_factorized: bool = False,
) -> str:
    """The ``route`` a layer passes to `replayssm_gated_delta_rule`, decided
    once when its record pool is laid out (fixed verify window, pool dtypes,
    record ring length, per-rank head geometry), not per call.

    ``"auto"`` becomes ``"mm"`` where `_mm_verify_fits` and ``auto_mm``;
    SGLang may opt into ``"factorized"`` on MI308X with 80 physical CUs
    (independent of ``CU_NUM``), a four-token window, cache 32, K=V=128,
    fp32 checkpoint and BF16 records. Native ATOM keeps its existing default
    until serving is measured there.
    Explicit special routes must fit; ``"serial"`` restores the serial kernel.
    """
    if route not in REPLAYSSM_ROUTES:
        raise ValueError(
            f"unknown replayssm route {route!r}; expected " + "|".join(REPLAYSSM_ROUTES)
        )
    if route in ("auto", "factorized"):
        factorized_fits = (
            not is_kda
            and 1 <= max_query_len <= 4
            and head_k_dim == head_v_dim == 128
            and ckpt_dtype == torch.float32
            and record_dtype == torch.bfloat16
            and 2 * max_query_len <= cache_len <= max_query_len + 64
            and get_gfx_runtime() == "gfx942"
        )
        if route == "factorized":
            if not factorized_fits:
                raise ValueError(
                    "replayssm route='factorized' needs gfx942 scalar-gate GDN "
                    "with per-head beta, T=1..4, K=V=128, fp32 checkpoint, "
                    "BF16 records and 2*T <= cache_len <= T+64"
                )
            return route
        if (
            factorized_fits
            and auto_factorized
            and max_query_len == 4
            and cache_len == 32
            and num_v_heads in (8, 16, 32)
            and torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            == 80
        ):
            return "factorized"
    if route not in ("auto", "mm"):
        return route
    fits = _mm_verify_fits(
        max_query_len,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        ckpt_dtype,
        record_dtype,
        cache_len,
        is_kda,
    )
    if route == "mm":
        if not fits:
            raise ValueError(
                "replayssm route='mm' needs gfx950, GDN with per-head beta, a "
                "4-token window, 48 v-heads per rank, K = V = 128, an fp32 or "
                "BF16 checkpoint, BF16 records and a 16-record ring"
            )
        return "mm"
    return "mm" if fits and auto_mm else "auto"


@triton.jit
def _rnorm_qk_vec(ptr, off, mask, scale, USE_NORM: tl.constexpr):
    if USE_NORM:
        x = tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)
        return scale / tl.sqrt(tl.sum(x * x) + 1e-6)
    return scale


@triton.jit
def _load_qk_vec(
    q, k, bos, t_idx, T, H, i_h, K, o_k, mask_k, scale, USE_NORM: tl.constexpr
):
    valid = t_idx < T
    off = ((bos + t_idx) * H + i_h) * K + o_k
    bq = tl.load(q + off, mask=mask_k & valid, other=0.0).to(tl.float32)
    bk = tl.load(k + off, mask=mask_k & valid, other=0.0).to(tl.float32)
    if USE_NORM:
        bq = bq / tl.sqrt(tl.sum(bq * bq) + 1e-6)
        bk = bk / tl.sqrt(tl.sum(bk * bk) + 1e-6)
    bq = bq * scale
    return tl.where(valid, bq, 0.0), tl.where(valid, bk, 0.0)


@triton.jit(do_not_specialize=["N", "T_TOT", "T_MAX", "CAP"])
def _replayssm_factorized_t4_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    cu_seqlens,
    scale,
    N,
    T_TOT,
    T_MAX,
    CAP,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    BK_TILE: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    stride_beta_tok: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
):
    """Factorized scalar-gate ReplaySSM for 1 <= T <= 4 with NV=1 (BV=V=128).

    Streams the checkpoint S_0 once in BK_TILE slices to compute S_0^T @ K[0..3]
    and S_0^T @ Q[0..3] without materializing S_h [K, V] on non-flush steps,
    then runs the 4-step recurrence purely on [V] vectors. Because NV == 1,
    each (slot, i_hv) is owned by a single CTA with zero cross-CTA barrier.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return

    slot = tl.load(slot_idx + i_n).to(tl.int64)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    if slot < 0:
        p_o = o + (bos * HV + i_hv) * V + o_v
        zero_pad_output(p_o, T, mask_v, HV * V)
        return

    h, do_flush, base = _replay_cursor(write_pos, slot, T_MAX, CAP)

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    p_ckpt = ckpt + slot * stride_ckpt_slot + i_hv * K * V

    # Pass 1: stream S_0 in BK_TILE slices before loading record buffers so
    # record tiles do not occupy VGPRs across the checkpoint scan.
    s0k0 = tl.zeros([BV], dtype=tl.float32)
    s0k1 = tl.zeros([BV], dtype=tl.float32)
    s0k2 = tl.zeros([BV], dtype=tl.float32)
    s0k3 = tl.zeros([BV], dtype=tl.float32)
    s0q0 = tl.zeros([BV], dtype=tl.float32)
    s0q1 = tl.zeros([BV], dtype=tl.float32)
    s0q2 = tl.zeros([BV], dtype=tl.float32)
    s0q3 = tl.zeros([BV], dtype=tl.float32)

    qr0 = _rnorm_qk_vec(
        q,
        ((bos + 0) * H + i_h) * K + o_k,
        mask_k & (0 < T),
        scale,
        USE_QK_L2NORM_IN_KERNEL,
    )
    kr0 = _rnorm_qk_vec(
        k,
        ((bos + 0) * H + i_h) * K + o_k,
        mask_k & (0 < T),
        1.0,
        USE_QK_L2NORM_IN_KERNEL,
    )
    qr1 = _rnorm_qk_vec(
        q,
        ((bos + 1) * H + i_h) * K + o_k,
        mask_k & (1 < T),
        scale,
        USE_QK_L2NORM_IN_KERNEL,
    )
    kr1 = _rnorm_qk_vec(
        k,
        ((bos + 1) * H + i_h) * K + o_k,
        mask_k & (1 < T),
        1.0,
        USE_QK_L2NORM_IN_KERNEL,
    )
    qr2 = _rnorm_qk_vec(
        q,
        ((bos + 2) * H + i_h) * K + o_k,
        mask_k & (2 < T),
        scale,
        USE_QK_L2NORM_IN_KERNEL,
    )
    kr2 = _rnorm_qk_vec(
        k,
        ((bos + 2) * H + i_h) * K + o_k,
        mask_k & (2 < T),
        1.0,
        USE_QK_L2NORM_IN_KERNEL,
    )
    qr3 = _rnorm_qk_vec(
        q,
        ((bos + 3) * H + i_h) * K + o_k,
        mask_k & (3 < T),
        scale,
        USE_QK_L2NORM_IN_KERNEL,
    )
    kr3 = _rnorm_qk_vec(
        k,
        ((bos + 3) * H + i_h) * K + o_k,
        mask_k & (3 < T),
        1.0,
        USE_QK_L2NORM_IN_KERNEL,
    )

    for k_start in tl.static_range(0, BK, BK_TILE):
        ok = k_start + tl.arange(0, BK_TILE)
        mk = ok < K
        b_s = tl.load(
            p_ckpt + ok[:, None] * V + o_v[None, :],
            mask=mk[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
        bk0 = (
            tl.load(
                k + ((bos + 0) * H + i_h) * K + ok, mask=mk & (0 < T), other=0.0
            ).to(tl.float32)
            * kr0
        )
        bq0 = (
            tl.load(
                q + ((bos + 0) * H + i_h) * K + ok, mask=mk & (0 < T), other=0.0
            ).to(tl.float32)
            * qr0
        )
        s0k0 += tl.sum(b_s * bk0[:, None], 0)
        s0q0 += tl.sum(b_s * bq0[:, None], 0)
        bk1 = (
            tl.load(
                k + ((bos + 1) * H + i_h) * K + ok, mask=mk & (1 < T), other=0.0
            ).to(tl.float32)
            * kr1
        )
        bq1 = (
            tl.load(
                q + ((bos + 1) * H + i_h) * K + ok, mask=mk & (1 < T), other=0.0
            ).to(tl.float32)
            * qr1
        )
        s0k1 += tl.sum(b_s * bk1[:, None], 0)
        s0q1 += tl.sum(b_s * bq1[:, None], 0)
        bk2 = (
            tl.load(
                k + ((bos + 2) * H + i_h) * K + ok, mask=mk & (2 < T), other=0.0
            ).to(tl.float32)
            * kr2
        )
        bq2 = (
            tl.load(
                q + ((bos + 2) * H + i_h) * K + ok, mask=mk & (2 < T), other=0.0
            ).to(tl.float32)
            * qr2
        )
        s0k2 += tl.sum(b_s * bk2[:, None], 0)
        s0q2 += tl.sum(b_s * bq2[:, None], 0)
        bk3 = (
            tl.load(
                k + ((bos + 3) * H + i_h) * K + ok, mask=mk & (3 < T), other=0.0
            ).to(tl.float32)
            * kr3
        )
        bq3 = (
            tl.load(
                q + ((bos + 3) * H + i_h) * K + ok, mask=mk & (3 < T), other=0.0
            ).to(tl.float32)
            * qr3
        )
        s0k3 += tl.sum(b_s * bk3[:, None], 0)
        s0q3 += tl.sum(b_s * bq3[:, None], 0)

    # Pass 2: committed record weights and projections
    o_h = tl.arange(0, BH)
    m_h = o_h < h
    b_g1 = tl.load(
        buf_g + slot * stride_bufg_slot + o_h * stride_bufg_pos + i_hv * stride_bufg_hv,
        mask=m_h,
        other=0.0,
    ).to(tl.float32)
    b_w, c_h = _replay_gate_weights(b_g1)
    b_w = tl.where(m_h, b_w, 0.0)
    b_decay = exp(c_h)
    b_ru = tl.load(
        buf_u
        + slot * stride_bufu_slot
        + o_h[:, None] * stride_bufu_pos
        + i_hv * stride_bufu_hv
        + o_v[None, :],
        mask=m_h[:, None] & mask_v[None, :],
        other=0.0,
    ).to(tl.float32)
    b_rk = (
        tl.load(
            buf_k
            + slot * stride_bufk_slot
            + o_h[:, None] * stride_bufk_pos
            + i_hv * stride_bufk_hv
            + o_k[None, :],
            mask=m_h[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        * b_w[:, None]
    )

    # All checkpoint projections finish before any wave overwrites S_0.
    tl.debug_barrier()

    if do_flush:
        for k_start in tl.static_range(0, BK, BK_TILE):
            ok = k_start + tl.arange(0, BK_TILE)
            mk = ok < K
            b_h_tile = (
                tl.load(
                    p_ckpt + ok[:, None] * V + o_v[None, :],
                    mask=mk[:, None] & mask_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                * b_decay
            )
            for j in range(h):
                w_j = tl.sum(tl.where(o_h == j, b_w, 0.0))
                rk_j = (
                    tl.load(
                        buf_k
                        + slot * stride_bufk_slot
                        + j * stride_bufk_pos
                        + i_hv * stride_bufk_hv
                        + ok,
                        mask=mk,
                        other=0.0,
                    ).to(tl.float32)
                    * w_j
                )
                ru_j = tl.load(
                    buf_u
                    + slot * stride_bufu_slot
                    + j * stride_bufu_pos
                    + i_hv * stride_bufu_hv
                    + o_v,
                    mask=mask_v,
                    other=0.0,
                ).to(tl.float32)
                b_h_tile += rk_j[:, None] * ru_j[None, :]
            tl.store(
                p_ckpt + ok[:, None] * V + o_v[None, :],
                b_h_tile.to(ckpt.dtype.element_ty),
                mask=mk[:, None] & mask_v[None, :],
            )

    q0, k0 = _load_qk_vec(
        q, k, bos, 0, T, H, i_h, K, o_k, mask_k, scale, USE_QK_L2NORM_IN_KERNEL
    )
    q1, k1 = _load_qk_vec(
        q, k, bos, 1, T, H, i_h, K, o_k, mask_k, scale, USE_QK_L2NORM_IN_KERNEL
    )
    q2, k2 = _load_qk_vec(
        q, k, bos, 2, T, H, i_h, K, o_k, mask_k, scale, USE_QK_L2NORM_IN_KERNEL
    )
    q3, k3 = _load_qk_vec(
        q, k, bos, 3, T, H, i_h, K, o_k, mask_k, scale, USE_QK_L2NORM_IN_KERNEL
    )

    rk0 = tl.sum(tl.sum(b_rk * k0[None, :], 1)[:, None] * b_ru, 0)
    rq0 = tl.sum(tl.sum(b_rk * q0[None, :], 1)[:, None] * b_ru, 0)
    rk1 = tl.sum(tl.sum(b_rk * k1[None, :], 1)[:, None] * b_ru, 0)
    rq1 = tl.sum(tl.sum(b_rk * q1[None, :], 1)[:, None] * b_ru, 0)
    rk2 = tl.sum(tl.sum(b_rk * k2[None, :], 1)[:, None] * b_ru, 0)
    rq2 = tl.sum(tl.sum(b_rk * q2[None, :], 1)[:, None] * b_ru, 0)
    rk3 = tl.sum(tl.sum(b_rk * k3[None, :], 1)[:, None] * b_ru, 0)
    rq3 = tl.sum(tl.sum(b_rk * q3[None, :], 1)[:, None] * b_ru, 0)

    # Finish every history read before overwriting flushed record rows.
    # Later tokens consume SSA vectors, not this launch's stored records.
    tl.debug_barrier()

    # Pass 3: 4-step recurrence purely on [BV] vectors
    g0 = tl.load(g + (bos + 0) * HV + i_hv).to(tl.float32)
    G0 = g0
    eG0 = exp(G0)
    eCG0 = exp(c_h + G0)
    v0 = tl.load(v + ((bos + 0) * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
        tl.float32
    )
    b0 = tl.load(beta + (bos + 0) * stride_beta_tok + i_hv).to(tl.float32)
    u0 = b0 * (v0 - (eCG0 * s0k0 + eG0 * rk0))
    out0 = eCG0 * s0q0 + eG0 * rq0 + tl.sum(k0 * q0) * u0
    tl.store(
        o + ((bos + 0) * HV + i_hv) * V + o_v, out0.to(o.dtype.element_ty), mask=mask_v
    )
    _replay_store_token(
        buf_k,
        buf_u,
        buf_g,
        slot,
        i_hv,
        base,
        o_k,
        k0,
        u0,
        g0,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
    )

    if T > 1:
        g1 = tl.load(g + (bos + 1) * HV + i_hv).to(tl.float32)
        G1 = G0 + g1
        eG1 = exp(G1)
        eCG1 = exp(c_h + G1)
        e10 = exp(g1)
        v1 = tl.load(v + ((bos + 1) * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        b1 = tl.load(beta + (bos + 1) * stride_beta_tok + i_hv).to(tl.float32)
        u1 = b1 * (v1 - (eCG1 * s0k1 + eG1 * rk1 + (e10 * tl.sum(k0 * k1)) * u0))
        out1 = (
            eCG1 * s0q1
            + eG1 * rq1
            + (e10 * tl.sum(k0 * q1)) * u0
            + tl.sum(k1 * q1) * u1
        )
        tl.store(
            o + ((bos + 1) * HV + i_hv) * V + o_v,
            out1.to(o.dtype.element_ty),
            mask=mask_v,
        )
        _replay_store_token(
            buf_k,
            buf_u,
            buf_g,
            slot,
            i_hv,
            base + 1,
            o_k,
            k1,
            u1,
            g1,
            stride_bufk_slot,
            stride_bufk_pos,
            stride_bufk_hv,
            stride_bufu_slot,
            stride_bufu_pos,
            stride_bufu_hv,
            stride_bufg_slot,
            stride_bufg_pos,
            stride_bufg_hv,
        )
    else:
        g1 = 0.0
        u1 = tl.zeros([BV], dtype=tl.float32)
        G1 = G0

    if T > 2:
        g2 = tl.load(g + (bos + 2) * HV + i_hv).to(tl.float32)
        G2 = G1 + g2
        eG2 = exp(G2)
        eCG2 = exp(c_h + G2)
        e20 = exp(g1 + g2)
        e21 = exp(g2)
        v2 = tl.load(v + ((bos + 2) * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        b2 = tl.load(beta + (bos + 2) * stride_beta_tok + i_hv).to(tl.float32)
        u2 = b2 * (
            v2
            - (
                eCG2 * s0k2
                + eG2 * rk2
                + (e20 * tl.sum(k0 * k2)) * u0
                + (e21 * tl.sum(k1 * k2)) * u1
            )
        )
        out2 = (
            eCG2 * s0q2
            + eG2 * rq2
            + (e20 * tl.sum(k0 * q2)) * u0
            + (e21 * tl.sum(k1 * q2)) * u1
            + tl.sum(k2 * q2) * u2
        )
        tl.store(
            o + ((bos + 2) * HV + i_hv) * V + o_v,
            out2.to(o.dtype.element_ty),
            mask=mask_v,
        )
        _replay_store_token(
            buf_k,
            buf_u,
            buf_g,
            slot,
            i_hv,
            base + 2,
            o_k,
            k2,
            u2,
            g2,
            stride_bufk_slot,
            stride_bufk_pos,
            stride_bufk_hv,
            stride_bufu_slot,
            stride_bufu_pos,
            stride_bufu_hv,
            stride_bufg_slot,
            stride_bufg_pos,
            stride_bufg_hv,
        )
    else:
        g2 = 0.0
        u2 = tl.zeros([BV], dtype=tl.float32)
        G2 = G1

    if T > 3:
        g3 = tl.load(g + (bos + 3) * HV + i_hv).to(tl.float32)
        G3 = G2 + g3
        eG3 = exp(G3)
        eCG3 = exp(c_h + G3)
        e30 = exp(g1 + g2 + g3)
        e31 = exp(g2 + g3)
        e32 = exp(g3)
        v3 = tl.load(v + ((bos + 3) * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        b3 = tl.load(beta + (bos + 3) * stride_beta_tok + i_hv).to(tl.float32)
        u3 = b3 * (
            v3
            - (
                eCG3 * s0k3
                + eG3 * rk3
                + (e30 * tl.sum(k0 * k3)) * u0
                + (e31 * tl.sum(k1 * k3)) * u1
                + (e32 * tl.sum(k2 * k3)) * u2
            )
        )
        out3 = (
            eCG3 * s0q3
            + eG3 * rq3
            + (e30 * tl.sum(k0 * q3)) * u0
            + (e31 * tl.sum(k1 * q3)) * u1
            + (e32 * tl.sum(k2 * q3)) * u2
            + tl.sum(k3 * q3) * u3
        )
        tl.store(
            o + ((bos + 3) * HV + i_hv) * V + o_v,
            out3.to(o.dtype.element_ty),
            mask=mask_v,
        )
        _replay_store_token(
            buf_k,
            buf_u,
            buf_g,
            slot,
            i_hv,
            base + 3,
            o_k,
            k3,
            u3,
            g3,
            stride_bufk_slot,
            stride_bufk_pos,
            stride_bufk_hv,
            stride_bufu_slot,
            stride_bufu_pos,
            stride_bufu_hv,
            stride_bufg_slot,
            stride_bufg_pos,
            stride_bufg_hv,
        )


def _serial_launch_config(
    N: int,
    HV: int,
    V: int,
    max_query_len: int,
    is_kda: bool,
) -> tuple[int, int, int]:
    """(BV, num_warps, num_stages) for `_replayssm_fwd_kernel`.

    Large batches (swept on gfx950 over bs 32..256, T 2..16, both the Qwen3.5
    and Kimi-K3 head shapes): BV=64 with a single warp wins across the board.
    BV=32 doubles the number of programs and replicates the per-token
    l2norm/loads; BV=128 overflows the register budget.

    Small multi-token verify batches are latency bound instead: at BV=64 the
    grid is only 2 * N * HV single-warp programs. Splitting V into 16-wide
    slices (4x the programs, 1/4 the state tile each) wins up to N * HV = 768
    (out-of-tree benchmark, gfx950, H=4 HV=16 K=V=128 T=4, cold
    cache, us at BV=64 -> 16): bs1 19.9->9.3, bs6 20.2->12.2, bs16 23.3->19.2,
    bs32 33.3->28.7, bs48 38.5->36.4, bs64 even. T=1 takes the T1_* paths,
    where BV=64 stays best; num_stages is flat either way.

    On a gfx942 80-CU partition, a restored-hot serial graph sweep at K=V=128
    improved both nonflush and flush intervals through N*HV=384. At 768 the
    nonflush interval regressed, so gfx942 uses the conservative 384 bound.
    TP1/4/8, T=2/3, CAP=8/32 and bf16 g/record-g were tested individually;
    other CU partitions remain unmeasured. T=1 keeps the existing config.
    The gfx1250 ladder remains gated to its measured shape.
    """
    if (
        not is_kda
        and max_query_len > 1
        and (
            (N * HV <= 768 and get_gfx_runtime() == "gfx950")
            or (N * HV <= 384 and get_gfx_runtime() == "gfx942")
        )
    ):
        return min(triton.next_power_of_2(V), 16), 1, 3
    if (
        not is_kda
        and HV == 48
        and V == 128
        and max_query_len == 4
        and get_gfx_runtime() == "gfx1250"
    ):
        # gfx1250, Qwen3.8 H=16 HV=48 K=V=128 T=4, cold state, CUDA graph,
        # us at BV=64 -> chosen BV: bs1 9.3 -> 6.6 (BV16), bs4 9.5 -> 8.3
        # (BV16), bs8 10.5 -> 10.5 (BV64), bs16 20.6 -> 18.7 (BV32), bs48
        # 49.3 -> 43.7 (BV32), bs128 128.7 -> 113.1 (BV32). num_warps=2 is
        # slower at every size.
        if N * HV <= 192:
            bv = 16
        elif N * HV <= 384:
            bv = 64
        else:
            bv = 32
        return min(triton.next_power_of_2(V), bv), 1, 3
    return min(triton.next_power_of_2(V), 64), 1, 3


def replayssm_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ckpt: torch.Tensor,
    buf_k: torch.Tensor,
    buf_u: torch.Tensor,
    buf_g: torch.Tensor,
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    route: str = "auto",
    o: torch.Tensor | None = None,
    fork_slots: torch.Tensor | None = None,
    *,
    flush_arrivals: torch.Tensor,
    flush_wait: str,
) -> torch.Tensor:
    """ReplaySSM forward for one linear-attention layer.

    Args:
        q, k: ``[1, T_tot, H, K]``
        v: ``[1, T_tot, HV, V]``
        g: ``[1, T_tot, HV]`` (GDN) or ``[1, T_tot, HV, K]`` (KDA)
        beta: ``[1, T_tot, HV]`` or ``[1, T_tot, HV, V]``
        ckpt: ``[num_slots, HV, K, V]`` checkpoint pool (mutated on flush)
        buf_k / buf_u / buf_g: record buffers, see ``replayssm_buffer_shapes``
        write_pos: ``[num_slots]`` int32 committed-record cursor; advance with
            :func:`replayssm_commit` once per forward, never here
        slot_idx: ``[N]`` int32, ``PAD_SLOT_ID`` for idle entries
        max_query_len: the ``T`` used by the flush predicate; must match the
            value passed to :func:`replayssm_commit` in the same step
        route: ``"serial"`` walks tokens one at a time and restores the
            previous serial kernel; ``"ut"`` uses the scalar-gate UT transform.
            ``"auto"`` uses UT at long windows, serial otherwise. Resolve it
            once per pool with :func:`resolve_replayssm_route`: native gfx950
            can select ``"mm"``; measured SGLang MI308X 80-CU T4/cache32
            pools can select ``"factorized"`` (K=V=128, fp32 checkpoint,
            BF16 records). MM below ``MM_MIN_SEQS`` or factorized below
            N*HV=128 falls back to serial. Explicit special routes must be
            validated by the resolver before calling this function.
        o: optional contiguous ``[T_tot, HV, V]`` destination (e.g. a slice of
            the layer's output buffer); the kernel writes into it directly
            instead of a fresh tensor, saving the caller a device copy.
        fork_slots: a state fork's (write, source) slot pairs, see
            :func:`seed_forked_slots`.
        flush_arrivals: zero-initialized contiguous int32 ``[num_slots, HV]``
            scratch owned by this layer's record pool, retained through queued
            work and graph replay. A flushing launch resets the counters it uses.
        flush_wait: :func:`replayssm_flush_wait` resolved once at pool creation.

    Returns:
        ``o`` of shape ``[1, T_tot, HV, V]`` -- same leading-batch convention
        as :func:`fused_recurrent_gated_delta_rule`, so this is a drop-in
        replacement at the call sites in ``attention_gdn.py``.
    """
    assert q.shape[0] == 1, "varlen layout expected (B == 1)"
    seed_forked_slots(ckpt, fork_slots)
    _, T_tot, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = cu_seqlens.numel() - 1
    cap = buf_k.shape[2]
    if scale is None:
        scale = K**-0.5
    assert flush_threshold_ok(cap, max_query_len), (
        f"replayssm cache_len={cap} must be >= 2*max_query_len="
        f"{2 * max_query_len}; otherwise the record buffer overruns"
    )

    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1, "K must fit one block"

    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    if o is None:
        o = q.new_empty(1, T_tot, HV, V)
    else:
        assert o.shape == (T_tot, HV, V) and o.is_contiguous() and o.dtype == q.dtype
        o = o.unsqueeze(0)

    if route == "mm":
        if N >= MM_MIN_SEQS:
            _replayssm_mm3_fwd_kernel[(N * HV,)](
                q,
                k,
                v,
                g,
                beta,
                o,
                ckpt,
                buf_k,
                buf_u,
                buf_g,
                write_pos,
                slot_idx,
                cu_seqlens,
                scale,
                N,
                T_tot,
                max_query_len,
                cap,
                H=H,
                HV=HV,
                K=K,
                V=V,
                BH=max(16, triton.next_power_of_2(cap - max_query_len)),
                NT=triton.next_power_of_2(max_query_len),
                stride_ckpt_slot=ckpt.stride(0),
                stride_bufk_slot=buf_k.stride(0),
                stride_bufk_pos=buf_k.stride(2),
                stride_bufk_hv=buf_k.stride(1),
                stride_bufu_slot=buf_u.stride(0),
                stride_bufu_pos=buf_u.stride(2),
                stride_bufu_hv=buf_u.stride(1),
                stride_bufg_slot=buf_g.stride(0),
                stride_bufg_pos=buf_g.stride(2),
                stride_bufg_hv=buf_g.stride(1),
                stride_beta_tok=beta.stride(1),
                USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                num_warps=4,
                num_stages=1,
            )
            return o
        route = "serial"  # 1-2 sequences: the tuned serial kernel is as fast
    elif route not in REPLAYSSM_ROUTES:
        raise ValueError(
            f"unknown replayssm route {route!r}; expected " + "|".join(REPLAYSSM_ROUTES)
        )
    ut_eligible = (not is_kda) and beta.ndim != v.ndim and max_query_len > 1
    if route == "auto":
        # Measured crossover on gfx950 (MI355X), Qwen3.5-like shape
        # H=2 HV=16 K=V=128 bf16, bs=128, best config per route:
        #   T=  2   3   4   6   8  12  16
        #   ut/serial 1.70 1.63 1.40 1.45 1.08 0.98 0.78
        # The UT transform only pays once the verify window is long enough to
        # amortise the T x T solve and the GEMM setup; below that the serial
        # chain is just four dependent rank-1 updates and wins outright.
        # Practical MTP windows (mtp_k = 1..3, i.e. T = 2..4) sit firmly on
        # the serial side, so `auto` only reaches for UT at long windows.
        route = "ut" if ut_eligible and max_query_len >= UT_MIN_QUERY_LEN else "serial"
    if route == "ut":
        if not ut_eligible:
            raise ValueError(
                "replayssm route='ut' requires a scalar gate (not KDA), "
                "non-headwise beta, and max_query_len > 1"
            )
        # One program per (sequence, v-head): the [T, K] work (loads, l2norm,
        # the K.K^T and Q.K^T gemms) does not depend on the V split, so
        # splitting V would replicate it NV times.  Measured 2.9x worse at
        # BV=32/NV=4 than BV=V/NV=1.
        BV_UT = triton.next_power_of_2(V)
        BT = triton.next_power_of_2(max_query_len)
        BH_UT = max(16, triton.next_power_of_2(cap - max_query_len))
        _replayssm_ut_fwd_kernel[(1, N * HV)](
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            o=o,
            ckpt=ckpt,
            buf_k=buf_k,
            buf_u=buf_u,
            buf_g=buf_g,
            write_pos=write_pos,
            slot_idx=slot_idx,
            cu_seqlens=cu_seqlens,
            scale=scale,
            N=N,
            T_TOT=T_tot,
            T_MAX=max_query_len,
            CAP=cap,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV_UT,
            BH=BH_UT,
            BT=BT,
            stride_ckpt_slot=ckpt.stride(0),
            stride_bufk_slot=buf_k.stride(0),
            stride_bufk_pos=buf_k.stride(2),
            stride_bufk_hv=buf_k.stride(1),
            stride_bufu_slot=buf_u.stride(0),
            stride_bufu_pos=buf_u.stride(2),
            stride_bufu_hv=buf_u.stride(1),
            stride_bufg_slot=buf_g.stride(0),
            stride_bufg_pos=buf_g.stride(2),
            stride_bufg_hv=buf_g.stride(1),
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            DOT_MODE=_replay_dot_mode(buf_u.dtype),
            num_warps=4 if BT >= 16 else 2,
            num_stages=2,
        )
        return o

    if route == "factorized" and N * HV >= 128:
        BH = max(16, triton.next_power_of_2(cap - max_query_len))
        _replayssm_factorized_t4_fwd_kernel[(1, N * HV)](
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            o=o,
            ckpt=ckpt,
            buf_k=buf_k,
            buf_u=buf_u,
            buf_g=buf_g,
            write_pos=write_pos,
            slot_idx=slot_idx,
            cu_seqlens=cu_seqlens,
            scale=scale,
            N=N,
            T_TOT=T_tot,
            T_MAX=max_query_len,
            CAP=cap,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=128,
            BV=128,
            BH=BH,
            BK_TILE=64,
            stride_ckpt_slot=ckpt.stride(0),
            stride_bufk_slot=buf_k.stride(0),
            stride_bufk_pos=buf_k.stride(2),
            stride_bufk_hv=buf_k.stride(1),
            stride_bufu_slot=buf_u.stride(0),
            stride_bufu_pos=buf_u.stride(2),
            stride_bufu_hv=buf_u.stride(1),
            stride_bufg_slot=buf_g.stride(0),
            stride_bufg_pos=buf_g.stride(2),
            stride_bufg_hv=buf_g.stride(1),
            stride_beta_tok=beta.stride(1),
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            # Two waves favor measured non-flush cost across T1..4/BH16/32/64.
            # BH64 spills are measured; no spill-free/every-step speedup is claimed.
            # MI308X/80-CU two-wave stage1/2 sweep: T1..4 x BH16/32/64,
            # flush/non-flush, N*HV=128. Reset+launch medians differ by <0.64%
            # with identical spill counts; retain stage2, not a per-tile policy.
            num_warps=2,
            num_stages=2,
        )
        return o

    BV, num_warps, num_stages = _serial_launch_config(
        N,
        HV,
        V,
        max_query_len,
        is_kda,
    )
    NV = triton.cdiv(V, BV)
    # Replay tile height: the cursor can reach cap - max_query_len before a
    # flush resets it, and `tl.dot` wants at least 16 rows on CDNA, so a
    # short buffer pads rather than shrinks.
    BH = max(16, triton.next_power_of_2(cap - max_query_len))
    _replayssm_fwd_kernel[(NV, N * HV)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        flush_arrivals=flush_arrivals,
        WAIT=flush_wait,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        scale=scale,
        N=N,
        T_TOT=T_tot,
        T_MAX=max_query_len,
        CAP=cap,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BH=BH,
        stride_ckpt_slot=ckpt.stride(0),
        stride_bufk_slot=buf_k.stride(0),
        stride_bufk_pos=buf_k.stride(2),
        stride_bufk_hv=buf_k.stride(1),
        stride_bufu_slot=buf_u.stride(0),
        stride_bufu_pos=buf_u.stride(2),
        stride_bufu_hv=buf_u.stride(1),
        stride_bufg_slot=buf_g.stride(0),
        stride_bufg_pos=buf_g.stride(2),
        stride_bufg_hv=buf_g.stride(1),
        stride_beta_tok=beta.stride(1),
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        DOT_MODE=_replay_dot_mode(buf_u.dtype),
        T1_FAST=max_query_len == 1,
        T1_TILED=(max_query_len == 1) and not is_kda,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o


# --------------------------------------------------------------------------- #
# KDA variant (Kimi-K3): fused gating + transposed state layout                #
# --------------------------------------------------------------------------- #
#
# Kimi's linear-attention layer calls `fused_sigmoid_gating_delta_rule_update`
# rather than the GDN entry, and that kernel differs in two ways that matter
# here, so it gets its own ReplaySSM kernel instead of more constexpr branches
# on the GDN one (which is already carrying production validation):
#
# 1. The state is laid out [slot, HV, V, K] -- the transpose of the GDN pool's
#    [slot, HV, K, V]. Same recurrence, written on S^T:
#        S^T <- S^T diag(a) + u k^T
#    so the ReplaySSM expansion carries over unchanged; only the reduction axis
#    and the pointer arithmetic move.
# 2. The gate is computed *inside* the kernel from (A_log, a, dt_bias) instead
#    of being passed in pre-computed, and Kimi uses a lower-bounded sigmoid
#    gate rather than GDN's -exp(A)*softplus. `a` and `dt_bias` are per-K-channel.
#
# The records are still (k, u, g); `g` is a [K] vector per token here, which
# `replayssm_buffer_shapes(is_kda=True)` already accounts for.


@triton.jit
def _kda_log_decay(x, b_A, LOWER_BOUND, USE_LOWER_BOUND):
    """KDA's log-decay of ``x = a + dt_bias``, elementwise over any shape."""
    if USE_LOWER_BOUND:
        return LOWER_BOUND * tl.sigmoid(tl.exp(b_A) * x)
    softplus_x = tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)
    return -tl.exp(b_A) * softplus_x


@triton.jit
def _kda_gate(A_log_ptr, a_ptr, dt_bias_ptr, mask_k, LOWER_BOUND, USE_LOWER_BOUND):
    """Per-K-channel log-decay, matching fused_sigmoid_gating's two branches."""
    x = tl.load(a_ptr, mask=mask_k, other=0.0).to(tl.float32) + tl.load(
        dt_bias_ptr, mask=mask_k, other=0.0
    ).to(tl.float32)
    b_A = tl.load(A_log_ptr).to(tl.float32)
    return _kda_log_decay(x, b_A, LOWER_BOUND, USE_LOWER_BOUND)


@triton.jit(do_not_specialize=["N", "T_TOT", "T_MAX", "CAP"])
def _replayssm_kda_fwd_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    flush_arrivals,
    WAIT: tl.constexpr,
    write_pos,
    slot_idx,
    cu_seqlens,
    scale,
    LOWER_BOUND,
    N,
    T_TOT,
    T_MAX,
    CAP,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    stride_a_token: tl.constexpr,
    stride_b_token: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    DOT_MODE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    slot = tl.load(slot_idx + i_n).to(tl.int64)
    if slot < 0:
        o_v = i_v * BV + tl.arange(0, BV)
        p_o = o + (bos * HV + i_hv) * V + o_v
        zero_pad_output(p_o, T, o_v < V, HV * V)
        return

    h = tl.load(write_pos + slot).to(tl.int32)
    # Clamp the prefill sentinel.  In the normal order the commit kernel has
    # already turned -1 into 0, but graph capture wires the buffers up and
    # replays dummy batches without committing; folding nothing and writing
    # from 0 is both the right answer and what keeps `base` off -1, which would
    # index a record row outside this slot.
    h = tl.maximum(h, 0)
    do_flush = h + 2 * T_MAX > CAP
    base = tl.where(do_flush, 0, h).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]  # [BV, BK] -- transposed layout

    # ---- 1. rebuild S_h -----------------------------------------------------
    p_ckpt_hv = (
        ckpt + slot * stride_ckpt_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    )
    b_h = tl.load(p_ckpt_hv, mask=mask_h, other=0.0).to(tl.float32)

    b_kw, b_ru, b_decay = _replay_tiles(
        buf_k,
        buf_u,
        buf_g,
        slot,
        h,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
        i_hv,
        o_k,
        o_v,
        mask_k,
        mask_v,
        K,
        V,
        BK,
        BH,
        True,
    )
    # KDA keeps the state transposed as [BV, BK], so the contraction is u^T @ k~.
    b_h = b_h * b_decay[None, :]
    b_h += _replay_dot(tl.trans(b_ru), b_kw, False, DOT_MODE)
    owns_kg = _owns_kg_records(flush_arrivals, slot, i_hv, HV, do_flush, WAIT)

    if do_flush:
        tl.store(p_ckpt_hv, b_h.to(p_ckpt_hv.dtype.element_ty), mask=mask_h)

    # ---- 2. this step's tokens ---------------------------------------------
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_o = o + (bos * HV + i_hv) * V + o_v
    p_a = a + bos * stride_a_token + i_hv * K + o_k
    p_b = b + bos * stride_b_token + i_hv
    p_A_log = A_log + i_hv
    p_dt_bias = dt_bias + i_hv * K + o_k

    for i_t in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_g = _kda_gate(p_A_log, p_a, p_dt_bias, mask_k, LOWER_BOUND, USE_LOWER_BOUND)
        b_beta = tl.sigmoid(tl.load(p_b).to(tl.float32))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_h *= exp(b_g)[None, :]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        tl.store(
            p_o, tl.sum(b_h * b_q[None, :], 1).to(p_o.dtype.element_ty), mask=mask_v
        )

        pos = base + i_t
        p_bu = (
            buf_u
            + slot * stride_bufu_slot
            + pos * stride_bufu_pos
            + i_hv * stride_bufu_hv
            + o_v
        )
        tl.store(p_bu, b_v.to(p_bu.dtype.element_ty), mask=mask_v)
        if owns_kg:
            p_bk = (
                buf_k
                + slot * stride_bufk_slot
                + pos * stride_bufk_pos
                + i_hv * stride_bufk_hv
                + o_k
            )
            tl.store(p_bk, b_k.to(p_bk.dtype.element_ty), mask=mask_k)
            p_bg = (
                buf_g
                + slot * stride_bufg_slot
                + pos * stride_bufg_pos
                + i_hv * stride_bufg_hv
                + o_k
            )
            tl.store(p_bg, b_g.to(p_bg.dtype.element_ty), mask=mask_k)

        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_o += HV * V
        p_a += stride_a_token
        p_b += stride_b_token


def replayssm_sigmoid_gating_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ckpt: torch.Tensor,
    buf_k: torch.Tensor,
    buf_u: torch.Tensor,
    buf_g: torch.Tensor,
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    o: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    lower_bound: float | None = None,
    fork_slots: torch.Tensor | None = None,
    *,
    flush_arrivals: torch.Tensor,
    flush_wait: str,
) -> torch.Tensor:
    """ReplaySSM for the KDA (Kimi-K3) linear-attention layer.

    Drop-in for :func:`fused_sigmoid_gating_delta_rule_update` on the decode /
    verify path: same fused gating, same ``[slot, HV, V, K]`` state layout, but
    the pool holds one checkpoint per request instead of one state per
    speculative token.  See the module docstring for the algebra.

    ``o`` may be passed to write the output in place (K3 does this);
    ``fork_slots``, ``flush_arrivals`` and ``flush_wait`` follow
    :func:`replayssm_gated_delta_rule`.
    """
    assert q.shape[0] == 1, "varlen layout expected (B == 1)"
    seed_forked_slots(ckpt, fork_slots)
    _, T_tot, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = cu_seqlens.numel() - 1
    cap = buf_k.shape[2]
    if scale is None:
        scale = K**-0.5
    assert flush_threshold_ok(cap, max_query_len), (
        f"replayssm cache_len={cap} must be >= 2*max_query_len=" f"{2 * max_query_len}"
    )

    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1, "K must fit one block"
    # KDA tile width.  Measured on Kimi-K3 (tp=8, conc=64, per-launch from a
    # trace): BV=16 25.8 us, BV=32 23.3 us, BV=64 25.7 us against a 22.3 us
    # baseline, and BV=32 with num_warps=4 -- the width and warp count the
    # baseline `fused_sigmoid_gating` kernel itself uses -- is 36.2 us, so
    # matching the baseline's launch config is the worst of the options here.
    BV = min(triton.next_power_of_2(V), 32)
    NV = triton.cdiv(V, BV)
    # Replay tile height: the cursor can reach cap - max_query_len before a
    # flush resets it, and `tl.dot` wants at least 16 rows on CDNA, so a
    # short buffer pads rather than shrinks.
    BH = max(16, triton.next_power_of_2(cap - max_query_len))

    q, k, v = (x.contiguous() for x in (q, k, v))
    # Column views need no copy when each token's head/channel row is dense.
    if a.stride(-1) != 1 or a.stride(-2) != K:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    out = q.new_empty(1, T_tot, HV, V) if o is None else o.unsqueeze(0)

    _replayssm_kda_fwd_kernel[(NV, N * HV)](
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        flush_arrivals=flush_arrivals,
        WAIT=flush_wait,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        scale=scale,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        N=N,
        T_TOT=T_tot,
        T_MAX=max_query_len,
        CAP=cap,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BH=BH,
        stride_ckpt_slot=ckpt.stride(0),
        stride_bufk_slot=buf_k.stride(0),
        stride_bufk_pos=buf_k.stride(2),
        stride_bufk_hv=buf_k.stride(1),
        stride_bufu_slot=buf_u.stride(0),
        stride_bufu_pos=buf_u.stride(2),
        stride_bufu_hv=buf_u.stride(1),
        stride_bufg_slot=buf_g.stride(0),
        stride_bufg_pos=buf_g.stride(2),
        stride_bufg_hv=buf_g.stride(1),
        stride_a_token=a.stride(-3),
        stride_b_token=b.stride(-2),
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        USE_LOWER_BOUND=lower_bound is not None,
        DOT_MODE=_replay_dot_mode(buf_u.dtype),
        num_warps=1,
        num_stages=3,
    )
    return out


# --------------------------------------------------------------------------- #
# KDA decode / verify, fused from the in_proj output                           #
# --------------------------------------------------------------------------- #
#
# One program owns one head of one sequence: the head's q/k/v conv channels, its
# checkpoint and its records. The conv state may be updated in place and a
# flush rewrites the records the replay reads, so every read of either has to
# land before any write. Only a barrier inside one program can order that:
# `tl.debug_barrier` also orders the global memory accesses of the program's
# warps.
#
# Whatever does not depend on the state -- the conv, the gate, the q / k
# normalisation and exp(g) -- runs over the whole step up front, and the
# token loop reads it back a row at a time from a scratch buffer. The loop is
# then the state update alone, on the state held as [4, V, K // 4]: a thread
# keeps a quarter-K strip of a few V rows, so most of a reduction over K stays
# in the thread. The conv output and the gate projection are rounded to bf16
# where the unfused path stores them, so the recurrence starts from the values
# it would have read.


@triton.jit
def _conv_rows(p_win, p_x, s, T, stride_conv_pos, stride_x_token):
    """Rows ``s`` of [the conv state's three-row window, the step's tokens]."""
    in_win = (s < 3)[:, None]
    win = tl.load(p_win[None, :] + s[:, None] * stride_conv_pos, mask=in_win)
    tok = tl.load(
        p_x[None, :] + (s - 3)[:, None] * stride_x_token,
        mask=((s >= 3) & (s < T + 3))[:, None],
        other=0.0,
    )
    return tl.where(in_win, win, tok)


@triton.jit
def _conv4_silu_rows(
    p_win, p_x, p_w, o_t, T, stride_conv_pos, stride_x_token, stride_w_width
):
    """Rows ``o_t`` of the width-4 conv and silu, in `_causal_conv1d_update_kernel`'s
    tap order and rounded to the dtype it stores. Also returns the rows from
    the second on: the new conv state."""
    w = tl.load(p_w[:, None] + tl.arange(0, 4)[None, :] * stride_w_width)
    w02, w13 = tl.split(tl.reshape(w, (p_w.shape[0], 2, 2)))
    w0, w2 = tl.split(w02)
    w1, w3 = tl.split(w13)
    kept = _conv_rows(p_win, p_x, o_t + 1, T, stride_conv_pos, stride_x_token)
    rows = _conv_rows(p_win, p_x, o_t, T, stride_conv_pos, stride_x_token)
    acc = (rows * w0[None, :]).to(tl.float32)
    acc += kept * w1[None, :]
    rows = _conv_rows(p_win, p_x, o_t + 2, T, stride_conv_pos, stride_x_token)
    acc += rows * w2[None, :]
    rows = _conv_rows(p_win, p_x, o_t + 3, T, stride_conv_pos, stride_x_token)
    acc += rows * w3[None, :]
    acc = acc / (1 + tl.exp(-acc))
    return acc.to(kept.dtype), kept


@triton.jit
def _kda_token_row(p_row, p_b, i_t, T, o_kq, o_k, HV, K, stride_b_token):
    """Token ``i_t``'s scratch row and beta, not read past the step."""
    m = i_t < T
    p_t = p_row + i_t * (HV * 4 * K)
    q = tl.load(p_t + o_kq, mask=m)
    k = tl.load(p_t + K + o_kq, mask=m)
    e = tl.load(p_t + 2 * K + o_kq, mask=m)
    v = tl.load(p_t + 3 * K + o_k, mask=m)
    beta = tl.load(p_b + i_t * stride_b_token, mask=m)
    return q, k, e, v, beta


@triton.jit
def _kda_token_update(b_h, b_o, b_u, row, i_t, o_t):
    q, k, e, v, beta = row
    b_h *= e[:, None, :]
    v -= tl.sum(tl.sum(b_h * k[:, None, :], 0), 1)
    v *= tl.sigmoid(beta.to(tl.float32))
    b_h += v[None, :, None] * k[:, None, :]
    at_t = (o_t == i_t)[None, :]
    b_o = tl.where(at_t, tl.sum(tl.sum(b_h * q[:, None, :], 0), 1)[:, None], b_o)
    b_u = tl.where(at_t, v[:, None], b_u)
    return b_h, b_o, b_u


@triton.jit
def _kda_token_update_store(b_h, row, p_o, p_bu):
    """`_kda_token_update` that stores the token's output and u record now.

    Same arithmetic. It drops the [K, BT] output and u tiles, which the
    state layout replicates across lanes (about 128 VGPRs between them)."""
    q, k, e, v, beta = row
    b_h *= e[:, None, :]
    v -= tl.sum(tl.sum(b_h * k[:, None, :], 0), 1)
    v *= tl.sigmoid(beta.to(tl.float32))
    b_h += v[None, :, None] * k[:, None, :]
    b_o = tl.sum(tl.sum(b_h * q[:, None, :], 0), 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty))
    tl.store(p_bu, v.to(p_bu.dtype.element_ty))
    return b_h


@triton.jit(do_not_specialize=["T_MAX", "CAP"])
def _replayssm_kda_fused_kernel(
    x,
    f_a,
    b,
    conv_state,
    conv_weight,
    f_b_weight,
    A_log,
    dt_bias,
    o,
    rows,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    cu_seqlens,
    conv_idx,
    conv_idx_in,
    num_accepted,
    scale,
    LOWER_BOUND,
    T_MAX,
    CAP,
    HV: tl.constexpr,
    K: tl.constexpr,
    F: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_fa_token: tl.constexpr,
    stride_b_token: tl.constexpr,
    stride_conv_slot: tl.constexpr,
    stride_conv_dim: tl.constexpr,
    stride_conv_pos: tl.constexpr,
    stride_conv_idx: tl.constexpr,
    stride_conv_idx_in: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_ckpt_slot: tl.constexpr,
    stride_bufk_slot: tl.constexpr,
    stride_bufk_pos: tl.constexpr,
    stride_bufk_hv: tl.constexpr,
    stride_bufu_slot: tl.constexpr,
    stride_bufu_pos: tl.constexpr,
    stride_bufu_hv: tl.constexpr,
    stride_bufg_slot: tl.constexpr,
    stride_bufg_pos: tl.constexpr,
    stride_bufg_hv: tl.constexpr,
    HAS_NUM_ACCEPTED: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    DOT_MODE: tl.constexpr,
    # Same values, fewer registers (two programs a CU with waves_per_eu=2):
    # the state is built after the step's stores, and each token's output and
    # u record are stored as the loop reaches it.
    LEAN: tl.constexpr = False,
):
    KQ: tl.constexpr = K // 4
    i_nh = tl.program_id(0)
    i_n, i_hv = i_nh // HV, i_nh % HV

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if T == 0:
        return
    slot = tl.load(slot_idx + i_n).to(tl.int64)
    coord_in = tl.load(conv_idx_in + i_n * stride_conv_idx_in).to(tl.int64)
    if (slot < 0) | (coord_in < 0):  # padded / idle batch entry
        o_k = tl.arange(0, K)
        zero_pad_output(o + (bos * HV + i_hv) * K + o_k, T, o_k < K, HV * K)
        return
    coord_out = tl.load(conv_idx + i_n * stride_conv_idx).to(tl.int64)
    if HAS_NUM_ACCEPTED:
        n_acc = tl.load(num_accepted + i_n).to(tl.int64)
    else:
        n_acc = 1

    o_k = tl.arange(0, K)
    o_f = tl.arange(0, F)
    o_t = tl.arange(0, BT)
    m_t = (o_t < T)[:, None]
    # Element (i, v, j) of the [4, V, K // 4] state is S[v, i * K // 4 + j].
    o_kq = tl.arange(0, 4)[:, None] * KQ + tl.arange(0, KQ)[None, :]

    # ---- 1. everything read from a buffer this program also writes --------
    # (but the checkpoint under LEAN: read after phase 3, and on a flush
    # rewritten only after that read)
    ch = i_hv * K + o_k
    p_win = conv_state + coord_in * stride_conv_slot + (n_acc - 1) * stride_conv_pos
    p_win += ch * stride_conv_dim
    p_x = x + bos * stride_x_token + ch
    p_w = conv_weight + ch * stride_w_dim
    D_W: tl.constexpr = HV * K * stride_w_dim
    D_WIN: tl.constexpr = HV * K * stride_conv_dim
    b_q, b_sq = _conv4_silu_rows(
        p_win, p_x, p_w, o_t, T, stride_conv_pos, stride_x_token, stride_w_width
    )
    b_k, b_sk = _conv4_silu_rows(
        p_win + D_WIN,
        p_x + HV * K,
        p_w + D_W,
        o_t,
        T,
        stride_conv_pos,
        stride_x_token,
        stride_w_width,
    )
    b_v, b_sv = _conv4_silu_rows(
        p_win + 2 * D_WIN,
        p_x + 2 * HV * K,
        p_w + 2 * D_W,
        o_t,
        T,
        stride_conv_pos,
        stride_x_token,
        stride_w_width,
    )

    h = tl.maximum(tl.load(write_pos + slot).to(tl.int32), 0)
    do_flush = h + 2 * T_MAX > CAP
    base = tl.where(do_flush, 0, h).to(tl.int64)

    p_ckpt = ckpt + slot * stride_ckpt_slot + i_hv * K * K
    p_ckpt += o_k[None, :, None] * K + o_kq[:, None, :]
    b_kw, b_ru, b_decay = _replay_tiles(
        buf_k,
        buf_u,
        buf_g,
        slot,
        h,
        stride_bufk_slot,
        stride_bufk_pos,
        stride_bufk_hv,
        stride_bufu_slot,
        stride_bufu_pos,
        stride_bufu_hv,
        stride_bufg_slot,
        stride_bufg_pos,
        stride_bufg_hv,
        i_hv,
        o_k,
        o_k,
        o_k < K,
        o_k < K,
        K,
        K,
        K,
        BH,
        True,
    )
    if not LEAN:
        b_r = _replay_dot(tl.trans(b_ru), b_kw, False, DOT_MODE)
        b_h = tl.load(p_ckpt) * tl.reshape(b_decay, (4, 1, KQ))
        b_h += tl.permute(tl.reshape(b_r, (K, 4, KQ)), (1, 0, 2))

    # ---- 2. f_b_proj, the gate and the normalised q / k of every row --------
    b_fa = tl.load(
        f_a + (bos + o_t[:, None]) * stride_fa_token + o_f[None, :],
        mask=m_t,
        other=0.0,
    )
    b_wt = tl.load(f_b_weight + ch[None, :] * F + o_f[:, None])
    b_a = tl.dot(b_fa, b_wt).to(f_a.dtype.element_ty).to(tl.float32)
    b_g = _kda_log_decay(
        b_a + tl.load(dt_bias + ch).to(tl.float32)[None, :],
        tl.load(A_log + i_hv).to(tl.float32),
        LOWER_BOUND,
        USE_LOWER_BOUND,
    )
    b_qn = b_q.to(tl.float32)
    b_qn = b_qn * tl.rsqrt(tl.sum(b_qn * b_qn, 1) + 1e-6)[:, None] * scale
    b_kn = b_k.to(tl.float32)
    b_kn = b_kn * tl.rsqrt(tl.sum(b_kn * b_kn, 1) + 1e-6)[:, None]

    tl.debug_barrier()

    # ---- 3. the writes that do not depend on the state ----------------------
    p_state = conv_state + coord_out * stride_conv_slot
    p_state += o_t[:, None] * stride_conv_pos + ch[None, :] * stride_conv_dim
    m_state = (o_t < T + 2)[:, None]
    tl.store(p_state, b_sq, mask=m_state)
    tl.store(p_state + D_WIN, b_sk, mask=m_state)
    tl.store(p_state + 2 * D_WIN, b_sv, mask=m_state)
    if do_flush and not LEAN:
        tl.store(p_ckpt, b_h)
    o_rec = (base + o_t[:, None]) * stride_bufk_pos + o_k[None, :]
    p_bk = buf_k + slot * stride_bufk_slot + i_hv * stride_bufk_hv + o_rec
    tl.store(p_bk, b_kn.to(p_bk.dtype.element_ty), mask=m_t)
    o_rec = (base + o_t[:, None]) * stride_bufg_pos + o_k[None, :]
    tl.store(
        buf_g + slot * stride_bufg_slot + i_hv * stride_bufg_hv + o_rec, b_g, mask=m_t
    )
    # A token's row: [q / |q| * scale, k / |k|, exp(g), v].
    p_row = rows + ((bos + o_t[:, None]) * HV + i_hv) * (4 * K) + o_k[None, :]
    tl.store(p_row, b_qn, mask=m_t)
    tl.store(p_row + K, b_kn, mask=m_t)
    tl.store(p_row + 2 * K, exp(b_g), mask=m_t)
    tl.store(p_row + 3 * K, b_v.to(tl.float32), mask=m_t)

    if LEAN:
        # The state only now, past phase 2's registers. Its records were read
        # in phase 1, before phase 3 could overwrite them on a flush.
        b_r = _replay_dot(tl.trans(b_ru), b_kw, False, DOT_MODE)
        b_h = tl.load(p_ckpt) * tl.reshape(b_decay, (4, 1, KQ))
        b_h += tl.permute(tl.reshape(b_r, (K, 4, KQ)), (1, 0, 2))
        if do_flush:
            tl.store(p_ckpt, b_h)

    tl.debug_barrier()

    # ---- 4. the state through the step's tokens ----------------------------
    # Two tokens a trip, each one's row loaded while the other's is applied.
    # The outputs and u records stay in registers until the loop ends (LEAN:
    # each is stored as its token is applied).
    p_row = rows + (bos * HV + i_hv) * (4 * K)
    p_b = b + bos * stride_b_token + i_hv
    if LEAN:
        p_o = o + (bos * HV + i_hv) * K + o_k
        p_bu = buf_u + slot * stride_bufu_slot + i_hv * stride_bufu_hv + o_k
        p_bu += base * stride_bufu_pos
        D_O: tl.constexpr = HV * K
        r_even = _kda_token_row(p_row, p_b, 0, T, o_kq, o_k, HV, K, stride_b_token)
        for i_t in range(0, T, 2):
            r_odd = _kda_token_row(
                p_row, p_b, i_t + 1, T, o_kq, o_k, HV, K, stride_b_token
            )
            b_h = _kda_token_update_store(
                b_h, r_even, p_o + i_t * D_O, p_bu + i_t * stride_bufu_pos
            )
            r_even = _kda_token_row(
                p_row, p_b, i_t + 2, T, o_kq, o_k, HV, K, stride_b_token
            )
            if i_t + 1 < T:
                b_h = _kda_token_update_store(
                    b_h,
                    r_odd,
                    p_o + (i_t + 1) * D_O,
                    p_bu + (i_t + 1) * stride_bufu_pos,
                )
    else:
        b_o = tl.zeros([K, BT], tl.float32)
        b_u = tl.zeros([K, BT], tl.float32)
        r_even = _kda_token_row(p_row, p_b, 0, T, o_kq, o_k, HV, K, stride_b_token)
        for i_t in range(0, T, 2):
            r_odd = _kda_token_row(
                p_row, p_b, i_t + 1, T, o_kq, o_k, HV, K, stride_b_token
            )
            b_h, b_o, b_u = _kda_token_update(b_h, b_o, b_u, r_even, i_t, o_t)
            r_even = _kda_token_row(
                p_row, p_b, i_t + 2, T, o_kq, o_k, HV, K, stride_b_token
            )
            if i_t + 1 < T:
                b_h, b_o, b_u = _kda_token_update(b_h, b_o, b_u, r_odd, i_t + 1, o_t)
        m_t = (o_t < T)[None, :]
        p_o = o + ((bos + o_t[None, :]) * HV + i_hv) * K + o_k[:, None]
        tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_t)
        p_bu = buf_u + slot * stride_bufu_slot + i_hv * stride_bufu_hv + o_k[:, None]
        p_bu += (base + o_t[None, :]) * stride_bufu_pos
        tl.store(p_bu, b_u.to(buf_u.dtype.element_ty), mask=m_t)


def replayssm_kda_fused_update(
    mixed_qkv: torch.Tensor,
    f_a: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    f_b_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ckpt: torch.Tensor,
    buf_k: torch.Tensor,
    buf_u: torch.Tensor,
    buf_g: torch.Tensor,
    write_pos: torch.Tensor,
    slot_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    conv_state_indices: torch.Tensor,
    conv_state_indices_in: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    o: torch.Tensor | None = None,
    scale: float | None = None,
    lower_bound: float | None = None,
    fork_slots: torch.Tensor | None = None,
    lean: bool = False,
) -> torch.Tensor:
    """Kimi-K3's KDA decode / verify step from the in_proj output, in one kernel.

    Computes what :func:`causal_conv1d_update` (silu, varlen), ``f_b_proj``
    (a bias-free bf16 linear) and :func:`replayssm_sigmoid_gating_delta_rule`
    (q/k l2-normalised) compute in sequence, with the same buffer updates.

    ``mixed_qkv`` ``[T, 3*HV*K]``, ``f_a`` ``[T, F]`` and ``b`` ``[T, HV]``
    (or ``[1, T, HV]``) may be column views of one wider tensor; each token's
    row only has to be dense. ``conv_state`` is ``causal_conv1d_update``'s
    logical ``[slot, 3*HV*K, state_len]`` view with a width-4 ``conv_weight``,
    and ``f_b_weight`` is ``f_b_proj``'s ``[HV*K, F]`` weight. The conv index
    tensors may be columns of a slot table.

    ``num_accepted_tokens`` gives the verify window's conv rollback; without
    it every sequence resumes after one accepted token, which is a plain
    decode step. A sequence whose conv read slot is PAD or whose ReplaySSM
    slot is negative is skipped whole. Returns the ``[T, HV, K]`` output,
    written into ``o`` when given.

    ``lean`` runs the same arithmetic in fewer VGPRs (``LEAN``). Compiled for
    gfx950 at the default 16-record cache it takes 234 (the default launch
    301), so two programs fit a CU and up to twice the CU count finish in one
    round; at 64 records it spills to scratch (still correct, slower). No
    other cache length was compiled. Outputs and buffers are bit-identical
    either way.
    """
    T_tot = mixed_qkv.shape[0]
    _, HV, V, K = ckpt.shape
    F = f_a.shape[-1]
    N = cu_seqlens.numel() - 1
    cap = buf_k.shape[2]
    assert K == V, "KDA heads are square"
    assert mixed_qkv.shape[-1] == 3 * HV * K and f_b_weight.shape == (HV * K, F)
    assert conv_weight.dim() == 2, "the fused conv weight must be two-dimensional"
    assert conv_weight.shape[-1] == 4, "the fused conv is width 4"
    assert mixed_qkv.dtype == conv_state.dtype == f_b_weight.dtype == torch.bfloat16
    assert f_a.dtype == torch.bfloat16, "f_b projection consumes bf16 activations"
    assert conv_state.shape[-1] >= 2 + max_query_len, "conv state misses the window"
    assert flush_threshold_ok(cap, max_query_len), "cache_len < 2 * max_query_len"
    assert mixed_qkv.stride(-1) == 1 and f_a.stride(-1) == 1 and b.stride(-1) == 1
    assert f_b_weight.is_contiguous() and ckpt.stride(-1) == 1
    assert ckpt.stride(-2) == K and ckpt.stride(1) == V * K
    assert all(
        t is None or t.is_contiguous()
        for t in (slot_idx, cu_seqlens, num_accepted_tokens)
    )
    seed_forked_slots(ckpt, fork_slots)

    if scale is None:
        scale = K**-0.5
    if conv_state_indices_in is None:
        conv_state_indices_in = conv_state_indices
    if o is None:
        o = mixed_qkv.new_empty(T_tot, HV, V)
    assert o.is_contiguous()
    # A step's rows plus the two conv-state columns kept ahead of them;
    # `tl.dot` wants 16 on CDNA.
    BT = max(16, 1 << (max_query_len + 1).bit_length())
    BH = max(16, 1 << (cap - max_query_len - 1).bit_length())
    # What the token loop reads per token and head, worked out up front.
    rows = mixed_qkv.new_empty(T_tot, HV, 4, K, dtype=torch.float32)

    _replayssm_kda_fused_kernel[(N * HV,)](
        x=mixed_qkv,
        f_a=f_a,
        b=b,
        conv_state=conv_state,
        conv_weight=conv_weight,
        f_b_weight=f_b_weight,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        rows=rows,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        conv_idx=conv_state_indices,
        conv_idx_in=conv_state_indices_in,
        num_accepted=num_accepted_tokens,
        scale=scale,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        T_MAX=max_query_len,
        CAP=cap,
        HV=HV,
        K=K,
        F=F,
        BT=BT,
        BH=BH,
        stride_x_token=mixed_qkv.stride(0),
        stride_fa_token=f_a.stride(0),
        stride_b_token=b.stride(-2),
        stride_conv_slot=conv_state.stride(0),
        stride_conv_dim=conv_state.stride(1),
        stride_conv_pos=conv_state.stride(2),
        stride_conv_idx=conv_state_indices.stride(0),
        stride_conv_idx_in=conv_state_indices_in.stride(0),
        stride_w_dim=conv_weight.stride(0),
        stride_w_width=conv_weight.stride(1),
        stride_ckpt_slot=ckpt.stride(0),
        stride_bufk_slot=buf_k.stride(0),
        stride_bufk_pos=buf_k.stride(2),
        stride_bufk_hv=buf_k.stride(1),
        stride_bufu_slot=buf_u.stride(0),
        stride_bufu_pos=buf_u.stride(2),
        stride_bufu_hv=buf_u.stride(1),
        stride_bufg_slot=buf_g.stride(0),
        stride_bufg_pos=buf_g.stride(2),
        stride_bufg_hv=buf_g.stride(1),
        HAS_NUM_ACCEPTED=num_accepted_tokens is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        DOT_MODE=_replay_dot_mode(buf_u.dtype),
        LEAN=lean,
        num_warps=4,
        **({"waves_per_eu": 2} if lean else {}),
    )
    return o
