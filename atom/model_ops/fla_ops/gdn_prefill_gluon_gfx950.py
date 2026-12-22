# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Adapted from TokenSpeed's gfx950 GDN chunk prefill
# (tokenspeed_kernel_amd/ops/gfx950/attention/gdn/prefill.py and the shared
# helpers of tokenspeed_kernel_amd/ops/gfx950/attention/kda/prefill.py),
# Copyright (c) 2026 LightSeek Foundation, MIT licensed:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Chunk-parallel GDN prefill for GFX950.

Gated DeltaNet is the delta rule with one scalar log-space gate per (token,
value head), so the WY chunking the KDA prefill uses applies with scalar
decays. Per 64-token chunk, with ``gc`` the chunk-local gate cumsum:

    Akk = tril(beta_i kn_i.kn_j e^(gc_i - gc_j), -1)      # state-independent
    T   = (I + Akk)^{-1}                                   # FP32, by band
    w   = T (beta kn e^gc),  u = T (beta v)
    Aqk = tril(qn_i.kn_j e^(gc_i - gc_j), 0)
    -- sequential over chunks, S the [V, K] state --
    v   = u - w S^T
    o   = scale (e^gc (qn S^T) + Aqk v)
    S   = e^(gc_last) S + (e^(gc_last - gc) v)^T kn

The prepare kernel fuses the Q/K L2 norm, the gate cumsum, KK^T, the
triangular solve and the W/U recompute (one program per (chunk, value head));
it writes w, u, Aqk, the cumsum and the normalized Q/K once per key head. The
walk fuses the state recurrence with the output, so neither the per-chunk
states nor the new values go to memory. Q/K stay per key head: the value heads
of one key head share them, and the walk applies the scalar decays to v and
to the output rows instead of to Q/K. Few long sequences are split into time
groups exactly as in the KDA prefill (summary, chain, walk).

ATOM's changes: the walk reads and writes ATOM's [N, H, K, V] states in place
of TokenSpeed's K-last ones (``STATE_KV``), stores the interior chunk-boundary
snapshots `gdn_midstep_snapshots.interior_state_snapshots` plans, writes the
output into the caller's buffer, and gives each sequence of a mixed-length
batch its own time groups (`_plan_mixed`).
"""

from __future__ import annotations

import functools

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from atom.model_ops.fla_ops.index import prepare_chunk_indices

cdna4 = gl.amd.cdna4


@gluon.jit
def _band_index(n: gl.constexpr, axis: gl.constexpr, layout: gl.constexpr):
    """arange(n) along ``axis`` of a rank-3 tensor in ``layout``."""
    if axis == 0:
        index = gl.arange(0, n, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout)))
        index = index[:, None, None]
    elif axis == 1:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout)))
        index = index[None, :, None]
    else:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
        index = index[None, None, :]
    return index


@gluon.jit
def _mm_f32(
    lhs, rhs, layout: gl.constexpr, a_layout: gl.constexpr, b_layout: gl.constexpr
):
    acc = gl.zeros(lhs.shape, gl.float32, layout)
    return cdna4.mfma(
        gl.convert_layout(lhs, a_layout), gl.convert_layout(rhs, b_layout), acc
    )


@gluon.jit
def _shift_bands(
    diagonal, s: gl.constexpr, NB: gl.constexpr, BC: gl.constexpr, layout: gl.constexpr
):
    """The [NB * BC, BC] blocks in LDS ``diagonal`` moved down ``s`` bands, as [NB, BC, BC].

    Bands below s are zero.
    """
    band = _band_index(NB, 0, layout)
    shifted = gl.zeros([NB, BC, BC], gl.float32, layout)
    for b in gl.static_range(s, NB):
        part = diagonal.slice((b - s) * BC, BC, dim=0).load(gl.SliceLayout(0, layout))
        shifted = gl.where(band == b, part[None, :, :], shifted)
    return shifted


@gluon.constexpr_function
def _walk_ring_layout(rows, cols, pad):
    """Padded LDS image of a [rows, cols] bf16 ring slot.

    One wave's copy fills 512 contiguous elements, so padding goes after each
    512. A block holds rows that are rows / (512 / cols) apart, so the 16 rows
    of one MFMA read sit in different blocks, behind distinct pads.
    """
    row_bits = rows.bit_length() - 1
    low_row_bits = row_bits - ((512 // cols).bit_length() - 1)
    bases = [[0, 1 << b] for b in range(cols.bit_length() - 1)]
    bases += [[1 << b, 0] for b in range(low_row_bits, row_bits)]
    bases += [[1 << b, 0] for b in range(low_row_bits)]
    return gl.PaddedSharedLayout([[512, pad]], bases, [], [rows, cols])


@gluon.constexpr_function
def _walk_copy_layout(rows, cols, num_warps):
    """Global -> LDS copy of a ring slot: each wave fills one 512-element block."""
    row_bits = rows.bit_length() - 1
    low_row_bits = row_bits - ((512 // cols).bit_length() - 1)
    warp_bits = num_warps.bit_length() - 1
    assert warp_bits <= low_row_bits, "more warps than 512-element blocks per row band"
    vector = [[0, 1], [0, 2], [0, 4]]
    lanes = [[0, 1 << b] for b in range(3, cols.bit_length() - 1)]
    lanes += [[1 << b, 0] for b in range(low_row_bits, row_bits)]
    warps = [[1 << b, 0] for b in range(warp_bits)]
    repeats = [[1 << b, 0] for b in range(warp_bits, low_row_bits)]
    return gl.DistributedLinearLayout(vector + repeats, lanes, warps, [], [rows, cols])


@gluon.jit
def _walk_group_chunks(num_chunks, num_groups, group):
    """Chunks [lo, hi) of one time group: near-equal runs, the first ones a chunk longer."""
    base = num_chunks // num_groups
    extra = num_chunks % num_groups
    lo = group * base + gl.minimum(group, extra)
    hi = lo + base + (group < extra).to(gl.int32)
    return lo, hi


GDN_CHUNK_PREFILL_KEY_DIM = 128
GDN_CHUNK_PREFILL_VALUE_DIM = 128
GDN_CHUNK_PREFILL_CHUNK_SIZE = 64

_SUBCHUNK_SIZE = 16
_PREPARE_WARPS = 4
cdna4 = gl.amd.cdna4


def _prefill_launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def _band_gates(
    g,
    beta,
    base,
    rows_left,
    HV: gl.constexpr,
    NB: gl.constexpr,
    BC: gl.constexpr,
    layout: gl.constexpr,
):
    """Chunk-local gate cumsum and beta as [NB, BC] (band, row) in ``layout``.

    Rows past the sequence read a zero gate and beta, so the cumsum stays flat
    there and their rows of Akk vanish.
    """
    row = (
        gl.arange(0, NB, layout=gl.SliceLayout(1, layout))[:, None] * BC
        + gl.arange(0, BC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    mask = row < rows_left
    gate = gl.load(g + base + row * HV, mask=mask, other=0.0).to(gl.float32)
    b = gl.load(beta + base + row * HV, mask=mask, other=0.0).to(gl.float32)
    in_band = gl.cumsum(gate, 1)
    band_total = gl.sum(gate, 1)[:, None] + gl.zeros_like(gate)
    pivot = gl.cumsum(band_total, 0) - band_total
    return pivot + in_band, b, row, mask


@gluon.jit
def _l2norm_rows(x, L2NORM: gl.constexpr):
    """``x / sqrt(sum(x^2) + 1e-6)`` along the last axis in FP32, like the
    Triton ``l2norm_fwd``; rounded to bf16 as its output is."""
    x = x.to(gl.float32)
    if L2NORM:
        x = x / gl.sqrt(gl.sum(x * x, axis=2) + 1e-6)[:, :, None]
    return x.to(gl.bfloat16)


@gluon.jit(launch_metadata=_prefill_launch_metadata)
def gluon_gdn_chunk_prefill_prepare_gfx950(
    q,
    k,
    v,
    g,
    beta,
    qn,
    kn,
    w,
    u,
    aqk,
    gcum,
    cu_seqlens,
    chunk_indices,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    D: gl.constexpr,
    BT: gl.constexpr,
    BC: gl.constexpr,
    NW: gl.constexpr,
    L2NORM: gl.constexpr,
):
    """Everything the walk reads for one (chunk, value head), in one program.

    The chunk is held as [NB, BC, D] bands, one per warp. Akk and Aqk come
    from one batched band MFMA per column band; I + Akk is inverted in FP32
    by band (diagonal blocks by repeated squaring, off-diagonal blocks a
    diagonal at a time), then W and U are [BT, BT] x [BT, D] products.
    """
    NB: gl.constexpr = BT // BC
    GROUP: gl.constexpr = HV // HQ
    chunk = gl.program_id(0)
    head = gl.program_id(1)
    khead = head // GROUP
    sequence = gl.load(chunk_indices + chunk * 2).to(gl.int32)
    local_chunk = gl.load(chunk_indices + chunk * 2 + 1).to(gl.int32)
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    token0 = local_chunk * BT
    rows_left = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin - token0
    first = (begin + token0).to(gl.int64)

    mb: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    a3: gl.constexpr = gl.DotOperandLayout(0, mb, k_width=8)
    b3: gl.constexpr = gl.DotOperandLayout(1, mb, k_width=8)
    mf: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 4], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    af: gl.constexpr = gl.DotOperandLayout(0, mf, k_width=1)
    bf: gl.constexpr = gl.DotOperandLayout(1, mf, k_width=1)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1]
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=8)
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [NB, 64 // NB], [1, NW], [1, 0]
    )

    # Gates: the cumsum and beta, per (band, row).
    gc, b, gate_row, gate_mask = _band_gates(
        g, beta, first * HV + head, rows_left, HV, NB, BC, gate_layout
    )
    gl.store(gcum + first * HV + head + gate_row * HV, gc, mask=gate_mask)
    band = gl.arange(0, NB, layout=gl.SliceLayout(1, gate_layout))[:, None]

    # Q/K tiles of the key head, normalized as the Triton l2norm does.
    row = _band_index(NB, 0, mf) * BC + _band_index(BC, 1, mf)
    tile_mask = row < rows_left
    qk_base = (first * HQ + khead) * D
    qk_offsets = row * (HQ * D) + _band_index(D, 2, mf)
    k_bf = _l2norm_rows(
        cdna4.buffer_load(k + qk_base, qk_offsets, mask=tile_mask, other=0.0), L2NORM
    )
    q_bf = _l2norm_rows(
        cdna4.buffer_load(q + qk_base, qk_offsets, mask=tile_mask, other=0.0), L2NORM
    )
    # The value heads of one key head share its normalized Q/K; the first
    # writes them.
    owner = head % GROUP == 0
    cdna4.buffer_store(k_bf, kn + qk_base, qk_offsets, mask=tile_mask & owner)
    cdna4.buffer_store(q_bf, qn + qk_base, qk_offsets, mask=tile_mask & owner)

    # The W/U right-hand sides wait in LDS until the inverse is done.
    rhs_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 8]], [BT, D], [1, 0]
    )
    gc_mf = gl.convert_layout(gc, gl.SliceLayout(2, mf))[:, :, None]
    b_mf = gl.convert_layout(b, gl.SliceLayout(2, mf))[:, :, None]
    key_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    key_rhs.store(
        gl.reshape(
            (k_bf.to(gl.float32) * (b_mf * gl.exp(gc_mf))).to(gl.bfloat16), [BT, D]
        )
    )
    v_base = (first * HV + head) * D
    v_offsets = row * (HV * D) + _band_index(D, 2, mf)
    v_tile = cdna4.buffer_load(v + v_base, v_offsets, mask=tile_mask, other=0.0)
    value_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    value_rhs.store(gl.reshape((v_tile.to(gl.float32) * b_mf).to(gl.bfloat16), [BT, D]))
    key_rows = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    key_rows.store(gl.reshape(k_bf, [BT, D]))
    k_lhs = gl.convert_layout(k_bf, a3)
    q_lhs = gl.convert_layout(q_bf, a3)

    block_row = _band_index(NB, 0, mb) * BC + _band_index(BC, 1, mb)
    block_col = _band_index(BC, 2, mb)
    gc_row = gl.convert_layout(gc, gl.SliceLayout(2, mb))[:, :, None]
    beta_row = gl.convert_layout(b, gl.SliceLayout(2, mb))[:, :, None]
    band_mb = _band_index(NB, 0, mb)
    aqk_base = (first * HV + head) * BT
    aqk_offsets = block_row * (HV * BT) + block_col
    aqk_mask = block_row < rows_left
    n0 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n1 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n2 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n3 = gl.zeros([NB, BC, BC], gl.float32, mb)
    for J in gl.static_range(NB):
        gc_J = gl.sum(gl.where(band == J, gc, 0.0), axis=0)
        gc_col = gl.convert_layout(gc_J, gl.SliceLayout(0, gl.SliceLayout(1, mb)))
        decay = gl.exp(gl.minimum(gc_row - gc_col[None, None, :], 0.0))
        column_band = (
            key_rows.slice(J * BC, BC, dim=0)
            .permute([1, 0])
            .load(gl.SliceLayout(0, b3))
        )
        rhs = gl.broadcast(
            column_band[None, :, :], gl.zeros([NB, D, BC], gl.bfloat16, b3)
        )[0]
        akk = cdna4.mfma(k_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        aqk_block = cdna4.mfma(q_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        column = J * BC + block_col
        cdna4.buffer_store(
            gl.where(block_row >= column, aqk_block * decay, 0.0).to(
                aqk.dtype.element_ty
            ),
            aqk + aqk_base + J * BC,
            aqk_offsets,
            mask=aqk_mask,
        )
        akk = gl.where(block_row > column, -(akk * decay * beta_row), 0.0)
        n0 = gl.where(band_mb == J, akk, n0)
        n1 = gl.where(band_mb == J + 1, akk, n1)
        n2 = gl.where(band_mb == J + 2, akk, n2)
        n3 = gl.where(band_mb == J + 3, akk, n3)

    # Diagonal blocks: (I - N)^-1 = (I + N)(I + N^2)(I + N^4)(I + N^8).
    n0 = gl.convert_layout(n0, mf)
    power = _mm_f32(n0, n0, mf, af, bf)
    x0 = n0 + gl.where(_band_index(BC, 1, mf) == _band_index(BC, 2, mf), 1.0, 0.0)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)

    # Off-diagonals X_{b, b-d} = X_bb sum_s N_{b, b-s} X_{b-s, b-d}.
    n1 = gl.convert_layout(n1, af)
    n2 = gl.convert_layout(n2, af)
    n3 = gl.convert_layout(n3, af)
    diagonal_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    diagonal0 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal1 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal2 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal0.store(gl.reshape(x0, [BT, BC]))
    zero = gl.zeros([NB, BC, BC], gl.float32, mf)
    acc = cdna4.mfma(n1, _shift_bands(diagonal0, 1, NB, BC, bf), zero)
    x1 = _mm_f32(x0, acc, mf, af, bf)
    diagonal1.store(gl.reshape(x1, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal1, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal0, 2, NB, BC, bf), acc)
    x2 = _mm_f32(x0, acc, mf, af, bf)
    diagonal2.store(gl.reshape(x2, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal2, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal1, 2, NB, BC, bf), acc)
    acc = cdna4.mfma(n3, _shift_bands(diagonal0, 3, NB, BC, bf), acc)
    x3 = _mm_f32(x0, acc, mf, af, bf)

    # The inverse by column band: band b of column band J is diagonal b - J.
    inverse = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, BT],
        gl.PaddedSharedLayout.with_identity_for([[BT, 8]], [BT, BT], [1, 0]),
    )
    selector = _band_index(NB, 0, mf)
    for J in gl.static_range(NB):
        block = gl.where(selector == J, x0, 0.0)
        block = gl.where(selector == J + 1, x1, block)
        block = gl.where(selector == J + 2, x2, block)
        block = gl.where(selector == J + 3, x3, block)
        inverse.slice(J * BC, BC, dim=1).store(
            gl.reshape(block.to(gl.bfloat16), [BT, BC])
        )
    inverse_a = inverse.load(a_op)
    flat_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_op))[:, None]
    flat_offsets = (
        flat_rows * (HV * D) + gl.arange(0, D, layout=gl.SliceLayout(0, a_op))[None, :]
    )
    flat_mask = flat_rows < rows_left
    zero_flat = gl.zeros([BT, D], gl.float32, mma)
    w_tile = cdna4.mfma(inverse_a, key_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(w_tile.to(w.dtype.element_ty), a_op),
        w + v_base,
        flat_offsets,
        mask=flat_mask,
    )
    u_tile = cdna4.mfma(inverse_a, value_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(u_tile.to(u.dtype.element_ty), a_op),
        u + v_base,
        flat_offsets,
        mask=flat_mask,
    )


@gluon.jit
def _walk_issue(
    w,
    u,
    kn,
    qn,
    aqk,
    w_ring,
    u_ring,
    k_ring,
    q_ring,
    a_ring,
    slot,
    begin,
    length,
    head,
    khead,
    token0,
    value0,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
):
    """Start one chunk's copies into ring ``slot`` as a single commit group.

    Rows past the sequence load as zero, so the walk needs no row masks. The
    chunk's first row is folded into the 64-bit base, so the 32-bit offsets
    stay within one chunk.
    """
    rows_left = length - token0
    first = (begin + token0).to(gl.int64)
    key_copy: gl.constexpr = _walk_copy_layout(BT, K, NW)
    rows = gl.arange(0, BT, layout=gl.SliceLayout(1, key_copy))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, key_copy))
    key_mask = rows[:, None] < rows_left
    cdna4.async_copy.buffer_load_to_shared(
        w_ring.index(slot),
        w + (first * HV + head) * K,
        rows[:, None] * (HV * K) + keys[None, :],
        mask=key_mask,
        other=0.0,
    )
    qk_base = (first * HQ + khead) * K
    qk_offsets = rows[:, None] * (HQ * K) + keys[None, :]
    cdna4.async_copy.buffer_load_to_shared(
        k_ring.index(slot), kn + qk_base, qk_offsets, mask=key_mask, other=0.0
    )
    if WRITE_OUTPUT:
        cdna4.async_copy.buffer_load_to_shared(
            q_ring.index(slot), qn + qk_base, qk_offsets, mask=key_mask, other=0.0
        )
        a_copy: gl.constexpr = _walk_copy_layout(BT, BT, NW)
        a_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_copy))
        a_cols = gl.arange(0, BT, layout=gl.SliceLayout(0, a_copy))
        cdna4.async_copy.buffer_load_to_shared(
            a_ring.index(slot),
            aqk + (first * HV + head) * BT,
            a_rows[:, None] * (HV * BT) + a_cols[None, :],
            mask=a_rows[:, None] < rows_left,
            other=0.0,
        )
    u_copy: gl.constexpr = _walk_copy_layout(BT, BV, NW)
    u_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, u_copy))
    u_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, u_copy))
    if BV > V or not WRITE_OUTPUT:
        # Summary blocks hold transfer rows past V, which read no U.
        u_mask = (u_rows[:, None] < rows_left) & (u_cols[None, :] < V - value0)
    else:
        u_mask = u_rows[:, None] < rows_left
    cdna4.async_copy.buffer_load_to_shared(
        u_ring.index(slot),
        u + (first * HV + head) * V,
        u_rows[:, None] * (HV * V) + value0 + u_cols[None, :],
        mask=u_mask,
        other=0.0,
    )
    cdna4.async_copy.commit_group()


@gluon.jit
def _walk_chunks(
    state,
    w,
    u,
    kn,
    qn,
    aqk,
    gcum,
    output,
    checkpoint_states,
    checkpoint_starts,
    checkpoint_every,
    begin,
    length,
    sequence,
    head,
    chunk_lo,
    chunk_hi,
    value0,
    SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
    STORE_CHECKPOINTS: gl.constexpr,
):
    """Carry ``BV`` state rows from ``value0`` across chunks [chunk_lo, chunk_hi).

    Per chunk, with S the [BV, K] rows:

    ``v = u^T - S w^T``
    ``o = scale (e^gc (qn S^T) + Aqk v^T)``   (WRITE_OUTPUT)
    ``S = e^(gc_last) S + (v e^(gc_last - gc)) kn``

    Each warp owns 16 whole state rows, so S and v stay in registers. w, kn,
    u, qn and Aqk arrive through a two-slot LDS ring.
    """
    GROUP: gl.constexpr = HV // HQ
    khead = head // GROUP
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, state_layout, k_width=4)
    b_op: gl.constexpr = gl.DotOperandLayout(1, state_layout, k_width=4)
    out_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    out_a: gl.constexpr = gl.DotOperandLayout(0, out_layout, k_width=4)
    out_b: gl.constexpr = gl.DotOperandLayout(1, out_layout, k_width=4)
    w_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
    )
    k_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 16)
    )
    u_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, BV], _walk_ring_layout(BT, BV, 4)
    )
    if WRITE_OUTPUT:
        q_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
        )
        a_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, BT], _walk_ring_layout(BT, BT, 4)
        )
    else:
        q_ring = w_ring
        a_ring = w_ring

    out_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, out_layout))
    out_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, out_layout))
    token_cols = gl.arange(0, BT, layout=gl.SliceLayout(0, state_layout))
    gate_base = begin.to(gl.int64) * HV + head

    if chunk_lo < chunk_hi:
        _walk_issue(
            w,
            u,
            kn,
            qn,
            aqk,
            w_ring,
            u_ring,
            k_ring,
            q_ring,
            a_ring,
            0,
            begin,
            length,
            head,
            khead,
            chunk_lo * BT,
            value0,
            HQ,
            HV,
            K,
            V,
            BT,
            BV,
            NW,
            WRITE_OUTPUT,
        )
    for local_chunk in range(chunk_lo, chunk_hi):
        token0 = local_chunk * BT
        slot = (local_chunk - chunk_lo) % 2
        rows_left = length - token0
        gates = gcum + gate_base + token0 * HV
        gate_last = gl.load(gates + (gl.minimum(rows_left, BT) - 1) * HV)
        gate_cols = cdna4.buffer_load(
            gates, token_cols * HV, mask=token_cols < rows_left, other=0.0
        )
        if WRITE_OUTPUT:
            gate_rows = cdna4.buffer_load(
                gates, out_rows * HV, mask=out_rows < rows_left, other=0.0
            )
        # Wait before issuing the next chunk, so the wait never covers it.
        cdna4.async_copy.wait_group(0)
        if local_chunk + 1 < chunk_hi:
            _walk_issue(
                w,
                u,
                kn,
                qn,
                aqk,
                w_ring,
                u_ring,
                k_ring,
                q_ring,
                a_ring,
                1 - slot,
                begin,
                length,
                head,
                khead,
                token0 + BT,
                value0,
                HQ,
                HV,
                K,
                V,
                BT,
                BV,
                NW,
                WRITE_OUTPUT,
            )

        state_bf16 = state.to(gl.bfloat16)
        state_a = gl.convert_layout(state_bf16, a_op)
        w_t = w_ring.index(slot).permute([1, 0]).load(b_op)
        zero = gl.zeros([BV, BT], gl.float32, state_layout)
        u_t = u_ring.index(slot).permute([1, 0]).load(state_layout)
        v = u_t.to(gl.float32) - cdna4.mfma(state_a, w_t, zero)
        if WRITE_OUTPUT:
            # o = scale (e^gc qn S^T + Aqk v^T); the producer zero-fills Aqk
            # above the diagonal.
            out = cdna4.mfma(
                q_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(state_bf16, [1, 0]), out_b),
                gl.zeros([BT, BV], gl.float32, out_layout),
            )
            out = cdna4.mfma(
                a_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(v.to(gl.bfloat16), [1, 0]), out_b),
                out * gl.exp(gate_rows)[:, None],
            )
            cdna4.buffer_store(
                (out * SCALE).to(output.dtype.element_ty),
                output + ((begin + token0).to(gl.int64) * HV + head) * V,
                out_rows[:, None] * (HV * V) + value0 + out_cols[None, :],
                mask=out_rows[:, None] < rows_left,
            )
        v_decayed = (v * gl.exp(gate_last - gate_cols)[None, :]).to(gl.bfloat16)
        k_tile = k_ring.index(slot).load(b_op)
        state = cdna4.mfma(
            gl.convert_layout(v_decayed, a_op), k_tile, state * gl.exp(gate_last)
        )
        if STORE_CHECKPOINTS:
            # ATOM: interior chunk-boundary snapshots. ``checkpoint_every`` is
            # ATOM's ``snap_idx`` (flattened chunk boundary -> snapshot row or
            # -1) and ``checkpoint_starts`` the per-sequence chunk offsets;
            # ``checkpoint_states`` is the K-last [rows, HV, V, K] buffer.
            done = local_chunk + 1
            ck_slot = gl.load(
                checkpoint_every + gl.load(checkpoint_starts + sequence) + done,
                mask=done * BT < length,
                other=-1,
            )
            if ck_slot >= 0:
                ck_row = ck_slot.to(gl.int64)
                ck_rows = value0 + gl.arange(
                    0, BV, layout=gl.SliceLayout(1, state_layout)
                )
                ck_keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
                cdna4.buffer_store(
                    state.to(checkpoint_states.dtype.element_ty),
                    checkpoint_states + (ck_row * HV + head) * (V * K),
                    ck_rows[:, None] * K + ck_keys[None, :],
                    mask=(ck_rows[:, None] < V) & (ck_keys[None, :] < K),
                )
    return state


@gluon.jit
def _state_rows(
    value0,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
):
    """Offsets of rows [value0, value0 + BV) of a [V, K] state and their in-range mask."""
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, state_layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
    offsets = rows[:, None] * K + keys[None, :]
    return offsets, (rows[:, None] < V) & (keys[None, :] < K), rows, keys


@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_groups", "checkpoint_every", "chunks_per_group"),
)
def gluon_gdn_chunk_prefill_gfx950(
    w,
    u,
    kn,
    qn,
    aqk,
    gcum,
    initial_state,
    output,
    final_state,
    group_entry,
    checkpoint_states,
    checkpoint_starts,
    checkpoint_every,
    cu_seqlens,
    num_groups,
    chunks_per_group,
    SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    FROM_GROUP_ENTRY: gl.constexpr,
    STORE_CHECKPOINTS: gl.constexpr,
    STATE_KV: gl.constexpr,
):
    """Walk one (row block, sequence, value head, time group); write its output.

    ATOM: with ``STATE_KV`` the initial and final states are [.., K, V] (the
    SSM pool's order) and the walk transposes them in its own loads/stores.

    Unsplit, the single group walks from the initial state. Split, each group
    starts from its ``group_entry`` state, which the summary and chain kernels
    produce. The last group writes the FP32 final state.
    """
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    group = gl.program_id(2)
    sequence = sequence_head // HV
    head = sequence_head % HV
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    num_chunks = gl.cdiv(length, BT)
    seq_groups = _seq_groups(num_chunks, num_groups, chunks_per_group)
    if group >= seq_groups:
        return
    chunk_lo, chunk_hi = _walk_group_chunks(num_chunks, seq_groups, group)
    offsets, mask, rows, keys = _state_rows(value0, K, V, BV, NW)
    if STATE_KV:
        io_offsets = keys[None, :] * V + rows[:, None]
    else:
        io_offsets = offsets
    plane = sequence_head.to(gl.int64) * (V * K)
    if FROM_GROUP_ENTRY:
        # Group 0 starts from the initial state itself (a sequence with a
        # single group has no summary to copy it into group_entry[0]).
        if group == 0:
            state = cdna4.buffer_load(
                initial_state + plane, io_offsets, mask=mask, other=0.0
            ).to(gl.float32)
        else:
            slot = _group_slots_base(
                sequence, cu_seqlens, num_groups, chunks_per_group, BT
            )
            state = cdna4.buffer_load(
                group_entry + ((slot + group - 1) * HV + head).to(gl.int64) * (V * K),
                offsets,
                mask=mask,
                other=0.0,
            ).to(gl.float32)
    else:
        state = cdna4.buffer_load(
            initial_state + plane, io_offsets, mask=mask, other=0.0
        ).to(gl.float32)
    state = _walk_chunks(
        state,
        w,
        u,
        kn,
        qn,
        aqk,
        gcum,
        output,
        checkpoint_states,
        checkpoint_starts,
        checkpoint_every,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        SCALE,
        HQ,
        HV,
        K,
        V,
        BT,
        BV,
        NW,
        True,
        STORE_CHECKPOINTS,
    )
    if group == seq_groups - 1:
        cdna4.buffer_store(state, final_state + plane, io_offsets, mask=mask)


@gluon.jit
def _seq_groups(num_chunks, num_groups, chunks_per_group):
    """Time groups of one sequence: ``num_groups`` for all (TokenSpeed), or,
    with ``chunks_per_group > 0`` (ATOM mixed lengths), one group per
    ``chunks_per_group`` chunks of this sequence, at most ``num_groups``."""
    if chunks_per_group > 0:
        groups = gl.minimum(gl.cdiv(num_chunks, chunks_per_group), num_groups)
        groups = gl.maximum(groups, 1)
    else:
        groups = num_groups + 0 * num_chunks
    return groups


@gluon.jit
def _group_slots_base(sequence, cu_seqlens, num_groups, chunks_per_group, BT):
    """First row, in ``HV`` planes, of ``sequence``'s groups 1.. in the packed
    group buffers (`_group_slots`): group ``g >= 1`` of a sequence is row
    ``base + g - 1``. Group 0 starts from the initial state and has no row, so
    a sequence walked in one group takes none."""
    if chunks_per_group > 0:
        base = sequence * 0
        for s in range(sequence):
            length = gl.load(cu_seqlens + s + 1) - gl.load(cu_seqlens + s)
            base += (
                _seq_groups(
                    gl.cdiv(length.to(gl.int32), BT), num_groups, chunks_per_group
                )
                - 1
            )
    else:
        base = sequence * (num_groups - 1)
    return base


@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_groups", "chunks_per_group"),
)
def gluon_gdn_chunk_prefill_summary_gfx950(
    w,
    u,
    kn,
    gcum,
    initial_state,
    group_entry,
    group_b,
    group_m,
    cu_seqlens,
    num_groups,
    chunks_per_group,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    STATE_KV: gl.constexpr,
):
    """Summarize one time group of a split walk as ``S_out = S_in M + B``.

    A chunk maps the state affinely, so a run of chunks composes to
    ``S_in M + B``. Rows [0, V) start at zero and give B; transfer rows
    [V, V + K) start as the identity, read no u, and give M. Group 0 knows its
    entry, the initial state: it copies it to ``group_entry[0]`` and walks it,
    value rows only, into ``group_entry[1]``. The last group needs no summary
    and is not launched.
    """
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    group = gl.program_id(2)
    if group == 0 and value0 >= V:
        return
    sequence = sequence_head // HV
    head = sequence_head % HV
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    num_chunks = gl.cdiv(length, BT)
    seq_groups = _seq_groups(num_chunks, num_groups, chunks_per_group)
    if group >= seq_groups - 1:
        # This sequence's last group (or past it): nothing to summarize.
        return
    chunk_lo, chunk_hi = _walk_group_chunks(num_chunks, seq_groups, group)
    offsets, mask, rows, keys = _state_rows(value0, K, V, BV, NW)
    plane = sequence_head.to(gl.int64) * (V * K)
    slot = _group_slots_base(sequence, cu_seqlens, num_groups, chunks_per_group, BT)
    if group == 0:
        # ATOM: the walk's group 0 reads the initial state itself, so it is
        # not copied into group_entry[0].
        if STATE_KV:
            init_offsets = keys[None, :] * V + rows[:, None]
        else:
            init_offsets = offsets
        state = cdna4.buffer_load(
            initial_state + plane, init_offsets, mask=mask, other=0.0
        ).to(gl.float32)
    else:
        state = gl.where(rows[:, None] - V == keys[None, :], 1.0, 0.0)
    state = _walk_chunks(
        state,
        w,
        u,
        kn,
        w,
        w,
        gcum,
        w,
        gcum,
        cu_seqlens,
        1,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        1.0,
        HQ,
        HV,
        K,
        V,
        BT,
        BV,
        NW,
        False,
        False,
    )
    # Group 0 yields group 1's entry; group g >= 1 its own B and M.
    row = ((slot + gl.maximum(group, 1) - 1) * HV + head).to(gl.int64)
    if group == 0:
        dest = group_entry + row * (V * K)
    else:
        dest = group_b + row * (V * K)
    cdna4.buffer_store(state, dest, offsets, mask=mask)
    if group != 0:
        cdna4.buffer_store(
            state.to(group_m.dtype.element_ty),
            group_m + row * (K * K),
            offsets - V * K,
            mask=(rows[:, None] >= V) & (keys[None, :] < K),
        )


@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_groups", "chunks_per_group"),
)
def gluon_gdn_chunk_prefill_chain_gfx950(
    group_entry,
    group_b,
    group_m,
    num_groups,
    cu_seqlens,
    chunks_per_group,
    HV: gl.constexpr,
    BT: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
):
    """Chain group summaries into entry states: ``entry[g + 1] = entry[g] M_g + B_g``."""
    NW: gl.constexpr = 4
    layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, layout, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, layout, k_width=8)
    m_copy: gl.constexpr = _walk_copy_layout(K, K, NW)
    m_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, K, K], _walk_ring_layout(K, K, 16)
    )
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    sequence = sequence_head // HV
    head = sequence_head % HV
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    seq_groups = _seq_groups(gl.cdiv(length, BT), num_groups, chunks_per_group)
    if seq_groups <= 2:
        # Group 1's entry comes from the summary of group 0; nothing to chain.
        return
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, layout))
    state_offsets = rows[:, None] * K + keys[None, :]
    m_rows = gl.arange(0, K, layout=gl.SliceLayout(1, m_copy))
    m_cols = gl.arange(0, K, layout=gl.SliceLayout(0, m_copy))
    m_offsets = m_rows[:, None] * K + m_cols[None, :]
    # Group g >= 1 is row (base + g - 1) * HV + head of the packed buffers.
    base = _group_slots_base(sequence, cu_seqlens, num_groups, chunks_per_group, BT)
    plane = (base * HV + head).to(gl.int64)
    stride = HV
    state = cdna4.buffer_load(group_entry + plane * (V * K), state_offsets)
    cdna4.async_copy.buffer_load_to_shared(
        m_ring.index(0), group_m + plane * (K * K), m_offsets
    )
    cdna4.async_copy.commit_group()
    offset = cdna4.buffer_load(group_b + plane * (V * K), state_offsets)
    for group in range(1, seq_groups - 1):
        slot = (group - 1) % 2
        plane = ((base + group - 1) * HV + head).to(gl.int64)
        cdna4.async_copy.wait_group(0)
        cdna4.async_copy.buffer_load_to_shared(
            m_ring.index(1 - slot), group_m + (plane + stride) * (K * K), m_offsets
        )
        cdna4.async_copy.commit_group()
        next_offset = cdna4.buffer_load(
            group_b + (plane + stride) * (V * K), state_offsets
        )
        state = cdna4.mfma(
            gl.convert_layout(state.to(gl.bfloat16), a_op),
            m_ring.index(slot).load(b_op),
            offset,
        )
        cdna4.buffer_store(
            state, group_entry + (plane + stride) * (V * K), state_offsets
        )
        offset = next_offset
    cdna4.async_copy.wait_group(0)


@functools.cache
def _num_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _scan_groups(
    num_sequences: int, heads: int, num_chunks: int, block_value: int, value_dim: int
) -> int:
    """Time groups per sequence, so few long sequences still fill the GPU."""
    chunks_per_sequence = num_chunks // max(num_sequences, 1)
    planes = num_sequences * heads * (value_dim // block_value)
    cus = _num_cus(torch.cuda.current_device())
    groups = min(cus // planes, chunks_per_sequence // 4, 32)
    unsplit_fills = num_sequences * heads * (value_dim // 32) >= 3 * cus // 4
    if (
        chunks_per_sequence < 24
        or groups < 4
        or (unsplit_fills and chunks_per_sequence < 48)
    ):
        return 1
    return groups


def _walk_warps(block: int, value_dim: int, split: bool) -> int:
    """Warps of a walk over ``block`` value rows: one per 16 rows unsplit."""
    if split:
        return 8 if block == value_dim else 4
    return max(block // 16, 2)


# Per-sequence time groups (`_plan_mixed`): chunks per group, the shortest
# longest sequence they are planned for, and how unequal the lengths must be.
_SEQ_CHUNKS_PER_GROUP = 32
_SEQ_MIN_LONGEST = 48
_SEQ_IMBALANCE = 1.75


def _plan_mixed(seq_chunks, heads, value_dim, cus, ts_groups, ts_block):
    """(max groups, chunks per group, walk block) for per-sequence time groups,
    or None to keep the TokenSpeed plan.

    The walk is serial over a group's chunks, so its depth is the longest
    group. TokenSpeed gives every sequence the same group count, sized from
    the average length; when that leaves the batch unsplit (few sequences of
    mixed length, e.g. [3000, 8192, 700] tokens) the walk is as deep as the
    longest sequence. Then each sequence gets ceil(chunks / cpg) groups of its
    own instead. cpg = 32 (2048 tokens) came out best or within ~7% of the best
    of a 4..48 sweep on every mixed batch measured on MI355X; where
    TokenSpeed already splits (one long sequence, or many sequences that fill
    the GPU unsplit) its plan was faster and is kept, and so it is for
    near-equal lengths (longest < 1.75x the mean).
    """
    if not seq_chunks or ts_groups != 1:
        return None
    cpg = _SEQ_CHUNKS_PER_GROUP
    longest = max(seq_chunks)
    if longest < _SEQ_MIN_LONGEST:
        return None
    # Only for imbalanced batches: with near-equal lengths the uniform plan
    # (unsplit, or TokenSpeed's groups) measured faster ([4096]*2: -5%,
    # [3072]*3: -22% for per-sequence groups).
    if longest * len(seq_chunks) < _SEQ_IMBALANCE * sum(seq_chunks):
        return None
    per_seq = [max(1, -(-c // cpg)) for c in seq_chunks]
    if max(per_seq) < 2:
        return None
    return max(per_seq), cpg, value_dim


def launch_gluon_gdn_chunk_prefill_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    qk_l2norm: bool = True,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    checkpoint_snap_idx: torch.Tensor | None = None,
    seq_chunks: list[int] | None = None,
    state_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk-parallel GDN prefill on packed GFX950 inputs.

    Args:
        q: Packed queries ``[1, T, HQ, K]``.
        k: Packed keys ``[1, T, HQ, K]``.
        v: Packed values ``[1, T, HV, V]``; ``HV`` is a multiple of ``HQ`` and
            value head ``h`` reads key head ``h // (HV // HQ)``.
        g: Log-space forget gate ``[1, T, HV]``.
        beta: Delta coefficients ``[1, T, HV]`` (already through the sigmoid).
        scale: Output scale.
        initial_state: K-last initial state ``[N, HV, V, K]`` (any float dtype).
        cu_seqlens: Packed-sequence prefix sums ``[N + 1]``.
        chunk_indices: ``[chunks, 2]`` ``(sequence, local chunk)`` pairs of
            every 64-token chunk.
        qk_l2norm: Whether to L2-normalize Q/K.
        checkpoint_states: Optional K-last ``[rows, HV, V, K]`` buffer
            receiving the state at every chunk boundary ``j`` with
            ``checkpoint_snap_idx[j] >= 0``, into that row.
        checkpoint_cu_starts: ``[N + 1]`` first flattened chunk of each
            sequence (``prepare_chunk_offsets``).
        checkpoint_snap_idx: Flattened chunk boundary -> snapshot row, or -1.
        seq_chunks: Host 64-token chunk counts of the sequences, for the
            per-sequence time groups of `_plan_mixed`; None keeps the
            uniform plan.
        state_kv: ``initial_state`` and the final state are [N, HV, K, V]
            (ATOM's layout) instead of K-last.

    Returns:
        The packed output ``[1, T, HV, V]`` (dtype of ``v``) and the FP32
        K-last final state ``[N, HV, V, K]``.
    """
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("gfx950 Gluon GDN prefill requires packed [1,T,H,K] inputs")
    if k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("q, k and v must be packed over the same tokens")
    total_tokens, q_heads, key_dim = q.shape[1:]
    v_heads, value_dim = v.shape[2:]
    if key_dim != GDN_CHUNK_PREFILL_KEY_DIM or value_dim != GDN_CHUNK_PREFILL_VALUE_DIM:
        raise ValueError("gfx950 Gluon GDN prefill specializes K=V=128")
    if v_heads % q_heads:
        raise ValueError("value heads must be a multiple of key heads")
    if g.shape != (1, total_tokens, v_heads) or beta.shape != g.shape:
        raise ValueError("g and beta must have shape [1,T,HV]")
    num_sequences = cu_seqlens.numel() - 1
    if initial_state.shape != (num_sequences, v_heads, value_dim, key_dim):
        raise ValueError("initial_state must have the K-last shape [N,HV,V,K]")

    q = q[0].contiguous()
    k = k[0].contiguous()
    v = v[0].contiguous()
    g = g[0].contiguous()
    beta = beta[0].contiguous()
    initial_state = initial_state.contiguous()
    chunk_size = GDN_CHUNK_PREFILL_CHUNK_SIZE
    num_chunks = chunk_indices.shape[0]
    device = q.device

    qn = torch.empty_like(q, dtype=torch.bfloat16)
    kn = torch.empty_like(k, dtype=torch.bfloat16)
    w = torch.empty(total_tokens, v_heads, key_dim, device=device, dtype=torch.bfloat16)
    u = torch.empty_like(v, dtype=torch.bfloat16)
    aqk = torch.empty(
        total_tokens, v_heads, chunk_size, device=device, dtype=torch.bfloat16
    )
    gcum = torch.empty(total_tokens, v_heads, device=device, dtype=torch.float32)
    if output is None:
        output = torch.empty_like(v)
    else:
        # ATOM: write straight into the caller's packed [T, HV, V] buffer.
        output = output.view(total_tokens, v_heads, value_dim)
        assert output.is_contiguous() and output.dtype == v.dtype
    final_state = torch.empty(
        num_sequences, v_heads, value_dim, key_dim, device=device, dtype=torch.float32
    )
    if num_chunks:
        gluon_gdn_chunk_prefill_prepare_gfx950[(num_chunks, v_heads)](
            q,
            k,
            v,
            g,
            beta,
            qn,
            kn,
            w,
            u,
            aqk,
            gcum,
            cu_seqlens,
            chunk_indices,
            HQ=q_heads,
            HV=v_heads,
            D=key_dim,
            BT=chunk_size,
            BC=_SUBCHUNK_SIZE,
            NW=_PREPARE_WARPS,
            L2NORM=qk_l2norm,
            num_warps=_PREPARE_WARPS,
            llvm_fn_attrs="amdgpu-sched-strategy=max-ilp",
        )
    store_checkpoints = checkpoint_states is not None
    _launch_state_walk(
        walk_args=(w, u, kn, qn, aqk, gcum, initial_state, output, final_state),
        summary_args=(w, u, kn, gcum, initial_state),
        checkpoint_args=(
            (checkpoint_states, checkpoint_cu_starts, checkpoint_snap_idx)
            if store_checkpoints
            else (gcum, cu_seqlens, 1)
        ),
        cu_seqlens=cu_seqlens,
        num_sequences=num_sequences,
        q_heads=q_heads,
        v_heads=v_heads,
        num_chunks=num_chunks,
        key_dim=key_dim,
        value_dim=value_dim,
        chunk_size=chunk_size,
        scale=scale,
        store_checkpoints=store_checkpoints,
        seq_chunks=seq_chunks,
        state_kv=state_kv,
    )
    return output.unsqueeze(0), final_state


def _launch_state_walk(
    *,
    walk_args: tuple,
    summary_args: tuple,
    checkpoint_args: tuple,
    cu_seqlens: torch.Tensor,
    num_sequences: int,
    q_heads: int,
    v_heads: int,
    num_chunks: int,
    key_dim: int,
    value_dim: int,
    chunk_size: int,
    scale: float,
    store_checkpoints: bool,
    seq_chunks: list[int] | None = None,
    state_kv: bool = False,
) -> None:
    """Walk the chunk recurrence into the output and final state.

    When too few sequences would idle the GPU, each sequence is split into
    time groups: every group is summarized at once, the summaries are chained
    into each group's entry state, and every group is then walked at once.
    """
    initial_state = walk_args[6]
    device = initial_state.device
    planes = num_sequences * v_heads
    cus = _num_cus(torch.cuda.current_device())
    chunk_limited = num_chunks // max(num_sequences, 1) // 4 < cus // planes
    split_block = value_dim // 2 if chunk_limited else value_dim
    groups = _scan_groups(num_sequences, v_heads, num_chunks, split_block, value_dim)
    # ATOM: per-sequence time groups for mixed lengths (cpg = chunks per
    # group; 0 keeps TokenSpeed's uniform groups).
    cpg = 0
    summary_group_planes = 0
    if seq_chunks is not None:
        plan = _plan_mixed(seq_chunks, v_heads, value_dim, cus, groups, split_block)
        if plan is not None:
            groups, cpg, split_block = plan
    if cpg > 0 and seq_chunks is not None:
        groups = max(groups, 1)
        per_seq = [max(1, min(-(-c // cpg), groups)) for c in seq_chunks]
        groups = max(per_seq)
        summary_group_planes = sum(n - 1 for n in per_seq) * v_heads
    if groups <= 1:
        groups, cpg = 1, 0
    common = {
        "HQ": q_heads,
        "HV": v_heads,
        "K": key_dim,
        "V": value_dim,
        "BT": chunk_size,
        "num_stages": 1,
        "waves_per_eu": 1,
    }
    summary_blocks = (value_dim + key_dim, (value_dim + key_dim) // 2)
    unsplit_blocks = (32, 64, value_dim)

    def walk_kernel_args(group_entry):
        return (*walk_args, group_entry, *checkpoint_args, cu_seqlens)

    if num_sequences == 0:
        return

    def walk(block: int, group_entry: torch.Tensor) -> None:
        warps = _walk_warps(block, value_dim, groups > 1)
        gluon_gdn_chunk_prefill_gfx950[(value_dim // block, planes, groups)](
            *walk_kernel_args(group_entry),
            groups,
            cpg,
            SCALE=scale,
            BV=block,
            NW=warps,
            FROM_GROUP_ENTRY=groups > 1,
            STORE_CHECKPOINTS=store_checkpoints,
            STATE_KV=state_kv,
            num_warps=warps,
            **common,
        )

    if groups == 1:
        block = next(
            width
            for width in unsplit_blocks
            if width == value_dim or planes * (value_dim // width) <= cus
        )
        walk(block, initial_state)
        return
    # ATOM: packed per sequence (`_group_slots_base`): rows only for groups
    # 1.. of the sequences that split, not groups x every plane (an 8192-token
    # prompt beside 63 short ones at 48 heads would take ~1.9 GiB that way).
    slots = summary_group_planes if cpg > 0 else planes * (groups - 1)
    group_entry = torch.empty(
        (slots, value_dim, key_dim), dtype=torch.float32, device=device
    )
    group_b = torch.empty_like(group_entry)
    group_m = torch.empty(
        (slots, key_dim, key_dim), dtype=torch.bfloat16, device=device
    )
    summary_planes = summary_group_planes if cpg > 0 else planes * (groups - 1)
    summary_block = summary_blocks[1 if 2 * summary_planes <= cus else 0]
    gluon_gdn_chunk_prefill_summary_gfx950[
        ((value_dim + key_dim) // summary_block, planes, groups - 1)
    ](
        *summary_args,
        group_entry,
        group_b,
        group_m,
        cu_seqlens,
        groups,
        cpg,
        BV=summary_block,
        NW=4,
        STATE_KV=state_kv,
        num_warps=4,
        **common,
    )
    if groups > 2:
        gluon_gdn_chunk_prefill_chain_gfx950[(value_dim // 16, planes)](
            group_entry,
            group_b,
            group_m,
            groups,
            cu_seqlens,
            cpg,
            HV=v_heads,
            BT=chunk_size,
            K=key_dim,
            V=value_dim,
            BV=16,
            num_warps=4,
        )
    walk(split_block, group_entry)


def chunk_gated_delta_rule_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_chunks: list[int] | None = None,
    scale: float | None = None,
    o: torch.Tensor | None = None,
    snapshots: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True,
    output_final_state=True, head_first=False)`` for packed BF16 ``[1, T, H, 128]``
    inputs on gfx950 (see `supports`).

    ``initial_state`` and the returned FP32 final state are ATOM's
    ``[N, HV, K, V]``. ``o`` (``[1, T, HV, V]``, contiguous, ``v``'s dtype) is
    written when given. ``seq_chunks`` are the sequences' host 64-token chunk
    counts (`_plan_mixed`). ``snapshots = (snap_idx, chunk_offsets, h_vk)``
    stores the state at every flattened chunk boundary ``j`` with
    ``snap_idx[j] >= 0`` into row ``snap_idx[j]`` of the K-last ``h_vk``
    ``[rows, HV, V, K]`` (``interior_state_snapshots``' plan).
    """
    if scale is None:
        scale = k.shape[-1] ** -0.5
    chunk_indices = prepare_chunk_indices(cu_seqlens, GDN_CHUNK_PREFILL_CHUNK_SIZE)
    out, final = launch_gluon_gdn_chunk_prefill_gfx950(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state.contiguous(),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        qk_l2norm=True,
        output=o,
        checkpoint_states=None if snapshots is None else snapshots[2],
        checkpoint_cu_starts=None if snapshots is None else snapshots[1],
        checkpoint_snap_idx=None if snapshots is None else snapshots[0],
        seq_chunks=seq_chunks,
        state_kv=True,
    )
    return (o if o is not None else out), final


# (key heads, value heads) per rank it is tested for: Qwen3.8-Flash-Next's
# 16 / 48 at TP1, 8 / 24 at TP2 and 4 / 12 at TP4.
SUPPORTED_HEADS = ((16, 48), (8, 24), (4, 12))


def supports(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Packed BF16 ``[1, T, H, 128]`` queries / keys and ``[1, T, HV, 128]``
    values, ``(H, HV)`` one of `SUPPORTED_HEADS`."""
    return (
        q.ndim == 4
        and q.shape[0] == 1
        and q.shape == k.shape
        and v.ndim == 4
        and v.shape[:2] == q.shape[:2]
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == GDN_CHUNK_PREFILL_KEY_DIM
        and v.shape[-1] == GDN_CHUNK_PREFILL_VALUE_DIM
        and (q.shape[2], v.shape[2]) in SUPPORTED_HEADS
    )


__all__ = [
    "GDN_CHUNK_PREFILL_CHUNK_SIZE",
    "GDN_CHUNK_PREFILL_KEY_DIM",
    "GDN_CHUNK_PREFILL_VALUE_DIM",
    "SUPPORTED_HEADS",
    "chunk_gated_delta_rule_gfx950",
    "launch_gluon_gdn_chunk_prefill_gfx950",
    "supports",
]
