# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The greedy DSpark Markov block under TP in one persistent launch (the K3.1
draft's: TP up to 8, Markov rank up to 512, up to ``MAX_ROWS`` requests). The
kernel only; a caller (plugin_poc ``k3-markov-shard-provider``, option
``draft_markov_walk``) owns the workspace (`SymmetricPeerBuffer` words, every
rank's address) and the checks.

ATOM samples the block one position at a time (`dspark_markov_argmax`, stage 1
over V tiles and stage 2; over a vocab shard `dspark_markov_argmax_tp` adds the
exchange of each rank's ``(max, id)``), or in one launch where
`dspark_markov_persistent` fits (MiniMax-M3.1: TP 4, Markov rank 256 held in
registers). This kernel walks all ``T`` positions in one launch at Kimi-K3.1's
TP 8 and rank 512: one program a V tile of this rank's vocab shard, as stage 1
tiles it, and a position is

1. the tile's biased logits and their (max, lowest id): stage 1's GEMV and
   epilogue (`_walk_logits` is `markov_logits_tile` with ``x_{k-1}`` in
   registers; ``W2_RESIDENT`` reads the tile's W2 once for all T positions);
2. that pair as one tagged word to the tile's slot on every rank, at once;
3. every program waits for every rank's every tile, reduces each rank's tiles
   as stage 2 does (`argmax_lowest_id`'s rule, an all-miss row answering 0)
   and picks over the ranks as `_argmax_gather_kernel` does (the lowest rank
   among equal maxima, the first NaN). Program 0 writes the id to
   ``out[:, k + 1]``; every program carries it to the next position.

The same ids as the per-position ops, bit for bit: the same tile GEMV (same
tiles, MFMA shape and K order), the same reductions on the same values.

Protocol. A word is ``(fp32 bits << 32) | (tag << 18) | id`` (ids < 2**18 - 1;
the tile sentinel is ``0x3FFFF``) written by one 64-bit atomic, so a reader
sees all of it or none. ``tag`` is the walk step (``epoch + k + 1``, the
epoch kept in this rank's workspace, ``T`` more each launch on every rank)
mod 2**14. Slots are double-buffered by the step's parity: no program can
write step ``t + 2`` before every program of every rank read step ``t`` (that
write follows its own step ``t + 1`` wait, which needs every program's step
``t + 1`` word, each sent after that program's step ``t`` reads), so a slot
holds step ``t`` or ``t - 2`` and an equal tag is exact. That needs every
slot written every step, so a tile sends all ``MAXR`` rows whatever ``B``
is: a row left unwritten while ``B`` was small would keep an old tag that
can equal a later step's (mod 2**14) and pass a wait. The writes are the
tiles' sends. All ranks launch it at the same point of the block (the call is
TP-uniform), as they do the all-gathers it replaces. Every program must be
resident at once: the caller keeps the grid within the CU count.

Waits poll this rank's own uncached memory, one of two ways the caller picks:

- relaxed system-scope atomics (the default): Triton 3.8 dropped `volatile`
  from a spin loop's loads and a walk hung;
- ``POLL_LOADS``: volatile ``.cv`` loads. On MI355X (image rocm/atom-dev
  nightly_202612141535), at TP8 and one request, a block took 57 us with
  them and 3.35 ms with the atomics; plugin_poc's Kimi-K3.1 C1 recipe sets
  them (``draft_markov_walk_poll_loads``).
"""

import triton
import triton.language as tl

from atom.model_ops.tile_argmax import argmax_lowest_id

_ID_BITS = 18
_ID_MASK = (1 << _ID_BITS) - 1  # also the tile sentinel's code
_TAG_MASK = (1 << 14) - 1
_SENTINEL = 2147483647
# rows of one launch: every program holds the whole [rows, ranks, tiles] mailbox
MAX_ROWS = 4
_HEAD_WORDS = 64  # word 0: the epoch


@triton.jit
def _pack(val, idx, tag):
    lo = (tag << 18) | idx.to(tl.int64)
    return (val.to(tl.int32, bitcast=True).to(tl.int64) << 32) | lo


@triton.jit
def _val(word):
    return (word >> 32).to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit
def _now(x):
    """The 100 MHz GPU real-time clock (``TRACE`` only)."""
    return tl.inline_asm_elementwise(
        "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
        "=s,s",
        [x],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _stamp_first(ptr, tile):
    """Program 0 writes the clock to ``ptr`` (``TRACE`` only)."""
    if tile == 0:
        tl.store(ptr, _now(tile))


@triton.jit
def _is_nan(word):
    """Whether the fp32 of a `_pack` word is a NaN: all exponent bits and a
    mantissa bit set."""
    return ((word >> 32) & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _walk_logits(
    prev,
    base_ptr,
    w1_ptr,
    w2_ptr,
    offs_row,
    offs_v,
    row_mask,
    v_mask,
    rank,
    stride_base_row,
    stride_w1_vocab,
    stride_w2_vocab,
    vocab_offset,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """`markov_logits_tile` with ``prev`` in registers and no embed store."""
    acc = tl.zeros((BLOCK_ROW, BLOCK_V), dtype=tl.float32)
    for k in range(tl.cdiv(rank, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < rank
        embed = tl.load(
            w1_ptr + prev[:, None].to(tl.int64) * stride_w1_vocab + offs_k[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w2 = tl.load(
            w2_ptr
            + (vocab_offset + offs_v[None, :]).to(tl.int64) * stride_w2_vocab
            + offs_k[:, None],
            mask=v_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(embed, w2, acc)
    base = tl.load(
        base_ptr + offs_row[:, None].to(tl.int64) * stride_base_row + offs_v[None, :],
        mask=row_mask[:, None] & v_mask[None, :],
        other=0.0,
    )
    return tl.where(v_mask[None, :], base.to(tl.float32) + acc, float("-inf"))


@triton.jit
def _markov_walk_kernel(
    base_ptr,  # [B, T, V/tp] this rank's shard of the block's base logits
    anchor_ptr,  # [B] x_0
    out_ptr,  # [B, T + 1] ids: the anchors, then the block
    w1_ptr,
    w2_ptr,
    peers_ptr,  # [tp] int64: every rank's workspace address (uncached int64 words)
    trace_ptr,  # TRACE: int64 clock stamps
    tp_rank,
    num_rows,
    num_draft,
    vocab_size,
    rank,
    num_tiles,
    stride_base_row,
    stride_base_pos,
    stride_anchor,
    stride_out_row,
    stride_w1_vocab,
    stride_w2_vocab,
    vocab_offset,
    MBOX: tl.constexpr,  # word offset of the mailbox
    NR: tl.constexpr,
    NR_P2: tl.constexpr,
    MAXR: tl.constexpr,
    ROWS: tl.constexpr,  # next_power_of_2(num_rows): the mailbox's row axis
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    RANK_P2: tl.constexpr,
    W2_RESIDENT: tl.constexpr,
    TRACE: tl.constexpr,
    POLL_LOADS: tl.constexpr = False,  # poll with volatile .cv loads
):
    tile = tl.program_id(0)
    offs_row = tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < vocab_size
    ranks = tl.arange(0, NR_P2)
    # the mailbox as [ROWS, NR_P2, BLOCK_TILE]: (row, rank, tile)
    m_row = tl.arange(0, ROWS)[:, None, None]
    m_rank = tl.arange(0, NR_P2)[None, :, None]
    m_tile = tl.arange(0, BLOCK_TILE)[None, None, :]
    t_mask = m_tile < num_tiles
    live = (m_row < num_rows) & (m_rank < NR) & t_mask
    m_row_c = tl.minimum(m_row, num_rows - 1)
    m_rank_c = tl.minimum(m_rank, NR - 1)
    m_tile_c = tl.minimum(m_tile, num_tiles - 1)
    # Raw addresses: off a pointer argument Triton 3.8 makes workspace reads
    # buffer loads and drops `volatile`.
    ws_ptr = tl.load(peers_ptr + tp_rank).to(tl.pointer_type(tl.int64))
    # every rank's base, read once: a send takes its one scalar out of these
    peer_bases = tl.load(peers_ptr + ranks, mask=ranks < NR, other=0)
    epoch = tl.load(ws_ptr, volatile=True, cache_modifier=".cv")
    prev = tl.load(anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0)
    if tile == 0:
        tl.store(
            out_ptr + offs_row * stride_out_row,
            prev.to(out_ptr.dtype.element_ty),
            mask=row_mask,
        )
    prev = prev.to(tl.int64)
    if W2_RESIDENT:
        # the tile's whole W2^T, read once for all T positions and held on
        # chip; one K = rank dot a position runs the same MFMAs in the same K
        # order as the BLOCK_K loop
        offs_r = tl.arange(0, RANK_P2)
        r_ok = offs_r < rank
        w2_all = tl.load(
            w2_ptr
            + (vocab_offset + offs_v[None, :]).to(tl.int64) * stride_w2_vocab
            + offs_r[:, None],
            mask=v_mask[None, :] & r_ok[:, None],
            other=0.0,
        )
    for k in range(num_draft):
        step = epoch + k + 1
        par = step & 1
        tag = step & 16383
        if TRACE:
            _stamp_first(trace_ptr + k * 4, tile)
        # 1. the tile: stage 1
        if W2_RESIDENT:
            embed = tl.load(
                w1_ptr + prev[:, None].to(tl.int64) * stride_w1_vocab + offs_r[None, :],
                mask=row_mask[:, None] & r_ok[None, :],
                other=0.0,
            )
            base = tl.load(
                base_ptr
                + k * stride_base_pos
                + offs_row[:, None].to(tl.int64) * stride_base_row
                + offs_v[None, :],
                mask=row_mask[:, None] & v_mask[None, :],
                other=0.0,
            )
            # the base after the dot, as the K loop adds it: Triton folds
            # `base + dot(.., 0)` into dot(.., base), the base then the
            # bias (another rounding); the select keeps the add out of it
            vals = tl.where(
                v_mask[None, :], tl.dot(embed, w2_all), float("-inf")
            ) + base.to(tl.float32)
        else:
            vals = _walk_logits(
                prev,
                base_ptr + k * stride_base_pos,
                w1_ptr,
                w2_ptr,
                offs_row,
                offs_v,
                row_mask,
                v_mask,
                rank,
                stride_base_row,
                stride_w1_vocab,
                stride_w2_vocab,
                vocab_offset,
                BLOCK_ROW,
                BLOCK_V,
                BLOCK_K,
            )
        tile_max, tile_idx = argmax_lowest_id(
            vals, offs_v[None, :], v_mask[None, :], 2147483647
        )
        code = tl.where(tile_idx != 2147483647, tile_idx + vocab_offset, 262143)
        # 2. the tile's word to its slot on every rank (one scalar address a
        # rank: a vector of peer bases is the compiler's to get wrong)
        word = _pack(tile_max, code, tag)
        for j in tl.static_range(NR):
            peer = tl.sum(tl.where(ranks == j, peer_bases, 0)).to(
                tl.pointer_type(tl.int64)
            )
            tl.atomic_xchg(
                peer
                + MBOX
                + ((par * NR + tp_rank) * BLOCK_TILE + tile) * MAXR
                + offs_row,
                word,
                mask=offs_row < MAXR,  # every row's slot: see the protocol
                sem="relaxed",
                scope="sys",
            )
        if TRACE:
            tl.store(trace_ptr + num_draft * 4 + k * num_tiles + tile, _now(tile))
        # 3. every rank's every tile (polls are atomics: a compiler may not
        # hoist or cache them), each rank's stage 2, `_argmax_gather_kernel`'s
        # pick over the ranks
        # Unmasked, the lanes past the mailbox re-reading a live slot: a masked
        # atomic is a divergent branch, and with the cross-warp sum below the
        # loop became irreducible and a wave never met its barrier.
        slots = (
            ws_ptr
            + MBOX
            + ((par * NR + m_rank_c) * BLOCK_TILE + m_tile_c) * MAXR
            + m_row_c
        )
        if POLL_LOADS:
            words = tl.load(slots, volatile=True, cache_modifier=".cv")
            while tl.sum((live & (((words >> 18) & 16383) != tag)).to(tl.int32)) > 0:
                words = tl.load(slots, volatile=True, cache_modifier=".cv")
        else:
            none = tl.zeros([ROWS, NR_P2, BLOCK_TILE], dtype=tl.int64)
            words = tl.atomic_add(slots, none, sem="relaxed", scope="sys")
            while tl.sum((live & (((words >> 18) & 16383) != tag)).to(tl.int32)) > 0:
                words = tl.atomic_add(slots, none, sem="relaxed", scope="sys")
        if TRACE:
            _stamp_first(trace_ptr + k * 4 + 1, tile)
        # stage 2 a rank: (max, lowest id) over its tiles, an all-miss row 0
        t_vals = tl.where(t_mask, _val(words), float("-inf"))
        t_ids = (words & 262143).to(tl.int32)
        t_ids = tl.where(t_mask & (t_ids != 262143), t_ids, 2147483647)
        best = tl.max(t_vals, axis=2)
        hit = (t_vals == best[:, :, None]) & t_mask
        winner = tl.min(tl.where(hit, t_ids, 2147483647), axis=2)
        winner = tl.where(winner == 2147483647, 0, winner)
        per_rank = (best.to(tl.int32, bitcast=True).to(tl.int64) << 32) | winner.to(
            tl.int64
        )
        for j in tl.static_range(NR):
            word = tl.sum(tl.where(ranks[None, :] == j, per_rank, 0), axis=1)
            val = _val(word)
            idx = word & 4294967295
            val_nan = _is_nan(word)
            if j == 0:
                pick, pick_id, pick_nan = val, idx, val_nan
            else:
                take = (~pick_nan) & (val_nan | (val > pick))
                pick = tl.where(take, val, pick)
                pick_id = tl.where(take, idx, pick_id)
                pick_nan = pick_nan | val_nan
        offs_m = tl.arange(0, ROWS)
        if tile == 0:
            tl.store(
                out_ptr + offs_m * stride_out_row + (k + 1),
                pick_id.to(out_ptr.dtype.element_ty),
                mask=offs_m < num_rows,
            )
        # [ROWS] -> the GEMV's [BLOCK_ROW] rows
        prev = tl.sum(
            tl.where(offs_row[:, None] == offs_m[None, :], pick_id[None, :], 0), axis=1
        )
    if tile == 0:
        # every program read the epoch before its first word, which this
        # program waited for
        tl.atomic_xchg(ws_ptr, epoch + num_draft, sem="relaxed", scope="sys")
