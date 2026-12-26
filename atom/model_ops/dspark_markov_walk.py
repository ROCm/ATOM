# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The greedy DSpark Markov block under TP in one persistent launch (the K3.1
draft's: TP up to 8, Markov rank up to 512, up to ``MAX_ROWS`` requests): the
kernel and `markov_walk`, its launcher, which refuses a launch past the
kernel's limits. Nothing in ATOM calls it; plugin_poc's
``k3-markov-shard-provider`` (option ``draft_markov_walk``) owns the workspace
(a `SymmetricPeerBuffer` of `workspace_words` words a rank, every rank's
address) and decides, alike on every rank, which blocks the walk serves.

ATOM samples the block one position at a time (`dspark_markov_argmax`, stage 1
over V tiles and stage 2; over a vocab shard `dspark_markov_argmax_tp` adds the
exchange of each rank's ``(max, id)``), or in one launch where
`dspark_markov_persistent` fits (MiniMax-M3.1: TP 4, Markov rank 256 held in
registers). This kernel walks all ``T`` positions in one launch at Kimi-K3.1's
TP 8 and rank 512: one program a V tile of this rank's vocab shard, as stage 1
tiles it, and a position is

1. the tile's biased logits and their (max, lowest id): stage 1's GEMV and
   epilogue (`markov_logits_tile_of`, ``x_{k-1}`` in registers; ``W2_RESIDENT``
   reads the tile's W2 once for all T positions instead);
2. that pair as one tagged word to the tile's slot on every rank, at once;
3. every program waits for every rank's every tile, reduces each rank's tiles
   as stage 2 does (`argmax_lowest_id`'s rule, an all-miss row answering 0)
   and picks over the ranks as `_argmax_gather_kernel` does (the lowest rank
   among equal maxima, the first NaN). Program 0 writes the id to
   ``out[:, k + 1]``; every program carries it to the next position.

The same ids as the per-position ops, bit for bit: the same tile GEMV (same
tiles, MFMA shape and K order), the same reductions on the same values.

Protocol. A word is ``(fp32 bits << 32) | (tag << _ID_BITS) | id`` (ids
below ``_ID_MASK``, the code of a tile no id hit) written by one 64-bit
atomic, so a reader sees all of it or none. ``tag`` is the walk step
(``epoch + k + 1``, the epoch kept in this rank's workspace, ``T`` more each
launch on every rank) mod 2**14. Slots are double-buffered by the step's
parity: no program can write step ``t + 2`` before every program of every rank
read step ``t`` (that write follows its own step ``t + 1`` wait, which needs
every program's step ``t + 1`` word, each sent after that program's step ``t``
reads), so a slot holds step ``t`` or ``t - 2`` and an equal tag is exact.
That needs every slot written every step, so a tile sends all ``MAXR`` rows
whatever ``B`` is: a row left unwritten while ``B`` was small would keep an
old tag that can equal a later step's (mod 2**14) and pass a wait. The writes
are the tiles' sends. All ranks launch it at the same point of the block (the
call is TP-uniform), as they do the all-gathers it replaces. Every program
waits for every other, so all must be resident at once: `markov_walk` refuses
a grid of more V tiles than the GPU has CUs (`walk_refusal`).

Waits poll this rank's own workspace with volatile ``.cv`` loads through raw
addresses (off a pointer argument Triton 3.8 made them buffer loads without
``volatile`` and a walk hung). Relaxed system-scope atomic polls also work, but
on MI355X (rocm/atom-dev nightly_202612221444) at TP8 and one request a block
took 3.4 ms with them against 54 us with the loads, slower than the
per-position ops (96 us), so the kernel has none.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from atom.model_ops.dspark_markov_stage1 import (
    BLOCK_K,
    BLOCK_V,
    markov_launch_geometry,
    markov_logits_tile_of,
)
from atom.model_ops.tile_argmax import argmax_lowest_id
from atom.mono.runtime.deployment import cu_mask_variables

_ID_BITS = tl.constexpr(18)  # a word's id field
_ID_MASK = tl.constexpr((1 << _ID_BITS.value) - 1)  # a tile no id hit; ids below
_TAG_MASK = tl.constexpr((1 << 14) - 1)
_SENTINEL = tl.constexpr(2147483647)  # `argmax_lowest_id`'s no-hit id
# rows of one launch: every program holds the whole [rows, ranks, tiles] mailbox
MAX_ROWS = 4
_HEAD_WORDS = 64  # word 0: the epoch


@triton.jit
def _pack(val, idx, tag):
    lo = (tag << _ID_BITS) | idx.to(tl.int64)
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
        tag = step & _TAG_MASK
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
            vals = markov_logits_tile_of(
                prev,
                base_ptr + k * stride_base_pos,
                w1_ptr,
                w2_ptr,
                base_ptr,  # no embed store (STORE_EMBED False)
                tile,
                offs_row,
                offs_v,
                row_mask,
                v_mask,
                rank,
                stride_base_row,
                stride_w1_vocab,
                0,
                stride_w2_vocab,
                vocab_offset,
                BLOCK_ROW,
                BLOCK_V,
                BLOCK_K,
                False,
            )
        tile_max, tile_idx = argmax_lowest_id(
            vals, offs_v[None, :], v_mask[None, :], _SENTINEL
        )
        code = tl.where(tile_idx != _SENTINEL, tile_idx + vocab_offset, _ID_MASK)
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
        # 3. every rank's every tile, each rank's stage 2,
        # `_argmax_gather_kernel`'s pick over the ranks. The polls are
        # unmasked, the lanes past the mailbox re-reading a live slot: a masked
        # poll is a divergent branch, and with the cross-warp sum below the
        # loop became irreducible and a wave never met its barrier.
        slots = (
            ws_ptr
            + MBOX
            + ((par * NR + m_rank_c) * BLOCK_TILE + m_tile_c) * MAXR
            + m_row_c
        )
        words = tl.load(slots, volatile=True, cache_modifier=".cv")
        while (
            tl.sum((live & (((words >> _ID_BITS) & _TAG_MASK) != tag)).to(tl.int32)) > 0
        ):
            words = tl.load(slots, volatile=True, cache_modifier=".cv")
        if TRACE:
            _stamp_first(trace_ptr + k * 4 + 1, tile)
        # stage 2 a rank: (max, lowest id) over its tiles, an all-miss row 0
        t_vals = tl.where(t_mask, _val(words), float("-inf"))
        t_ids = (words & _ID_MASK).to(tl.int32)
        t_ids = tl.where(t_mask & (t_ids != _ID_MASK), t_ids, _SENTINEL)
        best = tl.max(t_vals, axis=2)
        hit = (t_vals == best[:, :, None]) & t_mask
        winner = tl.min(tl.where(hit, t_ids, _SENTINEL), axis=2)
        winner = tl.where(winner == _SENTINEL, 0, winner)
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


def workspace_words(tp_size: int, num_tiles: int) -> int:
    """The int64 words of one rank's workspace for a shard of ``num_tiles`` V
    tiles: `_HEAD_WORDS` (word 0 the epoch), then the mailbox
    [parity][rank][tile, padded to a power of 2][`MAX_ROWS`]. Uncached or
    fine-grained memory every rank can write, zeroed once before the first
    launch."""
    return _HEAD_WORDS + 2 * tp_size * triton.next_power_of_2(num_tiles) * MAX_ROWS


def walk_refusal(
    num_rows: int,
    vocab_end: int,
    num_tiles: int,
    num_cus: int,
    w2_tile_bytes: int = 0,
    lds_bytes: int = 0,
) -> str | None:
    """Why the kernel cannot walk a block of ``num_rows`` requests over a shard
    whose ids end at ``vocab_end`` in ``num_tiles`` programs on a GPU of
    ``num_cus`` CUs, or None. Past these limits a walk gives wrong ids (a row
    or an id its word cannot hold) or never ends (a program that waits for one
    not yet resident). ``w2_tile_bytes``: the W2-resident arm's tile, which
    must fit the GPU's ``lds_bytes`` (0: the streamed arm)."""
    if not 1 <= num_rows <= MAX_ROWS:
        return f"{num_rows} rows: the mailbox holds 1 to {MAX_ROWS}"
    if vocab_end > _ID_MASK.value:
        return (
            f"ids up to {vocab_end - 1}: a word holds {_ID_BITS.value}-bit ids "
            f"below {_ID_MASK.value}"
        )
    if num_tiles > num_cus:
        return (
            f"{num_tiles} programs on {num_cus} usable CUs: every program waits "
            "for every other, so all must be resident at once, one a CU"
        )
    if w2_tile_bytes > lds_bytes:
        return (
            f"a {w2_tile_bytes >> 10} KiB W2-resident tile in {lds_bytes >> 10} "
            "KiB of LDS: walk with W2 streamed (w2_resident=False)"
        )
    return None


def _tables_refusal(markov_w1, markov_w2, vocab_end: int) -> str | None:
    """Why the walk cannot read these Markov tables, or None: W1 and W2 are
    the whole ``[V, r]`` tables (W1 is read at any rank's id, W2 at this
    shard's), bf16 or fp16, the rank axis contiguous, as
    `dspark_markov_argmax.markov_weights_unsupported` asks of the
    per-position ops; ``vocab_end``: the ids they must cover."""
    if markov_w1.dim() != 2 or markov_w1.shape != markov_w2.shape:
        return (
            f"Markov tables {tuple(markov_w1.shape)} / {tuple(markov_w2.shape)}: "
            "two [V, r] tables"
        )
    if markov_w1.dtype is not markov_w2.dtype or markov_w1.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return f"Markov tables are {markov_w1.dtype} / {markov_w2.dtype}"
    if markov_w1.stride(1) != 1 or markov_w2.stride(1) != 1:
        return "Markov tables are not contiguous along the rank axis"
    if markov_w2.shape[0] < vocab_end:
        return (
            f"Markov tables of {markov_w2.shape[0]} ids, ids up to {vocab_end - 1}: "
            "the walk reads the whole tables, not a shard of them"
        )
    return None


def _usable_cus(device) -> int:
    """The CUs a launch may count on: none under a CU mask, which hides CUs
    the device properties still count."""
    if cu_mask_variables():
        return 0
    return torch.cuda.get_device_properties(device).multi_processor_count


def _lds_bytes(device) -> int:
    """The LDS a program may use on ``device`` (Triton's own launch limit)."""
    return triton.runtime.driver.active.utils.get_device_properties(device.index)[
        "max_shared_mem"
    ]


def _launch(
    base_logits,
    anchor_ids,
    out_ids,
    markov_w1,
    markov_w2,
    vocab_start: int,
    addresses,
    tp_rank: int,
    w2_resident: bool,
    trace,
):
    """`markov_walk`'s grid, arguments and keyword arguments (the compile-only
    test builds them too)."""
    num_rows, num_draft, vocab_size = base_logits.shape
    tp_size = addresses.numel()
    if not (
        anchor_ids.shape == (num_rows,)
        and out_ids.shape == (num_rows, num_draft + 1)
        and base_logits.stride(2) == 1
        and out_ids.stride(1) == 1
        and 0 <= tp_rank < tp_size
    ):
        raise ValueError(
            f"DSpark Markov walk: base {tuple(base_logits.shape)}, anchors "
            f"{tuple(anchor_ids.shape)}, out {tuple(out_ids.shape)} (vocab and "
            f"positions contiguous), rank {tp_rank} of {tp_size}"
        )
    num_tiles = triton.cdiv(vocab_size, BLOCK_V)
    geometry = markov_launch_geometry(num_rows, vocab_size)
    args = (
        base_logits,
        anchor_ids,
        out_ids,
        markov_w1,
        markov_w2,
        addresses,
        addresses if trace is None else trace,
        tp_rank,
        num_rows,
        num_draft,
        vocab_size,
        markov_w2.shape[1],
        num_tiles,
        base_logits.stride(0),
        base_logits.stride(1),
        anchor_ids.stride(0),
        out_ids.stride(0),
        markov_w1.stride(0),
        markov_w2.stride(0),
        vocab_start,
    )
    kwargs = {
        "MBOX": _HEAD_WORDS,
        "NR": tp_size,
        "NR_P2": triton.next_power_of_2(tp_size),
        "MAXR": MAX_ROWS,
        "ROWS": triton.next_power_of_2(num_rows),
        "BLOCK_ROW": geometry.block_row,
        "BLOCK_V": BLOCK_V,
        "BLOCK_K": BLOCK_K,
        "BLOCK_TILE": triton.next_power_of_2(num_tiles),
        "RANK_P2": triton.next_power_of_2(markov_w2.shape[1]),
        "W2_RESIDENT": w2_resident,
        "TRACE": trace is not None,
        "num_warps": geometry.num_warps,
        "num_stages": 2,
    }
    return (num_tiles,), args, kwargs


def markov_walk(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    out_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    vocab_start: int,
    addresses: torch.Tensor,
    tp_rank: int,
    *,
    w2_resident: bool = True,
    trace: torch.Tensor | None = None,
) -> None:
    """One rank's walk of a block, on the current stream: ``out_ids``
    [B, T + 1] gets ``anchor_ids`` [B], then the block's T greedy ids.
    ``base_logits`` [B, T, V / tp]: this rank's shard (vocab contiguous), ids
    ``vocab_start`` on; ``addresses`` [tp] int64 on the device: every rank's
    workspace (`workspace_words`), by TP rank. Every rank of the group launches
    it at the same point. ``w2_resident``: hold the tile's W2 in LDS for all T
    positions (128 KiB at Markov rank 512, which gfx950 holds and gfx942 does
    not); ``trace``: int64 [T * 4 + T * num_tiles] clock stamps.

    ``markov_w1`` / ``markov_w2``: the whole ``[V, r]`` tables, not a shard.

    Raises ValueError where `walk_refusal` refuses or the tables do not fit,
    on this rank only: a caller that may decline decides before, alike on
    every rank (the walk of the ranks that launch would wait for this
    one)."""
    grid, args, kwargs = _launch(
        base_logits,
        anchor_ids,
        out_ids,
        markov_w1,
        markov_w2,
        vocab_start,
        addresses,
        tp_rank,
        w2_resident,
        trace,
    )
    device = base_logits.device
    tile = lds = 0
    if w2_resident:
        tile = kwargs["RANK_P2"] * BLOCK_V * markov_w2.element_size()
        lds = _lds_bytes(device)
    num_rows, _, vocab_size = base_logits.shape
    vocab_end = vocab_start + vocab_size
    why = walk_refusal(
        num_rows, vocab_end, grid[0], _usable_cus(device), tile, lds
    ) or _tables_refusal(
        markov_w1, markov_w2, max(vocab_end, addresses.numel() * vocab_size)
    )
    if why is not None:
        raise ValueError(f"DSpark Markov walk: {why}")
    _markov_walk_kernel[grid](*args, **kwargs)
