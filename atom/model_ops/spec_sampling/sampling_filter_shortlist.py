# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ratio verify's top-p floor from a shortlist instead of a radix descent.

A top-p row's floor only ever lies among its ids of non-negligible p. With
``delta = (1 - top_p) / (_SHORTLIST_MARGIN * V)``, every id of ``p < delta``
together holds less than ``(1 - top_p) / _SHORTLIST_MARGIN`` of the mass, so
the mass strictly above the highest of them is more than ``top_p``: it and
every id below it fall, and every id at or above the floor has ``p >= delta``.
The shortlist is those ids, the ones whose ``l / T - max`` is at least
``log(delta / inv_z)`` (one compare per id, monotone in the logit, so the
shortlist is every id at or above some logit). On it the floor is the lowest
logit whose ids above number fewer than top_k and weigh less than top_p --
the descent's rule, over the same p -- found by a bisection over the logit
key, and p_f's normalizer is the mass at or above it. Both agree with the
descent to fp32 rounding (`sampling_filter`'s contract): the sums run in
another order.

Two launches run ahead of the descent and resolve the rows they can. They
are added to the descent's launches, not swapped for them: `descend_floor`
still issues its two weighing passes, its last count and its cut on every
top-p batch, and those programs exit early on a resolved row
(`_left_to_descend`) instead of reading it. A row the shortlist does not
resolve pays for both.

- `_ratio_shortlist_kernel`, one (row, stats tile): a tile whose max (the
  stats pass's, `ratio_target_p`) is below the bar holds none and is not read;
  otherwise its ids at or above the bar are compacted, in id order, into the
  row's slots for that tile.
- `_ratio_shortlist_floor_kernel`, one row: the bisection, then ``row_floor``
  and ``row_inv_z`` as the cut writes them, and the row marked resolved.

A tile with more than `_SHORTLIST_TILE_CAP` ids on the shortlist keeps only
its highest that fit (`_drop_level`, by levels below the tile max) and records
``d``, the highest key it dropped: it keeps every id keyed above ``d``. Above
the highest such ``d`` of the row (``d*``) every shortlisted id is kept, so
every count and mass the bisection weighs at a key at or above ``d*`` is the
whole shortlist's; below it they can only fall short, which can only make a
key look alive that is not. So a bisection that ends above ``d*`` took the
whole shortlist's path to the true floor (and its kept mass, at or above the
floor, is whole too); one that ends at or below it is not trusted. A served
target row's floor sits far above the bar, so this resolves rows whose
shortlist runs to thousands of ids in the tail but whose floor is among a few
per tile.

A row the shortlist cannot take (no top-p; a floor at or below ``d*``;
nothing on it; NaN statistics) stays unresolved and the descent's launches
find its floor exactly as before; they skip resolved rows. A row no tile of
which drops anything is weighed exactly as before. Fixed-order reductions, no
atomics: TP ranks agree.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.sampler import SAMPLER_EPS
from atom.model_ops.spec_sampling.sampling_filter import (
    _BATCH_COUNTS,
    _SHORTLIST_TILE_CAP,
    _floor_survives,
    _key_logit,
    _logit_key,
    _logits_row_ptr,
    _request_filter,
    _request_of_row,
)
from atom.model_ops.spec_sampling.sampling_filter_descent import _descended_row

# How far below (1 - top_p) the mass left off the shortlist is held. Any
# factor above 1 is exact; 4 leaves room for fp32 rounding of p and 1/Z
# (relative ~1e-6) many times over, and costs ~1.4 nats of extra shortlist.
_SHORTLIST_MARGIN = 4.0
# A row whose widest tile has at most this many shortlisted ids bisects over
# a narrow [tiles, SMALL] block instead of [tiles, _SHORTLIST_TILE_CAP].
_SHORTLIST_SMALL_CAP = 16
# A tile with more shortlisted ids than it can keep keeps the highest by
# levels of 1/_DROP_LEVELS_PER_NAT nat below its max, up to _DROP_LEVELS
# (`_drop_level`); its bisection takes enough bits for every count from 0
# through _DROP_LEVELS.
_DROP_LEVEL_BITS = tl.constexpr(9)
_DROP_LEVELS = tl.constexpr(1 << 8)
_DROP_LEVELS_PER_NAT = tl.constexpr(8.0)


@triton.jit
def _shortlisted_row(temp, top_k, top_p, vocab_size, greedy_temperature, MAX_K):
    """Can the shortlist take this row? A descended row (`_descended_row`)
    with a top-p strictly between 0 and 1 (`_request_filter` reads one of 1
    or above as inf)."""
    return (
        _descended_row(temp, top_k, top_p, vocab_size, greedy_temperature, MAX_K)
        & (top_p > 0.0)
        & (top_p < 1.0)
    )


@triton.jit
def _shortlist_bar(top_p, inv_z, vocab_size, MARGIN: tl.constexpr):
    """The least ``l / T - max`` an id needs to be on the shortlist:
    ``log(delta / inv_z)``. +inf (none) when 1/Z is 0, NaN (none: every
    compare fails) when it is NaN."""
    delta = (1.0 - top_p) / (MARGIN * vocab_size.to(tl.float32))
    return tl.log(delta) - tl.log(inv_z)


@triton.jit
def _drop_level(x, on, level, CAP: tl.constexpr, KEY_BITS: tl.constexpr):
    """For a tile with more than ``CAP`` ``on`` lanes: ``(levels, dropped
    key, kept)``, keeping the ``on`` lanes of ``level`` below ``levels``, the
    most levels from the top whose ids together fit in ``CAP`` (a bisection
    over the level count; 0 always fits), and the highest key of the rest.

    A lane's level (its gap below the tile max) is a monotone function of
    its logit, so the kept ids are every id keyed above the dropped key,
    which is all the floor's bisection needs of them. Scalars only, so the
    caller's lanes keep their layout through the branch."""
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), _DROP_LEVELS, tl.int32)
    for _ in range(_DROP_LEVEL_BITS):
        mid = (lo + hi + 1) // 2
        fits = tl.sum((on & (level < mid)).to(tl.int32), axis=0) <= CAP
        lo = tl.where(fits, mid, lo)
        hi = tl.where(fits, hi, mid - 1)
    gone = on & (level >= lo)
    dropped = tl.max(tl.where(gone, _logit_key(x, KEY_BITS), 0), axis=0)
    kept = tl.sum((on & (level < lo)).to(tl.int32), axis=0)
    return lo, dropped, kept


@triton.jit(do_not_specialize=_BATCH_COUNTS + ["top_k_val", "search_steps"])
def _ratio_shortlist_kernel(
    logits_ptr,  # raw target logits
    logits_rows_ptr,  # [num_tokens] or None when already gathered
    cu_num_draft_tokens_ptr,  # [batch_size]
    temperatures_ptr,  # [batch_size] fp32, pre-clamped
    top_k_ptr,
    top_k_val,
    top_p_ptr,
    top_p_val,
    row_max_ptr,  # [num_tokens] fp32
    row_inv_z_ptr,  # [num_tokens] fp32
    part_max_ptr,  # [n_tiles, num_tokens] fp32, each tile's max of logits / T
    count_ptr,  # [num_tokens, n_tiles] int32 out
    shortlist_ptr,  # [num_tokens, n_tiles, CAP] fp32 out
    dropped_ptr,  # [num_tokens, n_tiles] int32 out: dropped key bits, or 0
    num_tokens,
    vocab_size,
    logits_row_stride,
    batch_size,
    search_steps,
    greedy_temperature,
    BLOCK_V: tl.constexpr,
    CAP: tl.constexpr,
    MARGIN: tl.constexpr,
    K_PER_ROW: tl.constexpr,
    P_PER_ROW: tl.constexpr,
    COUNTED: tl.constexpr,
    KEY_BITS: tl.constexpr,
):
    """One (draft row, stats tile): how many of the tile's ids it keeps on
    the row's shortlist and their logits, in id order: every id on it, or,
    past ``CAP``, those `_drop_level` keeps (and the highest key it drops).

    The stats pass's tile max of ``l / T`` bounds every id's ``l / T - max``
    from above (the same fp32 ops, monotone), so a tile whose max misses the
    bar holds none and is not read. A NaN max is read: its other ids may
    pass."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req_idx = _request_of_row(cu_num_draft_tokens_ptr, row, batch_size, search_steps)
    temp = tl.load(temperatures_ptr + req_idx).to(tl.float32)
    top_k, top_p = _request_filter(
        top_k_ptr, top_k_val, top_p_ptr, top_p_val, req_idx, K_PER_ROW, P_PER_ROW
    )
    if _shortlisted_row(temp, top_k, top_p, vocab_size, greedy_temperature, COUNTED):
        n_tiles = tl.num_programs(1)
        row_max = tl.load(row_max_ptr + row)
        bar = _shortlist_bar(top_p, tl.load(row_inv_z_ptr + row), vocab_size, MARGIN)
        count = 0
        dropped = tl.full((), 0, tl.uint32)
        tile_max = tl.load(part_max_ptr + tile * num_tokens + row)
        if ~(tile_max - row_max < bar):
            offs = tile * BLOCK_V + tl.arange(0, BLOCK_V)
            vmask = offs < vocab_size
            x = tl.load(
                _logits_row_ptr(logits_ptr, logits_rows_ptr, row, logits_row_stride)
                + offs,
                mask=vmask,
                other=float("-inf"),
            ).to(tl.float32)
            # The passes' p is exp(x / temp - row_max) * inv_z: the same
            # exponent, so the bar sorts ids as their p does.
            on = vmask & (x / temp - row_max >= bar)
            count = tl.sum(on.to(tl.int32), axis=0)
            # Levels of 1/_DROP_LEVELS_PER_NAT nat below the tile max, the
            # last one everything farther (or NaN); a tile that fits keeps
            # every level.
            gap = (tile_max - x / temp) * _DROP_LEVELS_PER_NAT
            level = tl.where(gap < _DROP_LEVELS, gap, _DROP_LEVELS).to(tl.int32)
            levels = _DROP_LEVELS + 1
            if count > CAP:
                levels, dropped, count = _drop_level(x, on, level, CAP, KEY_BITS)
            on = on & (level < levels)
            if count > 0:
                slot = tl.cumsum(on.to(tl.int32), axis=0) - 1
                cell = (row * n_tiles + tile).to(tl.int64) * CAP
                tl.store(shortlist_ptr + cell + slot, x, mask=on)
        tl.store(count_ptr + row * n_tiles + tile, count)
        tl.store(dropped_ptr + row * n_tiles + tile, dropped.to(tl.int32, bitcast=True))


@triton.jit
def _shortlist_floor(
    shortlist_ptr,
    row,
    n_tiles,
    counts,
    temp,
    row_max,
    inv_z,
    top_k,
    top_p,
    drop_max,
    BLOCK_TILE: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    KEY_BITS: tl.constexpr,
):
    """``(ok, floor, mass at or above it)`` over a row's shortlist, the first
    ``WIDTH`` slots of each tile (every tile holds at most ``WIDTH``).

    The floor is the least key whose ids above number fewer than top_k and
    weigh less than top_p: alive at the top key (nothing above it), and
    alive-ness only grows with the key, as every masked sum of p >= 0 in one
    fixed order does, so a bisection over [lowest key, top key] finds it, in
    KEY_BITS steps. It changes only at a shortlisted key, so it is one.
    ``ok`` is false when even the lowest key's ids are all alive -- the mass
    off the shortlist cannot make that so, so it means NaN or a degenerate
    row, which the descent then takes -- and when the ids above ``drop_max``
    (``d*``, 0 when no tile dropped ids) are all alive: the floor is then at
    or below it, among ids a tile dropped. Either way the bisection is
    skipped. Past that check every key at or below ``d*`` is dead (its ids
    above include all of ``d*``'s), so the bisection ends above it.
    """
    tiles = tl.arange(0, BLOCK_TILE)
    slots = tl.arange(0, WIDTH)
    on = (tiles < n_tiles)[:, None] & (slots[None, :] < counts[:, None])
    cell = (row * n_tiles + tiles).to(tl.int64)[:, None] * CAP + slots[None, :]
    x = tl.load(shortlist_ptr + cell, mask=on, other=float("-inf"))
    p = tl.where(on, tl.exp(x / temp - row_max) * inv_z, 0.0)
    key = _logit_key(x, KEY_BITS)
    lo = tl.min(tl.min(tl.where(on, key, 0xFFFFFFFF), axis=1), axis=0)
    hi = tl.max(tl.max(tl.where(on, key, 0), axis=1), axis=0)
    # Alive above ``d*`` (whole there): the floor is at or below it, and the
    # row is the descent's. With nothing dropped (``d*`` 0, below every key)
    # these are the whole shortlist's count and mass.
    above_drop = on & (key > drop_max)
    n_all = tl.sum(tl.sum(above_drop.to(tl.int32), axis=1), axis=0)
    p_all = tl.sum(tl.sum(tl.where(above_drop, p, 0.0), axis=1), axis=0)
    ok = ~_floor_survives(n_all, p_all, top_k, top_p)
    if ok:
        for _ in range(KEY_BITS):
            mid = lo + (hi - lo) // 2
            above = on & (key > mid)
            n_above = tl.sum(tl.sum(above.to(tl.int32), axis=1), axis=0)
            p_above = tl.sum(tl.sum(tl.where(above, p, 0.0), axis=1), axis=0)
            alive = _floor_survives(n_above, p_above, top_k, top_p)
            # Converged (lo == hi), mid is hi, which stays alive.
            hi = tl.where(alive, mid, hi)
            lo = tl.where(alive, lo, mid + 1)
    kept = tl.sum(tl.sum(tl.where(on & (key >= hi), p, 0.0), axis=1), axis=0)
    return ok & (hi > drop_max), _key_logit(hi, KEY_BITS), kept


@triton.jit(do_not_specialize=_BATCH_COUNTS + ["top_k_val", "search_steps", "n_tiles"])
def _ratio_shortlist_floor_kernel(
    cu_num_draft_tokens_ptr,  # [batch_size]
    temperatures_ptr,  # [batch_size] fp32, pre-clamped
    top_k_ptr,
    top_k_val,
    top_p_ptr,
    top_p_val,
    row_max_ptr,  # [num_tokens] fp32
    row_inv_z_ptr,  # [num_tokens] fp32, renormalized over the survivors here
    row_floor_ptr,  # [num_tokens] fp32 out: the lowest surviving logit
    count_ptr,  # [num_tokens, n_tiles] int32
    shortlist_ptr,  # [num_tokens, n_tiles, CAP] fp32
    dropped_ptr,  # [num_tokens, n_tiles] int32, a uint32 key's bits
    resolved_ptr,  # [num_tokens] int32 out: 1 where this found the floor
    num_tokens,
    vocab_size,
    batch_size,
    search_steps,
    greedy_temperature,
    n_tiles,
    BLOCK_TILE: tl.constexpr,
    CAP: tl.constexpr,
    SMALL_CAP: tl.constexpr,
    KEY_BITS: tl.constexpr,
    K_PER_ROW: tl.constexpr,
    P_PER_ROW: tl.constexpr,
    COUNTED: tl.constexpr,
):
    """One draft row: its floor and renormalized 1/Z from its shortlist, as
    `_ratio_filter_cut_kernel` would write them, and whether it did. Every
    row gets its resolved flag here, so the descent's launches know which
    rows are left to them."""
    row = tl.program_id(0)
    req_idx = _request_of_row(cu_num_draft_tokens_ptr, row, batch_size, search_steps)
    temp = tl.load(temperatures_ptr + req_idx).to(tl.float32)
    top_k, top_p = _request_filter(
        top_k_ptr, top_k_val, top_p_ptr, top_p_val, req_idx, K_PER_ROW, P_PER_ROW
    )
    resolved = tl.full((), 0, tl.int32)
    if _shortlisted_row(temp, top_k, top_p, vocab_size, greedy_temperature, COUNTED):
        tiles = tl.arange(0, BLOCK_TILE)
        counts = tl.load(
            count_ptr + row * n_tiles + tiles, mask=tiles < n_tiles, other=0
        )
        widest = tl.max(counts, axis=0)
        if tl.sum(counts, axis=0) > 0:
            row_max = tl.load(row_max_ptr + row)
            inv_z = tl.load(row_inv_z_ptr + row)
            drop_max = tl.max(
                tl.load(
                    dropped_ptr + row * n_tiles + tiles, mask=tiles < n_tiles, other=0
                ).to(tl.uint32, bitcast=True),
                axis=0,
            )
            if widest <= SMALL_CAP:
                ok, floor, kept = _shortlist_floor(
                    shortlist_ptr,
                    row,
                    n_tiles,
                    counts,
                    temp,
                    row_max,
                    inv_z,
                    top_k,
                    top_p,
                    drop_max,
                    BLOCK_TILE,
                    CAP,
                    SMALL_CAP,
                    KEY_BITS,
                )
            else:
                ok, floor, kept = _shortlist_floor(
                    shortlist_ptr,
                    row,
                    n_tiles,
                    counts,
                    temp,
                    row_max,
                    inv_z,
                    top_k,
                    top_p,
                    drop_max,
                    BLOCK_TILE,
                    CAP,
                    CAP,
                    KEY_BITS,
                )
            if ok:
                tl.store(row_floor_ptr + row, floor)
                tl.store(row_inv_z_ptr + row, inv_z / kept)
                resolved = tl.full((), 1, tl.int32)
    tl.store(resolved_ptr + row, resolved)


def shortlist_floor(
    target_logits: torch.Tensor,  # [num_tokens, V] raw
    cu_num_draft_tokens: torch.Tensor,
    temperatures: torch.Tensor,  # [batch_size] fp32, pre-clamped
    filters,
    rows: tuple[torch.Tensor, ...],
    part_max: torch.Tensor,  # [n_tiles, num_tokens] fp32, the stats pass's
    shortlist,  # `sampling_filter.Shortlist`
    stats_block_v: int,
    counted: int,
    logits_rows: torch.Tensor | None = None,
) -> None:
    """Each top-p row's floor and renormalized ``row_inv_z`` from its
    shortlist, in ``rows = (row_max, row_inv_z, row_floor)``, and
    ``shortlist.resolved`` set for exactly those rows. ``part_max`` is the
    stats pass's per-tile max of ``l / T`` over ``stats_block_v`` tiles;
    ``counted`` is as `descend_floor` takes it."""
    vocab_size = target_logits.shape[1]
    num_tokens = target_logits.shape[0] if logits_rows is None else logits_rows.numel()
    batch_size = cu_num_draft_tokens.shape[0]
    search_steps = batch_size.bit_length() + 1
    n_tiles = triton.cdiv(vocab_size, stats_block_v)
    assert part_max.shape[0] == n_tiles and shortlist.count.shape[1] == n_tiles
    row_max, row_inv_z, row_floor = rows
    request_filter = filters.args
    batch = {
        "K_PER_ROW": filters.k_rows,
        "P_PER_ROW": filters.p_rows,
        "COUNTED": counted,
    }
    _ratio_shortlist_kernel[(num_tokens, n_tiles)](
        target_logits,
        logits_rows,
        cu_num_draft_tokens,
        temperatures,
        *request_filter,
        row_max,
        row_inv_z,
        part_max,
        shortlist.count,
        shortlist.logits,
        shortlist.dropped,
        num_tokens,
        vocab_size,
        target_logits.stride(0),
        batch_size,
        search_steps,
        SAMPLER_EPS,
        BLOCK_V=stats_block_v,
        CAP=_SHORTLIST_TILE_CAP,
        MARGIN=_SHORTLIST_MARGIN,
        **batch,
        KEY_BITS=filters.key_bits,
        num_warps=8,
    )
    _ratio_shortlist_floor_kernel[(num_tokens,)](
        cu_num_draft_tokens,
        temperatures,
        *request_filter,
        row_max,
        row_inv_z,
        row_floor,
        shortlist.count,
        shortlist.logits,
        shortlist.dropped,
        shortlist.resolved,
        num_tokens,
        vocab_size,
        batch_size,
        search_steps,
        SAMPLER_EPS,
        n_tiles,
        BLOCK_TILE=triton.next_power_of_2(n_tiles),
        CAP=_SHORTLIST_TILE_CAP,
        SMALL_CAP=_SHORTLIST_SMALL_CAP,
        KEY_BITS=filters.key_bits,
        **batch,
        num_warps=8,
    )
