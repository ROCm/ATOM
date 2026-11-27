# SPDX-License-Identifier: MIT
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

Two launches replace the descent's two weighing passes, its last count and
its cut, which each read the whole row:

- `_ratio_shortlist_kernel`, one (row, stats tile): a tile whose max (the
  stats pass's, `ratio_target_p`) is below the bar holds none and is not read;
  otherwise its ids at or above the bar are compacted, in id order, into the
  row's slots for that tile.
- `_ratio_shortlist_floor_kernel`, one row: the bisection, then ``row_floor``
  and ``row_inv_z`` as the cut writes them, and the row marked resolved.

A row the shortlist cannot take (no top-p; a tile with more than
`_SHORTLIST_TILE_CAP` ids on it; nothing on it; NaN statistics) stays
unresolved and the descent's launches find its floor exactly as before; they
skip resolved rows. Fixed-order reductions, no atomics: TP ranks agree.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.sampler import SAMPLER_EPS
from atom.model_ops.spec_sampling.sampling_filter import (
    _BATCH_COUNTS,
    _SHORTLIST_TILE_CAP,
    _key_logit,
    _logit_key,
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


@triton.jit(do_not_specialize=_BATCH_COUNTS + ["top_k_val", "search_steps"])
def _ratio_shortlist_kernel(
    logits_ptr,  # [num_tokens, V] raw target logits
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
):
    """One (draft row, stats tile): how many of the tile's ids are on the
    row's shortlist, and (up to ``CAP`` of them) their logits in id order.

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
        tile_max = tl.load(part_max_ptr + tile * num_tokens + row)
        if ~(tile_max - row_max < bar):
            offs = tile * BLOCK_V + tl.arange(0, BLOCK_V)
            vmask = offs < vocab_size
            x = tl.load(
                logits_ptr + row.to(tl.int64) * logits_row_stride + offs,
                mask=vmask,
                other=float("-inf"),
            ).to(tl.float32)
            # The passes' p is exp(x / temp - row_max) * inv_z: the same
            # exponent, so the bar sorts ids as their p does.
            on = vmask & (x / temp - row_max >= bar)
            count = tl.sum(on.to(tl.int32), axis=0)
            if (count > 0) & (count <= CAP):
                slot = tl.cumsum(on.to(tl.int32), axis=0) - 1
                cell = (row * n_tiles + tile).to(tl.int64) * CAP
                tl.store(shortlist_ptr + cell + slot, x, mask=on)
        tl.store(count_ptr + row * n_tiles + tile, count)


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
    row, which the descent then takes."""
    tiles = tl.arange(0, BLOCK_TILE)
    slots = tl.arange(0, WIDTH)
    on = (tiles < n_tiles)[:, None] & (slots[None, :] < counts[:, None])
    cell = (row * n_tiles + tiles).to(tl.int64)[:, None] * CAP + slots[None, :]
    x = tl.load(shortlist_ptr + cell, mask=on, other=float("-inf"))
    p = tl.where(on, tl.exp(x / temp - row_max) * inv_z, 0.0)
    key = _logit_key(x, KEY_BITS)
    lo = tl.min(tl.min(tl.where(on, key, 0xFFFFFFFF), axis=1), axis=0)
    hi = tl.max(tl.max(tl.where(on, key, 0), axis=1), axis=0)
    n_all = tl.sum(tl.sum(on.to(tl.int32), axis=1), axis=0)
    p_all = tl.sum(tl.sum(p, axis=1), axis=0)
    ok = ~((n_all < top_k) & (p_all < top_p))
    for _ in range(KEY_BITS):
        mid = lo + (hi - lo) // 2
        above = on & (key > mid)
        n_above = tl.sum(tl.sum(above.to(tl.int32), axis=1), axis=0)
        p_above = tl.sum(tl.sum(tl.where(above, p, 0.0), axis=1), axis=0)
        alive = (n_above < top_k) & (p_above < top_p)
        # Converged (lo == hi), mid is hi, which stays alive.
        hi = tl.where(alive, mid, hi)
        lo = tl.where(alive, lo, mid + 1)
    kept = tl.sum(tl.sum(tl.where(on & (key >= hi), p, 0.0), axis=1), axis=0)
    return ok, _key_logit(hi, KEY_BITS), kept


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
        if (tl.sum(counts, axis=0) > 0) & (widest <= CAP):
            row_max = tl.load(row_max_ptr + row)
            inv_z = tl.load(row_inv_z_ptr + row)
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
) -> None:
    """Each top-p row's floor and renormalized ``row_inv_z`` from its
    shortlist, in ``rows = (row_max, row_inv_z, row_floor)``, and
    ``shortlist.resolved`` set for exactly those rows. ``part_max`` is the
    stats pass's per-tile max of ``l / T`` over ``stats_block_v`` tiles;
    ``counted`` is as `descend_floor` takes it."""
    num_tokens, vocab_size = target_logits.shape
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
        cu_num_draft_tokens,
        temperatures,
        *request_filter,
        row_max,
        row_inv_z,
        part_max,
        shortlist.count,
        shortlist.logits,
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
