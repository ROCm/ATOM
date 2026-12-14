# SPDX-License-Identifier: MIT
"""Find the uniform BF16 top-p floor by counting the highest logit keys.

The keys order the raw logits. Each integer bin holds the complete tie group
for one BF16 value, so its mass is its count times that value's probability.
If the cumulative mass crosses top-p inside the window, every key outside
the window is below the floor. Count order is exact. Near a floating-point
threshold, or when both windows run out of mass, leave the row to radix.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.sampler import SAMPLER_EPS
from atom.model_ops.spec_sampling.sampling_filter import (
    _BATCH_COUNTS,
    _BF16_HISTOGRAM_BINS,
    _key_logit,
    _logit_key,
    _logits_row_ptr,
    _request_filter,
    _request_of_row,
)


@triton.jit(do_not_specialize=_BATCH_COUNTS + ["search_steps", "n_tiles"])
def _bf16_histogram(
    logits,
    logits_rows,
    offsets,
    temperatures,
    top_k_ptr,
    top_k,
    top_p_ptr,
    top_p,
    row_argmax,
    part_max,
    histograms,
    already_resolved,
    num_tokens,
    vocab_size,
    stride,
    batch_size,
    search_steps,
    n_tiles,
    greedy_temperature,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
    K_PER_ROW: tl.constexpr,
    P_PER_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    left = True if already_resolved is None else tl.load(already_resolved + row) == 0
    if left:
        request = _request_of_row(offsets, row, batch_size, search_steps)
        temp = tl.load(temperatures + request)
        _, p = _request_filter(
            top_k_ptr, top_k, top_p_ptr, top_p, request, K_PER_ROW, P_PER_ROW
        )
        bins = tl.arange(0, BINS)
        counts = tl.full((BINS,), 0, tl.int32)
        if (temp > greedy_temperature) & (p > 0.0) & (p < 1.0):
            row_start = _logits_row_ptr(logits, logits_rows, row, stride)
            argmax = tl.load(row_argmax + row)
            best = tl.load(
                row_start + argmax,
                (argmax >= 0) & (argmax < vocab_size),
                other=float("inf"),
            ).to(tl.float32)
            high = _logit_key(best, 16)
            if (high >= BINS - 1) & (tl.abs(best) < float("inf")):
                cutoff = _key_logit(high - (BINS - 1), 16)
                tile_max = tl.load(part_max + tile * num_tokens + row)
                if ~(tile_max < cutoff / temp):
                    token = tile * BLOCK + tl.arange(0, BLOCK)
                    x = tl.load(
                        row_start + token, token < vocab_size, other=float("-inf")
                    ).to(tl.float32)
                    distance = high - _logit_key(x, 16)
                    keep = (token < vocab_size) & (distance < BINS)
                    counts = tl.histogram(
                        tl.where(keep, distance, BINS).to(tl.int32), BINS, mask=keep
                    )
        output = (row.to(tl.int64) * n_tiles + tile) * BINS
        tl.store(histograms + output + bins, counts.to(tl.int16))


@triton.jit(do_not_specialize=_BATCH_COUNTS + ["search_steps", "n_tiles", "top_k_val"])
def _bf16_histogram_cut(
    logits,
    logits_rows,
    offsets,
    temperatures,
    top_k_ptr,
    top_k_val,
    top_p_ptr,
    top_p_val,
    row_argmax,
    row_max,
    row_inv_z,
    row_floor,
    histograms,
    resolved,
    num_tokens,
    vocab_size,
    stride,
    batch_size,
    search_steps,
    n_tiles,
    greedy_temperature,
    TILES: tl.constexpr,
    BINS: tl.constexpr,
    K_PER_ROW: tl.constexpr,
    P_PER_ROW: tl.constexpr,
    SECOND_PASS: tl.constexpr,
):
    row = tl.program_id(0)
    request = _request_of_row(offsets, row, batch_size, search_steps)
    temp = tl.load(temperatures + request)
    top_k, top_p = _request_filter(
        top_k_ptr, top_k_val, top_p_ptr, top_p_val, request, K_PER_ROW, P_PER_ROW
    )
    done = tl.load(resolved + row) if SECOND_PASS else tl.full((), 0, tl.int32)
    if (done == 0) & (temp > greedy_temperature) & (top_p > 0.0) & (top_p < 1.0):
        tile = tl.arange(0, TILES)
        bins = tl.arange(0, BINS)
        row_start = _logits_row_ptr(logits, logits_rows, row, stride)
        argmax = tl.load(row_argmax + row)
        best = tl.load(
            row_start + argmax,
            (argmax >= 0) & (argmax < vocab_size),
            other=float("inf"),
        ).to(tl.float32)
        high = _logit_key(best, 16)
        if (high >= BINS - 1) & (tl.abs(best) < float("inf")):
            slots = bins[None, :]
            valid = tile[:, None] < n_tiles
            cells = (row.to(tl.int64) * n_tiles + tile[:, None]) * BINS + slots
            counts = tl.sum(
                tl.load(histograms + cells, valid, other=0).to(tl.int32), axis=0
            )
            x = _key_logit(high - bins.to(tl.uint32), 16)
            maximum = tl.load(row_max + row)
            inv_z = tl.load(row_inv_z + row)
            mass = tl.where(
                counts > 0, counts * (tl.exp(x / temp - maximum) * inv_z), 0.0
            )
            prefix = tl.cumsum(mass, axis=0)
            cumulative_count = tl.cumsum(counts, axis=0)
            crosses = (prefix >= top_p) | (cumulative_count >= top_k)
            cut = tl.min(tl.where(crosses, bins, BINS), axis=0)
            if cut < BINS:
                kept = tl.sum(tl.where(bins <= cut, mass, 0.0), axis=0)
                above = tl.sum(tl.where(bins < cut, mass, 0.0), axis=0)
                # Close thresholds go to the reference reduction to avoid
                # making the cutoff depend on a different rounding order.
                stable = (tl.abs(kept - top_p) > 0.000002) & (
                    tl.abs(above - top_p) > 0.000002
                )
                if stable & (kept > 0.0) & (kept < float("inf")):
                    tl.store(row_floor + row, _key_logit(high - cut.to(tl.uint32), 16))
                    tl.store(row_inv_z + row, inv_z / kept)
                    done = tl.full((), 1, tl.int32)
    tl.store(resolved + row, done)


def bf16_histogram_floor(
    logits,
    offsets,
    temperatures,
    filters,
    rows,
    row_argmax,
    part_max,
    scratch,
    stats_block,
    logits_rows,
):
    """Find cutoffs inside a bounded key range, flagging rows the radix path must finish."""
    vocab_size = logits.shape[1]
    num_tokens = logits.shape[0] if logits_rows is None else logits_rows.numel()
    batch_size = offsets.numel()
    search_steps = batch_size.bit_length() + 1
    n_tiles = triton.cdiv(vocab_size, stats_block)
    histograms = scratch.logits.view(torch.int16)
    row_max, row_inv_z, row_floor = rows
    args = (logits, logits_rows, offsets, temperatures, *filters.args)
    shape = (
        num_tokens,
        vocab_size,
        logits.stride(0),
        batch_size,
        search_steps,
        n_tiles,
        SAMPLER_EPS,
    )
    for i, width in enumerate((64, _BF16_HISTOGRAM_BINS)):
        layout = {
            "BINS": width,
            "K_PER_ROW": filters.k_rows,
            "P_PER_ROW": filters.p_rows,
        }
        _bf16_histogram[(num_tokens, n_tiles)](
            *args,
            row_argmax,
            part_max,
            histograms,
            scratch.resolved if i else None,
            *shape,
            BLOCK=stats_block,
            **layout,
            num_warps=4,
        )
        _bf16_histogram_cut[(num_tokens,)](
            *args,
            row_argmax,
            row_max,
            row_inv_z,
            row_floor,
            histograms,
            scratch.resolved,
            *shape,
            TILES=triton.next_power_of_2(n_tiles),
            **layout,
            SECOND_PASS=bool(i),
            num_warps=4,
        )
